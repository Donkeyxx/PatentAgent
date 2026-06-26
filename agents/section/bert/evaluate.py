"""
对训练好的模型在测试集上进行完整评估
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import (SECTION_LABELS, load_uspto70k_datasets,)
from model import PatentSectionClassifier
from train import compute_metrics, evaluate as eval_loop


@torch.no_grad() # 在该函数内部禁用梯度计算
def collect_probs(model: PatentSectionClassifier, dataloader: DataLoader, device: str,) -> tuple[torch.Tensor, torch.Tensor]:
    """
    返回一个元组，包含两个 PyTorch 张量:
        第一个张量：所有样本的预测概率
        第二个张量：所有样本的真实标签
    """
    model.eval()
    all_probs, all_labels = [], [] # 用于收集每个批次的预测概率和真实标签
    # 遍历数据加载器中的所有批次
    for batch in tqdm(dataloader, desc="Collecting probs"):
        # 将批次数据中的 input_ids 和 attention_mask 移动到指定设备
        # 然后调用模型进行前向传播
        outputs = model(
            input_ids      = batch["input_ids"].to(device),
            attention_mask = batch["attention_mask"].to(device),
        )
        all_probs.append(outputs["probs"].cpu())
        all_labels.append(batch["labels"])
    return torch.cat(all_probs, dim=0), torch.cat(all_labels, dim=0)
 

  
# 主评估入口
def evaluate_bert():
    """
    """
    # checkpoint 目录路径
    ckpt_dir = Path("./checkpoints")
 
    # 1. 加载训练配置
    config_path = ckpt_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"No config found at {config_path}. Please run train.py first."
        )
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device] {device}")

    # 2. 加载数据（USPTO-70K 官方分割）
    print("\n[1/3] Loading dataset (USPTO-70K)...")
    data_dir = "../../../data/uspto70k"
    _, _, test_set = load_uspto70k_datasets(
        data_dir=data_dir,
        tokenizer_name=cfg["model_name"],
        max_length=cfg["max_length"],
    )
    test_loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=0)
 
    # 3. 加载模型
    print("\n[2/3] Loading model weights...")
    model = PatentSectionClassifier(
        model_name=cfg["model_name"],
        num_labels=cfg["num_labels"],
    ).to(device)
    model.load_state_dict(torch.load(ckpt_dir / "best_model.pt", map_location=device))
    model.eval()
 
    # 4. 收集测试集预测概率 
    print("\n[3/3] Collecting predictions on test set...")
    test_probs, test_labels = collect_probs(model, test_loader, device)

    # 5. 排序质量评估
    # Top-K Recall 由排序决定
    print("\n[3/3] Evaluating ranking quality")
    test_metrics = compute_metrics(test_probs, test_labels)
    print(f"\n{'='*58}")
    print(f"  BERT Section Classifier — Test Set Results")
    print(f"{'='*58}")
    
    for k in [1, 2, 3, 4, 5]:
        v = test_metrics[f"top{k}_recall"]
        print(f"  Top-{k} Recall (严格) : {v:.4f}  ({v*100:.2f}%)")
    print(f"{'='*58}\n")
 
 

if __name__ == "__main__":
    evaluate_bert()