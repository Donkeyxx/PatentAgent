"""
bert_section/train.py

PatentBERT 微调训练脚本

用法：
    cd patent_agent_v3
    python -m bert_section.train

  一、语义标签流水线
      1. 训练开始前调用 compute_section_embeddings()，
         用 PatentBERT 对 9 个 Section 描述进行编码，
         得到 (9, 768) 语义矩阵 + (9, 9) 相似度矩阵
      2. 语义矩阵传入 PatentSectionClassifier，用于初始化分类头权重（替代随机初始化）
      3. 相似度矩阵传入 PatentSectionDataset，用于生成语义软标签（替代独热编码）

  二、32GB GPU 性能最大化
      batch_size      :  16 → 64     （4× 提升，充分利用显存带宽）
      max_length      : 256 → 512    （全长 BERT，覆盖更多专利文本）
      grad_accum_steps:   2 → 1      （大 batch 不再需要梯度累积）
      fp16 → bf16                    （现代 GPU 更稳定，无 loss scaling 问题）
      num_workers     :   2 → 8      （IO 不再成为瓶颈）
      persistent_workers: True       （避免每 epoch 重建 worker 进程）
      prefetch_factor :   2 → 4      （预取更多 batch，隐藏 IO 延迟）
      pin_memory      : True         （CPU→GPU 传输走 DMA 通道，更快）
      torch.compile   :              （图优化 + 算子融合，约 15-30% 加速）

训练结束后输出:
    bert_section/checkpoints/best_model.pt   最佳模型权重
    bert_section/checkpoints/config.json     推理配置
    bert_section/checkpoints/train_history.json
"""


import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

# ── 项目内部模块 ───────────────────────────────────────────────────
from dataset import (
    PatentSectionDataset,
    SECTION_LABELS,
    NUM_LABELS,
    load_uspto70k_datasets,
)
from model import PatentSectionClassifier, compute_pos_weight


# 训练超参配置
TRAIN_CONFIG = {
    # 数据（USPTO-70K）
    "data_dir":         "/root/autodl-tmp/patent_agent_v3/data/uspto70k",        # 存放 train.csv / dev.csv / test.csv
    "text_fields":      ["title", "abstract"],  # 可扩展为 ["title","abstract","claims"]
    "max_length":       512,

    # train_ratio / val_ratio / seed 仅在 split_dataset 回退模式下有效
    "train_ratio":      0.8,
    "val_ratio":        0.1,
    "seed":             42,

    # 模型
    "model_name":       "anferico/bert-for-patents",
    "freeze_layers":    0,
    "dropout":          0.1,

    # 迁移训练：从旧 checkpoint（9 分类头）继续训练
    # 设为 None 则从头微调 PatentBERT
    # 设为旧权重路径则迁移加载（自动裁掉 Y 行，学习率建议调低至 5e-6）
    "pretrained_checkpoint": "./old_checkpoint/best_model.pt",   # 例："./old_checkpoint/best_model.pt"

    # 训练
    "epochs":           3,           # 继续训练 epoch 数少于从头训练
    "batch_size":       32,
    "grad_accum_steps": 2,
    "learning_rate":    5e-6,        # 继续训练用更小的 lr，避免破坏已有排序能力
    "warmup_ratio":     0.1,
    "weight_decay":     0.01,
    "max_grad_norm":    1.0,

    # 损失函数
    # 排序损失
    "ranking_margin":   1.0,    # 正负样本 logit 要求的最小间隔
    "ranking_lambda":   0.8,    # 排序损失权重
    
    # 聚集损失（新增）
    # 约束同一专利所有真实 Section 得分尽量接近，支持动态 margin 截断策略
    # compact_lambda + ranking_lambda + bce_lambda = 1.0
    # bce_lambda = 1 - ranking_lambda - compact_lambda = 0.1
    "compact_margin":   0.3,    # 真实 Section 之间允许的最大得分差
    "compact_lambda":   0.1,    # 聚集损失权重

    # 标签
    "use_pos_weight":   True,

    # 混合精度：bf16（现代 GPU 推荐，无需 GradScaler）
    "bf16":             True,

    # DataLoader 性能
    "num_workers":          8,
    "persistent_workers":   True,
    "prefetch_factor":      4,

    # torch.compile
    "compile_model":    True,

    # 保存
    "checkpoint_dir":   "./checkpoints",
    "save_every_epoch": False,
}


# ══════════════════════════════════════════════════════════════════
# 旧权重迁移（9 分类头 → 8 分类头，裁掉 Y 行）
def migrate_checkpoint(old_ckpt_path: str, device: str) -> dict:
    """
    从旧 checkpoint（9 分类头，含 Y）迁移权重到新模型（8 分类头，A-H）。

    操作：
      classifier.weight : (9, 768) → 删除第 y_idx 行 → (8, 768)
      classifier.bias   : (9,)     → 删除第 y_idx 个  → (8,)
      其余 BERT 主干权重完全保留，无需任何处理。

    Args:
        old_ckpt_path : 旧 best_model.pt 的路径
        device        : 目标设备

    Returns:
        可直接传入 model.load_state_dict() 的 state_dict
    """
    OLD_SECTION_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "Y"]
    y_idx = OLD_SECTION_LABELS.index("Y")  # == 8

    state_dict = torch.load(old_ckpt_path, map_location=device)

    # 裁掉 Y 对应的行 / 元素
    w = state_dict["classifier.weight"]   # (9, 768)
    b = state_dict["classifier.bias"]     # (9,)

    state_dict["classifier.weight"] = torch.cat(
        [w[:y_idx], w[y_idx + 1:]], dim=0
    )  # (8, 768)
    state_dict["classifier.bias"] = torch.cat(
        [b[:y_idx], b[y_idx + 1:]], dim=0
    )  # (8,)

    print(
        f"[migrate_checkpoint] 旧权重已迁移：\n"
        f"  classifier.weight : (9, 768) → (8, 768)  [去掉 Y 行 index={y_idx}]\n"
        f"  classifier.bias   : (9,)     → (8,)      [去掉 Y 元素 index={y_idx}]"
    )
    return state_dict


# ══════════════════════════════════════════════════════════════════
# 评估指标
def compute_topk_recall(
    all_probs:  torch.Tensor,   # (N, 9)
    all_labels: torch.Tensor,   # (N, 9)
    k: int,
) -> float:
    """
    严格 Top-K Recall：仅当一条样本的【所有】真实标签都出现在得分前 K 名时，
    该样本才计为命中（1），否则为 0。最终返回命中样本的比例。

    这是比"平均覆盖率"更严格的指标——差一个标签也算失败，
    与下游"Top-3 全覆盖才进入下一阶段"的业务语义完全一致。

    目标：Top-3 Recall ≥ 95%，即 95% 的专利，其所有真实 Section
    均出现在模型排名前 3 位中。
    """
    hard_labels = (all_labels >= 0.5)               # (N, 9) bool
    topk_idx    = all_probs.topk(k, dim=1).indices  # (N, k)
    topk_mask   = torch.zeros_like(all_probs, dtype=torch.bool)
    topk_mask.scatter_(1, topk_idx, True)           # (N, 9) bool

    # 对每条样本：所有真实标签是否全部被 Top-K 覆盖
    all_covered = (hard_labels & ~topk_mask).sum(dim=1) == 0  # (N,) bool
    # 过滤掉无标签样本（不影响分母）
    has_label   = hard_labels.sum(dim=1) > 0                  # (N,) bool
    valid        = has_label

    return all_covered[valid].float().mean().item() if valid.any() else 0.0


def compute_metrics(
    all_probs:  torch.Tensor,   # (N, 9)
    all_labels: torch.Tensor,   # (N, 9)
) -> dict:
    """
    计算严格 Top-K Recall（K=1~5）。

    Top-K Recall 是唯一核心指标，完全 threshold-free：
      "一条专利的所有真实 Section 是否全部出现在排名前 K 位"
      全部覆盖 → 1，差任何一个 → 0
    目标：Top-3 Recall ≥ 95%
    """
    return {
        "top1_recall": compute_topk_recall(all_probs, all_labels, k=1),
        "top2_recall": compute_topk_recall(all_probs, all_labels, k=2),
        "top3_recall": compute_topk_recall(all_probs, all_labels, k=3),
        "top4_recall": compute_topk_recall(all_probs, all_labels, k=4),
        "top5_recall": compute_topk_recall(all_probs, all_labels, k=5),
    }


# ══════════════════════════════════════════════════════════════════
# 训练 & 验证循环
def train_one_epoch(
    model:            PatentSectionClassifier,
    loader:           DataLoader,
    optimizer,
    scheduler,
    pos_weight:       torch.Tensor,
    device:           str,
    grad_accum_steps: int,
    max_grad_norm:    float,
    use_bf16:         bool,
    epoch:            int,
    total_epochs:     int,
    ranking_margin:   float = 1.0,
    ranking_lambda:   float = 0.8,
    compact_margin:   float = 0.3,
    compact_lambda:   float = 0.1,
) -> float:
    """执行一个 epoch 的训练，返回平均 loss。"""
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    dtype = torch.bfloat16 if use_bf16 else torch.float16

    bar = tqdm(
        loader,
        desc=f"  Train {epoch}/{total_epochs}",
        unit="batch",
        dynamic_ncols=True,
        colour="cyan",
        leave=False,
    )

    for step, batch in enumerate(bar):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pos_weight=pos_weight,
                ranking_margin=ranking_margin,
                ranking_lambda=ranking_lambda,
                compact_margin=compact_margin,
                compact_lambda=compact_lambda,
            )
            loss = outputs["loss"] / grad_accum_steps

        loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        step_loss = loss.item() * grad_accum_steps
        total_loss += step_loss
        lr_now = scheduler.get_last_lr()[0]

        # 实时更新进度条右侧指标（含 compact_loss 方便监控聚集效果）
        bar.set_postfix(
            loss=f"{step_loss:.4f}",
            rank=f"{outputs.get('ranking_loss', torch.tensor(0)).item():.4f}",
            cpt=f"{outputs.get('compact_loss', torch.tensor(0)).item():.4f}",
            lr=f"{lr_now:.2e}",
            refresh=False,
        )

    bar.close()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model:      PatentSectionClassifier,
    loader:     DataLoader,
    pos_weight: torch.Tensor,
    device:     str,
    use_bf16:   bool,
) -> tuple[float, dict]:
    """在验证集上评估，返回 (avg_loss, metrics_dict)。"""
    model.eval()
    total_loss = 0.0
    all_probs  = []
    all_labels = []

    dtype = torch.bfloat16 if use_bf16 else torch.float16

    bar = tqdm(
        loader,
        desc="  Eval ",
        unit="batch",
        dynamic_ncols=True,
        colour="yellow",
        leave=False,
    )

    for batch in bar:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pos_weight=pos_weight,
            )

        total_loss += outputs["loss"].item()
        all_probs.append(outputs["probs"].cpu().float())
        all_labels.append(labels.cpu().float())
        bar.set_postfix(loss=f"{outputs['loss'].item():.4f}", refresh=False)

    bar.close()

    all_probs  = torch.cat(all_probs,  dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    metrics  = compute_metrics(all_probs, all_labels)
    avg_loss = total_loss / len(loader)
    return avg_loss, metrics



# 主训练入口
def train(config: dict = None):
    cfg = {**TRAIN_CONFIG, **(config or {})}

    # ── 设备 ──────────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        # 减少显存碎片
        import os
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"[Device] GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        # 允许 TF32 加速矩阵乘法（A100/RTX30xx+ 支持）
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32        = True
        torch.backends.cudnn.benchmark         = True   # 自动选择最优卷积算法
    else:
        print("[Device] No GPU, using CPU (very slow).")

    use_bf16 = cfg["bf16"] and (device == "cuda")

    # ── Step 1：数据加载 ──────────────────────────────────────────
    print("\n[1/5] Loading dataset (USPTO-70K)...")
    
    dataset_kwargs = dict(
        tokenizer_name=cfg["model_name"],
        max_length=cfg["max_length"],
        text_fields=cfg.get("text_fields"),
    )
    data_dir = Path(cfg["data_dir"])
    train_set, val_set, test_set = load_uspto70k_datasets(data_dir=str(data_dir), **dataset_kwargs)


    # DataLoader
    loader_kwargs = dict(
        num_workers=cfg["num_workers"],
        pin_memory=(device == "cuda"),
        persistent_workers=(cfg["num_workers"] > 0),
        prefetch_factor=cfg["prefetch_factor"] if cfg["num_workers"] > 0 else None,
    )
    
    train_loader = DataLoader(
        train_set,
        batch_size=cfg["batch_size"],
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg["batch_size"] * 2,
        shuffle=False,
        **loader_kwargs,
    )

    # ── Step 2：正样本权重 ─────────────────────────────────────────
    pos_weight = None
    if cfg["use_pos_weight"]:
        print("\n[2/5] Computing pos_weight...")
        pos_weight = compute_pos_weight(train_set, device=device)

    # ── Step 3：模型 ───────────────────────────────────────────────
    print(f"\n[3/5] Loading model: {cfg['model_name']}...")
    model = PatentSectionClassifier(
        model_name=cfg["model_name"],
        num_labels=NUM_LABELS,
        dropout=cfg["dropout"],
        freeze_layers=cfg["freeze_layers"],
    ).to(device)

    # 迁移训练：从旧 checkpoint（9 分类头）加载权重
    pretrained = cfg.get("pretrained_checkpoint")
    if pretrained:
        pretrained_path = Path(pretrained)
        if not pretrained_path.exists():
            raise FileNotFoundError(f"pretrained_checkpoint 不存在: {pretrained_path}")
        print(f"[3/5] 迁移加载旧权重：{pretrained_path}")
        state_dict = migrate_checkpoint(str(pretrained_path), device)
        model.load_state_dict(state_dict)
        print(f"[3/5] 迁移完成，从旧权重继续训练（lr={cfg['learning_rate']}）")
    else:
        print(f"[3/5] 未指定 pretrained_checkpoint，从头微调 PatentBERT")

    # torch.compile：图优化 + 算子融合（PyTorch 2.0+）
    if cfg.get("compile_model") and hasattr(torch, "compile"):
        print("[3/5] Applying torch.compile (mode='default')...")
        model = torch.compile(model, mode="default")

    # ── Step 4：优化器 & 调度器 ────────────────────────────────────
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": cfg["weight_decay"],
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay) and p.requires_grad
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped, lr=cfg["learning_rate"])

    total_steps  = len(train_loader) // cfg["grad_accum_steps"] * cfg["epochs"]
    warmup_steps = int(total_steps * cfg["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    bce_lambda = 1.0 - cfg.get("ranking_lambda", 0.8) - cfg.get("compact_lambda", 0.1)
    effective_batch = cfg["batch_size"] * cfg["grad_accum_steps"]
    print(
        f"\n[4/5] Training config:\n"
        f"  epochs={cfg['epochs']} | batch={cfg['batch_size']} | "
        f"grad_accum={cfg['grad_accum_steps']} | effective_batch={effective_batch}\n"
        f"  lr={cfg['learning_rate']} | warmup={warmup_steps} steps | total={total_steps} steps\n"
        f"  bf16={use_bf16} | ranking_margin={cfg.get('ranking_margin', 1.0)} | "
        f"compact_margin={cfg.get('compact_margin', 0.3)}\n"
        f"  objective: {cfg.get('ranking_lambda', 0.8):.0%} RankingLoss + "
        f"{cfg.get('compact_lambda', 0.1):.0%} CompactLoss + "
        f"{bce_lambda:.0%} BCE\n"
        f"  pretrained={cfg.get('pretrained_checkpoint') or 'None（从头微调）'}\n"
        f"  compile={cfg.get('compile_model')} | num_workers={cfg['num_workers']}"
    )

    # ── Step 5：训练循环 ───────────────────────────────────────────
    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[6/6] Starting training...\n{'='*60}")
    best_top3_recall = 0.0
    best_epoch  = 0
    history     = []

    epoch_bar = tqdm(
        range(1, cfg["epochs"] + 1),
        desc="Overall",
        unit="epoch",
        dynamic_ncols=True,
        colour="green",
    )

    for epoch in epoch_bar:
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            pos_weight, device,
            cfg["grad_accum_steps"], cfg["max_grad_norm"],
            use_bf16, epoch, cfg["epochs"],
            ranking_margin=cfg.get("ranking_margin", 1.0),
            ranking_lambda=cfg.get("ranking_lambda", 0.8),
            compact_margin=cfg.get("compact_margin", 0.3),
            compact_lambda=cfg.get("compact_lambda", 0.1),
        )

        torch.cuda.empty_cache()

        val_loss, val_metrics = evaluate(
            model, val_loader, pos_weight, device, use_bf16,
        )

        elapsed      = time.time() - t0
        top1_recall  = val_metrics["top1_recall"]
        top2_recall  = val_metrics["top2_recall"]
        top3_recall  = val_metrics["top3_recall"]
        top4_recall  = val_metrics["top4_recall"]
        top5_recall  = val_metrics["top5_recall"]
        is_best      = top3_recall > best_top3_recall

        # 外层 epoch 进度条右侧实时指标
        epoch_bar.set_postfix(
            top4=f"{top4_recall:.4f}",
            top3=f"{top3_recall:.4f}",
            top1=f"{top1_recall:.4f}",
            best=f"E{best_epoch}({best_top3_recall:.4f})",
        )

        # epoch 结束后打印汇总
        best_tag = " ✅ best" if is_best else ""
        tqdm.write(
            f"\n  Epoch {epoch}/{cfg['epochs']}  ({elapsed:.0f}s){best_tag}\n"
            f"  {'─'*54}\n"
            f"  {'Loss':<20}  train={train_loss:.4f}   val={val_loss:.4f}\n"
            f"  {'Top-1 Recall':<20}  {top1_recall:.4f}\n"
            f"  {'Top-2 Recall':<20}  {val_metrics['top2_recall']:.4f}\n"
            f"  {'Top-3 Recall':<20}  {top3_recall:.4f}   ← 核心指标\n"
            f"  {'Top-4 Recall':<20}  {val_metrics['top4_recall']:.4f}\n"
            f"  {'Top-5 Recall':<20}  {val_metrics['top5_recall']:.4f}\n"
            f"  {'─'*54}"
        )

        history.append({
            "epoch":      epoch,
            "train_loss": train_loss,
            "val_loss":   val_loss,
            **val_metrics,
        })

        if is_best:
            best_top3_recall = top3_recall
            best_epoch  = epoch
            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            torch.save(raw_model.state_dict(), ckpt_dir / "best_model.pt")
            tqdm.write(f"  💾 Saved best_model.pt  (top3_recall={best_top3_recall:.4f})\n")

        if cfg["save_every_epoch"]:
            raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
            torch.save(raw_model.state_dict(), ckpt_dir / f"model_epoch{epoch}.pt")

    epoch_bar.close()

    # ── 保存训练配置 ───────────────────────────────────────────────
    save_cfg = {
        "model_name":           cfg["model_name"],
        "max_length":           cfg["max_length"],
        "num_labels":           NUM_LABELS,
        "section_labels":       SECTION_LABELS,
        "best_epoch":           best_epoch,
        "best_top3_recall":     best_top3_recall,
        "ranking_margin":       cfg.get("ranking_margin", 1.0),
        "ranking_lambda":       cfg.get("ranking_lambda", 0.8),
        "compact_margin":       cfg.get("compact_margin", 0.3),
        "compact_lambda":       cfg.get("compact_lambda", 0.1),
        "pretrained_checkpoint": cfg.get("pretrained_checkpoint"),
    }
    with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(save_cfg, f, indent=2, ensure_ascii=False)

    with open(ckpt_dir / "train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"  Best epoch      : {best_epoch}")
    print(f"  Best Top-3 Recall: {best_top3_recall:.4f}")
    print(f"  Checkpoints     : {ckpt_dir.resolve()}")
    print(f"{'='*60}\n")

    return model, history


if __name__ == "__main__":
    train()