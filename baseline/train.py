"""
agents/baseline/train.py
════════════════════════════════════════════════════════════════
PatentBERT Subclass 基线实验 —— 训练脚本

损失函数：BCEWithLogitsLoss + pos_weight
  直接对每个类别独立优化二值概率，与 threshold=0.5 二值化后
  的 Micro/Macro P/R/F1 目标完全对齐。

日志文件：agents/baseline/logs/train_<timestamp>.log
Checkpoint 依据：验证集 Micro-F1

运行示例：
    cd patent_agent_v3
    python -m agents.baseline.train
    python -m agents.baseline.train --max-samples 5000 --epochs 2
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from dataset import (
    build_vocab, load_datasets, compute_pos_weight, save_vocab,
)
from model import SubclassClassifier


# ════════════════════════════════════════════════════════════════════
# 超参
# ════════════════════════════════════════════════════════════════════

TRAIN_CONFIG = {
    "data_dir":         "../data/uspto70k",
    "text_fields":      ["title", "abstract"],
    "max_length":       512,
    "max_samples":      None,

    "model_name":       "anferico/bert-for-patents",
    "dropout":          0.1,
    "freeze_layers":    0,

    "epochs":           5,
    "batch_size":       32,
    "grad_accum_steps": 2,
    "learning_rate":    2e-5,
    "warmup_ratio":     0.1,
    "weight_decay":     0.01,
    "max_grad_norm":    1.0,

    # 损失函数
    "use_pos_weight":   True,    # BCEWithLogitsLoss pos_weight，缓解长尾
    "pos_weight_cap":   100.0,   # 权重上限，防止极稀有类别梯度爆炸

    "threshold":        0.5,     # 二值化阈值，用于验证集 P/R/F1

    "bf16":             True,
    "num_workers":      4,
    "prefetch_factor":  2,

    "checkpoint_dir":   "./checkpoints",
    "vocab_path":       "./vocab.json",
    "log_dir":          "./logs",
}


# ════════════════════════════════════════════════════════════════════
# 日志初始化
# ════════════════════════════════════════════════════════════════════

def setup_logger(log_dir: str) -> logging.Logger:
    """训练日志：logs/train_<timestamp>.log"""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = log_path / f"train_{timestamp}.log"

    logger = logging.getLogger()       # root logger：所有子模块日志均汇入
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.info(f"训练日志文件: {log_file.resolve()}")
    return logger


# ════════════════════════════════════════════════════════════════════
# 指标计算（Micro / Macro P/R/F1）
# ════════════════════════════════════════════════════════════════════

def compute_metrics(
    all_probs:  torch.Tensor,   # (N, C)
    all_labels: torch.Tensor,   # (N, C)
    threshold:  float = 0.5,
) -> dict:
    """
    计算 Micro / Macro  Precision / Recall / F1。

    Macro 仅对验证集中至少出现 1 次正例的类别求均值，
    避免全负例类别的 0/0 干扰宏平均。
    """
    pred = (all_probs >= threshold).float()
    true = (all_labels >= 0.5).float()

    # Micro
    tp = (pred * true).sum().item()
    fp = (pred * (1 - true)).sum().item()
    fn = ((1 - pred) * true).sum().item()
    micro_p  = tp / (tp + fp + 1e-8)
    micro_r  = tp / (tp + fn + 1e-8)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-8)

    # Macro（per-class，再对有正例的类别取均值）
    has_pos = (true.sum(dim=0) > 0)
    tp_c = (pred * true).sum(dim=0)
    fp_c = (pred * (1 - true)).sum(dim=0)
    fn_c = ((1 - pred) * true).sum(dim=0)
    p_c  = tp_c / (tp_c + fp_c + 1e-8)
    r_c  = tp_c / (tp_c + fn_c + 1e-8)
    f1_c = 2 * p_c * r_c / (p_c + r_c + 1e-8)
    macro_p  = p_c[has_pos].mean().item()
    macro_r  = r_c[has_pos].mean().item()
    macro_f1 = f1_c[has_pos].mean().item()

    return {
        "micro_precision": micro_p,
        "micro_recall":    micro_r,
        "micro_f1":        micro_f1,
        "macro_precision": macro_p,
        "macro_recall":    macro_r,
        "macro_f1":        macro_f1,
    }


# ════════════════════════════════════════════════════════════════════
# 验证循环
# ════════════════════════════════════════════════════════════════════

@torch.no_grad()
def run_eval(
    model:      SubclassClassifier,
    loader:     DataLoader,
    pos_weight: torch.Tensor,
    device:     str,
    use_bf16:   bool,
    threshold:  float = 0.5,
) -> tuple[float, dict]:
    """在验证集上计算 loss 和 Micro/Macro P/R/F1。"""
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    for batch in tqdm(loader, desc="  Eval", unit="batch", dynamic_ncols=True, leave=False):
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        lbs  = batch["labels"].to(device)

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            out = model(input_ids=ids, attention_mask=mask, labels=lbs, pos_weight=pos_weight)

        total_loss  += out["loss"].item()
        all_probs.append(out["probs"].cpu().float())
        all_labels.append(lbs.cpu().float())

    all_probs  = torch.cat(all_probs)
    all_labels = torch.cat(all_labels)
    metrics    = compute_metrics(all_probs, all_labels, threshold)
    return total_loss / len(loader), metrics


# ════════════════════════════════════════════════════════════════════
# 训练单 epoch
# ════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model, loader, optimizer, scheduler,
    pos_weight, device, accum, max_norm,
    use_bf16, epoch, total_epochs,
) -> float:
    _logger = logging.getLogger(__name__)
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    dtype = torch.bfloat16 if use_bf16 else torch.float16

    bar = tqdm(loader, desc=f"  Train {epoch}/{total_epochs}", unit="batch",
               dynamic_ncols=True, leave=False)

    for step, batch in enumerate(bar):
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        lbs  = batch["labels"].to(device)

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            out  = model(input_ids=ids, attention_mask=mask,
                         labels=lbs, pos_weight=pos_weight)
            loss = out["loss"] / accum

        loss.backward()

        if (step + 1) % accum == 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        step_loss = loss.item() * accum
        total_loss += step_loss
        bar.set_postfix(
            loss=f"{step_loss:.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}",
            refresh=False,
        )

    bar.close()

    # 刷新 epoch 末尾未整除 accum 的残余梯度
    has_pending = any(
        p.grad is not None for p in model.parameters() if p.requires_grad
    )
    if has_pending:
        nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    avg = total_loss / len(loader)
    _logger.info(f"  Epoch {epoch} 训练结束  avg_loss={avg:.4f}")
    return avg


# ════════════════════════════════════════════════════════════════════
# DataLoader 工厂
# ════════════════════════════════════════════════════════════════════

def make_loader(dataset, batch_size: int, shuffle: bool, cfg: dict, device: str) -> DataLoader:
    """prefetch_factor 只在 num_workers > 0 时有效，否则去掉该键。"""
    num_workers = cfg["num_workers"]
    kw: dict = {
        "num_workers":        num_workers,
        "pin_memory":         (device == "cuda"),
        "persistent_workers": (num_workers > 0),
    }
    if num_workers > 0:
        kw["prefetch_factor"] = cfg["prefetch_factor"]
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **kw)


# ════════════════════════════════════════════════════════════════════
# 主入口
# ════════════════════════════════════════════════════════════════════

def train(cfg: dict = None):
    cfg     = {**TRAIN_CONFIG, **(cfg or {})}
    _logger = setup_logger(cfg["log_dir"])
    device  = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        import os
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32        = True
        torch.backends.cudnn.benchmark         = True
        gpu = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        _logger.info(f"GPU: {gpu}  ({mem:.1f} GB)")
    else:
        _logger.info("Device: CPU")
    use_bf16 = cfg["bf16"] and (device == "cuda")

    # ── 1. 词表 ──────────────────────────────────────────────────
    _logger.info("=" * 60)
    _logger.info("[1/5] 遍历训练集，构建 Subclass 词表")
    _logger.info("=" * 60)
    vocab_labels, label2idx, _, _ = build_vocab(
        str(Path(cfg["data_dir"]) / "train.csv")
    )
    num_labels = len(vocab_labels)
    save_vocab(vocab_labels, cfg["vocab_path"])

    # ── 2. 数据集 ────────────────────────────────────────────────
    _logger.info("=" * 60)
    _logger.info("[2/5] 加载数据集")
    _logger.info("=" * 60)
    train_set, val_set, _ = load_datasets(
        data_dir=cfg["data_dir"],
        label2idx=label2idx,
        tokenizer_name=cfg["model_name"],
        max_length=cfg["max_length"],
        text_fields=cfg["text_fields"],
    )

    if cfg.get("max_samples") and cfg["max_samples"] < len(train_set):
        import random
        train_set = Subset(
            train_set,
            random.sample(range(len(train_set)), cfg["max_samples"]),
        )
        _logger.info(f"[调试] 训练集缩减至 {len(train_set):,} 条")

    train_loader = make_loader(train_set, cfg["batch_size"],      True,  cfg, device)
    val_loader   = make_loader(val_set,   cfg["batch_size"] * 2,  False, cfg, device)

    # ── 3. pos_weight ────────────────────────────────────────────
    pos_weight = None
    if cfg["use_pos_weight"]:
        _logger.info("=" * 60)
        _logger.info("[3/5] 计算正样本权重")
        _logger.info("=" * 60)
        src = train_set.dataset if isinstance(train_set, Subset) else train_set
        pos_weight = compute_pos_weight(src, device=device, cap=cfg["pos_weight_cap"])

    # ── 4. 模型 + 优化器 ─────────────────────────────────────────
    _logger.info("=" * 60)
    _logger.info(f"[4/5] 初始化模型  num_labels={num_labels}")
    _logger.info("=" * 60)
    model = SubclassClassifier(
        model_name=cfg["model_name"],
        num_labels=num_labels,
        dropout=cfg["dropout"],
        freeze_layers=cfg["freeze_layers"],
    ).to(device)

    no_decay  = ["bias", "LayerNorm.weight"]
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": 0.0},
    ], lr=cfg["learning_rate"])

    total_steps  = len(train_loader) // cfg["grad_accum_steps"] * cfg["epochs"]
    warmup_steps = int(total_steps * cfg["warmup_ratio"])
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    _logger.info("=" * 60)
    _logger.info("[5/5] 训练配置")
    _logger.info("=" * 60)
    _logger.info(
        f"epochs={cfg['epochs']} | "
        f"batch={cfg['batch_size']}×accum{cfg['grad_accum_steps']}="
        f"{cfg['batch_size'] * cfg['grad_accum_steps']}"
    )
    _logger.info(f"lr={cfg['learning_rate']} | warmup={warmup_steps}/{total_steps} steps")
    _logger.info(f"loss=BCEWithLogitsLoss + pos_weight(cap={cfg['pos_weight_cap']})")
    _logger.info(f"threshold={cfg['threshold']} | bf16={use_bf16} | N_subclass={num_labels}")

    # ── 5. 训练循环 ──────────────────────────────────────────────
    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_f1    = 0.0
    best_epoch = 0
    history    = []

    _logger.info("=" * 60)
    _logger.info(f"开始训练（主指标: Micro-F1 @ threshold={cfg['threshold']}）")
    _logger.info("=" * 60)

    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            pos_weight, device, cfg["grad_accum_steps"], cfg["max_grad_norm"],
            use_bf16, epoch, cfg["epochs"],
        )

        if device == "cuda":
            torch.cuda.empty_cache()

        val_loss, m = run_eval(
            model, val_loader, pos_weight, device, use_bf16, cfg["threshold"]
        )

        elapsed = time.time() - t0
        is_best = m["micro_f1"] > best_f1
        tag     = "  ★ BEST" if is_best else ""

        _logger.info(f"Epoch {epoch}/{cfg['epochs']}  ({elapsed:.0f}s){tag}")
        _logger.info(f"  Train Loss  : {train_loss:.4f}   Val Loss: {val_loss:.4f}")
        _logger.info(f"  {'':4} {'Precision':>12}  {'Recall':>12}  {'F1':>12}")
        _logger.info(
            f"  Micro       {m['micro_precision']:>12.4f}  "
            f"{m['micro_recall']:>12.4f}  {m['micro_f1']:>12.4f}  ← 主指标"
        )
        _logger.info(
            f"  Macro       {m['macro_precision']:>12.4f}  "
            f"{m['macro_recall']:>12.4f}  {m['macro_f1']:>12.4f}"
        )

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **m})

        if is_best:
            best_f1    = m["micro_f1"]
            best_epoch = epoch
            raw = model._orig_mod if hasattr(model, "_orig_mod") else model
            torch.save(raw.state_dict(), ckpt_dir / "best_model.pt")
            _logger.info(f"  💾 best_model.pt 已保存 (Micro-F1={best_f1:.4f})")

    # 保存配置 & 历史
    (ckpt_dir / "config.json").write_text(json.dumps({
        "model_name":    cfg["model_name"],
        "max_length":    cfg["max_length"],
        "num_labels":    num_labels,
        "vocab_path":    cfg["vocab_path"],
        "threshold":     cfg["threshold"],
        "best_epoch":    best_epoch,
        "best_micro_f1": best_f1,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    (ckpt_dir / "train_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _logger.info("=" * 60)
    _logger.info(f"训练完成  best_epoch={best_epoch}  Micro-F1={best_f1:.4f}")
    _logger.info(f"Checkpoints → {ckpt_dir.resolve()}")
    _logger.info("=" * 60)


# ════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PatentBERT Subclass 基线训练（BCE Loss）")
    p.add_argument("--data-dir",        default=TRAIN_CONFIG["data_dir"])
    p.add_argument("--epochs",          type=int,   default=TRAIN_CONFIG["epochs"])
    p.add_argument("--batch-size",      type=int,   default=TRAIN_CONFIG["batch_size"])
    p.add_argument("--lr",              type=float, default=TRAIN_CONFIG["learning_rate"])
    p.add_argument("--max-samples",     type=int,   default=None)
    p.add_argument("--freeze-layers",   type=int,   default=0)
    p.add_argument("--threshold",       type=float, default=0.5)
    p.add_argument("--checkpoint-dir",  default=TRAIN_CONFIG["checkpoint_dir"])
    p.add_argument("--vocab-path",      default=TRAIN_CONFIG["vocab_path"])
    p.add_argument("--log-dir",         default=TRAIN_CONFIG["log_dir"])
    p.add_argument("--no-bf16",         action="store_true")
    args = p.parse_args()

    train({
        **TRAIN_CONFIG,
        "data_dir":       args.data_dir,
        "epochs":         args.epochs,
        "batch_size":     args.batch_size,
        "learning_rate":  args.lr,
        "max_samples":    args.max_samples,
        "freeze_layers":  args.freeze_layers,
        "threshold":      args.threshold,
        "checkpoint_dir": args.checkpoint_dir,
        "vocab_path":     args.vocab_path,
        "log_dir":        args.log_dir,
        "bf16":           not args.no_bf16,
    })
