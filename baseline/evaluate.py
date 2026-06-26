"""
agents/baseline/evaluate.py
════════════════════════════════════════════════════════════════
PatentBERT Subclass 基线实验 —— 测试集评估脚本

指标：Micro / Macro  Precision / Recall / F1（共 6 个）
日志文件：agents/baseline/logs/evaluate_<timestamp>.log

运行：
    cd patent_agent_v3
    python evaluate.py
    python -m agents.baseline.evaluate --threshold 0.3
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SubclassDataset, load_vocab
from model import SubclassClassifier


# ════════════════════════════════════════════════════════════════════
# 日志初始化
# ════════════════════════════════════════════════════════════════════

def setup_logger(log_dir: str) -> logging.Logger:
    """评估日志：logs/evaluate_<timestamp>.log"""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = log_path / f"evaluate_{timestamp}.log"

    logger = logging.getLogger()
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
    logger.info(f"评估日志文件: {log_file.resolve()}")
    return logger


# ════════════════════════════════════════════════════════════════════
# 推理
# ════════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_predictions(
    model:     SubclassClassifier,
    loader:    DataLoader,
    device:    str,
    use_bf16:  bool,
    idx2label: dict,
    threshold: float,
) -> list[dict]:
    """
    一次完整前向传播，返回每条专利的结构化预测：
        patent_id   : str
        probs       : list[float]   所有类别的 sigmoid 分数
        pred_labels : list[str]     threshold 下的预测标签
        true_labels : list[str]     真实标签
    """
    _logger = logging.getLogger(__name__)
    model.eval()
    results = []
    dtype   = torch.bfloat16 if use_bf16 else torch.float16

    for batch in tqdm(loader, desc="  推理", unit="batch", dynamic_ncols=True):
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
            out = model(input_ids=ids, attention_mask=mask)

        probs_batch = out["probs"].cpu().float()  # (B, N)

        for b in range(probs_batch.size(0)):
            prob_vec  = probs_batch[b]
            pred_idx  = (prob_vec >= threshold).nonzero(as_tuple=True)[0].tolist()
            results.append({
                "patent_id":   batch["patent_id"][b],
                "probs":       prob_vec.tolist(),
                "pred_labels": [idx2label[i] for i in pred_idx],
                "true_labels": batch["raw_labels"][b],
            })

    _logger.info(f"推理完成，共 {len(results):,} 条")
    return results


# ════════════════════════════════════════════════════════════════════
# 指标计算
# ════════════════════════════════════════════════════════════════════

def compute_metrics(
    results:   list[dict],
    label2idx: dict,
    threshold: float,
) -> dict:
    """
    计算 Micro / Macro  Precision / Recall / F1（共 6 个标量指标）。
    Macro 仅对 test 集中至少有 1 条正例的类别求均值。

    额外返回以 "_" 开头的 per-class 列表（供 error_analysis 使用，
    不写入最终 JSON 的标量区）。
    """
    n          = len(results)
    num_labels = len(label2idx)
    pred_mat   = torch.zeros(n, num_labels)
    true_mat   = torch.zeros(n, num_labels)

    for i, r in enumerate(results):
        for lb in r["pred_labels"]:
            if lb in label2idx:
                pred_mat[i, label2idx[lb]] = 1.0
        for lb in r["true_labels"]:
            if lb in label2idx:
                true_mat[i, label2idx[lb]] = 1.0

    # Micro
    tp = (pred_mat * true_mat).sum().item()
    fp = (pred_mat * (1 - true_mat)).sum().item()
    fn = ((1 - pred_mat) * true_mat).sum().item()
    micro_p  = tp / (tp + fp + 1e-8)
    micro_r  = tp / (tp + fn + 1e-8)
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r + 1e-8)

    # Macro
    has_pos = (true_mat.sum(dim=0) > 0)
    tp_c = (pred_mat * true_mat).sum(dim=0)
    fp_c = (pred_mat * (1 - true_mat)).sum(dim=0)
    fn_c = ((1 - pred_mat) * true_mat).sum(dim=0)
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
        # per-class，供 error_analysis 使用，不写入 JSON 标量区
        "_per_class_f1":   f1_c.tolist(),
        "_per_class_p":    p_c.tolist(),
        "_per_class_r":    r_c.tolist(),
        "_class_has_pos":  has_pos.tolist(),
    }


# ════════════════════════════════════════════════════════════════════
# 报告日志
# ════════════════════════════════════════════════════════════════════

def log_report(
    metrics:      dict,
    results:      list[dict],
    vocab_labels: list,
    elapsed:      float,
    model_name:   str,
    threshold:    float,
):
    _logger = logging.getLogger(__name__)
    n = len(results)

    _logger.info("=" * 65)
    _logger.info("PatentBERT Subclass 基线  ——  Test Set 评估报告")
    _logger.info(f"  模型     : {model_name}")
    _logger.info(f"  类别数   : {len(vocab_labels)}")
    _logger.info(f"  Threshold: {threshold}")
    _logger.info(
        f"  样本数   : {n:,}    "
        f"推理耗时: {elapsed:.1f}s  ({elapsed / max(n, 1) * 1000:.0f} ms/patent)"
    )
    _logger.info("=" * 65)

    _logger.info(f"  {'':10} {'Precision':>12}  {'Recall':>12}  {'F1':>12}")
    _logger.info(f"  {'─' * 52}")
    _logger.info(
        f"  {'Micro':<10} {metrics['micro_precision']:>12.4f}  "
        f"{metrics['micro_recall']:>12.4f}  {metrics['micro_f1']:>12.4f}"
    )
    _logger.info(
        f"  {'Macro':<10} {metrics['macro_precision']:>12.4f}  "
        f"{metrics['macro_recall']:>12.4f}  {metrics['macro_f1']:>12.4f}"
    )

    # 按标签数量分组
    by_n: dict = defaultdict(lambda: {"n": 0, "tp": 0, "fp": 0, "fn": 0})
    for r in results:
        true_set = set(r["true_labels"])
        pred_set = set(r["pred_labels"])
        key      = len(true_set)
        by_n[key]["n"]  += 1
        by_n[key]["tp"] += len(true_set & pred_set)
        by_n[key]["fp"] += len(pred_set - true_set)
        by_n[key]["fn"] += len(true_set - pred_set)

    _logger.info("")
    _logger.info("  按专利真实标签数量分组（Micro F1）")
    _logger.info(f"  {'标签数':>5}  {'样本数':>7}  {'Precision':>12}  {'Recall':>12}  {'F1':>12}")
    _logger.info(f"  {'─' * 60}")
    for n_lbl in sorted(by_n):
        g    = by_n[n_lbl]
        p_g  = g["tp"] / (g["tp"] + g["fp"] + 1e-8)
        r_g  = g["tp"] / (g["tp"] + g["fn"] + 1e-8)
        f1_g = 2 * p_g * r_g / (p_g + r_g + 1e-8)
        _logger.info(f"  {n_lbl:>5}  {g['n']:>7,}  {p_g:>12.4f}  {r_g:>12.4f}  {f1_g:>12.4f}")

    # 按 Section 分组
    by_sec: dict = defaultdict(lambda: {"n": 0, "tp": 0, "fp": 0, "fn": 0})
    for r in results:
        for sec in {lb[0] for lb in r["true_labels"] if lb}:
            true_sec = {lb for lb in r["true_labels"] if lb.startswith(sec)}
            pred_sec = {lb for lb in r["pred_labels"] if lb.startswith(sec)}
            by_sec[sec]["n"]  += 1
            by_sec[sec]["tp"] += len(true_sec & pred_sec)
            by_sec[sec]["fp"] += len(pred_sec - true_sec)
            by_sec[sec]["fn"] += len(true_sec - pred_sec)

    _logger.info("")
    _logger.info("  按 Section 分组（Micro F1）")
    _logger.info(f"  {'Section':>7}  {'样本数':>7}  {'Precision':>12}  {'Recall':>12}  {'F1':>12}")
    _logger.info(f"  {'─' * 60}")
    for sec in sorted(by_sec):
        g    = by_sec[sec]
        p_g  = g["tp"] / (g["tp"] + g["fp"] + 1e-8)
        r_g  = g["tp"] / (g["tp"] + g["fn"] + 1e-8)
        f1_g = 2 * p_g * r_g / (p_g + r_g + 1e-8)
        _logger.info(f"  {sec:>7}  {g['n']:>7,}  {p_g:>12.4f}  {r_g:>12.4f}  {f1_g:>12.4f}")

    # Per-class F1 最差 20 个
    f1_list  = metrics["_per_class_f1"]
    has_list = metrics["_class_has_pos"]
    worst_20 = sorted(
        [(vocab_labels[i], f1_list[i]) for i in range(len(f1_list)) if has_list[i]],
        key=lambda x: x[1],
    )[:20]
    _logger.info("")
    _logger.info("  Per-class F1 最差 20 个 Subclass（test 集有正例的类别中）")
    for lb, f1 in worst_20:
        bar = "█" * int(f1 * 20)
        _logger.info(f"    {lb:<10}  {f1:.4f}  {bar}")

    _logger.info("=" * 65)


# ════════════════════════════════════════════════════════════════════
# 主评估入口
# ════════════════════════════════════════════════════════════════════

def collate_fn(batch):
    return {
        "input_ids":      torch.stack([b["input_ids"]      for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"]  for b in batch]),
        "patent_id":      [b["patent_id"]  for b in batch],
        "raw_labels":     [b["raw_labels"] for b in batch],
    }

def evaluate(
    checkpoint_dir: str   = "./checkpoints",
    vocab_path:     str   = "./vocab.json",
    data_dir:       str   = "../data/uspto70k",
    test_file:      str   = "test.csv",
    batch_size:     int   = 64,
    threshold:      float = None,
    output_json:    str   = "./logs/eval_results.json",
    log_dir:        str   = "./logs",
) -> tuple[dict, list[dict]]:
    _logger = setup_logger(log_dir)
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda")
    _logger.info(f"Device: {device}")

    # ── 词表 ─────────────────────────────────────────────────────
    _logger.info("=" * 60)
    _logger.info("[1/4] 加载词表")
    _logger.info("=" * 60)
    vocab_labels, label2idx, idx2label = load_vocab(vocab_path)
    num_labels = len(vocab_labels)

    # ── 训练配置 ─────────────────────────────────────────────────
    ckpt_dir = Path(checkpoint_dir)
    cfg      = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    thr      = threshold if threshold is not None else cfg.get("threshold", 0.5)
    _logger.info(
        f"模型={cfg['model_name']} | best_epoch={cfg.get('best_epoch', '?')} | threshold={thr}"
    )

    # ── 测试集 ───────────────────────────────────────────────────
    _logger.info("=" * 60)
    _logger.info("[2/4] 加载测试集")
    _logger.info("=" * 60)
    test_ds = SubclassDataset(
        csv_path=str(Path(data_dir) / test_file),
        label2idx=label2idx,
        tokenizer_name=cfg["model_name"],
        max_length=cfg["max_length"],
    )

    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn,
    )

    # ── 模型 ─────────────────────────────────────────────────────
    _logger.info("=" * 60)
    _logger.info("[3/4] 加载模型")
    _logger.info("=" * 60)
    model = SubclassClassifier(cfg["model_name"], num_labels).to(device)
    # BUG-FIX #7: 显式指定 weights_only=False，消除 PyTorch 2.x FutureWarning
    model.load_state_dict(
        torch.load(ckpt_dir / "best_model.pt", map_location=device, weights_only=False)
    )
    model.eval()

    # ── 推理 + 评估 ──────────────────────────────────────────────
    _logger.info("=" * 60)
    _logger.info("[4/4] 推理 + 计算指标")
    _logger.info("=" * 60)
    t0      = time.time()
    results = collect_predictions(model, test_loader, device, use_bf16, idx2label, thr)
    elapsed = time.time() - t0

    metrics = compute_metrics(results, label2idx, thr)
    log_report(metrics, results, vocab_labels, elapsed, cfg["model_name"], thr)

    # BUG-FIX #6: 写文件前先确保父目录存在
    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scalar_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}
    out_path.write_text(
        json.dumps({
            "config":  cfg,
            "metrics": scalar_metrics,
            "per_class": {
                vocab_labels[i]: {
                    "f1":           metrics["_per_class_f1"][i],
                    "precision":    metrics["_per_class_p"][i],
                    "recall":       metrics["_per_class_r"][i],
                    "has_positive": metrics["_class_has_pos"][i],
                }
                for i in range(num_labels)
            },
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _logger.info(f"评估结果已保存 → {output_json}")
    return metrics, results


# ════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PatentBERT Subclass 基线评估")
    p.add_argument("--checkpoint-dir", default="./checkpoints")
    p.add_argument("--vocab-path",     default="./vocab.json")
    p.add_argument("--data-dir",       default="../data/uspto70k")
    p.add_argument("--test-file",      default="test.csv")
    p.add_argument("--batch-size",     type=int,   default=64)
    p.add_argument("--threshold",      type=float, default=None)
    p.add_argument("--output",         default="./eval_results.json")
    p.add_argument("--log-dir",        default="./logs")
    args = p.parse_args()

    evaluate(
        checkpoint_dir=args.checkpoint_dir,
        vocab_path=args.vocab_path,
        data_dir=args.data_dir,
        test_file=args.test_file,
        batch_size=args.batch_size,
        threshold=args.threshold,
        output_json=args.output,
        log_dir=args.log_dir,
    )
