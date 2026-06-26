"""
agents/baseline/error_analysis.py
════════════════════════════════════════════════════════════════
PatentBERT Subclass 基线实验 —— 错误分析模块

分析维度：
  1. 错误类型分布（完全正确 / 仅漏报 / 仅误报 / 漏+误报）
  2. 漏报分析 —— 最常被漏报的 Subclass Top-20 及其分数分布
  3. 误报分析 —— 最常被误报的 Subclass Top-20 及其分数分布
  4. 混淆对分析 —— 最常见 (漏报标签, 误报标签) 配对 Top-20
  5. 典型错误示例（每种错误类型各 5 条）

日志文件：./logs/error_analysis_<timestamp>.log

运行：
    python error_analysis.py
"""

import argparse
import json
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path


# ════════════════════════════════════════════════════════════════════
# 日志初始化
# ════════════════════════════════════════════════════════════════════

def setup_logger(log_dir: str) -> logging.Logger:
    """错误分析日志：logs/error_analysis_<timestamp>.log"""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file  = log_path / f"error_analysis_{timestamp}.log"

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(message)s",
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
    logger.info(f"错误分析日志文件: {log_file.resolve()}")
    return logger


# ════════════════════════════════════════════════════════════════════
# 错误类型分类
# ════════════════════════════════════════════════════════════════════

def classify_errors(results: list[dict]) -> dict[str, list[dict]]:
    """
    将每条预测归入四种互斥类型：
        perfect : pred == true（完全正确）
        fn_only : 有漏报，无误报（Recall 不足）
        fp_only : 有误报，无漏报（Precision 不足）
        fn_fp   : 漏报 + 误报（混淆最严重）
    """
    buckets: dict[str, list] = {"perfect": [], "fn_only": [], "fp_only": [], "fn_fp": []}
    for r in results:
        true_set = set(r["true_labels"])
        pred_set = set(r["pred_labels"])
        has_fn   = bool(true_set - pred_set)
        has_fp   = bool(pred_set - true_set)

        if   not has_fn and not has_fp: buckets["perfect"].append(r)
        elif has_fn and not has_fp:     buckets["fn_only"].append(r)
        elif has_fp and not has_fn:     buckets["fp_only"].append(r)
        else:                           buckets["fn_fp"].append(r)

    return buckets


# ════════════════════════════════════════════════════════════════════
# 漏报分析
# ════════════════════════════════════════════════════════════════════

def analyze_false_negatives(results: list[dict], label2idx: dict, top_n: int = 20) -> dict:
    """
    最常被漏报的 Subclass 及其分数分布。

    分数分布说明漏报标签距离阈值 0.5 有多远：
      [0.40, 0.50)  近阈值  → 少量微调可能补救
      [0.30, 0.40)  中间区  → 有一定难度
      [0.10, 0.30)  较低分  → 模型明确倾向于不预测
      [0.00, 0.10)  极低分  → 模型完全未学到该类特征
    """
    fn_counter    = Counter()
    score_buckets = Counter()

    for r in results:
        fns = set(r["true_labels"]) - set(r["pred_labels"])
        for lb in fns:
            fn_counter[lb] += 1
            if lb in label2idx:
                score = r["probs"][label2idx[lb]]
                if   score >= 0.40: score_buckets["[0.40, 0.50)  近阈值"] += 1
                elif score >= 0.30: score_buckets["[0.30, 0.40)  中间区"] += 1
                elif score >= 0.10: score_buckets["[0.10, 0.30)  较低分"] += 1
                else:               score_buckets["[0.00, 0.10)  极低分"] += 1

    return {
        "top_fn":             fn_counter.most_common(top_n),
        "score_distribution": dict(score_buckets),
    }


# ════════════════════════════════════════════════════════════════════
# 误报分析
# ════════════════════════════════════════════════════════════════════

def analyze_false_positives(results: list[dict], label2idx: dict, top_n: int = 20) -> dict:
    """
    最常被误报的 Subclass 及其分数分布。

    分数分布说明误报标签有多"确信"：
      [0.90, 1.00]  极高置信  → 模型强烈误判，需关注
      [0.70, 0.90)  高置信    → 较强误判
      [0.50, 0.70)  刚过阈值  → 边界误判，调阈值可改善
    """
    fp_counter    = Counter()
    score_buckets = Counter()

    for r in results:
        fps = set(r["pred_labels"]) - set(r["true_labels"])
        for lb in fps:
            fp_counter[lb] += 1
            if lb in label2idx:
                score = r["probs"][label2idx[lb]]
                if   score >= 0.90: score_buckets["[0.90, 1.00]  极高置信"] += 1
                elif score >= 0.70: score_buckets["[0.70, 0.90)  高置信"]   += 1
                else:               score_buckets["[0.50, 0.70)  刚过阈值"] += 1

    return {
        "top_fp":             fp_counter.most_common(top_n),
        "score_distribution": dict(score_buckets),
    }


# ════════════════════════════════════════════════════════════════════
# 混淆对分析
# ════════════════════════════════════════════════════════════════════

def analyze_confusion_pairs(results: list[dict], top_n: int = 20) -> list[tuple]:
    """
    统计最常见的 (漏报标签, 误报标签) 配对——揭示语义相近的类别。
    ★ 标记同 Section 内混淆（语义距离最近）。
    """
    pair_counter = Counter()
    for r in results:
        fns = set(r["true_labels"]) - set(r["pred_labels"])
        fps = set(r["pred_labels"]) - set(r["true_labels"])
        for fn in fns:
            for fp in fps:
                pair_counter[(fn, fp)] += 1
    return pair_counter.most_common(top_n)


# ════════════════════════════════════════════════════════════════════
# 主分析入口
# ════════════════════════════════════════════════════════════════════

def run_analysis(
    results:    list[dict],
    label2idx:  dict,
    idx2label:  dict,
    output_dir: str = ".logs/error_analysis_output",
) -> dict:
    """
    完整错误分析流程，写入日志并保存 JSON 摘要。

    BUG-FIX #9: 移除无用的 log_dir 参数（logger 由调用方通过
    setup_logger 预先配置，run_analysis 只读取已有 root logger）。

    Returns:
        summary dict（与 error_summary.json 结构一致）
    """
    _logger = logging.getLogger(__name__)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = len(results)

    # BUG-FIX #8: 空结果集防御
    if n == 0:
        _logger.warning("results 为空，跳过错误分析")
        return {}

    # ── 1. 错误类型分布 ──────────────────────────────────────────
    buckets = classify_errors(results)
    _logger.info("=" * 65)
    _logger.info(f"错误分析报告  |  总样本数: {n:,}")
    _logger.info("=" * 65)
    _logger.info("")
    _logger.info("1. 错误类型分布")
    _logger.info(f"  {'类型':<30}  {'数量':>8}  {'占比':>8}")
    _logger.info(f"  {'─' * 52}")
    desc_map = {
        "perfect": "完全正确（pred == true）",
        "fn_only": "仅漏报（Recall 不足，无误报）",
        "fp_only": "仅误报（Precision 不足，无漏报）",
        "fn_fp":   "漏报 + 误报（混淆最严重）",
    }
    for key, desc in desc_map.items():
        cnt = len(buckets[key])
        bar = "█" * int(cnt / n * 30)
        _logger.info(f"  {desc:<30}  {cnt:>8,}  {cnt / n * 100:>7.1f}%  {bar}")

    # ── 2. 漏报分析 ──────────────────────────────────────────────
    fn_analysis = analyze_false_negatives(results, label2idx)
    _logger.info("")
    _logger.info("2. 漏报分析（False Negatives）")
    _logger.info("  最常被漏报的 Subclass Top-20：")
    _logger.info(f"  {'Subclass':<12}  {'漏报次数':>10}")
    _logger.info(f"  {'─' * 28}")
    for lb, cnt in fn_analysis["top_fn"]:
        _logger.info(f"  {lb:<12}  {cnt:>10,}")
    _logger.info("")
    _logger.info("  漏报标签的 sigmoid 分数分布（距阈值 0.5 有多远）：")
    for bucket, cnt in sorted(fn_analysis["score_distribution"].items()):
        _logger.info(f"    {bucket}  {cnt:>8,} 个")

    # ── 3. 误报分析 ──────────────────────────────────────────────
    fp_analysis = analyze_false_positives(results, label2idx)
    _logger.info("")
    _logger.info("3. 误报分析（False Positives）")
    _logger.info("  最常被误报的 Subclass Top-20：")
    _logger.info(f"  {'Subclass':<12}  {'误报次数':>10}")
    _logger.info(f"  {'─' * 28}")
    for lb, cnt in fp_analysis["top_fp"]:
        _logger.info(f"  {lb:<12}  {cnt:>10,}")
    _logger.info("")
    _logger.info("  误报标签的 sigmoid 分数分布：")
    for bucket, cnt in sorted(fp_analysis["score_distribution"].items()):
        _logger.info(f"    {bucket}  {cnt:>8,} 个")

    # ── 4. 混淆对分析 ────────────────────────────────────────────
    confusion_pairs = analyze_confusion_pairs(results)
    _logger.info("")
    _logger.info("4. 最常见混淆对（漏报 → 误报）Top-20")
    _logger.info(f"  {'漏报':^12}  {'误报':^12}  {'次数':>8}  同Section")
    _logger.info(f"  {'─' * 45}")
    for (fn, fp), cnt in confusion_pairs:
        same = "★" if fn[0] == fp[0] else " "
        _logger.info(f"  {fn:<12}  {fp:<12}  {cnt:>8,}  {same}")
    _logger.info("  ★ = 同 Section 内的混淆（语义最相近）")

    # ── 5. 典型错误示例 ──────────────────────────────────────────
    _logger.info("")
    _logger.info("5. 典型错误示例（每类各 5 条）")
    for key, desc in [("fn_only", "漏报"), ("fp_only", "误报"), ("fn_fp", "漏+误报")]:
        group = buckets[key][:5]
        if not group:
            continue
        _logger.info("")
        _logger.info(f"  ── {desc} ──")
        for r in group:
            true_set = set(r["true_labels"])
            pred_set = set(r["pred_labels"])
            missed   = sorted(true_set - pred_set)
            spurious = sorted(pred_set - true_set)

            missed_with_score = [
                f"{lb}(p={r['probs'][label2idx[lb]]:.2f})" if lb in label2idx else lb
                for lb in missed
            ]
            spurious_with_score = [
                f"{lb}(p={r['probs'][label2idx[lb]]:.2f})" if lb in label2idx else lb
                for lb in spurious
            ]
            _logger.info(f"  [{r['patent_id']}]")
            _logger.info(f"    true    = {sorted(r['true_labels'])}")
            _logger.info(f"    pred    = {sorted(r['pred_labels'])}")
            if missed_with_score:
                _logger.info(f"    漏报(FN)= {missed_with_score}")
            if spurious_with_score:
                _logger.info(f"    误报(FP)= {spurious_with_score}")

    _logger.info("")
    _logger.info("=" * 65)

    # ── 保存 JSON 摘要 ───────────────────────────────────────────
    summary = {
        "error_type_distribution": {
            k: {"count": len(v), "ratio": round(len(v) / n, 4)}
            for k, v in buckets.items()
        },
        "false_negative_analysis": {
            "top_fn_classes":     fn_analysis["top_fn"],
            "score_distribution": fn_analysis["score_distribution"],
        },
        "false_positive_analysis": {
            "top_fp_classes":     fp_analysis["top_fp"],
            "score_distribution": fp_analysis["score_distribution"],
        },
        "top_confusion_pairs": [
            {"fn": fn, "fp": fp, "count": cnt, "same_section": fn[0] == fp[0]}
            for (fn, fp), cnt in confusion_pairs
        ],
        "sample_errors": {
            key: [
                {
                    "patent_id": r["patent_id"],
                    "true":      r["true_labels"],
                    "pred":      r["pred_labels"],
                    "fn":        sorted(set(r["true_labels"]) - set(r["pred_labels"])),
                    "fp":        sorted(set(r["pred_labels"]) - set(r["true_labels"])),
                }
                for r in buckets[key][:20]
            ]
            for key in ["fn_only", "fp_only", "fn_fp"]
        },
    }

    out_path = out_dir / "error_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _logger.info(f"详细分析已保存 → {out_path}")
    return summary


# ════════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="PatentBERT Subclass 基线错误分析")
    p.add_argument("--checkpoint-dir", default="./checkpoints")
    p.add_argument("--vocab-path",     default="./vocab.json")
    p.add_argument("--data-dir",       default="../data/uspto70k")
    p.add_argument("--test-file",      default="test.csv")
    p.add_argument("--batch-size",     type=int,   default=64)
    p.add_argument("--threshold",      type=float, default=None)
    p.add_argument("--output-dir",     default=".logs/error_analysis_output")
    p.add_argument("--log-dir",        default="./logs")
    args = p.parse_args()

    # 先执行评估（写 evaluate_*.log），收集 results
    from evaluate import evaluate
    from dataset import load_vocab

    _, results = evaluate(
        checkpoint_dir=args.checkpoint_dir,
        vocab_path=args.vocab_path,
        data_dir=args.data_dir,
        test_file=args.test_file,
        batch_size=args.batch_size,
        threshold=args.threshold,
        log_dir=args.log_dir,
    )

    # 重新配置 root logger → error_analysis_*.log，与评估日志分开
    setup_logger(args.log_dir)
    _, label2idx, idx2label = load_vocab(args.vocab_path)
    # BUG-FIX #9: run_analysis 不再接收 log_dir
    run_analysis(results, label2idx, idx2label, args.output_dir)
