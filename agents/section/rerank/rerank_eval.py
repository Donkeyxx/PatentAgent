"""
bert_section/rerank_eval.py

用 BAAI/bge-reranker-large 零样本评估 USPTO-70K 测试集的 Section 排序质量。

原理（Cross-encoder）：
  将每条专利文本与每个 Section 描述拼接，送入同一个 BERT 进行完整 cross-attention：
    输入：[CLS] patent_text [SEP] section_description [SEP]
    输出：单个相关性 logit
  9 个 Section 各产生一个 logit，按降序排列即为排名。
  与双塔方案不同，patent 和 section 的每个 token 之间都有 attention 交互，
  完全规避了 BERT 各向异性问题。

评估指标：
  严格 Top-K Recall：一条专利的【所有】真实 Section 都出现在前 K 名，才算命中。
  核心目标：Top-3 Recall ≥ 95%

用法：
    cd patent_agent_v3
    python -m bert_section.rerank_eval
    python -m bert_section.rerank_eval --data-dir data/uspto70k --max-samples 1000
    python rerank_eval.py --max-samples 100 --batch-size 16
"""

import argparse
import ast
import time
from pathlib import Path
from typing import List

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer



SECTION_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "Y"]
NUM_LABELS = len(SECTION_LABELS)
LABEL2IDX = {label: i for i, label in enumerate(SECTION_LABELS)}


def extract_sections_from_cpc_codes(cpc_codes: List[str]) -> List[str]:
    """
    从 CPC 子类代码列表中提取 Section 字母列表，并去重。

    例：['A01C', 'A23B', 'B65D'] → ['A', 'B']

    Args:
        cpc_codes : CPC 子类代码列表（如 'A01C'）

    Returns:
        去重后的 Section 字母列表（按 SECTION_LABELS 顺序）
    """
    seen = set()
    for code in cpc_codes:
        if code and len(code) >= 1:
            sec = code[0].upper()
            if sec in LABEL2IDX:
                seen.add(sec)
    # 按照 SECTION_LABELS 顺序排列，保证确定性
    return [s for s in SECTION_LABELS if s in seen]

def parse_labels_column(labels_str: str) -> List[str]:
    """
    将 CSV 中 labels 列的字符串解析为 CPC 子类代码列表。

    支持格式：
        "['A01C']"          → ['A01C']
        "['A01C', 'B23K']"  → ['A01C', 'B23K']
        "A01C"              → ['A01C']    （纯字符串兜底）

    Args:
        labels_str : CSV 中 labels 列的原始字符串

    Returns:
        CPC 子类代码列表
    """
    labels_str = labels_str.strip()
    if not labels_str:
        return []
    try:
        result = ast.literal_eval(labels_str)
        if isinstance(result, list):
            return [str(c).strip() for c in result if c]
        elif isinstance(result, str):
            return [result.strip()] if result.strip() else []
    except (ValueError, SyntaxError):
        # 兜底：直接当作单个代码处理
        return [labels_str] if labels_str else []
    return []


# ── 配置 ───────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "model_name":  "BAAI/bge-reranker-large",
    "data_dir":    "../data/uspto70k",
    "test_file":   "test.csv",
    "text_fields": ["title", "abstract"],
    "max_length":  512,
    "batch_size":  64,    # 每次送入模型的 (patent, section) 配对数
                          # 9 个 Section × N 条专利，建议 64 的整数倍
    "max_samples": None,  # None = 跑完整个测试集；设整数可快速验证
    "device":"cuda" if torch.cuda.is_available() else "cpu",
}



# 数据加载
def load_test_samples(
    data_dir: str,
    test_file: str,
    text_fields: list[str],
    max_samples: int | None,
) -> list[dict]:
    """
    从测试集 CSV 加载样本，返回 list of dict：
        {"patent_id": str, "text": str, "sections": list[str]}
    """
    csv_path = Path(data_dir) / test_file
    if not csv_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str).fillna("")

    if max_samples is not None:
        df = df.head(max_samples)

    samples = []
    skipped = 0
    for _, row in df.iterrows():
        cpc_codes = parse_labels_column(row.get("labels", ""))
        sections  = extract_sections_from_cpc_codes(cpc_codes)
        if not sections:
            skipped += 1
            continue

        parts = [row[f].strip() for f in text_fields if row.get(f, "").strip()]
        if not parts:
            skipped += 1
            continue

        samples.append({
            "patent_id": str(row.get("patent_id", "")),
            "text":      ". ".join(parts),
            "sections":  sections,
        })

    print(
        f"[load_test_samples] Loaded {len(samples)} samples "
        f"(skipped {skipped}) from '{csv_path}'"
    )
    return samples


# ══════════════════════════════════════════════════════════════════
# 推理
def build_pairs(patent_text: str) -> list[tuple[str, str]]:
    """为一条专利构造与 9 个 Section 的配对列表，顺序与 SECTION_LABELS 一致。"""
    return [(patent_text, SECTION_DESCRIPTIONS[s]) for s in SECTION_LABELS]




@torch.no_grad()
def score_pairs_batch(
    model,
    tokenizer,
    pairs: list[tuple[str, str]],
    max_length: int,
    device: str,
) -> list[float]:
    """
    批量对 (query, passage) 配对打分，返回原始 logit 列表。

    bge-reranker 输出单个 logit（未经 sigmoid），值越大相关性越高。
    同一条专利的 9 个 logit 之间只需比大小，无需转为概率。
    """
    enc = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    logits = model(**enc).logits.squeeze(-1)  # (batch,)
    return logits.cpu().tolist()


def rank_sections(scores: list[float]) -> list[str]:
    """将 9 个 Section 的 logit 按降序排列，返回 Section 字母列表。"""
    ranked = sorted(
        zip(SECTION_LABELS, scores),
        key=lambda x: x[1],
        reverse=True,
    )
    return [s for s, _ in ranked]


# ══════════════════════════════════════════════════════════════════
# 评估指标
# ══════════════════════════════════════════════════════════════════
def strict_topk_recall(
    ranked_sections: list[str],
    true_sections:   list[str],
    k: int,
) -> bool:
    """严格 Top-K Recall：真实标签全部出现在前 K 名则返回 True，否则 False。"""
    topk_set  = set(ranked_sections[:k])
    true_set  = set(true_sections)
    return true_set.issubset(topk_set)


def compute_all_metrics(results: list[dict]) -> dict:
    """
    汇总所有样本的评估结果。

    results 每条为：
        {"ranked": list[str], "true": list[str], "scores": dict[str, float]}
    """
    n = len(results)
    if n == 0:
        return {}

    top1 = top2 = top3 = 0
    # 按真实标签数量分组统计 Top-3 Recall
    by_num_labels: dict[int, list[bool]] = {}

    for r in results:
        ranked = r["ranked"]
        true   = r["true"]
        n_true = len(true)

        hit1 = strict_topk_recall(ranked, true, k=1)
        hit2 = strict_topk_recall(ranked, true, k=2)
        hit3 = strict_topk_recall(ranked, true, k=3)

        top1 += hit1
        top2 += hit2
        top3 += hit3

        by_num_labels.setdefault(n_true, []).append(hit3)

    return {
        "n_samples":    n,
        "top1_recall":  top1 / n,
        "top2_recall":  top2 / n,
        "top3_recall":  top3 / n,
        "by_num_labels": {
            k: {
                "n":      len(v),
                "top3":   sum(v) / len(v),
            }
            for k, v in sorted(by_num_labels.items())
        },
    }


def print_report(metrics: dict, elapsed: float):
    """打印评估报告。"""
    n = metrics["n_samples"]
    print(f"\n{'='*60}")
    print(f"  BGE-Reranker-Large  Zero-Shot Evaluation")
    print(f"  Test samples : {n}")
    print(f"  Total time   : {elapsed:.1f}s  ({elapsed/n*1000:.1f} ms/patent)")
    print(f"{'='*60}")
    print(f"  {'Top-1 Recall (严格)':<28}  {metrics['top1_recall']:.4f}  "
          f"({metrics['top1_recall']*100:.2f}%)")
    print(f"  {'Top-2 Recall (严格)':<28}  {metrics['top2_recall']:.4f}  "
          f"({metrics['top2_recall']*100:.2f}%)")
    print(f"  {'Top-3 Recall (严格) ← 核心':<28}  {metrics['top3_recall']:.4f}  "
          f"({metrics['top3_recall']*100:.2f}%)")
    print(f"\n  按真实标签数量分组（Top-3 Recall）：")
    print(f"  {'标签数':>6}  {'样本数':>8}  {'Top-3 Recall':>14}")
    print(f"  {'─'*36}")
    for n_lbl, stat in metrics["by_num_labels"].items():
        print(
            f"  {n_lbl:>6}  {stat['n']:>8}  "
            f"{stat['top3']:>13.4f}  ({stat['top3']*100:.1f}%)"
        )
    print(f"{'='*60}\n")


# ══════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════

def evaluate(config: dict = None):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    device = cfg["device"]

    # ── 加载模型 ──────────────────────────────────────────────────
    print(f"\n[1/3] Loading {cfg['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model     = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_name"]
    ).to(device).eval()
    print(f"  Device: {device}")

    # ── 加载数据 ──────────────────────────────────────────────────
    print(f"\n[2/3] Loading test set...")
    samples = load_test_samples(
        data_dir    = cfg["data_dir"],
        test_file   = cfg["test_file"],
        text_fields = cfg["text_fields"],
        max_samples = cfg["max_samples"],
    )

    # ── 推理 & 评估 ───────────────────────────────────────────────
    print(f"\n[3/3] Scoring {len(samples)} patents × 9 Sections "
          f"(batch_size={cfg['batch_size']})...")

    results = []
    t0 = time.time()

    # 把所有 (patent, section) 配对平铺，批量送入模型
    # 每条专利 9 对，每 batch_size 对做一次 forward
    all_pairs   : list[tuple[str, str]] = []
    pair_to_idx : list[int] = []   # 每对属于第几条专利

    for idx, sample in enumerate(samples):
        pairs = build_pairs(sample["text"])
        all_pairs.extend(pairs)
        pair_to_idx.extend([idx] * len(SECTION_LABELS))

    # 分批打分
    all_scores: list[float] = []
    bar = tqdm(
        range(0, len(all_pairs), cfg["batch_size"]),
        desc="  Scoring",
        unit="batch",
        dynamic_ncols=True,
    )
    for start in bar:
        batch = all_pairs[start : start + cfg["batch_size"]]
        scores = score_pairs_batch(
            model, tokenizer, batch,
            max_length=cfg["max_length"],
            device=device,
        )
        all_scores.extend(scores)

    # 把打分结果重新按专利聚合
    n_sections = len(SECTION_LABELS)
    for idx, sample in enumerate(samples):
        start  = idx * n_sections
        scores = all_scores[start : start + n_sections]   # 9 个 logit

        score_dict    = dict(zip(SECTION_LABELS, scores))
        ranked        = rank_sections(scores)

        results.append({
            "patent_id": sample["patent_id"],
            "ranked":    ranked,
            "true":      sample["sections"],
            "scores":    score_dict,
        })

    elapsed = time.time() - t0

    # ── 报告 ──────────────────────────────────────────────────────
    metrics = compute_all_metrics(results)
    print_report(metrics, elapsed)

    # 打印若干失败案例（Top-3 未全覆盖的样本）便于分析
    failures = [
        r for r in results
        if not strict_topk_recall(r["ranked"], r["true"], k=3)
    ]
    if failures:
        print(f"  Top-3 失败案例（前 5 条）：")
        for r in failures[:5]:
            top3 = r["ranked"][:3]
            print(
                f"    patent_id={r['patent_id']:<12}  "
                f"true={r['true']}  top3={top3}  "
                f"missed={sorted(set(r['true']) - set(top3))}"
            )
        print()

    return metrics, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Zero-shot Section ranking with bge-reranker-large"
    )
    parser.add_argument("--model",       default=DEFAULT_CONFIG["model_name"])
    parser.add_argument("--data-dir",    default=DEFAULT_CONFIG["data_dir"])
    parser.add_argument("--test-file",   default=DEFAULT_CONFIG["test_file"])
    parser.add_argument("--max-samples", type=int, default=None,
                        help="只评估前 N 条，不设则跑完整测试集")
    parser.add_argument("--batch-size",  type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--max-length",  type=int, default=DEFAULT_CONFIG["max_length"])
    args = parser.parse_args()

    evaluate({
        "model_name":  args.model,
        "data_dir":    args.data_dir,
        "test_file":   args.test_file,
        "max_samples": args.max_samples,
        "batch_size":  args.batch_size,
        "max_length":  args.max_length,
    })