"""
agents/baseline/dataset.py
════════════════════════════════════════════════════════════════
PatentBERT Subclass 基线实验 —— 数据集模块

类别数量由训练集动态决定：遍历 train.csv，统计全部不重复的
CPC Subclass 代码，按字母序排列构成固定词表。
长尾类不过滤，由训练时的 pos_weight 补偿。
"""

import ast
import json
import logging
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer


DEFAULT_TEXT_FIELDS   = ["title", "abstract"]
AVAILABLE_TEXT_FIELDS = ["title", "abstract", "claims", "brief-desc", "fig-desc", "description"]

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════
# 标签解析
# ════════════════════════════════════════════════════════════════════

def parse_labels(labels_str: str) -> List[str]:
    """将 CSV labels 列原始字符串解析为 Subclass 代码列表。"""
    s = labels_str.strip()
    if not s:
        return []
    try:
        result = ast.literal_eval(s)
        if isinstance(result, list):
            return [str(x).strip() for x in result if x]
        return [str(result).strip()] if result else []
    except (ValueError, SyntaxError):
        return [s]


# ════════════════════════════════════════════════════════════════════
# 词表：遍历 train.csv 动态发现
# ════════════════════════════════════════════════════════════════════

def build_vocab(train_csv_path: str) -> Tuple[List[str], dict, dict, Counter]:
    """
    遍历训练集，统计全部不重复的 Subclass 代码。

    - 不做任何频次过滤，长尾类由 pos_weight 补偿
    - 按字母序排列，保证词表在相同数据集上的复现性

    Returns:
        labels    : 排好序的 Subclass 列表，长度即分类头输出维度
        label2idx : {subclass_code → int}
        idx2label : {int → subclass_code}
        counter   : 每个 Subclass 出现的专利数（用于分析）
    """
    df = pd.read_csv(train_csv_path, dtype=str).fillna("")

    counter: Counter = Counter()
    for s in df["labels"]:
        for code in set(parse_labels(s)):
            counter[code] += 1

    labels    = sorted(counter.keys())
    label2idx = {lb: i for i, lb in enumerate(labels)}
    idx2label = {i: lb for i, lb in enumerate(labels)}

    logger.info("遍历 train.csv 完成")
    logger.info(f"  训练集专利数    : {len(df):,}")
    logger.info(f"  唯一 Subclass 数: {len(labels)}  （分类头输出维度）")

    buckets = [("1–9", 1, 10), ("10–49", 10, 50), ("50–199", 50, 200), ("≥ 200", 200, int(1e9))]
    logger.info("  训练集频次分布：")
    for name, lo, hi in buckets:
        n = sum(1 for c in counter.values() if lo <= c < hi)
        logger.info(f"    {name:>8}: {n:>5} 个 Subclass")

    return labels, label2idx, idx2label, counter


def save_vocab(labels: List[str], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"词表已保存 → {path}  ({len(labels)} 类)")


def load_vocab(path: str) -> Tuple[List[str], dict, dict]:
    labels    = json.loads(Path(path).read_text(encoding="utf-8"))
    label2idx = {lb: i for i, lb in enumerate(labels)}
    idx2label = {i: lb for i, lb in enumerate(labels)}
    logger.info(f"词表已加载  ({len(labels)} 类)")
    return labels, label2idx, idx2label


# ════════════════════════════════════════════════════════════════════
# 多热编码
# ════════════════════════════════════════════════════════════════════

def to_multihot(subclasses: List[str], label2idx: dict, num_labels: int) -> torch.Tensor:
    vec = torch.zeros(num_labels, dtype=torch.float32)
    for sc in subclasses:
        if sc in label2idx:
            vec[label2idx[sc]] = 1.0
    return vec


# ════════════════════════════════════════════════════════════════════
# Dataset
# ════════════════════════════════════════════════════════════════════

class SubclassDataset(Dataset):
    """
    USPTO-70K CSV → Subclass 多标签分类 Dataset。

    每条样本：
        input_ids      : (max_length,)
        attention_mask : (max_length,)
        labels         : (N_class,)    多热向量
        patent_id      : str
        raw_labels     : List[str]     原始 Subclass 代码（用于评估）
    """

    def __init__(
        self,
        csv_path:       str,
        label2idx:      dict,
        tokenizer_name: str = "anferico/bert-for-patents",
        max_length:     int = 512,
        text_fields:    Optional[List[str]] = None,
    ):
        self.label2idx   = label2idx
        self.num_labels  = len(label2idx)
        self.max_length  = max_length
        self.text_fields = text_fields or DEFAULT_TEXT_FIELDS
        self.tokenizer   = BertTokenizer.from_pretrained(tokenizer_name)
        self.samples: List[dict] = []
        self._load(csv_path)

        logger.info(
            f"SubclassDataset | {Path(csv_path).name}: "
            f"{len(self.samples):,} 条  |  N_class={self.num_labels}"
        )
        # BUG-FIX #2: 空数据集时跳过，避免除零
        if self.samples:
            self._log_dist()

    def _load(self, csv_path: str):
        df = pd.read_csv(csv_path, dtype=str).fillna("")
        skipped = 0
        for _, row in df.iterrows():
            raw = parse_labels(row.get("labels", ""))
            if not raw:
                skipped += 1
                continue
            parts = [
                row[f].strip()
                for f in self.text_fields
                if f in df.columns and row.get(f, "").strip()
            ]
            if not parts:
                skipped += 1
                continue
            self.samples.append({
                "text":       ". ".join(parts),
                "raw_labels": raw,
                "patent_id":  str(row.get("patent_id", "")),
            })
        if skipped:
            logger.warning(f"跳过 {skipped} 条（无标签或无文本）")

    def _log_dist(self):
        # BUG-FIX #2: total > 0 已由调用方保证
        cnt   = Counter(len(s["raw_labels"]) for s in self.samples)
        total = len(self.samples)
        dist  = "  ".join(
            f"{n}标签:{cnt[n]/total*100:.0f}%"
            for n in sorted(cnt)
        )
        logger.info(f"  标签数分布: {dist}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s   = self.samples[idx]
        enc = self.tokenizer(
            s["text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         to_multihot(s["raw_labels"], self.label2idx, self.num_labels),
            "patent_id":      s["patent_id"],
            "raw_labels":     s["raw_labels"],
        }


# ════════════════════════════════════════════════════════════════════
# 工厂函数
# ════════════════════════════════════════════════════════════════════

def load_datasets(
    data_dir:       str,
    label2idx:      dict,
    tokenizer_name: str = "anferico/bert-for-patents",
    max_length:     int = 512,
    text_fields:    Optional[List[str]] = None,
    train_file:     str = "train.csv",
    val_file:       str = "dev.csv",
    test_file:      str = "test.csv",
) -> Tuple[SubclassDataset, SubclassDataset, SubclassDataset]:
    base   = Path(data_dir)
    kwargs = dict(
        label2idx=label2idx, tokenizer_name=tokenizer_name,
        max_length=max_length, text_fields=text_fields,
    )
    splits = {}
    for name, fname in [("train", train_file), ("val", val_file), ("test", test_file)]:
        p = base / fname
        if not p.exists():
            raise FileNotFoundError(f"{name} 文件不存在: {p}")
        splits[name] = SubclassDataset(str(p), **kwargs)
    return splits["train"], splits["val"], splits["test"]


# ════════════════════════════════════════════════════════════════════
# 正样本权重
# ════════════════════════════════════════════════════════════════════

def compute_pos_weight(
    dataset: SubclassDataset,
    device:  str   = "cpu",
    cap:     float = 100.0,
) -> torch.Tensor:
    """
    pos_weight[i] = (总样本数 - 正样本数) / 正样本数，上限 cap。
    cap=100 防止极稀有类别的梯度信号淹没其余类别。

    BUG-FIX #1: 直接遍历 dataset.samples 并手动调用 to_multihot，
    避免调用 __getitem__ 触发 tokenizer（原实现每条样本都跑完整
    tokenize，在大数据集上会消耗数十分钟）。
    """
    pos   = torch.zeros(dataset.num_labels)
    total = len(dataset.samples)

    for s in dataset.samples:
        pos += to_multihot(s["raw_labels"], dataset.label2idx, dataset.num_labels)

    pw = ((total - pos) / (pos + 1e-8)).clamp(max=cap)

    logger.info(f"compute_pos_weight  N={dataset.num_labels}  cap={cap}")
    for lo, hi in [(1, 5), (5, 20), (20, 50), (50, int(cap) + 1)]:
        n = ((pw >= lo) & (pw < hi)).sum().item()
        logger.info(f"  pos_weight [{lo:>4}, {hi:>4}): {n:>5} 个 Subclass")
    return pw.to(device)
