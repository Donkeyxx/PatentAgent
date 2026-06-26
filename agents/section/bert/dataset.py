"""
bert_section/dataset.py

从 USPTO-70K CSV 文件加载专利数据，构建 PyTorch Dataset。

【数据格式 — USPTO-70K CSV】
  列名：patent_id, title, abstract, claims, brief-desc, fig-desc, description, labels, num_labels
  labels 列为字符串化的 Python 列表，例如 "['A01C', 'B23K']"，
  其中每个 CPC 子类代码的首字母即对应 Section。

【输入文本策略】
  默认使用 title + abstract 拼接（与原方案一致，兼顾长度与信息密度）。
  可通过 text_fields 参数扩展，例如额外纳入 claims 或 brief-desc。

【数据集加载方式】
  1. 直接加载单个 CSV（自动按比例随机切分 train/val/test）：
       ds = USPTOPatentDataset("data/uspto70k/train.csv")
       train, val, test = split_dataset(ds)

  2. 加载预切分的三份 CSV（推荐，复现性更强）：
       train_ds, val_ds, test_ds = load_uspto70k_datasets("data/uspto70k/")

【软标签机制（保持不变）】
  原方案：独热/多热向量 [1,0,0,0,0,0,1,0,0]
  新方案：基于 Section 语义相似度的软标签
    - 真实命中的 Section 保持 1.0
    - 语义相近但未命中的 Section 获得小的正向权重（alpha * cosine_sim）
"""

import ast
from pathlib import Path

import pandas as pd
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset, random_split
from transformers import BertTokenizer


# ── CPC Section 标签定义 ───────────────────────────────────────────
# SECTION_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H", "Y"]
SECTION_LABELS = ["A", "B", "C", "D", "E", "F", "G", "H"]
NUM_LABELS = len(SECTION_LABELS)
LABEL2IDX = {label: i for i, label in enumerate(SECTION_LABELS)}

# USPTO-70K CSV 中的文本列名（可供 text_fields 参数选取）
AVAILABLE_TEXT_FIELDS = ["title", "abstract", "claims", "brief-desc", "fig-desc", "description"]

# 默认使用的文本列（title + abstract 拼接，信息密度高且长度可控）
DEFAULT_TEXT_FIELDS = ["title", "abstract"]


# ── 标签编码工具函数 ──────────────────────────────────────────────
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
        # 将字符串形式的 Python 字面量转换为实际的 Python 对象
        result = ast.literal_eval(labels_str)
        if isinstance(result, list):
            return [str(c).strip() for c in result if c]
        elif isinstance(result, str):
            return [result.strip()] if result.strip() else []
    except (ValueError, SyntaxError):
        # 兜底：直接当作单个代码处理
        return [labels_str] if labels_str else []
    return []


def labels_to_multihot(sections: List[str]) -> torch.Tensor:
    """将 Section 列表转为 9 维多热向量（向后兼容保留）。"""
    vec = torch.zeros(NUM_LABELS, dtype=torch.float32)
    for s in sections:
        if s in LABEL2IDX:
            vec[LABEL2IDX[s]] = 1.0
    return vec


def labels_to_soft_semantic(
    sections: List[str],
    sim_matrix: torch.Tensor,
    alpha: float = 0,
) -> torch.Tensor:
    """
    将 Section 列表转为语义软标签向量。
    - 真实命中的 Section 标签为 1.0
    - 未命中但语义相近的 Section 获得 alpha * sim(active, j) 的软权重

    Args:
        sections   : 真实命中的 Section 列表，如 ['A', 'G']
        sim_matrix : (9, 9) 余弦相似度矩阵
        alpha      : 软标签强度（0.0 = 退化为多热，建议 0.10~0.20）

    Returns:
        soft_label : (9,) float32 张量，值域 [0, 1]
    """
    hard = labels_to_multihot(sections)

    if alpha == 0.0 or not sections:
        return hard

    soft = hard.clone()
    active_indices = [LABEL2IDX[s] for s in sections if s in LABEL2IDX]

    for j in range(NUM_LABELS):
        if hard[j] > 0:
            continue
        max_sim = max(sim_matrix[i, j].item() for i in active_indices)
        soft[j] = alpha * max(0.0, max_sim)

    return soft.clamp(0.0, 1.0)


# ── 核心 Dataset 类 ───────────────────────────────────────────────
class USPTOPatentDataset(Dataset):
    """
    从 USPTO-70K CSV 文件构建 Section 分类数据集。

    CSV 列名：patent_id, title, abstract, claims, brief-desc,
              fig-desc, description, labels, num_labels

    每条样本返回：
        input_ids       : (max_length,)  tokenized后的输入文本
        attention_mask  : (max_length,)
        labels          : (9,)           语义软标签（或多热）
        patent_id       : str            专利 ID（用于溯源）

    Args:
        csv_path      : CSV 文件路径
        tokenizer_name: HuggingFace tokenizer 名称
        max_length    : 输入序列最大长度（默认 512）
        text_fields   : 拼接为输入文本的列名列表，默认 ["title", "abstract"]
                        可扩展为 ["title", "abstract", "claims"] 等
        sim_matrix    : (9, 9) Section 余弦相似度矩阵；传入则启用软标签
        soft_alpha    : 软标签强度（0.0 = 多热）
    """

    def __init__(
        self,
        csv_path: str,
        tokenizer_name: str = "anferico/bert-for-patents",
        max_length: int = 512,
        text_fields: Optional[List[str]] = None,
        sim_matrix: Optional[torch.Tensor] = None,
        soft_alpha: float = 0.0,
    ):
        self.max_length  = max_length
        self.text_fields = text_fields if text_fields is not None else DEFAULT_TEXT_FIELDS
        self.sim_matrix  = sim_matrix if (sim_matrix is not None and soft_alpha > 0) else None
        self.soft_alpha  = soft_alpha
        self.tokenizer   = BertTokenizer.from_pretrained(tokenizer_name)

        # 验证 text_fields 合法性
        for field in self.text_fields:
            if field not in AVAILABLE_TEXT_FIELDS:
                raise ValueError(
                    f"Unknown text_field '{field}'. "
                    f"Available: {AVAILABLE_TEXT_FIELDS}"
                )

        self.samples: List[dict] = []
        self._load_csv(csv_path)

        label_mode = f"soft(alpha={soft_alpha})" if self.sim_matrix is not None else "multi-hot"
        print(
            f"[USPTOPatentDataset] Loaded {len(self.samples)} samples "
            f"from '{csv_path}' | "
            f"text_fields={self.text_fields} | "
            f"max_length={max_length} | labels={label_mode}"
        )
        self._print_label_distribution()

    def _load_csv(self, csv_path: str):
        """
        用 pandas 读取 USPTO-70K CSV，过滤无效行，构建 self.samples 列表。

        每条 sample 为：
            {
                "text":       str,        # 拼接后的输入文本
                "sections":   List[str],  # Section 字母列表（去重、排序）
                "patent_id":  str,        # 专利 ID
                "cpc_codes":  List[str],  # 原始 CPC 子类代码列表
            }
        """
        p = Path(csv_path)
        if not p.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        # pandas 读取不受字段长度限制，自动处理超长文本列（claims/description）
        df = pd.read_csv(
                p,
                dtype=str,
                # on_bad_lines="skip",      # 跳过解析失败的行，而不是直接报错崩溃
                # engine="python",          # Python 引擎对不规范 CSV 容错性更强
            ).fillna("")

        # 检查必要列是否存在
        required_cols = {"patent_id", "labels"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(
                f"CSV missing required columns: {missing}. "
                f"Found: {list(df.columns)}"
            )

        # 检查 text_fields 中的列是否存在
        missing_text = [c for c in self.text_fields if c not in df.columns]
        if missing_text:
            raise ValueError(
                f"text_fields {missing_text} not found in CSV columns {list(df.columns)}"
            )

        skip_reasons = {
            "no_labels":   0,
            "no_sections": 0,
            "no_text":     0,
            "parse_error": 0,
        }

        for _, row in df.iterrows():
            try:
                # ── 解析 labels → sections ──────────────────────
                cpc_codes = parse_labels_column(row["labels"])
                if not cpc_codes:
                    skip_reasons["no_labels"] += 1
                    continue

                sections = extract_sections_from_cpc_codes(cpc_codes)
                if not sections:
                    skip_reasons["no_sections"] += 1
                    continue

                # ── 构造输入文本（按 text_fields 拼接）──────────
                text_parts = [row[f].strip() for f in self.text_fields if row[f].strip()]
                if not text_parts:
                    skip_reasons["no_text"] += 1
                    continue

                self.samples.append({
                    "text":      ". ".join(text_parts),
                    "sections":  sections,
                    "patent_id": str(row["patent_id"]).strip(),
                    "cpc_codes": cpc_codes,
                })

            except Exception:
                skip_reasons["parse_error"] += 1
                continue

        skipped = sum(skip_reasons.values())
        if skipped > 0:
            print(
                f"[USPTOPatentDataset] Skipped {skipped} rows — "
                + ", ".join(f"{k}={v}" for k, v in skip_reasons.items() if v > 0)
            )

    def _print_label_distribution(self):
        """统计每个 Section 标签的样本数量并打印分布。"""
        counts = {s: 0 for s in SECTION_LABELS}
        for sample in self.samples:
            for s in sample["sections"]:
                counts[s] += 1

        print("[Label Distribution]")
        total = max(len(self.samples), 1)
        for s in SECTION_LABELS:
            bar = "█" * (counts[s] * 30 // total)
            pct = counts[s] / total * 100
            print(f"  {s}: {counts[s]:>6} ({pct:5.1f}%)  {bar}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        encoding = self.tokenizer(
            sample["text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        if self.sim_matrix is not None:
            labels = labels_to_soft_semantic(
                sample["sections"],
                self.sim_matrix,
                alpha=self.soft_alpha,
            )
        else:
            labels = labels_to_multihot(sample["sections"])

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),      # (max_length,)
            "attention_mask": encoding["attention_mask"].squeeze(0),  # (max_length,)
            "labels":         labels,                                  # (9,)
            "patent_id":      sample["patent_id"],
        }


# ── 数据集加载工厂函数 ────────────────────────────────────────────
def load_uspto70k_datasets(
    data_dir: str,
    train_filename: str = "train.csv",
    val_filename: str   = "dev.csv",
    test_filename: str  = "test.csv",
    tokenizer_name: str = "anferico/bert-for-patents",
    max_length: int     = 512,
    text_fields: Optional[List[str]] = None,
    sim_matrix: Optional[torch.Tensor] = None,
    soft_alpha: float = 0.0,
) -> Tuple[USPTOPatentDataset, USPTOPatentDataset, USPTOPatentDataset]:
    """
    从预切分的 USPTO-70K 目录加载 train / val / test 三个数据集。

    目录结构示例：
        uspto70k/
        ├── train.csv
        ├── dev.csv     ← val_filename 默认为 dev.csv
        └── test.csv
    Args:
        data_dir      : CSV 文件所在目录
        train_filename: 训练集文件名（默认 train.csv）
        val_filename  : 验证集文件名（默认 dev.csv）
        test_filename : 测试集文件名（默认 test.csv）
    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    base = Path(data_dir)
    kwargs = dict(
        tokenizer_name=tokenizer_name,
        max_length=max_length,
        text_fields=text_fields,
        sim_matrix=sim_matrix,
        soft_alpha=soft_alpha,
    )

    datasets = {}
    for split, filename in [
        ("train", train_filename),
        ("val",   val_filename),
        ("test",  test_filename),
    ]:
        csv_path = base / filename
        if not csv_path.exists():
            raise FileNotFoundError(
                f"[load_uspto70k_datasets] '{split}' file not found: {csv_path}\n"
                f"  Expected files: {train_filename}, {val_filename}, {test_filename} "
                f"under '{data_dir}'"
            )
        datasets[split] = USPTOPatentDataset(str(csv_path), **kwargs)

    print(
        f"[load_uspto70k_datasets] "
        f"train={len(datasets['train'])} | "
        f"val={len(datasets['val'])} | "
        f"test={len(datasets['test'])}"
    )
    return datasets["train"], datasets["val"], datasets["test"]


# ── 数据集随机切分（单文件场景） ──────────────────────────────────
def split_dataset(
    dataset: USPTOPatentDataset,
    train_ratio: float = 0.8,
    val_ratio: float   = 0.1,
    seed: int          = 42,
) -> Tuple:
    """
    将单个数据集随机划分为 train / val / test，默认比例 80% / 10% / 10%。

    【注意】优先使用 load_uspto70k_datasets() 加载预切分数据集。
    本函数仅用于单个 CSV 的快速实验场景。
    """
    total   = len(dataset)
    n_train = int(total * train_ratio)
    n_val   = int(total * val_ratio)
    n_test  = total - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = random_split(
        dataset,
        [n_train, n_val, n_test],
        generator=generator,
    )

    print(
        f"[split_dataset] train={len(train_set)} | "
        f"val={len(val_set)} | test={len(test_set)}"
    )
    return train_set, val_set, test_set


# ── 向后兼容别名 ──────────────────────────────────────────────────
# 旧代码使用 PatentSectionDataset 的地方可直接替换为 USPTOPatentDataset
PatentSectionDataset = USPTOPatentDataset