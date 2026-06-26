from typing import List


def format_invention_points(invention_points: list) -> str:
    """
    格式化发明点列表为 Prompt 中的可读文本。

    示例输出：
      1. [claim_1] Treatment regimen for rosacea using sequential application ...
      2. [claim_9] Kit comprising outer package with individual containers ...
    """
    if not invention_points:
        return "  (none extracted)"
    lines = []
    for i, pt in enumerate(invention_points, 1):
        lines.append(f"  {i}. [{pt['source']}] {pt['text']}")
    return "\n".join(lines)


def format_additional_points(additional_points: list, max_points: int = 10) -> str:
    """
    格式化附加发明点，按 priority 排序，取前 max_points 条。
    """
    if not additional_points:
        return "  (none)"
    sorted_pts = sorted(additional_points, key=lambda x: x.get("priority", 9))
    selected = sorted_pts[:max_points]
    lines = []
    for i, pt in enumerate(selected, 1):
        lines.append(f"  {i}. [{pt['source']}] {pt['text']}")
    return "\n".join(lines)


def format_keywords(keywords: List[str], max_count: int = 20) -> str:
    """将关键词列表格式化为逗号分隔字符串。"""
    return ", ".join(keywords[:max_count]) if keywords else "(none)"


def format_classes_list(section_id: str, cpc_classes: dict) -> str:
    """
    将某 Section 下的所有 Class 格式化为 Prompt 中的列表。

    示例输出：
      A01 — Agriculture; Forestry; Animal husbandry; Hunting; Trapping; Fishing
      A21 — Baking; Edible doughs; Malt
    """
    lines = []
    for class_id, class_desc in cpc_classes[section_id].items():
        lines.append(f"  {class_id} — {class_desc}")
    return "\n".join(lines)
