"""
main.py — 对单条专利运行 pipeline（调试用）
用法:
    python main.py path/to/patent.json      # 使用指定文件
"""

import json
import sys
from pathlib import Path
from graph.pipeline import run_pipeline


def main():
    # 加载专利
    if len(sys.argv) > 1:
        json_path = Path(sys.argv[1])
    else:
        return
    
    print(f"Loading patent from: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        patent = json.load(f)

    # 运行 pipeline
    print(f"Running pipeline on: {patent.get('title', 'Unknown')}\n")
    result = run_pipeline(patent)

    # 打印结果
    print("─" * 50)
    print(f"Accepted Sections : {result['accepted_sections']}")
    print(f"Accepted Classes  : {result['accepted_classes']}")

    gt = patent.get("cpc_labels_subclasses", [])
    if gt:
        true_sections = sorted({s[0] for s in gt})
        true_classes  = sorted({s[:3] for s in gt})
        print(f"\nGround Truth Subclasses : {gt}")
        print(f"Ground Truth Sections   : {true_sections}")
        print(f"Ground Truth Classes    : {true_classes}")

        # 计算 recall
        pred_s = set(result["accepted_sections"])
        pred_c = set(result["accepted_classes"])
        sec_recall = len(set(true_sections) & pred_s) / len(true_sections)
        cls_recall = len(set(true_classes)  & pred_c) / len(true_classes)
        print(f"\nSection Recall : {sec_recall:.2f}")
        print(f"Class Recall   : {cls_recall:.2f}")

        missed_c = sorted(set(true_classes) - pred_c)
        if missed_c:
            print(f"Missed Classes : {missed_c}")

    print("\n─── Processing Log ───")
    for line in result["processing_log"]:
        print(f"  {line}")


if __name__ == "__main__":
    main()
