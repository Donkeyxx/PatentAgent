"""
scan_margin.py
══════════════════════════════════════════════════════════════════
在验证集（dev.csv）上扫描动态 K 策略的最优 margin 值。

动态 K 策略：
  - 始终选 Top-1
  - 后续 Section 的得分与 Top-1 差距 <= margin，则追加
  - 超过 margin 或达到 top_k_max 则停止

扫描目标：
  - 硬约束：严格 Recall >= recall_target（默认 95%）
  - 效率目标：平均输出 Section 数尽量小

用法：
    # 直接运行（在本文件所在目录下执行）
    cd patent_agent_v3/agents/section/bert
    python scan_margin.py

    # 作为包模块运行
    cd patent_agent_v3
    python -m agents.section.bert.scan_margin

    # 自定义参数
    python scan_margin.py --data-dir ../../../data/uspto70k --recall-target 0.95
"""

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import SECTION_LABELS, NUM_LABELS, load_uspto70k_datasets
from model import PatentSectionClassifier


# ══════════════════════════════════════════════════════════════════
#  收集验证集上所有样本的预测概率和真实标签
# ══════════════════════════════════════════════════════════════════
@torch.no_grad()
def collect_probs(
    model: PatentSectionClassifier,
    dataloader: DataLoader,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    
    model.eval()
    all_probs, all_labels = [], []
    for batch in tqdm(dataloader, desc="  Collecting probs", dynamic_ncols=True):
        outputs = model(
            input_ids = batch["input_ids"].to(device),
            attention_mask = batch["attention_mask"].to(device),
        )
        all_probs.append(outputs["probs"].cpu())
        all_labels.append(batch["labels"].cpu())
    return torch.cat(all_probs, dim=0), torch.cat(all_labels, dim=0)


# ══════════════════════════════════════════════════════════════════
# 动态 K 选取逻辑
# ══════════════════════════════════════════════════════════════════
def dynamic_select(
    probs: torch.Tensor,        # (N, 8)  已排除 Y 列
    margin: float,
    top_k_max: int,
) -> list[list[int]]:
    """
    对每条样本按 margin 动态选取 Section 索引列表
    Args:
        probs     : (N, num_sections) 概率张量，Y 列已在外部屏蔽
        margin    : 与 Top-1 分数差距的截断阈值
        top_k_max : 输出数量的硬性上限
    Returns:
        每条样本被选中的列索引列表，例如 [ [0, 2], [3], [1, 4], ...]
    """
    # 按得分降序排列各列索引，shape: (N, num_sections)
    sorted_idx = torch.argsort(probs, dim=1, descending=True)
    top1_scores = probs[torch.arange(len(probs)), sorted_idx[:, 0]]  # (N,)

    results = []
    for i in range(len(probs)):
        accepted = [sorted_idx[i, 0].item()]
        for rank in range(1, min(top_k_max, probs.shape[1])):
            col = sorted_idx[i, rank].item()
            if top1_scores[i].item() - probs[i, col].item() <= margin:
                accepted.append(col)
            else:
                break
        results.append(accepted)
    return results


# ══════════════════════════════════════════════════════════════════
# 对选取的单个 margin 进行指标评估
# ══════════════════════════════════════════════════════════════════
def evaluate_margin(
    probs: torch.Tensor,        # (N, num_sections)，Y 列已屏蔽
    labels: torch.Tensor,       # (N, num_sections)，Y 列已屏蔽
    margin: float,
    top_k_max: int,
) -> dict:
    """
    在给定 margin 下计算：
      - 严格 Recall：所有真实 Section 全部在预测集合中才算命中
      - 平均输出 Section 数
      - 输出数量分布（输出 1/2/3/... 个 Section 的样本占比）
    """
    n = len(probs)
    selected_per_sample = dynamic_select(probs, margin, top_k_max)

    hard_labels = (labels >= 0.5)   # (N, num_sections) bool

    hits         = 0
    total_output = 0
    output_dist  = {}   # {k: count}

    for i, selected_cols in enumerate(selected_per_sample):
        selected_set = set(selected_cols)
        true_set     = set(torch.where(hard_labels[i])[0].tolist())

        # 严格 Recall：true_set 是否完全包含在 selected_set 中
        if true_set.issubset(selected_set):
            hits += 1

        n_out = len(selected_cols)
        total_output += n_out
        output_dist[n_out] = output_dist.get(n_out, 0) + 1

    return {
        "margin":       margin,
        "recall":       hits / n,
        "avg_k":        total_output / n,
        "output_dist":  output_dist,
        "n_samples":    n,
    }


# ══════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════
def scan(
    data_dir: str   = "../../../data/uspto70k",
    checkpoint_dir: str  = "./checkpoints",
    recall_target: float = 0.95, # 严格 Recall 的硬性下限，默认 0.95
    top_k_max: int = 4, # 动态 K 的硬性上限，默认 4
    margins: list[float] = None, # 要扫描的 margin 列表；None 则使用内置默认值
): 
    import json
    if margins is None:
        # 从细粒度到粗粒度，覆盖 0.05 ~ 0.50 的范围
        margins = [round(x * 0.05, 2) for x in range(1, 11)]
        # 额外加几个常用的细粒度点
        margins = sorted(set(margins + [0.08, 0.12, 0.18, 0.22]))

    ckpt_dir = Path(checkpoint_dir)
    config_path = ckpt_dir / "config.json"
    model_path = ckpt_dir / "best_model.pt"

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device] {device}")
    print(f"[Config] recall_target={recall_target:.0%}  top_k_max={top_k_max}\n")

    # ── 加载验证集 ──────────────────────────────────────────────
    print("[1/3] 加载验证集 (dev.csv) ...")
    _, val_set, _ = load_uspto70k_datasets(
        data_dir=data_dir,
        tokenizer_name=cfg["model_name"],
        max_length=cfg["max_length"],
    )
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=0)

    # ── 加载模型 ────────────────────────────────────────────────
    print("\n[2/3] 加载模型 ...")
    model = PatentSectionClassifier(
        model_name=cfg["model_name"],
        num_labels=cfg.get("num_labels", NUM_LABELS),
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # ── 收集概率 ────────────────────────────────────────────────
    print("\n[3/3] 在验证集上收集预测概率 ...")
    all_probs, all_labels = collect_probs(model, val_loader, device)

    # # ── 屏蔽 Y 列 ───────────────────────────────────────────────
    # y_idx = SECTION_LABELS.index("Y")
    # has_y_n  = (all_labels[:, y_idx] >= 0.5).sum().item()
    # y_only_n = (
    #     ((all_labels >= 0.5).sum(dim=1) == 1) & (all_labels[:, y_idx] >= 0.5)
    # ).sum().item()
    # print(f"\n  [Y 部统计] 含 Y: {int(has_y_n)} 条  |  纯 Y（已剔除）: {int(y_only_n)} 条")

    # all_probs  = all_probs.clone();  all_probs[:, y_idx]  = 0.0
    # all_labels = all_labels.clone(); all_labels[:, y_idx] = 0.0

    # valid_mask = (all_labels >= 0.5).any(dim=1)
    # all_probs  = all_probs[valid_mask]
    # all_labels = all_labels[valid_mask]
    # print(f"  [Y 部统计] 过滤后有效样本: {all_probs.shape[0]} 条\n")

    # ── 固定 Top-K 基线（对比用）────────────────────────────────
    print("=" * 68)
    print("  固定 Top-K 基线（对比参考）")
    print("=" * 68)
    print(f"  {'K':<6}  {'严格 Recall':>12}  {'平均输出数':>10}")
    print(f"  {'─'*44}")
    for k in range(1, top_k_max + 2):
        # 固定 K 等价于 margin=∞，即取前 K 个
        res = evaluate_margin(all_probs, all_labels, margin=999.0, top_k_max=k)
        flag = "  ← 目标" if abs(res["recall"] - recall_target) < 0.01 or (
            k > 1 and res["recall"] >= recall_target
        ) else ""
        print(f"  Top-{k:<3}  {res['recall']:>12.4f}  {res['avg_k']:>10.3f}{flag}")
    print()

    # ── 动态 margin 扫描 ─────────────────────────────────────────
    print("=" * 68)
    print(f"  动态 K 扫描（top_k_max={top_k_max}，Recall 目标 ≥ {recall_target:.0%}）")
    print("=" * 68)
    print(f"  {'margin':<8}  {'严格 Recall':>12}  {'平均输出数':>10}  {'输出分布（1/2/3/4个）':>28}")
    print(f"  {'─'*66}")
    results = []
    best_result = None   # 满足 Recall 约束下，avg_k 最小的结果

    for margin in margins:
        res = evaluate_margin(all_probs, all_labels, margin, top_k_max)
        results.append(res)
        n  = res["n_samples"]
        dist = res["output_dist"]
        dist_str = "  ".join(
            f"{dist.get(k, 0)/n*100:>5.1f}%"
            for k in range(1, top_k_max + 1)
        )

        meets_target = res["recall"] >= recall_target
        marker = "  ✅" if meets_target else ""

        print(f"  {margin:<8.2f}  {res['recall']:>12.4f}  {res['avg_k']:>10.3f}  {dist_str}{marker}")

        # 在满足 Recall 约束的结果中，取 avg_k 最小的
        if meets_target:
            if best_result is None or res["avg_k"] < best_result["avg_k"]:
                best_result = res

    # ── 推荐结果 ─────────────────────────────────────────────────
    print()
    if best_result is None:
        print(f"  ⚠️  未找到满足 Recall ≥ {recall_target:.0%} 的 margin 值。")
        print(f"     建议：增大 top_k_max 或降低 recall_target 后重新扫描。")
    else:
        m = best_result["margin"]
        recall = best_result["recall"]
        avg_k = best_result["avg_k"]
        n = best_result["n_samples"]
        dist = best_result["output_dist"]

        # 对比固定 Top-K 的 avg_k
        fixed_topk_res = evaluate_margin(all_probs, all_labels, margin=999.0, top_k_max=top_k_max)
        saved_pct = (fixed_topk_res["avg_k"] - avg_k) / fixed_topk_res["avg_k"] * 100

        print("=" * 68)
        print("  🎯 推荐配置")
        print("=" * 68)
        print(f"  margin      = {m}")
        print(f"  top_k_max   = {top_k_max}")
        print(f"  严格 Recall = {recall:.4f}  ({recall*100:.2f}%)")
        print(f"  平均输出数  = {avg_k:.3f}  （固定 Top-{top_k_max} 为 {fixed_topk_res['avg_k']:.3f}）")
        print(f"  节省调用量  ≈ {saved_pct:.1f}%")
        print()
        print("  输出数量分布：")
        for k in range(1, top_k_max + 1):
            count = dist.get(k, 0)
            bar   = "█" * int(count / n * 40)
            print(f"    输出 {k} 个: {count:>6} 条  ({count/n*100:>5.1f}%)  {bar}")
        print("=" * 68)

    return results, best_result


# ══════════════════════════════════════════════════════════════════
# CLI 入口
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="动态 K margin 扫描 — SectionAgent(BERT)")
    parser.add_argument("--data-dir",       default="../../../data/uspto70k", help="USPTO-70K 数据集目录")
    parser.add_argument("--checkpoint-dir", default="./checkpoints",           help="BERT 检查点目录")
    parser.add_argument("--recall-target",  type=float, default=0.95,         help="严格 Recall 硬性下限（默认 0.95）")
    parser.add_argument("--top-k-max",      type=int,   default=4,            help="动态 K 的硬性上限（默认 4）")
    parser.add_argument("--margins", type=float, nargs="+", default=None,
        help="手动指定要扫描的 margin 列表，例如 --margins 0.05 0.10 0.15 0.20"
    )
    args = parser.parse_args()

    scan(
        data_dir = args.data_dir,
        checkpoint_dir = args.checkpoint_dir,
        recall_target = args.recall_target,
        top_k_max = args.top_k_max,
        margins = args.margins,
    )