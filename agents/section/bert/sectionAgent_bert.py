"""
/agents/section/bert/sectionAgent_bert.py

基于微调 PatentBERT 的 Section 排序 Agent

推理策略：
  返回得分最高的前 top_k 个 Section，由下游 class_agent 逐个处理。

  Section Y 的处理方式：
    Y 部（新兴技术/跨域交叉引用）在语义上属于"附加标签"而非独立技术领域，
    BERT 无法可靠区分，因此默认从排名中剔除（exclude_y=True）。
    Y 部由独立的 LLM Agent 判断后追加到输出中。

  exclude_y=True 时的 Top-K 含义：
    从 A-H 共 8 个 Section 中选取前 top_k 个，不含 Y。
    top_k 默认值需根据重新评估结果确认（排除 Y 后 A-H 的 Recall 曲线会变化）。
"""

import json
from pathlib import Path
from typing import Optional
import torch
from transformers import BertTokenizer

from graph.state import PatentState
from agents.section.bert.model import PatentSectionClassifier
from agents.section.bert.dataset import SECTION_LABELS, NUM_LABELS


# ── 模块级单例 ─────────────────────────────────────────────────────
_model : Optional[PatentSectionClassifier] = None
_tokenizer = None
_config : Optional[dict] = None
_device : Optional[str]  = None


def _load_model(checkpoint_dir: str):
    """懒加载模型。首次调用时从磁盘加载，后续调用直接复用。"""
    global _model, _tokenizer, _config, _device

    # 如果模型已经加载，直接复用
    if _model is not None:
        return

    ckpt_dir = Path(checkpoint_dir)
    config_path = ckpt_dir / "config.json"
    model_path  = ckpt_dir / "best_model.pt"

    if not config_path.exists():
        raise FileNotFoundError(
            f"[section_agent_bert] Config not found: {config_path}\n"
            "Please run `python -m bert_section2/train.py` first."
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"[section_agent_bert] Model weights not found: {model_path}\n"
            "Please run `python -m bert_section2/train.py` first."
        )
    with open(config_path, "r", encoding="utf-8") as f:
        _config = json.load(f)

    _device    = "cuda" if torch.cuda.is_available() else "cpu"
    
    _tokenizer = BertTokenizer.from_pretrained(_config["model_name"])
    
    _model = PatentSectionClassifier(
        model_name=_config["model_name"],
        num_labels=_config.get("num_labels", NUM_LABELS),
    ).to(_device)
    _model.load_state_dict(torch.load(model_path, map_location=_device))
    _model.eval()

    print(f"[section_agent] Model loaded | device={_device} | classifier_init=orthogonal")


def _predict_sections(
    text: str,
    exclude_y: bool = True,
) -> tuple[list[str], dict[str, float]]:
    """
    对单条文本推理，返回 Section 的得分排名。

    模型在训练阶段的目标是排序（真实标签靠前），因此推理直接输出完整排名，
    不在模型层做截断——由下游（class_agent）按需取前 K 个。

    Args:
        text      : 拼接后的专利文本（title + abstract）
        exclude_y : 是否从排名中剔除 Y 部。默认 True。
                    Y 部由 LLM Agent 单独判断，不参与 BERT 的 Top-K 选取。

    Returns:
        ranked_sections : 按 logit 得分降序排列的 Section 列表
                          exclude_y=True 时不含 Y，共 8 个；否则共 9 个
        section_scores  : 全部 9 个 Section 的原始概率值（含 Y，供调试和透传）
    """
    encoding = _tokenizer(
        text,
        max_length=_config.get("max_length", 512),
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    
    input_ids      = encoding["input_ids"].to(_device)
    attention_mask = encoding["attention_mask"].to(_device)
    with torch.no_grad():
        outputs = _model(input_ids=input_ids, attention_mask=attention_mask)

    probs = outputs["probs"][0].cpu().tolist()

    # 保留全部 9 个 Section 的得分，供调试和下游透传
    section_scores = {s: round(probs[i], 4) for i, s in enumerate(SECTION_LABELS)}

    # 排名时按需排除 Y：BERT 不负责 Y 部的判断
    rank_candidates = [s for s in SECTION_LABELS if not (exclude_y and s == "Y")]
    ranked_sections = sorted(rank_candidates, key=lambda s: section_scores[s], reverse=True)

    return ranked_sections, section_scores


def section_agent_bert(
    state: PatentState,
    checkpoint_dir: str = "./checkpoints",
    top_k: int = 4,
    exclude_y: bool = True,
) -> dict:
    """
    LangGraph node（与原 section_agent 接口完全一致）。

    输入:   state 中的 patent_json（使用 title + abstract）
    输出:   accepted_sections（前 top_k 个 Section，按置信度降序，默认不含 Y）
            section_scores（全部 9 个 Section 的原始概率，含 Y，供调试）
            processing_log
    Args:
        top_k     : 返回的 Section 数量，默认 4。
        exclude_y : 是否从 BERT 排名中剔除 Y 部，默认 True。
                    Y 部由下游 LLM Agent 单独判断后追加。
    """
    log = list(state.get("processing_log", []))

    patent   = state.get("patent_json", {})
    title    = patent.get("title", "").strip()
    abstract = patent.get("abstract", "").strip()
    app_num  = patent.get("application_number", "unknown")

    log.append(f"SectionAgent(BERT) started for patent: {app_num}")

    try:
        # 模型懒加载：首次调用时从磁盘加载，后续调用直接复用
        _load_model(checkpoint_dir)

        text = f"{title}. {abstract}" if title else abstract
        if not text.strip():
            log.append("WARNING [section_bert]: title and abstract both empty.")
            text = "patent"

        # 推理得到 Section 排名和得分（exclude_y=True 时排名不含 Y）
        ranked_sections, scores = _predict_sections(text, exclude_y=exclude_y)

        # 取前 top_k 个 Section 作为最终结果
        accepted = ranked_sections[:top_k]

        log.append(
            f"SectionAgent(BERT) completed: "
            f"exclude_y={exclude_y} | "
            f"top{top_k}={accepted} | "
            f"scores={ {s: scores[s] for s in accepted} }"
        )
    except Exception as e:
        raise RuntimeError(f"[section_agent_bert] {e}") from e

    return {
        "accepted_sections": accepted,
        "section_scores":    scores,
        "processing_log":    log,
    }