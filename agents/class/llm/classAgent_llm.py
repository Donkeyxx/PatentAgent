import json
import re
from graph.state import PatentState
from utils.llm_clients import client
from utils.prompt_formatters import (
    format_invention_points,
    format_additional_points,
    format_keywords,
    format_classes_list,
)
from config import CONFIG

CLASS_PROMPT = """\
You are a patent classification assistant. Your task is to identify which CPC \
Classes within a specific Section are relevant to a given patent.

=== PATENT INFORMATION ===

Title: {title}

Core Invention Points (from independent claims):
{invention_points}

Additional Points (from dependent claims and abstract):
{additional_points}

Technical Keywords: {keywords}

=== SECTION BEING EVALUATED ===

Section {section_id}: {section_description}

=== CLASSES IN THIS SECTION ===

{classes_list}

=== INSTRUCTIONS ===

Evaluate each class listed above. For each class, decide: INCLUDE or EXCLUDE.

⚠️ INCLUSION RULE: Include a class if ANY of the following is true:
   (a) The patent's PRODUCT or SUBSTANCE belongs to this class
   (b) The patent's PROCESS or METHOD is covered by this class
   (c) The patent's APPLICATION DOMAIN falls within this class
   (d) Any COMPONENT or MATERIAL in the patent is classified here
   (e) You are UNCERTAIN — when in doubt, INCLUDE

⚠️ EXCLUSION RULE: Only exclude a class if you are CERTAIN the patent
   has absolutely no connection to it.

Output JSON with this exact structure:
{{
  "class_decisions": {{
    "<class_id>": {{"decision": "INCLUDE", "reason": "<brief>"}},
    "<class_id>": {{"decision": "EXCLUDE", "reason": "<brief>"}}
  }},
  "accepted_classes": ["<class_id>", ...]
}}
"""

def _safe_json_parse(raw: str, log: list, ctx: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r"^```json\s*|\s*```$", "", raw.strip())
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            log.append(f"ERROR [{ctx}]: JSON parse failed — {e}. Raw[:300]: {raw[:300]}")
            return {}


def _parse_class_response(resp: dict, section_id: str, log: list) -> list:
    """
    从 LLM 响应中提取该 Section 的 accepted_classes。

    三层兜底：
      1. 直接读 accepted_classes 字段
      2. 从 class_decisions 重新计算
      3. 强制保留该 Section 前 N 个 Class（safety floor）
    """
    section_classes = list(CPC_CLASSES[section_id].keys())

    accepted = resp.get("accepted_classes", [])

    # 兜底 1：从 decisions 重新计算
    if not accepted:
        log.append(
            f"WARNING [class/{section_id}]: accepted_classes empty, computing from class_decisions."
        )
        decisions = resp.get("class_decisions", {})
        accepted = [
            c for c in section_classes
            if decisions.get(c, {}).get("decision", "").upper() == "INCLUDE"
        ]

    # 兜底 2：safety floor — SectionAgent 已判定该 Section 相关，ClassAgent 至少要选出一些
    if not accepted:
        floor = CONFIG["class_safety_floor"]
        log.append(
            f"ERROR [class/{section_id}]: no classes selected. "
            f"Forcing top-{floor} classes as safety floor."
        )
        accepted = section_classes[:floor]

    # 规范化：过滤非法 class_id
    accepted = [c for c in accepted if c in section_classes]

    return accepted


def class_agent(state: PatentState) -> PatentState:
    """
    LangGraph node.
    对每个 accepted_section 单独调用一次 LLM。
    输入:  accepted_sections, invention_points, additional_points, technical_keywords
    输出:  accepted_classes, class_scores
    """
    log = list(state.get("processing_log", []))
    all_accepted: list = []
    all_scores: dict = {}

    max_add = CONFIG["max_additional_points_in_class_prompt"]

    for section_id in state["accepted_sections"]:
        prompt = CLASS_PROMPT.format(
            title=state["patent_json"].get("title", ""),
            invention_points=format_invention_points(state["invention_points"]),
            additional_points=format_additional_points(
                state["additional_points"], max_points=max_add
            ),
            keywords=format_keywords(state["technical_keywords"]),
            section_id=section_id,
            section_description=CPC_SECTIONS[section_id],
            classes_list=format_classes_list(section_id, CPC_CLASSES),
        )

        response = deepseek_client.chat.completions.create(
            model=CONFIG["class_model"],
            messages=[{"role": "user", "content": prompt}],
            temperature=CONFIG["llm_temperature"],
            max_tokens=CONFIG["class_max_tokens"],
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content
        parsed = _safe_json_parse(raw, log, f"class/{section_id}")
        accepted = _parse_class_response(parsed, section_id, log)

        all_accepted.extend(accepted)

        # 记录每个 class 的 score（1.0=选中, 0.0=未选）
        section_classes = list(CPC_CLASSES[section_id].keys())
        for c in section_classes:
            all_scores[c] = 1.0 if c in accepted else 0.0

        log.append(f"ClassAgent [{section_id}]: accepted = {accepted}")

    return {
        **state,
        "accepted_classes": all_accepted,
        "class_scores": all_scores,
        "processing_log": log,
    }
