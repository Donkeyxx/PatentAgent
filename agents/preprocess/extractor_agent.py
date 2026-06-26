"""
该模块是一个 LangGraph 节点，用于处理专利权利要求文本，完成以下任务：
    -> 1. 解析原始的专利权利要求，识别出每条权利要求的编号、文本以及依赖关系（引用了哪些其他权利要求）。
    -> 2. 将依赖关系建模为有向图，枚举所有从独立权利要求（无依赖）到最深层从属权利要求的技术路径（引用链）。
    -> 3. 对每条技术路径，调用大语言模型（LLM）进行语义融合——将链上碎片化的法律文本重组成一段通顺、自包含的技术方案描述，并提取关键词、评估不确定性。
    -> 4. 聚合所有路径的结果，输出到 PatentState 中供下游使用。
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from config import CONFIG
from graph.state import PatentState
from utils.llm_clients import client


# ==================== 1. 构建技术路径 =============================

# 从专利权利要求文本中逐条提取权利要求的编号和主体内容
CLAIM_EXTRACT_PATTERN = re.compile(
    r"(?ms)^\s*(\d+)\s*[\.)]\s*(.+?)(?=^\s*\d+\s*[\.)]\s*|\Z)"
)

# 识别从属权利要求的引用关系
DEPENDENCY_SEGMENT_PATTERN = re.compile(
    r"\b(?:according\s+to|as\s+(?:defined|recited|claimed)\s+in|of|in)\s+"
    r"(?:any\s+one\s+of\s+)?claims?\s+([0-9,\s\-toandorthrough]+)",
    re.IGNORECASE,
)

# 区间写法："1-3"、"1 to 3"、"1 through 3"。
RANGE_PATTERN = re.compile(r"(\d+)\s*(?:-|to|through)\s*(\d+)", re.IGNORECASE)

# 单数字提取：用于从引用片段中提取离散 claim 编号。
NUMBER_PATTERN = re.compile(r"\b(\d+)\b")


def _sort_claim_numbers(claim_nums: list[str]) -> list[str]:
    """将 claim 编号按数字升序排序；异常值会被排到后面。"""

    def key_fn(x: str) -> tuple[int, Any]:
        return (0, int(x)) if x.isdigit() else (1, x)

    return sorted(claim_nums, key=key_fn)


def _expand_dependency_numbers(segment: str) -> list[str]:
    """
    将依赖片段中的 claim 引用展开为编号列表。
    例如：
    - "1-3" -> ["1", "2", "3"]
    - "1, 3 and 5" -> ["1", "3", "5"]
    - "1 to 3 and 7" -> ["1", "2", "3", "7"]
    """
    if not segment:
        return []

    refs: list[str] = []

    # 先展开区间，避免后续提取单数字时丢失范围语义。
    for start_s, end_s in RANGE_PATTERN.findall(segment):
        start = int(start_s)
        end = int(end_s)
        if start <= end:
            refs.extend(str(i) for i in range(start, end + 1))
        else:
            # 对反向范围做容错（如 "3-1"），统一按升序展开。
            refs.extend(str(i) for i in range(end, start + 1))

    # 再提取所有离散数字，和区间展开结果合并后去重。
    refs.extend(NUMBER_PATTERN.findall(segment))

    deduped: list[str] = []
    seen: set[str] = set()
    for item in refs:
        if item not in seen:
            deduped.append(item)
            seen.add(item)

    return deduped


def parse_and_classify_claims(text: str) -> dict[str, dict[str, Any]]:
    """使用正则解析英文权利要求，并识别每条 claim 的依赖列表。"""
    matches = CLAIM_EXTRACT_PATTERN.findall(text or "")
    claims_info: dict[str, dict[str, Any]] = {}

    for claim_num, raw_content in matches:
        claim_content = raw_content.strip()

        # 一条 claim 内可能包含多个依赖片段（例如主句+从句分别提及不同引用）。
        dependency_segments = DEPENDENCY_SEGMENT_PATTERN.findall(claim_content)

        depends_on: list[str] = []
        seen: set[str] = set()
        for segment in dependency_segments:
            for dep in _expand_dependency_numbers(segment):
                if dep not in seen:
                    depends_on.append(dep)
                    seen.add(dep)

        claims_info[claim_num] = {
            "text": claim_content,
            # 在多父引用场景下，用列表表示依赖关系。
            "depends_on": depends_on,
            "is_independent": len(depends_on) == 0,
        }

    return claims_info


def build_technical_paths(claims_info: dict[str, dict[str, Any]], log: list[str]) -> list[list[str]]:
    """
    将解析后的 claims 图转换为所有“根 -> 叶”路径。

    关键点：
    - 支持多父引用（一个子 claim 可以由多个父 claim 指向）。
    - 启用 DFS 循环检测，防止异常引用导致无限递归。
    - 对缺失父节点做容错：将该 claim 视作根节点，避免信息丢失。
    """
    if not claims_info:
        return []

    children: dict[str, list[str]] = {}
    roots: set[str] = set()

    # 构建邻接表（parent -> [children]）以及入度计数。
    for claim_num, info in claims_info.items():
        raw_deps = info.get("depends_on", []) or []

        valid_deps: list[str] = []
        for dep in raw_deps:
            # 自依赖会造成显式环，直接忽略并记录。
            if dep == claim_num:
                log.append(
                    f"WARNING [extractor]: Claim {claim_num} references itself; dependency ignored."
                )
                continue

            if dep in claims_info:
                valid_deps.append(dep)
            else:
                # 父节点不存在时不丢弃该 claim，而是在后续升格为根。
                log.append(
                    f"WARNING [extractor]: Claim {claim_num} references missing parent {dep}; treating as root candidate."
                )

        if not valid_deps:
            roots.add(claim_num)
            continue

        for parent in valid_deps:
            children.setdefault(parent, []).append(claim_num)

    # 如果根节点为空，说明图可能是纯环或全量异常引用；此时退化为“所有节点都可作为起点”。
    if not roots:
        roots = set(claims_info.keys())
        log.append(
            "WARNING [extractor]: No root claims detected. Starting DFS from all claims to avoid path loss."
        )

    all_paths: list[list[str]] = []
    seen_paths: set[tuple[str, ...]] = set()

    def push_path(path: list[str]) -> None:
        path_key = tuple(path)
        if path_key not in seen_paths:
            all_paths.append(path)
            seen_paths.add(path_key)

    def dfs(node: str, path: list[str], active: set[str]) -> None:
        # active 记录当前递归栈中的节点，用于检测回边（环）。
        if node in active:
            log.append(
                f"WARNING [extractor]: Cycle detected at claim {node}. Truncating path: {'->'.join(path)}"
            )
            push_path(path)
            return

        active.add(node)
        next_nodes = children.get(node, [])

        if not next_nodes:
            push_path(path)
        else:
            for child in _sort_claim_numbers(next_nodes):
                if child in active:
                    log.append(
                        f"WARNING [extractor]: Back-edge {node}->{child} detected. Truncating path: {'->'.join(path)}"
                    )
                    push_path(path)
                    continue
                dfs(child, path + [child], active)

        active.remove(node)

    for root in _sort_claim_numbers(list(roots)):
        dfs(root, [root], set())

    # 覆盖极端情况：若 DFS 结果为空（理论上不应出现），至少保证每条 claim 有单节点路径。
    if not all_paths:
        log.append("WARNING [extractor]: DFS produced no paths. Falling back to one-claim paths.")
        all_paths = [[claim_num] for claim_num in _sort_claim_numbers(list(claims_info.keys()))]

    return all_paths


# ==================== 2. 负责把一条技术链上的文本融合成可直接使用的技术方案描述 =============================
EXTRACTOR_PROMPT = """\
你是一名资深的专利分析专家。
系统已经利用权利要求解析引擎自动解析了专利的权利要求，并构建出了一条或多条“技术路径（引用链）”。
你的任务是作为“语义融合引擎”，将该路径中每个节点对应的碎片化文本重组成一段通顺、自包含的技术方案描述。

=== 输入数据 (JSON格式的单条路径) ===
{path_data}

=== 提取与重构指南 ===
1. 文本融合重构（核心）：仔细阅读 `raw_text_chain` 中的所有权利要求原文。
   - 必须消除类似“如权利要求1所述的设备”这种模糊的法律指代。
   - 将前序权利要求的基础特征与后续权利要求的改进点融合，输出一段通顺、完整且【自包含】的工程化技术方案描述。
2. 提取路径关键词：提取 3-8 个最能体现该路径特殊改进点（尤其是链末特征）的技术关键词。
3. 评估不确定性：如果原文存在严重逻辑断裂或无法理解的乱码，请给出较高不确定性评分（0.0 到 1.0）。

=== 输出格式 ===
请仅返回有效 JSON，并严格遵循以下 Schema（必须保留输入的 path_id 和 claims_chain）：
{{
  "technical_paths": [
    {{
      "path_id": "path_1",
      "claims_chain": ["1", "2", "3"],
      "text": "<合并后的完整技术方案描述>",
      "technical_keywords": ["关键词A", "关键词B"]
    }}
  ],
  "uncertainty_score": 0.0
}}
"""


def _safe_json_parse(raw: str, log: list[str], ctx: str) -> dict[str, Any]:
    """安全解析 JSON 字符串，兼容模型偶发返回的 markdown 代码块包裹。"""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r"^```json\s*|\s*```$", "", (raw or "").strip())
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            log.append(f"ERROR [{ctx}]: JSON parse failed — {exc}. Raw: {(raw or '')[:120]}...")
            return {}


def _clamp_uncertainty(value: Any) -> float:
    """将 uncertainty 归一化到 [0.0, 1.0]。"""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 1.0
    return max(0.0, min(1.0, numeric))


def _normalize_keywords(value: Any) -> list[str]:
    """规范化关键词列表，移除空白项、去重并限制长度。"""
    if not isinstance(value, list):
        return []

    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            continue
        keyword = item.strip()
        if not keyword or keyword in seen:
            continue
        normalized.append(keyword)
        seen.add(keyword)

    # 业务要求 3-8 个关键词；这里做上限约束，下限由模型能力决定。
    return normalized[:8]


def _build_fallback_fused_path(path_payload: dict[str, Any]) -> dict[str, Any]:
    """当单条路径 LLM 调用失败时，构造可回传的保底结构，确保下游字段稳定。"""
    return {
        "path_id": path_payload.get("path_id", "path_unknown"),
        "claims_chain": path_payload.get("claims_chain", []),
        # 失败时保留原始链文本，避免路径信息完全丢失。
        "text": path_payload.get("raw_text_chain", ""),
        "technical_keywords": [],
    }


def _normalize_single_path_response(
    parsed: dict[str, Any],
    expected_path: dict[str, Any],
    local_log: list[str],
    ctx: str,
) -> tuple[dict[str, Any], float]:
    """
    对单路径响应做 schema 校验与归一化：
    - 保证返回结构中一定有 path_id / claims_chain / text / technical_keywords
    - 强制使用输入路径的 path_id 和 claims_chain，避免模型意外改写关键索引字段
    - uncertainty_score 强制归一化到 [0,1]
    """
    uncertainty = _clamp_uncertainty(parsed.get("uncertainty_score", 0.0))

    raw_paths = parsed.get("technical_paths")
    candidate: dict[str, Any] | None = None

    if isinstance(raw_paths, list):
        # 优先选择 path_id 匹配项；若没有，再回退到第一个 dict。
        expected_id = expected_path.get("path_id")
        for item in raw_paths:
            if isinstance(item, dict) and item.get("path_id") == expected_id:
                candidate = item
                break
        if candidate is None:
            for item in raw_paths:
                if isinstance(item, dict):
                    candidate = item
                    break

    if candidate is None and isinstance(parsed, dict):
        # 兼容极少数模型直接返回扁平结构（没有 technical_paths 数组）。
        if "text" in parsed or "technical_keywords" in parsed:
            candidate = parsed

    if candidate is None:
        local_log.append(f"WARNING [{ctx}]: Missing technical_paths payload. Using fallback path content.")
        return _build_fallback_fused_path(expected_path), 1.0

    text_value = candidate.get("text")
    if not isinstance(text_value, str) or not text_value.strip():
        local_log.append(f"WARNING [{ctx}]: Invalid or empty 'text' field. Fallback to raw_text_chain.")
        text_value = expected_path.get("raw_text_chain", "")

    normalized_path = {
        # 强制保留输入索引，避免模型改写 ID 或 claim 链。
        "path_id": expected_path.get("path_id", "path_unknown"),
        "claims_chain": expected_path.get("claims_chain", []),
        "text": text_value.strip(),
        "technical_keywords": _normalize_keywords(candidate.get("technical_keywords", [])),
    }

    return normalized_path, uncertainty


def _fuse_single_path_with_llm(path_payload: dict[str, Any]) -> tuple[dict[str, Any], float, list[str]]:
    """
    对单条路径调用 LLM 并返回：
    - 归一化后的技术路径
    - 单路径不确定性
    - 本地日志（由调用方统一汇总，避免并发时直接共享写入）
    """
    local_log: list[str] = []
    ctx = f"extractor:{path_payload.get('path_id', 'unknown')}"

    model_name = str(CONFIG.get("extractor_model", "")).strip()
    if not model_name:
        local_log.append("ERROR [extractor]: CONFIG['extractor_model'] is empty.")
        return _build_fallback_fused_path(path_payload), 1.0, local_log

    prompt = EXTRACTOR_PROMPT.format(
        path_data=json.dumps(path_payload, ensure_ascii=False, indent=2)
    )

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=CONFIG.get("llm_temperature", 0.0),
            max_tokens=CONFIG.get("extractor_max_tokens", 2048),
            response_format={"type": "json_object"},
            extra_body={"enable_thinking": False},
        )

        # choices 为空时直接降级，避免下标越界。
        if not response.choices:
            local_log.append(f"ERROR [{ctx}]: Empty response choices from LLM.")
            return _build_fallback_fused_path(path_payload), 1.0, local_log

        raw_content = response.choices[0].message.content or ""
        parsed = _safe_json_parse(raw_content, local_log, ctx)
        normalized_path, uncertainty = _normalize_single_path_response(
            parsed=parsed,
            expected_path=path_payload,
            local_log=local_log,
            ctx=ctx,
        )
        return normalized_path, uncertainty, local_log

    except Exception as exc:  # noqa: BLE001 - 作为节点边界，需要兜底所有异常
        local_log.append(f"ERROR [{ctx}]: API call failed — {exc}")
        return _build_fallback_fused_path(path_payload), 1.0, local_log


def extractor_agent(state: PatentState) -> dict:
    """
    LangGraph 节点：混合架构提取器。

    执行流程：
    1) 正则解析 claims，得到引用关系图；
    2) DFS 枚举路径（带循环保护）；
    3) 每条路径调用一次 LLM 进行语义融合（可选并发）；
    4) 聚合 technical_paths 与 extractor_uncertainty。
    """
    log = list(state.get("processing_log", []))
    patent = state.get("patent_json", {})
    claims_text = patent.get("claims", "")
    app_num = patent.get("application_number", "unknown")

    log.append(f"ExtractorAgent started for patent: {app_num}")

    # ------------------------------
    # Step 1: 规则引擎解析 claims
    # ------------------------------
    claims_info = parse_and_classify_claims(claims_text)

    # ------------------------------
    # Step 2: 图寻路构建 technical paths
    # ------------------------------
    if not claims_info:
        log.append(
            "WARNING [extractor]: Regex failed to parse claims. Falling back to full-text single path."
        )
        llm_input_data = [
            {
                "path_id": "path_fallback",
                "claims_chain": ["full_text"],
                "raw_text_chain": claims_text,
            }
        ]
    else:
        paths = build_technical_paths(claims_info, log)
        log.append(f"Rule Engine built {len(paths)} technical paths from {len(claims_info)} claims.")

        llm_input_data: list[dict[str, Any]] = []
        for idx, path_chain in enumerate(paths, start=1):
            chain_lines = [f"[Claim {claim_num}]: {claims_info[claim_num]['text']}" for claim_num in path_chain]
            llm_input_data.append(
                {
                    "path_id": f"path_{idx}",
                    "claims_chain": path_chain,
                    "raw_text_chain": "\n".join(chain_lines),
                }
            )

    # ------------------------------
    # Step 3: 每条路径独立调用 LLM（可并发）
    # ------------------------------
    technical_paths: list[dict[str, Any]] = []
    uncertainty_scores: list[float] = []

    parallel_enabled = bool(CONFIG.get("extractor_parallel_enabled", False))
    requested_workers = int(CONFIG.get("extractor_max_workers", 4) or 4)
    max_workers = max(1, min(requested_workers, len(llm_input_data)))

    if parallel_enabled and len(llm_input_data) > 1:
        log.append(f"ExtractorAgent running per-path LLM calls in parallel (workers={max_workers}).")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {
                executor.submit(_fuse_single_path_with_llm, payload): i
                for i, payload in enumerate(llm_input_data)
            }

            ordered_results: list[tuple[dict[str, Any], float, list[str]] | None] = [None] * len(llm_input_data)
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                result_path, result_uncertainty, local_log = future.result()
                ordered_results[index] = (result_path, result_uncertainty, local_log)

        for result in ordered_results:
            if result is None:
                continue
            result_path, result_uncertainty, local_log = result
            technical_paths.append(result_path)
            uncertainty_scores.append(result_uncertainty)
            log.extend(local_log)
    else:
        if len(llm_input_data) > 1:
            log.append("ExtractorAgent running per-path LLM calls sequentially.")

        for payload in llm_input_data:
            result_path, result_uncertainty, local_log = _fuse_single_path_with_llm(payload)
            technical_paths.append(result_path)
            uncertainty_scores.append(result_uncertainty)
            log.extend(local_log)

    # 聚合不确定性：使用最大值作为保守估计（任一路径高风险则整体高风险）。
    extractor_uncertainty = max(uncertainty_scores) if uncertainty_scores else 1.0

    log.append(
        "ExtractorAgent completed: "
        f"fused_paths={len(technical_paths)}, "
        f"uncertainty={extractor_uncertainty:.3f}, "
        f"parallel={parallel_enabled and len(llm_input_data) > 1}"
    )

    return {
        "technical_paths": technical_paths,
        "extractor_uncertainty": extractor_uncertainty,
        "processing_log": log,
    }
