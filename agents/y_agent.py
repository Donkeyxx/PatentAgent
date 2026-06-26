"""
输出目标：Subclass 级（Y02A/B/C/D/E/P/T/W、Y04S）

从官方 CPC 2026.01 Scheme 研读中获取的领域知识仍然保留，
但以自然语言描述技术域，而非附带 Group 编号。

打标标准（官方 Scheme Note）：
  技术内容广义上属于（relate in a broad sense）该 Subclass 所定义的技术领域。
  ≠ 必须是核心/主要发明点（→ 漏报）
  ≠ 模糊相关或间接有益（→ 误报）
  ✅ 技术内容确实归属于该领域的定义范围内
"""

import json
import re

from graph.state import PatentState
from utils.llm_clients import client
from config import CONFIG


# ── Y 部完整知识库（CPC 2026.01，Subclass 级描述）────────────────

Y_SUBCLASS_DEFINITIONS = {
    "Y02A": (
        "气候变化适应技术——使人类、农业、工业或经济活动能够适应气候变化不利影响的技术。"
        "覆盖：应对洪水/干旱/极端高温/海平面上升的工程设施，气候适应性农业与作物育种，"
        "水资源管理（应对气候变化情景），沿海防护基础设施，城市热岛缓解措施。"
        "不包括：无气候适应目标的普通农业增产技术，一般性防灾预警系统。"
    ),

    "Y02B": (
        "建筑与终端用户气候变化减缓技术，涵盖住宅、商业建筑及家用电器。"
        "覆盖：建筑一体化可再生能源（建筑光伏 BIPV、建筑风机）；"
        "高效照明（LED、OLED、节能荧光灯、智能照明控制）；"
        "高效供暖/通风/空调系统——热泵（空气源/地源）、高效锅炉与热水器、"
        "建筑保温隔热材料与围护结构、热回收通风（HRV/ERV）、"
        "空调变频控制与压缩机效率提升、制冷剂效率改进、蒸发冷却；"
        "楼宇能源管理系统（BEMS）与智能恒温器；"
        "节能家用电器（节能冰箱、洗衣机、洗碗机、烘干机）；"
        "建筑侧智能电表与需求响应。"
        "不包括：无节能功能的普通建筑结构，纯粹的智能家居安防系统。"
    ),

    "Y02C": (
        "温室气体（GHG）的捕获、存储、封存或处置技术。"
        "覆盖：CO₂直接捕集（CCS 碳捕获与封存、DAC 直接空气捕获）；"
        "GHG 吸收剂与吸附材料（胺溶液、固体吸附剂）；"
        "地质封存工程；CO₂矿化或化学转化利用；"
        "非 CO₂温室气体（SF₆、全氟碳化物 PFC、N₂O）的处置与消减。"
        "不包括：无 GHG 减排目标的普通气体分离，普通空气净化过滤。"
    ),

    "Y02D": (
        "ICT 设备在运行期间自身能耗的降低技术。"
        "覆盖：低功耗处理器与芯片架构（睡眠态/动态电压频率调整 DVFS）；"
        "数据中心能耗优化（高效冷却、电源管理、PUE 提升、服务器虚拟化整合）；"
        "节能通信协议与网络架构；移动终端与 IoT 设备省电技术；"
        "操作系统层功耗调度；内存与存储设备节能。"
        "明确不包括：利用 ICT 帮助【其他系统/设备】节能"
        "（如电网调度→Y04S，工厂节能→Y02P，楼宇节能→Y02B）；"
        "ICT 设备的回收再利用；无节能量化目标的纯算法性能提升。"
    ),

    "Y02E": (
        "能源生产、传输或分配领域的温室气体减排技术。"
        "覆盖：可再生能源发电——光伏（各类材料与系统、MPPT 控制器）、风能（陆上/海上）、"
        "水电、地热、海洋能（波浪/潮汐/盐度梯度）、太阳热能（CSP 聚光发电）、光热混合；"
        "低排放燃烧技术——热电联产（CHP）、联合循环发电（CCPP/CCGT）、"
        "整体煤气化联合循环（IGCC）、废热利用、直接或间接 CO₂减排；"
        "核能——核聚变反应堆，核裂变反应堆；"
        "高效输配电——FACTS 柔性交流输电、无功补偿、超导输电、能源侧智能电网技术；"
        "非化石燃料生产——生物燃料（生物柴油/乙醇）、废弃物制合成燃料；"
        "储能与使能技术——电池储能（锂离子/液流/铅酸等）、超级电容/双层电容、"
        "热储能、飞轮/压缩空气/抽水蓄能等机械储能、高压直流输电（HVDC）；"
        "氢能——电解水制氢、氢气储存与运输、燃料电池；"
        "储能与可再生能源组合系统。"
        "不包括：无任何清洁能源/储能/减排应用场景的纯通用电力电子器件。"
    ),

    "Y02P": (
        "工业生产与加工领域的气候变化减缓技术（范围极广，含农业与食品）。"
        "覆盖：金属加工减排——钢铁/铝冶炼 GHG 减排、以氢气替代煤炭炼铁（DRI+H₂）、"
        "冶金过程 CCS、废钢再生利用节能、电弧炉节能、CH₄/PFC 排放控制；"
        "化工减排——化工过程能效提升、余热与 H₂回收、使用可再生能源、"
        "循环利用废料与催化剂、生物基原料替代、直接 GHG 减排；"
        "矿物加工减排——低碳水泥生产（能效/生物质燃料/CCS）、石灰/玻璃/陶瓷减排；"
        "农业与食品（重要）——农业 N₂O 减排（水稻/土壤/施肥管理）、"
        "农业 CH₄ 减排（稻田/畜牧业）、农业使用可再生能源（太阳能泵/沼气）、"
        "节能温室大棚、土地利用碳汇政策、造林与再造林、"
        "畜牧养殖减排、渔业与水产养殖减排、食品加工节能、食品储存节能；"
        "跨行业——工业余热回收利用、工厂热电联产、工厂使用可再生能源、"
        "减少制造废料、节约原材料；"
        "使能技术——智能工厂与柔性制造系统、燃料电池/氢能工业应用、"
        "工业侧储能、电气化生产设备（以减排为目标）、"
        "GHG 排放管理系统、碳排放核算与信用交易。"
        "不包括：无任何节能/减排目标的纯工艺性能或质量控制改进。"
    ),

    "Y02T": (
        "交通运输领域的气候变化减缓技术（不限于纯电动，范围广）。"
        "覆盖：内燃机效率提升——发动机热效率改进、废热回收（ORC 等）、摩擦减小；"
        "替代燃料——生物燃料/天然气/氢气用于道路车辆；"
        "发动机管理系统——以降低油耗/排放为明确目标的控制策略；"
        "混合动力系统——含轻混、强混、插电式混合动力（HEV/PHEV）；"
        "纯电动车——牵引电机、动力电池（锂离子/固态/液流）、电池管理系统（BMS）、"
        "超级电容、电动车充电系统与协议；"
        "再生制动能量回收；"
        "通用道路减排措施——空气动力学减阻、轮胎滚动阻力优化、辅助系统节能；"
        "以减少排放/油耗为目标的车辆数据与路线管理系统；"
        "铁路节能——制动能量回收、轨道车辆空气阻力降低；"
        "航空减排——机体减阻与轻量化、可持续航空燃料（SAF）、高效推进、飞行运营优化；"
        "船舶减排——LNG/生物燃料/风帆助力/低阻船体/混合动力；"
        "电动车与电网互动（V2G，同时打 Y04S）；"
        "氢燃料电池交通应用。"
        "不包括：完全无减排/节能功能的纯粹车载娱乐系统、"
        "纯粹碰撞安全传感器（无任何节能关联）。"
    ),

    "Y02W": (
        "废水处理或废物管理领域的气候变化减缓技术。"
        "覆盖：污水处理厂节能——高效曝气、厌氧消化产沼气与能量回收；"
        "垃圾填埋气（甲烷）捕集与发电利用；"
        "废物转化能源——垃圾衍生燃料（RDF）、垃圾焚烧发电、生物质气化；"
        "减少废物处理过程中 CH₄ 与 N₂O 排放；"
        "污泥沼气化与堆肥资源化；废水中氮磷回收（减少 N₂O）；"
        "生物可降解废物的厌氧处理。"
        "不包括：无 GHG 减排创新的普通污染物去除，"
        "无能源/GHG 目标的普通垃圾分类收运。"
    ),

    "Y04S": (
        "智能电网——整合电力网络运行与信息通信技术，改善电力的发电/输电/配电/管理/使用。"
        "覆盖：需求响应系统（DR）与用电侧负荷管理；"
        "分布式能源资源（DER）管理与微电网控制；"
        "电动车与电网互动（V2G/G2V/V2H）及互操作通信协议；"
        "智能电表（AMI）与高级计量基础设施；"
        "电力市场实时信息系统与动态电价；"
        "家庭/楼宇能源管理系统（HEMS/BEMS）与电网协同优化；"
        "虚拟电厂（VPP）聚合调度；"
        "电网侧储能调度（配合可再生能源并网）；"
        "可再生能源并网功率预测与自动调度。"
        "不包括：无需求响应/智能调度功能的普通电力监控，"
        "无电力系统集成目标的普通通信网络。"
    ),
}

_SUBCLASS_TO_CLASS = {s: s[:3] for s in Y_SUBCLASS_DEFINITIONS}
_VALID_SUBCLASSES  = set(Y_SUBCLASS_DEFINITIONS.keys())


_Y_AGENT_PROMPT = """\
你是一名 CPC 专利分类专家，判断是否需要为专利追加 Y02/Y04 标签。

## 打标标准（官方定义）
Y02/Y04 标签适用于技术内容广义上属于（relate in a broad sense）
气候变化减缓/适应或智能电网技术领域的专利。

判断规则：
  True：技术内容属于该子类的领域定义范围内（不要求是唯一或核心发明点）
  False：技术内容完全不属于该领域（不是"间接可能有益"，而是确实不属于）
  注意：一篇专利可以同时打多个子类（正常现象）

示例：电动车锂电池管理系统（BMS）专利
  → Y02E（储能技术属于该领域）+ Y02T（EV 储能属于该领域）

## 专利文本
Title   : {title}
Abstract: {abstract}

## 各子类领域范围

【Y02A】气候变化适应技术
  属于：应对洪水/干旱/极端天气的工程设施，气候适应性农业与育种，
    海岸线/海平面上升防护，城市热岛缓解
  不属于：无气候适应目标的普通农业增产，一般防灾系统

...

## 输出格式
仅返回合法 JSON，不含任何额外说明或 markdown 标记：
{{
  "applicable": ["Y02E", "Y02T"],
  "reasoning": "一句话：专利涉及X技术，属于Y子类的领域范围"
}}
"""


# ── 工具函数 ─────────────────────────────────────────────────────

def _safe_json_parse(raw: str, log: list) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r"^```json\s*|\s*```$", "", raw.strip())
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            log.append(f"ERROR [y_agent]: JSON parse failed — {e}. Raw: {raw[:100]}...")
            return {}


def _validate_and_derive(
    parsed: dict,
    log: list,
) -> tuple[list[str], list[str], list[str]]:
    raw_applicable = parsed.get("applicable", [])

    if not isinstance(raw_applicable, list):
        log.append("WARNING [y_agent]: 'applicable' 字段不是列表，已忽略。")
        return [], [], []

    y_subclasses = []
    for code in raw_applicable:
        code = str(code).strip().upper()
        if code in _VALID_SUBCLASSES:
            y_subclasses.append(code)
        else:
            log.append(f"WARNING [y_agent]: 过滤无效子类代码 '{code}'（不在候选列表中）")

    seen = set()
    y_subclasses = [s for s in y_subclasses if not (s in seen or seen.add(s))]

    if not y_subclasses:
        return [], [], []

    seen_classes = set()
    y_classes = []
    for sub in y_subclasses:
        cls = _SUBCLASS_TO_CLASS[sub]
        if cls not in seen_classes:
            seen_classes.add(cls)
            y_classes.append(cls)

    y_sections = ["Y"]

    reasoning = parsed.get("reasoning", "")
    log.append(
        f"YAgent: subclasses={y_subclasses} | classes={y_classes} | "
        f"reasoning={reasoning}"
    )

    return y_subclasses, y_classes, y_sections


# ── LangGraph Node ────────────────────────────────────────────────

def y_agent(state: PatentState) -> dict:
    """
    LangGraph node — Y 部专项分类 Agent（v4）。

    输入:  state 中的 patent_json（使用 title + abstract）
    输出:
        y_subclasses     : Y 部命中的 Subclass 列表，如 ["Y02E", "Y04S"]
        accepted_sections: 在原有基础上追加 "Y"（如果命中）
        accepted_classes : 在原有基础上追加 Y 的 Class
        processing_log   : 追加本 Agent 的日志
    """
    log      = list(state.get("processing_log", []))
    patent   = state.get("patent_json", {})
    title    = patent.get("title",    "").strip()
    abstract = patent.get("abstract", "").strip()
    app_num  = patent.get("application_number", "unknown")

    log.append(f"YAgent started for patent: {app_num}")

    if not title and not abstract:
        log.append("WARNING [y_agent]: title 和 abstract 均为空，跳过 Y 部判断。")
        return {
            "y_subclasses":      [],
            "accepted_sections": state.get("accepted_sections", []),
            "accepted_classes":  state.get("accepted_classes",  []),
            "processing_log":    log,
        }

    prompt = _Y_AGENT_PROMPT.format(
        title    = title    or "(无标题)",
        abstract = abstract or "(无摘要)",
    )

    y_subclasses, y_classes, y_sections = [], [], []
    token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    try:
        response = client.chat.completions.create(
            model = CONFIG.get("y_agent")["model"],
            messages = [{"role": "user", "content": prompt}],
            temperature = CONFIG["llm_temperature"],
            max_tokens  = 256,
            response_format = {"type": "json_object"},
            extra_body = {"enable_thinking": False},
        )
        raw = response.choices[0].message.content
        parsed = _safe_json_parse(raw, log)
        y_subclasses, y_classes, y_sections = _validate_and_derive(parsed, log)

        if response.usage:
            token_usage = {
                "prompt_tokens":     response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens":      response.usage.total_tokens,
            }
            log.append(
                f"YAgent token usage: "
                f"prompt={token_usage['prompt_tokens']} | "
                f"completion={token_usage['completion_tokens']} | "
                f"total={token_usage['total_tokens']}"
            )
    except Exception as e:
        log.append(f"ERROR [y_agent]: API 调用失败 — {e}，Y 部判断结果置为空。")

    existing_sections = list(state.get("accepted_sections", []))
    existing_classes  = list(state.get("accepted_classes",  []))

    merged_sections = existing_sections + [
        s for s in y_sections if s not in existing_sections
    ]
    merged_classes = existing_classes + [
        c for c in y_classes if c not in existing_classes
    ]

    log.append(
        f"YAgent completed: y_subclasses={y_subclasses} | "
        f"merged_sections={merged_sections} | merged_classes={merged_classes}"
    )

    return {
        "y_subclasses":      y_subclasses,
        "accepted_sections": merged_sections,
        "accepted_classes":  merged_classes,
        "token_usage":       token_usage,
        "processing_log":    log,
    }