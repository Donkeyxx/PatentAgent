from typing import TypedDict, List, Dict

class TechnicalPath(TypedDict):
    """单条完整的技术路径 (由 ExtractorAgent 生成)"""
    path_id: str             # 路径唯一标识，如 "path_1"
    claims_chain: List[str]  # 完整的引用链，如 ["claim_1", "claim_2", "claim_3"]
    text: str                # 合并后的完整、自包含的技术方案描述 (消除指代后的通顺文本)
    technical_keywords: List[str] # 专属于该路径的技术关键词（特别是针对细化特征的关键词）


class PatentState(TypedDict):
    """LangGraph 管道中流转的全局状态字典"""
    
    # ── 原始输入数据 ──────────────────────────────────────
    patent_json: dict

    # ── 1.ExtractorAgent 输出 (路径重构) ───────────────────
    technical_paths: List[TechnicalPath] # 重构出的技术路径列表
    extractor_uncertainty: float         # Extractor 对文本逻辑的不确定性评分 (0.0~1.0)，供 ReviewAgent 参考

    # ── 2.SectionAgent 输出 (部级分类候选) ─────────────────
    section_scores: Dict[str, float] # 供调试的置信度/得分，如 {"A": 0.91}
    accepted_sections: List[str] # 命中的 CPC 分部列表，如 ["A", "C", "Y"]

    # ── 3.ClassAgent 输出 (大类分类候选) ───────────────────
    class_scores: Dict[str, float] # 供调试的置信度/得分，如 {"A61": 0.88}
    accepted_classes: List[str] # 命中的 CPC 大类列表，如 ["A61", "C07"]
    
    # ── 4.YAgent 输出 (Y 部专项) ────────────────────────
    y_subclasses: List[str]  # Agent预测的子类列表, 如 ["Y02E", "Y04S"].

    # ── 系统元数据 ────────────────────────────────────
    processing_log: List[str] # 管道执行过程的日志记录, 每条专利都有一份日志.