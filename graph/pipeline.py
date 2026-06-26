from langgraph.graph import StateGraph, END # LangGraph的核心组件，用于构建状态图和工作流

from graph.state import PatentState #  自定义的状态类型，定义了在整个流水线中传递的数据结构
from agents.preprocess.extractor_agent import extractor_agent 
from agents.section.llm.sectionAgent_llm import section_agent


def build_graph():
    graph = StateGraph(PatentState)

    graph.add_node("extractor", extractor_agent)
    graph.add_node("section_agent", section_agent)

    # 设置执行流程
    graph.set_entry_point("extractor")
    graph.add_edge("extractor", "section_agent")
    graph.add_edge("section_agent", END) # 处理完成后进入END节点结束
    
    return graph.compile()


def make_initial_state(patent_json: dict) -> PatentState:
    """构造初始 State，所有字段初始化为空。"""
    return {
        "patent_json":       patent_json,
        "invention_points":  [],
        "additional_points": [],
        "technical_keywords": [],
        "accepted_sections": [],
        "section_scores":    {},
        "accepted_classes":  [],
        "class_scores":      {},
        "processing_log":    [],
    }


# 模块级单例，应用启动后复用
pipeline = build_graph()



def run_pipeline(patent_json: dict) -> PatentState:
    """对单条专利运行完整pipeline，返回最终 state。"""
    initial = make_initial_state(patent_json)
    return pipeline.invoke(initial)
