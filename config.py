import os

CONFIG = {
    # ── 数据集存放目录路径 ──────────────────────────────────────────────────
    "dataset_path": "./data/uspto70k",
    
    # ── 模型 ──────────────────────────────────────────────────
    "llm_base_url": "https://api.deepseek.com/v1",
    "llm_api_key_env": "DS_API_KEY",
    
    "extractor_model": "",
    # ExtractorAgent per-path 调用并发开关与线程数
    "extractor_parallel_enabled": False,
    "extractor_max_workers": 4,
    "sectionAgent" : {
        "model": "qwen3.5-plus-2026-02-15",
    },
    "ClassAgent" : {
    
    },   
    "subclass_agent" : {
    
    },
    "y_agent" : {
        "model" : "deepseek-chat",
    },

    "llm_temperature": 0.0,
    
    # ── Token 限制 ────────────────────────────────────────────
    "extractor_max_tokens": 2048,
    "section_max_tokens":   1024,
    "class_max_tokens":     1024,

    # ── ClassAgent 安全兜底 ───────────────────────────────────
    "class_safety_floor": 3,

    # ── ClassAgent Prompt 截断 ────────────────────────────────
    "max_additional_points_in_class_prompt": 10,

    # ── 评估 ─────────────────────────────────────────────────
    "eval_sample_size":  100,

    # 评估时并发处理的专利数量
    # 每条专利内部已有 Section 级并发（2-5 线程）
    # 外层并发 x 内层并发 ≈ 同时发出的 API 调用总数
    # 例：eval_workers=5, 平均 3 sections -> ~15 个并发 API 调用
    # 根据 DeepSeek API 并发配额调整，默认 5 是保守值
    "eval_workers": 20,
    
    # "eda_config" : {
    #     "DATA_DIR" = "../data",
    #     "SPLITS"   = ["train", "dev", "test"],
    #     "LOG_FILE" = "./eda_output/eda.log"
    # }
}
