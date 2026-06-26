import os
from openai import OpenAI

from config import CONFIG

# 在应用启动时实例化一次，所有 Agent 共享
# 不在每次请求中重新实例化
client = OpenAI(
    api_key= os.getenv(CONFIG.get("llm_api_key_env")),
    base_url= CONFIG.get("llm_base_url"),
)
