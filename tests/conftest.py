import os

# 测试一律走离线 FakeLLM，不触达真实模型接口
os.environ["LLM_API_KEY"] = ""
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/bishe_test")
