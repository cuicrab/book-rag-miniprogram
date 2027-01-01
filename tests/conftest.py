import os
import tempfile

# 测试一律走离线 FakeLLM，不触达真实模型接口
os.environ["LLM_API_KEY"] = ""
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/bishe_test")
# 测试不读真实的本地书库与记录，避免依赖本机 data/ 目录
os.environ["LOCAL_STORE_DIR"] = tempfile.mkdtemp(prefix="bishe_test_store_")
os.environ["RECORD_DIR"] = tempfile.mkdtemp(prefix="bishe_test_records_")
# 单测不加载真实嵌入模型；需要 dense 的用例自行注入 FakeEmbedder
os.environ["EMBEDDING_BACKEND"] = "none"
