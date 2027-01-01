from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "基于 RAG 的在线图书智能问答小程序"
    debug: bool = True

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/bishe"
    redis_url: str = "redis://localhost:6379/0"
    local_store_dir: str = "data/store"  # 第 1 周本地 JSON 书库目录（相对项目根目录）
    record_dir: str = "data/records"  # 本地会话与 answer_logs 落盘目录（Postgres 未接入前）

    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"

    # 嵌入：fastembed（本地 ONNX，CPU 可用）| openai（兼容 /embeddings，可接云端 bge-m3）| none
    embedding_backend: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-zh-v1.5"  # 本地默认；云端/GPU 可换 BAAI/bge-m3（1024 维）
    embedding_dim: int = 512  # 与当前 embedding_model 对应（bge-m3 为 1024；Postgres 向量列暂按 1024 定义）
    embedding_cache_dir: str = "data/models/fastembed"
    embedding_base_url: str = ""  # 仅 embedding_backend=openai：缺省沿用 LLM_BASE_URL
    embedding_api_key: str = ""  # 缺省沿用 LLM_API_KEY

    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_top_n: int = 20
    rerank_top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
