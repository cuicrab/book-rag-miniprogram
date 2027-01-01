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

    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_top_n: int = 20
    rerank_top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
