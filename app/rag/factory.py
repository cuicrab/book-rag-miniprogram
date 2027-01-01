from pathlib import Path

from app.core.config import Settings, get_settings
from app.providers.base import EmbeddingProvider, LLMProvider, Reranker
from app.providers.embedding import FastEmbedEmbedder, OpenAICompatEmbedder
from app.providers.fake import FakeLLM
from app.providers.openai_compat import OpenAICompatLLM
from app.rag.pipeline import RagPipeline
from app.rag.retrieve import LocalHybridRetriever, Retriever


def _build_embedder(s: Settings) -> EmbeddingProvider | None:
    backend = s.embedding_backend.strip().lower()
    if backend in ("", "none", "off"):
        return None
    if backend == "fastembed":
        return FastEmbedEmbedder(model_name=s.embedding_model, cache_dir=s.embedding_cache_dir)
    if backend == "openai":
        api_key = s.embedding_api_key or s.llm_api_key
        base_url = s.embedding_base_url or s.llm_base_url
        if not api_key:
            return None
        return OpenAICompatEmbedder(api_key=api_key, base_url=base_url, model=s.embedding_model, dim=s.embedding_dim)
    raise ValueError(f"未知 EMBEDDING_BACKEND：{s.embedding_backend!r}（可选 fastembed / openai / none）")


def build_pipeline(settings: Settings | None = None) -> RagPipeline:
    s = settings or get_settings()
    llm: LLMProvider
    if s.llm_api_key:
        llm = OpenAICompatLLM(api_key=s.llm_api_key, base_url=s.llm_base_url, model=s.llm_model)
    else:
        llm = FakeLLM()

    # 本地 JSON 书库 + 内存混合检索（BM25 + dense + RRF）；PostgreSQL/pgvector 版 PgHybridRetriever 仍为 TODO
    embedder = _build_embedder(s)
    retriever: Retriever = LocalHybridRetriever(Path(s.local_store_dir), embedder=embedder)
    # TODO：接入 BgeReranker / 云端 rerank API
    reranker: Reranker | None = None
    return RagPipeline(llm=llm, retriever=retriever, reranker=reranker)
