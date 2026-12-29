from pathlib import Path

from app.core.config import Settings, get_settings
from app.providers.base import LLMProvider, Reranker
from app.providers.fake import FakeLLM
from app.providers.openai_compat import OpenAICompatLLM
from app.rag.pipeline import RagPipeline
from app.rag.retrieve import LocalBM25Retriever, Retriever


def build_pipeline(settings: Settings | None = None) -> RagPipeline:
    s = settings or get_settings()
    llm: LLMProvider
    if s.llm_api_key:
        llm = OpenAICompatLLM(api_key=s.llm_api_key, base_url=s.llm_base_url, model=s.llm_model)
    else:
        llm = FakeLLM()

    # 第 1 周：本地 JSON 书库 + 内存 BM25；第 4 周替换为 PgHybridRetriever（pgvector + BM25 + RRF）
    retriever: Retriever = LocalBM25Retriever(Path(s.local_store_dir))
    # TODO(第 4 周)：接入 BgeReranker / 云端 rerank API
    reranker: Reranker | None = None
    return RagPipeline(llm=llm, retriever=retriever, reranker=reranker)
