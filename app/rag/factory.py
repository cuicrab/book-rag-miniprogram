from app.core.config import Settings, get_settings
from app.providers.base import LLMProvider, Reranker
from app.providers.fake import FakeLLM
from app.providers.openai_compat import OpenAICompatLLM
from app.rag.pipeline import RagPipeline
from app.rag.retrieve import NullRetriever, Retriever


def build_pipeline(settings: Settings | None = None) -> RagPipeline:
    s = settings or get_settings()
    llm: LLMProvider
    if s.llm_api_key:
        llm = OpenAICompatLLM(api_key=s.llm_api_key, base_url=s.llm_base_url, model=s.llm_model)
    else:
        llm = FakeLLM()

    # TODO(第 2-4 周)：建库后替换为 PgHybridRetriever(db会话工厂, BgeM3Embedder(...))，
    # 并接入 BgeReranker（或云端 rerank API）；当前 NullRetriever 使检索类请求走拒答分支。
    retriever: Retriever = NullRetriever()
    reranker: Reranker | None = None
    return RagPipeline(llm=llm, retriever=retriever, reranker=reranker)
