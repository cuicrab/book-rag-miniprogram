from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, Field

from app.rag.types import ChatResult


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    session_id: str | None = None
    book_id: int | None = None  # 伴读模式下绑定的当前书
    preset: str = "full"  # 消融预设：llm_only / basic_rag / hybrid / hybrid_rerank / full
    config: dict[str, Any] | None = None  # 可选：覆盖 PipelineConfig 的单个字段


class TraceOut(BaseModel):
    stage: str
    elapsed_ms: float
    info: dict[str, Any] = {}


class CitationOut(BaseModel):
    marker: int
    candidate: int
    chunk_id: int
    book_id: int
    book_title: str = ""
    author: str = ""
    chapter_no: int | None = None
    chapter_label: str = ""
    chapter_title: str = ""
    page_start: int | None = None
    page_end: int | None = None
    text: str = ""


class BookRecOut(BaseModel):
    book_id: int
    title: str = ""
    author: str = ""
    reason: str = ""
    candidate: int = 0
    chunk_id: int = 0


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[CitationOut] = []
    books: list[BookRecOut] = []
    refused: bool = False
    mode: str = "discover"
    subtask: str = "condition_search"
    rewritten_query: str = ""
    trace: list[TraceOut] = []
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""

    @classmethod
    def from_result(cls, result: ChatResult, session_id: str) -> "ChatResponse":
        data = asdict(result)
        return cls(session_id=session_id, **{k: v for k, v in data.items() if k in cls.model_fields})
