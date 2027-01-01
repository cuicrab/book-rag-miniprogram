from dataclasses import asdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.rag.types import ChatResult


class PipelineConfigOverride(BaseModel):
    """可选：覆盖 PipelineConfig 的单个字段；未填（None）的字段沿用 preset。"""

    model_config = ConfigDict(extra="forbid")

    dense: bool | None = None
    bm25: bool | None = None
    rerank: bool | None = None
    rewrite: bool | None = None
    dense_top_k: int | None = Field(default=None, ge=1, le=100)
    bm25_top_k: int | None = Field(default=None, ge=1, le=100)
    rrf_k: int | None = Field(default=None, ge=1)
    fused_top_k: int | None = Field(default=None, ge=1, le=100)
    rerank_top_k: int | None = Field(default=None, ge=1, le=50)
    score_threshold: float | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: int | None = Field(default=None, ge=50, le=4000)
    history_turns: int | None = Field(default=None, ge=0, le=20)

    def overrides(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    session_id: str | None = None
    book_id: int | None = None  # 省略=沿用会话绑定；显式 null=解绑回发现模式；传值=更新绑定
    history: list[HistoryMessage] | None = None  # 可选：显式传入多轮历史，优先于会话存储的历史
    preset: str = "full"  # 消融预设：llm_only / basic_rag / hybrid / hybrid_rerank / full
    config: PipelineConfigOverride | None = None  # 可选：覆盖 PipelineConfig 的单个字段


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
