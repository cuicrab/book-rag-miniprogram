from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Mode = Literal["discover", "companion"]
Subtask = Literal[
    "condition_search",
    "topic_explore",
    "compare",
    "content_understanding",
    "fact_query",
    "cross_recommend",
]


@dataclass
class Candidate:
    """检索候选：检索、重排、生成阶段之间流转的最小单元。"""

    chunk_id: int
    book_id: int
    text: str
    score: float = 0.0
    book_title: str = ""
    author: str = ""
    chapter_no: int | None = None
    chapter_label: str = ""  # 回 / 章 / 节
    chapter_title: str = ""
    page_start: int | None = None
    page_end: int | None = None
    source: str = ""  # dense / bm25 / rrf / rerank


@dataclass
class RouteDecision:
    mode: Mode
    subtask: Subtask
    rewritten_query: str
    filters: dict[str, Any] = field(default_factory=dict)
    chapter_ref: dict[str, Any] | None = None


@dataclass
class Citation:
    marker: int  # 正文中的 [n]
    candidate: int  # 对应 Prompt 中参考资料编号（1 起）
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


@dataclass
class BookRec:
    book_id: int
    title: str = ""
    author: str = ""
    reason: str = ""
    candidate: int = 0
    chunk_id: int = 0


@dataclass
class StageTrace:
    stage: str
    elapsed_ms: float
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChatResult:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    books: list[BookRec] = field(default_factory=list)
    refused: bool = False
    mode: Mode = "companion"
    subtask: Subtask = "content_understanding"
    rewritten_query: str = ""
    raw_output: str = ""
    prompt_messages: list[dict[str, str]] = field(default_factory=list)
    trace: list[StageTrace] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    config: dict[str, Any] = field(default_factory=dict)
