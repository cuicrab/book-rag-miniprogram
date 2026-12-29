from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class BookOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    book_id: int
    isbn: str | None = None
    title: str
    author: str | None = None
    publisher: str | None = None
    pub_year: int | None = None
    genre: str | None = None
    length_class: str | None = None
    age_range: str | None = None
    difficulty: str | None = None
    price: float | None = None
    holdings: int = 0
    rating: float | None = None
    borrow_heat: int | None = None
    summary: str | None = None
    tags: list[str] | None = None
    source: str | None = None


class AnswerLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    log_id: int
    session_id: str | None = None
    question: str
    rewritten_query: str | None = None
    mode: str | None = None
    subtask: str | None = None
    answer: str | None = None
    citations: list[Any] | None = None
    books: list[Any] | None = None
    latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str | None = None
    config: dict[str, Any] | None = None
    created_at: datetime
