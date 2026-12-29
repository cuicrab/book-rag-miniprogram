from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.rag.types import Candidate, Citation

_JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_MARKER_RE = re.compile(r"\[(\d+)\]")


@dataclass
class RawBook:
    candidate: int
    reason: str


@dataclass
class ParsedOutput:
    body: str
    books: list[RawBook]


def parse_output(raw: str) -> ParsedOutput:
    """拆分正文与尾部 ```json 块；块缺失或损坏时退化为纯正文。"""
    text = raw.strip()
    body, books = text, []
    matches = list(_JSON_BLOCK_RE.finditer(text))
    if matches:
        m = matches[-1]
        try:
            data = json.loads(m.group(1))
            for b in data.get("books", []) or []:
                if isinstance(b, dict) and isinstance(b.get("candidate"), int) and isinstance(b.get("reason"), str):
                    books.append(RawBook(candidate=b["candidate"], reason=b["reason"].strip()))
            body = text[: m.start()].strip()
        except (json.JSONDecodeError, AttributeError, TypeError):
            pass
    return ParsedOutput(body=body, books=books)


def resolve_citations(body: str, candidates: list[Candidate]) -> tuple[str, list[Citation]]:
    """只认 1..len(candidates) 范围内的 [n]；越界编号从正文剔除，不产生引用。"""
    citations: list[Citation] = []
    seen: set[int] = set()
    n = len(candidates)

    def repl(m: re.Match[str]) -> str:
        idx = int(m.group(1))
        if 1 <= idx <= n:
            if idx not in seen:
                seen.add(idx)
                c = candidates[idx - 1]
                citations.append(
                    Citation(
                        marker=idx,
                        candidate=idx,
                        chunk_id=c.chunk_id,
                        book_id=c.book_id,
                        book_title=c.book_title,
                        author=c.author,
                        chapter_no=c.chapter_no,
                        chapter_label=c.chapter_label,
                        chapter_title=c.chapter_title,
                        page_start=c.page_start,
                        page_end=c.page_end,
                        text=c.text,
                    )
                )
            return m.group(0)
        return ""

    clean = _MARKER_RE.sub(repl, body)
    clean = re.sub(r"[ \t]+\n", "\n", clean).strip()
    return clean, citations
