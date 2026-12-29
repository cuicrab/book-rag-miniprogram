"""本地 JSON 书库：第 1 周单本书问答用。

结构对应 PostgreSQL 三张表（books / chapters / chunks），后续迁移 pgvector 时可平滑搬过去。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ingest.chunk import ChunkDraft
from ingest.parse import ParsedBook

CHUNK_ID_BASE = 100_000  # chunk_id = book_id * 100_000 + 序号（1 起）
_BOOK_DEFAULTS: dict[str, Any] = {
    "genre": None,
    "length_class": None,
    "age_range": None,
    "difficulty": None,
    "summary": None,
    "tags": [],
}


def _books_dir(store_dir: str | Path) -> Path:
    return Path(store_dir) / "books"


def next_book_id(store_dir: str | Path) -> int:
    ids = [int(p.stem) for p in _books_dir(store_dir).glob("*.json") if p.stem.isdigit()]
    return max(ids, default=0) + 1


def build_book_record(
    book_id: int, book: ParsedBook, drafts_by_chapter: list[list[ChunkDraft]], meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    if len(drafts_by_chapter) != len(book.chapters):
        raise ValueError("drafts_by_chapter 必须与 book.chapters 一一对应")
    chapters: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []
    idx = 0
    for sort_order, (ch, drafts) in enumerate(zip(book.chapters, drafts_by_chapter)):
        chapters.append(
            {
                "chapter_id": book_id * 1000 + sort_order,
                "book_id": book_id,
                "chapter_no": ch.chapter_no,
                "chapter_label": ch.chapter_label or "",
                "title": ch.title,
                "page_start": ch.page_start,
                "page_end": ch.page_end,
                "sort_order": sort_order,
            }
        )
        for d in drafts:
            idx += 1
            if idx >= CHUNK_ID_BASE:
                raise ValueError("单本书 chunk 数超过 99999，需要调整 CHUNK_ID_BASE")
            chunks.append(
                {
                    "chunk_id": book_id * CHUNK_ID_BASE + idx,
                    "book_id": book_id,
                    "chapter_no": ch.chapter_no,
                    "chapter_label": ch.chapter_label or "",
                    "chapter_title": ch.title,
                    "seq": d.seq,
                    "text": d.text,
                    "context_header": d.context_header,
                    "token_count": d.token_count,
                    "page_start": d.page_start,
                    "page_end": d.page_end,
                }
            )
    record: dict[str, Any] = {
        "book_id": book_id,
        "isbn": book.isbn,
        "title": book.title,
        "author": book.author,
        "source": book.source,
        **_BOOK_DEFAULTS,
    }
    if meta:
        record.update(meta)
    record["book_id"] = book_id
    record["chapters"] = chapters
    record["chunks"] = chunks
    return record


def save_book(
    store_dir: str | Path,
    *,
    book_id: int,
    book: ParsedBook,
    drafts_by_chapter: list[list[ChunkDraft]],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = build_book_record(book_id, book, drafts_by_chapter, meta)
    path = _books_dir(store_dir) / f"{book_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return record


def load_book(store_dir: str | Path, book_id: int) -> dict[str, Any] | None:
    path = _books_dir(store_dir) / f"{book_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_all_books(store_dir: str | Path) -> list[dict[str, Any]]:
    books_dir = _books_dir(store_dir)
    if not books_dir.exists():
        return []
    records = []
    for path in sorted(books_dir.glob("*.json"), key=lambda p: (not p.stem.isdigit(), int(p.stem) if p.stem.isdigit() else 0)):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def reset_store(store_dir: str | Path) -> None:
    """清空本地书库（重建索引时用）。"""
    books_dir = _books_dir(store_dir)
    if books_dir.exists():
        shutil.rmtree(books_dir)
