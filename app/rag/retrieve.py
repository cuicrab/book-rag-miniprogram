from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Protocol

from app.rag.config import PipelineConfig
from app.rag.types import Candidate, RouteDecision


def rrf_fuse(ranked_lists: list[list[Candidate]], *, k: int = 60, top_k: int = 20) -> list[Candidate]:
    """Reciprocal Rank Fusion：只看排名不看分数，合并多路召回结果。"""
    scores: dict[int, float] = {}
    first: dict[int, Candidate] = {}
    for ranked in ranked_lists:
        for rank, c in enumerate(ranked, start=1):
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(c.chunk_id, c)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [replace(first[cid], score=score, source="rrf") for cid, score in ordered]


class Retriever(Protocol):
    async def retrieve(
        self, query: str, *, config: PipelineConfig, decision: RouteDecision, book_id: int | None
    ) -> list[Candidate]: ...


class NullRetriever:
    """空检索器：没建库时返回空结果，链路上表现为明确拒答（单测里也可直接注入）。"""

    async def retrieve(
        self, query: str, *, config: PipelineConfig, decision: RouteDecision, book_id: int | None = None
    ) -> list[Candidate]:
        return []


class LocalBM25Retriever:
    """第 1 周单本书检索：本地 JSON 书库 + 内存 BM25（jieba 分词）。

    - 伴读：限定 book_id，问题里带“第 X 回/章”时按章节号过滤后召回
    - 发现：按 decision.filters 的题材 / 篇幅 / 难度 / 适读年龄先过滤书目
    - 稠密向量与重排尚未接入：config.dense=True 但无嵌入时仅走 BM25 路
    """

    def __init__(self, store_dir: str | Path = "data/store"):
        self.store_dir = Path(store_dir)
        self._loaded = False
        self._books: dict[int, dict] = {}
        self._chunks: list[dict] = []
        self._bm25 = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import jieba
        from rank_bm25 import BM25Okapi

        from ingest.store import load_all_books

        tokens: list[list[str]] = []
        for record in load_all_books(self.store_dir):
            book_id = record["book_id"]
            self._books[book_id] = record
            for c in record.get("chunks", []):
                self._chunks.append(
                    {
                        "chunk_id": c["chunk_id"],
                        "book_id": book_id,
                        "book_title": record.get("title", ""),
                        "author": record.get("author") or "",
                        "chapter_no": c.get("chapter_no"),
                        "chapter_label": c.get("chapter_label") or "",
                        "chapter_title": c.get("chapter_title") or "",
                        "text": c["text"],
                        "page_start": c.get("page_start"),
                        "page_end": c.get("page_end"),
                    }
                )
                tokens.append([t for t in jieba.lcut_for_search((c.get("context_header") or "") + " " + c["text"]) if t.strip()])
        self._bm25 = BM25Okapi(tokens) if tokens else None
        self._loaded = True

    def _allowed_books(self, decision: RouteDecision, book_id: int | None) -> set[int]:
        if book_id is not None:
            return {book_id} if book_id in self._books else set()
        filters = decision.filters or {}
        allowed: set[int] = set()
        for bid, book in self._books.items():
            genres = filters.get("genre")
            if genres:
                tags = set(book.get("tags") or [])
                if book.get("genre") not in genres and not tags.intersection(genres):
                    continue
            if "length_class" in filters and book.get("length_class") != filters["length_class"]:
                continue
            if "difficulty" in filters and book.get("difficulty") != filters["difficulty"]:
                continue
            if "age_range" in filters and book.get("age_range") != filters["age_range"]:
                continue
            allowed.add(bid)
        return allowed

    async def retrieve(
        self, query: str, *, config: PipelineConfig, decision: RouteDecision, book_id: int | None = None
    ) -> list[Candidate]:
        self._ensure_loaded()
        if self._bm25 is None or not config.bm25:
            # TODO(第 4 周)：dense=True 时接 bge-m3 / 云端 embedding 向量检索，再与 BM25 做 RRF
            return []
        allowed = self._allowed_books(decision, book_id)
        if not allowed:
            return []
        chapter_no = None
        if book_id is not None and decision.chapter_ref:
            chapter_no = decision.chapter_ref.get("chapter_no")

        import jieba

        q_tokens = [t for t in jieba.lcut_for_search(query) if t.strip()]
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked: list[tuple[float, dict]] = []
        for i, c in enumerate(self._chunks):
            if c["book_id"] not in allowed:
                continue
            if chapter_no is not None and c["chapter_no"] != chapter_no:
                continue
            score = float(scores[i])
            if score > 0:
                ranked.append((score, c))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [
            Candidate(
                chunk_id=c["chunk_id"],
                book_id=c["book_id"],
                text=c["text"],
                score=round(score, 4),
                book_title=c["book_title"],
                author=c["author"],
                chapter_no=c["chapter_no"],
                chapter_label=c["chapter_label"],
                chapter_title=c["chapter_title"],
                page_start=c["page_start"],
                page_end=c["page_end"],
                source="bm25",
            )
            for score, c in ranked[: config.fused_top_k]
        ]


class PgHybridRetriever:
    """TODO(第 2-4 周)：pgvector 稠密检索 + BM25 稀疏检索 + 元数据前置过滤 + RRF 融合。

    实现要点：
    - 过滤先于召回：伴读用 book_id + chapters.chapter_no（来自 decision.chapter_ref），发现用 books 的元数据字段（decision.filters）
    - 向量路：Chunk.embedding.cosine_distance(qvec) ORDER BY ... LIMIT config.dense_top_k
    - 稀疏路：rank_bm25（jieba 分词，语料缓存到磁盘）；book_id/章节过滤同样先作用于候选集
    - 两路各自返回 list[Candidate] 后交给 rrf_fuse(k=config.rrf_k, top_k=config.fused_top_k)
    - 返回的 Candidate 需带齐 book_title / author / chapter_no / chapter_label / chapter_title / 页码，供引用与 Prompt 使用
    """

    async def retrieve(
        self, query: str, *, config: PipelineConfig, decision: RouteDecision, book_id: int | None = None
    ) -> list[Candidate]:
        raise NotImplementedError("PgHybridRetriever 待建库完成后实现，见类 docstring")
