from __future__ import annotations

from dataclasses import replace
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
    """占位检索器：建库完成前返回空结果，链路上表现为明确拒答。"""

    async def retrieve(
        self, query: str, *, config: PipelineConfig, decision: RouteDecision, book_id: int | None = None
    ) -> list[Candidate]:
        return []


class PgHybridRetriever:
    """TODO(第 2-4 周)：pgvector 稠密检索 + BM25 稀疏检索 + 元数据前置过滤 + RRF 融合。

    实现要点：
    - 过滤先于召回：伴读用 book_id + chapters.chapter_no（来自 decision.chapter_ref），发现用 books 的元数据字段（decision.filters）
    - 向量路：Chunk.embedding.cosine_distance(qvec) ORDER BY ... LIMIT config.dense_top_k
    - 稀疏路：rank_bm25（jieba 分词，语料缓存到磁盘）；book_id/章节过滤同样先作用于候选集
    - 两路各自返回 list[Candidate] 后交给 rrf_fuse(k=config.rrf_k, top_k=config.fused_top_k)
    - 返回的 Candidate 需带齐 book_title / author / chapter_label / chapter_title / 页码，供引用与 Prompt 使用
    """

    async def retrieve(
        self, query: str, *, config: PipelineConfig, decision: RouteDecision, book_id: int | None = None
    ) -> list[Candidate]:
        raise NotImplementedError("PgHybridRetriever 待建库完成后实现，见类 docstring")
