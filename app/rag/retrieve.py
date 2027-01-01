from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import numpy as np

from app.providers.base import EmbeddingProvider
from app.rag.config import PipelineConfig
from app.rag.types import Candidate, RouteDecision

logger = logging.getLogger(__name__)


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


class LocalHybridRetriever:
    """本地混合检索：内存 BM25 + 内存稠密向量（余弦相似度）+ RRF 融合。

    - 伴读：限定 book_id，问题里带“第 X 回/章”时按章节号过滤后召回
    - 发现：按 decision.filters 的题材 / 篇幅 / 难度 / 适读年龄先过滤书目
    - config.dense 且已配置 embedder → 向量路；config.bm25 → BM25 路；两路都有结果 → rrf_fuse
    - 向量按书缓存在 {store_dir}/embeddings/book_{book_id}.npy（+ .json 元数据，chunk 变化自动失效）
    - 未配置 embedder 时 dense 路自动跳过：只开 dense 的配置会返回空 → 管线拒答
    """

    def __init__(self, store_dir: str | Path = "data/store", embedder: EmbeddingProvider | None = None):
        self.store_dir = Path(store_dir)
        self.embedder = embedder
        self._embed_dir = self.store_dir / "embeddings"
        self._loaded = False
        self._books: dict[int, dict] = {}
        self._chunks: list[dict] = []
        self._bm25 = None
        self._embeddings: np.ndarray | None = None

    # ---------- 加载与向量缓存 ----------
    def _embedder_name(self) -> str:
        assert self.embedder is not None
        return str(
            getattr(self.embedder, "model_name", None)
            or getattr(self.embedder, "model", None)
            or type(self.embedder).__name__
        )

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32)

    def _load_or_build_book_embeddings(self, record: dict) -> np.ndarray:
        assert self.embedder is not None
        chunks = record.get("chunks", [])
        if not chunks:
            return np.zeros((0, int(self.embedder.dim)), dtype=np.float32)
        ids_sig = hashlib.sha1(",".join(str(c["chunk_id"]) for c in chunks).encode("utf-8")).hexdigest()
        npy_path = self._embed_dir / f"book_{record['book_id']}.npy"
        meta_path = self._embed_dir / f"book_{record['book_id']}.json"
        if npy_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("model") == self._embedder_name() and meta.get("ids_sha1") == ids_sig:
                    cached = np.load(npy_path)
                    if cached.shape[0] == len(chunks):
                        return cached.astype(np.float32)
            except (OSError, ValueError, json.JSONDecodeError):
                pass

        texts = [(c.get("context_header") or "") + "\n" + c["text"] for c in chunks]
        logger.info("为 book_id=%s 计算向量（%d 块，模型 %s）…", record["book_id"], len(texts), self._embedder_name())
        matrix = self._normalize(self.embedder.encode(texts))
        self._embed_dir.mkdir(parents=True, exist_ok=True)
        tmp_npy = npy_path.with_name(npy_path.stem + ".tmp.npy")
        np.save(tmp_npy, matrix)
        tmp_npy.replace(npy_path)
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(
            json.dumps(
                {
                    "model": self._embedder_name(),
                    "dim": int(matrix.shape[1]),
                    "count": len(texts),
                    "ids_sha1": ids_sig,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp_meta.replace(meta_path)
        return matrix

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import jieba
        from rank_bm25 import BM25Okapi

        from ingest.store import load_all_books

        tokens: list[list[str]] = []
        embeddings: list[np.ndarray] = []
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
                tokens.append(
                    [t for t in jieba.lcut_for_search((c.get("context_header") or "") + " " + c["text"]) if t.strip()]
                )
            if self.embedder is not None:
                embeddings.append(self._load_or_build_book_embeddings(record))
        self._bm25 = BM25Okapi(tokens) if tokens else None
        if self.embedder is not None:
            if embeddings:
                self._embeddings = np.vstack(embeddings).astype(np.float32)
            else:
                self._embeddings = np.zeros((0, int(self.embedder.dim)), dtype=np.float32)
        self._loaded = True

    # ---------- 过滤与打分 ----------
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

    @staticmethod
    def _in_scope(chunk: dict, allowed: set[int], chapter_no: int | None) -> bool:
        if chunk["book_id"] not in allowed:
            return False
        return chapter_no is None or chunk["chapter_no"] == chapter_no

    @staticmethod
    def _to_candidate(chunk: dict, score: float, source: str) -> Candidate:
        return Candidate(
            chunk_id=chunk["chunk_id"],
            book_id=chunk["book_id"],
            text=chunk["text"],
            score=round(float(score), 4),
            book_title=chunk["book_title"],
            author=chunk["author"],
            chapter_no=chunk["chapter_no"],
            chapter_label=chunk["chapter_label"],
            chapter_title=chunk["chapter_title"],
            page_start=chunk["page_start"],
            page_end=chunk["page_end"],
            source=source,
        )

    def _bm25_candidates(self, query: str, allowed: set[int], chapter_no: int | None, top_k: int) -> list[Candidate]:
        if self._bm25 is None:
            return []
        import jieba

        q_tokens = [t for t in jieba.lcut_for_search(query) if t.strip()]
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        ranked: list[tuple[float, dict]] = []
        for i, c in enumerate(self._chunks):
            if not self._in_scope(c, allowed, chapter_no):
                continue
            score = float(scores[i])
            if score > 0:
                ranked.append((score, c))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [self._to_candidate(c, s, "bm25") for s, c in ranked[:top_k]]

    def _dense_candidates(self, query: str, allowed: set[int], chapter_no: int | None, top_k: int) -> list[Candidate]:
        if self.embedder is None or self._embeddings is None:
            return []
        if self._embeddings.shape[0] != len(self._chunks) or self._embeddings.shape[0] == 0:
            return []
        q = np.asarray(self.embedder.encode([query])[0], dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm == 0 or self._embeddings.shape[1] != q.shape[0]:
            return []
        scores = self._embeddings @ (q / norm)
        idx = [i for i, c in enumerate(self._chunks) if self._in_scope(c, allowed, chapter_no) and float(scores[i]) > 0.0]
        idx.sort(key=lambda i: float(scores[i]), reverse=True)
        return [self._to_candidate(self._chunks[i], float(scores[i]), "dense") for i in idx[:top_k]]

    async def retrieve(
        self, query: str, *, config: PipelineConfig, decision: RouteDecision, book_id: int | None = None
    ) -> list[Candidate]:
        self._ensure_loaded()
        allowed = self._allowed_books(decision, book_id)
        if not allowed:
            return []
        chapter_no = None
        if book_id is not None and decision.chapter_ref:
            chapter_no = decision.chapter_ref.get("chapter_no")

        ranked_lists: list[list[Candidate]] = []
        if config.dense:
            dense = self._dense_candidates(query, allowed, chapter_no, config.dense_top_k)
            if dense:
                ranked_lists.append(dense)
        if config.bm25:
            bm25 = self._bm25_candidates(query, allowed, chapter_no, config.bm25_top_k)
            if bm25:
                ranked_lists.append(bm25)

        if not ranked_lists:
            return []
        if len(ranked_lists) == 1:
            return ranked_lists[0][: config.fused_top_k]
        return rrf_fuse(ranked_lists, k=config.rrf_k, top_k=config.fused_top_k)


class PgHybridRetriever:
    """TODO：PostgreSQL + pgvector 版混合检索（本地内存版已由 LocalHybridRetriever 打通同等逻辑）。

    实现要点：
    - 过滤先于召回：伴读用 book_id + chapters.chapter_no（来自 decision.chapter_ref），发现用 books 的元数据字段（decision.filters）
    - 向量路：Chunk.embedding.cosine_distance(qvec) ORDER BY ... LIMIT config.dense_top_k
    - 稀疏路：BM25 / tsvector；book_id/章节过滤同样先作用于候选集
    - 两路结果交给 rrf_fuse(k=config.rrf_k, top_k=config.fused_top_k)
    - 返回的 Candidate 需带齐 book_title / author / chapter_no / chapter_label / chapter_title / 页码，供引用与 Prompt 使用
    """

    async def retrieve(
        self, query: str, *, config: PipelineConfig, decision: RouteDecision, book_id: int | None = None
    ) -> list[Candidate]:
        raise NotImplementedError("PgHybridRetriever 待 PostgreSQL + pgvector 接入后实现，见类 docstring")
