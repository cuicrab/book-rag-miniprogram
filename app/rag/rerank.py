from dataclasses import replace

from starlette.concurrency import run_in_threadpool

from app.providers.base import Reranker
from app.rag.types import Candidate


async def rerank_candidates(
    reranker: Reranker, query: str, candidates: list[Candidate], *, top_k: int
) -> list[Candidate]:
    if not candidates:
        return []
    scores = await run_in_threadpool(reranker.score, query, [c.text for c in candidates])
    pairs = sorted(zip(candidates, scores), key=lambda p: p[1], reverse=True)[:top_k]
    return [replace(c, score=float(s), source="rerank") for c, s in pairs]
