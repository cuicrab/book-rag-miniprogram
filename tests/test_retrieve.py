from app.rag.retrieve import rrf_fuse
from app.rag.types import Candidate


def c(cid: int) -> Candidate:
    return Candidate(chunk_id=cid, book_id=1, text=f"t{cid}", score=1.0)


def test_rrf_prefers_documents_ranked_high_by_both():
    dense = [c(1), c(2), c(3)]
    bm25 = [c(2), c(3), c(1)]
    fused = rrf_fuse([dense, bm25], k=60, top_k=10)
    assert [x.chunk_id for x in fused] == [2, 1, 3]
    assert all(x.source == "rrf" for x in fused)


def test_rrf_dedupes_and_respects_top_k():
    fused = rrf_fuse([[c(1), c(2)], [c(2), c(3)]], k=60, top_k=2)
    assert [x.chunk_id for x in fused] == [2, 1]
    assert len({x.chunk_id for x in fused}) == len(fused)
