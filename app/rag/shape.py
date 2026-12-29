from app.rag.generate import RawBook
from app.rag.types import BookRec, Candidate, Citation


def shape_discover(candidates: list[Candidate], raw_books: list[RawBook], citations: list[Citation]) -> list[BookRec]:
    """发现模式结果整形：把一簇片段收敛成去重后的书单（书级）。"""
    recs: list[BookRec] = []
    seen: set[int] = set()
    n = len(candidates)
    for rb in raw_books:
        if not (1 <= rb.candidate <= n):
            continue
        c = candidates[rb.candidate - 1]
        if c.book_id in seen:
            continue
        seen.add(c.book_id)
        recs.append(
            BookRec(
                book_id=c.book_id,
                title=c.book_title,
                author=c.author,
                reason=rb.reason,
                candidate=rb.candidate,
                chunk_id=c.chunk_id,
            )
        )
    if recs:
        return recs
    # 模型没给 JSON 时的兜底：按正文引用过的片段归书
    for cit in citations:
        if cit.book_id in seen:
            continue
        seen.add(cit.book_id)
        recs.append(
            BookRec(
                book_id=cit.book_id,
                title=cit.book_title,
                author=cit.author,
                reason="",
                candidate=cit.candidate,
                chunk_id=cit.chunk_id,
            )
        )
    return recs
