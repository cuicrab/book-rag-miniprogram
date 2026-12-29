from app.rag.generate import parse_output, resolve_citations
from app.rag.types import Candidate


def cand(cid: int) -> Candidate:
    return Candidate(
        chunk_id=cid, book_id=1, text=f"原文{cid}", score=0.9, book_title="西游记", chapter_no=20, chapter_label="回", page_start=245
    )


def test_parse_output_splits_trailing_json_block():
    raw = '唐僧受命取经[1]。\n```json\n{"books":[{"candidate":1,"reason":"取经故事"}]}\n```'
    p = parse_output(raw)
    assert p.body == "唐僧受命取经[1]。"
    assert [(b.candidate, b.reason) for b in p.books] == [(1, "取经故事")]


def test_parse_output_without_json_falls_back_to_body():
    p = parse_output("答案[1]")
    assert p.body == "答案[1]" and p.books == []


def test_resolve_citations_drops_out_of_range_markers():
    cleaned, cits = resolve_citations("依据[1]和[9]，还有[1]。", [cand(101), cand(102)])
    assert "[9]" not in cleaned
    assert [x.marker for x in cits] == [1]
    assert cits[0].chunk_id == 101 and cits[0].page_start == 245
    assert cits[0].chapter_no == 20 and cits[0].chapter_label == "回" and cits[0].chapter_title == ""
