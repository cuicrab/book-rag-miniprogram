from pathlib import Path

import numpy as np
import pytest

from app.providers.base import EmbeddingProvider
from app.rag.config import PRESETS, PipelineConfig
from app.rag.retrieve import LocalHybridRetriever
from app.rag.route import route
from ingest.chunk import chunk_book
from ingest.parse import ParsedBook, ParsedChapter, parse_book
from ingest.store import load_book, save_book

SAMPLE_TXT = """The Project Gutenberg eBook of 测试书

Title: 測試書

Author: 測試作者

*** START OF THE PROJECT GUTENBERG EBOOK 測試書 ***

第一回　開篇

　　這是第一回的第一段。

　　孫悟空來了。

第二回　後續

　　這是第二回的內容。

　　唐僧出發了。

*** END OF THE PROJECT GUTENBERG EBOOK 測試書 ***
"""


def _write_sample(tmp_path: Path) -> Path:
    p = tmp_path / "book.txt"
    p.write_text(SAMPLE_TXT, encoding="utf-8")
    return p


def test_parse_txt_splits_chapters_and_simplifies(tmp_path):
    book = parse_book(_write_sample(tmp_path))
    assert book.title == "测试书" and book.author == "测试作者"
    assert [c.chapter_no for c in book.chapters] == [1, 2]
    assert book.chapters[0].chapter_label == "回"
    assert book.chapters[0].title == "开篇"
    assert book.chapters[0].paragraphs == ["这是第一回的第一段。", "孙悟空来了。"]


def test_parse_txt_without_gutenberg_wrapper(tmp_path):
    p = tmp_path / "plain.txt"
    p.write_text("第1章 开始\n\n第一段。\n\n第二段。\n", encoding="utf-8")
    book = parse_book(p, simplify=False)
    assert book.title == "plain"
    assert len(book.chapters) == 1
    assert book.chapters[0].chapter_label == "章"
    assert book.chapters[0].paragraphs == ["第一段。", "第二段。"]


def test_parse_txt_without_headings_is_single_chapter(tmp_path):
    p = tmp_path / "noheading.txt"
    p.write_text("只有一段正文。\n\n还有第二段。\n", encoding="utf-8")
    book = parse_book(p, simplify=False)
    assert len(book.chapters) == 1
    assert book.chapters[0].title == "正文"
    assert book.chapters[0].paragraphs == ["只有一段正文。", "还有第二段。"]


def test_chunk_book_context_header_and_overlap(tmp_path):
    book = parse_book(_write_sample(tmp_path))
    drafts = chunk_book(book)
    assert len(drafts) == 2
    assert drafts[0][0].text == "这是第一回的第一段。孙悟空来了。"
    assert drafts[0][0].context_header == "《测试书》第 1 回 开篇"
    assert drafts[0][0].token_count == len(drafts[0][0].text)


def test_chunk_overlap_between_consecutive_chunks(tmp_path):
    p = tmp_path / "long.txt"
    para = "天地玄黄宇宙洪荒。" * 30  # 270 字
    p.write_text("第一回 长文\n\n" + para + "\n", encoding="utf-8")
    book = parse_book(p, simplify=False)
    drafts = chunk_book(book, target_tokens=100, overlap_ratio=0.1)[0]
    assert len(drafts) >= 3
    for d in drafts:
        assert len(d.text) <= 110  # target + overlap
    assert drafts[1].text.startswith(drafts[0].text[-10:])


@pytest.fixture
def store_dir(tmp_path):
    book1 = ParsedBook(
        title="西游记",
        author="吴承恩",
        chapters=[
            ParsedChapter(1, "灵根育孕源流出", ["石猴生于花果山，后拜师学艺。", "孙悟空大闹天宫，被压五行山。"], "回"),
            ParsedChapter(2, "观音奉旨上长安", ["唐僧奉唐王之命前往西天取经。"], "回"),
        ],
    )
    save_book(
        tmp_path,
        book_id=1,
        book=book1,
        drafts_by_chapter=chunk_book(book1),
        meta={"genre": "古典小说", "length_class": "长篇"},
    )
    book2 = ParsedBook(
        title="三国演义", author="罗贯中", chapters=[ParsedChapter(1, "宴桃园豪杰三结义", ["刘备关羽张飞桃园结义。"], "回")]
    )
    save_book(
        tmp_path,
        book_id=2,
        book=book2,
        drafts_by_chapter=chunk_book(book2),
        meta={"genre": "古典小说", "length_class": "长篇"},
    )
    book3 = ParsedBook(
        title="星际漫游", author="测试作者", chapters=[ParsedChapter(1, "远航", ["宇宙飞船穿越星际，探索未知星球。"], "章")]
    )
    save_book(
        tmp_path,
        book_id=3,
        book=book3,
        drafts_by_chapter=chunk_book(book3),
        meta={"genre": "科幻", "length_class": "短篇", "difficulty": "入门"},
    )
    return tmp_path


def test_save_and_load_book_roundtrip(store_dir):
    record = load_book(store_dir, 1)
    assert record is not None
    assert record["title"] == "西游记"
    assert [c["chapter_no"] for c in record["chapters"]] == [1, 2]
    assert record["chunks"][0]["chunk_id"] == 100_001
    assert record["chunks"][0]["chapter_title"] == "灵根育孕源流出"


async def test_local_bm25_companion_filters_by_chapter(store_dir):
    retriever = LocalHybridRetriever(store_dir)
    cfg = PipelineConfig(dense=False, bm25=True)

    decision = route("孙悟空大闹天宫", mode="companion", book_id=1)
    res = await retriever.retrieve("孙悟空大闹天宫", config=cfg, decision=decision, book_id=1)
    assert res and res[0].book_id == 1 and "大闹天宫" in res[0].text
    assert res[0].source == "bm25" and res[0].book_title == "西游记"

    decision2 = route("第2回唐僧去取经", mode="companion", book_id=1)
    assert decision2.chapter_ref["chapter_no"] == 2
    res2 = await retriever.retrieve("第2回唐僧去取经", config=cfg, decision=decision2, book_id=1)
    assert res2 and all(c.chapter_title == "观音奉旨上长安" for c in res2)


async def test_local_bm25_discover_applies_metadata_filters(store_dir):
    retriever = LocalHybridRetriever(store_dir)
    cfg = PipelineConfig(dense=False, bm25=True)

    decision = route("想找本不烧脑的科幻短篇", mode="discover")
    assert decision.filters["genre"] == ["科幻"]
    res = await retriever.retrieve("宇宙飞船穿越星际", config=cfg, decision=decision)
    assert res and {c.book_id for c in res} == {3}

    decision_book_filter = route("想找本古典小说长篇", mode="discover")
    res_other = await retriever.retrieve("宇宙飞船穿越星际", config=cfg, decision=decision_book_filter)
    assert res_other == []  # 科幻书被题材过滤掉


async def test_local_bm25_returns_empty_when_bm25_disabled(store_dir):
    retriever = LocalHybridRetriever(store_dir)
    cfg = PipelineConfig(dense=False, bm25=False)
    decision = route("孙悟空", mode="companion", book_id=1)
    assert await retriever.retrieve("孙悟空", config=cfg, decision=decision, book_id=1) == []


class FakeEmbedder(EmbeddingProvider):
    """测试用 3 维词袋向量：孙悟空→第 0 维、宇宙飞船/星际→第 1 维、其他→第 2 维。"""

    model_name = "fake-embedder"
    dim = 3

    def encode(self, texts, *, batch_size=16):
        rows = []
        for t in texts:
            v = [0.0, 0.0, 0.0]
            if "孙悟空" in t:
                v[0] = 1.0
            if "宇宙飞船" in t or "星际" in t:
                v[1] = 1.0
            if v == [0.0, 0.0, 0.0]:
                v[2] = 1.0
            rows.append(v)
        return np.asarray(rows, dtype=np.float32)


async def test_dense_retrieval_uses_embedder_and_writes_cache(store_dir):
    embedder = FakeEmbedder()
    retriever = LocalHybridRetriever(store_dir, embedder=embedder)
    cfg = PipelineConfig(dense=True, bm25=False)

    decision = route("孙悟空大闹天宫", mode="companion", book_id=1)
    res = await retriever.retrieve("孙悟空", config=cfg, decision=decision, book_id=1)
    assert res and res[0].source == "dense" and res[0].book_id == 1
    assert "孙悟空" in res[0].text and res[0].score > 0.9
    assert (store_dir / "embeddings" / "book_1.npy").exists()
    assert (store_dir / "embeddings" / "book_1.json").exists()

    # 章节过滤同样作用于向量路
    decision2 = route("第2回唐僧去取经", mode="companion", book_id=1)
    res2 = await retriever.retrieve("唐僧取经", config=cfg, decision=decision2, book_id=1)
    assert res2 and all(c.chapter_title == "观音奉旨上长安" for c in res2)


async def test_dense_discover_respects_metadata_filters(store_dir):
    retriever = LocalHybridRetriever(store_dir, embedder=FakeEmbedder())
    cfg = PipelineConfig(dense=True, bm25=False)
    decision = route("想找本不烧脑的科幻短篇", mode="discover")
    res = await retriever.retrieve("宇宙飞船", config=cfg, decision=decision)
    assert res and {c.book_id for c in res} == {3}


async def test_hybrid_fuses_two_paths_with_rrf(store_dir):
    retriever = LocalHybridRetriever(store_dir, embedder=FakeEmbedder())
    cfg = PipelineConfig(dense=True, bm25=True, rrf_k=60, fused_top_k=10)

    # 伴读范围内：两路都有结果 → 统一 source=rrf，且按 chunk_id 去重
    decision = route("孙悟空大闹天宫", mode="companion", book_id=1)
    res = await retriever.retrieve("孙悟空大闹天宫", config=cfg, decision=decision, book_id=1)
    assert res and all(c.source == "rrf" for c in res)
    assert len({c.chunk_id for c in res}) == len(res)
    assert res[0].book_id == 1 and "孙悟空" in "".join(c.text for c in res[:2])

    # 两路都启用但只开一路有结果时，退化为单路结果（source 保持 bm25/dense）
    only_bm25 = await retriever.retrieve("桃园结义", config=cfg, decision=route("桃园结义", mode="companion", book_id=2), book_id=2)
    assert only_bm25


async def test_dense_only_config_returns_empty_without_embedder(store_dir):
    retriever = LocalHybridRetriever(store_dir)  # 无 embedder
    cfg = PRESETS["basic_rag"]
    decision = route("孙悟空", mode="companion", book_id=1)
    assert await retriever.retrieve("孙悟空", config=cfg, decision=decision, book_id=1) == []
