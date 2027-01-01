from app.providers.fake import FakeLLM
from app.rag.config import PRESETS, build_config
from app.rag.pipeline import RagPipeline
from app.rag.prompts import REFUSAL_MESSAGE, build_answer_prompt
from app.rag.types import Candidate


class FakeRetriever:
    def __init__(self, items: list[Candidate]):
        self.items = items

    async def retrieve(self, query, *, config, decision, book_id=None):
        return list(self.items)


def make_candidate() -> Candidate:
    return Candidate(
        chunk_id=101,
        book_id=1,
        text="唐僧奉唐王之命前往西天取经。",
        score=0.88,
        book_title="西游记",
        author="吴承恩",
        chapter_no=12,
        chapter_label="回",
        chapter_title="玄奘秉诚建大会",
        page_start=120,
        page_end=121,
    )


async def test_full_pipeline_returns_resolved_citations():
    llm = FakeLLM('唐僧奉唐王之命前往西天取经[1]。\n```json\n{"books": []}\n```')
    pipe = RagPipeline(llm=llm, retriever=FakeRetriever([make_candidate()]))
    res = await pipe.run_chat("第12回唐僧做了什么", config=PRESETS["full"], book_id=1)
    assert not res.refused
    assert res.answer == "唐僧奉唐王之命前往西天取经[1]。"
    assert [c.chunk_id for c in res.citations] == [101]
    assert res.citations[0].page_start == 120
    assert [s.stage for s in res.trace] == ["route", "rewrite", "retrieve", "generate"]


async def test_empty_retrieval_refuses():
    pipe = RagPipeline(llm=FakeLLM(), retriever=FakeRetriever([]))
    res = await pipe.run_chat("第20回讲了什么", config=PRESETS["full"], book_id=1)
    assert res.refused and res.answer == REFUSAL_MESSAGE and res.citations == []


async def test_score_threshold_refuses():
    pipe = RagPipeline(llm=FakeLLM(), retriever=FakeRetriever([make_candidate()]))
    cfg = build_config("hybrid", {"score_threshold": 0.95})
    res = await pipe.run_chat("第12回唐僧做了什么", config=cfg, book_id=1)
    assert res.refused and res.answer == REFUSAL_MESSAGE


async def test_llm_only_skips_retrieval_and_rewrite():
    pipe = RagPipeline(llm=FakeLLM("自由回答"), retriever=FakeRetriever([]))
    res = await pipe.run_chat("想找本科幻短篇", config=PRESETS["llm_only"])
    assert not res.refused and res.answer == "自由回答"
    assert [s.stage for s in res.trace] == ["route", "generate"]


async def test_discover_books_resolved_from_candidates():
    cand2 = Candidate(chunk_id=202, book_id=2, text="三国故事", score=0.7, book_title="三国演义", author="罗贯中")
    llm = FakeLLM(
        '推荐两本[1][2]。\n```json\n{"books":[{"candidate":1,"reason":"取经故事"},{"candidate":2,"reason":"群雄逐鹿"}]}\n```'
    )
    pipe = RagPipeline(llm=llm, retriever=FakeRetriever([make_candidate(), cand2]))
    res = await pipe.run_chat("有没有讲英雄故事的书", config=PRESETS["basic_rag"])
    assert res.mode == "discover" and res.subtask == "topic_explore"
    assert [(b.book_id, b.reason) for b in res.books] == [(1, "取经故事"), (2, "群雄逐鹿")]
    assert [s.stage for s in res.trace] == ["route", "retrieve", "generate"]


async def test_stream_chat_emits_events_and_final_result():
    llm = FakeLLM('回答[1]。\n```json\n{"books": []}\n```')
    pipe = RagPipeline(llm=llm, retriever=FakeRetriever([make_candidate()]))
    events = [e async for e in pipe.stream_chat("第12回唐僧做了什么", config=PRESETS["hybrid"], book_id=1)]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "meta" and "delta" in kinds and kinds[-1] == "done"
    done = events[-1]["data"]
    assert done["answer"] == "回答[1]。" and [c["chunk_id"] for c in done["citations"]] == [101]


def test_history_markers_are_stripped_from_prompt():
    messages = build_answer_prompt(
        query="它讲了什么",
        candidates=[],
        mode="companion",
        subtask="content_understanding",
        history=[{"role": "user", "content": "第20回讲了啥"}, {"role": "assistant", "content": "讲的是黄风岭[1][2]。"}],
    )
    assert messages[1] == {"role": "user", "content": "第20回讲了啥"}
    assert messages[2] == {"role": "assistant", "content": "讲的是黄风岭。"}
