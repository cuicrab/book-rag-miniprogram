import json

import pytest

from app.providers.base import LLMProvider, LLMResponse
from app.rag.pipeline import RagPipeline
from app.rag.types import Candidate, StageTrace
from eval import run_eval


class FakeRetriever:
    def __init__(self, items: list[Candidate]):
        self.items = items

    async def retrieve(self, query, *, config, decision, book_id=None):
        return list(self.items)


class SpyLLM(LLMProvider):
    def __init__(self, response: str = "回答[1]。"):
        self.response = response
        self.calls = 0

    async def complete(self, messages, *, temperature: float = 0.1, max_tokens: int = 600) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=self.response, model="spy-llm", prompt_tokens=10, completion_tokens=5)

    async def stream(self, messages, *, temperature: float = 0.1, max_tokens: int = 600):
        yield self.response


def cand(chunk_id: int, book_id: int, title: str) -> Candidate:
    return Candidate(
        chunk_id=chunk_id,
        book_id=book_id,
        text=f"原文{chunk_id}",
        score=0.9,
        book_title=title,
        chapter_no=20,
        chapter_label="回",
    )


def test_ranking_from_trace_prefers_rerank_stage():
    retrieve = [{"chunk_id": 1, "book_id": 1}, {"chunk_id": 2, "book_id": 2}]
    rerank = [{"chunk_id": 2, "book_id": 2}, {"chunk_id": 1, "book_id": 1}]
    trace = [StageTrace("route", 0.1, {}), StageTrace("retrieve", 1.0, {"candidates": retrieve})]
    assert run_eval.ranking_from_trace(trace) == retrieve
    trace.append(StageTrace("rerank", 0.5, {"candidates": rerank}))
    assert run_eval.ranking_from_trace(trace) == rerank


def test_ranked_ids_dedupe_and_keep_order():
    cands = [
        {"chunk_id": 11, "book_id": 2},
        {"chunk_id": 12, "book_id": 1},
        {"chunk_id": 11, "book_id": 2},
        {"chunk_id": 13, "book_id": 2},
    ]
    assert run_eval.ranked_chunk_ids(cands) == [11, 12, 13]
    assert run_eval.ranked_book_ids(cands) == [2, 1]


def test_parse_overrides():
    assert run_eval.parse_overrides(None) == {}
    assert run_eval.parse_overrides('{"dense": false, "bm25": true}') == {"dense": False, "bm25": True}
    with pytest.raises(ValueError):
        run_eval.parse_overrides("[1, 2]")
    with pytest.raises(ValueError):
        run_eval.parse_overrides("{bad json")


async def test_evaluate_uses_trace_ranking_not_citations(tmp_path, monkeypatch):
    retriever = FakeRetriever([cand(202, 2, "三国演义"), cand(101, 1, "西游记"), cand(203, 2, "三国演义")])
    llm = SpyLLM("只看片段一[1]。")
    monkeypatch.setattr(run_eval, "build_pipeline", lambda: RagPipeline(llm=llm, retriever=retriever))
    items = [
        {
            "id": "c001",
            "query": "第20回主角干了啥",
            "mode": "companion",
            "book_id": 1,
            "subtask": "content_understanding",
            "gold_chunks": [101],
            "gold_books": [],
        },
        {
            "id": "f001",
            "query": "有没有讲英雄故事的书",
            "mode": "discover",
            "book_id": None,
            "subtask": "topic_explore",
            "gold_chunks": [],
            "gold_books": [2, 1],
        },
    ]
    testset = tmp_path / "dev.jsonl"
    testset.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    out = tmp_path / "runs" / "dev.jsonl"
    summary = await run_eval.evaluate(testset, out, "full", concurrency=1)

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    c_row, f_row = rows
    # 旧实现从 citations 取排序（模型只引用了 chunk 202）会算出 0；现在从 trace 取完整候选顺序
    assert c_row["citations"][0]["chunk_id"] == 202
    assert c_row["ranked_chunks"] == [202, 101, 203]
    assert c_row["chunk_recall@5"] == 1.0
    assert c_row["mrr@5"] == pytest.approx(0.5)
    assert c_row["ndcg@10"] == pytest.approx(0.6309, abs=1e-4)
    assert c_row["book_ndcg@10"] is None
    # 发现题：按候选顺序对 book_id 去重 → [2, 1]
    assert f_row["ranked_books"] == [2, 1]
    assert f_row["book_recall@10"] == 1.0
    assert f_row["book_ndcg@10"] == 1.0
    assert f_row["chunk_recall@5"] is None
    assert summary["n"] == 2
    assert summary["chunk_recall@5"] == 1.0
    assert summary["book_recall@10"] == 1.0
    assert set(summary["by_subtask"]) == {"content_understanding", "topic_explore"}


async def test_retrieval_only_skips_llm_and_applies_override(tmp_path, monkeypatch):
    retriever = FakeRetriever([cand(101, 1, "西游记")])
    llm = SpyLLM()
    monkeypatch.setattr(run_eval, "build_pipeline", lambda: RagPipeline(llm=llm, retriever=retriever))
    item = {
        "id": "c001",
        "query": "这本书讲了什么",
        "mode": "companion",
        "book_id": 1,
        "subtask": "content_understanding",
        "gold_chunks": [101],
        "gold_books": [],
    }
    testset = tmp_path / "dev.jsonl"
    testset.write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "dev.out.jsonl"

    summary = await run_eval.evaluate(
        testset, out, "full", 1, overrides={"dense": False, "bm25": True}, retrieval_only=True
    )
    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert llm.calls == 0
    assert summary["overrides"] == {"dense": False, "bm25": True, "rewrite": False}
    assert summary["retrieval_only"] is True
    assert row["retrieval_only"] is True and row["answer"] == "" and row["citations"] == []
    assert row["ranked_chunks"] == [101] and row["chunk_recall@5"] == 1.0

    # 对照：完整链路且 rewrite 开启时，含指代词的问题会调一次改写模型，再加一次生成
    await run_eval.evaluate(testset, out, "full", 1, overrides={"dense": False, "bm25": True})
    assert llm.calls == 2


def _row(**kw):
    base = {
        "subtask": "content_understanding",
        "refused": False,
        "latency_ms": 10.0,
        "no_answer": False,
        "chunk_recall@5": None,
        "mrr@5": None,
        "ndcg@10": None,
        "book_recall@10": None,
        "book_ndcg@10": None,
    }
    base.update(kw)
    return base


def test_summarize_strata_and_no_answer_refusal():
    rows = [
        _row(**{"chunk_recall@5": 1.0, "mrr@5": 1.0, "ndcg@10": 1.0}),
        _row(subtask="condition_search", latency_ms=20.0, **{"book_recall@10": 0.5, "book_ndcg@10": 0.4}),
        _row(subtask="condition_search", refused=True, latency_ms=30.0, no_answer=True),
    ]
    s = run_eval.summarize(rows, preset="full", overrides={}, retrieval_only=True)
    assert s["n"] == 3 and s["refusal_rate"] == round(1 / 3, 4)
    assert s["chunk_recall@5"] == 1.0 and s["book_recall@10"] == 0.5
    cs = s["by_subtask"]["condition_search"]
    assert cs["n"] == 2 and cs["refusal_rate"] == 0.5 and cs["book_recall@10"] == 0.5
    assert s["no_answer"]["n"] == 1 and s["no_answer"]["refusal_rate"] == 1.0
    assert "no_answer" in run_eval.format_table(s)
