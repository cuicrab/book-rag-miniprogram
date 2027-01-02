"""评测脚本：逐条调用 RagPipeline，输出逐条结果与按子任务分层的汇总指标。

用法：
    # 完整链路（含生成）
    python -m eval.run_eval --testset eval/testset.example.jsonl --preset full --out eval/runs/dev.jsonl
    # 只测检索（路由→改写→检索→重排，不调生成模型）
    python -m eval.run_eval --testset eval/dev.jsonl --retrieval-only --override '{"dense": false, "bm25": true}'

testset.jsonl 每行字段：
    id, query, mode, book_id, subtask, gold_chunks, gold_books, reference_answer
    可选：no_answer（true 表示知识库里没有答案，用于测拒答）、history（多轮历史 [{"role","content"}]）

指标取数：从 trace 的 retrieve/rerank 阶段读取完整候选顺序（不是模型正文引用的 citations）：
    带 gold_chunks 的题：chunk Recall@5、MRR@5、nDCG@10
    带 gold_books 的题：按候选顺序对 book_id 去重取首次出现，算书级 Recall@10、nDCG@10
TODO(第 8 周)：接入 RAGAS（Faithfulness / Answer Relevancy），固定裁判模型与温度 0。
"""

import argparse
import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from app.rag.config import build_config
from app.rag.factory import build_pipeline
from app.rag.types import StageTrace
from eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k

METRIC_KEYS = ("chunk_recall@5", "mrr@5", "ndcg@10", "book_recall@10", "book_ndcg@10")


def load_testset(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def parse_overrides(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--override 不是合法 JSON：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("--override 必须是 JSON 对象，例如 '{\"dense\": false, \"bm25\": true}'")
    return data


def ranking_from_trace(trace: list[StageTrace]) -> list[dict[str, Any]]:
    """取检索排序：有 rerank 阶段用重排后的顺序，否则用 retrieve 阶段的完整候选。"""
    by_stage = {s.stage: s.info.get("candidates") or [] for s in trace if s.stage in ("retrieve", "rerank")}
    if "rerank" in by_stage:
        return by_stage["rerank"]
    return by_stage.get("retrieve", [])


def ranked_chunk_ids(candidates: list[dict[str, Any]]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for c in candidates:
        cid = c.get("chunk_id")
        if cid is not None and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def ranked_book_ids(candidates: list[dict[str, Any]]) -> list[int]:
    """书级排序：按候选顺序对 book_id 去重取首次出现。"""
    out: list[int] = []
    seen: set[int] = set()
    for c in candidates:
        bid = c.get("book_id")
        if bid is not None and bid not in seen:
            seen.add(bid)
            out.append(bid)
    return out


async def _evaluate_item(
    pipeline: Any, item: dict[str, Any], cfg: Any, preset: str, retrieval_only: bool
) -> dict[str, Any]:
    history = item.get("history") or []
    t0 = time.perf_counter()
    if retrieval_only:
        prepared = await pipeline._prepare(item["query"], cfg, item.get("book_id"), history)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        trace = prepared.trace
        mode, predicted_subtask = prepared.mode, prepared.decision.subtask
        rewritten_query = prepared.rewritten
        refused = prepared.refused
        answer, citations, books = "", [], []
        prompt_tokens = completion_tokens = 0
        model = ""
    else:
        res = await pipeline.run_chat(
            item["query"], config=cfg, book_id=item.get("book_id"), history=history
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        trace = res.trace
        mode, predicted_subtask = res.mode, res.subtask
        rewritten_query = res.rewritten_query
        refused = res.refused
        answer = res.answer
        citations = [asdict(c) for c in res.citations]
        books = [asdict(b) for b in res.books]
        prompt_tokens, completion_tokens, model = res.prompt_tokens, res.completion_tokens, res.model

    candidates = ranking_from_trace(trace)
    ranked_chunks = ranked_chunk_ids(candidates)
    ranked_books = ranked_book_ids(candidates)
    gold_chunks = set(item.get("gold_chunks") or [])
    gold_books = set(item.get("gold_books") or [])

    return {
        "id": item.get("id"),
        "query": item["query"],
        "preset": preset,
        "retrieval_only": retrieval_only,
        "no_answer": bool(item.get("no_answer", False)),
        "answer": answer,
        "refused": refused,
        "mode": mode,
        "subtask": item.get("subtask") or predicted_subtask,
        "predicted_subtask": predicted_subtask,
        "rewritten_query": rewritten_query,
        "citations": citations,
        "books": books,
        "retrieval_candidates": candidates,
        "ranked_chunks": ranked_chunks,
        "ranked_books": ranked_books,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "model": model,
        "gold_chunks": sorted(gold_chunks),
        "gold_books": sorted(gold_books),
        "chunk_recall@5": recall_at_k(ranked_chunks, gold_chunks, 5) if gold_chunks else None,
        "mrr@5": mrr_at_k(ranked_chunks, gold_chunks, 5) if gold_chunks else None,
        "ndcg@10": ndcg_at_k(ranked_chunks, gold_chunks, 10) if gold_chunks else None,
        "book_recall@10": recall_at_k(ranked_books, gold_books, 10) if gold_books else None,
        "book_ndcg@10": ndcg_at_k(ranked_books, gold_books, 10) if gold_books else None,
    }


def _block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    block: dict[str, Any] = {
        "n": n,
        "refusal_rate": round(sum(1 for r in rows if r["refused"]) / n, 4) if n else None,
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 4) if n else None,
    }
    for key in METRIC_KEYS:
        vals = [r[key] for r in rows if r[key] is not None]
        block[key] = round(sum(vals) / len(vals), 4) if vals else None
    return block


def summarize(
    results: list[dict[str, Any]], *, preset: str, overrides: dict[str, Any], retrieval_only: bool
) -> dict[str, Any]:
    subtasks = sorted({r["subtask"] for r in results})
    return {
        "preset": preset,
        "overrides": overrides,
        "retrieval_only": retrieval_only,
        **_block(results),
        "no_answer": _block([r for r in results if r["no_answer"]]),
        "by_subtask": {st: _block([r for r in results if r["subtask"] == st]) for st in subtasks},
    }


_TABLE_COLUMNS = (
    ("subtask", 22),
    ("n", 4),
    ("chunk_R@5", 10),
    ("MRR@5", 8),
    ("nDCG@10", 9),
    ("book_R@10", 10),
    ("book_nDCG@10", 13),
    ("refusal", 8),
    ("avg_ms", 9),
)


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def format_table(summary: dict[str, Any]) -> str:
    rows: list[tuple[str, dict[str, Any]]] = [("overall", summary)]
    rows.extend(summary["by_subtask"].items())
    if summary["no_answer"]["n"]:
        rows.append(("no_answer", summary["no_answer"]))
    lines = [
        f"preset={summary['preset']} overrides={json.dumps(summary['overrides'], ensure_ascii=False)} "
        f"retrieval_only={summary['retrieval_only']}",
        "  ".join(name.ljust(width) for name, width in _TABLE_COLUMNS),
    ]
    for label, block in rows:
        values = [
            label,
            block["n"],
            block["chunk_recall@5"],
            block["mrr@5"],
            block["ndcg@10"],
            block["book_recall@10"],
            block["book_ndcg@10"],
            block["refusal_rate"],
            block["avg_latency_ms"],
        ]
        lines.append("  ".join(_fmt(v).ljust(width) for v, (_, width) in zip(values, _TABLE_COLUMNS)))
    return "\n".join(lines)


async def evaluate(
    testset_path: str | Path,
    out_path: str | Path,
    preset: str = "full",
    concurrency: int = 4,
    *,
    overrides: dict[str, Any] | None = None,
    retrieval_only: bool = False,
) -> dict[str, Any]:
    effective = dict(overrides or {})
    if retrieval_only:
        # 只测检索时不调 LLM 改写（除非 --override 显式指定 rewrite）
        effective.setdefault("rewrite", False)
    cfg = build_config(preset, effective or None)
    pipeline = build_pipeline()
    items = load_testset(testset_path)
    sem = asyncio.Semaphore(concurrency)
    if items:
        # 预热：加载书库、BM25 索引与向量缓存，避免首题延迟混入冷启动耗时（不调生成模型）
        await pipeline._prepare("预热", cfg, None, [])

    async def one(item: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await _evaluate_item(pipeline, item, cfg, preset, retrieval_only)

    results = await asyncio.gather(*(one(it) for it in items))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = summarize(results, preset=preset, overrides=effective, retrieval_only=retrieval_only)
    print(format_table(summary))
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 问答评测：检索指标 + 分层汇总")
    parser.add_argument("--testset", default="eval/testset.example.jsonl")
    parser.add_argument("--preset", default="full")
    parser.add_argument("--out", default="eval/runs/dev.jsonl")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--override", default=None, help='JSON 覆盖 PipelineConfig，如 \'{"dense": false, "bm25": true}\'')
    parser.add_argument(
        "--retrieval-only",
        "--skip-llm",
        dest="retrieval_only",
        action="store_true",
        help="只跑路由→改写→检索→重排，不调生成模型",
    )
    args = parser.parse_args()
    try:
        overrides = parse_overrides(args.override)
        asyncio.run(
            evaluate(
                args.testset,
                args.out,
                args.preset,
                args.concurrency,
                overrides=overrides,
                retrieval_only=args.retrieval_only,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
