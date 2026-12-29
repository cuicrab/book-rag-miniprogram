"""评测脚本：逐条调用 RagPipeline，输出逐条结果与汇总指标。

用法：
    python -m eval.run_eval --testset eval/testset.example.jsonl --preset full --out eval/runs/dev.jsonl

testset.jsonl 每行字段：
    id, query, mode, book_id, subtask, gold_chunks, gold_books, reference_answer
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
from eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k


def load_testset(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


async def evaluate(testset_path: str | Path, out_path: str | Path, preset: str, concurrency: int = 4) -> dict[str, Any]:
    cfg = build_config(preset)
    pipeline = build_pipeline()
    items = load_testset(testset_path)
    sem = asyncio.Semaphore(concurrency)

    async def one(item: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            t0 = time.perf_counter()
            res = await pipeline.run_chat(
                item["query"], config=cfg, book_id=item.get("book_id"), history=item.get("history") or []
            )
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        gold_chunks = set(item.get("gold_chunks") or [])
        gold_books = set(item.get("gold_books") or [])
        ranked_chunks = [c.chunk_id for c in res.citations]
        ranked_books = [b.book_id for b in res.books]
        return {
            "id": item.get("id"),
            "query": item["query"],
            "preset": preset,
            "answer": res.answer,
            "refused": res.refused,
            "mode": res.mode,
            "subtask": res.subtask,
            "citations": [asdict(c) for c in res.citations],
            "books": [asdict(b) for b in res.books],
            "latency_ms": latency_ms,
            "prompt_tokens": res.prompt_tokens,
            "completion_tokens": res.completion_tokens,
            "gold_chunks": sorted(gold_chunks),
            "gold_books": sorted(gold_books),
            "chunk_recall@5": recall_at_k(ranked_chunks, gold_chunks, 5),
            "mrr@5": mrr_at_k(ranked_chunks, gold_chunks, 5),
            "ndcg@10": ndcg_at_k(ranked_chunks, gold_chunks, 10),
            "book_recall@10": recall_at_k(ranked_books, gold_books, 10),
        }

    results = await asyncio.gather(*(one(it) for it in items))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def mean(key: str) -> float:
        return round(sum(r[key] for r in results) / len(results), 4) if results else 0.0

    summary = {
        "preset": preset,
        "n": len(results),
        "refusal_rate": round(sum(r["refused"] for r in results) / len(results), 4) if results else 0.0,
        "avg_latency_ms": mean("latency_ms"),
        "chunk_recall@5": mean("chunk_recall@5"),
        "mrr@5": mean("mrr@5"),
        "ndcg@10": mean("ndcg@10"),
        "book_recall@10": mean("book_recall@10"),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", default="eval/testset.example.jsonl")
    parser.add_argument("--preset", default="full")
    parser.add_argument("--out", default="eval/runs/dev.jsonl")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    asyncio.run(evaluate(args.testset, args.out, args.preset, args.concurrency))


if __name__ == "__main__":
    main()
