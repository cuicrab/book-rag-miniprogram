from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from typing import Any

from app.providers.base import LLMProvider, Reranker
from app.rag.config import PipelineConfig
from app.rag.generate import parse_output, resolve_citations
from app.rag.prompts import REFUSAL_MESSAGE, build_answer_prompt
from app.rag.rerank import rerank_candidates
from app.rag.retrieve import NullRetriever, Retriever
from app.rag.rewrite import rewrite_query
from app.rag.route import detect_mode, route
from app.rag.shape import shape_discover
from app.rag.types import BookRec, Candidate, ChatResult, Citation, Mode, RouteDecision, StageTrace


def _ms_since(t: float) -> float:
    return round((time.perf_counter() - t) * 1000, 2)


def _brief(candidates: list[Candidate], n: int | None = None) -> list[dict[str, Any]]:
    rows = candidates if n is None else candidates[:n]
    return [
        {"chunk_id": c.chunk_id, "book_id": c.book_id, "score": round(c.score, 4), "source": c.source}
        for c in rows
    ]


def _finalize(raw: str, candidates: list[Candidate], mode: Mode) -> tuple[str, list[Citation], list[BookRec]]:
    parsed = parse_output(raw)
    clean_body, citations = resolve_citations(parsed.body, candidates)
    books = shape_discover(candidates, parsed.books, citations) if mode == "discover" else []
    return clean_body, citations, books


@dataclass
class _Prepared:
    cfg: PipelineConfig
    mode: Mode
    decision: RouteDecision
    rewritten: str
    candidates: list[Candidate]
    messages: list[dict[str, str]]
    trace: list[StageTrace]
    refused: bool = False
    refusal_reason: str = ""


class RagPipeline:
    """一次问答的完整链路：路由 → 改写 → 检索 → 重排 → 拒答判断 → 生成 → 校验 → 整形。

    依赖全部由构造器注入，便于单测与替换（FakeLLM / NullRetriever / 真实实现共用同一入口）。
    """

    def __init__(self, *, llm: LLMProvider, retriever: Retriever | None = None, reranker: Reranker | None = None):
        self.llm = llm
        self.retriever: Retriever = retriever or NullRetriever()
        self.reranker = reranker

    async def _prepare(
        self,
        query: str,
        cfg: PipelineConfig,
        book_id: int | None,
        history: list[dict[str, str]],
    ) -> _Prepared:
        trace: list[StageTrace] = []
        mode = detect_mode(book_id)

        t = time.perf_counter()
        decision = route(query, mode=mode, book_id=book_id)
        trace.append(
            StageTrace(
                "route",
                _ms_since(t),
                {
                    "mode": mode,
                    "subtask": decision.subtask,
                    "chapter_ref": decision.chapter_ref,
                    "filters": decision.filters,
                },
            )
        )

        rewritten = query
        if cfg.rewrite:
            t = time.perf_counter()
            rewritten, used_llm = await rewrite_query(query, history, llm=self.llm)
            trace.append(StageTrace("rewrite", _ms_since(t), {"rewritten": rewritten, "used_llm": used_llm}))
        decision.rewritten_query = rewritten

        candidates: list[Candidate] = []
        if cfg.use_retrieval:
            t = time.perf_counter()
            candidates = await self.retriever.retrieve(rewritten, config=cfg, decision=decision, book_id=book_id)
            trace.append(StageTrace("retrieve", _ms_since(t), {"returned": len(candidates), "candidates": _brief(candidates)}))

            if cfg.rerank and self.reranker is not None and candidates:
                t = time.perf_counter()
                candidates = await rerank_candidates(self.reranker, rewritten, candidates, top_k=cfg.rerank_top_k)
                trace.append(StageTrace("rerank", _ms_since(t), {"returned": len(candidates), "candidates": _brief(candidates)}))
            else:
                candidates = candidates[: cfg.rerank_top_k]

            if not candidates:
                trace.append(StageTrace("refusal", 0.0, {"reason": "no_candidates"}))
                return _Prepared(cfg, mode, decision, rewritten, [], [], trace, True, "no_candidates")
            if cfg.score_threshold is not None and candidates[0].score < cfg.score_threshold:
                trace.append(
                    StageTrace(
                        "refusal",
                        0.0,
                        {"reason": "below_threshold", "top_score": candidates[0].score, "threshold": cfg.score_threshold},
                    )
                )
                return _Prepared(cfg, mode, decision, rewritten, candidates, [], trace, True, "below_threshold")

        messages = build_answer_prompt(
            query=query,
            candidates=candidates,
            mode=mode,
            subtask=decision.subtask,
            history=history,
            rewritten_query=rewritten,
        )
        return _Prepared(cfg, mode, decision, rewritten, candidates, messages, trace)

    async def run_chat(
        self,
        query: str,
        *,
        config: PipelineConfig | None = None,
        book_id: int | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> ChatResult:
        cfg = config or PipelineConfig()
        p = await self._prepare(query, cfg, book_id, history or [])
        if p.refused:
            return ChatResult(
                answer=REFUSAL_MESSAGE,
                refused=True,
                mode=p.mode,
                subtask=p.decision.subtask,
                rewritten_query=p.rewritten,
                trace=p.trace,
                config=asdict(cfg),
            )

        t = time.perf_counter()
        resp = await self.llm.complete(p.messages, temperature=cfg.temperature, max_tokens=cfg.max_output_tokens)
        p.trace.append(
            StageTrace(
                "generate",
                _ms_since(t),
                {"model": resp.model, "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens},
            )
        )
        answer, citations, books = _finalize(resp.text, p.candidates, p.mode)
        return ChatResult(
            answer=answer,
            citations=citations,
            books=books,
            refused=False,
            mode=p.mode,
            subtask=p.decision.subtask,
            rewritten_query=p.rewritten,
            raw_output=resp.text,
            prompt_messages=p.messages,
            trace=p.trace,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            model=resp.model,
            config=asdict(cfg),
        )

    async def stream_chat(
        self,
        query: str,
        *,
        config: PipelineConfig | None = None,
        book_id: int | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """事件流：meta → delta* → citations → books → done（拒答时 meta → delta → done）。

        TODO(第 7 周)：delta 目前会把尾部 ```json 块一并下发，小程序端需按 ```json 起始位置隐藏。
        """
        cfg = config or PipelineConfig()
        p = await self._prepare(query, cfg, book_id, history or [])
        yield {
            "event": "meta",
            "data": {"mode": p.mode, "subtask": p.decision.subtask, "rewritten_query": p.rewritten, "refused": p.refused},
        }
        if p.refused:
            yield {"event": "delta", "data": REFUSAL_MESSAGE}
            yield {
                "event": "done",
                "data": {
                    "answer": REFUSAL_MESSAGE,
                    "citations": [],
                    "books": [],
                    "refused": True,
                    "trace": [asdict(s) for s in p.trace],
                },
            }
            return

        t = time.perf_counter()
        parts: list[str] = []
        async for delta in self.llm.stream(p.messages, temperature=cfg.temperature, max_tokens=cfg.max_output_tokens):
            parts.append(delta)
            yield {"event": "delta", "data": delta}
        raw = "".join(parts)
        p.trace.append(StageTrace("generate", _ms_since(t), {"model": "", "prompt_tokens": 0, "completion_tokens": 0}))

        answer, citations, books = _finalize(raw, p.candidates, p.mode)
        yield {"event": "citations", "data": [asdict(c) for c in citations]}
        yield {"event": "books", "data": [asdict(b) for b in books]}
        yield {
            "event": "done",
            "data": {
                "answer": answer,
                "citations": [asdict(c) for c in citations],
                "books": [asdict(b) for b in books],
                "refused": False,
                "trace": [asdict(s) for s in p.trace],
            },
        }
