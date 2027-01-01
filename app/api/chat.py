import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.deps import get_pipeline, get_records
from app.core.records import RecordStore, now_iso
from app.rag.config import PipelineConfig, build_config
from app.rag.types import ChatResult
from app.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


def _resolve_config(req: ChatRequest) -> PipelineConfig:
    try:
        overrides = req.config.overrides() if req.config is not None else None
        return build_config(req.preset, overrides)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def _resolve_book_id(req: ChatRequest, session: dict[str, Any]) -> int | None:
    """显式传 book_id（含 null）则覆盖绑定；未传则沿用会话绑定的当前书。"""
    if "book_id" in req.model_fields_set:
        return req.book_id
    return session.get("book_id")


def _resolve_history(req: ChatRequest, records: RecordStore, session_id: str, cfg: PipelineConfig) -> list[dict[str, str]]:
    """请求显式带 history 时优先用请求的，否则取会话最近 cfg.history_turns 轮。"""
    if req.history is not None:
        return [m.model_dump() for m in req.history]
    return records.recent_history(session_id, cfg.history_turns)


def _candidates_from_trace(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stages = []
    for st in trace:
        if st.get("stage") in ("retrieve", "rerank"):
            info = st.get("info") or {}
            stages.append({"stage": st["stage"], "returned": info.get("returned"), "candidates": info.get("candidates", [])})
    return stages


def _build_log(*, session_id: str, question: str, result: ChatResult, latency_ms: float) -> dict[str, Any]:
    trace = [asdict(t) for t in result.trace]
    return {
        "session_id": session_id,
        "question": question,
        "rewritten_query": result.rewritten_query,
        "mode": result.mode,
        "subtask": result.subtask,
        "refused": result.refused,
        "answer": result.answer,
        "citations": [asdict(c) for c in result.citations],
        "books": [asdict(b) for b in result.books],
        "candidates": _candidates_from_trace(trace),
        "prompt": result.prompt_messages,
        "raw_output": result.raw_output,
        "latency_ms": latency_ms,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "model": result.model,
        "config": result.config,
        "trace": trace,
        "created_at": now_iso(),
    }


def _persist_turn(
    records: RecordStore,
    *,
    session_id: str,
    question: str,
    answer: str,
    book_id: int | None,
    log: dict[str, Any],
) -> None:
    try:
        records.record_turn(session_id, question=question, answer=answer, book_id=book_id)
        records.append_log(log)
    except OSError as e:  # 落盘失败不影响本次回答返回
        logger.warning("记录会话/日志失败：%s", e)


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    cfg = _resolve_config(req)
    pipeline = get_pipeline(request)
    records = get_records(request)
    session_id = req.session_id or uuid4().hex
    session = records.get_or_create_session(session_id)
    book_id = _resolve_book_id(req, session)
    history = _resolve_history(req, records, session_id, cfg)

    t0 = time.perf_counter()
    result = await pipeline.run_chat(req.query, config=cfg, book_id=book_id, history=history)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    _persist_turn(
        records,
        session_id=session_id,
        question=req.query,
        answer=result.answer,
        book_id=book_id,
        log=_build_log(session_id=session_id, question=req.query, result=result, latency_ms=latency_ms),
    )
    return ChatResponse.from_result(result, session_id)


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    cfg = _resolve_config(req)
    pipeline = get_pipeline(request)
    records = get_records(request)
    session_id = req.session_id or uuid4().hex
    session = records.get_or_create_session(session_id)
    book_id = _resolve_book_id(req, session)
    history = _resolve_history(req, records, session_id, cfg)

    async def gen() -> AsyncIterator[str]:
        yield _sse({"event": "session", "data": {"session_id": session_id, "book_id": book_id}})
        t0 = time.perf_counter()
        meta: dict[str, Any] = {}
        done: dict[str, Any] | None = None
        try:
            async for evt in pipeline.stream_chat(req.query, config=cfg, book_id=book_id, history=history):
                if evt["event"] == "meta":
                    meta = evt["data"]
                elif evt["event"] == "done":
                    done = evt["data"]
                yield _sse(evt)
        except Exception as e:  # 流式响应已开始，只能以事件形式报错
            yield _sse({"event": "error", "data": {"message": str(e)}})
            return

        if done is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            trace = done.get("trace") or []
            log = {
                "session_id": session_id,
                "question": req.query,
                "rewritten_query": meta.get("rewritten_query", ""),
                "mode": meta.get("mode", ""),
                "subtask": meta.get("subtask", ""),
                "refused": bool(done.get("refused")),
                "answer": done.get("answer", ""),
                "citations": done.get("citations", []),
                "books": done.get("books", []),
                "candidates": _candidates_from_trace(trace),
                "prompt": None,  # 流式暂不落 Prompt 与模型原始输出
                "raw_output": None,
                "latency_ms": latency_ms,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "model": "",
                "config": asdict(cfg),
                "trace": trace,
                "created_at": now_iso(),
            }
            _persist_turn(
                records,
                session_id=session_id,
                question=req.query,
                answer=done.get("answer", ""),
                book_id=book_id,
                log=log,
            )

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
