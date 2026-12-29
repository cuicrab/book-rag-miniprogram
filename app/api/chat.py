import json
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.api.deps import get_pipeline
from app.rag.config import build_config
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/api", tags=["chat"])


def _resolve_config(req: ChatRequest):
    try:
        overrides = req.config.overrides() if req.config is not None else None
        return build_config(req.preset, overrides)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    cfg = _resolve_config(req)
    pipeline = get_pipeline(request)
    session_id = req.session_id or uuid4().hex
    # TODO(第 5 周)：从 sessions / messages 表读取最近若干轮历史，并在回答后写回 messages 与 answer_logs
    result = await pipeline.run_chat(req.query, config=cfg, book_id=req.book_id, history=[])
    return ChatResponse.from_result(result, session_id)


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    cfg = _resolve_config(req)
    pipeline = get_pipeline(request)
    session_id = req.session_id or uuid4().hex

    async def gen() -> AsyncIterator[str]:
        yield _sse({"event": "session", "data": {"session_id": session_id}})
        try:
            async for evt in pipeline.stream_chat(req.query, config=cfg, book_id=req.book_id, history=[]):
                yield _sse(evt)
        except Exception as e:  # 流式响应已开始，只能以事件形式报错
            yield _sse({"event": "error", "data": {"message": str(e)}})

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
