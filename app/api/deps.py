from fastapi import Request

from app.core.records import RecordStore
from app.rag.pipeline import RagPipeline


def get_pipeline(request: Request) -> RagPipeline:
    return request.app.state.pipeline


def get_records(request: Request) -> RecordStore:
    return request.app.state.records
