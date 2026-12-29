from fastapi import Request

from app.rag.pipeline import RagPipeline


def get_pipeline(request: Request) -> RagPipeline:
    return request.app.state.pipeline
