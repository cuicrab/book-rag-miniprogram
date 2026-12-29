from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.db import get_db
from app.models.tables import AnswerLog, Book, Chunk
from app.schemas.book import AnswerLogOut

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/logs", response_model=list[AnswerLogOut])
def list_logs(limit: int = Query(default=50, ge=1, le=500), db: Session = Depends(get_db)) -> list[AnswerLog]:
    stmt = select(AnswerLog).order_by(AnswerLog.log_id.desc()).limit(limit)
    return list(db.execute(stmt).scalars().all())


@router.get("/stats")
def stats(db: Session = Depends(get_db)) -> dict[str, int]:
    return {
        "books": db.scalar(select(func.count()).select_from(Book)) or 0,
        "chunks": db.scalar(select(func.count()).select_from(Chunk)) or 0,
        "answer_logs": db.scalar(select(func.count()).select_from(AnswerLog)) or 0,
    }
