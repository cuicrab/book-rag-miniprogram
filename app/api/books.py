from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.db import get_db
from app.models.tables import Book
from app.schemas.book import BookOut

router = APIRouter(prefix="/api", tags=["books"])


@router.get("/books", response_model=list[BookOut])
def list_books(
    q: str | None = Query(default=None, description="按书名模糊搜索"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[Book]:
    stmt = select(Book).order_by(Book.book_id).limit(limit).offset(offset)
    if q:
        stmt = stmt.where(Book.title.ilike(f"%{q}%"))
    return list(db.execute(stmt).scalars().all())


@router.get("/books/{book_id}", response_model=BookOut)
def get_book(book_id: int, db: Session = Depends(get_db)) -> Book:
    book = db.get(Book, book_id)
    if book is None:
        raise HTTPException(status_code=404, detail="book not found")
    return book
