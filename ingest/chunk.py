import re
from dataclasses import dataclass

from ingest.parse import ParsedBook, ParsedChapter

TARGET_TOKENS = 500  # 400-600，中文按 1 字 ≈ 1 token 近似
OVERLAP_RATIO = 0.12  # 10%-15%


@dataclass
class ChunkDraft:
    seq: int
    text: str
    context_header: str  # 例：“《西游记》第 20 回 黄风岭唐僧有难”
    page_start: int | None = None
    page_end: int | None = None
    token_count: int = 0


def context_header(book: ParsedBook, chapter: ParsedChapter) -> str:
    head = f"《{book.title}》"
    if chapter.chapter_label:
        head += f"第 {chapter.chapter_no} {chapter.chapter_label}"
    if chapter.title:
        head += f" {chapter.title}"
    return head


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """超长段落按句末标点切开再合并；单句仍超长时硬切。"""
    sentences = [s for s in re.split(r"(?<=[。！？!?；;])", paragraph) if s]
    pieces: list[str] = []
    buf = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.extend(sent[i : i + max_chars] for i in range(0, len(sent), max_chars))
        elif buf and len(buf) + len(sent) > max_chars:
            pieces.append(buf)
            buf = sent
        else:
            buf += sent
    if buf:
        pieces.append(buf)
    return pieces


def chunk_chapter(
    book: ParsedBook, chapter: ParsedChapter, *, target_tokens: int = TARGET_TOKENS, overlap_ratio: float = OVERLAP_RATIO
) -> list[ChunkDraft]:
    header = context_header(book, chapter)
    pieces: list[str] = []
    for p in chapter.paragraphs:
        pieces.extend(_split_long_paragraph(p, target_tokens) if len(p) > target_tokens else [p])

    raw_chunks: list[str] = []
    buf = ""
    for piece in pieces:
        if buf and len(buf) + len(piece) > target_tokens:
            raw_chunks.append(buf)
            buf = piece
        else:
            buf += piece
    if buf:
        raw_chunks.append(buf)

    overlap = int(target_tokens * overlap_ratio)
    drafts: list[ChunkDraft] = []
    prev_tail = ""
    for i, body in enumerate(raw_chunks):
        text = prev_tail + body if prev_tail else body
        drafts.append(ChunkDraft(seq=i, text=text, context_header=header, token_count=len(text)))
        prev_tail = body[-overlap:] if overlap and i < len(raw_chunks) - 1 else ""
    return drafts


def chunk_book(
    book: ParsedBook, *, target_tokens: int = TARGET_TOKENS, overlap_ratio: float = OVERLAP_RATIO
) -> list[list[ChunkDraft]]:
    """按章切分，返回与 book.chapters 对齐的每章片段列表。"""
    return [chunk_chapter(book, ch, target_tokens=target_tokens, overlap_ratio=overlap_ratio) for ch in book.chapters]
