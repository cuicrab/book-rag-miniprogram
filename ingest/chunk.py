from dataclasses import dataclass

from ingest.parse import ParsedBook, ParsedChapter

TARGET_TOKENS = 500  # 400-600
OVERLAP_RATIO = 0.12  # 10%-15%


@dataclass
class ChunkDraft:
    seq: int
    text: str
    context_header: str  # 例：“《西游记》第 20 回 黄风岭唐僧有难”
    page_start: int | None = None
    page_end: int | None = None
    token_count: int = 0


def chunk_book(book: ParsedBook, *, target_tokens: int = TARGET_TOKENS, overlap_ratio: float = OVERLAP_RATIO) -> list[list[ChunkDraft]]:
    """按章切分，返回与 book.chapters 对齐的每章片段列表。"""
    raise NotImplementedError(
        "TODO(第 2-3 周)：章节内递归字符切分（段落→句子），块长 400-600 token、重叠 12%，"
        "每块带书名/章号/章名/页码上下文头"
    )


def chunk_chapter(book: ParsedBook, chapter: ParsedChapter, *, target_tokens: int = TARGET_TOKENS, overlap_ratio: float = OVERLAP_RATIO) -> list[ChunkDraft]:
    raise NotImplementedError("TODO(第 2-3 周)：单章切分实现")
