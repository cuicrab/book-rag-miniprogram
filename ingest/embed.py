from sqlalchemy.orm import Session

from app.providers.base import EmbeddingProvider
from ingest.chunk import ChunkDraft
from ingest.parse import ParsedBook


def embed_and_load(db: Session, book: ParsedBook, drafts_by_chapter: list[list[ChunkDraft]], embedder: EmbeddingProvider) -> int:
    """写入 books / chapters / chunks 三张表并回填 embedding，返回写入的 chunk 数。

    TODO(第 2-3 周)：
    1. 按 归一化书名+作者（有 ISBN 时优先 ISBN）查重，upsert books
    2. 写 chapters，建立 chapter_id 映射
    3. 拼接 context_header + text 后批量 embedder.encode(batch_size=16)
    4. 写 chunks（含 Vector(1024)）并 commit
    5. 馆藏 / 价格 / 评分等模拟字段在写 books 时明确标注 source
    """
    raise NotImplementedError("TODO(第 2-3 周)：实现 embed_and_load")
