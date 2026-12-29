from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ParsedChapter:
    chapter_no: int
    title: str
    paragraphs: list[str]
    chapter_label: str | None = None  # 回 / 章 / 节 / 卷
    page_start: int | None = None
    page_end: int | None = None


@dataclass
class ParsedBook:
    title: str
    author: str | None = None
    isbn: str | None = None
    source: str = ""  # gutenberg / wikisource / ...
    chapters: list[ParsedChapter] = field(default_factory=list)


def parse_book(path: Path) -> ParsedBook:
    """按后缀分发解析。优先 EPUB/HTML（自带章节结构），PDF 后置。"""
    suffix = path.suffix.lower()
    if suffix == ".epub":
        return parse_epub(path)
    if suffix == ".pdf":
        return parse_pdf(path)
    raise NotImplementedError(f"TODO(第 2 周)：暂不支持 {suffix}，先做 EPUB，HTML/PDF 后续补齐")


def parse_epub(path: Path) -> ParsedBook:
    """ebooklib 读 spine + BeautifulSoup 取文本，按目录/标题重建章节树。"""
    raise NotImplementedError("TODO(第 2-3 周)：EPUB → 章节树（ebooklib + BeautifulSoup）")


def parse_pdf(path: Path) -> ParsedBook:
    """PyMuPDF 取块级文本与坐标还原章节；需处理页眉页脚、跨页断章，并做抽样人工校验。"""
    raise NotImplementedError("TODO(第 3 周起，低优先级)：PDF → 章节树（PyMuPDF）")
