from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.core.chinese_num import cn_to_int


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


_HEADING_RE = re.compile(r"^第\s*([0-9零〇一二三四五六七八九十百千两]+)\s*([回章节節卷部篇集])\s*(.*)$")
_GUTENBERG_START_RE = re.compile(r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$", re.I | re.M)
_GUTENBERG_END_RE = re.compile(r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$", re.I | re.M)
_SENTENCE_END = ("。", "！", "？", "：", "…")

_t2s = None


def _to_simplified(text: str) -> str:
    global _t2s
    if _t2s is None:
        try:
            from opencc import OpenCC

            _t2s = OpenCC("t2s")
        except ImportError:
            _t2s = False
    return _t2s.convert(text) if _t2s else text


def _simplify_book(book: ParsedBook) -> ParsedBook:
    return ParsedBook(
        title=_to_simplified(book.title),
        author=_to_simplified(book.author) if book.author else None,
        isbn=book.isbn,
        source=book.source,
        chapters=[
            ParsedChapter(
                chapter_no=ch.chapter_no,
                title=_to_simplified(ch.title),
                paragraphs=[_to_simplified(p) for p in ch.paragraphs],
                chapter_label=_to_simplified(ch.chapter_label) if ch.chapter_label else None,
                page_start=ch.page_start,
                page_end=ch.page_end,
            )
            for ch in book.chapters
        ],
    )


def parse_book(path: Path, *, simplify: bool = True) -> ParsedBook:
    """按后缀解析为带章节树的 ParsedBook。优先 TXT/EPUB，PDF 后置。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".txt":
        book = parse_txt(path)
    elif suffix == ".epub":
        book = parse_epub(path)
    else:
        raise NotImplementedError(f"不支持 {suffix}：当前支持 .txt 与 .epub，PDF 见 parse_pdf")
    if simplify:
        book = _simplify_book(book)
    return book


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    import chardet

    enc = chardet.detect(raw).get("encoding") or "gb18030"
    return raw.decode(enc, errors="replace")


def _gutenberg_meta(text: str) -> dict[str, str]:
    m = _GUTENBERG_START_RE.search(text)
    head = text[: m.start()] if m else text[:3000]
    meta: dict[str, str] = {}
    for line in head.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            if key and len(key) <= 20:
                meta.setdefault(key, value.strip())
    return meta


def _strip_gutenberg(text: str) -> str:
    m = _GUTENBERG_START_RE.search(text)
    if m:
        text = text[m.end() :]
    m = _GUTENBERG_END_RE.search(text)
    if m:
        text = text[: m.start()]
    return text.strip()


def _lines_to_paragraphs(lines: list[str]) -> list[str]:
    paragraphs: list[str] = []
    buf: list[str] = []
    for line in lines:
        s = line.strip().strip("　").strip()
        if not s:
            if buf:
                paragraphs.append("".join(buf))
                buf = []
        else:
            buf.append(s)
    if buf:
        paragraphs.append("".join(buf))
    return paragraphs


def _looks_like_heading(paragraph: str, match: re.Match[str]) -> bool:
    if len(paragraph) > 60:
        return False
    return not match.group(3).strip().endswith(_SENTENCE_END)


def _split_chapters(paragraphs: list[str], *, default_title: str) -> list[ParsedChapter]:
    chapters: list[ParsedChapter] = []
    cur: ParsedChapter | None = None
    for para in paragraphs:
        m = _HEADING_RE.match(para)
        if m and _looks_like_heading(para, m):
            no = cn_to_int(m.group(1)) or (len(chapters) + 1)
            label = m.group(2)
            title = m.group(3).strip() or f"第{no}{label}"
            cur = ParsedChapter(chapter_no=no, title=title, paragraphs=[], chapter_label=label)
            chapters.append(cur)
        elif cur is not None:
            cur.paragraphs.append(para)
    if not chapters:
        return [ParsedChapter(chapter_no=1, title=default_title, paragraphs=paragraphs, chapter_label=None)]
    return chapters


def parse_txt(path: Path) -> ParsedBook:
    text = _decode(path.read_bytes()).replace("\r\n", "\n").replace("\r", "\n")
    meta = _gutenberg_meta(text)
    paragraphs = _lines_to_paragraphs(_strip_gutenberg(text).split("\n"))
    return ParsedBook(
        title=meta.get("Title") or path.stem,
        author=meta.get("Author") or None,
        source="gutenberg" if meta.get("Title") else path.name,
        chapters=_split_chapters(paragraphs, default_title="正文"),
    )


def parse_epub(path: Path) -> ParsedBook:
    """ebooklib 按 spine 顺序取 <p> 段落，回目识别与 TXT 共用。

    注意：个别 EPUB 会把回目标题与正文合并进同一个 <p>（如 Gutenberg 版第 88 回），
    合段过长的标题可能识别失败；同一本书有 TXT 版时优先用 TXT 入库。
    """
    import ebooklib
    from bs4 import BeautifulSoup
    from ebooklib import epub

    book = epub.read_epub(str(path))
    title = (book.get_metadata("DC", "title") or [(None,)])[0][0] or path.stem
    author = (book.get_metadata("DC", "creator") or [(None,)])[0][0] or None

    paragraphs: list[str] = []
    by_id = {item.id: item for item in book.get_items()}
    for idref, _linear in book.spine:
        item = by_id.get(idref)
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        soup = BeautifulSoup(item.get_content(), "html.parser")
        for p in soup.find_all("p"):
            text = "".join(part.strip() for part in p.get_text("\n").split("\n")).strip()
            if text:
                paragraphs.append(text)
    return ParsedBook(
        title=str(title),
        author=str(author) if author else None,
        source="epub",
        chapters=_split_chapters(paragraphs, default_title="正文"),
    )


def parse_pdf(path: Path) -> ParsedBook:
    """PyMuPDF 取块级文本与坐标还原章节；需处理页眉页脚、跨页断章，并做抽样人工校验。"""
    raise NotImplementedError("TODO(第 3 周起，低优先级)：PDF → 章节树（PyMuPDF）")
