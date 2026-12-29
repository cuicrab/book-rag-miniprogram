from __future__ import annotations

import re
from typing import Any

from app.rag.types import Mode, RouteDecision, Subtask

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CHAPTER_RE = re.compile(r"第\s*([0-9零〇一二三四五六七八九十百千两]+)\s*([回章节卷部篇集])")

_GENRE_WORDS = (
    "科幻", "武侠", "言情", "历史", "推理", "悬疑", "奇幻", "玄幻", "文学", "名著",
    "科普", "哲学", "诗歌", "散文", "传记", "童话", "恐怖", "军事", "经济", "心理",
)
_LENGTH_WORDS = {"短篇": "短篇", "中篇": "中篇", "长篇": "长篇"}
_DIFFICULTY_WORDS = {
    "不烧脑": "入门", "轻松": "入门", "好读": "入门", "入门": "入门", "简单": "入门",
    "烧脑": "进阶", "硬核": "进阶", "难懂": "进阶", "有深度": "进阶",
}
_AGE_WORDS = {
    "小学生": "小学", "儿童": "小学", "孩子": "小学",
    "初中生": "初中", "初中": "初中", "高中生": "高中", "高中": "高中", "大学": "大学",
}

# 关键词规则用于骨架期快速跑通；第 5 周可替换为一次小模型 JSON 分类，接口不变
_DISCOVER_RULES: list[tuple[Subtask, tuple[str, ...]]] = [
    ("compare", ("比较", "对比", "哪本", "哪个更", "区别", "异同", "还是", "更适合")),
    ("topic_explore", ("有没有", "讲的是什么", "讲的是", "讲什么", "关于", "主题", "相关")),
    ("condition_search", ("想找", "找本", "来本", "推荐", "打发", "轻松", "入门", "短篇", "长篇", "烧脑", "好看")),
]
_COMPANION_RULES: list[tuple[Subtask, tuple[str, ...]]] = [
    ("cross_recommend", ("类似", "还有吗", "还有没有", "推荐", "同类型", "别的书", "其他的书")),
    ("fact_query", ("多少钱", "价格", "定价", "馆藏", "馆里", "有几本", "能借", "借阅", "isbn", "作者是谁", "出版社", "哪年", "出版年", "几页")),
]


def detect_mode(book_id: int | None) -> Mode:
    """入口由会话是否绑定 book_id 决定：绑了书是伴读，没绑是发现。"""
    return "companion" if book_id is not None else "discover"


def _cn_to_int(s: str) -> int | None:
    if s.isdigit():
        return int(s)
    total, cur = 0, 0
    for ch in s:
        if ch in _CN_DIGITS:
            cur = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            if cur == 0:
                cur = 1
            total += cur * _CN_UNITS[ch]
            cur = 0
        else:
            return None
    return total + cur


def parse_chapter_ref(query: str) -> dict[str, Any] | None:
    m = _CHAPTER_RE.search(query)
    if not m:
        return None
    n = _cn_to_int(m.group(1))
    if n is None:
        return None
    return {"chapter_no": n, "chapter_label": m.group(2), "raw": m.group(0)}


def extract_filters(query: str) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    genres = [g for g in _GENRE_WORDS if g in query]
    if genres:
        filters["genre"] = genres
    for w, v in _LENGTH_WORDS.items():
        if w in query:
            filters["length_class"] = v
            break
    for w, v in _DIFFICULTY_WORDS.items():
        if w in query:
            filters["difficulty"] = v
            break
    for w, v in _AGE_WORDS.items():
        if w in query:
            filters["age_range"] = v
            break
    return filters


def classify_subtask(query: str, mode: Mode) -> Subtask:
    rules = _COMPANION_RULES if mode == "companion" else _DISCOVER_RULES
    q = query.lower()
    for subtask, words in rules:
        if any(w.lower() in q for w in words):
            return subtask
    return "content_understanding" if mode == "companion" else "condition_search"


def route(query: str, *, mode: Mode, book_id: int | None = None) -> RouteDecision:
    subtask = classify_subtask(query, mode)
    filters = extract_filters(query) if mode == "discover" else {}
    chapter_ref = parse_chapter_ref(query)
    return RouteDecision(mode=mode, subtask=subtask, rewritten_query=query, filters=filters, chapter_ref=chapter_ref)
