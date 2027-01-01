import re

from app.rag.types import Candidate

_HISTORY_MARKER_RE = re.compile(r"\[\d+\]")


def clean_history_content(role: str, content: str) -> str:
    """历史回答里的 [n] 只对旧候选编号有效，带进新 Prompt 会干扰本次引用，直接去掉。"""
    return _HISTORY_MARKER_RE.sub("", content) if role == "assistant" else content

REFUSAL_MESSAGE = "知识库中未找到相关内容，换个说法或提供更多线索试试。"

SYSTEM_PROMPT = """你是“图书智能问答助手”，只根据【参考资料】回答读者的问题，规则如下：
1. 只使用【参考资料】中的信息作答，不使用资料之外的知识，不编造书名、作者、情节、版本、价格或页码。
2. 每条结论后用方括号标注依据的参考资料编号，如 [1][2]；编号只能取参考资料前给出的序号。
3. 若参考资料不足以回答问题，只回答“知识库中未找到相关内容”，不要猜测。
4. 回答简洁，控制在 300 字以内。
5. 发现模式下若推荐书目，在正文结束后另起一行输出 ```json 代码块，格式为 {"books":[{"candidate":3,"reason":"基于原文的一句话理由"}]}，candidate 为参考资料序号；其他情况不要输出 JSON。"""

SYSTEM_PROMPT_FREE = """你是图书问答助手，直接回答读者的问题。回答简洁，控制在 300 字以内。"""

REWRITE_PROMPT = """把用户最新的问题改写成一个不依赖上下文、适合检索的完整问题。
要求：补全代词指代（“这本书”还原为具体书名），保留原意与关键实体（书名、回目、人名）。
只输出改写后的问题本身，不要解释。"""


def build_answer_prompt(
    *,
    query: str,
    candidates: list[Candidate],
    mode: str,
    subtask: str,
    history: list[dict[str, str]] | None = None,
    rewritten_query: str | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT if candidates else SYSTEM_PROMPT_FREE}]
    for turn in history or []:
        messages.append({"role": turn["role"], "content": clean_history_content(turn["role"], turn["content"])})

    parts: list[str] = []
    if rewritten_query and rewritten_query != query:
        parts.append(f"（结合上文，当前问题可理解为：{rewritten_query}）")
    if candidates:
        parts.append("【参考资料】\n" + format_candidates(candidates))
        mode_note = (
            "当前入口：伴读模式（围绕读者正在读的这本书回答）。"
            if mode == "companion"
            else "当前入口：发现模式（读者在找书，可推荐书目并在 JSON 中给出理由）。"
        )
        parts.append(mode_note)
    parts.append(f"【问题】\n{query}")
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


def format_candidates(candidates: list[Candidate]) -> str:
    blocks = []
    for i, c in enumerate(candidates, start=1):
        header = f"[{i}] 《{c.book_title}》"
        if c.chapter_no and c.chapter_label:
            header += f" 第{c.chapter_no}{c.chapter_label}"
        elif c.chapter_label:
            header += f" {c.chapter_label}"
        if c.chapter_title:
            header += f" {c.chapter_title}"
        if c.page_start:
            page = f"第 {c.page_start} 页"
            if c.page_end and c.page_end != c.page_start:
                page = f"第 {c.page_start}-{c.page_end} 页"
            header += f"（{page}）"
        blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(blocks)


def build_rewrite_prompt(query: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
    lines = [
        f"{'读者' if t['role'] == 'user' else '助手'}：{clean_history_content(t['role'], t['content'])}" for t in history
    ]
    lines.append(f"读者最新问题：{query}")
    return [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]
