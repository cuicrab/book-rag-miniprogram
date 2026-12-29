from app.providers.base import LLMProvider
from app.rag.prompts import build_rewrite_prompt

_PRONOUN_HINTS = ("这本书", "那本书", "这本", "那本", "它", "他", "她", "上一本", "刚才", "前面", "上述", "这一回", "这一章", "这章")


def needs_rewrite(query: str, history: list[dict[str, str]]) -> bool:
    return bool(history) or any(h in query for h in _PRONOUN_HINTS)


async def rewrite_query(
    query: str, history: list[dict[str, str]], *, llm: LLMProvider, max_history: int = 8
) -> tuple[str, bool]:
    """返回 (改写后的问题, 是否调用了模型)。无上下文依赖时原样返回，不浪费一次调用。"""
    if not needs_rewrite(query, history):
        return query, False
    try:
        resp = await llm.complete(build_rewrite_prompt(query, history[-max_history:]), temperature=0.0, max_tokens=128)
    except Exception:
        return query, True
    text = resp.text.strip()
    rewritten = text.splitlines()[0].strip() if text else ""
    return (rewritten or query), True
