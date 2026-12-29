from collections.abc import AsyncIterator

from app.providers.base import LLMProvider, LLMResponse


class FakeLLM(LLMProvider):
    """离线占位模型：未配置 LLM_API_KEY 时使用，也可在单元测试中注入固定回复。"""

    def __init__(self, response: str | None = None, model: str = "fake-llm"):
        self.response = response or (
            "离线占位回答：尚未配置大模型 API Key，请在 .env 中设置 LLM_API_KEY 与 LLM_MODEL。"
        )
        self.model = model

    async def complete(
        self, messages: list[dict[str, str]], *, temperature: float = 0.1, max_tokens: int = 600
    ) -> LLMResponse:
        return LLMResponse(text=self.response, model=self.model)

    async def stream(
        self, messages: list[dict[str, str]], *, temperature: float = 0.1, max_tokens: int = 600
    ) -> AsyncIterator[str]:
        step = 8
        for i in range(0, len(self.response), step):
            yield self.response[i : i + step]
