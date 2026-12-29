from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from app.providers.base import LLMProvider, LLMResponse


class OpenAICompatLLM(LLMProvider):
    """OpenAI 兼容接口（DeepSeek / 通义千问等），换模型只改配置。"""

    def __init__(self, *, api_key: str, base_url: str, model: str, timeout: float = 60.0):
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model

    async def complete(
        self, messages: list[dict[str, str]], *, temperature: float = 0.1, max_tokens: int = 600
    ) -> LLMResponse:
        resp = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=resp.model or self.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )

    async def stream(
        self, messages: list[dict[str, str]], *, temperature: float = 0.1, max_tokens: int = 600
    ) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
