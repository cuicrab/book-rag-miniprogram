from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

import numpy as np


@dataclass
class LLMResponse:
    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMProvider(ABC):
    @abstractmethod
    async def complete(
        self, messages: list[dict[str, str]], *, temperature: float = 0.1, max_tokens: int = 600
    ) -> LLMResponse: ...

    @abstractmethod
    def stream(
        self, messages: list[dict[str, str]], *, temperature: float = 0.1, max_tokens: int = 600
    ) -> AsyncIterator[str]: ...


class EmbeddingProvider(ABC):
    dim: int

    @abstractmethod
    def encode(self, texts: list[str], *, batch_size: int = 16) -> np.ndarray: ...


class Reranker(ABC):
    @abstractmethod
    def score(self, query: str, texts: list[str]) -> list[float]: ...
