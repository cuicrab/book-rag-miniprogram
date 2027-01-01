from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from app.providers.base import EmbeddingProvider


class FastEmbedEmbedder(EmbeddingProvider):
    """本地 ONNX 嵌入（fastembed + onnxruntime，CPU 可跑，无需 torch）。

    默认模型 BAAI/bge-small-zh-v1.5（512 维，约 90MB）；模型缓存放在 cache_dir（位于被 gitignore 的 data/ 下）。
    """

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", cache_dir: str | Path = "data/models/fastembed"):
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir))
        self.dim = int(len(next(iter(self._model.embed(["维度探测"])))))

    def encode(self, texts: list[str], *, batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.asarray(list(self._model.embed(texts, batch_size=batch_size)), dtype=np.float32)


class OpenAICompatEmbedder(EmbeddingProvider):
    """OpenAI 兼容 /embeddings 接口，用于云端 bge-m3 等（需对应平台的 api_key 与 base_url）。"""

    def __init__(self, *, api_key: str, base_url: str, model: str = "BAAI/bge-m3", dim: int = 1024):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.dim = dim

    def encode(self, texts: list[str], *, batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        arr = np.asarray(vectors, dtype=np.float32)
        self.dim = int(arr.shape[1])
        return arr
