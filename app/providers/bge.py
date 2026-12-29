import numpy as np

from app.providers.base import EmbeddingProvider, Reranker


class BgeM3Embedder(EmbeddingProvider):
    """bge-m3 稠密向量；依赖 FlagEmbedding（pip install -e '.[models]'）。"""

    def __init__(self, model_name: str = "BAAI/bge-m3", dim: int = 1024, use_fp16: bool = True):
        from FlagEmbedding import BGEM3FlagModel

        self._model = BGEM3FlagModel(model_name, use_fp16=use_fp16)
        self.dim = dim

    def encode(self, texts: list[str], *, batch_size: int = 16) -> np.ndarray:
        out = self._model.encode(
            texts, batch_size=batch_size, return_dense=True, return_sparse=False, return_colbert_vecs=False
        )
        return np.asarray(out["dense_vecs"], dtype=np.float32)


class BgeReranker(Reranker):
    """bge-reranker-v2-m3 交叉编码器；CPU 上较慢，上线优先 GPU 或云端 rerank API。"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", use_fp16: bool = True):
        from FlagEmbedding import FlagReranker

        self._model = FlagReranker(model_name, use_fp16=use_fp16)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.compute_score([[query, t] for t in texts], normalize=True)
        if isinstance(scores, (int, float)):
            scores = [scores]
        return [float(s) for s in scores]
