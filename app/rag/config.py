from dataclasses import dataclass, fields, replace
from typing import Any


@dataclass(frozen=True)
class PipelineConfig:
    """一次问答中每个可消融模块的开关与参数。"""

    dense: bool = True
    bm25: bool = True
    rerank: bool = True
    rewrite: bool = True

    dense_top_k: int = 20
    bm25_top_k: int = 20
    rrf_k: int = 60
    fused_top_k: int = 20
    rerank_top_k: int = 5

    score_threshold: float | None = None  # None 表示不做低分拒答，待标注集标定
    temperature: float = 0.1
    max_output_tokens: int = 600
    history_turns: int = 4

    @property
    def use_retrieval(self) -> bool:
        return self.dense or self.bm25


# 五组消融实验与默认完整链路，改 preset 即可跑一组
PRESETS: dict[str, PipelineConfig] = {
    "llm_only": PipelineConfig(dense=False, bm25=False, rerank=False, rewrite=False),
    "basic_rag": PipelineConfig(dense=True, bm25=False, rerank=False, rewrite=False),
    "hybrid": PipelineConfig(dense=True, bm25=True, rerank=False, rewrite=False),
    "hybrid_rerank": PipelineConfig(dense=True, bm25=True, rerank=True, rewrite=False),
    "full": PipelineConfig(),
}


def build_config(preset: str = "full", overrides: dict[str, Any] | None = None) -> PipelineConfig:
    if preset not in PRESETS:
        raise ValueError(f"未知预设 {preset!r}，可选：{', '.join(PRESETS)}")
    cfg = PRESETS[preset]
    if overrides:
        valid = {f.name for f in fields(PipelineConfig)}
        unknown = set(overrides) - valid
        if unknown:
            raise ValueError(f"未知配置项：{sorted(unknown)}")
        cfg = replace(cfg, **overrides)
    return cfg
