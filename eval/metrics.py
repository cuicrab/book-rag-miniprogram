import math


def recall_at_k(ranked: list[int], gold: set[int], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)


def mrr_at_k(ranked: list[int], gold: set[int], k: int) -> float:
    for i, x in enumerate(ranked[:k], start=1):
        if x in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[int], gold: set[int], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, x in enumerate(ranked[:k], start=1) if x in gold)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0
