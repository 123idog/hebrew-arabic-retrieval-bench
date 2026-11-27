"""Single-relevant-document retrieval metrics, with bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

NOT_RETRIEVED = 10**6


def rank_of(ranking: Sequence[int], gold: int) -> int:
    """1-based rank of the gold document, or NOT_RETRIEVED."""
    for i, d in enumerate(ranking):
        if d == gold:
            return i + 1
    return NOT_RETRIEVED


def recall_at(ranks: Sequence[int], k: int) -> float:
    return float(np.mean([r <= k for r in ranks])) if ranks else 0.0


def mrr_at(ranks: Sequence[int], k: int = 10) -> float:
    return float(np.mean([1.0 / r if r <= k else 0.0 for r in ranks])) if ranks else 0.0


def bootstrap_ci(
    values: Sequence[float], n: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean. With 30 queries per slice, expect wide intervals."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def summarize(ranks: Sequence[int]) -> dict:
    hits1 = [1.0 if r == 1 else 0.0 for r in ranks]
    lo, hi = bootstrap_ci(hits1)
    r = lambda x: round(x, 4)  # noqa: E731
    return {
        "n": len(ranks),
        "recall@1": r(recall_at(ranks, 1)),
        "recall@1_ci": [r(lo), r(hi)],
        "recall@3": r(recall_at(ranks, 3)),
        "recall@5": r(recall_at(ranks, 5)),
        "mrr@10": r(mrr_at(ranks, 10)),
    }
