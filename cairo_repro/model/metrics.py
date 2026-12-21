"""Ranking metrics for one relevant item per query (paper 5.1.3).

Same definitions as the official `reranking/metrics.py`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def ndcg_at_k(rank: int, k: int) -> float:
    """nDCG@k for one query with a single relevant item (IDCG = 1)."""
    if rank <= k:
        return 1.0 / math.log2(rank + 1)
    return 0.0


def recall_at_k(rank: int, k: int) -> float:
    """Recall@k (equal to Hit@k) for one query with a single relevant item."""
    return 1.0 if rank <= k else 0.0


def compute_metrics(
    ranks: Iterable[int], ks: Iterable[int] = (5, 10, 20)
) -> dict[str, float]:
    """Average nDCG@k and Recall@k over 1-indexed ground-truth ranks."""
    ranks = list(ranks)
    n = len(ranks)
    if n == 0:
        return {}
    out: dict[str, float] = {}
    for k in ks:
        out[f"nDCG@{k}"] = sum(ndcg_at_k(r, k) for r in ranks) / n
        out[f"Recall@{k}"] = sum(recall_at_k(r, k) for r in ranks) / n
    return out
