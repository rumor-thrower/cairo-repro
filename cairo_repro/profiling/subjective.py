"""Subjective trait selection by similarity to the user profile (paper 4.2.3).

Same order as the official `refinement/construct_history.py::rank_subjectives`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def rank_traits(
    user_embedding: Sequence[float],
    traits: Sequence[tuple[str, Sequence[float]]],
    measure: str = "dot",
) -> list[str]:
    """Return trait IDs ordered from most to least similar to the user.

    `traits` is a sequence of (trait_id, embedding). Ties keep input order.
    """
    if measure not in ("dot", "cosine"):
        raise ValueError(f"measure must be 'dot' or 'cosine', got {measure!r}")
    u = np.asarray(user_embedding, dtype=float)
    scored = _score_traits(u, traits, measure)
    scored.sort(key=lambda t: -t[1])  # stable: ties keep input order
    return [trait_id for trait_id, _ in scored]


def _score_traits(
    u: np.ndarray,
    traits: Sequence[tuple[str, Sequence[float]]],
    measure: str,
) -> list[tuple[str, float]]:
    """Return (trait_id, similarity to `u`) pairs in input order."""
    scored = []
    for trait_id, emb in traits:
        v = np.asarray(emb, dtype=float)
        sim = float(np.dot(u, v))
        if measure == "cosine":
            sim /= float(np.linalg.norm(u) * np.linalg.norm(v))
        scored.append((trait_id, sim))
    return scored
