"""The random generator the random ablations of the rerank prompt draw from."""

import random


def require_rng(rng: random.Random | None) -> random.Random:
    if rng is None:
        raise ValueError("a random ablation needs an explicit random.Random")
    return rng
