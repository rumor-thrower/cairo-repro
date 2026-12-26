"""BPR-MF candidate generation for the reranking stage (paper 4.3).

For each user, the reranking candidates are the ground truth plus 19 items drawn
from the BPR-MF top-50 of the items the user never interacted with. The official
repository ships the finished candidate lists (`data/Video_Games/test_*.jsonl`),
but not the BPR-MF training code. So the training below is written from the
method's description, and its hyperparameters in `BPRConfig` are assumptions,
not values from the paper. Only the candidate rule is checked by tests.

Training uses the pairwise BPR loss with one uniform negative per positive,
drawn from items the user never interacted with. Scores are the dot product of
the user and item embeddings. Ties in the ranking are broken by item order.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

TOP_K = 50
N_NEGATIVES = 19


def _take_unobserved(
    ranked: Iterable[Hashable], observed: set[Hashable], k: int
) -> list[Hashable]:
    """Return the first `k` items of `ranked` that are not in `observed`.

    `ranked` is consumed lazily, so iteration stops as soon as `k` items are kept.
    """
    top: list[Hashable] = []
    for item in ranked:
        if item in observed:
            continue
        top.append(item)
        if len(top) == k:
            break
    return top


@dataclass(frozen=True)
class BPRConfig:
    """Assumed hyperparameters; the official BPR-MF settings are not in the repo."""

    dim: int = 64
    lr: float = 1e-3
    reg: float = 1e-4
    epochs: int = 30
    batch_size: int = 256


class BPRModel:
    """Fixed user and item embeddings with a dot-product score."""

    def __init__(
        self,
        user_ids: Sequence[Hashable],
        item_ids: Sequence[Hashable],
        user_vecs: np.ndarray,
        item_vecs: np.ndarray,
    ) -> None:
        if user_vecs.shape[0] != len(user_ids) or item_vecs.shape[0] != len(item_ids):
            raise ValueError("embedding rows must match the id lists")
        self.user_index = {u: i for i, u in enumerate(user_ids)}
        self.item_ids = list(item_ids)
        self.user_vecs = np.asarray(user_vecs, dtype=np.float64)
        self.item_vecs = np.asarray(item_vecs, dtype=np.float64)

    def __contains__(self, user: Hashable) -> bool:
        return user in self.user_index

    def top_unobserved(
        self, user: Hashable, observed: set[Hashable], k: int
    ) -> list[Hashable]:
        """Return up to `k` items with the highest score that are not in `observed`."""
        scores = self.item_vecs @ self.user_vecs[self.user_index[user]]
        order = np.argsort(-scores, kind="stable")
        return _take_unobserved((self.item_ids[j] for j in order), observed, k)


def fit_bpr(
    pairs: pd.DataFrame,
    item_ids: Sequence[Hashable],
    config: BPRConfig = BPRConfig(),
    seed: int = 0,
) -> BPRModel:
    """Train BPR-MF on `pairs` (columns `user_id`, `parent_asin`).

    Negatives are rejected if the user has them in `pairs`. A user who has
    interacted with every item in `item_ids` has no negatives, so that raises.
    """
    user_ids = sorted(pairs["user_id"].unique())
    u_index = {u: i for i, u in enumerate(user_ids)}
    i_index = {a: j for j, a in enumerate(item_ids)}
    users = torch.tensor([u_index[u] for u in pairs["user_id"]], dtype=torch.long)
    items = torch.tensor([i_index[a] for a in pairs["parent_asin"]], dtype=torch.long)
    observed = set(zip(users.tolist(), items.tolist(), strict=True))
    per_user = np.bincount(users.numpy(), minlength=len(user_ids))
    if per_user.max(initial=0) >= len(item_ids):
        raise ValueError("a user interacted with every item, so no negatives exist")

    torch.manual_seed(seed)
    rng = random.Random(seed)
    user_emb = nn.Embedding(len(user_ids), config.dim)
    item_emb = nn.Embedding(len(item_ids), config.dim)
    nn.init.normal_(user_emb.weight, std=0.1)
    nn.init.normal_(item_emb.weight, std=0.1)
    opt = torch.optim.Adam(
        [*user_emb.parameters(), *item_emb.parameters()], lr=config.lr
    )

    _train_epochs(
        users, items, observed, len(item_ids), user_emb, item_emb, opt, config, rng
    )

    return BPRModel(
        user_ids,
        item_ids,
        user_emb.weight.detach().numpy(),
        item_emb.weight.detach().numpy(),
    )


def _train_epochs(
    users: torch.Tensor,
    items: torch.Tensor,
    observed: set[tuple[int, int]],
    n_items: int,
    user_emb: nn.Embedding,
    item_emb: nn.Embedding,
    opt: torch.optim.Optimizer,
    config: BPRConfig,
    rng: random.Random,
) -> None:
    """Run `config.epochs` passes of minibatch BPR updates, in place."""
    for _ in range(config.epochs):
        order = torch.randperm(len(users))
        for start in range(0, len(order), config.batch_size):
            idx = order[start : start + config.batch_size]
            u, pos = users[idx], items[idx]
            neg = torch.tensor(
                [_negative(int(a), observed, n_items, rng) for a in u],
                dtype=torch.long,
            )
            ue, pe, ne = user_emb(u), item_emb(pos), item_emb(neg)
            margin = (ue * (pe - ne)).sum(-1)
            penalty = ue.pow(2).sum(-1) + pe.pow(2).sum(-1) + ne.pow(2).sum(-1)
            loss = -F.logsigmoid(margin).mean() + config.reg * penalty.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def _negative(
    user: int, observed: set[tuple[int, int]], n_items: int, rng: random.Random
) -> int:
    """Draw an item index the user has not interacted with."""
    while True:
        j = rng.randrange(n_items)
        if (user, j) not in observed:
            return j


def rerank_candidates(
    model: BPRModel,
    user: Hashable,
    observed: set[Hashable],
    target: Hashable,
    rng: random.Random,
    *,
    top_k: int = TOP_K,
    n_negatives: int = N_NEGATIVES,
) -> list[Hashable] | None:
    """Return `target` plus `n_negatives` items from the BPR-MF top-`top_k` unobserved.

    `observed` must include `target`. The list is shuffled. Returns None when
    fewer than `n_negatives` unobserved items are in the top-`top_k`.
    """
    if target not in observed:
        raise ValueError("the target must be one of the user's observed items")
    pool = model.top_unobserved(user, observed, top_k)
    if len(pool) < n_negatives:
        return None
    candidates = [target, *rng.sample(pool, n_negatives)]
    rng.shuffle(candidates)
    return candidates
