"""Leave-two-out split and negative sampling (official `profiler/main.py`).

Per user, the last interaction is the test set, the one before it is the
validation set, and everything earlier is the training set. Each positive row
gets `n_neg_per_pos` negatives sampled from the items the user never touched.

Negatives are drawn from a sorted pool, so the same `random.Random(seed)` always
gives the same rows. The official pool comes from a Python set and its order
depends on the hash seed, so the exact negatives can differ from the official
run, but the sampling rule is the same.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Hashable, Mapping, Sequence

import pandas as pd


def split_interactions(
    interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return `(train, valid, test)` with `timestamp` dropped.

    The frame is sorted by user and timestamp first. `rank` counts from the end
    of each user's history, so rank 0 is the last interaction.
    """
    ordered = interactions.sort_values(["user_id", "timestamp"]).copy()
    ordered["rank"] = ordered.groupby("user_id").cumcount(ascending=False)
    cols = ["user_id", "parent_asin"]
    test = ordered.loc[ordered["rank"] == 0, cols]
    valid = ordered.loc[ordered["rank"] == 1, cols]
    train = ordered.loc[ordered["rank"] >= 2, cols]
    return (
        train.reset_index(drop=True),
        valid.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def negative_pool(interactions: pd.DataFrame) -> dict[Hashable, list[Hashable]]:
    """Map each user to a sorted list of items that user never interacted with.

    The item universe is every ASIN in `interactions`, as in the official code.
    """
    all_items = set(interactions["parent_asin"].unique())
    pool: dict[Hashable, list[Hashable]] = {
        user: sorted(all_items - set(items))
        for user, items in interactions.groupby("user_id")["parent_asin"]
    }
    return pool


def _negative_rows(
    user: Hashable,
    available: Sequence[Hashable],
    n_neg: int,
    rng: random.Random,
) -> list[dict[str, Hashable]]:
    """Sample up to `n_neg` label-0 rows for one user from `available`."""
    n = min(n_neg, len(available))
    return [
        {"user_id": user, "parent_asin": item, "label": 0}
        for item in rng.sample(list(available), n)
    ]


def add_negative_samples(
    positives: pd.DataFrame,
    pool: Mapping[Hashable, Sequence[Hashable]],
    n_neg_per_pos: int,
    rng: random.Random,
) -> pd.DataFrame:
    """Return positives (label 1) followed by sampled negatives (label 0).

    `rng.sample` takes as many items as the pool allows, so a user with a short
    pool gets fewer negatives, the same as the official code.
    """
    pos = positives.assign(label=1)
    neg_rows = [
        row
        for user in positives["user_id"]
        for row in _negative_rows(user, pool[user], n_neg_per_pos, rng)
    ]
    neg = pd.DataFrame(neg_rows, columns=["user_id", "parent_asin", "label"])
    return pd.concat([pos, neg], ignore_index=True)


def make_negative_sampler(
    pool: Mapping[Hashable, Sequence[Hashable]],
    n_neg_per_pos: int,
    rng: random.Random,
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Bind `pool`, `n_neg_per_pos` and `rng` once; the result takes only positives.

    The bound `rng` advances on every call, so call it in split order.
    """

    def sample(positives: pd.DataFrame) -> pd.DataFrame:
        return add_negative_samples(positives, pool, n_neg_per_pos, rng)

    return sample


def id_maps(interactions: pd.DataFrame) -> tuple[dict, dict]:
    """Integer index per user and ASIN, by first appearance after sorting."""
    ordered = interactions.sort_values(["user_id", "timestamp"])
    users = {u: i for i, u in enumerate(ordered["user_id"].unique())}
    asins = {a: i for i, a in enumerate(ordered["parent_asin"].unique())}
    return users, asins
