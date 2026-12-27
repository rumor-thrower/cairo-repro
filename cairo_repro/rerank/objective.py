"""Objective features of the rerank prompt: `Feature -> value` lines per item.

Covers the objective ablations `selection`, `random`, `all` and `raw`.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cairo_repro.rerank.rng import require_rng

if TYPE_CHECKING:
    from cairo_repro.rerank.rerank import PromptOptions, RerankInputs


# Metadata fields the official code reads when the item has no objective row,
# or its row lacks the column (see `_selection_value`).
META_FEATURES = ("price", "average_rating", "rating_number")
# Columns the official code never shows as objective features.
OBJ_SKIP_COLS = frozenset({"parent_asin", "title"})
RANDOM_OBJECTIVE_COUNT = 5


@dataclass(frozen=True)
class Objectives:
    """Objective feature table: column names plus one row (feature -> value) per item.

    A value of None stands for a missing value (NaN in the official DataFrame).
    """

    columns: Sequence[str]
    rows: Mapping[str, Mapping[str, object]]


def item_title(inputs: RerankInputs, asin: str) -> str:
    return str(inputs.item_meta.get(asin, {}).get("title", asin))


def _selection_features(
    inputs: RerankInputs,
    user_id: str,
    asin: str,
    related: Sequence[str],
) -> list[tuple[str, object | None]]:
    """The user's adafs features, then the related ones not already chosen."""
    adafs = list(inputs.masks.get(user_id, {}).get(asin, []))
    adafs_set = set(adafs)
    chosen = adafs + [f for f in related if f not in adafs_set]
    row = inputs.objectives.rows.get(asin)
    meta = inputs.item_meta.get(asin, {})

    def selection_value(feat: str) -> object | None:
        """The row's value when the table has the column; otherwise the metadata
        value for a `META_FEATURES` name. None means nothing to show."""
        if row is not None and feat in inputs.objectives.columns:
            return row.get(feat)
        if feat in META_FEATURES:
            return meta.get(feat)
        return None

    return [(f, selection_value(f)) for f in chosen]


def _sampled_features(
    inputs: RerankInputs,
    asin: str,
    mode: str,
    rng: random.Random | None,
) -> list[tuple[str, object | None]]:
    """The `random` or `all` ablation: objective columns of the item's row.
    An item without a row draws nothing from `rng`."""
    row = inputs.objectives.rows.get(asin)
    if row is None:
        return []
    cols = [c for c in inputs.objectives.columns if c not in OBJ_SKIP_COLS]
    if mode == "random":
        cols = require_rng(rng).sample(cols, min(RANDOM_OBJECTIVE_COUNT, len(cols)))
    return [(c, row.get(c)) for c in cols]


def _objective_parts(
    inputs: RerankInputs,
    user_id: str,
    asin: str,
    opts: PromptOptions,
    related: Sequence[str],
    rng: random.Random | None,
) -> dict[str, str]:
    """`Feature -> value` lines for one item, in the official order."""
    parts: dict[str, str] = {"Title": item_title(inputs, asin)}

    if opts.objective == "selection":
        pairs = _selection_features(inputs, user_id, asin, related)
    elif opts.objective in ("random", "all"):
        pairs = _sampled_features(inputs, asin, opts.objective, rng)
    else:  # raw
        raw = (opts.raw_meta or {}).get(asin, "")
        pairs = [("Item Metadata", raw)] if raw else []

    parts.update((feat, str(value)) for feat, value in pairs if value is not None)
    return parts
