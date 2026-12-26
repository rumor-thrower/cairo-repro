"""Build AdaFS controller masks for (user, item) pairs (official `select_objectives`).

For each unique (user, item) pair, the AdaFS model runs once in search stage and
its top-k mask decides which item-level features to keep. The returned features
are sorted by mask weight, highest first. Features that are not item-level
(`user_id`, `parent_asin`, `user_profile`) are left out, as in the official code.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import torch

from cairo_repro.encoding.model_inputs import (
    ID_COLUMNS,
    USER_VECTOR,
    EntityTables,
    entity_tables,
    gather_rows,
)
from cairo_repro.model.adafs import SEARCH, AdaFSHard


def _search_masks(
    model: AdaFSHard,
    cat_all: torch.Tensor,
    vec_all: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Run the AdaFS search stage in batches and return the masks on CPU."""
    masks: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(cat_all), batch_size):
            stop = start + batch_size
            _, mask = model(
                cat_field=cat_all[start:stop].to(device),
                vec_field=vec_all[start:stop].to(device),
                stage=SEARCH,
            )
            if mask is None:
                raise ValueError("model gave no mask: the controller is off")
            masks.append(mask.cpu())
    return torch.cat(masks, dim=0)


def _ranked_item_features(
    mask_row: torch.Tensor,
    feature_names: Sequence[str],
    item_names: set[str],
) -> list[str]:
    """Return the item-level features with a positive mask weight, highest first."""
    weighted = [
        (name, float(mask_row[j]))
        for j, name in enumerate(feature_names)
        if name in item_names and float(mask_row[j]) > 0
    ]
    weighted.sort(key=lambda x: -x[1])
    return [name for name, _ in weighted]


def select_objectives(
    model: AdaFSHard,
    user_ids: Sequence[str],
    item_ids: Sequence[str],
    item_table: pd.DataFrame,
    user_profiles: pd.DataFrame,
    categorical_order: Sequence[str],
    vector_order: Sequence[str],
    item_vector_names: Iterable[str],
    item_categorical_names: Iterable[str],
    batch_size: int = 65536,
    device: torch.device | None = None,
    tables: EntityTables | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Return `{user_id: {asin: [feature, ...]}}` for each (user, item) pair.

    `categorical_order` and `vector_order` must match the columns the model was
    built with. The mask has one column per feature, in `categorical_order` then
    `vector_order`. The user and ASIN columns are placeholders (0) because the
    mask is only read for item-level features.
    """
    if len(user_ids) != len(item_ids):
        raise ValueError(
            f"user_ids and item_ids must have the same length, "
            f"got {len(user_ids)} and {len(item_ids)}"
        )
    if tuple(categorical_order[:2]) != ID_COLUMNS or vector_order[0] != USER_VECTOR:
        raise ValueError(
            f"orders must start with {ID_COLUMNS} and {USER_VECTOR!r}, "
            "the layout of `cairo_repro.encoding.model_inputs`"
        )
    device = device or torch.device("cpu")
    pairs = list(dict.fromkeys(zip(user_ids, item_ids)))

    if tables is None:
        tables = entity_tables(
            item_table, user_profiles, categorical_order[2:], vector_order[1:]
        )
    user_pos = tables.user_index.get_indexer([u for u, _ in pairs])
    if (user_pos < 0).any():
        uid = pairs[int(np.argmax(user_pos < 0))][0]
        raise ValueError(f"User {uid} not found in user_profiles")
    item_pos = tables.item_index.get_indexer([a for _, a in pairs])
    missing = {asin for (_, asin), p in zip(pairs, item_pos) if p < 0}
    if missing:
        warnings.warn(f"ASINs not found in encoded item table: {sorted(missing)}")

    keep = item_pos >= 0
    kept = [pair for pair, k in zip(pairs, keep) if k]
    if not kept:
        return {}

    # The mask is only read for item-level features, so the user and ASIN
    # columns are placeholders (0), as in the official code.
    id_cols = np.zeros((len(kept), len(ID_COLUMNS)), dtype=np.int64)
    cat_np, vec_np = gather_rows(tables, user_pos[keep], item_pos[keep], id_cols)
    cat_all = torch.from_numpy(cat_np)
    vec_all = torch.from_numpy(vec_np)
    all_masks = _search_masks(model, cat_all, vec_all, batch_size, device)

    feature_names = list(categorical_order) + list(vector_order)
    item_names = set(item_vector_names) | set(item_categorical_names)
    selected: dict[str, dict[str, list[str]]] = {}
    for i, (uid, asin) in enumerate(kept):
        selected.setdefault(uid, {})[asin] = _ranked_item_features(
            all_masks[i], feature_names, item_names
        )
    return selected
