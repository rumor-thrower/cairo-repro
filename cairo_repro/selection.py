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

from cairo_repro.adafs import AdaFSHard

PLACEHOLDER_CATEGORICAL = ("user_id", "parent_asin")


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
    device = device or torch.device("cpu")
    pairs = list(dict.fromkeys(zip(user_ids, item_ids)))

    table = item_table.set_index("parent_asin", drop=False)
    missing = {asin for _, asin in pairs if asin not in table.index}
    if missing:
        warnings.warn(f"ASINs not found in encoded item table: {sorted(missing)}")

    emb_by_user: dict[str, np.ndarray] = {}
    for uid in {u for u, _ in pairs}:
        rows = user_profiles.loc[user_profiles["user_id"] == uid]
        if rows.empty:
            raise ValueError(f"User {uid} not found in user_profiles")
        emb_by_user[uid] = np.asarray(rows.iloc[0]["embedding"], dtype=np.float32)

    kept: list[tuple[str, str]] = []
    cat_rows: list[list[int]] = []
    vec_rows: list[np.ndarray] = []
    for uid, asin in pairs:
        if asin in missing:
            continue
        item = table.loc[asin]
        cat_rows.append(
            [
                0 if name in PLACEHOLDER_CATEGORICAL else int(item[name])
                for name in categorical_order
            ]
        )
        vec_rows.append(
            np.stack(
                [
                    emb_by_user[uid]
                    if name == "user_profile"
                    else np.asarray(item[name], dtype=np.float32)
                    for name in vector_order
                ]
            )
        )
        kept.append((uid, asin))

    if not kept:
        return {}

    cat_all = torch.tensor(cat_rows, dtype=torch.long)
    vec_all = torch.from_numpy(np.stack(vec_rows))
    masks: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(kept), batch_size):
            stop = start + batch_size
            _, mask = model(
                cat_field=cat_all[start:stop].to(device),
                vec_field=vec_all[start:stop].to(device),
            )
            if mask is None:
                raise ValueError("model gave no mask: set stage = 1 with controller on")
            masks.append(mask.cpu())
    all_masks = torch.cat(masks, dim=0)

    feature_names = list(categorical_order) + list(vector_order)
    item_names = set(item_vector_names) | set(item_categorical_names)
    selected: dict[str, dict[str, list[str]]] = {}
    for i, (uid, asin) in enumerate(kept):
        weighted = [
            (name, float(all_masks[i, j]))
            for j, name in enumerate(feature_names)
            if name in item_names and float(all_masks[i, j]) > 0
        ]
        weighted.sort(key=lambda x: -x[1])
        selected.setdefault(uid, {})[asin] = [name for name, _ in weighted]
    return selected
