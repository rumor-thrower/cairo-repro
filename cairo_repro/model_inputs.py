"""Model rows for (user, item) pairs, shared by training and feature selection.

Every row has the layout the AdaFS model expects:
  categorical: user id, ASIN id, then the item's numeric categories
  vector:      the user profile, then the item's vectors (in order)

Training (`pipeline.run_profiler`) and mask selection (`selection.select_objectives`)
both build rows here, so the layout is defined in one place. Per-entity matrices
are built once; each pair is then a gather by position.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

ID_COLUMNS = ("user_id", "parent_asin")
USER_VECTOR = "user_profile"


@dataclass(frozen=True)
class EntityTables:
    """Per-entity matrices. Row i of each matrix belongs to the i-th item or user."""

    item_index: pd.Index  # `parent_asin`
    user_index: pd.Index  # `user_id`
    item_numeric: np.ndarray  # (n_items, n_numeric), int64
    item_vecs: np.ndarray  # (n_items, n_item_vectors, dim), float32
    user_vecs: np.ndarray  # (n_users, dim), float32


def entity_tables(
    item_table: pd.DataFrame,
    user_profiles: pd.DataFrame,
    numeric_names: Sequence[str],
    item_vector_names: Sequence[str],
) -> EntityTables:
    item_numeric = item_table[list(numeric_names)].to_numpy(dtype=np.int64)
    item_vecs = np.stack(
        [
            np.stack(item_table[name].to_list()).astype(np.float32)
            for name in item_vector_names
        ],
        axis=1,
    )
    user_vecs = np.stack(
        [np.asarray(e, dtype=np.float32) for e in user_profiles["embedding"]]
    )
    return EntityTables(
        item_index=pd.Index(item_table["parent_asin"]),
        user_index=pd.Index(user_profiles["user_id"]),
        item_numeric=item_numeric,
        item_vecs=item_vecs,
        user_vecs=user_vecs,
    )


def gather_rows(
    tables: EntityTables,
    user_pos: np.ndarray,
    item_pos: np.ndarray,
    id_cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Categorical (n, 2 + n_numeric) and vector (n, 1 + n_item_vectors, dim) rows.

    `id_cols` is (n, 2): the user and ASIN indices. Callers that do not read
    those columns pass zeros.
    """
    cat = np.hstack([id_cols, tables.item_numeric[item_pos]])
    vec = np.concatenate(
        [tables.user_vecs[user_pos][:, None, :], tables.item_vecs[item_pos]],
        axis=1,
    )
    return cat, vec


def row_positions(index: pd.Index, keys: pd.Series, kind: str) -> np.ndarray:
    """Row position of each key in `index`; a missing key is an error, not NaN."""
    pos = index.get_indexer(keys)
    missing = pos < 0
    if missing.any():
        raise KeyError(f"no {kind} row for {np.asarray(keys)[missing][0]!r}")
    return pos
