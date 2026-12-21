"""Encoding stage: numeric category codes and text embeddings for each item."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from cairo_repro.encoding.categorical import NUMERIC_FEATURES, encode_numeric_feature
from cairo_repro.encoding.text_features import (
    TextEncoder,
    encode_text_feature_list,
    null_text_embedding,
)
from cairo_repro.pipeline.types import TEXT_META_FEATURES


def encode_items(
    objectives: list[dict[str, Any]],
    keys: Sequence[str],
    encoder: TextEncoder,
) -> pd.DataFrame:
    """Item table with `parent_asin`, numeric category codes and text vectors.

    Text features are the keys plus `main_category` and `store`. Each feature
    is encoded over all items at once, with missing values imputed by the
    embedding of "No information", as the official code does.
    """
    no_info = null_text_embedding(encoder)
    table = pd.DataFrame({"parent_asin": [o["parent_asin"] for o in objectives]})
    for name in NUMERIC_FEATURES:
        table[name] = encode_numeric_feature([o.get(name) for o in objectives], name)
    for name in (*keys, *TEXT_META_FEATURES):
        raw = [o.get(name) for o in objectives]
        vecs = encode_text_feature_list(raw, encoder, no_info)
        table[name] = pd.Series(vecs, index=table.index, dtype=object)
    return table
