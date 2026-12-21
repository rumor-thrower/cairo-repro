"""Numeric metadata to categories (paper 4.1 / official `profiler/convert_num_cat.py`).

`price`, `average_rating` and `rating_number` are binned into integer categories,
then shifted by +1 so that 0 is reserved for missing values, as in the official
`profiler/preprocess.py`.

Edge behaviour kept from the official code (recorded in the oracle):
- `average_rating` is not clipped, so large values overflow int32 (1e6 -> INT32_MIN).
- A float NaN is not treated as missing; it becomes a very negative category.
  Missing values from JSON (null) are handled correctly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

CLIP_MAX = 32.99
NUMERIC_FEATURES = ("average_rating", "rating_number", "price")


def convert_numeric_to_categorical(values: np.ndarray, feature: str) -> np.ndarray:
    if feature == "price":
        converted = np.power(np.log1p(values), 2) / 3
        converted = np.clip(converted, 0, CLIP_MAX)
    elif feature == "average_rating":
        converted = np.power(values, 2)
    elif feature == "rating_number":
        converted = np.power(np.log1p(values), 2) / 5
        converted = np.clip(converted, 0, CLIP_MAX)
    else:
        raise ValueError(f"Unsupported feature: {feature}")
    return np.int32(np.floor(converted))


def _coerce(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None


def encode_numeric_feature(raw: Sequence[object], feature: str) -> list[int]:
    """Category codes for one feature: 0 = missing, categories shifted by +1."""
    coerced = [_coerce(v) for v in raw]
    valid = [(i, v) for i, v in enumerate(coerced) if v is not None]
    result = [-1] * len(raw)
    if valid:
        idx, vals = zip(*valid)
        cats = convert_numeric_to_categorical(np.array(vals, dtype=np.float64), feature)
        for i, c in zip(idx, cats):
            result[i] = int(c)
    return [v + 1 for v in result]
