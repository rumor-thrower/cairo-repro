"""Text feature encoding with null imputation (official `profiler/preprocess.py`).

A feature that is missing (`None`) gets the embedding of the string
"No information", so every row has a vector of the same size. The encoder is
any object with `encode(texts, batch_size=..., max_length=...)` returning a dict
with `dense_vecs`, the same interface as BGE-M3.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

NULL_TEXT = "No information"


class TextEncoder(Protocol):
    def encode(self, texts: list[str], **kwargs: Any) -> dict[str, Any]: ...


def null_text_embedding(encoder: TextEncoder) -> np.ndarray:
    """Embedding of the null text, computed once and reused for missing values."""
    out = encoder.encode([NULL_TEXT], batch_size=1, max_length=2048)
    return np.asarray(out["dense_vecs"][0], dtype=np.float32)


def encode_text_feature_list(
    raw: Sequence[Any], encoder: TextEncoder, no_info: np.ndarray
) -> list[np.ndarray]:
    """Encode each non-missing value as `str(value)`; missing values get `no_info`.

    Only the non-missing values go to the encoder, in one batch, as the official
    code does. The result has the same length and order as `raw`.
    """
    valid = [(i, str(v)) for i, v in enumerate(raw) if v is not None]
    if not valid:
        return [no_info] * len(raw)
    indices, texts = zip(*valid)
    dense = encoder.encode(list(texts), batch_size=24, max_length=2048)["dense_vecs"]
    result: list[np.ndarray] = [no_info] * len(raw)
    for index, vec in zip(indices, dense):
        result[index] = np.asarray(vec, dtype=np.float32)
    return result
