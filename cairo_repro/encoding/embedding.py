"""BGE-M3 dense embedder that fits the `TextEncoder` protocol.

`FlagEmbedding` is optional (`requirements-embed.txt`). It is imported when an
`BGEM3Embedder` is built, so the package and its tests run without it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MODEL_NAME = "BAAI/bge-m3"


class BGEM3Embedder:
    """Wraps `FlagEmbedding.BGEM3FlagModel` and returns dense vectors only.

    The official code builds `BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)`.
    fp16 needs a GPU, so `use_fp16` defaults to `False` here; pass `True` on
    CUDA to match the official setting.
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        *,
        use_fp16: bool = False,
        devices: str | list[str] | None = None,
    ):
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise ImportError(
                "BGEM3Embedder needs FlagEmbedding; install it with "
                "`pip install -r requirements-embed.txt`"
            ) from exc
        self.model = BGEM3FlagModel(model_name, use_fp16=use_fp16, devices=devices)

    def encode(self, texts: list[str], **kwargs: Any) -> dict[str, np.ndarray]:
        out = self.model.encode(
            list(texts),
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
            **kwargs,
        )
        return {"dense_vecs": np.asarray(out["dense_vecs"], dtype=np.float32)}
