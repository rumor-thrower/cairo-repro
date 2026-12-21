"""Offline stand-ins for the LLM and the embedder, for tests and dry runs.

They return fixed, deterministic answers, so they check wiring and shapes but
not the quality of any result.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

KEYS = ("color", "material")
_TITLE = re.compile(r'"title": "([^"]*)"')


class StubLLM:
    """Answers by which template the prompt came from.

    Extraction prompts get values for `KEYS`. An aspect answer repeats the
    review's title, and a profile answer lists the distinct aspects it was
    given. So profiles differ between users with different reviews.
    """

    def __init__(self, keys: tuple[str, ...] = KEYS):
        self.keys = keys

    def complete(
        self,
        prompts: list[str],
        metas: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[str | None]:
        out: list[str | None] = []
        for p in prompts:
            if "EXTRACT" in p:
                values = [
                    {
                        "feature_name": k,
                        "feature_value": f"{k}-{len(p) % 3}",
                        "feature_value_reason": "stub",
                    }
                    for k in self.keys
                ]
                out.append(json.dumps({"extracted_values": values}))
            elif "ASPECT" in p:
                m = _TITLE.search(p)
                out.append(f"aspect: {m.group(1) if m else ''}")
            else:
                parts = sorted({x.strip() for x in p.split(";") if x.strip()})
                out.append("profile: " + "; ".join(parts))
        return out


class OracleEncoder:
    """3-dim stand-in embedder, same as `write_selection` in the oracle script.

    Its values must match the oracle's, so do not change the formula to make it
    more "realistic"; use `HashEncoder` for generic test embeddings.
    """

    def encode(self, texts: list[str], **kwargs: object) -> dict[str, np.ndarray]:
        vecs = [[float(len(t)), float(sum(map(ord, t)) % 97), 1.0] for t in texts]
        return {"dense_vecs": np.array(vecs, dtype=np.float32)}


class HashEncoder:
    """Deterministic 8-dim embedding of each text."""

    def encode(self, texts: list[str], **kwargs: object) -> dict[str, np.ndarray]:
        vecs = [
            [((sum(map(ord, t)) * (j + 1)) % 101) / 101.0 for j in range(8)]
            for t in texts
        ]
        return {"dense_vecs": np.array(vecs, dtype=np.float32)}
