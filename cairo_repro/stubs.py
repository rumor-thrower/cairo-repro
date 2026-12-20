"""Offline stand-ins for the LLM and the embedder, for tests and dry runs.

They return fixed, deterministic answers, so they check wiring and shapes but
not the quality of any result.
"""

from __future__ import annotations

import json

import numpy as np

KEYS = ("color", "material")


class StubLLM:
    """Answers by which template the prompt came from.

    Extraction prompts get values for `KEYS`, aspect prompts get a fixed
    string, and user-profile prompts get a fixed string.
    """

    def __init__(self, keys: tuple[str, ...] = KEYS):
        self.keys = keys

    def complete(self, prompts: list[str]) -> list[str | None]:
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
                out.append("aspect: ok")
            else:
                out.append("profile: stub")
        return out


class HashEncoder:
    """Deterministic 8-dim embedding of each text."""

    def encode(self, texts: list[str], **kwargs: object) -> dict[str, np.ndarray]:
        vecs = [
            [((sum(map(ord, t)) * (j + 1)) % 101) / 101.0 for j in range(8)]
            for t in texts
        ]
        return {"dense_vecs": np.array(vecs, dtype=np.float32)}
