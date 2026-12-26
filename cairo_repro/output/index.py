"""Offline index: what the online filter needs, written once after a run.

The paper's offline stage (structuring the items, profiling the users, training the
controller) runs once. Its results go here, so that the online stage (choosing the
objective features and the subjective trait for each candidate of a user) only
reads them. Nothing here calls an LLM or an embedder.

Layout of the index folder (no pickle; arrays in `.npz`, text in `.json`/`.jsonl`):
  manifest.json   format version, run information, model and column layout
  model.pt        AdaFS state dict (loaded with `weights_only=True`)
  items.npz       `parent_asin`, numeric categories and the item vectors
  users.npz       `user_id` and the user profile embeddings
  traits.npz      embeddings of the subjective traits; traits.jsonl has their text
  objectives.jsonl, item_meta.jsonl, samples.jsonl   the rows of the rerank inputs
  profiles.jsonl  user profile text (for display)
  rerank.jsonl    the reranking answers recorded in the run (for display)
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from cairo_repro.encoding.model_inputs import EntityTables, entity_tables
from cairo_repro.model.adafs import AdaFSHard
from cairo_repro.rerank.rerank import (
    Objectives,
    RerankInputs,
    RerankSample,
    Subjective,
    subjectives_from_rows,
)

INDEX_FORMAT = 1


@dataclass
class OfflineIndex:
    """The loaded index. `inputs` has masks empty: the online step fills them in."""

    manifest: dict[str, Any]
    model: AdaFSHard
    items: pd.DataFrame
    user_profiles: pd.DataFrame
    inputs: RerankInputs
    samples: dict[str, RerankSample]
    gold: dict[str, str]
    profiles: dict[str, str]
    rerank_rows: dict[str, dict[str, Any]]
    _tables: EntityTables | None = field(default=None, init=False, repr=False)

    def entity_tables(self) -> EntityTables:
        """Per-entity matrices for `select_objectives`, built on first use: the index
        does not change, so they are the same for every online filter."""
        if self._tables is None:
            self._tables = entity_tables(
                self.items,
                self.user_profiles,
                self.categorical_order[2:],
                self.vector_names[1:],
            )
        return self._tables

    @property
    def categorical_order(self) -> list[str]:
        return list(self.manifest["categorical_order"])

    @property
    def vector_names(self) -> list[str]:
        return list(self.manifest["vector_names"])

    @property
    def item_vector_names(self) -> list[str]:
        return list(self.manifest["item_vector_names"])

    @property
    def numeric_names(self) -> list[str]:
        return list(self.manifest["numeric_names"])


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_index(
    out: Path,
    *,
    model: AdaFSHard,
    model_args: Mapping[str, Any],
    items: pd.DataFrame,
    user_profiles: pd.DataFrame,
    numeric_names: Sequence[str],
    categorical_order: Sequence[str],
    vector_names: Sequence[str],
    objectives: Sequence[Mapping[str, Any]],
    subjectives: Sequence[Mapping[str, Any]],
    inputs: RerankInputs,
    samples: Sequence[RerankSample],
    gold: Mapping[str, str],
    profiles: Mapping[str, str],
    rerank_rows: Sequence[Mapping[str, Any]],
    run_info: Mapping[str, Any],
) -> Path:
    """Write the index into `out` (created if needed) and return that folder.

    `subjectives` are the rows of `subjective_rows` (with `embedding`), and
    `inputs.user_embeddings` must cover every user in `user_profiles`.
    """
    out.mkdir(parents=True, exist_ok=True)
    item_vector_names = list(vector_names[1:])
    item_arrays: dict[str, np.ndarray] = {
        "parent_asin": items["parent_asin"].to_numpy(dtype=str),
        "numeric": items[list(numeric_names)].to_numpy(dtype=np.int64),
    }
    for name in item_vector_names:
        item_arrays[f"vec_{name}"] = np.stack(items[name].to_list()).astype(np.float32)
    np.savez(out / "items.npz", **item_arrays)
    np.savez(
        out / "users.npz",
        user_id=user_profiles["user_id"].to_numpy(dtype=str),
        embedding=np.stack(user_profiles["embedding"].to_list()).astype(np.float32),
    )
    trait_rows = list(subjectives)
    np.savez(
        out / "traits.npz",
        embedding=np.asarray(
            [row["embedding"] for row in trait_rows], dtype=np.float32
        ).reshape(len(trait_rows), -1),
    )
    _write_jsonl(
        out / "traits.jsonl",
        [{k: v for k, v in row.items() if k != "embedding"} for row in trait_rows],
    )
    _write_jsonl(out / "objectives.jsonl", objectives)
    _write_jsonl(
        out / "item_meta.jsonl",
        [{"parent_asin": a, **dict(m)} for a, m in inputs.item_meta.items()],
    )
    _write_jsonl(
        out / "samples.jsonl",
        [
            {
                "user_id": s.user_id,
                "history": list(s.history),
                "candidates": list(s.candidates),
                "gold": gold[s.user_id],
            }
            for s in samples
        ],
    )
    _write_jsonl(
        out / "profiles.jsonl",
        [{"user_id": u, "profile": t} for u, t in profiles.items()],
    )
    _write_jsonl(out / "rerank.jsonl", rerank_rows)
    torch.save(model.state_dict(), out / "model.pt")
    manifest = {
        "format": INDEX_FORMAT,
        "model": dict(model_args),
        "categorical_order": list(categorical_order),
        "numeric_names": list(numeric_names),
        "vector_names": list(vector_names),
        "item_vector_names": item_vector_names,
        "counts": {
            "items": len(items),
            "users": len(user_profiles),
            "traits": len(trait_rows),
            "samples": len(samples),
        },
        "run": dict(run_info),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False)
    )
    return out


def load_index(folder: Path) -> OfflineIndex:
    """Read an index written by `write_index`. The model is set to eval mode."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("format") != INDEX_FORMAT:
        raise ValueError(
            f"index format {manifest.get('format')!r}, expected {INDEX_FORMAT}"
        )
    model = AdaFSHard(**manifest["model"])
    model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
    model.eval()

    with np.load(folder / "items.npz") as arrays:
        item_table = pd.DataFrame({"parent_asin": arrays["parent_asin"].astype(object)})
        numeric = arrays["numeric"]
        for j, name in enumerate(manifest["numeric_names"]):
            item_table[name] = numeric[:, j]
        for name in manifest["item_vector_names"]:
            vecs = arrays[f"vec_{name}"]
            item_table[name] = pd.Series(list(vecs), dtype=object)
    with np.load(folder / "users.npz") as arrays:
        user_profiles = pd.DataFrame(
            {
                "user_id": arrays["user_id"].astype(object),
                "embedding": list(arrays["embedding"]),
            }
        )
    with np.load(folder / "traits.npz") as arrays:
        traits_emb = arrays["embedding"]
    trait_rows = _read_jsonl(folder / "traits.jsonl")
    for row, emb in zip(trait_rows, traits_emb, strict=True):
        row["embedding"] = emb.tolist()
    subjectives: list[Subjective] = subjectives_from_rows(trait_rows)

    objective_rows = _read_jsonl(folder / "objectives.jsonl")
    columns = sorted({k for o in objective_rows for k in o} - {"parent_asin"})
    item_meta = {
        row["parent_asin"]: {k: v for k, v in row.items() if k != "parent_asin"}
        for row in _read_jsonl(folder / "item_meta.jsonl")
    }
    samples: dict[str, RerankSample] = {}
    gold: dict[str, str] = {}
    for row in _read_jsonl(folder / "samples.jsonl"):
        samples[row["user_id"]] = RerankSample(
            row["user_id"], row["history"], row["candidates"]
        )
        gold[row["user_id"]] = row["gold"]

    inputs = RerankInputs(
        subjectives=subjectives,
        objectives=Objectives(
            columns=columns,
            rows={o["parent_asin"]: o for o in objective_rows},
        ),
        masks={},
        user_embeddings=dict(
            zip(
                user_profiles["user_id"],
                (list(e) for e in user_profiles["embedding"]),
                strict=True,
            )
        ),
        item_meta=item_meta,
    )
    profiles = {
        r["user_id"]: r["profile"] for r in _read_jsonl(folder / "profiles.jsonl")
    }
    rerank_rows = {r["user_id"]: r for r in _read_jsonl(folder / "rerank.jsonl")}
    return OfflineIndex(
        profiles=profiles,
        rerank_rows=rerank_rows,
        manifest=manifest,
        model=model,
        items=item_table,
        user_profiles=user_profiles,
        inputs=inputs,
        samples=samples,
        gold=gold,
    )
