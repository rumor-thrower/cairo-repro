"""Write a run's intermediate values to `out/artifacts/` for inspection.

Only small values are written: objective rows, aspect answers, user extraction
text and profile text, subjective trait rows (without embeddings), the selected
features, and the training history.
Embeddings are not written, since they are large and can be recomputed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from cairo_repro.pipeline import PipelineResult, RerankResult


def _jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _artifact_folder(out: Path) -> Path:
    """Create `out/artifacts/` if needed and return it."""
    folder = out / "artifacts"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_artifacts(result: PipelineResult, reviews: pd.DataFrame, out: Path) -> Path:
    """Write the artifacts into `out/artifacts/` and return that folder."""
    folder = _artifact_folder(out)
    _jsonl(folder / "objectives.jsonl", result.objectives)

    trace = result.profile_trace
    if trace is not None:
        _jsonl(
            folder / "aspects.jsonl",
            [
                {
                    "review_index": i,
                    "user_id": reviews["user_id"].iloc[i],
                    "parent_asin": reviews["parent_asin"].iloc[i],
                    "answer": answer,
                }
                for i, answer in sorted(trace.aspects.items())
            ],
        )
        _jsonl(
            folder / "profiles.jsonl",
            [
                {
                    "user_id": user,
                    "review_extractions": trace.extractions[user],
                    "user_profile": text,
                }
                for user, text in trace.texts.items()
            ],
        )

    _jsonl(
        folder / "subjective.jsonl",
        [
            {k: v for k, v in row.items() if k != "embedding"}
            for row in result.subjective
        ],
    )
    (folder / "selected.json").write_text(
        json.dumps(result.selected, ensure_ascii=False, indent=1)
    )
    (folder / "history.json").write_text(json.dumps(result.history, indent=1))
    return folder


def write_rerank_artifact(result: RerankResult, out: Path) -> Path:
    """Write one row per user to `out/artifacts/rerank.jsonl` and return its path.

    Each row has the candidate order shown to the model, the ranking it gave, the
    ground-truth rank and the metrics for that user. Embeddings are not written.
    """
    path = _artifact_folder(out) / "rerank.jsonl"
    _jsonl(path, result.rows)
    return path
