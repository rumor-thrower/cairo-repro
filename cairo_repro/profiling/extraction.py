"""Extraction stage: objective key values and subjective profiles (paper 4.1).

Mirrors the LLM-free parts of the official `extraction/objective_profile.py`
and `extraction/subjective_profile.py`, and `utils/process_string.py`. The LLM
call is outside this module: callers pass in its raw response text.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from cairo_repro.llm.prompt_spans import Span, fill_with_spans

NUMERIC_META = ("average_rating", "rating_number", "price")
META_COLUMNS = (
    "title",
    "main_category",
    "average_rating",
    "rating_number",
    "price",
    "store",
)


def strip_code_fences(text: str) -> str:
    """Remove a leading ```json or ``` and a trailing ``` (then strip whitespace)."""
    s = text.strip()
    if s.startswith("```json"):
        s = s[7:]
    elif s.startswith("```"):
        s = s[3:]
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def render_key_prompt(
    template: str, dataset_domain: str, item_description: str, features: object
) -> str:
    """Fill the key-value extraction prompt.

    `features` is inserted with `str()`, as the official code does: a Python
    list repr (single quotes), not JSON, even though the template says JSON.
    """
    return render_key_prompt_spans(
        template, dataset_domain, item_description, features
    )[0]


def render_key_prompt_spans(
    template: str, dataset_domain: str, item_description: str, features: object
) -> tuple[str, dict[str, Span]]:
    """`render_key_prompt` plus the span of each value in the prompt."""
    return fill_with_spans(
        template,
        {
            "dataset_domain": dataset_domain,
            "item_description": item_description,
            "features": str(features),
        },
    )


def parse_key_values(response: str | None, item_id: str) -> dict[str, Any] | None:
    """One item's extraction as {feature_name: {feature_value, feature_value_reason}}.

    Returns None for an invalid or missing response, so the caller can skip the
    item (the official code prints and skips). `parent_asin` comes first.
    Code fences around the JSON are stripped first.
    """
    if response is None:
        return None
    try:
        obj = json.loads(strip_code_fences(response))
        flat = {
            item["feature_name"]: {
                "feature_value": item["feature_value"],
                "feature_value_reason": item["feature_value_reason"],
            }
            for item in obj["extracted_values"]
        }
    except (json.JSONDecodeError, TypeError, KeyError):
        return None
    return {"parent_asin": {"feature_value": item_id}, **flat}


def _to_number(value: object) -> float | int | None:
    """Like `pd.to_numeric(errors="coerce")` for one value; None for missing."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        f = float(str(value).strip())
    except ValueError:
        return None
    return None if math.isnan(f) else f


def objective_table(
    extractions: Sequence[Mapping[str, Mapping[str, Any]]],
    meta_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Objective profile rows: extracted values left-joined with item metadata.

    Each extraction maps feature -> {feature_value, ...}. Null values are dropped
    here, as in the official code. Numeric metadata is coerced, and missing
    values become None.
    """
    meta_by_asin = {m["parent_asin"]: m for m in meta_rows}
    rows: list[dict[str, Any]] = []
    for ext in extractions:
        flat = {k: v["feature_value"] for k, v in ext.items() if v is not None}
        meta = meta_by_asin.get(flat.get("parent_asin"), {})
        row = dict(flat)
        for col in META_COLUMNS:
            row[col] = meta.get(col)
        for col in NUMERIC_META:
            row[col] = _to_number(row[col])
        rows.append({k: (None if _is_nan(v) else v) for k, v in row.items()})
    return rows


def _is_nan(value: object) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _trait_rows(
    subjective_profiles: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten per-item profile lists into one row per trait (no embedding yet)."""
    rows = []
    for item in subjective_profiles:
        for prof in item["profiles"]:
            rows.append(
                {
                    "parent_asin": item["parent_asin"],
                    "ID": prof.get("ID"),
                    "name": prof.get("Name"),
                    "description": prof.get("Description"),
                    "evidence_rationale": prof.get("Evidence_Rationale"),
                }
            )
    return rows


def subjective_rows(
    subjective_profiles: Sequence[Mapping[str, Any]],
    embed: Callable[[list[str]], list[Sequence[float]]],
) -> list[dict[str, Any]]:
    """One row per trait, with an embedding of "name: description".

    `embed` maps texts to vectors (BGE-M3 in the official code). Keys follow the
    official table: ID, name, description, evidence_rationale, embedding.
    """
    rows = _trait_rows(subjective_profiles)
    vectors = embed([f"{r['name']}: {r['description']}" for r in rows])
    for row, vec in zip(rows, vectors, strict=True):
        row["embedding"] = [float(x) for x in vec]
    return rows
