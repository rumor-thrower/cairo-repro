"""Reranking stage: prompt assembly, response parsing and rank lookup (paper 4.3).

Mirrors the `selection` path of the official `reranking/prompt_builder.py`
(`build_rerank_prompt`) and `reranking/main.py` (`_parse_ranking_asin`,
`_gt_rank`). Ablations (`random`, `all`, `raw`) and `obj_for_sub` are not
ported yet.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cairo_repro.extraction import strip_code_fences
from cairo_repro.subjective import rank_traits

# Metadata fields the official code reads when an item has no objective row.
META_FEATURES = ("price", "average_rating", "rating_number")
NO_TRAIT = "N/A"


@dataclass(frozen=True)
class Objectives:
    """Objective feature table: column names plus one row (feature -> value) per item.

    A value of None stands for a missing value (NaN in the official DataFrame).
    """

    columns: Sequence[str]
    rows: Mapping[str, Mapping[str, object]]


@dataclass(frozen=True)
class Subjective:
    trait_id: str
    parent_asin: str
    name: str
    description: str
    embedding: Sequence[float]


@dataclass(frozen=True)
class RerankSample:
    user_id: str
    history: Sequence[str]
    candidates: Sequence[str]


@dataclass
class RerankInputs:
    subjectives: Sequence[Subjective]
    objectives: Objectives
    masks: Mapping[str, Mapping[str, Sequence[str]]]  # user -> asin -> features
    user_embeddings: Mapping[str, Sequence[float]]
    item_meta: Mapping[str, Mapping[str, object]]  # asin -> title, META_FEATURES
    max_history_len: int = 50


def _selected_trait(inputs: RerankInputs, user_id: str, asin: str) -> str | None:
    """Top trait text for (user, item) by dot product, or None if none is usable."""
    if user_id not in inputs.user_embeddings:
        return None
    traits = [t for t in inputs.subjectives if t.parent_asin == asin]
    if not traits:
        return None
    by_id = {t.trait_id: t for t in traits}
    ranked = rank_traits(
        inputs.user_embeddings[user_id],
        [(t.trait_id, t.embedding) for t in traits],
        "dot",
    )
    top = by_id[ranked[0]]
    return f"{top.name}; {top.description}"


def _title(inputs: RerankInputs, asin: str) -> str:
    return str(inputs.item_meta.get(asin, {}).get("title", asin))


def _item_block(inputs: RerankInputs, user_id: str, asin: str) -> str:
    """The JSON-like block for one item, as in the official `describe_item`."""
    meta = inputs.item_meta.get(asin, {})
    parts: dict[str, str] = {"Title": _title(inputs, asin)}
    row = inputs.objectives.rows.get(asin)
    for feat in inputs.masks.get(user_id, {}).get(asin, []):
        value = None
        if row is not None and feat in inputs.objectives.columns:
            value = row.get(feat)
        elif feat in META_FEATURES:
            value = meta.get(feat)
        if value is not None:
            parts[feat] = str(value)

    trait_text = _selected_trait(inputs, user_id, asin)
    obj_lines = "\n".join(f'"{k}": "{v}"' for k, v in parts.items())
    sub_line = f'"Feature that can appeal to the user": "{trait_text or NO_TRAIT}"'
    inner = "{\n" + f'"parent_asin": "{asin}"\n' + obj_lines + "\n" + sub_line + "\n}"
    return f'"{asin}": {inner}'


def build_rerank_prompt(
    sample: RerankSample,
    inputs: RerankInputs,
    template: str,
    user_profile_text: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Fill the rerank template. Returns (prompt, asin -> title for candidates).

    `template` must already have its `{dataset_domain}` filled in.
    """
    history = sample.history[-inputs.max_history_len :]
    candidates = list(sample.candidates)
    user = sample.user_id

    history_blocks = "\n\n".join(_item_block(inputs, user, a) for a in history)
    candidate_blocks = "\n\n".join(_item_block(inputs, user, a) for a in candidates)
    asin_list = "[" + ",\n".join(f'"{a}"' for a in candidates) + "]"

    kwargs = {
        "history": history_blocks,
        "candidates": candidate_blocks,
        "asin_list": asin_list,
    }
    if user_profile_text is not None:
        kwargs["user_profile"] = user_profile_text
    prompt = template.format(**kwargs)

    titles = {a: _title(inputs, a) for a in candidates}
    return prompt, titles


def parse_ranking(raw: str, candidates: Sequence[str]) -> list[str]:
    """Candidate ASINs in the order the model ranked them.

    Accepts entries as objects with "asin" or as bare strings. Drops unknown
    and repeated ASINs and strips whitespace. Code fences are stripped first.
    Invalid JSON gives [].
    Deviations from the official parser, which is not reached by any oracle
    case: non-object JSON (e.g. "null") and non-list "ranking" give [] here
    instead of raising, and non-string "asin" values are skipped.
    """
    if not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(strip_code_fences(raw))
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, dict):
        return []
    entries = parsed.get("ranking", [])
    if not isinstance(entries, list):
        return []

    valid = set(candidates)
    seen: set[str] = set()
    ranked: list[str] = []
    for entry in entries:
        if isinstance(entry, dict):
            asin = entry.get("asin", "")
        elif isinstance(entry, str):
            asin = entry
        else:
            continue
        if not isinstance(asin, str):
            continue
        asin = asin.strip()
        if asin in valid and asin not in seen:
            seen.add(asin)
            ranked.append(asin)
    return ranked


def gt_rank(ranked: Sequence[str], gt: str, n_candidates: int) -> int:
    """1-indexed rank of the ground truth; n_candidates if it was not ranked."""
    try:
        return ranked.index(gt) + 1
    except ValueError:
        return n_candidates
