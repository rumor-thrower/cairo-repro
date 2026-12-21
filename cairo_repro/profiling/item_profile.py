"""Item subjective profiles (paper 4.1): the traits each item is described by.

Mirrors `generate_subjective_profiles` in the official
`extraction/subjective_profile.py` (commit aedbce8), minus the LLM call and the
embedding, which the pipeline passes in.
Per item, the review aspects of its reviews are joined with newlines, and the
item's objective row (without `parent_asin`) is the summary. The LLM answers
with a JSON object `{"profiles": [...]}`.

Deviations from the official code:
  * An item with reviews but no objective row is skipped with a warning. The
    official left-merge gives it the summary "nan".
  * An invalid answer (None, not JSON, or no `profiles` list) raises ValueError
    that names the item. The official code raises a bare JSON error there, so
    the run stops in both.
  * A missing value is `null` in the summary. The official pandas row can hold
    `NaN` where a number is missing.
  * Prompts are sent in chunks of the caller's `chunk_size`; the official code
    uses 8000 for this step.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from cairo_repro.profiling.user_profile import group_extractions


def item_summary(objective_row: Mapping[str, Any]) -> str:
    """The objective row as JSON, without `parent_asin` (official `set_index`)."""
    return json.dumps({k: v for k, v in objective_row.items() if k != "parent_asin"})


def item_profile_prompt(
    template: str, dataset_domain: str, summary: str, extractions: str
) -> str:
    return template.format(
        dataset_domain=dataset_domain,
        item_summary=summary,
        review_extractions=extractions,
    )


def build_item_prompts(
    template: str,
    dataset_domain: str,
    review_asins: Sequence[str],
    aspects: dict[int, str],
    objective_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    """ASINs and prompts of the items that have reviews, in sorted ASIN order.

    `review_asins[i]` is the item of review `i`, and `aspects` is keyed by the
    same index. The official merge is `how="right"` on the reviews side, so the
    order is the one `groupby` gives.
    """
    by_asin = {row["parent_asin"]: row for row in objective_rows}
    grouped = group_extractions(list(enumerate(review_asins)), aspects, sep="\n")
    asins: list[str] = []
    prompts: list[str] = []
    for asin, extractions in grouped.items():
        row = by_asin.get(asin)
        if row is None:
            warnings.warn(f"no objective row for item {asin}; its profile is skipped")
            continue
        asins.append(asin)
        prompts.append(
            item_profile_prompt(
                template, dataset_domain, item_summary(row), extractions
            )
        )
    return asins, prompts


def parse_item_profiles(answer: str | None, asin: str) -> list[dict[str, Any]]:
    """The `profiles` list of one item's answer. Code fences are not stripped.

    Raises ValueError for a failed call or an answer without a `profiles` list.
    """
    if answer is None:
        raise ValueError(f"no profile answer for item {asin}")
    try:
        profiles = json.loads(answer)["profiles"]
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        raise ValueError(f"invalid profile answer for item {asin}") from exc
    if not isinstance(profiles, list):
        raise ValueError(f"'profiles' is not a list for item {asin}")
    return profiles
