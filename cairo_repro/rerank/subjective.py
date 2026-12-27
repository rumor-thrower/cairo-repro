"""Subjective traits of the rerank prompt: the trait texts shown for each item.

Covers the subjective ablations `selection`, `random` and `all`.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from cairo_repro.profiling.subjective import rank_traits
from cairo_repro.rerank.rng import require_rng

if TYPE_CHECKING:
    from cairo_repro.rerank.rerank import PromptOptions, RerankInputs


@dataclass(frozen=True)
class Subjective:
    trait_id: str
    parent_asin: str
    name: str
    description: str
    embedding: Sequence[float]
    related_features: Sequence[str] = ()


def subjectives_from_rows(rows: Sequence[Mapping[str, object]]) -> list[Subjective]:
    """`Subjective` traits from the rows of `subjective_rows` (`result.subjective`).

    The model-given `ID` can repeat across items, so `trait_id` is the item's
    ASIN, the ID and the row index; it is unique within the list. A row whose
    name or description is missing (JSON null) is kept with an empty string.
    """
    return [
        Subjective(
            trait_id=f"{row['parent_asin']}-{row.get('ID')}-{i}",
            parent_asin=str(row["parent_asin"]),
            name=str(row.get("name") or ""),
            description=str(row.get("description") or ""),
            embedding=[float(x) for x in row["embedding"]],  # type: ignore[attr-defined]
        )
        for i, row in enumerate(rows)
    ]


def _trait_line(t: Subjective) -> str:
    """A trait as the `name; description` text shown in the prompt."""
    return f"{t.name}; {t.description}"


def _subjective_texts(
    inputs: RerankInputs,
    user_id: str,
    asins: Sequence[str],
    opts: PromptOptions,
    rng: random.Random | None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Trait texts per item and the related objective features (obj_for_sub).

    Only `selection` for a user with an embedding reads `user_id`; every other
    case returns the same result for any user.
    """
    if opts.subjective != "selection":
        return _sampled_texts(inputs, asins, opts.subjective, rng)
    if user_id not in inputs.user_embeddings:
        return {}, {}
    return _selection_texts(inputs, user_id, asins, opts.obj_for_sub)


def _selection_texts(
    inputs: RerankInputs,
    user_id: str,
    asins: Sequence[str],
    obj_for_sub: bool,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Each item's most similar trait to `user_id` (which must have an embedding)."""

    def top_trait(asin: str) -> Subjective | None:
        """Most similar trait to the user by dot product, or None if none is usable."""
        traits = inputs.traits_of(asin)
        if not traits:
            return None
        ranked = rank_traits(
            inputs.user_embeddings[user_id],
            [(t.trait_id, t.embedding) for t in traits],
            "dot",
        )
        return next(t for t in traits if t.trait_id == ranked[0])

    tops = {a: top for a in asins if (top := top_trait(a)) is not None}
    texts = {a: [_trait_line(t)] for a, t in tops.items()}
    related = (
        {a: list(t.related_features) for a, t in tops.items()} if obj_for_sub else {}
    )
    return texts, related


def _sampled_texts(
    inputs: RerankInputs,
    asins: Sequence[str],
    mode: str,
    rng: random.Random | None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The `random` or `all` ablation: traits chosen without the user.

    Random draws happen first, one per item with traits, in the order of `asins`.
    """
    texts: dict[str, list[str]] = {}
    for asin in asins:
        traits = inputs.traits_of(asin)
        if not traits:
            continue
        if mode == "random":
            pick = require_rng(rng).choice(traits)
            texts[asin] = [_trait_line(pick)]
        else:
            texts[asin] = [_trait_line(t) for t in traits]
    return texts, {}
