"""Online filtering for one user, run per request from the offline index.

For a user and the items in the user's history and candidates, this does two things
and nothing else:
  * the AdaFS controller (search stage, top-k) keeps the objective features of each
    (user, item) pair, `select_objectives`;
  * the subjective trait most similar to the user is chosen, by dot product on the
    stored embeddings (`rerank_parts` with the default "selection" options).

No LLM is called and no embedder is loaded: the user profile, the item vectors and
the trait embeddings all come from the index. The text returned per item is the
block that the reranking prompt would show for it.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from cairo_repro.model.selection import select_objectives
from cairo_repro.output.index import OfflineIndex
from cairo_repro.rerank.rerank import ItemFields, item_block, item_fields


@dataclass(frozen=True)
class OnlineFilter:
    user_id: str
    # asin -> objective features kept by the controller, highest weight first
    features: Mapping[str, list[str]]
    # asin -> the item block of the prompt (title, kept features, chosen trait)
    blocks: Mapping[str, str]
    # asin -> the same block as structured parts (`blocks` is its text)
    fields: Mapping[str, ItemFields]
    candidates: list[str]
    gold: str
    seconds: float
    # asin -> title, for display
    titles: Mapping[str, str] = field(default_factory=dict)


def filter_user(index: OfflineIndex, user_id: str) -> OnlineFilter:
    """Run the online filter for `user_id` on the index's history and candidates."""
    if user_id not in index.samples:
        raise KeyError(f"user {user_id!r} is not in the index")
    sample = index.samples[user_id]
    asins = list(dict.fromkeys([*sample.history, *sample.candidates]))

    start = time.perf_counter()
    masks = select_objectives(
        index.model,
        [user_id] * len(asins),
        asins,
        index.items,
        index.user_profiles,
        index.categorical_order,
        index.vector_names,
        index.item_vector_names,
        index.numeric_names,
        tables=index.entity_tables(),
    )
    inputs = replace(index.inputs, masks=masks)
    fields = {asin: item_fields(inputs, user_id, asin) for asin in asins}
    blocks = {asin: item_block(fields[asin], asin) for asin in asins}
    seconds = time.perf_counter() - start

    return OnlineFilter(
        user_id=user_id,
        features=masks.get(user_id, {}),
        blocks=blocks,
        fields=fields,
        candidates=list(sample.candidates),
        gold=index.gold[user_id],
        seconds=seconds,
        titles={
            a: str(index.inputs.item_meta.get(a, {}).get("title", a)) for a in asins
        },
    )
