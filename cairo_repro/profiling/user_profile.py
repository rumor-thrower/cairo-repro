"""User profiles (paper 4.1): aggregate review extractions per user, then summarise.

Mirrors `generate_user_profiles_text` in the official
`extraction/subjective_profile.py`, minus the LLM call and the embedding model,
which are passed in.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from cairo_repro.llm.chunking import chunk_slices
from cairo_repro.llm.prompt_spans import Span, fill_with_spans


def group_extractions(
    rows: Sequence[tuple[int, str]],
    aspects: dict[int, str],
    sep: str = ";",
) -> dict[str, str]:
    """Join each group's review extractions with `sep`, in file order.

    Users use ";" (official `generate_user_profiles`); items use "\n" (official
    `generate_subjective_profiles`). Groups are returned in sorted key order.

    `rows` holds (review index, user_id) in file order. Users are returned in
    sorted order, as pandas `groupby` does. A review without an aspect answer
    raises, as the official code does under pandas 3 (`astype(str)` keeps NaN);
    the port raises ValueError at this point instead of TypeError.
    """
    grouped: dict[str, list[str]] = {}
    for idx, user in rows:
        if idx not in aspects:
            raise ValueError(f"no aspect answer for review index {idx} (user {user})")
        grouped.setdefault(user, []).append(str(aspects[idx]))
    return {user: sep.join(grouped[user]) for user in sorted(grouped)}


def user_profile_prompt(template: str, dataset_domain: str, extractions: str) -> str:
    return user_profile_prompt_spans(template, dataset_domain, extractions)[0]


def user_profile_prompt_spans(
    template: str, dataset_domain: str, extractions: str
) -> tuple[str, dict[str, Span]]:
    """`user_profile_prompt` plus the span of each value in the prompt."""
    return fill_with_spans(
        template,
        {"dataset_domain": dataset_domain, "review_extractions": extractions},
    )


def collect_profiles(
    prompts: Sequence[str],
    ask: Callable[[list[str], list[dict[str, Any]]], list[str]],
    chunk_size: int,
    metas: Sequence[dict[str, Any]] | None = None,
) -> list[str]:
    """Ask in chunks and return the texts in prompt order.

    `metas[i]` describes prompt `i` and is passed to `ask` with it. Raises
    ValueError if the answers do not match the prompts in number, since the
    official code fails when it assigns the column.
    """
    if metas is None:
        metas = [{} for _ in prompts]
    if len(metas) != len(prompts):
        raise ValueError("metas and prompts must have the same length")
    texts: list[str] = []
    for sl in chunk_slices(len(prompts), chunk_size):
        texts.extend(ask(list(prompts[sl]), list(metas[sl])))
    if len(texts) != len(prompts):
        raise ValueError(f"{len(texts)} answers for {len(prompts)} prompts")
    return texts


def profile_rows(
    user_ids: Sequence[str],
    texts: Sequence[str],
    embed: Callable[[list[str]], list[Sequence[float]]],
) -> list[dict[str, object]]:
    vectors = embed(list(texts))
    return [
        {
            "user_id": user,
            "user_profile": text,
            "embedding": [float(x) for x in vec],
        }
        for user, text, vec in zip(user_ids, texts, vectors, strict=True)
    ]
