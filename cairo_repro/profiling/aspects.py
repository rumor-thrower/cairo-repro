"""Review aspect extraction (paper 4.1): prompts, chunking and answer bookkeeping.

Mirrors the LLM-free parts of `generate_review_aspects` and
`read_review_aspects` in the official `extraction/subjective_profile.py`.
The LLM call is passed in as `ask`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from cairo_repro.llm.chunking import chunk_slices
from cairo_repro.llm.prompt_spans import Span, fill_with_spans


def review_prompt(template: str, dataset_domain: str, title: str, text: str) -> str:
    """Fill the aspect prompt with the review as `json.dumps` of title and text.

    `json.dumps` keeps the default `ensure_ascii=True`, so non-ASCII characters
    are escaped, as in the official code.
    """
    return review_prompt_spans(template, dataset_domain, title, text)[0]


def review_prompt_spans(
    template: str, dataset_domain: str, title: str, text: str
) -> tuple[str, dict[str, Span]]:
    """`review_prompt` plus the span of each value. `review` is `json.dumps` output."""
    review = json.dumps({"title": title, "text": text})
    return fill_with_spans(
        template, {"dataset_domain": dataset_domain, "review": review}
    )


def collect_aspects(
    indices: Sequence[int],
    prompts: Sequence[str],
    ask: Callable[[list[str], list[dict[str, Any]]], list[str]],
    chunk_size: int,
    metas: Sequence[dict[str, Any]] | None = None,
) -> dict[int, str]:
    """Ask in chunks and key each answer by its review index.

    `metas[i]` describes review `i` and is passed to `ask` with its prompt.
    `zip` truncates a short answer list, so a review whose answer is missing
    gets no entry at all. The official code does the same, silently.
    """
    if len(indices) != len(prompts):
        raise ValueError("indices and prompts must have the same length")
    if metas is None:
        metas = [{} for _ in prompts]
    if len(metas) != len(prompts):
        raise ValueError("metas and prompts must have the same length")
    answers: dict[int, str] = {}
    for sl in chunk_slices(len(prompts), chunk_size):
        batch = ask(list(prompts[sl]), list(metas[sl]))
        for idx, answer in zip(indices[sl], batch):
            answers[idx] = answer
    return answers


def restore_keys(saved: Mapping[str, str]) -> dict[int, str]:
    """JSON stores the index keys as strings. Restore them to int."""
    return {int(k): v for k, v in saved.items()}
