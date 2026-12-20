"""Review aspect extraction (paper 4.1): prompts, chunking and answer bookkeeping.

Mirrors the LLM-free parts of `generate_review_aspects` and
`read_review_aspects` in the official `extraction/subjective_profile.py`.
The LLM call is passed in as `ask`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence


def review_prompt(template: str, dataset_domain: str, title: str, text: str) -> str:
    """Fill the aspect prompt with the review as `json.dumps` of title and text.

    `json.dumps` keeps the default `ensure_ascii=True`, so non-ASCII characters
    are escaped, as in the official code.
    """
    review = json.dumps({"title": title, "text": text})
    return template.format(dataset_domain=dataset_domain, review=review)


def collect_aspects(
    indices: Sequence[int],
    prompts: Sequence[str],
    ask: Callable[[list[str]], list[str]],
    chunk_size: int,
) -> dict[int, str]:
    """Ask in chunks and key each answer by its review index.

    `zip` truncates a short answer list, so a review whose answer is missing
    gets no entry at all. The official code does the same, silently.
    """
    if len(indices) != len(prompts):
        raise ValueError("indices and prompts must have the same length")
    answers: dict[int, str] = {}
    for start in range(0, len(prompts), chunk_size):
        chunk_idx = indices[start : start + chunk_size]
        chunk_prompts = list(prompts[start : start + chunk_size])
        for idx, answer in zip(chunk_idx, ask(chunk_prompts)):
            answers[idx] = answer
    return answers


def restore_keys(saved: Mapping[str, str]) -> dict[int, str]:
    """JSON stores the index keys as strings. Restore them to int."""
    return {int(k): v for k, v in saved.items()}
