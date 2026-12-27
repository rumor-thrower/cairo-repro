"""Rerank stage: one LLM call per user ranks its candidates, then the ranks are scored.

This runs after the profiler, since it needs candidates and traits that the
profiler does not produce (see `pipeline.py`).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cairo_repro.llm.chunking import chunk_slices
from cairo_repro.llm.prompt_spans import Span
from cairo_repro.model.metrics import compute_metrics
from cairo_repro.output.events import EventLog
from cairo_repro.pipeline.call_meta import _stage_segments
from cairo_repro.pipeline.llm_calls import _answer_status
from cairo_repro.pipeline.types import ChatModel, PipelineConfig
from cairo_repro.rerank.rerank import (
    PromptOptions,
    RerankInputs,
    RerankSample,
    fill_rerank_template_spans,
    gt_rank,
    parse_ranking,
    rerank_parts_for,
)


@dataclass
class RerankResult:
    """One row per user in `rows`, and the metrics over the users with a ranking."""

    rows: list[dict[str, Any]]
    metrics: dict[str, float]


def _rerank_row(
    s: RerankSample,
    answer: str | None,
    gt: str,
    events: EventLog | None,
) -> tuple[dict[str, Any], int | None]:
    """Turn one user's answer into its result row and rank.

    The rank is `None` unless the status is `ok`. A failed or unparseable answer
    is logged to `events` when one is given.
    """
    ranking = [] if answer is None else parse_ranking(answer, s.candidates)
    status = _answer_status(answer, parsed=bool(ranking))
    row: dict[str, Any] = {
        "user_id": s.user_id,
        "gt_asin": gt,
        "shown_order": list(s.candidates),
        "status": status,
        "ranking": ranking,
        "gt_listed": gt in ranking,
        "gt_rank": None,
        "metrics": None,
    }
    if status != "ok":
        if events is not None:
            events.record("rerank", status, user_id=s.user_id, gt_asin=gt)
        return row, None
    rank = gt_rank(ranking, gt, len(s.candidates))
    row["gt_rank"] = rank
    row["metrics"] = compute_metrics([rank])
    return row, rank


def _rerank_prompts(
    config: PipelineConfig,
    template: str,
    samples: Sequence[RerankSample],
    parts_of: Callable[[RerankSample], dict[str, str]],
    gold: Mapping[str, str],
    profiles: Mapping[str, str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build each user's rerank prompt and the meta of its call, in sample order."""
    domain = {"dataset_domain": config.dataset_domain}

    def fill(parts: Mapping[str, str], profile: str) -> tuple[str, dict[str, Span]]:
        return fill_rerank_template_spans(template, {**parts, **domain}, profile)

    prompts: list[str] = []
    metas: list[dict[str, Any]] = []
    for s in samples:
        profile = profiles.get(s.user_id, "")
        prompt, spans = fill(parts_of(s), profile)
        prompts.append(prompt)
        metas.append(_rerank_meta(config, s, gold[s.user_id], prompt, spans))
    return prompts, metas


def _rerank_rows(
    samples: Sequence[RerankSample],
    answers: Sequence[str | None],
    gold: Mapping[str, str],
    events: EventLog | None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Turn each user's answer into its result row, and collect the ranks that exist."""
    rows: list[dict[str, Any]] = []
    ranks: list[int] = []
    for s, answer in zip(samples, answers, strict=True):
        row, rank = _rerank_row(s, answer, gold[s.user_id], events)
        rows.append(row)
        if rank is not None:
            ranks.append(rank)
    return rows, ranks


def _rerank_meta(
    config: PipelineConfig,
    s: RerankSample,
    gt_asin: str,
    prompt: str,
    spans: Mapping[str, Span],
) -> dict[str, Any]:
    """Meta of one rerank call: its ids, its candidates and its prompt's segments."""
    return {
        "user_id": s.user_id,
        "gt_asin": gt_asin,
        "candidates": list(s.candidates),
        "segments": _stage_segments(
            config,
            "rerank",
            prompt,
            spans,
            [
                ("user_profile", f"profile of user {s.user_id}"),
                ("history", "sample.history"),
                ("candidates", "sample.candidates"),
            ],
        ),
    }


def run_rerank(
    samples: Sequence[RerankSample],
    gold: Mapping[str, str],
    inputs: RerankInputs,
    config: PipelineConfig,
    llm: ChatModel,
    *,
    options: PromptOptions = PromptOptions(),
    rng: random.Random | None = None,
    profiles: Mapping[str, str] | None = None,
    events: EventLog | None = None,
) -> RerankResult:
    """Rank each user's candidates with one LLM call per user, then score the ranks.

    `gold` maps a user to the ASIN taken next, which must be one of that sample's
    candidates. `profiles` maps a user to its profile text for `{user_profile}`;
    a user without one gets "". The template is `config.templates.rerank`.

    Deviations from the official code (paper 4.3): a user whose call failed
    (`call_failed`) or whose answer gave no usable ranking (`unparseable`) is
    recorded with no rank and left out of the metrics, where the official code
    counts a missing answer as a miss. A ranking that leaves the ground truth out
    gives it the last rank, as `gt_rank` does.
    """
    template = config.templates.rerank
    if template is None:
        raise ValueError("config.templates.rerank is not set")
    for s in samples:
        if gold.get(s.user_id) not in s.candidates:
            raise ValueError(f"ground truth of user {s.user_id} is not a candidate")
    profiles = profiles or {}

    parts_of = rerank_parts_for(inputs, options, rng)
    prompts, metas = _rerank_prompts(
        config, template, samples, parts_of, gold, profiles
    )

    answers: list[str | None] = []
    for sl in chunk_slices(len(prompts), config.chunk_size):
        answers.extend(llm.complete(prompts[sl], metas[sl]))

    rows, ranks = _rerank_rows(samples, answers, gold, events)
    return RerankResult(rows=rows, metrics=compute_metrics(ranks))
