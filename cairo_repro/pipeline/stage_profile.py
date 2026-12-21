"""Profile stage: review aspects, user profiles and subjective item profiles.

Review aspects are shared by the user profiles and the item profiles, so
`extract_review_aspects` runs once and its answers are passed to both.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from cairo_repro.encoding.text_features import TextEncoder
from cairo_repro.llm.prompt_spans import Span
from cairo_repro.output.events import EventLog
from cairo_repro.pipeline.call_meta import _segment, _stage_segments
from cairo_repro.pipeline.llm_calls import _complete_or_empty
from cairo_repro.pipeline.types import (
    ChatModel,
    PipelineConfig,
    ProfileTrace,
)
from cairo_repro.profiling.aspects import collect_aspects, review_prompt_spans
from cairo_repro.profiling.extraction import subjective_rows
from cairo_repro.profiling.item_profile import build_item_prompts, parse_item_profiles
from cairo_repro.profiling.user_profile import (
    collect_profiles,
    group_extractions,
    profile_rows,
    user_profile_prompt_spans,
)


def _aspect_meta(
    config: PipelineConfig,
    review_index: int,
    review: Any,
    prompt: str,
    spans: Mapping[str, Span],
) -> dict[str, Any]:
    """Meta of one review's aspect call: its review ids and its prompt's segments.

    `review` is an `itertuples` row carrying `user_id` and `parent_asin`.
    """
    return {
        "review_index": review_index,
        "user_id": review.user_id,
        "parent_asin": review.parent_asin,
        "segments": _stage_segments(
            config, "aspect", prompt, spans, [("review", f"reviews[{review_index}]")]
        ),
    }


def extract_review_aspects(
    reviews: pd.DataFrame,
    config: PipelineConfig,
    llm: ChatModel,
    events: EventLog | None = None,
) -> dict[int, str]:
    """Review aspect answers keyed by review position, one LLM call per review."""
    review_rows = list(reviews.itertuples(index=False))
    aspect_rendered = [
        review_prompt_spans(
            config.templates.aspect, config.dataset_domain, r.title, r.text
        )
        for r in review_rows
    ]
    prompts = [prompt for prompt, _ in aspect_rendered]
    aspect_metas = [
        _aspect_meta(config, i, r, prompt, spans)
        for i, (r, (prompt, spans)) in enumerate(
            zip(review_rows, aspect_rendered, strict=True)
        )
    ]
    return collect_aspects(
        list(range(len(prompts))),
        prompts,
        _complete_or_empty(llm, events, "aspect"),
        config.chunk_size,
        metas=aspect_metas,
    )


def profile_users(
    reviews: pd.DataFrame,
    config: PipelineConfig,
    llm: ChatModel,
    embed: TextEncoder,
    *,
    profile_llm: ChatModel | None = None,
    events: EventLog | None = None,
    aspects: dict[int, str] | None = None,
) -> tuple[pd.DataFrame, ProfileTrace]:
    """User profile table (`user_id`, `user_profile`, `embedding`) and its trace.

    Review aspects use `llm` unless `aspects` is given (computed once and shared
    with `profile_items`); the profile text uses `profile_llm` if given.
    """
    if aspects is None:
        aspects = extract_review_aspects(reviews, config, llm, events)
    joined = group_extractions(list(enumerate(reviews["user_id"].tolist())), aspects)
    users = list(joined)
    profile_rendered = [
        user_profile_prompt_spans(
            config.templates.user_profile, config.dataset_domain, joined[u]
        )
        for u in users
    ]
    texts = collect_profiles(
        [prompt for prompt, _ in profile_rendered],
        _complete_or_empty(profile_llm or llm, events, "user_profile"),
        config.chunk_size,
        metas=[
            {
                "user_id": u,
                "segments": _stage_segments(
                    config,
                    "user_profile",
                    prompt,
                    spans,
                    [("review_extractions", f"aspect answers of user {u}")],
                ),
            }
            for u, (prompt, spans) in zip(users, profile_rendered, strict=True)
        ],
    )
    rows = profile_rows(
        users,
        texts,
        lambda ts: embed.encode(ts, batch_size=24, max_length=2048)["dense_vecs"],
    )
    trace = ProfileTrace(
        aspects=dict(aspects),
        extractions=dict(joined),
        texts=dict(zip(users, texts, strict=True)),
    )
    return pd.DataFrame(rows), trace


def profile_items(
    reviews: pd.DataFrame,
    objectives: Sequence[Mapping[str, Any]],
    config: PipelineConfig,
    llm: ChatModel,
    embed: TextEncoder,
    *,
    aspects: dict[int, str],
) -> list[dict[str, Any]]:
    """Subjective trait rows (`subjective_rows`): one per profile, with an embedding.

    `aspects` are the review aspects from `extract_review_aspects`. Items without
    reviews or without an objective row get no profile. An invalid answer raises
    ValueError (see `item_profile.py`).
    """
    if config.templates.subjective is None:
        raise ValueError("config.templates.subjective is needed for item profiles")
    asins, prompts = build_item_prompts(
        config.templates.subjective,
        config.dataset_domain,
        reviews["parent_asin"].tolist(),
        aspects,
        objectives,
    )
    base = [
        _segment("template", "config.templates.subjective", None),
        _segment("dataset_domain", "config.dataset_domain", config.dataset_domain),
    ]
    metas = [{"parent_asin": a, "segments": base} for a in asins]
    answers = collect_profiles(
        prompts,
        lambda batch, metas_: llm.complete(batch, metas_),
        config.chunk_size,
        metas=metas,
    )
    profiles = [
        {"parent_asin": a, "profiles": parse_item_profiles(t, a)}
        for a, t in zip(asins, answers, strict=True)
    ]
    return subjective_rows(
        profiles,
        lambda ts: embed.encode(ts, batch_size=24, max_length=2048)["dense_vecs"],
    )


def _profile_subjective(
    reviews: pd.DataFrame,
    objectives: list[dict[str, Any]],
    config: PipelineConfig,
    llm: ChatModel,
    encoder: TextEncoder,
    aspects: dict[int, str],
) -> list[dict[str, Any]]:
    """Subjective item profiles, or an empty list when the template is unset."""
    if config.templates.subjective is None:
        return []
    return profile_items(reviews, objectives, config, llm, encoder, aspects=aspects)
