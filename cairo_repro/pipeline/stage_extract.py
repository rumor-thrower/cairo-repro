"""Objective extraction stage: one LLM call per item, parsed into objective rows."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from cairo_repro.llm.chunking import chunk_slices
from cairo_repro.output.events import EventLog
from cairo_repro.pipeline.call_meta import _stage_segments
from cairo_repro.pipeline.llm_calls import _answer_status
from cairo_repro.pipeline.types import (
    DESCRIPTION_FIELDS,
    ChatModel,
    PipelineConfig,
)
from cairo_repro.profiling.extraction import (
    objective_table,
    parse_key_values,
    render_key_prompt_spans,
)


def item_description(meta: dict[str, Any]) -> str:
    """Text shown to the LLM for one item.

    Approximates the official `to_json` of the item row; not verified yet.
    """
    return json.dumps(
        {k: meta.get(k) for k in DESCRIPTION_FIELDS}, ensure_ascii=False, default=str
    )


def extract_objectives(
    meta_rows: Sequence[dict[str, Any]],
    config: PipelineConfig,
    llm: ChatModel,
    events: EventLog | None = None,
) -> list[dict[str, Any]]:
    """Objective table rows (one per item) from one LLM call per item.

    The features are `feature_name`/`feature_description` objects, as the
    official prompt expects, passed as a Python list repr like the official code.
    """
    features = str(
        [
            {
                "feature_name": k,
                "feature_description": config.key_descriptions.get(k, k),
            }
            for k in config.keys
        ]
    )
    descriptions = [item_description(m) for m in meta_rows]
    rendered = [
        render_key_prompt_spans(
            config.templates.extraction,
            config.dataset_domain,
            description,
            features,
        )
        for description in descriptions
    ]
    prompts = [prompt for prompt, _ in rendered]
    metas = [
        {
            "parent_asin": m["parent_asin"],
            "segments": _stage_segments(
                config,
                "extraction",
                prompt,
                spans,
                [
                    ("item_description", f"metadata:{m['parent_asin']}"),
                    ("features", "config.keys"),
                ],
            ),
        }
        for m, (prompt, spans) in zip(meta_rows, rendered, strict=True)
    ]
    answers: list[str | None] = []
    for sl in chunk_slices(len(prompts), config.chunk_size):
        answers.extend(llm.complete(prompts[sl], metas[sl]))
    return objective_table(_parse_extractions(meta_rows, answers, events), meta_rows)


def _parse_extractions(
    meta_rows: Sequence[dict[str, Any]],
    answers: Sequence[str | None],
    events: EventLog | None,
) -> list[dict[str, Any]]:
    """Parsed extraction per answer that yielded one; failures go to `events`."""
    extractions = []
    for meta, answer in zip(meta_rows, answers, strict=True):
        parsed = parse_key_values(answer, meta["parent_asin"])
        if parsed is not None:
            extractions.append(parsed)
        else:
            _record_extraction_failure(events, answer, meta["parent_asin"])
    return extractions


def _record_extraction_failure(
    events: EventLog | None,
    answer: str | None,
    parent_asin: str,
) -> None:
    """Log an extraction answer that yielded no key/value pairs, if logging is on."""
    if events is None:
        return
    kind = _answer_status(answer, parsed=False)
    events.record("extraction", kind, parent_asin=parent_asin)
