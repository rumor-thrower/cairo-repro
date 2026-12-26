"""Meta of one LLM call: its id fields and the segments of its prompt.

The segments record where each part of a prompt came from, so a logged call can
be traced back to the config fields and data that built it. Every stage that
makes calls builds its metas here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from cairo_repro.llm.prompt_spans import Span
from cairo_repro.pipeline.types import PipelineConfig


def _segment(
    name: str, source: str, text: str | None, span: Span | None = None
) -> dict[str, Any]:
    """One part of a prompt: what it is, where it came from, and its text.

    `text` is None for a part whose text is not recorded in the log (the
    template: `source` names the config field that holds it). `span` is the
    `(start, end)` of the text in the prompt, end exclusive, when known; it is
    left out of the segment otherwise, so older log lines keep their shape.
    """
    seg: dict[str, Any] = {"name": name, "source": source, "text": text}
    if span is not None:
        seg["start"], seg["end"] = span
    return seg


def _recorded(
    prompt: str, spans: Mapping[str, Span], items: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    """Segments for the `(name, source)` items the prompt actually used.

    The text is the prompt's slice at the span, so it is the value that was
    inserted by construction. A value the template does not place in the prompt
    gets no segment.
    """
    return [
        _segment(n, s, prompt[spans[n][0] : spans[n][1]], spans[n])
        for n, s in items
        if n in spans
    ]


def _base_segments(
    config: PipelineConfig, stage: str, prompt: str, spans: Mapping[str, Span]
) -> list[dict[str, Any]]:
    """Segments every prompt of a stage shares: its template and the domain.

    `stage` names a field of `Templates` (`extraction`, `aspect`, `user_profile`,
    `rerank`). The domain segment is present only if the template uses it.
    """
    return [
        _segment("template", f"config.templates.{stage}", None),
        *_recorded(prompt, spans, [("dataset_domain", "config.dataset_domain")]),
    ]


def _stage_segments(
    config: PipelineConfig,
    stage: str,
    prompt: str,
    spans: Mapping[str, Span],
    items: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Every segment of a stage's call: `_base_segments` then the `items` recorded.

    `items` are the `(name, source)` pairs specific to the call, as in `_recorded`.
    """
    return [
        *_base_segments(config, stage, prompt, spans),
        *_recorded(prompt, spans, items),
    ]


def _ids(meta: dict[str, Any] | None) -> dict[str, Any]:
    """The id fields of a call's meta, without its segments (for event rows)."""
    return {} if meta is None else {k: v for k, v in meta.items() if k != "segments"}
