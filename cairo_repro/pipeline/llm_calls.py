"""Shared handling of batched LLM answers, used by every stage that calls a model.

`complete_or_empty` turns failed calls into empty answers and logs them;
`answer_status` classifies one answer for the event log. Extraction and rerank
both classify answers, and aspects and profiles both batch calls through
`complete_or_empty`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from cairo_repro.output.events import EventLog
from cairo_repro.pipeline.call_meta import _ids
from cairo_repro.pipeline.types import ChatModel


def _answer_status(answer: str | None, *, parsed: bool) -> str:
    """Classify one LLM answer as `call_failed`, `unparseable` or `ok`.

    `answer` is `None` when the call itself failed; `parsed` says whether
    parsing the answer yielded anything usable.
    """
    if answer is None:
        return "call_failed"
    return "ok" if parsed else "unparseable"


def _complete_or_empty(
    llm: ChatModel,
    events: EventLog | None = None,
    stage: str = "",
) -> Callable[[list[str], list[dict[str, Any]]], list[str]]:
    """Batch call where a failed (None) answer becomes an empty string.

    Each failed call is recorded as a `call_failed` event for `stage`, with the
    ids from its meta.
    """

    def ask(batch: list[str], metas: list[dict[str, Any]]) -> list[str]:
        answers = llm.complete(batch, metas)
        if events is not None:
            for answer, meta in zip(answers, metas, strict=True):
                if answer is None:
                    events.record(stage, "call_failed", **_ids(meta))
        return [a or "" for a in answers]

    return ask
