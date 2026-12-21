"""Prompt part offsets: the helper, and the invariant `prompt[start:end] == text`.

The invariant is checked on the calls each stage really makes, so a change in any
prompt builder that breaks the offsets fails here.
"""

import pytest

from cairo_repro.llm.prompt_spans import fill_with_spans
from cairo_repro.pipeline import (
    PipelineConfig,
    Templates,
    _segment,
    extract_objectives,
    profile_users,
    run_rerank,
)
from cairo_repro.testing.stubs import HashEncoder, StubLLM
from tests.pipeline.test_pipeline import _config, _synthetic
from tests.pipeline.test_rerank_stage import GOLD, RERANK, _inputs, _samples


class Recording:
    """Passes calls to `inner` and keeps every prompt and meta it was given."""

    def __init__(self, inner):
        self.inner = inner
        self.prompts: list[str] = []
        self.metas: list[dict] = []

    def complete(self, prompts, metas=None):
        self.prompts.extend(prompts)
        self.metas.extend(metas if metas is not None else [None] * len(prompts))
        return self.inner.complete(prompts, metas)


def assert_spans_hold(calls):
    """Every segment with text sits at its span; template segments have no span."""
    checked = 0
    for prompt, meta in calls:
        for seg in meta["segments"]:
            if seg["text"] is None:
                assert "start" not in seg and "end" not in seg, seg["name"]
                continue
            assert {"start", "end"} <= seg.keys(), seg["name"]
            assert prompt[seg["start"] : seg["end"]] == seg["text"], seg["name"]
            checked += 1
    return checked


# --- the helper -------------------------------------------------------------


def test_fill_matches_str_format():
    template = "a {x} b {{literal}} c {y}!"
    values = {"x": "one", "y": "two"}
    prompt, spans = fill_with_spans(template, values)
    assert prompt == template.format(**values)
    assert prompt[spans["x"][0] : spans["x"][1]] == "one"
    assert prompt[spans["y"][0] : spans["y"][1]] == "two"


def test_value_with_placeholder_text_is_not_reinterpreted():
    prompt, spans = fill_with_spans("[{a}][{b}]", {"a": "{b}", "b": "B"})
    assert prompt == "[{b}][B]"
    assert prompt[spans["a"][0] : spans["a"][1]] == "{b}"
    assert prompt[spans["b"][0] : spans["b"][1]] == "B"


def test_repeated_name_keeps_first_span():
    prompt, spans = fill_with_spans("{a}-{a}", {"a": "xy"})
    assert prompt == "xy-xy"
    assert spans["a"] == (0, 2)


def test_empty_value_has_empty_span():
    prompt, spans = fill_with_spans("<{a}>", {"a": ""})
    assert prompt == "<>"
    assert spans["a"] == (1, 1)


def test_missing_value_raises_like_format():
    with pytest.raises(KeyError):
        fill_with_spans("{a} {b}", {"a": "x"})


def test_conversions_and_specs_are_rejected():
    with pytest.raises(ValueError):
        fill_with_spans("{a!r}", {"a": "x"})
    with pytest.raises(ValueError):
        fill_with_spans("{a:>5}", {"a": "x"})


# --- the invariant, per stage ------------------------------------------------


def test_extraction_offsets_hold():
    _, meta, _ = _synthetic()
    rec = Recording(StubLLM())
    extract_objectives(meta, _config(), rec)
    assert assert_spans_hold(zip(rec.prompts, rec.metas)) > 0
    names = {s["name"] for s in rec.metas[0]["segments"]}
    assert {"item_description", "features", "dataset_domain"} <= names


def test_aspect_and_profile_offsets_hold():
    _, _, reviews = _synthetic()
    rec = Recording(StubLLM())
    profile_users(reviews, _config(), rec, HashEncoder())
    assert assert_spans_hold(zip(rec.prompts, rec.metas)) > 0
    stages = {frozenset(s["name"] for s in m["segments"]) for m in rec.metas}
    assert any("review" in names for names in stages)
    assert any("review_extractions" in names for names in stages)


def test_rerank_offsets_hold():
    answers = StubLLM()
    rec = Recording(answers)
    run_rerank(_samples(), GOLD, _inputs(), _rerank_config(RERANK), rec, profiles={})
    assert assert_spans_hold(zip(rec.prompts, rec.metas)) > 0
    names = [s["name"] for s in rec.metas[0]["segments"]]
    assert names == [
        "template",
        "dataset_domain",
        "user_profile",
        "history",
        "candidates",
    ]


def test_domain_segment_is_dropped_when_template_does_not_use_it():
    # The official rerank prompt names the domain in its text, with no placeholder.
    template = (
        "Video Games domain.\n{user_profile}\n{history}\n{candidates}\n{asin_list}"
    )
    rec = Recording(StubLLM())
    run_rerank(_samples(), GOLD, _inputs(), _rerank_config(template), rec, profiles={})
    names = [s["name"] for s in rec.metas[0]["segments"]]
    assert "dataset_domain" not in names
    assert assert_spans_hold(zip(rec.prompts, rec.metas)) > 0


def test_segment_without_span_keeps_the_old_shape():
    seg = _segment("history", "sample.history", "text")
    assert seg == {"name": "history", "source": "sample.history", "text": "text"}


def _rerank_config(template):
    return PipelineConfig(
        dataset_domain="Video Games",
        templates=Templates(extraction="", aspect="", user_profile="", rerank=template),
        keys=(),
        chunk_size=2,
    )
