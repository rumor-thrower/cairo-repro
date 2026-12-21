"""End-to-end profiler run with stub LLM and embedder.

The LLM and embedder are fakes, so these tests check wiring and shapes, not
numbers. The official Video Games sample cannot be used here: only 3 of its 97
review ASINs appear in its metadata file, so most interactions would be dropped.
"""

import json
import math

import numpy as np
import pandas as pd

from cairo_repro.pipeline import (
    NUMERIC_FEATURES,
    TEXT_META_FEATURES,
    PipelineConfig,
    Templates,
    config_with_keys,
    extract_objectives,
    profile_users,
    run_profiler,
)
from cairo_repro.testing.stubs import HashEncoder, StubLLM

KEYS = ("color", "material")
TEMPLATES = Templates(
    extraction="EXTRACT {dataset_domain} {item_description} {features}",
    aspect="ASPECT {dataset_domain} {review}",
    user_profile="PROFILE {dataset_domain} {review_extractions}",
)


def _config(**over):
    base = dict(
        dataset_domain="Video Games",
        templates=TEMPLATES,
        keys=KEYS,
        n_neg_per_pos=2,
        seed=7,
        batch_size=8,
        chunk_size=4,
        dropout=0.0,
    )
    base.update(over)
    return PipelineConfig(**base)


def _synthetic():
    rng = np.random.default_rng(0)
    items = [f"A{i}" for i in range(8)]
    meta = [
        {
            "parent_asin": a,
            "title": f"title {a}",
            "features": f"['f{a}']",
            "description": "desc",
            "details": "{}",
            "main_category": "Video Games" if i % 2 else None,
            "store": f"store{i % 3}",
            "average_rating": str(3 + (i % 3)),
            "rating_number": str(10 * (i + 1)),
            "price": None if i == 4 else str(5 + i),
        }
        for i, a in enumerate(items)
    ]
    rows = []
    for u in range(5):
        n = 4 + (u % 3)
        chosen = rng.choice(items, size=n, replace=False)
        for t, a in enumerate(chosen):
            rows.append((f"U{u}", str(a), 1000 * u + t))
    interactions = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"])
    reviews = interactions.assign(
        title=[f"t{i}" for i in range(len(interactions))],
        text=[f"review text {i}" for i in range(len(interactions))],
    )
    return interactions, meta, reviews


def test_pipeline_runs_end_to_end_on_synthetic_data():
    interactions, meta, reviews = _synthetic()
    result = run_profiler(
        interactions, meta, reviews, _config(), StubLLM(), HashEncoder()
    )
    assert len(result.history) == 2
    assert [h["stage"] for h in result.history] == [0, 1]
    assert all(math.isfinite(h["loss"]) for h in result.history)
    assert len(result.categorical_dims) == 5
    assert result.vector_names == ["user_profile", *KEYS, *TEXT_META_FEATURES]

    masks = result.test.masks
    n_features = len(result.categorical_dims) + len(result.vector_names)
    assert masks.shape[1] == n_features
    # top-k hard mask with re-weighting: exactly k nonzero entries, summing to 1
    assert (masks > 0).sum(dim=1).eq(4).all()
    np.testing.assert_allclose(masks.sum(dim=1).numpy(), 1.0, rtol=1e-5)

    item_features = {*NUMERIC_FEATURES, *KEYS, *TEXT_META_FEATURES}
    for user, per_item in result.selected.items():
        assert user.startswith("U")
        for feats in per_item.values():
            assert set(feats) <= item_features


def test_pipeline_is_deterministic_for_a_fixed_seed():
    interactions, meta, reviews = _synthetic()
    a = run_profiler(interactions, meta, reviews, _config(), StubLLM(), HashEncoder())
    b = run_profiler(interactions, meta, reviews, _config(), StubLLM(), HashEncoder())
    assert a.history == b.history
    assert a.selected == b.selected


class Recorder:
    """Passes prompts to a stub and remembers them with their metas."""

    def __init__(self):
        self.inner = StubLLM()
        self.prompts = []
        self.metas = []

    def complete(self, prompts, metas=None):
        self.prompts.extend(prompts)
        self.metas.extend(metas or [])
        return self.inner.complete(prompts, metas)


def test_each_stage_uses_its_own_llm_and_features_are_objects():
    interactions, meta, reviews = _synthetic()
    ext, asp, prof = Recorder(), Recorder(), Recorder()
    config = _config(key_descriptions={"color": "the main color"})
    run_profiler(
        interactions,
        meta,
        reviews,
        config,
        StubLLM(),
        HashEncoder(),
        extraction_llm=ext,
        aspect_llm=asp,
        profile_llm=prof,
    )
    assert ext.prompts and all(p.startswith("EXTRACT") for p in ext.prompts)
    assert asp.prompts and all(p.startswith("ASPECT") for p in asp.prompts)
    assert prof.prompts and all(p.startswith("PROFILE") for p in prof.prompts)
    assert "'feature_description': 'the main color'" in ext.prompts[0]
    assert "'feature_description': 'material'" in ext.prompts[0]


def _assert_segments_appear_in_prompts(prompts, metas):
    assert len(prompts) == len(metas) > 0
    for prompt, meta in zip(prompts, metas, strict=True):
        for seg in meta["segments"]:
            if seg["text"] is not None:
                assert seg["text"] in prompt, seg["name"]


def test_extraction_segments_are_the_inputs_of_each_prompt():
    _, meta, _ = _synthetic()
    rec = Recorder()
    extract_objectives(meta, _config(), rec)
    _assert_segments_appear_in_prompts(rec.prompts, rec.metas)
    names = [s["name"] for s in rec.metas[0]["segments"]]
    assert names == ["template", "dataset_domain", "item_description", "features"]
    item = rec.metas[0]["segments"][2]
    assert item["source"] == f"metadata:{rec.metas[0]['parent_asin']}"


def test_aspect_and_profile_segments_point_at_review_and_user():
    _, _, reviews = _synthetic()
    rec = Recorder()
    profile_users(reviews, _config(), rec, HashEncoder())
    _assert_segments_appear_in_prompts(rec.prompts, rec.metas)
    aspect = rec.metas[0]["segments"]
    assert [s["source"] for s in aspect if s["name"] == "review"] == ["reviews[0]"]
    profile = rec.metas[-1]["segments"]
    assert any(s["name"] == "review_extractions" for s in profile)


class _Scripted:
    """Returns the given answers in order, whatever the prompts are."""

    def __init__(self, answers):
        self.answers = list(answers)

    def complete(self, prompts, metas=None):
        return self.answers[: len(prompts)]


def test_extraction_failures_are_recorded_as_events(tmp_path):
    import json

    from cairo_repro.output.events import EventLog

    _, meta, _ = _synthetic()
    rows = meta[:3]
    log = tmp_path / "events.jsonl"
    llm = _Scripted([None, "not json", None])
    extract_objectives(rows, _config(), llm, EventLog(log, "r9"))
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["kind"] for e in events] == ["call_failed", "unparseable", "call_failed"]
    assert [e["parent_asin"] for e in events] == [r["parent_asin"] for r in rows]
    assert all(e["stage"] == "extraction" and e["run_id"] == "r9" for e in events)


def test_failed_aspect_and_profile_calls_are_events(tmp_path):
    import json

    from cairo_repro.output.events import EventLog

    _, _, reviews = _synthetic()
    log = tmp_path / "events.jsonl"
    llm = _Scripted([None] * len(reviews) + [None] * reviews["user_id"].nunique())
    profile_users(reviews, _config(), llm, HashEncoder(), events=EventLog(log))
    events = [json.loads(line) for line in log.read_text().splitlines()]
    aspect = [e for e in events if e["stage"] == "aspect"]
    assert len(aspect) == len(reviews)
    assert [e["review_index"] for e in aspect] == list(range(len(reviews)))
    assert all(e["kind"] == "call_failed" for e in events)
    assert any(e["stage"] == "user_profile" for e in events)


def test_items_without_metadata_are_recorded_as_no_metadata(tmp_path):
    import json

    from cairo_repro.output.events import EventLog

    interactions, meta, reviews = _synthetic()
    extra = interactions.iloc[[0]].copy()
    extra["parent_asin"] = "B_NO_META"
    interactions = pd.concat([interactions, extra], ignore_index=True)
    log = tmp_path / "events.jsonl"
    run_profiler(
        interactions,
        meta,
        reviews,
        _config(),
        StubLLM(),
        HashEncoder(),
        events=EventLog(log),
    )
    events = [json.loads(line) for line in log.read_text().splitlines()]
    dropped = [e for e in events if e["kind"] == "no_metadata"]
    assert len(dropped) == 1
    assert dropped[0]["stage"] == "data"
    assert dropped[0]["parent_asin"] == "B_NO_META"


class _JsonProfiles:
    """Valid subjective answers: one profile per prompt, as the official schema asks."""

    def complete(self, prompts, metas=None):
        return [
            json.dumps(
                {
                    "profiles": [
                        {
                            "ID": "P1",
                            "Name": f"Trait {i}",
                            "Description": "stub",
                            "Evidence_Rationale": "stub",
                        }
                    ]
                }
            )
            for i, _ in enumerate(prompts)
        ]


SUBJECTIVE_TEMPLATES = Templates(
    extraction=TEMPLATES.extraction,
    aspect=TEMPLATES.aspect,
    user_profile=TEMPLATES.user_profile,
    subjective="SUB {dataset_domain} {item_summary} {review_extractions}",
)


def test_config_with_keys_takes_names_and_descriptions_from_discovery(load_oracle):
    oracle = load_oracle("key_discovery.json")
    config = config_with_keys(_config(), oracle["final_answer"])
    assert config.keys == tuple(
        f["feature_name"] for f in oracle["features"]["features"]
    )
    assert config.key_descriptions[config.keys[0]] == "values of " + config.keys[0]


def test_run_profiler_builds_subjective_rows_when_template_given():
    interactions, meta, reviews = _synthetic()
    config = _config(templates=SUBJECTIVE_TEMPLATES)
    result = run_profiler(
        interactions,
        meta,
        reviews,
        config,
        StubLLM(),
        HashEncoder(),
        subjective_llm=_JsonProfiles(),
    )
    assert result.subjective
    assert {r["parent_asin"] for r in result.subjective} <= {
        m["parent_asin"] for m in meta
    }
    assert all(len(r["embedding"]) == 8 for r in result.subjective)


def test_run_profiler_skips_subjective_without_template():
    interactions, meta, reviews = _synthetic()
    result = run_profiler(
        interactions, meta, reviews, _config(), StubLLM(), HashEncoder()
    )
    assert result.subjective == []
