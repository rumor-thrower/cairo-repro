"""Check the artifact files of a synthetic run. Reuses the pipeline test data."""

import json

from cairo_repro.output.artifacts import write_artifacts
from cairo_repro.pipeline import run_profiler
from cairo_repro.testing.stubs import HashEncoder, StubLLM
from tests.pipeline.test_pipeline import _config, _synthetic


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_artifacts_cover_every_item_review_and_user(tmp_path):
    interactions, meta, reviews = _synthetic()
    result = run_profiler(
        interactions, meta, reviews, _config(), StubLLM(), HashEncoder()
    )
    folder = write_artifacts(result, reviews, tmp_path)

    objectives = _lines(folder / "objectives.jsonl")
    assert {o["parent_asin"] for o in objectives} == {m["parent_asin"] for m in meta}

    aspects = _lines(folder / "aspects.jsonl")
    assert [a["review_index"] for a in aspects] == list(range(len(reviews)))
    assert all(
        a["user_id"] == reviews["user_id"].iloc[a["review_index"]] for a in aspects
    )

    profiles = _lines(folder / "profiles.jsonl")
    users = {p["user_id"] for p in profiles}
    assert users == set(reviews["user_id"])
    assert set(json.loads((folder / "selected.json").read_text())) <= users

    history = json.loads((folder / "history.json").read_text())
    assert history == result.history


def test_subjective_traits_are_written_without_embeddings(tmp_path):
    from tests.pipeline.test_pipeline import SUBJECTIVE_TEMPLATES, _JsonProfiles

    interactions, meta, reviews = _synthetic()
    result = run_profiler(
        interactions,
        meta,
        reviews,
        _config(templates=SUBJECTIVE_TEMPLATES),
        StubLLM(),
        HashEncoder(),
        subjective_llm=_JsonProfiles(),
    )
    folder = write_artifacts(result, reviews, tmp_path)
    rows = _lines(folder / "subjective.jsonl")
    assert len(rows) == len(result.subjective) > 0
    assert all("embedding" not in r and r["name"] for r in rows)


def test_embeddings_are_not_written(tmp_path):
    interactions, meta, reviews = _synthetic()
    result = run_profiler(
        interactions, meta, reviews, _config(), StubLLM(), HashEncoder()
    )
    folder = write_artifacts(result, reviews, tmp_path)
    for path in folder.iterdir():
        assert "embedding" not in path.read_text()
