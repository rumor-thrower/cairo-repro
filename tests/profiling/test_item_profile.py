"""Item subjective profiles against the official call (oracle/data/item_profiles.json).

The oracle holds the prompts the official `generate_subjective_profiles` sent and
the profiles it returned. The replay checks the prompts in order, so the port
must build the same summaries and aspect joins, not only the same profiles.
"""

import json

import numpy as np
import pandas as pd
import pytest

from cairo_repro.pipeline import PipelineConfig, Templates, profile_items
from cairo_repro.profiling.extraction import subjective_rows
from cairo_repro.profiling.item_profile import (
    build_item_prompts,
    item_summary,
    parse_item_profiles,
)
from cairo_repro.testing.stubs import HashEncoder


@pytest.fixture(scope="module")
def oracle(load_oracle):
    return load_oracle("item_profiles.json")


def _aspects(oracle):
    return {int(i): a for i, a in oracle["review_aspects"]}


def test_prompts_match_official_call(oracle):
    asins, prompts = build_item_prompts(
        oracle["template"],
        oracle["dataset_domain"],
        oracle["review_asins"],
        _aspects(oracle),
        oracle["objective_rows"],
    )
    assert prompts == oracle["calls"][0]["prompts"]
    assert asins == [p["parent_asin"] for p in oracle["profiles"]]


def test_profiles_match_official_call(oracle):
    answers = oracle["calls"][0]["answers"]
    asins = [p["parent_asin"] for p in oracle["profiles"]]
    got = [
        {"parent_asin": a, "profiles": parse_item_profiles(t, a)}
        for a, t in zip(asins, answers, strict=True)
    ]
    assert got == oracle["profiles"]


def test_summary_drops_parent_asin(oracle):
    row = oracle["objective_rows"][0]
    summary = json.loads(item_summary(row))
    assert "parent_asin" not in summary
    assert summary["title"] == row["title"]


def test_item_without_objective_row_is_skipped_with_warning(oracle):
    rows = [r for r in oracle["objective_rows"] if r["parent_asin"] != "A1"]
    with pytest.warns(UserWarning, match="A1"):
        asins, _ = build_item_prompts(
            oracle["template"],
            oracle["dataset_domain"],
            oracle["review_asins"],
            _aspects(oracle),
            rows,
        )
    assert "A1" not in asins


@pytest.mark.parametrize(
    "bad",
    [None, "not json", '["profiles"]', '{"other": []}', '{"profiles": {}}'],
)
def test_invalid_answer_raises_naming_the_item(bad):
    with pytest.raises(ValueError, match="A1"):
        parse_item_profiles(bad, "A1")


class ProfileLLM:
    """Valid JSON profiles, one per prompt, so the whole path runs."""

    def __init__(self):
        self.calls = 0

    def complete(self, prompts, metas=None):
        self.calls += 1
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


def test_profile_items_returns_rows_with_embeddings(oracle):
    templates = Templates(
        extraction="E",
        aspect="A",
        user_profile="U",
        subjective=oracle["template"],
    )
    config = PipelineConfig(
        dataset_domain=oracle["dataset_domain"],
        templates=templates,
        keys=("Brand",),
        chunk_size=8000,
    )
    reviews = pd.DataFrame({"parent_asin": oracle["review_asins"]})
    llm = ProfileLLM()
    rows = profile_items(
        reviews,
        oracle["objective_rows"],
        config,
        llm,
        HashEncoder(),
        aspects=_aspects(oracle),
    )
    assert llm.calls == 1
    assert [r["parent_asin"] for r in rows] == ["A1", "B2", "C3"]
    assert all(r["ID"] == "P1" for r in rows)
    assert all(len(r["embedding"]) == 8 for r in rows)


def test_profile_items_needs_the_subjective_template(oracle):
    config = PipelineConfig(
        dataset_domain="D",
        templates=Templates(extraction="E", aspect="A", user_profile="U"),
        keys=("Brand",),
    )
    with pytest.raises(ValueError, match="subjective"):
        profile_items(
            pd.DataFrame({"parent_asin": ["A1"]}),
            [],
            config,
            ProfileLLM(),
            HashEncoder(),
            aspects={0: "x"},
        )


def test_subjective_rows_shape_matches_official_names():
    rows = subjective_rows(
        [
            {
                "parent_asin": "A",
                "profiles": [
                    {
                        "ID": "P1",
                        "Name": "n",
                        "Description": "d",
                        "Evidence_Rationale": "e",
                    }
                ],
            }
        ],
        lambda ts: np.zeros((len(ts), 2)).tolist(),
    )
    assert set(rows[0]) == {
        "parent_asin",
        "ID",
        "name",
        "description",
        "evidence_rationale",
        "embedding",
    }
