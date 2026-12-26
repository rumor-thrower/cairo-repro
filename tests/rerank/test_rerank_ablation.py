import json
import random

import pytest

from cairo_repro.rerank.rerank import (
    Objectives,
    PromptOptions,
    RerankInputs,
    RerankSample,
    Subjective,
    build_rerank_prompt,
)


@pytest.fixture(scope="module")
def oracle(oracle_dir):
    return json.loads((oracle_dir / "ablation.json").read_text())


def _inputs(oracle):
    rows = {
        r["parent_asin"]: {k: v for k, v in r.items() if k != "parent_asin"}
        for r in oracle["objective_rows"]
    }
    columns = [k for k in oracle["objective_rows"][0] if k != "parent_asin"]
    subjectives = [
        Subjective(
            trait_id=r["ID"],
            parent_asin=r["parent_asin"],
            name=r["name"],
            description=r["description"],
            embedding=r["embedding"],
            related_features=tuple(r["related_feature"]),
        )
        for r in oracle["subjective_rows"]
    ]
    meta = {
        r["parent_asin"]: {k: v for k, v in r.items() if k != "parent_asin"}
        for r in oracle["meta_rows"]
    }
    return RerankInputs(
        subjectives=subjectives,
        objectives=Objectives(columns=columns, rows=rows),
        masks=oracle["masks"],
        user_embeddings=oracle["users"],
        item_meta=meta,
    )


@pytest.mark.parametrize(
    "name",
    [
        "selection_objforsub",
        "random_random",
        "all_all",
        "raw_selection",
        "random_selection",
    ],
)
def test_prompt_matches_official_under_ablation(oracle, name):
    cfg = next(c for c in oracle["configs"] if c["name"] == name)
    options = PromptOptions(
        objective=cfg["objective"],
        subjective=cfg["subjective"],
        obj_for_sub=cfg["obj_for_sub"],
        raw_meta=oracle["raw_meta"],
    )
    sample = RerankSample(**oracle["sample"])
    prompt, titles = build_rerank_prompt(
        sample,
        _inputs(oracle),
        oracle["template"],
        user_profile_text=oracle["user_profile_text"],
        options=options,
        rng=random.Random(cfg["seed"]),
    )
    assert prompt == cfg["prompt"]
    assert titles == cfg["titles"]


def test_random_ablation_needs_rng(oracle):
    sample = RerankSample(**oracle["sample"])
    with pytest.raises(ValueError, match="random.Random"):
        build_rerank_prompt(
            sample,
            _inputs(oracle),
            oracle["template"],
            options=PromptOptions(objective="random"),
        )


@pytest.mark.parametrize("kwargs", [{"objective": "bogus"}, {"subjective": "raw"}])
def test_unknown_modes_are_rejected(kwargs):
    with pytest.raises(ValueError):
        PromptOptions(**kwargs)
