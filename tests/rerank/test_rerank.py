import json

import pytest

from cairo_repro.rerank.rerank import (
    Objectives,
    RerankInputs,
    RerankSample,
    Subjective,
    build_rerank_prompt,
    gt_rank,
    parse_ranking,
    subjectives_from_rows,
)


@pytest.fixture(scope="module")
def oracle(oracle_dir):
    return json.loads((oracle_dir / "rerank.json").read_text())


def _inputs():
    objectives = Objectives(
        columns=["Brand", "Color"],
        rows={
            "A1": {"Brand": "Acme", "Color": "red"},
            "A2": {"Brand": "Bolt", "Color": "blue"},
            "A3": {"Brand": "Acme", "Color": "green"},
            "C1": {"Brand": "Zed", "Color": "black"},
            "C2": {"Brand": "Zed", "Color": "white"},
            "C3": {"Brand": "Bolt", "Color": None},
        },
    )
    subjectives = [
        Subjective("s1", "A1", "fun", "playful", [1.0, 0.0]),
        Subjective("s2", "A1", "calm", "quiet", [0.0, 1.0]),
        Subjective("s3", "C1", "bold", "loud", [0.6, 0.6]),
    ]
    item_meta = {
        "A1": {
            "title": "Alpha",
            "price": 10.5,
            "average_rating": 4.0,
            "rating_number": 120,
        },
        "A2": {
            "title": "Beta",
            "price": 20.0,
            "average_rating": 3.5,
            "rating_number": 7,
        },
        "A3": {
            "title": "Gamma",
            "price": 5.25,
            "average_rating": 4.5,
            "rating_number": 99,
        },
        "C1": {
            "title": "Cee One",
            "price": 9.0,
            "average_rating": 4.0,
            "rating_number": 10,
        },
        "C2": {
            "title": "Cee Two",
            "price": 8.0,
            "average_rating": 3.0,
            "rating_number": 11,
        },
        "C3": {
            "title": "Cee Three",
            "price": 7.0,
            "average_rating": 2.5,
            "rating_number": 12,
        },
    }
    masks = {
        "U1": {
            "A1": ["Brand"],
            "A2": ["Brand", "Color", "price"],
            "C1": ["Color"],
            "C2": [],
            "C3": ["Color", "Brand"],
        }
    }
    return RerankInputs(
        subjectives=subjectives,
        objectives=objectives,
        masks=masks,
        user_embeddings={"U1": [0.9, 0.2]},
        item_meta=item_meta,
    )


def test_prompt_matches_official_oracle(oracle):
    sample = RerankSample("U1", ["A1", "A2", "A3"], ["C1", "C2", "C3"])
    template = oracle["template"]
    prompt, titles = build_rerank_prompt(
        sample, _inputs(), template, user_profile_text=oracle["user_profile_text"]
    )
    assert prompt == oracle["prompt"]
    assert titles == oracle["asin_to_title"]


def test_missing_user_gives_no_trait_text():
    inputs = _inputs()
    sample = RerankSample("U404", ["A1"], ["C1"])
    prompt, _ = build_rerank_prompt(
        sample, inputs, "{history}|{candidates}|{asin_list}"
    )
    assert '"Feature that can appeal to the user": "N/A"' in prompt


def test_history_is_truncated_to_max_length():
    inputs = _inputs()
    inputs.max_history_len = 1
    sample = RerankSample("U1", ["A1", "A2", "A3"], ["C1"])
    prompt, _ = build_rerank_prompt(sample, inputs, "{history}")
    assert '"A1"' not in prompt and '"A2"' not in prompt and '"A3"' in prompt


def test_candidate_list_is_json_like():
    sample = RerankSample("U1", [], ["C1", "C2"])
    prompt, _ = build_rerank_prompt(sample, _inputs(), "{asin_list}")
    assert prompt == '["C1",\n"C2"]'


def test_parse_matches_official_oracle(oracle):
    candidates = ["C1", "C2", "C3"]
    for case in oracle["parse_cases"]:
        assert parse_ranking(case["raw"], candidates) == case["ranked"]


def test_parse_drops_unknown_and_duplicate_asins():
    raw = '{"ranking": [{"asin": "C1"}, {"asin": "C1"}, {"asin": "X"}]}'
    assert parse_ranking(raw, ["C1", "C2"]) == ["C1"]


def test_parse_non_object_json_returns_empty():
    assert parse_ranking("null", ["C1"]) == []
    assert parse_ranking('{"ranking": "C1"}', ["C1"]) == []


def test_gt_rank_matches_official_oracle(oracle):
    for case in oracle["gt_rank_cases"]:
        assert gt_rank(case["ranked"], case["gt"], case["n"]) == case["rank"]


def test_parse_strips_code_fences():
    raw = '```json\n{"ranking": [{"asin": "C2"}, "C1"]}\n```'
    assert parse_ranking(raw, ["C1", "C2"]) == ["C2", "C1"]


def test_parse_none_returns_empty():
    assert parse_ranking(None, ["C1"]) == []


def _trait_rows():
    # The shape of `subjective_rows`. The model-given IDs repeat across items.
    return [
        {"parent_asin": "C1", "ID": "T1", "name": "fun", "description": "playful",
         "evidence_rationale": "r", "embedding": [1, 0]},
        {"parent_asin": "C1", "ID": "T2", "name": "calm", "description": "quiet",
         "evidence_rationale": "r", "embedding": [0, 1]},
        {"parent_asin": "C2", "ID": "T1", "name": None, "description": None,
         "evidence_rationale": None, "embedding": [0.5, 0.5]},
    ]  # fmt: skip


def test_subjectives_from_rows_keeps_item_name_description_embedding():
    traits = subjectives_from_rows(_trait_rows())
    assert [t.parent_asin for t in traits] == ["C1", "C1", "C2"]
    assert [t.name for t in traits] == ["fun", "calm", ""]
    assert traits[0].description == "playful"
    assert list(traits[1].embedding) == [0.0, 1.0]
    assert len({t.trait_id for t in traits}) == 3  # same ID "T1" on two items


def test_converted_traits_reach_the_prompt_by_user_similarity():
    inputs = _inputs()
    inputs.subjectives = subjectives_from_rows(_trait_rows())
    inputs.user_embeddings = {"U1": [0.1, 0.9], "U2": [0.9, 0.1]}
    sample = RerankSample("U1", ["A1"], ["C1", "C2"])
    template = "{candidates}"
    calm, _ = build_rerank_prompt(sample, inputs, template)
    fun, _ = build_rerank_prompt(RerankSample("U2", ["A1"], ["C1"]), inputs, template)
    assert "calm; quiet" in calm and "fun; playful" not in calm
    assert "fun; playful" in fun and "calm; quiet" not in fun
    assert "stub trait" not in calm + fun
