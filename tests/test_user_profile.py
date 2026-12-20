import json

import pytest

from cairo_repro.user_profile import (
    collect_profiles,
    group_extractions,
    profile_rows,
    user_profile_prompt,
)


@pytest.fixture(scope="module")
def oracle(oracle_dir):
    return json.loads((oracle_dir / "user_profiles.json").read_text())


def _aspects(oracle):
    return {int(k): v for k, v in oracle["aspects"]}


def _grouped(oracle):
    return group_extractions([tuple(r) for r in oracle["rows"]], _aspects(oracle))


def _encode(texts):
    return [[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts]


def test_grouping_is_file_order_within_sorted_users(oracle):
    grouped = _grouped(oracle)
    assert list(grouped) == ["U1", "U2", "U3"]
    assert (
        grouped["U1"]
        == '{"category_preference": "puzzles"};{"category_preference": "fantasy"}'
    )


def test_prompts_match_official_oracle(oracle):
    grouped = _grouped(oracle)
    prompts = [
        user_profile_prompt(oracle["template"], oracle["dataset_domain"], grouped[u])
        for u in grouped
    ]
    assert prompts == [p for call in oracle["prompts_by_call"] for p in call]


def test_collect_and_rows_match_official(oracle):
    grouped = _grouped(oracle)
    prompts = [
        user_profile_prompt(oracle["template"], oracle["dataset_domain"], grouped[u])
        for u in grouped
    ]
    # Replay the official answers in order (one per prompt).
    replies = iter(r["user_profile"] for r in oracle["records"])
    texts = collect_profiles(
        prompts,
        lambda chunk: [next(replies) for _ in chunk],
        oracle["chunk_size"],
    )
    rows = profile_rows(list(grouped), texts, _encode)
    assert rows == oracle["records"]


def test_missing_aspect_raises():
    with pytest.raises(ValueError):
        group_extractions([(0, "U1"), (4, "U1")], {0: "x"})


def test_wrong_answer_count_raises():
    with pytest.raises(ValueError):
        collect_profiles(["a", "b"], lambda chunk: ["only one"], 2)


def test_official_raises_on_missing_aspect_and_port_raises_too(oracle):
    # Official: TypeError from pandas 3 astype(str) on NaN. Port: ValueError.
    assert oracle["missing_aspect_outcome"].startswith("TypeError")
    with pytest.raises(ValueError):
        group_extractions([(4, "U3")], {})
