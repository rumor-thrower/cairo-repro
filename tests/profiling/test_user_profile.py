import pytest

from cairo_repro.profiling.aspects import restore_keys
from cairo_repro.profiling.user_profile import (
    collect_profiles,
    group_extractions,
    profile_rows,
    user_profile_prompt,
)


@pytest.fixture(scope="module")
def oracle(load_oracle):
    return load_oracle("user_profiles.json")


def _grouped(oracle):
    aspects = restore_keys(dict(oracle["aspects"]))
    return group_extractions([tuple(r) for r in oracle["rows"]], aspects)


def _prompts(oracle):
    grouped = _grouped(oracle)
    return [
        user_profile_prompt(oracle["template"], oracle["dataset_domain"], grouped[u])
        for u in grouped
    ]


def test_grouping_is_file_order_within_sorted_users(oracle):
    grouped = _grouped(oracle)
    assert list(grouped) == ["U1", "U2", "U3"]
    assert (
        grouped["U1"]
        == '{"category_preference": "puzzles"};{"category_preference": "fantasy"}'
    )


def test_prompts_match_official_oracle(oracle):
    assert _prompts(oracle) == [p for call in oracle["prompts_by_call"] for p in call]


def test_collect_and_rows_match_official(oracle, encode):
    # Replay the official answers in order (one per prompt).
    replies = iter(r["user_profile"] for r in oracle["records"])
    texts = collect_profiles(
        _prompts(oracle),
        lambda chunk, _metas: [next(replies) for _ in chunk],
        oracle["chunk_size"],
    )
    rows = profile_rows(list(_grouped(oracle)), texts, encode)
    assert rows == oracle["records"]


def test_missing_aspect_raises():
    with pytest.raises(ValueError):
        group_extractions([(0, "U1"), (4, "U1")], {0: "x"})


def test_wrong_answer_count_raises():
    with pytest.raises(ValueError):
        collect_profiles(["a", "b"], lambda chunk, _metas: ["only one"], 2)


def test_official_raises_on_missing_aspect_and_port_raises_too(oracle):
    # Official: TypeError from pandas 3 astype(str) on NaN. Port: ValueError.
    assert oracle["missing_aspect_outcome"].startswith("TypeError")
    with pytest.raises(ValueError):
        group_extractions([(4, "U3")], {})
