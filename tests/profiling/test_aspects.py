import json

import pytest

from cairo_repro.profiling.aspects import collect_aspects, restore_keys, review_prompt


@pytest.fixture(scope="module")
def oracle(oracle_dir):
    return json.loads((oracle_dir / "aspects.json").read_text())


def _rows(oracle):
    return [(r["title"], r["text"]) for r in oracle["reviews"]]


def test_prompts_match_official_oracle(oracle):
    prompts = [
        review_prompt(oracle["template"], oracle["dataset_domain"], t, x)
        for t, x in _rows(oracle)
    ]
    expected = [p for call in oracle["prompts_by_call"] for p in call]
    assert prompts == expected


def test_collect_matches_official_including_short_answer(oracle):
    prompts = [
        review_prompt(oracle["template"], oracle["dataset_domain"], t, x)
        for t, x in _rows(oracle)
    ]
    # Replays the oracle's responses: the second call returns one answer too few.
    replies = iter(
        [
            [f'{{"call": {n}, "i": {i}}}' for i in range(len(call))][:-1]
            if n == 2
            else [f'{{"call": {n}, "i": {i}}}' for i in range(len(call))]
            for n, call in enumerate(oracle["prompts_by_call"], start=1)
        ]
    )
    got = collect_aspects(
        list(range(len(prompts))),
        prompts,
        lambda chunk, _metas: next(replies),
        oracle["chunk_size"],
    )
    assert sorted(got.items()) == sorted((k, v) for k, v in oracle["answers"])


def test_short_answer_drops_the_review_without_error():
    got = collect_aspects(
        [0, 1, 2], ["a", "b", "c"], lambda chunk, _metas: ["x"][: len(chunk)], 2
    )
    assert got == {0: "x", 2: "x"}


def test_restore_keys_matches_official(oracle):
    saved = {str(k): v for k, v in oracle["restored"]}
    assert sorted(restore_keys(saved).items()) == sorted(
        (k, v) for k, v in oracle["restored"]
    )


def test_review_prompt_escapes_non_ascii():
    prompt = review_prompt("{review}", "Video Games", "Café", "x")
    assert prompt == '{"title": "Caf\\u00e9", "text": "x"}'


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        collect_aspects([0], ["a", "b"], lambda c, _m: c, 2)
