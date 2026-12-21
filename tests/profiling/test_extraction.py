import json

import pytest

from cairo_repro.profiling.extraction import (
    objective_table,
    parse_key_values,
    render_key_prompt,
    strip_code_fences,
    subjective_rows,
)


@pytest.fixture(scope="module")
def oracle(load_oracle):
    return load_oracle("extraction.json")


def _norm(rows):
    """NaN in the official records is stored as None in the oracle; compare as is."""
    return json.loads(json.dumps(rows))


@pytest.mark.parametrize(
    "text,expected",
    [
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ("```\n[1]\n```", "[1]"),
        ("  {}  ", "{}"),
        ("```json\n{}", "{}"),
    ],
)
def test_strip_code_fences(text, expected):
    assert strip_code_fences(text) == expected


def test_prompt_matches_official_oracle(oracle):
    prompt = render_key_prompt(
        oracle["key_template"],
        "Video Games",
        oracle["descriptions"][0],
        oracle["features"],
    )
    assert prompt == oracle["prompts"][0]


def test_parse_valid_response_matches_official(oracle):
    got = parse_key_values(oracle["canned_responses"][0], oracle["item_ids"][0])
    assert got == oracle["extracted"][0]


@pytest.mark.parametrize("bad", [None, "not json"])
def test_invalid_response_is_skipped(bad):
    assert parse_key_values(bad, "A9") is None


def test_objective_table_matches_official(oracle):
    got = objective_table(oracle["extracted"], oracle["meta_rows"])
    assert _norm(got) == _norm(oracle["objective_records"])


def test_numeric_meta_coercion():
    ext = [{"parent_asin": {"feature_value": "X"}}]
    meta = [
        {
            "parent_asin": "X",
            "title": "t",
            "main_category": None,
            "average_rating": "n/a",
            "rating_number": "7",
            "price": "2.50",
            "store": None,
        }
    ]
    row = objective_table(ext, meta)[0]
    assert row["average_rating"] is None
    assert row["rating_number"] == 7
    assert row["price"] == pytest.approx(2.5)


def test_subjective_rows_match_official(oracle, encode):
    got = subjective_rows(oracle["subjective_profiles"], encode)
    assert _norm(got) == _norm(oracle["subjective_records"])


def test_fenced_response_parses_like_plain(oracle):
    fenced = "```json\n" + oracle["canned_responses"][0] + "\n```"
    got = parse_key_values(fenced, oracle["item_ids"][0])
    assert got == oracle["extracted"][0]
