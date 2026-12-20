import json

import pytest

from cairo_repro.subjective import rank_traits

TRAITS = [
    ("t1", [0.1, 0.9, 0.0]),
    ("t2", [0.9, 0.1, 0.2]),
    ("t3", [0.3, 0.3, 0.3]),
]
USER = [1.0, 0.5, 0.0]


def test_dot_order_matches_official_oracle(oracle_dir):
    expected = json.loads((oracle_dir / "rank_subjectives.json").read_text())
    assert rank_traits(USER, TRAITS, "dot") == expected["dot"]


def test_cosine_order_matches_official_oracle(oracle_dir):
    expected = json.loads((oracle_dir / "rank_subjectives.json").read_text())
    assert rank_traits(USER, TRAITS, "cosine") == expected["cosine"]


def test_default_measure_is_dot():
    assert rank_traits(USER, TRAITS) == rank_traits(USER, TRAITS, "dot")


def test_ties_keep_input_order():
    traits = [("a", [1.0, 0.0]), ("b", [1.0, 0.0])]
    assert rank_traits([1.0, 0.0], traits) == ["a", "b"]


def test_unknown_measure_raises():
    with pytest.raises(ValueError):
        rank_traits(USER, TRAITS, "euclid")
