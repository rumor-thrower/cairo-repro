import json

import pytest

from cairo_repro.metrics import compute_metrics, ndcg_at_k, recall_at_k


def test_ndcg_and_recall_match_definition_for_each_rank(oracle_dir):
    oracle = json.loads((oracle_dir / "metrics.json").read_text())
    for entry in oracle["per_rank"]:
        for k in oracle["ks"]:
            assert ndcg_at_k(entry["rank"], k) == pytest.approx(entry["ndcg"][str(k)])
            assert recall_at_k(entry["rank"], k) == pytest.approx(
                entry["recall"][str(k)]
            )


def test_averages_match_official_oracle(oracle_dir):
    oracle = json.loads((oracle_dir / "metrics.json").read_text())
    got = compute_metrics(oracle["ranks"], ks=tuple(oracle["ks"]))
    assert set(got) == set(oracle["averages"])
    for name, value in oracle["averages"].items():
        assert got[name] == pytest.approx(value)


def test_empty_ranks_give_empty_dict():
    assert compute_metrics([]) == {}


def test_rank_beyond_k_scores_zero():
    assert ndcg_at_k(6, 5) == 0.0
    assert recall_at_k(6, 5) == 0.0
