"""BPR-MF candidate generation. The official BPR-MF code is not released, so these
tests check the rules (top-k, exclusions, sampling) and that training learns a
clear block structure, not values from the paper."""

import random

import numpy as np
import pandas as pd
import pytest

from cairo_repro.rerank.bpr import (
    BPRConfig,
    BPRModel,
    _take_unobserved,
    fit_bpr,
    rerank_candidates,
)


def _model_with_scores(scores: list[float]) -> BPRModel:
    items = [f"i{j}" for j in range(len(scores))]
    item_vecs = np.array([[s] for s in scores])
    return BPRModel(["u"], items, np.array([[1.0]]), item_vecs)


def test_top_unobserved_skips_observed_and_sorts_by_score():
    model = _model_with_scores([0.9, 0.1, 0.5, 0.7])
    assert model.top_unobserved("u", {"i0"}, 3) == ["i3", "i2", "i1"]


def test_take_unobserved_k_zero_returns_empty():
    assert _take_unobserved(iter(["a", "b"]), set(), 0) == []


def test_take_unobserved_stops_consuming_once_k_items_are_kept():
    consumed = []

    def ranked():
        for item in ["a", "b", "c", "d"]:
            consumed.append(item)
            yield item

    assert _take_unobserved(ranked(), {"b"}, 2) == ["a", "c"]
    assert consumed == ["a", "b", "c"]


def test_rerank_candidates_draw_from_top_k_unobserved():
    scores = list(np.linspace(1.0, 0.0, 80))
    model = _model_with_scores(scores)
    observed = {"i70", "i71"}  # low scores, so they are outside the top 50 anyway
    observed.add("i79")  # the target, unobserved by score rank but observed
    rng = random.Random(0)
    cands = rerank_candidates(model, "u", observed, "i79", rng)
    assert cands is not None and len(cands) == 20
    assert len(set(cands)) == 20
    assert "i79" in cands
    top50 = set(model.top_unobserved("u", observed, 50))
    assert all(c in top50 for c in cands if c != "i79")
    assert not (set(cands) & (observed - {"i79"}))


def test_rerank_candidates_are_deterministic_for_a_seed():
    model = _model_with_scores(list(np.linspace(1.0, 0.0, 60)))
    observed = {"i59"}
    first = rerank_candidates(model, "u", observed, "i59", random.Random(7))
    again = rerank_candidates(model, "u", observed, "i59", random.Random(7))
    assert first == again


def test_rerank_candidates_return_none_when_pool_is_too_small():
    model = _model_with_scores([0.3, 0.2, 0.1])
    assert rerank_candidates(model, "u", {"i0"}, "i0", random.Random(0)) is None


def test_target_must_be_observed():
    model = _model_with_scores([0.3, 0.2, 0.1])
    with pytest.raises(ValueError):
        rerank_candidates(model, "u", set(), "i0", random.Random(0))


def test_fit_bpr_puts_the_unseen_item_of_a_block_first():
    # Block A is i0..i3 and block B is i4..i7. User "c" shares i0 and i1 with
    # user "a" and also has i3, so i3 should rank above i7 for "a". Item i7 is
    # only ever a negative, so it has no signal to rank it up.
    items = [f"i{j}" for j in range(8)]
    rows = [("a", f"i{j}") for j in (0, 1, 2)]
    rows += [("c", "i0"), ("c", "i1"), ("c", "i3")]
    rows += [("b", f"i{j}") for j in (4, 5, 6)]
    pairs = pd.DataFrame(rows, columns=["user_id", "parent_asin"])
    config = BPRConfig(dim=8, lr=0.05, reg=0.0, epochs=200, batch_size=16)
    model = fit_bpr(pairs, items, config, seed=0)
    assert model.top_unobserved("a", {"i0", "i1", "i2"}, 1) == ["i3"]


def test_fit_bpr_rejects_a_user_with_every_item():
    pairs = pd.DataFrame([("a", "i0"), ("a", "i1")], columns=["user_id", "parent_asin"])
    with pytest.raises(ValueError):
        fit_bpr(pairs, ["i0", "i1"], BPRConfig(epochs=1))
