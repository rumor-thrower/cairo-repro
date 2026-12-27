"""Check the split and negative sampling against the official oracle."""

import json
import random

import pandas as pd

from cairo_repro.data.dataset import (
    id_maps,
    make_negative_sampler,
    negative_pool,
    split_interactions,
)


def _load(oracle_dir):
    return json.loads((oracle_dir / "split.json").read_text())


def _interactions(oracle):
    return pd.DataFrame(oracle["interactions"])


def test_split_positives_match_official(oracle_dir):
    oracle = _load(oracle_dir)
    train, valid, test = split_interactions(_interactions(oracle))
    for name, frame in [("train", train), ("valid", valid), ("test", test)]:
        want = [
            (r["user_id"], r["parent_asin"]) for r in oracle[name] if r["label"] == 1
        ]
        got = list(zip(frame["user_id"], frame["parent_asin"]))
        assert got == want, name


def test_negative_pool_matches_official_sets(oracle_dir):
    oracle = _load(oracle_dir)
    pool = negative_pool(_interactions(oracle))
    assert {u: sorted(v) for u, v in pool.items()} == oracle["pool"]


def test_negative_samples_match_official_draws(oracle_dir):
    """Sorted pool, one RNG shared across train, valid and test, as officially."""
    oracle = _load(oracle_dir)
    interactions = _interactions(oracle)
    train, valid, test = split_interactions(interactions)
    pool = negative_pool(interactions)
    rng = random.Random(oracle["seed"])
    sample = make_negative_sampler(pool, oracle["n_neg_per_pos"], rng)
    for name, frame in [("train", train), ("valid", valid), ("test", test)]:
        out = sample(frame)
        got = [
            {"user_id": r.user_id, "parent_asin": r.parent_asin, "label": int(r.label)}
            for r in out.itertuples(index=False)
        ]
        assert got == oracle[name], name


def test_id_maps_match_official(oracle_dir):
    oracle = _load(oracle_dir)
    users, asins = id_maps(_interactions(oracle))
    assert users == oracle["user_id_to_int"]
    assert asins == oracle["parent_asin_to_int"]
