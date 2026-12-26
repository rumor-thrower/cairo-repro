"""Oracles for numeric binning, leave-two-out split, negative sampling, BGE."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


def write_categorical(out: Path, official: Path) -> None:
    """Numeric metadata binning (`convert_numeric_to_categorical`) and its encoding.

    Covers missing values, strings that fail to parse, NaN and negative inputs,
    so edge behaviour of the official code is recorded as it is.
    """
    from profiler.convert_num_cat import convert_numeric_to_categorical
    from profiler.preprocess import _encode_numeric_feature_list

    grid = [0.0, 0.5, 1.0, 2.0, 3.9, 4.5, 5.0, 9.99, 25.0, 120.5, 1200.0, 1e6]
    binned = {
        feature: [
            int(v) for v in convert_numeric_to_categorical(np.array(grid), feature)
        ]
        for feature in ("price", "average_rating", "rating_number")
    }
    raw_cases = {
        "price": [None, "9.99", 0, 1200.5, "n/a", 3.9, 1e6, "", 0.0],
        "average_rating": [None, "4.5", 0, 3.9, "bad", 5, 1.0],
        "rating_number": [None, "12", 7, 0, 100000, "x", 1],
    }
    encoded = {f: _encode_numeric_feature_list(v, f) for f, v in raw_cases.items()}
    nan_case = _encode_numeric_feature_list([float("nan"), 3.0], "price")
    try:
        convert_numeric_to_categorical(np.array([1.0]), "store")
        unsupported = "no error"
    except ValueError as exc:
        unsupported = f"ValueError: {exc}"
    oracle = {
        "grid": grid,
        "binned": binned,
        "raw_cases": raw_cases,
        "encoded": encoded,
        "nan_case": {"raw": ["nan", 3.0], "encoded": nan_case},
        "unsupported_feature": unsupported,
    }
    (out / "categorical.json").write_text(
        json.dumps(oracle, indent=2, ensure_ascii=False)
    )


def write_split(out: Path, official: Path) -> None:
    """Leave-two-out split and negative sampling (official `profiler/main.py`).

    `construct_dataset` loads BGE-M3, so the split lines are copied from it.
    `add_negative_samples` is called as it is. The official pool is built
    from a Python set, so its order depends on hash seeds. Here each pool is
    sorted, and the global `random` is seeded, so the package's sorted pool
    with `random.Random(seed)` gives the same draws.
    """
    from profiler.main import add_negative_samples

    rows = [
        (u, a, t)
        for u, a, t in [
            ("U1", "A1", 10),
            ("U1", "A2", 20),
            ("U1", "A3", 30),
            ("U1", "A4", 40),
            ("U2", "A2", 5),
            ("U2", "A5", 6),
            ("U2", "A1", 7),
            ("U3", "A3", 1),
            ("U3", "A5", 2),
            ("U4", "A4", 9),
            ("U4", "A6", 8),
            ("U4", "A1", 3),
            ("U4", "A2", 4),
            ("U4", "A3", 11),
            ("U4", "A5", 12),
        ]
    ]
    interactions = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"])

    interactions_df = interactions.sort_values(["user_id", "timestamp"])
    interactions_df["rank"] = interactions_df.groupby("user_id").cumcount(
        ascending=False
    )
    test_df = interactions_df[interactions_df["rank"] == 0].drop(
        ["rank", "timestamp"], axis=1
    )
    valid_df = interactions_df[interactions_df["rank"] == 1].drop(
        ["rank", "timestamp"], axis=1
    )
    train_df = interactions_df[interactions_df["rank"] >= 2].drop(
        ["rank", "timestamp"], axis=1
    )

    unique_items = set(interactions_df["parent_asin"].unique())
    pool = {}
    for user in interactions_df["user_id"].unique():
        user_items = set(
            interactions_df[interactions_df["user_id"] == user]["parent_asin"]
        )
        pool[user] = sorted(unique_items - user_items)

    n_neg = 2
    random.seed(123)
    train_out = add_negative_samples(train_df, pool, n_neg)
    valid_out = add_negative_samples(valid_df, pool, n_neg)
    test_out = add_negative_samples(test_df, pool, n_neg)

    user_id_to_int = {u: i for i, u in enumerate(interactions_df["user_id"].unique())}
    asin_to_int = {a: i for i, a in enumerate(interactions_df["parent_asin"].unique())}

    def records(df):
        return [
            {
                "user_id": str(r.user_id),
                "parent_asin": str(r.parent_asin),
                "label": int(r.label),
            }
            for r in df.itertuples(index=False)
        ]

    oracle = {
        "interactions": [
            {"user_id": u, "parent_asin": a, "timestamp": t} for u, a, t in rows
        ],
        "n_neg_per_pos": n_neg,
        "seed": 123,
        "pool": pool,
        "train": records(train_out),
        "valid": records(valid_out),
        "test": records(test_out),
        "user_id_to_int": user_id_to_int,
        "parent_asin_to_int": asin_to_int,
    }
    (out / "split.json").write_text(json.dumps(oracle, indent=2, ensure_ascii=False))


BGE_TEXTS = [
    "No information",
    "Wireless noise-cancelling headphones with a 30-hour battery.",
    "Stainless steel",
    "The strap broke after two weeks, but the sound is great.",
    "Board game for 2-4 players, ages 8 and up",
    "Prefers lightweight, durable materials and neutral colors.",
    "빠른 배송, 포장 상태 좋아요.",
    "12.5",
]


def write_bge_embeddings(out: Path) -> None:
    """Dense BGE-M3 vectors from the official `BGEM3FlagModel`.

    The model is built as in `profiler/main.py` (`use_fp16=True`) and called as
    in `profiler/preprocess.py` (`batch_size=24, max_length=2048`). On CPU,
    `FlagEmbedding` turns fp16 off by itself, so the vectors are fp32; the
    effective setting is stored as `use_fp16_effective`.
    """
    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, devices="cpu")
    dense = model.encode(BGE_TEXTS, batch_size=24, max_length=2048)["dense_vecs"]
    np.savez(
        out / "bge_dense.npz",
        texts=np.array(BGE_TEXTS),
        dense_vecs=np.asarray(dense, dtype=np.float32),
        use_fp16_requested=np.array(True),
        use_fp16_effective=np.array(bool(model.use_fp16)),
    )
