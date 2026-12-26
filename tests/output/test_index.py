"""Offline index: write, load, and check that the loaded model gives the same masks."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from cairo_repro.model.adafs import AdaFSHard
from cairo_repro.model.selection import select_objectives
from cairo_repro.output.index import load_index, write_index
from cairo_repro.rerank.rerank import Objectives, RerankInputs, RerankSample

NUMERIC = ["average_rating", "price"]
ORDER = ["user_id", "parent_asin", *NUMERIC]
VECTORS = ["user_profile", "Genre", "store"]
DIM = 6
USERS = ["u0", "u1", "u2"]
ITEMS = ["a0", "a1", "a2", "a3"]


def _vec(rng, n):
    return [rng.standard_normal(DIM).astype(np.float32) for _ in range(n)]


@pytest.fixture()
def built(tmp_path):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    items = pd.DataFrame({"parent_asin": ITEMS})
    items["average_rating"] = [0, 1, 2, 3]
    items["price"] = [4, 3, 2, 1]
    items["Genre"] = pd.Series(_vec(rng, len(ITEMS)), dtype=object)
    items["store"] = pd.Series(_vec(rng, len(ITEMS)), dtype=object)
    users = pd.DataFrame(
        {"user_id": USERS, "embedding": [v.tolist() for v in _vec(rng, len(USERS))]}
    )
    model = AdaFSHard(
        num_vec=len(VECTORS),
        vector_input_dim=DIM,
        embed_dim=4,
        mlp_dims=[8, 4],
        k=2,
        dropout=0.0,
        controller=True,
        categorical_field_dims=[len(USERS), len(ITEMS), 5, 5],
    ).eval()
    traits = [
        {
            "parent_asin": "a1",
            "ID": "t1",
            "name": "Cozy",
            "description": "warm",
            "embedding": rng.standard_normal(DIM).tolist(),
        }
    ]
    inputs = RerankInputs(
        subjectives=[],
        objectives=Objectives(
            columns=["Genre"], rows={a: {"parent_asin": a, "Genre": a} for a in ITEMS}
        ),
        masks={},
        user_embeddings={u: users["embedding"][i] for i, u in enumerate(USERS)},
        item_meta={a: {"title": f"title {a}"} for a in ITEMS},
    )
    samples = [RerankSample("u0", ["a0"], ["a1", "a2", "a3"])]
    folder = write_index(
        tmp_path / "index",
        model=model,
        model_args={
            "num_vec": len(VECTORS),
            "vector_input_dim": DIM,
            "embed_dim": 4,
            "mlp_dims": [8, 4],
            "k": 2,
            "dropout": 0.0,
            "controller": True,
            "categorical_field_dims": [len(USERS), len(ITEMS), 5, 5],
        },
        items=items,
        user_profiles=users,
        numeric_names=NUMERIC,
        categorical_order=ORDER,
        vector_names=VECTORS,
        objectives=[{"parent_asin": a, "Genre": a} for a in ITEMS],
        subjectives=traits,
        inputs=inputs,
        samples=samples,
        gold={"u0": "a1"},
        profiles={"u0": "likes cozy games"},
        rerank_rows=[{"user_id": "u0", "status": "ok", "ranking": ["a1"]}],
        run_info={"run_id": "test"},
    )
    return folder, model, items, users


def test_loaded_model_gives_the_same_masks(built):
    folder, model, items, users = built
    loaded = load_index(folder)
    pairs = [("u0", a) for a in ITEMS] + [("u1", "a2")]
    args = (
        [u for u, _ in pairs],
        [a for _, a in pairs],
        items,
        users,
        ORDER,
        VECTORS,
        VECTORS[1:],
        NUMERIC,
    )
    want = select_objectives(model, *args)
    got = select_objectives(
        loaded.model,
        *[
            [u for u, _ in pairs],
            [a for _, a in pairs],
            loaded.items,
            loaded.user_profiles,
            loaded.categorical_order,
            loaded.vector_names,
            loaded.item_vector_names,
            loaded.numeric_names,
        ],
    )
    assert got == want


def test_loaded_tables_and_rows_match(built):
    folder, _, items, users = built
    loaded = load_index(folder)
    assert list(loaded.items["parent_asin"]) == ITEMS
    np.testing.assert_array_equal(loaded.items["price"].to_numpy(), items["price"])
    for name in ("Genre", "store"):
        np.testing.assert_allclose(
            np.stack(loaded.items[name].to_list()), np.stack(items[name].to_list())
        )
    assert list(loaded.user_profiles["user_id"]) == USERS
    assert loaded.samples["u0"].candidates == ["a1", "a2", "a3"]
    assert loaded.gold == {"u0": "a1"}
    assert loaded.inputs.item_meta["a2"]["title"] == "title a2"
    assert loaded.manifest["counts"] == {
        "items": 4,
        "users": 3,
        "traits": 1,
        "samples": 1,
    }


def test_trait_embeddings_are_loaded(built):
    folder, _, _, _ = built
    loaded = load_index(folder)
    assert [t.parent_asin for t in loaded.inputs.subjectives] == ["a1"]
    assert len(loaded.inputs.subjectives[0].embedding) == DIM


def test_unknown_format_is_rejected(built):
    folder, _, _, _ = built
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["format"] = 99
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="index format"):
        load_index(folder)


def test_profiles_and_recorded_rerank_rows_are_loaded(built):
    folder, _, _, _ = built
    loaded = load_index(folder)
    assert loaded.profiles == {"u0": "likes cozy games"}
    assert loaded.rerank_rows["u0"]["ranking"] == ["a1"]
