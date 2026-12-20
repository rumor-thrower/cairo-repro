"""Check text encoding and `select_objectives` against the official oracle."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from cairo_repro.adafs import AdaFSHard
from cairo_repro.selection import select_objectives
from cairo_repro.text_features import (
    encode_text_feature_list,
    null_text_embedding,
)


class OracleEncoder:
    """Same stub as `write_selection` in oracle/generate_oracle.py."""

    def encode(self, texts, **kwargs):
        vecs = [[float(len(t)), float(sum(map(ord, t)) % 97), 1.0] for t in texts]
        return {"dense_vecs": np.array(vecs, dtype=np.float32)}


@pytest.fixture(scope="module")
def sel(oracle_dir):
    return json.loads((oracle_dir / "selection.json").read_text())


def test_null_embedding_matches_official(sel):
    got = null_text_embedding(OracleEncoder())
    np.testing.assert_allclose(got, sel["text_cases"]["no_info"], rtol=0, atol=0)


@pytest.mark.parametrize("case", ["mixed", "all_none", "numbers"])
def test_text_feature_list_matches_official(sel, case):
    cases = sel["text_cases"]
    enc = OracleEncoder()
    no_info = null_text_embedding(enc)
    got = encode_text_feature_list(cases[case]["raw"], enc, no_info)
    assert len(got) == len(cases[case]["vectors"])
    for g, want in zip(got, cases[case]["vectors"]):
        np.testing.assert_allclose(g, want, rtol=0, atol=0)


def test_select_objectives_matches_official(sel, oracle_dir):
    torch.manual_seed(0)
    cat_dims = sel["categorical_dims"]
    model = AdaFSHard(
        num_vec=len(sel["vector_names"]),
        vector_input_dim=3,
        embed_dim=16,
        mlp_dims=[64, 16],
        k=2,
        dropout=0.0,
        use_weight=True,
        re_weight=True,
        controller=True,
        categorical_field_dims=cat_dims,
    )
    state = np.load(oracle_dir / "selection.npz")
    model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
    model.stage = 1

    table = pd.DataFrame(sel["encoded_rows"])
    profiles = pd.DataFrame(
        [{"user_id": u, "embedding": e} for u, e in sel["user_profiles"].items()]
    )
    pairs = sel["pairs"]
    with pytest.warns(UserWarning, match="I9"):
        got = select_objectives(
            model,
            [u for u, _ in pairs],
            [i for _, i in pairs],
            table,
            profiles,
            sel["categorical_names"],
            sel["vector_names"],
            sel["item_vector_names"],
            sel["item_categorical_names"],
        )
    assert got == sel["selected"]
