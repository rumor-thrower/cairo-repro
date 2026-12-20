import json
import math

import numpy as np
import pytest
import torch

from cairo_repro.adafs import AdaFSHard
from cairo_repro.evaluation import evaluate, log_loss, roc_auc
from cairo_repro.train import make_batches


@pytest.fixture(scope="module")
def oracle(oracle_dir):
    return json.loads((oracle_dir / "evaluation.json").read_text())


@pytest.mark.parametrize("case", range(4))
def test_metrics_match_sklearn(oracle, case):
    c = oracle["metric_cases"][case]
    assert roc_auc(c["y"], c["p"]) == pytest.approx(c["auc"])
    assert log_loss(c["y"], c["p"]) == pytest.approx(c["logloss"])


def test_clipping_matches_sklearn_on_exact_zero_and_one(oracle):
    c = oracle["metric_cases"][2]  # contains p = 0.0 with y = 1 and p = 1.0 with y = 0
    assert log_loss(c["y"], c["p"]) == pytest.approx(c["logloss"])


def test_single_class_auc_is_nan(oracle):
    assert math.isnan(roc_auc([1, 1, 1], [0.1, 0.2, 0.3]))
    assert math.isnan(oracle["single_class_auc"])


def test_ties_are_averaged():
    # Two positives and two negatives, all scores tied: AUC = 0.5.
    assert roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_full_evaluation_matches_official_test(oracle, oracle_dir):
    data = np.load(oracle_dir / "evaluation.npz")
    model = AdaFSHard(
        num_vec=6,
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        k=4,
        dropout=0.0,
        categorical_field_dims=[5, 4],
    )
    state = {
        k[len("state/") :]: torch.from_numpy(np.array(data[k]))
        for k in data.files
        if k.startswith("state/")
    }
    model.load_state_dict(state, strict=True)
    model.stage = 1
    batches = make_batches(
        torch.from_numpy(data["vec"]),
        torch.from_numpy(data["y"]),
        oracle["official_test"]["batch_size"],
        cat=torch.from_numpy(data["cat"]),
    )
    result = evaluate(model, batches)
    assert result.auc == pytest.approx(oracle["official_test"]["auc"], abs=1e-9)
    assert result.logloss == pytest.approx(oracle["official_test"]["logloss"], abs=1e-6)
    np.testing.assert_allclose(result.masks.numpy(), data["masks"], atol=1e-6)


def test_no_masks_without_search_stage(oracle_dir):
    model = AdaFSHard(
        num_vec=6, vector_input_dim=5, embed_dim=16, mlp_dims=[64, 16], dropout=0.0
    )
    vec = torch.randn(4, 6, 5)
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    result = evaluate(model, make_batches(vec, y, 4))
    assert result.masks is None
