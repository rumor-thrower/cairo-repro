import numpy as np
import pytest
import torch

from cairo_repro.adafs import AdaFSHard
from cairo_repro.train import Trainer, make_batches, state_snapshot


@pytest.fixture(scope="module")
def oracle(oracle_dir):
    return np.load(oracle_dir / "train_step_cat.npz")


def _model(arrays):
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
        k[len("init/") :]: torch.from_numpy(np.array(arrays[k]))
        for k in arrays.files
        if k.startswith("init/")
    }
    model.load_state_dict(state, strict=True)
    return model


def _assert_close(model, arrays, prefix, atol):
    for name, value in state_snapshot(model).items():
        np.testing.assert_allclose(
            value.numpy(), arrays[f"{prefix}/{name}"], atol=atol, err_msg=name
        )


def test_two_epochs_with_categorical_match_official(oracle):
    model = _model(oracle)
    trainer = Trainer(
        model,
        lr=1e-3,
        lr_darts=1e-3,
        weight_decay=1e-6,
        controller=True,
        darts_frequency=2,
    )
    train_b = make_batches(
        torch.from_numpy(oracle["x"]),
        torch.from_numpy(oracle["y"]),
        4,
        cat=torch.from_numpy(oracle["c"]),
    )
    valid_b = make_batches(
        torch.from_numpy(oracle["xv"]),
        torch.from_numpy(oracle["yv"]),
        4,
        cat=torch.from_numpy(oracle["cv"]),
    )
    model.stage = 0
    trainer.run_epoch(train_b, valid_b)
    _assert_close(model, oracle, "pre", atol=1e-6)
    model.stage = 1
    trainer.run_epoch(train_b, valid_b)
    _assert_close(model, oracle, "search", atol=1e-6)


def test_embedding_moves_in_pretrain(oracle):
    model = _model(oracle)
    trainer = Trainer(model, darts_frequency=2)
    train_b = make_batches(
        torch.from_numpy(oracle["x"]),
        torch.from_numpy(oracle["y"]),
        4,
        cat=torch.from_numpy(oracle["c"]),
    )
    valid_b = make_batches(
        torch.from_numpy(oracle["xv"]),
        torch.from_numpy(oracle["yv"]),
        4,
        cat=torch.from_numpy(oracle["cv"]),
    )
    model.stage = 0
    trainer.run_epoch(train_b, valid_b)
    assert not torch.equal(
        model.emb.embedding.weight,
        torch.from_numpy(oracle["init/emb.embedding.weight"]),
    )
