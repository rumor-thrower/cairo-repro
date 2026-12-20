import numpy as np
import pytest
import torch

from cairo_repro.adafs import AdaFSHard
from cairo_repro.train import EarlyStopper, Trainer, make_batches, state_snapshot


@pytest.fixture(scope="module")
def oracle(oracle_dir):
    return np.load(oracle_dir / "train_step.npz")


def _model(arrays, prefix="init"):
    model = AdaFSHard(
        num_vec=6, vector_input_dim=5, embed_dim=16, mlp_dims=[64, 16], k=4, dropout=0.0
    )
    state = {
        k[len(prefix) + 1 :]: torch.from_numpy(np.array(arrays[k]))
        for k in arrays.files
        if k.startswith(prefix + "/")
    }
    model.load_state_dict(state, strict=True)
    return model


def _assert_state_close(model, arrays, prefix, atol):
    for name, value in state_snapshot(model).items():
        expected = arrays[f"{prefix}/{name}"]
        np.testing.assert_allclose(value.numpy(), expected, atol=atol, err_msg=name)


def test_two_epochs_match_official_train(oracle):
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
        torch.from_numpy(oracle["x"]), torch.from_numpy(oracle["y"]), 4
    )
    valid_b = make_batches(
        torch.from_numpy(oracle["xv"]), torch.from_numpy(oracle["yv"]), 4
    )

    model.stage = 0
    trainer.run_epoch(train_b, valid_b)
    _assert_state_close(model, oracle, "pre", atol=1e-6)

    model.stage = 1
    trainer.run_epoch(train_b, valid_b)
    _assert_state_close(model, oracle, "search", atol=1e-6)


def test_controller_is_frozen_in_pretrain(oracle):
    model = _model(oracle)
    trainer = Trainer(model, controller=True, darts_frequency=2)
    train_b = make_batches(
        torch.from_numpy(oracle["x"]), torch.from_numpy(oracle["y"]), 4
    )
    valid_b = make_batches(
        torch.from_numpy(oracle["xv"]), torch.from_numpy(oracle["yv"]), 4
    )
    before = state_snapshot(model)
    model.stage = 0
    trainer.run_epoch(train_b, valid_b)
    after = state_snapshot(model)
    for name in before:
        if name.startswith("controller."):
            assert torch.equal(before[name], after[name]), name


def test_empty_validation_raises(oracle):
    model = _model(oracle)
    trainer = Trainer(model)
    with pytest.raises(ValueError):
        trainer.run_epoch([], [])


def test_early_stopper_patience_and_saves():
    saves = []
    stopper = EarlyStopper(num_trials=3, save=lambda: saves.append(1))
    # 0.6 improves; then 0.55, 0.59 fail (patience 3 means 2 extra epochs allowed).
    assert stopper.is_continuable(0.6)
    assert stopper.is_continuable(0.55)
    assert stopper.is_continuable(0.59)
    assert not stopper.is_continuable(0.58)
    assert stopper.best_accuracy == 0.6
    assert len(saves) == 1


def test_early_stopper_resets_on_improvement():
    stopper = EarlyStopper(num_trials=2, save=lambda: None)
    assert stopper.is_continuable(0.5)
    assert stopper.is_continuable(0.4)
    assert stopper.is_continuable(0.7)  # improvement resets the counter
    assert stopper.trial_counter == 0
    assert stopper.is_continuable(0.6)
    assert not stopper.is_continuable(0.6)
