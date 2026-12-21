"""Oracles for AdaFS_hard, training loops and evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def write_adafs(out: Path) -> None:
    from profiler.AdaFS.model import AdaFS_hard

    torch.manual_seed(0)
    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    num_vec, vec_dim, embed_dim = 6, 5, 16
    model = AdaFS_hard(
        args,
        categorical_features=[],
        vector_features=[f"v{i}" for i in range(num_vec)],
        categorical_field_dims=[],
        vector_input_dim=vec_dim,
        embed_dim=embed_dim,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    model.stage = 1  # controller on: top-k mask is applied
    model.eval()  # BatchNorm and dropout use fixed statistics

    gen = torch.Generator().manual_seed(1)
    x = torch.randn(4, num_vec, vec_dim, generator=gen)
    with torch.no_grad():
        scores, mask = model(vec_field=x)

    arrays = {f"state/{k}": v.detach().numpy() for k, v in model.state_dict().items()}
    arrays["input"] = x.numpy()
    arrays["scores"] = scores.numpy()
    arrays["mask"] = mask.numpy()
    np.savez(out / "adafs.npz", **arrays)


def write_adafs_categorical(out: Path, official: Path) -> None:
    """AdaFS_hard with two categorical and six vector features (eval, stage 1)."""
    from profiler.AdaFS.model import AdaFS_hard

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    torch.manual_seed(11)
    model = AdaFS_hard(
        args,
        categorical_features=["c1", "c2"],
        vector_features=[f"v{i}" for i in range(6)],
        categorical_field_dims=[5, 4],
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    model.stage = 1
    model.eval()
    gen = torch.Generator().manual_seed(12)
    cat = torch.stack(
        [
            torch.randint(0, 5, (4,), generator=gen),
            torch.randint(0, 4, (4,), generator=gen),
        ],
        dim=1,
    )
    vec = torch.randn(4, 6, 5, generator=gen)
    with torch.no_grad():
        scores, mask = model(cat_field=cat, vec_field=vec)
    arrays = {f"state/{k}": v.detach().numpy() for k, v in model.state_dict().items()}
    arrays["cat"] = cat.numpy()
    arrays["vec"] = vec.numpy()
    arrays["scores"] = scores.numpy()
    arrays["mask"] = mask.numpy()
    np.savez(out / "adafs_cat.npz", **arrays)


def write_train_step(out: Path, official: Path) -> None:
    """Two training epochs (pretrain stage 0, then search stage 1), official `train`.

    Dropout is 0 so the run is deterministic. Batches are fixed and not shuffled.
    The validation loader has two batches for three training batches, so the
    re-iteration path (StopIteration) runs too.
    """
    from profiler.AdaFS.model import AdaFS_hard
    from profiler.train_fs import train

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    torch.manual_seed(5)
    model = AdaFS_hard(
        args,
        categorical_features=[],
        vector_features=[f"v{i}" for i in range(6)],
        categorical_field_dims=[],
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}

    gen = torch.Generator().manual_seed(7)
    x = torch.randn(12, 6, 5, generator=gen)
    y = (torch.rand(12, generator=gen) > 0.5).float()
    xv = torch.randn(8, 6, 5, generator=gen)
    yv = (torch.rand(8, generator=gen) > 0.5).float()

    def batches(xs, ys, bs):
        out_list = []
        for s in range(0, len(ys), bs):
            out_list.append(
                (
                    {
                        "categorical": torch.empty(len(ys[s : s + bs]), 0),
                        "vector": xs[s : s + bs],
                    },
                    ys[s : s + bs],
                )
            )
        return out_list

    train_b, valid_b = batches(x, y, 4), batches(xv, yv, 4)
    lr, lr_darts, wd = 1e-3, 1e-3, 1e-6
    opt = torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=wd)
    opt_model = torch.optim.Adam(
        params=[p for n, p in model.named_parameters() if "controller" not in n],
        lr=lr,
        weight_decay=wd,
    )
    opt_darts = torch.optim.Adam(
        params=[p for n, p in model.named_parameters() if "controller" in n],
        lr=lr_darts,
        weight_decay=wd,
    )
    criterion = torch.nn.BCELoss()

    model.stage = 0
    train(
        model,
        torch.device("cpu"),
        opt,
        opt_model,
        opt_darts,
        train_b,
        valid_b,
        criterion,
        100,
        True,
        2,
    )
    after_pre = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.stage = 1
    train(
        model,
        torch.device("cpu"),
        opt,
        opt_model,
        opt_darts,
        train_b,
        valid_b,
        criterion,
        100,
        True,
        2,
    )
    after_search = {k: v.detach().clone() for k, v in model.state_dict().items()}

    arrays = {"x": x.numpy(), "y": y.numpy(), "xv": xv.numpy(), "yv": yv.numpy()}
    for prefix, state in (("init", init), ("pre", after_pre), ("search", after_search)):
        for k, v in state.items():
            arrays[f"{prefix}/{k}"] = v.numpy()
    np.savez(out / "train_step.npz", **arrays)
    hyper = {
        "batch_size": 4,
        "darts_frequency": 2,
        "lr": lr,
        "lr_darts": lr_darts,
        "weight_decay": wd,
        "dropout": 0.0,
        "stages": ["pretrain", "search"],
    }
    (out / "train_step.json").write_text(json.dumps(hyper, indent=2))


def write_train_step_categorical(out: Path, official: Path) -> None:
    """Two training epochs with categorical and vector features, official `train`.

    Same schedule as `write_train_step`. The categorical ids are float32 in the
    batches, as the official `AmazonDataset` returns them, and `train` casts them.
    """
    from profiler.AdaFS.model import AdaFS_hard
    from profiler.train_fs import train

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    torch.manual_seed(21)
    model = AdaFS_hard(
        args,
        categorical_features=["c1", "c2"],
        vector_features=[f"v{i}" for i in range(6)],
        categorical_field_dims=[5, 4],
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}

    gen = torch.Generator().manual_seed(22)

    def sample(n):
        cat = torch.stack(
            [
                torch.randint(0, 5, (n,), generator=gen),
                torch.randint(0, 4, (n,), generator=gen),
            ],
            dim=1,
        ).float()
        vec = torch.randn(n, 6, 5, generator=gen)
        y = (torch.rand(n, generator=gen) > 0.5).float()
        return cat, vec, y

    c, x, y = sample(12)
    cv, xv, yv = sample(8)

    def batches(cs, xs, ys, bs):
        out_list = []
        for s in range(0, len(ys), bs):
            out_list.append(
                (
                    {"categorical": cs[s : s + bs], "vector": xs[s : s + bs]},
                    ys[s : s + bs],
                )
            )
        return out_list

    train_b, valid_b = batches(c, x, y, 4), batches(cv, xv, yv, 4)
    lr, lr_darts, wd = 1e-3, 1e-3, 1e-6
    opt = torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=wd)
    opt_model = torch.optim.Adam(
        params=[p for n, p in model.named_parameters() if "controller" not in n],
        lr=lr,
        weight_decay=wd,
    )
    opt_darts = torch.optim.Adam(
        params=[p for n, p in model.named_parameters() if "controller" in n],
        lr=lr_darts,
        weight_decay=wd,
    )
    criterion = torch.nn.BCELoss()

    model.stage = 0
    train(
        model,
        torch.device("cpu"),
        opt,
        opt_model,
        opt_darts,
        train_b,
        valid_b,
        criterion,
        100,
        True,
        2,
    )
    after_pre = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.stage = 1
    train(
        model,
        torch.device("cpu"),
        opt,
        opt_model,
        opt_darts,
        train_b,
        valid_b,
        criterion,
        100,
        True,
        2,
    )
    after_search = {k: v.detach().clone() for k, v in model.state_dict().items()}

    arrays = {
        "c": c.numpy(),
        "x": x.numpy(),
        "y": y.numpy(),
        "cv": cv.numpy(),
        "xv": xv.numpy(),
        "yv": yv.numpy(),
    }
    for prefix, state in (("init", init), ("pre", after_pre), ("search", after_search)):
        for k, v in state.items():
            arrays[f"{prefix}/{k}"] = v.numpy()
    np.savez(out / "train_step_cat.npz", **arrays)


def write_evaluation(out: Path, official: Path) -> None:
    """Official `test` (AUC, log-loss, masks) and sklearn metrics on hand-made cases."""
    from profiler.AdaFS.model import AdaFS_hard
    from profiler.train_fs import test
    from sklearn.metrics import log_loss, roc_auc_score

    cases = [
        {"y": [0, 1, 1, 0, 1], "p": [0.2, 0.8, 0.8, 0.5, 0.1]},
        {"y": [1, 0, 1, 0], "p": [0.9, 0.9, 0.1, 0.1]},
        {"y": [0, 1, 0, 1, 1, 0], "p": [0.0, 1.0, 0.3, 0.7, 0.0, 1.0]},
        {"y": [1, 1, 0], "p": [0.3, 0.6, 0.6]},
    ]
    metric_cases = []
    for c in cases:
        metric_cases.append(
            {
                "y": c["y"],
                "p": c["p"],
                "auc": float(roc_auc_score(c["y"], c["p"])),
                "logloss": float(log_loss(c["y"], c["p"])),
            }
        )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single_class_auc = float(roc_auc_score([1, 1, 1], [0.1, 0.2, 0.3]))

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    torch.manual_seed(41)
    model = AdaFS_hard(
        args,
        categorical_features=["c1", "c2"],
        vector_features=[f"v{i}" for i in range(6)],
        categorical_field_dims=[5, 4],
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    model.stage = 1
    gen = torch.Generator().manual_seed(42)
    n = 10
    cat = torch.stack(
        [
            torch.randint(0, 5, (n,), generator=gen),
            torch.randint(0, 4, (n,), generator=gen),
        ],
        dim=1,
    ).float()
    vec = torch.randn(n, 6, 5, generator=gen)
    y = torch.tensor([1, 0, 1, 0, 0, 1, 1, 0, 1, 0]).float()
    loader = [
        ({"categorical": cat[s : s + 4], "vector": vec[s : s + 4]}, y[s : s + 4])
        for s in range(0, n, 4)
    ]
    auc, logloss, _, masks = test(model, loader, torch.device("cpu"))

    arrays = {f"state/{k}": v.detach().numpy() for k, v in model.state_dict().items()}
    arrays["cat"], arrays["vec"], arrays["y"] = cat.numpy(), vec.numpy(), y.numpy()
    arrays["masks"] = masks.numpy()
    np.savez(out / "evaluation.npz", **arrays)
    result = {
        "metric_cases": metric_cases,
        "single_class_auc": single_class_auc,  # NaN: sklearn warns, does not raise
        "official_test": {
            "auc": float(auc),
            "logloss": float(logloss),
            "batch_size": 4,
        },
    }
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
