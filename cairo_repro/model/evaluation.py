"""Validation and test metrics for the profiler (paper 4.2).

As in `profiler/train_fs.py::test` of the official code.

ROC AUC and log-loss are implemented here, so the package needs no scikit-learn.
They match the official sklearn 1.8 values on the oracle cases.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from cairo_repro.model.train import Batch, forward_batch


def roc_auc(y_true: npt.ArrayLike, y_score: npt.ArrayLike) -> float:
    """Binary ROC AUC with tied scores averaged. NaN if only one class is present.

    Same convention as sklearn, which warns and returns NaN in that case.
    """
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(y_score, dtype=float)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # A tie group of size c ending at 1-based rank C gets average rank C - (c - 1) / 2.
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    group_avg_rank = np.cumsum(counts) - (counts - 1) / 2
    rank_sum = group_avg_rank[inverse][pos].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def log_loss(y_true: npt.ArrayLike, y_prob: npt.ArrayLike) -> float:
    """Binary cross-entropy, probabilities clipped to [eps, 1 - eps] (float64 eps)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    eps = np.finfo(np.float64).eps
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class EvalResult:
    auc: float
    logloss: float
    masks: torch.Tensor | None


def evaluate(model: nn.Module, batches: Iterable[Batch], stage: int = -1) -> EvalResult:
    """Run the model in eval mode and score every example (official `test`).

    Masks are collected only when the model returns them (`stage=1` with the
    controller on) and stacked into one tensor in batch order.
    """
    model.eval()
    targets: list[torch.Tensor] = []
    predicts: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    with torch.no_grad():
        for fields, target in batches:
            y_hat, mask = forward_batch(model, (fields, target), stage)
            targets.append(target.cpu())
            predicts.append(y_hat.cpu())
            if mask is not None:
                masks.append(mask)
    # Convert once at the end rather than per batch; float64 matches the sklearn oracle.
    y_true = torch.cat(targets).double().numpy() if targets else np.empty(0)
    y_prob = torch.cat(predicts).double().numpy() if predicts else np.empty(0)
    stacked = torch.cat(masks, dim=0) if masks else None
    return EvalResult(
        auc=roc_auc(y_true, y_prob),
        logloss=log_loss(y_true, y_prob),
        masks=stacked,
    )
