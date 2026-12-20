"""Validation and test metrics for the profiler (paper 4.2).

As in `profiler/train_fs.py::test` of the official code.

ROC AUC and log-loss are implemented here, so the package needs no scikit-learn.
They match the official sklearn 1.8 values on the oracle cases.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from cairo_repro.train import Batch


def roc_auc(y_true: Iterable[float], y_score: Iterable[float]) -> float:
    """Binary ROC AUC with tied scores averaged. NaN if only one class is present.

    Same convention as sklearn, which warns and returns NaN in that case.
    """
    y = np.asarray(list(y_true), dtype=float)
    s = np.asarray(list(y_score), dtype=float)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1  # average of 1-based ranks i+1..j+1
        i = j + 1
    rank_sum = ranks[pos].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def log_loss(y_true: Iterable[float], y_prob: Iterable[float]) -> float:
    """Binary cross-entropy, probabilities clipped to [eps, 1 - eps] (float64 eps)."""
    y = np.asarray(list(y_true), dtype=float)
    p = np.asarray(list(y_prob), dtype=float)
    eps = np.finfo(np.float64).eps
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class EvalResult:
    auc: float
    logloss: float
    masks: torch.Tensor | None


def evaluate(model: nn.Module, batches: Iterable[Batch]) -> EvalResult:
    """Run the model in eval mode and score every example (official `test`).

    Masks are collected only when the model returns them (search stage with the
    controller on) and stacked into one tensor in batch order.
    """
    model.eval()
    targets: list[float] = []
    predicts: list[float] = []
    masks: list[torch.Tensor] = []
    with torch.no_grad():
        for fields, target in batches:
            cat, vec = fields["categorical"], fields["vector"]
            y_hat, mask = model(
                cat_field=cat if cat.numel() > 0 else None,
                vec_field=vec if vec.numel() > 0 else None,
            )
            targets.extend(target.tolist())
            predicts.extend(y_hat.tolist())
            if mask is not None:
                masks.append(mask)
    stacked = torch.cat(masks, dim=0) if masks else None
    return EvalResult(
        auc=roc_auc(targets, predicts),
        logloss=log_loss(targets, predicts),
        masks=stacked,
    )
