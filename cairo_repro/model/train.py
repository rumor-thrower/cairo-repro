"""Profiler training (paper 4.2): alternating controller and backbone updates.

Mirrors `profiler/train_fs.py` (`train`, `EarlyStopper`) of the official code,
for vector features. The validation batches are an iterable of
(fields, target) pairs, as in the official DataLoader. Shuffling is left to the
caller, so runs can be repeated exactly.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
from torch import nn

from cairo_repro.llm.chunking import chunk_slices
from cairo_repro.model.adafs import PRETRAIN, SEARCH, AdaFSHard

Batch = tuple[dict[str, torch.Tensor], torch.Tensor]


def forward_batch(
    model: nn.Module, batch: Batch, stage: int = -1
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the model on one batch. An empty field tensor is passed as absent (None)."""
    fields, _ = batch
    cat, vec = fields["categorical"], fields["vector"]
    return model(
        cat_field=cat if cat.numel() > 0 else None,
        vec_field=vec if vec.numel() > 0 else None,
        stage=stage,
    )


class EarlyStopper:
    """Stop after `num_trials` epochs without a better accuracy (as official).

    `save`, if given, is called on each new best accuracy.
    """

    def __init__(self, num_trials: int, save: Callable[[], None] | None = None):
        self.num_trials = num_trials
        self.trial_counter = 0
        self.best_accuracy = 0.0
        self.save = save

    def is_continuable(self, accuracy: float) -> bool:
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            self.trial_counter = 0
            if self.save is not None:
                self.save()
            return True
        if self.trial_counter + 1 < self.num_trials:
            self.trial_counter += 1
            return True
        return False


class Trainer:
    """Holds the three Adam optimizers across epochs, as the official `main` does."""

    def __init__(
        self,
        model: AdaFSHard,
        *,
        lr: float = 1e-3,
        lr_darts: float = 1e-3,
        weight_decay: float = 1e-6,
        controller: bool = True,
        darts_frequency: int = 1,
    ):
        self.model = model
        self.controller = controller
        self.darts_frequency = darts_frequency
        named = list(model.named_parameters())
        self.opt_all = torch.optim.Adam(
            params=[p for _, p in named], lr=lr, weight_decay=weight_decay
        )
        self.opt_model = torch.optim.Adam(
            params=[p for n, p in named if "controller" not in n],
            lr=lr,
            weight_decay=weight_decay,
        )
        self.opt_darts = torch.optim.Adam(
            params=[p for n, p in named if "controller" in n],
            lr=lr_darts,
            weight_decay=weight_decay,
        )
        self.criterion = nn.BCELoss()

    def _forward(self, batch: Batch, stage: int) -> tuple[torch.Tensor, torch.Tensor]:
        _, target = batch
        y_hat, _ = forward_batch(self.model, batch, stage)
        return self.criterion(y_hat, target.float()), y_hat

    def run_epoch(
        self,
        train_batches: Sequence[Batch],
        valid_batches: Sequence[Batch],
        stage: int,
    ) -> float:
        """One epoch at `stage` (0 pretrain, 1 search). Returns mean training loss."""
        if not valid_batches:
            raise ValueError("valid_batches must not be empty")
        self.model.train()
        valid_cycle = itertools.cycle(valid_batches)
        total = self._run_batches(train_batches, valid_cycle, stage)
        return total / max(len(train_batches), 1)

    def _run_batches(
        self,
        train_batches: Sequence[Batch],
        valid_cycle: Iterator[Batch],
        stage: int,
    ) -> float:
        """Runs one optimisation pass over `train_batches`. Returns the summed loss."""
        model = self.model
        total = 0.0
        for i, batch in enumerate(train_batches):
            loss, _ = self._forward(batch, stage)
            model.zero_grad()
            loss.backward()
            total += loss.item()

            if not self.controller:
                self.opt_all.step()
            elif stage == PRETRAIN:
                self.opt_model.step()
            elif stage == SEARCH:
                self.opt_model.step()
                if (i + 1) % self.darts_frequency == 0:
                    loss_val, _ = self._forward(next(valid_cycle), stage)
                    model.zero_grad()
                    loss_val.backward()
                    self.opt_darts.step()
        return total


def make_batches(
    vec: torch.Tensor,
    target: torch.Tensor,
    batch_size: int,
    cat: torch.Tensor | None = None,
) -> list[Batch]:
    """Fixed-order mini-batches. `cat` holds category ids (float or long), if any."""
    if cat is None:
        cat = torch.empty(len(target), 0)
    out: list[Batch] = []
    for sl in chunk_slices(len(target), batch_size):
        out.append(
            (
                {
                    "categorical": cat[sl],
                    "vector": vec[sl],
                },
                target[sl],
            )
        )
    return out


def state_snapshot(model: nn.Module) -> dict[str, Any]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}
