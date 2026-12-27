"""Training stage: entity tables to model batches, AdaFS pretrain and search, test.

The data side (`build_splits`, `_frame_tensors`) turns interactions into labelled
rows; the model side (`_build_model`, `fit_schedule`, `_train_and_test`) trains
the controller-enabled AdaFS model on them.
"""

from __future__ import annotations

import random
import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from cairo_repro.data.dataset import (
    add_negative_samples,
    id_maps,
    negative_pool,
    split_interactions,
)
from cairo_repro.encoding.model_inputs import (
    EntityTables,
    gather_rows,
    row_positions,
)
from cairo_repro.model.adafs import PRETRAIN, SEARCH, AdaFSHard
from cairo_repro.model.evaluation import EvalResult, evaluate
from cairo_repro.model.train import Batch, EarlyStopper, Trainer
from cairo_repro.output.events import EventLog
from cairo_repro.pipeline.types import CATEGORICAL_ORDER, PipelineConfig


def build_splits(
    interactions: pd.DataFrame, config: PipelineConfig
) -> tuple[dict[str, pd.DataFrame], dict[str, int], dict[str, int]]:
    """Train, valid and test rows with labels, plus the user and ASIN indices."""
    train, valid, test = split_interactions(interactions)
    pool = negative_pool(interactions)
    rng = random.Random(config.seed)

    def sample(frame: pd.DataFrame) -> pd.DataFrame:
        return add_negative_samples(frame, pool, config.n_neg_per_pos, rng)

    splits = {
        name: sample(frame)
        for name, frame in (("train", train), ("valid", valid), ("test", test))
    }
    users, asins = id_maps(interactions)
    return splits, users, asins


def fit_schedule(
    trainer: Trainer,
    train: list[Batch],
    valid: list[Batch],
    schedule: Sequence[tuple[int, int]],
    num_trials: int,
) -> list[dict[str, float]]:
    """Run `(stage, max_epochs)` pairs in order and return one record per epoch.

    Each stage gets a fresh early stopper, fed with the validation AUC at that
    stage. A stage ends early once the AUC stops improving for `num_trials` epochs.
    """
    history: list[dict[str, float]] = []
    for stage, max_epochs in schedule:
        stopper = EarlyStopper(num_trials)
        for _ in range(max_epochs):
            loss = trainer.run_epoch(train, valid, stage)
            valid_auc = evaluate(trainer.model, valid, stage).auc
            history.append({"stage": stage, "loss": loss, "valid_auc": valid_auc})
            if not stopper.is_continuable(valid_auc):
                break
    return history


def _drop_items_without_metadata(
    interactions: pd.DataFrame,
    known: set[str],
    events: EventLog | None,
) -> pd.DataFrame:
    """Drop interactions of items missing from `known`, warning and recording each item.

    The official left join keeps such rows with NaN features, which the model
    cannot take, so they are dropped before the split.
    """
    unknown = set(interactions["parent_asin"]) - known
    if not unknown:
        return interactions
    warnings.warn(f"dropping interactions of {len(unknown)} items without metadata")
    if events is not None:
        for asin in sorted(unknown):
            events.record("data", "no_metadata", parent_asin=asin)
    return interactions[interactions["parent_asin"].isin(known)]


def _frame_tensors(
    frame: pd.DataFrame,
    tables: EntityTables,
    user_idx: dict[str, int],
    asin_idx: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Categorical rows, vector rows and labels for one split, as tensors."""
    item_rows = row_positions(tables.item_index, frame["parent_asin"], "item")
    user_rows = row_positions(tables.user_index, frame["user_id"], "user")
    ids = np.array(
        [
            [user_idx[u], asin_idx[a]]
            for u, a in zip(frame["user_id"], frame["parent_asin"], strict=True)
        ],
        dtype=np.int64,
    )
    cat, vec = gather_rows(tables, user_rows, item_rows, ids)
    target = frame["label"].to_numpy(dtype=np.float32)
    return (
        torch.from_numpy(cat),
        torch.from_numpy(vec),
        torch.from_numpy(target),
    )


def _categorical_dims(parts: Mapping[str, tuple[torch.Tensor, ...]]) -> list[int]:
    """Vocabulary size of each categorical column, taken over all splits."""
    return [
        int(max(parts[s][0][:, c].max().item() for s in parts)) + 1
        for c in range(len(CATEGORICAL_ORDER))
    ]


def _build_model(
    config: PipelineConfig,
    num_vec: int,
    vector_input_dim: int,
    dims: list[int],
) -> AdaFSHard:
    """The controller-enabled AdaFS model sized from the config and the data."""
    return AdaFSHard(
        num_vec=num_vec,
        vector_input_dim=vector_input_dim,
        embed_dim=config.embed_dim,
        mlp_dims=list(config.mlp_dims),
        k=config.k,
        dropout=config.dropout,
        controller=True,
        categorical_field_dims=dims,
    )


def _train_and_test(
    model: AdaFSHard,
    batches: Mapping[str, list[Batch]],
    config: PipelineConfig,
) -> tuple[list[dict[str, float]], EvalResult]:
    """Run the pretrain and search schedule, then evaluate on the test batches."""
    trainer = Trainer(model, lr=config.lr, controller=True)
    schedule = ((PRETRAIN, config.pretrain_epochs), (SEARCH, config.search_epochs))
    history = fit_schedule(
        trainer, batches["train"], batches["valid"], schedule, config.num_trials
    )
    test = evaluate(model, batches["test"], stage=SEARCH)
    return history, test
