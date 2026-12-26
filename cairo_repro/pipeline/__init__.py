"""Profiler pipeline: wires the ported stages into one run.

Stages, in order:
  1. split and negative sampling (`dataset.py`, `stage_train.build_splits`)
  2. objective extraction, one LLM call per item (`stage_extract.py`)
  3. review aspects -> user profiles (`stage_profile.py`)
  4. encoding: numeric categories and text embeddings with null imputation
     (`stage_encode.py`)
  5. model inputs, AdaFS training (pretrain, then search) and test
     (`stage_train.py`)
  6. feature selection for the test pairs (`selection.py`)

Shared pieces: types and templates in `types.py`, prompt segments for
the event log in `call_meta.py`, and answer handling in `llm_calls.py`.

Reranking (`stage_rerank.py`, `run_rerank`) is a separate call after the profiler, since
it needs candidates and traits that the profiler does not produce.

Keys come from `config.keys`. They are either given, or discovered with
`key_discovery.py` and applied with `config_with_keys`. Subjective traits come
from `item_profile.py` (`profile_items`) when `config.templates.subjective` is set.
Reranking candidates come from `bpr.py` (BPR-MF top-50). The LLM and
the embedder are injected, so nothing here calls a network. Clustering for key
discovery takes embeddings from the caller (BGE-M3 in the official code).

Deviations from the official code, all recorded in the design doc:
  * The final test uses the last-epoch model, as the official code does. No
    best-AUC state is kept (the early stopper runs without a `save` hook).
  * Negatives come from a sorted pool and `random.Random(seed)`, not a set.
  * Interactions of items without metadata are dropped (with a warning);
    the official left join would keep them with NaN features.

This module keeps `run_profiler` and `config_with_keys` and re-exports the
stage functions, so existing `from cairo_repro.pipeline import ...` lines keep working.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pandas as pd
import torch

from cairo_repro.encoding.categorical import NUMERIC_FEATURES
from cairo_repro.encoding.model_inputs import entity_tables
from cairo_repro.encoding.text_features import TextEncoder
from cairo_repro.model.selection import select_objectives
from cairo_repro.model.train import make_batches
from cairo_repro.output.events import EventLog
from cairo_repro.pipeline.call_meta import _segment
from cairo_repro.pipeline.stage_encode import encode_items
from cairo_repro.pipeline.stage_extract import extract_objectives, item_description
from cairo_repro.pipeline.stage_profile import (
    _profile_subjective,
    extract_review_aspects,
    profile_items,
    profile_users,
)
from cairo_repro.pipeline.stage_rerank import RerankResult, run_rerank
from cairo_repro.pipeline.stage_train import (
    _build_model,
    _categorical_dims,
    _drop_items_without_metadata,
    _frame_tensors,
    _train_and_test,
    build_splits,
    fit_schedule,
)
from cairo_repro.pipeline.types import (
    CATEGORICAL_ORDER,
    TEXT_META_FEATURES,
    ChatModel,
    PipelineConfig,
    PipelineResult,
    ProfileTrace,
    Templates,
)
from cairo_repro.profiling.key_discovery import (
    key_descriptions,
    key_names,
    normalize_keys,
)

__all__ = [
    "CATEGORICAL_ORDER",
    "NUMERIC_FEATURES",
    "TEXT_META_FEATURES",
    "ChatModel",
    "PipelineConfig",
    "PipelineResult",
    "ProfileTrace",
    "RerankResult",
    "Templates",
    "_segment",
    "build_splits",
    "config_with_keys",
    "encode_items",
    "extract_objectives",
    "extract_review_aspects",
    "fit_schedule",
    "item_description",
    "profile_items",
    "profile_users",
    "run_profiler",
    "run_rerank",
]


def run_profiler(
    interactions: pd.DataFrame,
    item_meta: Sequence[dict[str, Any]],
    reviews: pd.DataFrame,
    config: PipelineConfig,
    llm: ChatModel,
    encoder: TextEncoder,
    *,
    extraction_llm: ChatModel | None = None,
    aspect_llm: ChatModel | None = None,
    profile_llm: ChatModel | None = None,
    subjective_llm: ChatModel | None = None,
    events: EventLog | None = None,
) -> PipelineResult:
    """Run the profiler on one dataset.

    `interactions` needs `user_id`, `parent_asin` and `timestamp`. `llm` is the
    default for every LLM call; the per-stage arguments override it, so each
    stage can use its own response format. Subjective traits are skipped when
    `config.templates.subjective` is None.
    """
    torch.manual_seed(config.seed)
    known = {m["parent_asin"] for m in item_meta}
    interactions = _drop_items_without_metadata(interactions, known, events)
    splits, user_idx, asin_idx = build_splits(interactions, config)

    objectives = extract_objectives(item_meta, config, extraction_llm or llm, events)
    items = encode_items(objectives, config.keys, encoder)
    aspects = extract_review_aspects(reviews, config, aspect_llm or llm, events)
    user_profiles, profile_trace = profile_users(
        reviews,
        config,
        aspect_llm or llm,
        encoder,
        profile_llm=profile_llm,
        events=events,
        aspects=aspects,
    )
    subjective = _profile_subjective(
        reviews, objectives, config, subjective_llm or llm, encoder, aspects
    )
    vector_names = ["user_profile", *config.keys, *TEXT_META_FEATURES]
    item_vector_names = vector_names[1:]

    tables = entity_tables(items, user_profiles, NUMERIC_FEATURES, item_vector_names)
    parts = {
        name: _frame_tensors(frame, tables, user_idx, asin_idx)
        for name, frame in splits.items()
    }
    dims = _categorical_dims(parts)
    batches = {
        name: make_batches(vec, target, config.batch_size, cat=cat)
        for name, (cat, vec, target) in parts.items()
    }

    model = _build_model(config, len(vector_names), parts["train"][1].shape[2], dims)
    history, test = _train_and_test(model, batches, config)
    test_pairs = splits["test"]
    selected = select_objectives(
        model,
        test_pairs["user_id"].tolist(),
        test_pairs["parent_asin"].tolist(),
        items,
        user_profiles,
        list(CATEGORICAL_ORDER),
        vector_names,
        item_vector_names,
        list(NUMERIC_FEATURES),
    )
    return PipelineResult(
        test=test,
        selected=selected,
        categorical_dims=dims,
        vector_names=vector_names,
        history=history,
        objectives=objectives,
        profile_trace=profile_trace,
        subjective=subjective,
        model=model,
        items=items,
        user_profiles=user_profiles,
    )


def config_with_keys(config: PipelineConfig, final_answer: str) -> PipelineConfig:
    """Config whose keys and descriptions come from a key discovery answer.

    `final_answer` is the string from `discover_keys`. Its names replace
    `config.keys` and its descriptions replace `config.key_descriptions`.
    """
    obj = normalize_keys(final_answer)
    return replace(
        config,
        keys=key_names(obj),
        key_descriptions=key_descriptions(obj),
    )
