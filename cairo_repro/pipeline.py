"""Profiler pipeline: wires the ported stages into one run.

Stages, in order:
  1. split and negative sampling (`dataset.py`)
  2. objective extraction, one LLM call per item (`extraction.py`)
  3. review aspects -> user profiles (`aspects.py`, `user_profile.py`)
  4. encoding: numeric categories and text embeddings with null imputation
  5. model inputs, AdaFS training (pretrain, then search) and test (`train.py`)
  6. feature selection for the test pairs (`selection.py`)

Keys come from `config.keys`. They are either given, or discovered with
`key_discovery.py` and applied with `config_with_keys`. Subjective traits come
from `item_profile.py` (`profile_items`) when `config.templates.subjective` is set.
The LLM and the embedder are injected, so nothing here calls a network. Clustering
for key discovery takes embeddings from the caller (BGE-M3 in the official code).

Deviations from the official code, all recorded in the design doc:
  * The final test uses the last-epoch model, as the official code does. No
    best-AUC state is kept (the early stopper runs without a `save` hook).
  * Negatives come from a sorted pool and `random.Random(seed)`, not a set.
  * Interactions of items without metadata are dropped (with a warning);
    the official left join would keep them with NaN features.
"""

from __future__ import annotations

import json
import random
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch

from cairo_repro.adafs import PRETRAIN, SEARCH, AdaFSHard
from cairo_repro.aspects import collect_aspects, review_prompt
from cairo_repro.categorical import NUMERIC_FEATURES, encode_numeric_feature
from cairo_repro.chunking import chunk_slices
from cairo_repro.dataset import (
    add_negative_samples,
    id_maps,
    negative_pool,
    split_interactions,
)
from cairo_repro.evaluation import EvalResult, evaluate
from cairo_repro.extraction import (
    objective_table,
    parse_key_values,
    render_key_prompt,
    subjective_rows,
)
from cairo_repro.item_profile import build_item_prompts, parse_item_profiles
from cairo_repro.key_discovery import key_descriptions, key_names, normalize_keys
from cairo_repro.model_inputs import entity_tables, gather_rows, row_positions
from cairo_repro.selection import select_objectives
from cairo_repro.text_features import (
    TextEncoder,
    encode_text_feature_list,
    null_text_embedding,
)
from cairo_repro.train import Batch, EarlyStopper, Trainer, make_batches
from cairo_repro.user_profile import (
    collect_profiles,
    group_extractions,
    profile_rows,
    user_profile_prompt,
)

TEXT_META_FEATURES = ("main_category", "store")
DESCRIPTION_FIELDS = ("title", "features", "description", "details")
CATEGORICAL_ORDER = ("user_id", "parent_asin", *NUMERIC_FEATURES)


class ChatModel(Protocol):
    """Batch of prompts in, one answer per prompt out (None = failed call)."""

    def complete(
        self, prompts: list[str], metas: Sequence[dict[str, Any] | None] | None = None
    ) -> list[str | None]: ...


@dataclass(frozen=True)
class Templates:
    """Prompt templates. Placeholders match the official prompt files."""

    extraction: str  # {dataset_domain} {item_description} {features}
    aspect: str  # {dataset_domain} {review}
    user_profile: str  # {dataset_domain} {review_extractions}
    # {dataset_domain} {item_summary} {review_extractions}; None = not used
    subjective: str | None = None


@dataclass(frozen=True)
class PipelineConfig:
    dataset_domain: str
    templates: Templates
    keys: tuple[str, ...]  # objective keys; injected (key discovery is not ported)
    # Shown to the LLM as `feature_description`; defaults to the key name.
    key_descriptions: Mapping[str, str] = field(default_factory=dict)
    n_neg_per_pos: int = 1
    seed: int = 0
    batch_size: int = 256
    chunk_size: int = 16
    embed_dim: int = 16
    mlp_dims: tuple[int, ...] = (64, 16)
    k: int = 4
    dropout: float = 0.2
    lr: float = 1e-3
    pretrain_epochs: int = 1
    search_epochs: int = 1
    num_trials: int = 3


@dataclass
class PipelineResult:
    test: EvalResult
    selected: dict[str, dict[str, list[str]]]
    categorical_dims: list[int]
    vector_names: list[str]
    history: list[dict[str, float]] = field(default_factory=list)
    # Subjective trait rows (`subjective_rows`); empty if no subjective template.
    subjective: list[dict[str, Any]] = field(default_factory=list)

    @property
    def auc(self) -> float:
        """Test AUC of the final (last-epoch) model."""
        return self.test.auc

    @property
    def logloss(self) -> float:
        return self.test.logloss


def item_description(meta: dict[str, Any]) -> str:
    """Text shown to the LLM for one item.

    Approximates the official `to_json` of the item row; not verified yet.
    """
    return json.dumps(
        {k: meta.get(k) for k in DESCRIPTION_FIELDS}, ensure_ascii=False, default=str
    )


def _segment(name: str, source: str, text: str | None) -> dict[str, Any]:
    """One part of a prompt: what it is, where it came from, and its text.

    `text` is None for a part whose text is not recorded in the log (the
    template: `source` names the config field that holds it).
    """
    return {"name": name, "source": source, "text": text}


def _base_segments(config: PipelineConfig, stage: str) -> list[dict[str, Any]]:
    """Segments every prompt of a stage shares: its template and the domain.

    `stage` names a field of `Templates` (`extraction`, `aspect`, `user_profile`).
    """
    return [
        _segment("template", f"config.templates.{stage}", None),
        _segment("dataset_domain", "config.dataset_domain", config.dataset_domain),
    ]


def extract_objectives(
    meta_rows: Sequence[dict[str, Any]],
    config: PipelineConfig,
    llm: ChatModel,
) -> list[dict[str, Any]]:
    """Objective table rows (one per item) from one LLM call per item.

    The features are `feature_name`/`feature_description` objects, as the
    official prompt expects, passed as a Python list repr like the official code.
    """
    features = str(
        [
            {
                "feature_name": k,
                "feature_description": config.key_descriptions.get(k, k),
            }
            for k in config.keys
        ]
    )
    descriptions = [item_description(m) for m in meta_rows]
    prompts = [
        render_key_prompt(
            config.templates.extraction,
            config.dataset_domain,
            description,
            features,
        )
        for description in descriptions
    ]
    base = _base_segments(config, "extraction")
    metas = [
        {
            "parent_asin": m["parent_asin"],
            "segments": [
                *base,
                _segment("item_description", f"metadata:{m['parent_asin']}", d),
                _segment("features", "config.keys", features),
            ],
        }
        for m, d in zip(meta_rows, descriptions, strict=True)
    ]
    answers: list[str | None] = []
    for sl in chunk_slices(len(prompts), config.chunk_size):
        answers.extend(llm.complete(prompts[sl], metas[sl]))
    extractions = []
    for meta, answer in zip(meta_rows, answers, strict=True):
        parsed = parse_key_values(answer, meta["parent_asin"])
        if parsed is not None:
            extractions.append(parsed)
    return objective_table(extractions, meta_rows)


def extract_review_aspects(
    reviews: pd.DataFrame, config: PipelineConfig, llm: ChatModel
) -> dict[int, str]:
    """Review aspect answers keyed by review position, one LLM call per review."""
    prompts = [
        review_prompt(config.templates.aspect, config.dataset_domain, r.title, r.text)
        for r in reviews.itertuples(index=False)
    ]
    aspect_base = _base_segments(config, "aspect")
    aspect_metas = [
        {
            "review_index": i,
            "user_id": r.user_id,
            "parent_asin": r.parent_asin,
            "segments": [
                *aspect_base,
                _segment(
                    "review",
                    f"reviews[{i}]",
                    json.dumps({"title": r.title, "text": r.text}),
                ),
            ],
        }
        for i, r in enumerate(reviews.itertuples(index=False))
    ]
    return collect_aspects(
        list(range(len(prompts))),
        prompts,
        _complete_or_empty(llm),
        config.chunk_size,
        metas=aspect_metas,
    )


def profile_users(
    reviews: pd.DataFrame,
    config: PipelineConfig,
    llm: ChatModel,
    embed: TextEncoder,
    *,
    profile_llm: ChatModel | None = None,
    aspects: dict[int, str] | None = None,
) -> pd.DataFrame:
    """User profile table: `user_id`, `user_profile` (text), `embedding`.

    Review aspects use `llm` unless `aspects` is given (computed once and shared
    with `profile_items`); the profile text uses `profile_llm` if given.
    """
    if aspects is None:
        aspects = extract_review_aspects(reviews, config, llm)
    joined = group_extractions(list(enumerate(reviews["user_id"].tolist())), aspects)
    users = list(joined)
    profile_base = _base_segments(config, "user_profile")
    texts = collect_profiles(
        [
            user_profile_prompt(
                config.templates.user_profile, config.dataset_domain, joined[u]
            )
            for u in users
        ],
        _complete_or_empty(profile_llm or llm),
        config.chunk_size,
        metas=[
            {
                "user_id": u,
                "segments": [
                    *profile_base,
                    _segment(
                        "review_extractions",
                        f"aspect answers of user {u}",
                        joined[u],
                    ),
                ],
            }
            for u in users
        ],
    )
    rows = profile_rows(
        users,
        texts,
        lambda ts: embed.encode(ts, batch_size=24, max_length=2048)["dense_vecs"],
    )
    return pd.DataFrame(rows)


def profile_items(
    reviews: pd.DataFrame,
    objectives: Sequence[Mapping[str, Any]],
    config: PipelineConfig,
    llm: ChatModel,
    embed: TextEncoder,
    *,
    aspects: dict[int, str],
) -> list[dict[str, Any]]:
    """Subjective trait rows (`subjective_rows`): one per profile, with an embedding.

    `aspects` are the review aspects from `extract_review_aspects`. Items without
    reviews or without an objective row get no profile. An invalid answer raises
    ValueError (see `item_profile.py`).
    """
    if config.templates.subjective is None:
        raise ValueError("config.templates.subjective is needed for item profiles")
    asins, prompts = build_item_prompts(
        config.templates.subjective,
        config.dataset_domain,
        reviews["parent_asin"].tolist(),
        aspects,
        objectives,
    )
    base = _base_segments(config, "subjective")
    metas = [{"parent_asin": a, "segments": base} for a in asins]
    answers = collect_profiles(
        prompts,
        lambda batch, metas_: llm.complete(batch, metas_),
        config.chunk_size,
        metas=metas,
    )
    profiles = [
        {"parent_asin": a, "profiles": parse_item_profiles(t, a)}
        for a, t in zip(asins, answers, strict=True)
    ]
    return subjective_rows(
        profiles,
        lambda ts: embed.encode(ts, batch_size=24, max_length=2048)["dense_vecs"],
    )


def _complete_or_empty(
    llm: ChatModel,
) -> Callable[[list[str], list[dict[str, Any]]], list[str]]:
    """Batch call where a failed (None) answer becomes an empty string."""
    return lambda batch, metas: [a or "" for a in llm.complete(batch, metas)]


def encode_items(
    objectives: list[dict[str, Any]],
    keys: Sequence[str],
    encoder: TextEncoder,
) -> pd.DataFrame:
    """Item table with `parent_asin`, numeric category codes and text vectors.

    Text features are the keys plus `main_category` and `store`. Each feature
    is encoded over all items at once, with missing values imputed by the
    embedding of "No information", as the official code does.
    """
    no_info = null_text_embedding(encoder)
    table = pd.DataFrame({"parent_asin": [o["parent_asin"] for o in objectives]})
    for name in NUMERIC_FEATURES:
        table[name] = encode_numeric_feature([o.get(name) for o in objectives], name)
    for name in (*keys, *TEXT_META_FEATURES):
        raw = [o.get(name) for o in objectives]
        vecs = encode_text_feature_list(raw, encoder, no_info)
        table[name] = pd.Series(vecs, index=table.index, dtype=object)
    return table


def build_splits(
    interactions: pd.DataFrame, config: PipelineConfig
) -> tuple[dict[str, pd.DataFrame], dict[str, int], dict[str, int]]:
    """Train, valid and test rows with labels, plus the user and ASIN indices."""
    train, valid, test = split_interactions(interactions)
    pool = negative_pool(interactions)
    rng = random.Random(config.seed)
    splits = {
        name: add_negative_samples(frame, pool, config.n_neg_per_pos, rng)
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
) -> PipelineResult:
    """Run the profiler on one dataset.

    `interactions` needs `user_id`, `parent_asin` and `timestamp`. `llm` is the
    default for every LLM call; the per-stage arguments override it, so each
    stage can use its own response format. Subjective traits are skipped when
    `config.templates.subjective` is None.
    """
    torch.manual_seed(config.seed)
    known = {m["parent_asin"] for m in item_meta}
    unknown = set(interactions["parent_asin"]) - known
    if unknown:
        # The official left join keeps such rows with NaN features, which the
        # model cannot take, so they are dropped before the split.
        warnings.warn(f"dropping interactions of {len(unknown)} items without metadata")
        interactions = interactions[interactions["parent_asin"].isin(known)]
    splits, user_idx, asin_idx = build_splits(interactions, config)

    objectives = extract_objectives(item_meta, config, extraction_llm or llm)
    items = encode_items(objectives, config.keys, encoder)
    aspects = extract_review_aspects(reviews, config, aspect_llm or llm)
    user_profiles = profile_users(
        reviews,
        config,
        aspect_llm or llm,
        encoder,
        profile_llm=profile_llm,
        aspects=aspects,
    )
    subjective: list[dict[str, Any]] = []
    if config.templates.subjective is not None:
        subjective = profile_items(
            reviews,
            objectives,
            config,
            subjective_llm or llm,
            encoder,
            aspects=aspects,
        )
    vector_names = ["user_profile", *config.keys, *TEXT_META_FEATURES]
    item_vector_names = vector_names[1:]

    tables = entity_tables(items, user_profiles, NUMERIC_FEATURES, item_vector_names)

    def tensors(frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

    parts = {name: tensors(frame) for name, frame in splits.items()}
    dims = [
        int(max(parts[s][0][:, c].max().item() for s in parts)) + 1
        for c in range(len(CATEGORICAL_ORDER))
    ]
    batches = {
        name: make_batches(vec, target, config.batch_size, cat=cat)
        for name, (cat, vec, target) in parts.items()
    }

    model = AdaFSHard(
        num_vec=len(vector_names),
        vector_input_dim=parts["train"][1].shape[2],
        embed_dim=config.embed_dim,
        mlp_dims=list(config.mlp_dims),
        k=config.k,
        dropout=config.dropout,
        controller=True,
        categorical_field_dims=dims,
    )
    trainer = Trainer(model, lr=config.lr, controller=True)
    schedule = ((PRETRAIN, config.pretrain_epochs), (SEARCH, config.search_epochs))
    history = fit_schedule(
        trainer, batches["train"], batches["valid"], schedule, config.num_trials
    )

    test = evaluate(model, batches["test"], stage=SEARCH)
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
        subjective=subjective,
    )
