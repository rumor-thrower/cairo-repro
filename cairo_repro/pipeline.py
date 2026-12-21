"""Profiler pipeline: wires the ported stages into one run.

Stages, in order:
  1. split and negative sampling (`dataset.py`)
  2. objective extraction, one LLM call per item (`extraction.py`)
  3. review aspects -> user profiles (`aspects.py`, `user_profile.py`)
  4. encoding: numeric categories and text embeddings with null imputation
  5. model inputs, AdaFS training (pretrain, then search) and test (`train.py`)
  6. feature selection for the test pairs (`selection.py`)

Reranking (`rerank.py`, `run_rerank`) is a separate call after the profiler, since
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
from cairo_repro.aspects import collect_aspects, review_prompt_spans
from cairo_repro.categorical import NUMERIC_FEATURES, encode_numeric_feature
from cairo_repro.chunking import chunk_slices
from cairo_repro.dataset import (
    add_negative_samples,
    id_maps,
    negative_pool,
    split_interactions,
)
from cairo_repro.evaluation import EvalResult, evaluate
from cairo_repro.events import EventLog
from cairo_repro.extraction import (
    objective_table,
    parse_key_values,
    render_key_prompt_spans,
    subjective_rows,
)
from cairo_repro.item_profile import build_item_prompts, parse_item_profiles
from cairo_repro.key_discovery import key_descriptions, key_names, normalize_keys
from cairo_repro.metrics import compute_metrics
from cairo_repro.model_inputs import (
    EntityTables,
    entity_tables,
    gather_rows,
    row_positions,
)
from cairo_repro.prompt_spans import Span
from cairo_repro.rerank import (
    PromptOptions,
    RerankInputs,
    RerankSample,
    fill_rerank_template_spans,
    gt_rank,
    parse_ranking,
    rerank_parts,
)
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
    user_profile_prompt_spans,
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
    # {user_profile} {history} {candidates} {asin_list}; the domain is in the text.
    # Optional, because only `run_rerank` uses it.
    rerank: str | None = None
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


@dataclass(frozen=True)
class ProfileTrace:
    """Intermediate values of the profile stage, kept for inspection.

    `aspects` maps a review index to its aspect answer; `extractions` maps a
    user to the joined answers in its profile prompt; `texts` maps a user to
    its profile text. Embeddings are not kept.
    """

    aspects: dict[int, str]
    extractions: dict[str, str]
    texts: dict[str, str]


@dataclass
class PipelineResult:
    test: EvalResult
    selected: dict[str, dict[str, list[str]]]
    categorical_dims: list[int]
    vector_names: list[str]
    history: list[dict[str, float]] = field(default_factory=list)
    # Intermediate values, for inspection. Embeddings and encoded tables are not kept.
    objectives: list[dict[str, Any]] = field(default_factory=list)
    profile_trace: ProfileTrace | None = None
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


def _segment(
    name: str, source: str, text: str | None, span: Span | None = None
) -> dict[str, Any]:
    """One part of a prompt: what it is, where it came from, and its text.

    `text` is None for a part whose text is not recorded in the log (the
    template: `source` names the config field that holds it). `span` is the
    `(start, end)` of the text in the prompt, end exclusive, when known; it is
    left out of the segment otherwise, so older log lines keep their shape.
    """
    seg: dict[str, Any] = {"name": name, "source": source, "text": text}
    if span is not None:
        seg["start"], seg["end"] = span
    return seg


def _recorded(
    prompt: str, spans: Mapping[str, Span], items: Sequence[tuple[str, str]]
) -> list[dict[str, Any]]:
    """Segments for the `(name, source)` items the prompt actually used.

    The text is the prompt's slice at the span, so it is the value that was
    inserted by construction. A value the template does not place in the prompt
    gets no segment.
    """
    return [
        _segment(n, s, prompt[spans[n][0] : spans[n][1]], spans[n])
        for n, s in items
        if n in spans
    ]


def _base_segments(
    config: PipelineConfig, stage: str, prompt: str, spans: Mapping[str, Span]
) -> list[dict[str, Any]]:
    """Segments every prompt of a stage shares: its template and the domain.

    `stage` names a field of `Templates` (`extraction`, `aspect`, `user_profile`,
    `rerank`). The domain segment is present only if the template uses it.
    """
    return [
        _segment("template", f"config.templates.{stage}", None),
        *_recorded(prompt, spans, [("dataset_domain", "config.dataset_domain")]),
    ]


def _stage_segments(
    config: PipelineConfig,
    stage: str,
    prompt: str,
    spans: Mapping[str, Span],
    items: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Every segment of a stage's call: `_base_segments` then the `items` recorded.

    `items` are the `(name, source)` pairs specific to the call, as in `_recorded`.
    """
    return [
        *_base_segments(config, stage, prompt, spans),
        *_recorded(prompt, spans, items),
    ]


def _ids(meta: dict[str, Any] | None) -> dict[str, Any]:
    """The id fields of a call's meta, without its segments (for event rows)."""
    return {} if meta is None else {k: v for k, v in meta.items() if k != "segments"}


def extract_objectives(
    meta_rows: Sequence[dict[str, Any]],
    config: PipelineConfig,
    llm: ChatModel,
    events: EventLog | None = None,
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
    rendered = [
        render_key_prompt_spans(
            config.templates.extraction,
            config.dataset_domain,
            description,
            features,
        )
        for description in descriptions
    ]
    prompts = [prompt for prompt, _ in rendered]
    metas = [
        {
            "parent_asin": m["parent_asin"],
            "segments": _stage_segments(
                config,
                "extraction",
                prompt,
                spans,
                [
                    ("item_description", f"metadata:{m['parent_asin']}"),
                    ("features", "config.keys"),
                ],
            ),
        }
        for m, (prompt, spans) in zip(meta_rows, rendered, strict=True)
    ]
    answers: list[str | None] = []
    for sl in chunk_slices(len(prompts), config.chunk_size):
        answers.extend(llm.complete(prompts[sl], metas[sl]))
    return objective_table(_parse_extractions(meta_rows, answers, events), meta_rows)


def _parse_extractions(
    meta_rows: Sequence[dict[str, Any]],
    answers: Sequence[str | None],
    events: EventLog | None,
) -> list[dict[str, Any]]:
    """Parsed extraction per answer that yielded one; failures go to `events`."""
    extractions = []
    for meta, answer in zip(meta_rows, answers, strict=True):
        parsed = parse_key_values(answer, meta["parent_asin"])
        if parsed is not None:
            extractions.append(parsed)
        else:
            _record_extraction_failure(events, answer, meta["parent_asin"])
    return extractions


def _answer_status(answer: str | None, *, parsed: bool) -> str:
    """Classify one LLM answer as `call_failed`, `unparseable` or `ok`.

    `answer` is `None` when the call itself failed; `parsed` says whether
    parsing the answer yielded anything usable.
    """
    if answer is None:
        return "call_failed"
    return "ok" if parsed else "unparseable"


def _record_extraction_failure(
    events: EventLog | None,
    answer: str | None,
    parent_asin: str,
) -> None:
    """Log an extraction answer that yielded no key/value pairs, if logging is on."""
    if events is None:
        return
    kind = _answer_status(answer, parsed=False)
    events.record("extraction", kind, parent_asin=parent_asin)


def _aspect_meta(
    config: PipelineConfig,
    review_index: int,
    review: Any,
    prompt: str,
    spans: Mapping[str, Span],
) -> dict[str, Any]:
    """Meta of one review's aspect call: its review ids and its prompt's segments.

    `review` is an `itertuples` row carrying `user_id` and `parent_asin`.
    """
    return {
        "review_index": review_index,
        "user_id": review.user_id,
        "parent_asin": review.parent_asin,
        "segments": _stage_segments(
            config, "aspect", prompt, spans, [("review", f"reviews[{review_index}]")]
        ),
    }


def extract_review_aspects(
    reviews: pd.DataFrame,
    config: PipelineConfig,
    llm: ChatModel,
    events: EventLog | None = None,
) -> dict[int, str]:
    """Review aspect answers keyed by review position, one LLM call per review."""
    review_rows = list(reviews.itertuples(index=False))
    aspect_rendered = [
        review_prompt_spans(
            config.templates.aspect, config.dataset_domain, r.title, r.text
        )
        for r in review_rows
    ]
    prompts = [prompt for prompt, _ in aspect_rendered]
    aspect_metas = [
        _aspect_meta(config, i, r, prompt, spans)
        for i, (r, (prompt, spans)) in enumerate(
            zip(review_rows, aspect_rendered, strict=True)
        )
    ]
    return collect_aspects(
        list(range(len(prompts))),
        prompts,
        _complete_or_empty(llm, events, "aspect"),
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
    events: EventLog | None = None,
    aspects: dict[int, str] | None = None,
) -> tuple[pd.DataFrame, ProfileTrace]:
    """User profile table (`user_id`, `user_profile`, `embedding`) and its trace.

    Review aspects use `llm` unless `aspects` is given (computed once and shared
    with `profile_items`); the profile text uses `profile_llm` if given.
    """
    if aspects is None:
        aspects = extract_review_aspects(reviews, config, llm, events)
    joined = group_extractions(list(enumerate(reviews["user_id"].tolist())), aspects)
    users = list(joined)
    profile_rendered = [
        user_profile_prompt_spans(
            config.templates.user_profile, config.dataset_domain, joined[u]
        )
        for u in users
    ]
    texts = collect_profiles(
        [prompt for prompt, _ in profile_rendered],
        _complete_or_empty(profile_llm or llm, events, "user_profile"),
        config.chunk_size,
        metas=[
            {
                "user_id": u,
                "segments": _stage_segments(
                    config,
                    "user_profile",
                    prompt,
                    spans,
                    [("review_extractions", f"aspect answers of user {u}")],
                ),
            }
            for u, (prompt, spans) in zip(users, profile_rendered, strict=True)
        ],
    )
    rows = profile_rows(
        users,
        texts,
        lambda ts: embed.encode(ts, batch_size=24, max_length=2048)["dense_vecs"],
    )
    trace = ProfileTrace(
        aspects=dict(aspects),
        extractions=dict(joined),
        texts=dict(zip(users, texts, strict=True)),
    )
    return pd.DataFrame(rows), trace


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
    base = [
        _segment("template", "config.templates.subjective", None),
        _segment("dataset_domain", "config.dataset_domain", config.dataset_domain),
    ]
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


def _complete_or_empty(
    llm: ChatModel,
    events: EventLog | None = None,
    stage: str = "",
) -> Callable[[list[str], list[dict[str, Any]]], list[str]]:
    """Batch call where a failed (None) answer becomes an empty string.

    Each failed call is recorded as a `call_failed` event for `stage`, with the
    ids from its meta.
    """

    def ask(batch: list[str], metas: list[dict[str, Any]]) -> list[str]:
        answers = llm.complete(batch, metas)
        if events is not None:
            for answer, meta in zip(answers, metas, strict=True):
                if answer is None:
                    events.record(stage, "call_failed", **_ids(meta))
        return [a or "" for a in answers]

    return ask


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


def _profile_subjective(
    reviews: pd.DataFrame,
    objectives: list[dict[str, Any]],
    config: PipelineConfig,
    llm: ChatModel,
    encoder: TextEncoder,
    aspects: dict[int, str],
) -> list[dict[str, Any]]:
    """Subjective item profiles, or an empty list when the template is unset."""
    if config.templates.subjective is None:
        return []
    return profile_items(reviews, objectives, config, llm, encoder, aspects=aspects)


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
    )


@dataclass
class RerankResult:
    """One row per user in `rows`, and the metrics over the users with a ranking."""

    rows: list[dict[str, Any]]
    metrics: dict[str, float]


def _rerank_row(
    s: RerankSample,
    answer: str | None,
    gt: str,
    events: EventLog | None,
) -> tuple[dict[str, Any], int | None]:
    """Turn one user's answer into its result row and rank.

    The rank is `None` unless the status is `ok`. A failed or unparseable answer
    is logged to `events` when one is given.
    """
    ranking = [] if answer is None else parse_ranking(answer, s.candidates)
    status = _answer_status(answer, parsed=bool(ranking))
    row: dict[str, Any] = {
        "user_id": s.user_id,
        "gt_asin": gt,
        "shown_order": list(s.candidates),
        "status": status,
        "ranking": ranking,
        "gt_listed": gt in ranking,
        "gt_rank": None,
        "metrics": None,
    }
    if status != "ok":
        if events is not None:
            events.record("rerank", status, user_id=s.user_id, gt_asin=gt)
        return row, None
    rank = gt_rank(ranking, gt, len(s.candidates))
    row["gt_rank"] = rank
    row["metrics"] = compute_metrics([rank])
    return row, rank


def _rerank_prompts(
    config: PipelineConfig,
    template: str,
    samples: Sequence[RerankSample],
    inputs: RerankInputs,
    gold: Mapping[str, str],
    options: PromptOptions,
    rng: random.Random | None,
    profiles: Mapping[str, str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build each user's rerank prompt and the meta of its call, in sample order."""
    domain = {"dataset_domain": config.dataset_domain}
    prompts: list[str] = []
    metas: list[dict[str, Any]] = []
    for s in samples:
        parts = rerank_parts(s, inputs, options, rng)
        profile = profiles.get(s.user_id, "")
        prompt, spans = fill_rerank_template_spans(
            template, {**parts, **domain}, profile
        )
        prompts.append(prompt)
        metas.append(_rerank_meta(config, s, gold[s.user_id], prompt, spans))
    return prompts, metas


def _rerank_rows(
    samples: Sequence[RerankSample],
    answers: Sequence[str | None],
    gold: Mapping[str, str],
    events: EventLog | None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Turn each user's answer into its result row, and collect the ranks that exist."""
    rows: list[dict[str, Any]] = []
    ranks: list[int] = []
    for s, answer in zip(samples, answers, strict=True):
        row, rank = _rerank_row(s, answer, gold[s.user_id], events)
        rows.append(row)
        if rank is not None:
            ranks.append(rank)
    return rows, ranks


def _rerank_meta(
    config: PipelineConfig,
    s: RerankSample,
    gt_asin: str,
    prompt: str,
    spans: Mapping[str, Span],
) -> dict[str, Any]:
    """Meta of one rerank call: its ids, its candidates and its prompt's segments."""
    return {
        "user_id": s.user_id,
        "gt_asin": gt_asin,
        "candidates": list(s.candidates),
        "segments": _stage_segments(
            config,
            "rerank",
            prompt,
            spans,
            [
                ("user_profile", f"profile of user {s.user_id}"),
                ("history", "sample.history"),
                ("candidates", "sample.candidates"),
            ],
        ),
    }


def run_rerank(
    samples: Sequence[RerankSample],
    gold: Mapping[str, str],
    inputs: RerankInputs,
    config: PipelineConfig,
    llm: ChatModel,
    *,
    options: PromptOptions = PromptOptions(),
    rng: random.Random | None = None,
    profiles: Mapping[str, str] | None = None,
    events: EventLog | None = None,
) -> RerankResult:
    """Rank each user's candidates with one LLM call per user, then score the ranks.

    `gold` maps a user to the ASIN taken next, which must be one of that sample's
    candidates. `profiles` maps a user to its profile text for `{user_profile}`;
    a user without one gets "". The template is `config.templates.rerank`.

    Deviations from the official code (paper 4.3): a user whose call failed
    (`call_failed`) or whose answer gave no usable ranking (`unparseable`) is
    recorded with no rank and left out of the metrics, where the official code
    counts a missing answer as a miss. A ranking that leaves the ground truth out
    gives it the last rank, as `gt_rank` does.
    """
    template = config.templates.rerank
    if template is None:
        raise ValueError("config.templates.rerank is not set")
    for s in samples:
        if gold.get(s.user_id) not in s.candidates:
            raise ValueError(f"ground truth of user {s.user_id} is not a candidate")
    profiles = profiles or {}

    prompts, metas = _rerank_prompts(
        config, template, samples, inputs, gold, options, rng, profiles
    )

    answers: list[str | None] = []
    for sl in chunk_slices(len(prompts), config.chunk_size):
        answers.extend(llm.complete(prompts[sl], metas[sl]))

    rows, ranks = _rerank_rows(samples, answers, gold, events)
    return RerankResult(rows=rows, metrics=compute_metrics(ranks))
