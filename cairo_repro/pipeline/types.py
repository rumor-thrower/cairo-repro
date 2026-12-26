"""Configuration, templates, result types and constants of the profiler pipeline.

Kept apart from the stage modules and `pipeline.py`, so that every stage can
import the types it needs without importing the orchestrator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

from cairo_repro.encoding.categorical import NUMERIC_FEATURES
from cairo_repro.model.evaluation import EvalResult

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
    # Trained model and the tables it reads, kept so that the offline index can
    # be written (`output/index.py`) and the online filter can run without the
    # LLM. `items` is the encoded item table, `user_profiles` has `user_id` and
    # `embedding`. None when the result is built without them.
    model: Any = None
    items: pd.DataFrame | None = None
    user_profiles: pd.DataFrame | None = None

    @property
    def auc(self) -> float:
        """Test AUC of the final (last-epoch) model."""
        return self.test.auc

    @property
    def logloss(self) -> float:
        return self.test.logloss
