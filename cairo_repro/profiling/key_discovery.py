"""Objective key discovery (paper 4.1): the features the profiler extracts per item.

Mirrors `initialize_key_per_cluster` in the official `extraction/objective_profile.py`
(commit aedbce8), without its file I/O. The steps, in order:

  1. cluster the item descriptions with KMeans (`cluster_labels`)
  2. ask for candidate features, one prompt per chunk of each cluster
     (`candidate_prompts`)
  3. reduce each cluster's candidates to one answer, then reduce those to one
     final answer (`reducer`, `discover_keys`)
  4. parse the final answer into its `features` object (`normalize_keys`)

Injected instead of called: the embeddings (BGE-M3 in the official code) and
`ask`, a batch call that returns one answer per prompt, None for a failed one.

Deviations from the official code:
  * A failed answer (None) is dropped. The official code keeps whatever the
    call returned, which for a failed call is an error string that the later
    JSON parse cannot read.
  * Intermediate and final answers are returned, not saved to files.
  * The official code sends prompts in batches of 10000. Here they go in one
    call; the caller's adapter (`llm.py`) decides how to send them.
  * `normalize_keys` raises ValueError when a feature name is repeated. The
    official code keeps the repeat, which gives two columns with one name.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.cluster import KMeans

from cairo_repro.llm.chunking import chunk_slices
from cairo_repro.profiling.extraction import strip_code_fences

# Each description is cut to this many characters in a candidate prompt.
DESCRIPTION_LIMIT = 2869
# Answers per aggregation prompt, in both reduction steps.
REDUCE_CHUNK = 10

Ask = Callable[[list[str]], list[str | None]]


@dataclass(frozen=True)
class KeyPrompts:
    """The prompt inputs that `discover_keys` passes through unchanged.

    `init_template` is the candidate prompt (`explore-keys.txt` in the official
    repo) and `reduce_template` the merge prompt (`reassess-merge.txt`).
    """

    dataset_domain: str
    init_template: str
    reduce_template: str


def cluster_labels(
    embeddings: Sequence[Sequence[float]] | np.ndarray,
    n_clusters: int = 20,
    seed: int = 0,
) -> np.ndarray:
    """KMeans cluster id of each item, from embeddings given by the caller.

    The official `cluster_items` computes the embeddings with BGE-M3 first.
    Pass float32 vectors to get the same labels as the official run.
    """
    return KMeans(n_clusters=n_clusters, random_state=seed).fit_predict(
        np.asarray(embeddings)
    )


def candidate_prompts(
    template: str,
    dataset_domain: str,
    descriptions: Sequence[str],
    labels: Sequence[int] | np.ndarray,
    max_chunk_size: int = 100,
) -> tuple[list[str], list[tuple[int, int]]]:
    """One prompt per chunk of each cluster, with the (cluster, chunk) of each.

    A cluster with more than `max_chunk_size` items is split into equal parts
    with `np.array_split`, as the official code does. Clusters are visited in
    increasing id order.
    """
    labels = np.asarray(labels)
    prompts: list[str] = []
    keys: list[tuple[int, int]] = []

    def add_chunk_prompts(cluster: int, members: np.ndarray, n_chunks: int) -> None:
        """Append one prompt and one key per chunk of a cluster's members."""
        for chunk_idx, chunk in enumerate(np.array_split(members, n_chunks)):
            metadata = [descriptions[i][:DESCRIPTION_LIMIT] for i in chunk]
            prompts.append(
                template.format(
                    number_of_items=len(metadata),
                    dataset_domain=dataset_domain,
                    metadata=metadata,
                )
            )
            keys.append((cluster, chunk_idx))

    for cluster in np.unique(labels):
        members = np.where(labels == cluster)[0]
        n_chunks = int(np.ceil(len(members) / max_chunk_size))
        add_chunk_prompts(int(cluster), members, n_chunks)
    return prompts, keys


def reducer(
    template: str,
    dataset_domain: str,
    ask: Ask,
    chunk_size: int = REDUCE_CHUNK,
) -> Callable[[Sequence[str]], str]:
    """Bind the merge prompt, domain and `ask`; the result merges one list of answers.

    The bound function merges in rounds until one answer is left, as the official
    loop does. Each round sends one prompt per `chunk_size` answers, with the chunk
    as the `features_sets` list. One answer is returned as it is, with no call.
    """

    def reduce(answers: Sequence[str]) -> str:
        current = list(answers)
        while len(current) > 1:
            prompts = [
                template.format(
                    dataset_domain=dataset_domain,
                    features_sets=current[sl],
                )
                for sl in chunk_slices(len(current), chunk_size)
            ]
            current = [a for a in ask(prompts) if a is not None]
        if not current:
            raise ValueError("no answer left to reduce (every call failed)")
        return current[0]

    return reduce


def discover_keys(
    descriptions: Sequence[str],
    embeddings: Sequence[Sequence[float]] | np.ndarray,
    prompts: KeyPrompts,
    ask: Ask,
    *,
    n_clusters: int = 20,
    max_chunk_size: int = 100,
    seed: int = 0,
) -> str:
    """The final key answer, a JSON string with a `features` list."""
    labels = cluster_labels(embeddings, n_clusters, seed)
    candidates, keys = candidate_prompts(
        prompts.init_template,
        prompts.dataset_domain,
        descriptions,
        labels,
        max_chunk_size,
    )
    responses = ask(candidates)
    if len(responses) != len(candidates):
        raise ValueError(f"{len(responses)} answers for {len(candidates)} prompts")
    per_cluster: defaultdict[int, list[str]] = defaultdict(list)
    for (cluster, _), answer in zip(keys, responses, strict=True):
        if answer is not None:
            per_cluster[cluster].append(answer)
    merge = reducer(prompts.reduce_template, prompts.dataset_domain, ask)
    cluster_keys = [merge(per_cluster[c]) for c in sorted(per_cluster)]
    return merge(cluster_keys)


def normalize_keys(final_answer: str) -> dict[str, Any]:
    """Parse the final key answer into its object, with code fences allowed.

    Same parse as the official `extract_key_values`: strip the fences, then
    `json.loads`. The whole object is returned, because the official extraction
    prompt receives all of it (`{'features': [...]}`), not only the names.
    """
    try:
        obj = json.loads(strip_code_fences(final_answer))
    except json.JSONDecodeError as exc:
        raise ValueError("final key answer is not valid JSON") from exc
    features = obj.get("features") if isinstance(obj, dict) else None
    if not isinstance(features, list) or not all(
        isinstance(f, dict) and isinstance(f.get("feature_name"), str) for f in features
    ):
        raise ValueError(
            "final key answer needs 'features' objects with a feature_name"
        )
    names = [f["feature_name"] for f in features]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate feature names in {names}")
    return obj


def key_names(keys: Mapping[str, Any]) -> tuple[str, ...]:
    """Feature names of a normalized key object, in order."""
    return tuple(f["feature_name"] for f in keys["features"])


def key_descriptions(keys: Mapping[str, Any]) -> dict[str, str]:
    """Feature descriptions that are strings, keyed by feature name."""
    return {
        f["feature_name"]: f["feature_description"]
        for f in keys["features"]
        if isinstance(f.get("feature_description"), str)
    }
