"""Key discovery against the official call sequence (oracle/data/key_discovery.json).

The oracle records every prompt the official `initialize_key_per_cluster` sent,
with the answers it got. `Replay` returns those answers in order and checks each
batch of prompts, so the port must build the same prompts and make the same
calls, not only reach the same final key.
"""

import numpy as np
import pytest

from cairo_repro.profiling.key_discovery import (
    REDUCE_CHUNK,
    KeyPrompts,
    candidate_prompts,
    cluster_labels,
    discover_keys,
    key_descriptions,
    key_names,
    normalize_keys,
    reduce_answers,
)


@pytest.fixture(scope="module")
def oracle(load_oracle):
    return load_oracle("key_discovery.json")


class Replay:
    """Returns the recorded answers call by call; fails on any other prompts."""

    def __init__(self, calls):
        self.calls = calls
        self.used = 0

    def __call__(self, prompts):
        expected = self.calls[self.used]
        self.used += 1
        assert list(prompts) == expected["prompts"]
        return list(expected["answers"])


def _float32_embeddings(oracle):
    # The official BGE-M3 vectors are float32; KMeans labels depend on that.
    return np.asarray(oracle["embeddings"], dtype=np.float32)


def test_cluster_labels_match_official(oracle):
    labels = cluster_labels(_float32_embeddings(oracle), oracle["n_clusters"], seed=0)
    assert labels.tolist() == oracle["cluster_labels"]


def test_discover_keys_replays_official_calls(oracle):
    replay = Replay(oracle["calls"])
    final = discover_keys(
        oracle["descriptions"],
        _float32_embeddings(oracle),
        KeyPrompts(
            dataset_domain=oracle["dataset_domain"],
            init_template=oracle["init_template"],
            reduce_template=oracle["reduce_template"],
        ),
        replay,
        n_clusters=oracle["n_clusters"],
        max_chunk_size=oracle["max_chunk_size"],
    )
    assert final == oracle["final_answer"]
    assert replay.used == len(oracle["calls"])


def test_normalized_keys_match_official(oracle):
    keys = normalize_keys(oracle["final_answer"])
    assert keys == oracle["features"]
    names = [f["feature_name"] for f in oracle["features"]["features"]]
    assert key_names(keys) == tuple(names)


def test_candidate_prompts_split_long_clusters_like_array_split():
    labels = [0, 0, 0, 0, 0, 1]
    prompts, keys = candidate_prompts(
        "{number_of_items}|{dataset_domain}|{metadata}",
        "D",
        ["a", "b", "c", "d", "e", "f"],
        labels,
        max_chunk_size=2,
    )
    assert keys == [(0, 0), (0, 1), (0, 2), (1, 0)]
    assert prompts[0].startswith("2|D|['a', 'b']")
    assert prompts[2].startswith("1|D|['e']")


def test_descriptions_are_cut_to_the_official_limit():
    long = "x" * 3000
    prompts, _ = candidate_prompts("{metadata}", "D", [long], [0])
    assert len(prompts[0]) == len(repr([long[:2869]]))


def test_reduce_returns_a_single_answer_without_calling():
    def ask(prompts):
        raise AssertionError("no call expected")

    assert reduce_answers(["only"], "{features_sets}", "D", ask) == "only"


def test_failed_answers_are_dropped():
    calls = []

    def ask(prompts):
        calls.append(list(prompts))
        return [None, "merged"]  # two prompts for three answers at chunk size 2

    out = reduce_answers(["a", "b", "c"], "{features_sets}", "D", ask, chunk_size=2)
    assert out == "merged"
    assert len(calls) == 1


def test_all_failed_answers_raise():
    with pytest.raises(ValueError):
        reduce_answers(["a", "b"], "{features_sets}", "D", lambda ps: [None] * len(ps))


def test_merge_chunks_follow_reduce_chunk():
    seen = []

    def ask(prompts):
        seen.append(len(prompts))
        return ["merged"] * len(prompts)

    answers = [str(i) for i in range(REDUCE_CHUNK * 2 + 1)]
    reduce_answers(answers, "{features_sets}", "D", ask)
    assert seen == [3, 1]


def test_normalize_strips_fences_and_returns_the_object():
    body = '{"features": [{"feature_name": "Color", "feature_description": "c"}]}'
    text = "```json\n" + body + "\n```"
    keys = normalize_keys(text)
    assert key_names(keys) == ("Color",)
    assert key_descriptions(keys) == {"Color": "c"}


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        '{"other": []}',
        '{"features": [{"feature_description": "no name"}]}',
        '{"features": [{"feature_name": "A"}, {"feature_name": "A"}]}',
    ],
)
def test_malformed_final_answer_raises(bad):
    with pytest.raises(ValueError):
        normalize_keys(bad)
