"""End-to-end profiler run with stub LLM and embedder.

The LLM and embedder are fakes, so these tests check wiring and shapes, not
numbers. The official Video Games sample cannot be used here: only 3 of its 97
review ASINs appear in its metadata file, so most interactions would be dropped.
"""

import json
import math

import numpy as np
import pandas as pd

from cairo_repro.pipeline import PipelineConfig, Templates, run_profiler

KEYS = ("color", "material")
TEMPLATES = Templates(
    extraction="EXTRACT {dataset_domain} {item_description} {features}",
    aspect="ASPECT {dataset_domain} {review}",
    user_profile="PROFILE {dataset_domain} {review_extractions}",
)


class StubLLM:
    """Answers by which template the prompt came from."""

    def complete(self, prompts):
        out = []
        for p in prompts:
            if "EXTRACT" in p:
                values = [
                    {
                        "feature_name": k,
                        "feature_value": f"{k}-{len(p) % 3}",
                        "feature_value_reason": "stub",
                    }
                    for k in KEYS
                ]
                out.append(json.dumps({"extracted_values": values}))
            elif "ASPECT" in p:
                out.append("aspect: ok")
            else:
                out.append("profile: stub")
        return out


class HashEncoder:
    """Deterministic 8-dim embedding of each text."""

    def encode(self, texts, **kwargs):
        vecs = [
            [((sum(map(ord, t)) * (j + 1)) % 101) / 101.0 for j in range(8)]
            for t in texts
        ]
        return {"dense_vecs": np.array(vecs, dtype=np.float32)}


def _config(**over):
    base = dict(
        dataset_domain="Video Games",
        templates=TEMPLATES,
        keys=KEYS,
        n_neg_per_pos=2,
        seed=7,
        batch_size=8,
        chunk_size=4,
        embed_dim=16,
        mlp_dims=(64, 16),
        k=4,
        dropout=0.0,
        pretrain_epochs=1,
        search_epochs=1,
        num_trials=3,
    )
    base.update(over)
    return PipelineConfig(**base)


def _synthetic():
    rng = np.random.default_rng(0)
    items = [f"A{i}" for i in range(8)]
    meta = [
        {
            "parent_asin": a,
            "title": f"title {a}",
            "features": f"['f{a}']",
            "description": "desc",
            "details": "{}",
            "main_category": "Video Games" if i % 2 else None,
            "store": f"store{i % 3}",
            "average_rating": str(3 + (i % 3)),
            "rating_number": str(10 * (i + 1)),
            "price": None if i == 4 else str(5 + i),
        }
        for i, a in enumerate(items)
    ]
    rows = []
    for u in range(5):
        n = 4 + (u % 3)
        chosen = rng.choice(items, size=n, replace=False)
        for t, a in enumerate(chosen):
            rows.append((f"U{u}", str(a), 1000 * u + t))
    interactions = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"])
    reviews = interactions.assign(
        title=[f"t{i}" for i in range(len(interactions))],
        text=[f"review text {i}" for i in range(len(interactions))],
    )
    return interactions, meta, reviews


def test_pipeline_runs_end_to_end_on_synthetic_data():
    interactions, meta, reviews = _synthetic()
    result = run_profiler(
        interactions, meta, reviews, _config(), StubLLM(), HashEncoder()
    )
    assert len(result.history) == 2
    assert [h["stage"] for h in result.history] == [0, 1]
    assert all(math.isfinite(h["loss"]) for h in result.history)
    assert len(result.categorical_dims) == 5
    assert result.vector_names == [
        "user_profile",
        "color",
        "material",
        "main_category",
        "store",
    ]

    masks = result.test.masks
    n_features = len(result.categorical_dims) + len(result.vector_names)
    assert masks.shape[1] == n_features
    # top-k hard mask with re-weighting: exactly k nonzero entries, summing to 1
    assert (masks > 0).sum(dim=1).eq(4).all()
    np.testing.assert_allclose(masks.sum(dim=1).numpy(), 1.0, rtol=1e-5)

    item_features = {
        "average_rating",
        "rating_number",
        "price",
        "color",
        "material",
        "main_category",
        "store",
    }
    for user, per_item in result.selected.items():
        assert user.startswith("U")
        for feats in per_item.values():
            assert set(feats) <= item_features


def test_pipeline_is_deterministic_for_a_fixed_seed():
    interactions, meta, reviews = _synthetic()
    a = run_profiler(interactions, meta, reviews, _config(), StubLLM(), HashEncoder())
    b = run_profiler(interactions, meta, reviews, _config(), StubLLM(), HashEncoder())
    assert a.history == b.history
    assert a.selected == b.selected
