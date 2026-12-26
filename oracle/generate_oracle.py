"""Generate oracle files from the official CAIRO code (rgbeing/CAIRO).

Run this in the oracle environment only (official dependencies + pinned
versions, see oracle/README.md). The package never imports the official code;
it only reads the files written here.

Usage:
    python oracle/generate_oracle.py --official PATH/TO/CAIRO --out oracle/data

Oracles are per function, because the official pipeline needs LLM-made
extraction outputs and cannot run offline (see the design doc, section 7).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


def load_official(official: Path) -> None:
    """Make the official package importable without changing its files."""
    sys.path.insert(0, str(official))


def write_metrics(out: Path) -> None:
    from reranking.metrics import compute_metrics, ndcg_at_k, recall_at_k

    ranks = [1, 2, 3, 5, 6, 10, 11, 20, 21, 50]
    ks = [5, 10, 20]
    oracle = {
        "ranks": ranks,
        "ks": ks,
        "per_rank": [
            {
                "rank": r,
                "ndcg": {str(k): ndcg_at_k(r, k) for k in ks},
                "recall": {str(k): recall_at_k(r, k) for k in ks},
            }
            for r in ranks
        ],
        "averages": compute_metrics(ranks, ks=tuple(ks)),
    }
    (out / "metrics.json").write_text(json.dumps(oracle, indent=2))


def write_rank_subjectives(out: Path) -> None:
    from refinement.construct_history import rank_subjectives

    # Tiny hand-made table: 4 traits for item "B0A", 1 user, 3-dim embeddings.
    subj = pd.DataFrame(
        [
            {
                "parent_asin": "B0A",
                "ID": "t1",
                "name": "a",
                "description": "x",
                "embedding": [0.1, 0.9, 0.0],
            },
            {
                "parent_asin": "B0A",
                "ID": "t2",
                "name": "b",
                "description": "y",
                "embedding": [0.9, 0.1, 0.2],
            },
            {
                "parent_asin": "B0A",
                "ID": "t3",
                "name": "c",
                "description": "z",
                "embedding": [0.3, 0.3, 0.3],
            },
            {
                "parent_asin": "B0B",
                "ID": "t4",
                "name": "d",
                "description": "w",
                "embedding": [1.0, 0.0, 0.0],
            },
        ]
    )
    user = pd.DataFrame([{"user_id": "U1", "embedding": [1.0, 0.5, 0.0]}])
    result = {
        "dot": [r["ID"] for r in rank_subjectives(subj, user, "U1", "B0A", "dot")],
        "cosine": [
            r["ID"] for r in rank_subjectives(subj, user, "U1", "B0A", "cosine")
        ],
    }
    (out / "rank_subjectives.json").write_text(json.dumps(result, indent=2))


def write_adafs(out: Path) -> None:
    from profiler.AdaFS.model import AdaFS_hard

    torch.manual_seed(0)
    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    num_vec, vec_dim, embed_dim = 6, 5, 16
    model = AdaFS_hard(
        args,
        categorical_features=[],
        vector_features=[f"v{i}" for i in range(num_vec)],
        categorical_field_dims=[],
        vector_input_dim=vec_dim,
        embed_dim=embed_dim,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    model.stage = 1  # controller on: top-k mask is applied
    model.eval()  # BatchNorm and dropout use fixed statistics

    gen = torch.Generator().manual_seed(1)
    x = torch.randn(4, num_vec, vec_dim, generator=gen)
    with torch.no_grad():
        scores, mask = model(vec_field=x)

    arrays = {f"state/{k}": v.detach().numpy() for k, v in model.state_dict().items()}
    arrays["input"] = x.numpy()
    arrays["scores"] = scores.numpy()
    arrays["mask"] = mask.numpy()
    np.savez(out / "adafs.npz", **arrays)


def write_rerank(out: Path, official: Path) -> None:
    """Rerank prompt (selection path) and response parsing, from the official code."""
    import pandas as pd
    from reranking.main import _gt_rank, _parse_ranking_asin
    from reranking.prompt_builder import build_rerank_prompt

    template = (official / "prompts" / "rerank.txt").read_text(encoding="utf-8")
    template = template.replace("{dataset_domain}", "Video Games")  # fixed domain

    sample = {
        "user_id": "U1",
        "history": ["A1", "A2", "A3"],
        "candidates": ["C1", "C2", "C3"],
    }
    objective = pd.DataFrame(
        [
            {"parent_asin": "A1", "Brand": "Acme", "Color": "red"},
            {"parent_asin": "A2", "Brand": "Bolt", "Color": "blue"},
            {"parent_asin": "A3", "Brand": "Acme", "Color": "green"},
            {"parent_asin": "C1", "Brand": "Zed", "Color": "black"},
            {"parent_asin": "C2", "Brand": "Zed", "Color": "white"},
            {"parent_asin": "C3", "Brand": "Bolt", "Color": None},
        ]
    )
    meta = pd.DataFrame(
        [
            {
                "parent_asin": a,
                "title": t,
                "price": p,
                "average_rating": r,
                "rating_number": n,
            }
            for a, t, p, r, n in [
                ("A1", "Alpha", 10.5, 4.0, 120),
                ("A2", "Beta", 20.0, 3.5, 7),
                ("A3", "Gamma", 5.25, 4.5, 99),
                ("C1", "Cee One", 9.0, 4.0, 10),
                ("C2", "Cee Two", 8.0, 3.0, 11),
                ("C3", "Cee Three", 7.0, 2.5, 12),
            ]
        ]
    )
    subjective = pd.DataFrame(
        [
            {
                "parent_asin": "A1",
                "ID": "s1",
                "name": "fun",
                "description": "playful",
                "embedding": [1.0, 0.0],
            },
            {
                "parent_asin": "A1",
                "ID": "s2",
                "name": "calm",
                "description": "quiet",
                "embedding": [0.0, 1.0],
            },
            {
                "parent_asin": "C1",
                "ID": "s3",
                "name": "bold",
                "description": "loud",
                "embedding": [0.6, 0.6],
            },
        ]
    )
    users = pd.DataFrame([{"user_id": "U1", "embedding": [0.9, 0.2]}])
    masks = {
        "U1": {
            "A1": ["Brand"],
            "A2": ["Brand", "Color", "price"],
            "C1": ["Color"],
            "C2": [],
            "C3": ["Color", "Brand"],
        }
    }

    prompt, asin_to_title = build_rerank_prompt(
        sample,
        subjective,
        objective,
        users,
        masks,
        template,
        meta,
        user_profile_text="Likes playful games",
    )
    parse_cases = [
        '{"ranking": [{"asin": " C2 ", "rank": 1}, {"asin": "C1"}, '
        '{"asin": "ZZ"}, {"asin": "C2"}, "C3", 5]}',
        "not json",
        '{"other": []}',
    ]  # non-object JSON (e.g. "null") makes the official parser raise: not an oracle
    cases = [
        {"raw": raw, "ranked": _parse_ranking_asin(raw, sample["candidates"], 3)}
        for raw in parse_cases
    ]
    gt_cases = [
        {
            "ranked": ["C2", "C1"],
            "gt": "C1",
            "n": 3,
            "rank": _gt_rank(["C2", "C1"], "C1", 3),
        },
        {
            "ranked": ["C2", "C1"],
            "gt": "C3",
            "n": 3,
            "rank": _gt_rank(["C2", "C1"], "C3", 3),
        },
    ]
    oracle = {
        "template": template,
        "user_profile_text": "Likes playful games",
        "prompt": prompt,
        "asin_to_title": asin_to_title,
        "parse_cases": cases,
        "gt_rank_cases": gt_cases,
    }
    (out / "rerank.json").write_text(json.dumps(oracle, indent=2, ensure_ascii=False))


def write_extraction(out: Path, official: Path) -> None:
    """Key extraction, objective table and subjective table, with the LLM stubbed.

    `ask_prompts` is replaced by a stub that returns canned responses (one valid,
    one invalid JSON, one None), so the official parsing and table code runs as is.
    """
    import tempfile

    import extraction.objective_profile as objective_mod
    from extraction.objective_profile import (
        extract_key_values,
        generate_objective_profiles,
    )
    from extraction.subjective_profile import generate_subjective_profiles_df

    features = [
        {"feature_name": "Brand", "feature_description": "brand name"},
        {"feature_name": "Color", "feature_description": "main color"},
    ]
    aggregated_keys = "```json\n" + json.dumps(features) + "\n```"
    descriptions = [
        '{"title": "Red Mug", "description": "A ceramic mug by Acme"}',
        '{"title": "Blue Cup", "description": "Plastic cup"}',
        '{"title": "Green Bowl", "description": "Bowl"}',
    ]
    item_ids = ["A1", "A2", "A3"]
    canned = [
        json.dumps(
            {
                "extracted_values": [
                    {
                        "feature_name": "Brand",
                        "feature_value": "Acme",
                        "feature_value_reason": "described",
                    },
                    {
                        "feature_name": "Color",
                        "feature_value": None,
                        "feature_value_reason": None,
                    },
                ]
            }
        ),
        "not json",
        None,
    ]
    captured: list[str] = []

    def fake_ask(
        client, prompts, model="gpt-4o-mini", batch_process=True, json_schema=None, **kw
    ):
        captured.extend(prompts)
        return canned[: len(prompts)]

    class Encoder:
        """Deterministic stand-in for BGE-M3: returns dense_vecs only."""

        def encode(self, texts):
            vecs = [[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts]
            return {"dense_vecs": np.array(vecs, dtype=np.float32)}

    original = objective_mod.ask_prompts
    objective_mod.ask_prompts = fake_ask
    try:
        with tempfile.TemporaryDirectory() as tmp:
            paths = {
                "extract_keys_prompt_path": str(
                    official / "prompts" / "extract-obj.txt"
                ),
                "extracted_values_save_path": str(Path(tmp) / "extracted.jsonl"),
                "objective_profiles_save_path": str(Path(tmp) / "objective.jsonl"),
            }
            extracted = extract_key_values(
                None, "Video Games", descriptions, item_ids, aggregated_keys, paths
            )
            meta = pd.DataFrame(
                [
                    {
                        "parent_asin": "A1",
                        "title": "Red Mug",
                        "main_category": "Home",
                        "average_rating": "4.5",
                        "rating_number": 12,
                        "price": "9.99",
                        "store": "Acme",
                    },
                    {
                        "parent_asin": "A2",
                        "title": "Blue Cup",
                        "main_category": "Home",
                        "average_rating": "n/a",
                        "rating_number": 3,
                        "price": None,
                        "store": "Cupco",
                    },
                ]
            )
            objective_df = generate_objective_profiles(extracted, meta, paths)
    finally:
        objective_mod.ask_prompts = original

    subjective_profiles = [
        {
            "parent_asin": "A1",
            "profiles": [
                {
                    "ID": "s1",
                    "Name": "Sturdy",
                    "Description": "holds up to daily use",
                    "Evidence_Rationale": "x",
                },
                {
                    "ID": "s2",
                    "Name": "Cozy",
                    "Description": "warm feel",
                    "Evidence_Rationale": "y",
                },
            ],
        },
        {
            "parent_asin": "A2",
            "profiles": [
                {
                    "ID": "s3",
                    "Name": "Light",
                    "Description": "easy to carry",
                    "Evidence_Rationale": "z",
                },
            ],
        },
    ]
    subjective_df = generate_subjective_profiles_df(subjective_profiles, Encoder(), {})

    oracle = {
        "features": features,
        "aggregated_keys": aggregated_keys,
        "descriptions": descriptions,
        "item_ids": item_ids,
        "canned_responses": canned,
        "prompts": captured,
        "extracted": extracted,
        "key_template": (official / "prompts" / "extract-obj.txt").read_text(
            encoding="utf-8"
        ),
        "meta_rows": meta.astype(object)
        .where(meta.notna(), None)
        .to_dict(orient="records"),
        "subjective_profiles": subjective_profiles,
        "objective_records": objective_df.astype(object)
        .where(objective_df.notna(), None)
        .to_dict(orient="records"),
        "subjective_records": subjective_df.astype(object)
        .where(subjective_df.notna(), None)
        .to_dict(orient="records"),
    }
    (out / "extraction.json").write_text(
        json.dumps(oracle, indent=2, ensure_ascii=False, default=str)
    )


def write_aspects(out: Path, official: Path) -> None:
    """Review aspect extraction with the LLM stubbed (chunking, prompts, saving).

    The stub returns one answer per prompt, except for the second call, which
    returns one answer too few. That shows how the official code handles a
    short response: `zip` drops the unanswered review silently.
    """
    import tempfile

    import extraction.subjective_profile as subj
    from extraction.subjective_profile import (
        generate_review_aspects,
        read_review_aspects,
    )

    reviews = pd.DataFrame(
        [
            {"title": "Great", "text": "Fun, long campaign"},
            {"title": "Café", "text": "Too short \u2014 meh"},
            {"title": "Okay", "text": "Good for travel"},
            {"title": "Nope", "text": "Crashes often"},
            {"title": "Fine", "text": "Art style is lovely"},
        ]
    )
    calls: list[list[str]] = []

    def fake_ask(
        client, prompts, model="gpt-4o-mini", batch_process=True, json_schema=None, **kw
    ):
        calls.append(list(prompts))
        n = len(calls)
        answers = [f'{{"call": {n}, "i": {i}}}' for i in range(len(prompts))]
        return answers[:-1] if n == 2 else answers

    original = subj.ask_prompts
    subj.ask_prompts = fake_ask
    try:
        with tempfile.TemporaryDirectory() as tmp:
            paths = {
                "review_aspects_prompt_path": str(
                    official / "prompts" / "extract-aspects.txt"
                ),
                "review_aspects_save_path": str(Path(tmp) / "aspects.json"),
            }
            answers = generate_review_aspects(
                None, reviews, "Video Games", paths, chunk_size=2
            )
            restored = read_review_aspects(paths)
    finally:
        subj.ask_prompts = original

    oracle = {
        "template": (official / "prompts" / "extract-aspects.txt").read_text(
            encoding="utf-8"
        ),
        "dataset_domain": "Video Games",
        "chunk_size": 2,
        "reviews": reviews.to_dict(orient="records"),
        "prompts_by_call": calls,
        "answers": [[int(k), v] for k, v in answers.items()],
        "restored": [[int(k), v] for k, v in restored.items()],
    }
    (out / "aspects.json").write_text(json.dumps(oracle, indent=2, ensure_ascii=False))


def write_user_profiles(out: Path, official: Path) -> None:
    """User profile text (LLM stubbed) and embedding (BGE-M3 replaced by a stub).

    Row order within a user is file order, not index order. A review with no
    aspect answer makes the official code raise, because pandas 3 `astype(str)`
    keeps NaN; that outcome is recorded as well.
    """
    import tempfile

    import extraction.subjective_profile as subj
    from extraction.subjective_profile import generate_user_profiles_text

    rows = [(2, "U1"), (0, "U1"), (1, "U2"), (3, "U3"), (4, "U3")]  # (index, user)
    reviews = pd.DataFrame(
        {"user_id": [u for _, u in rows], "text": ["t"] * len(rows)},
        index=[i for i, _ in rows],
    )
    aspects = {
        0: '{"category_preference": "fantasy"}',
        1: '{"category_preference": "racing"}',
        2: '{"category_preference": "puzzles"}',
        3: '{"category_preference": "strategy"}',
        4: '{"category_preference": "tactics"}',
    }
    template = (official / "prompts" / "extract-user-profile.txt").read_text(
        encoding="utf-8"
    )
    calls: list[list[str]] = []

    def fake_ask(
        client,
        prompts,
        model="gpt-4o-mini",
        batch_process=True,
        response_format_type=None,
        **kw,
    ):
        calls.append(list(prompts))
        return [f"Profile {len(calls)}.{i}." for i in range(len(prompts))]

    class Encoder:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts):
            vecs = [[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts]
            return {"dense_vecs": np.array(vecs, dtype=np.float32)}

    original_ask, original_model = subj.ask_prompts, subj.BGEM3FlagModel
    subj.ask_prompts, subj.BGEM3FlagModel = fake_ask, Encoder
    try:
        with tempfile.TemporaryDirectory() as tmp:
            paths = {
                "user_profile_prompt_path": str(
                    official / "prompts" / "extract-user-profile.txt"
                ),
                "user_profiles_save_path": str(Path(tmp) / "users.json"),
            }
            table = generate_user_profiles_text(
                None, reviews.copy(), aspects, "Video Games", paths, chunk_size=2
            )
            good_calls = [list(c) for c in calls]
            calls.clear()
            missing = {k: v for k, v in aspects.items() if k != 4}
            try:
                generate_user_profiles_text(
                    None, reviews.copy(), missing, "Video Games", paths, chunk_size=2
                )
                missing_outcome = "no error"
            except Exception as exc:  # recorded as the official behaviour
                missing_outcome = f"{type(exc).__name__}: {exc}"
    finally:
        subj.ask_prompts, subj.BGEM3FlagModel = original_ask, original_model

    oracle = {
        "template": template,
        "dataset_domain": "Video Games",
        "chunk_size": 2,
        "rows": rows,
        "aspects": [[k, v] for k, v in aspects.items()],
        "prompts_by_call": good_calls,
        "records": table.to_dict(orient="records"),
        "missing_aspect_outcome": missing_outcome,
    }
    (out / "user_profiles.json").write_text(
        json.dumps(oracle, indent=2, ensure_ascii=False, default=str)
    )


def write_train_step(out: Path, official: Path) -> None:
    """Two training epochs (pretrain stage 0, then search stage 1), official `train`.

    Dropout is 0 so the run is deterministic. Batches are fixed and not shuffled.
    The validation loader has two batches for three training batches, so the
    re-iteration path (StopIteration) runs too.
    """
    from profiler.AdaFS.model import AdaFS_hard
    from profiler.train_fs import train

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    torch.manual_seed(5)
    model = AdaFS_hard(
        args,
        categorical_features=[],
        vector_features=[f"v{i}" for i in range(6)],
        categorical_field_dims=[],
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}

    gen = torch.Generator().manual_seed(7)
    x = torch.randn(12, 6, 5, generator=gen)
    y = (torch.rand(12, generator=gen) > 0.5).float()
    xv = torch.randn(8, 6, 5, generator=gen)
    yv = (torch.rand(8, generator=gen) > 0.5).float()

    def batches(xs, ys, bs):
        out_list = []
        for s in range(0, len(ys), bs):
            out_list.append(
                (
                    {
                        "categorical": torch.empty(len(ys[s : s + bs]), 0),
                        "vector": xs[s : s + bs],
                    },
                    ys[s : s + bs],
                )
            )
        return out_list

    train_b, valid_b = batches(x, y, 4), batches(xv, yv, 4)
    lr, lr_darts, wd = 1e-3, 1e-3, 1e-6
    opt = torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=wd)
    opt_model = torch.optim.Adam(
        params=[p for n, p in model.named_parameters() if "controller" not in n],
        lr=lr,
        weight_decay=wd,
    )
    opt_darts = torch.optim.Adam(
        params=[p for n, p in model.named_parameters() if "controller" in n],
        lr=lr_darts,
        weight_decay=wd,
    )
    criterion = torch.nn.BCELoss()

    model.stage = 0
    train(
        model,
        torch.device("cpu"),
        opt,
        opt_model,
        opt_darts,
        train_b,
        valid_b,
        criterion,
        100,
        True,
        2,
    )
    after_pre = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.stage = 1
    train(
        model,
        torch.device("cpu"),
        opt,
        opt_model,
        opt_darts,
        train_b,
        valid_b,
        criterion,
        100,
        True,
        2,
    )
    after_search = {k: v.detach().clone() for k, v in model.state_dict().items()}

    arrays = {"x": x.numpy(), "y": y.numpy(), "xv": xv.numpy(), "yv": yv.numpy()}
    for prefix, state in (("init", init), ("pre", after_pre), ("search", after_search)):
        for k, v in state.items():
            arrays[f"{prefix}/{k}"] = v.numpy()
    np.savez(out / "train_step.npz", **arrays)
    hyper = {
        "batch_size": 4,
        "darts_frequency": 2,
        "lr": lr,
        "lr_darts": lr_darts,
        "weight_decay": wd,
        "dropout": 0.0,
        "stages": ["pretrain", "search"],
    }
    (out / "train_step.json").write_text(json.dumps(hyper, indent=2))


def write_categorical(out: Path, official: Path) -> None:
    """Numeric metadata binning (`convert_numeric_to_categorical`) and its encoding.

    Covers missing values, strings that fail to parse, NaN and negative inputs,
    so edge behaviour of the official code is recorded as it is.
    """
    from profiler.convert_num_cat import convert_numeric_to_categorical
    from profiler.preprocess import _encode_numeric_feature_list

    grid = [0.0, 0.5, 1.0, 2.0, 3.9, 4.5, 5.0, 9.99, 25.0, 120.5, 1200.0, 1e6]
    binned = {
        feature: [
            int(v) for v in convert_numeric_to_categorical(np.array(grid), feature)
        ]
        for feature in ("price", "average_rating", "rating_number")
    }
    raw_cases = {
        "price": [None, "9.99", 0, 1200.5, "n/a", 3.9, 1e6, "", 0.0],
        "average_rating": [None, "4.5", 0, 3.9, "bad", 5, 1.0],
        "rating_number": [None, "12", 7, 0, 100000, "x", 1],
    }
    encoded = {f: _encode_numeric_feature_list(v, f) for f, v in raw_cases.items()}
    nan_case = _encode_numeric_feature_list([float("nan"), 3.0], "price")
    try:
        convert_numeric_to_categorical(np.array([1.0]), "store")
        unsupported = "no error"
    except ValueError as exc:
        unsupported = f"ValueError: {exc}"
    oracle = {
        "grid": grid,
        "binned": binned,
        "raw_cases": raw_cases,
        "encoded": encoded,
        "nan_case": {"raw": ["nan", 3.0], "encoded": nan_case},
        "unsupported_feature": unsupported,
    }
    (out / "categorical.json").write_text(
        json.dumps(oracle, indent=2, ensure_ascii=False)
    )


def write_adafs_categorical(out: Path, official: Path) -> None:
    """AdaFS_hard with two categorical and six vector features (eval, stage 1)."""
    from profiler.AdaFS.model import AdaFS_hard

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    torch.manual_seed(11)
    model = AdaFS_hard(
        args,
        categorical_features=["c1", "c2"],
        vector_features=[f"v{i}" for i in range(6)],
        categorical_field_dims=[5, 4],
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    model.stage = 1
    model.eval()
    gen = torch.Generator().manual_seed(12)
    cat = torch.stack(
        [
            torch.randint(0, 5, (4,), generator=gen),
            torch.randint(0, 4, (4,), generator=gen),
        ],
        dim=1,
    )
    vec = torch.randn(4, 6, 5, generator=gen)
    with torch.no_grad():
        scores, mask = model(cat_field=cat, vec_field=vec)
    arrays = {f"state/{k}": v.detach().numpy() for k, v in model.state_dict().items()}
    arrays["cat"] = cat.numpy()
    arrays["vec"] = vec.numpy()
    arrays["scores"] = scores.numpy()
    arrays["mask"] = mask.numpy()
    np.savez(out / "adafs_cat.npz", **arrays)


def write_train_step_categorical(out: Path, official: Path) -> None:
    """Two training epochs with categorical and vector features, official `train`.

    Same schedule as `write_train_step`. The categorical ids are float32 in the
    batches, as the official `AmazonDataset` returns them, and `train` casts them.
    """
    from profiler.AdaFS.model import AdaFS_hard
    from profiler.train_fs import train

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    torch.manual_seed(21)
    model = AdaFS_hard(
        args,
        categorical_features=["c1", "c2"],
        vector_features=[f"v{i}" for i in range(6)],
        categorical_field_dims=[5, 4],
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}

    gen = torch.Generator().manual_seed(22)

    def sample(n):
        cat = torch.stack(
            [
                torch.randint(0, 5, (n,), generator=gen),
                torch.randint(0, 4, (n,), generator=gen),
            ],
            dim=1,
        ).float()
        vec = torch.randn(n, 6, 5, generator=gen)
        y = (torch.rand(n, generator=gen) > 0.5).float()
        return cat, vec, y

    c, x, y = sample(12)
    cv, xv, yv = sample(8)

    def batches(cs, xs, ys, bs):
        out_list = []
        for s in range(0, len(ys), bs):
            out_list.append(
                (
                    {"categorical": cs[s : s + bs], "vector": xs[s : s + bs]},
                    ys[s : s + bs],
                )
            )
        return out_list

    train_b, valid_b = batches(c, x, y, 4), batches(cv, xv, yv, 4)
    lr, lr_darts, wd = 1e-3, 1e-3, 1e-6
    opt = torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=wd)
    opt_model = torch.optim.Adam(
        params=[p for n, p in model.named_parameters() if "controller" not in n],
        lr=lr,
        weight_decay=wd,
    )
    opt_darts = torch.optim.Adam(
        params=[p for n, p in model.named_parameters() if "controller" in n],
        lr=lr_darts,
        weight_decay=wd,
    )
    criterion = torch.nn.BCELoss()

    model.stage = 0
    train(
        model,
        torch.device("cpu"),
        opt,
        opt_model,
        opt_darts,
        train_b,
        valid_b,
        criterion,
        100,
        True,
        2,
    )
    after_pre = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.stage = 1
    train(
        model,
        torch.device("cpu"),
        opt,
        opt_model,
        opt_darts,
        train_b,
        valid_b,
        criterion,
        100,
        True,
        2,
    )
    after_search = {k: v.detach().clone() for k, v in model.state_dict().items()}

    arrays = {
        "c": c.numpy(),
        "x": x.numpy(),
        "y": y.numpy(),
        "cv": cv.numpy(),
        "xv": xv.numpy(),
        "yv": yv.numpy(),
    }
    for prefix, state in (("init", init), ("pre", after_pre), ("search", after_search)):
        for k, v in state.items():
            arrays[f"{prefix}/{k}"] = v.numpy()
    np.savez(out / "train_step_cat.npz", **arrays)


def write_evaluation(out: Path, official: Path) -> None:
    """Official `test` (AUC, log-loss, masks) and sklearn metrics on hand-made cases."""
    from profiler.AdaFS.model import AdaFS_hard
    from profiler.train_fs import test
    from sklearn.metrics import log_loss, roc_auc_score

    cases = [
        {"y": [0, 1, 1, 0, 1], "p": [0.2, 0.8, 0.8, 0.5, 0.1]},
        {"y": [1, 0, 1, 0], "p": [0.9, 0.9, 0.1, 0.1]},
        {"y": [0, 1, 0, 1, 1, 0], "p": [0.0, 1.0, 0.3, 0.7, 0.0, 1.0]},
        {"y": [1, 1, 0], "p": [0.3, 0.6, 0.6]},
    ]
    metric_cases = []
    for c in cases:
        metric_cases.append(
            {
                "y": c["y"],
                "p": c["p"],
                "auc": float(roc_auc_score(c["y"], c["p"])),
                "logloss": float(log_loss(c["y"], c["p"])),
            }
        )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single_class_auc = float(roc_auc_score([1, 1, 1], [0.1, 0.2, 0.3]))

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=4, useWeight=True, reWeight=True
    )
    torch.manual_seed(41)
    model = AdaFS_hard(
        args,
        categorical_features=["c1", "c2"],
        vector_features=[f"v{i}" for i in range(6)],
        categorical_field_dims=[5, 4],
        vector_input_dim=5,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    model.stage = 1
    gen = torch.Generator().manual_seed(42)
    n = 10
    cat = torch.stack(
        [
            torch.randint(0, 5, (n,), generator=gen),
            torch.randint(0, 4, (n,), generator=gen),
        ],
        dim=1,
    ).float()
    vec = torch.randn(n, 6, 5, generator=gen)
    y = torch.tensor([1, 0, 1, 0, 0, 1, 1, 0, 1, 0]).float()
    loader = [
        ({"categorical": cat[s : s + 4], "vector": vec[s : s + 4]}, y[s : s + 4])
        for s in range(0, n, 4)
    ]
    auc, logloss, _, masks = test(model, loader, torch.device("cpu"))

    arrays = {f"state/{k}": v.detach().numpy() for k, v in model.state_dict().items()}
    arrays["cat"], arrays["vec"], arrays["y"] = cat.numpy(), vec.numpy(), y.numpy()
    arrays["masks"] = masks.numpy()
    np.savez(out / "evaluation.npz", **arrays)
    result = {
        "metric_cases": metric_cases,
        "single_class_auc": single_class_auc,  # NaN: sklearn warns, does not raise
        "official_test": {
            "auc": float(auc),
            "logloss": float(logloss),
            "batch_size": 4,
        },
    }
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))


def write_ablation(out: Path, official: Path) -> None:
    """Rerank prompts under the official ablations, with Python's global RNG seeded.

    `build_rerank_info` draws from the global `random` module in two phases: first
    one `random.choice` per item for subjective `random`, over history plus
    candidates (unique, in order); then `random.sample` for objective `random`, once
    per described item (history, then candidates). The package replays the same
    phases with a seeded `random.Random`.
    """
    import random as pyrandom

    from reranking.prompt_builder import build_rerank_prompt

    template = (official / "prompts" / "rerank.txt").read_text(encoding="utf-8")
    template = template.replace("{dataset_domain}", "Video Games")
    sample = {
        "user_id": "U1",
        "history": ["A1", "A2", "A3"],
        "candidates": ["C1", "C2", "C3"],
    }
    objective_rows = [
        {"parent_asin": "A1", "Brand": "Acme", "Color": "red", "Material": "clay"},
        {"parent_asin": "A2", "Brand": "Bolt", "Color": "blue", "Material": None},
        {"parent_asin": "A3", "Brand": "Acme", "Color": "green", "Material": "wood"},
        {"parent_asin": "C1", "Brand": "Zed", "Color": "black", "Material": "steel"},
        {"parent_asin": "C2", "Brand": "Zed", "Color": "white", "Material": None},
        {"parent_asin": "C3", "Brand": "Bolt", "Color": None, "Material": "glass"},
    ]
    objective = pd.DataFrame(objective_rows)
    meta_rows = [
        {
            "parent_asin": a,
            "title": t,
            "price": p,
            "average_rating": r,
            "rating_number": n,
        }
        for a, t, p, r, n in [
            ("A1", "Alpha", 10.5, 4.0, 120),
            ("A2", "Beta", 20.0, 3.5, 7),
            ("A3", "Gamma", 5.25, 4.5, 99),
            ("C1", "Cee One", 9.0, 4.0, 10),
            ("C2", "Cee Two", 8.0, 3.0, 11),
            ("C3", "Cee Three", 7.0, 2.5, 12),
        ]
    ]
    meta = pd.DataFrame(meta_rows)
    subjective_rows = [
        {
            "parent_asin": "A1",
            "ID": "s1",
            "name": "fun",
            "description": "playful",
            "embedding": [1.0, 0.0],
            "related_feature": ["Color", "price"],
        },
        {
            "parent_asin": "A1",
            "ID": "s2",
            "name": "calm",
            "description": "quiet",
            "embedding": [0.0, 1.0],
            "related_feature": ["Material"],
        },
        {
            "parent_asin": "A3",
            "ID": "s4",
            "name": "warm",
            "description": "cosy",
            "embedding": [0.5, 0.5],
            "related_feature": [],
        },
        {
            "parent_asin": "C1",
            "ID": "s3",
            "name": "bold",
            "description": "loud",
            "embedding": [0.6, 0.6],
            "related_feature": ["Brand"],
        },
        {
            "parent_asin": "C1",
            "ID": "s5",
            "name": "fast",
            "description": "quick",
            "embedding": [0.1, 0.9],
            "related_feature": [],
        },
    ]
    subjective = pd.DataFrame(subjective_rows)
    users = pd.DataFrame([{"user_id": "U1", "embedding": [0.9, 0.2]}])
    masks = {
        "U1": {
            "A1": ["Brand"],
            "A2": ["Brand", "Color", "price"],
            "C1": ["Color"],
            "C2": [],
            "C3": ["Color", "Brand"],
        }
    }
    raw_meta = {"A1": "raw text for A1", "C3": "raw text for C3"}
    configs = [
        {
            "name": "selection_objforsub",
            "objective": "selection",
            "subjective": "selection",
            "obj_for_sub": True,
            "seed": 0,
        },
        {
            "name": "random_random",
            "objective": "random",
            "subjective": "random",
            "obj_for_sub": False,
            "seed": 7,
        },
        {
            "name": "all_all",
            "objective": "all",
            "subjective": "all",
            "obj_for_sub": False,
            "seed": 0,
        },
        {
            "name": "raw_selection",
            "objective": "raw",
            "subjective": "selection",
            "obj_for_sub": False,
            "seed": 0,
        },
        {
            "name": "random_selection",
            "objective": "random",
            "subjective": "selection",
            "obj_for_sub": False,
            "seed": 3,
        },
    ]
    results = []
    for cfg in configs:
        pyrandom.seed(cfg["seed"])
        prompt, titles = build_rerank_prompt(
            sample,
            subjective,
            objective,
            users,
            masks,
            template,
            meta,
            user_profile_text="Likes playful games",
            obj_for_sub=cfg["obj_for_sub"],
            objective_ablation=cfg["objective"],
            subjective_ablation=cfg["subjective"],
            raw_meta_lookup=raw_meta,
        )
        results.append({**cfg, "prompt": prompt, "titles": titles})
    oracle = {
        "template": template,
        "user_profile_text": "Likes playful games",
        "sample": sample,
        "objective_rows": objective_rows,
        "meta_rows": meta_rows,
        "subjective_rows": subjective_rows,
        "users": {"U1": [0.9, 0.2]},
        "masks": masks,
        "raw_meta": raw_meta,
        "configs": results,
    }
    (out / "ablation.json").write_text(json.dumps(oracle, indent=2, ensure_ascii=False))


def write_selection(out: Path, official: Path) -> None:
    """Text-feature encoding and `select_objectives` from the official code.

    The encoder is a stub with the same `encode` signature as BGE-M3. The
    AdaFS model is the official `AdaFS_hard` with a seeded init, switched to
    search stage so that the controller mask is returned. Its state dict is
    stored so the package model can load the same weights.
    """
    from profiler.AdaFS.model import AdaFS_hard
    from profiler.preprocess import _encode_text_feature_list, get_null_text_embedding
    from refinement.construct_history import select_objectives

    class Encoder:
        def encode(self, texts, **kw):
            vecs = [[float(len(t)), float(sum(map(ord, t)) % 97), 1.0] for t in texts]
            return {"dense_vecs": np.array(vecs, dtype=np.float32)}

    enc = Encoder()
    no_info = get_null_text_embedding(enc)
    text_cases = {}
    for name, raw in {
        "mixed": ["Action", None, "Puzzle", "Action"],
        "all_none": [None, None],
        "numbers": [3, "Board", 2.5],
    }.items():
        vecs = _encode_text_feature_list(raw, enc, no_info)
        text_cases[name] = {
            "raw": [None if r is None else str(r) for r in raw],
            "vectors": [[float(x) for x in np.asarray(v)] for v in vecs],
        }
    text_cases["no_info"] = [float(x) for x in no_info]

    args = SimpleNamespace(
        dropout=0.0, controller=True, useBN=True, k=2, useWeight=True, reWeight=True
    )
    cat_names = ["user_id", "parent_asin", "average_rating", "rating_number", "price"]
    vec_names = ["user_profile", "Genre", "main_category", "store"]
    item_vec = ["Genre", "main_category", "store"]
    item_cat = ["average_rating", "rating_number", "price"]
    cat_dims = [3, 4, 5, 6, 4]
    torch.manual_seed(51)
    model = AdaFS_hard(
        args=args,
        categorical_features=cat_names,
        vector_features=vec_names,
        categorical_field_dims=cat_dims,
        vector_input_dim=3,
        embed_dim=16,
        mlp_dims=[64, 16],
        device=torch.device("cpu"),
    )
    model.stage = 1
    model.eval()

    gen = np.random.default_rng(3)
    items = {"I1": (2, 1, 3), "I2": (0, 4, 1), "I3": (3, 2, 0), "I4": (1, 3, 2)}
    encoded_rows = []
    for asin, (ar, rn, pr) in items.items():
        encoded_rows.append(
            {
                "parent_asin": asin,
                "Genre": gen.normal(size=3).astype(np.float32),
                "main_category": gen.normal(size=3).astype(np.float32),
                "store": gen.normal(size=3).astype(np.float32),
                "average_rating": ar,
                "rating_number": rn,
                "price": pr,
            }
        )
    users = ["U1", "U2", "U3"]
    user_emb = {u: gen.normal(size=3).astype(np.float32).tolist() for u in users}
    user_profiles = pd.DataFrame(
        [{"user_id": u, "embedding": user_emb[u]} for u in users]
    )
    # Duplicate (U1, I1) and a missing ASIN (I9) exercise dedup and the skip path.
    pairs = [
        ("U1", "I1"),
        ("U1", "I2"),
        ("U2", "I3"),
        ("U3", "I4"),
        ("U3", "I2"),
        ("U2", "I1"),
        ("U1", "I1"),
        ("U3", "I9"),
    ]
    pu = [p[0] for p in pairs]
    pi = [p[1] for p in pairs]
    selected = select_objectives(
        model,
        torch.device("cpu"),
        pu,
        pi,
        pd.DataFrame(encoded_rows),
        user_profiles,
        vec_names,
        cat_names,
        item_vec,
        item_cat,
    )
    oracle = {
        "text_cases": text_cases,
        "categorical_names": cat_names,
        "vector_names": vec_names,
        "item_vector_names": item_vec,
        "item_categorical_names": item_cat,
        "categorical_dims": cat_dims,
        "encoded_rows": [
            {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
            for r in encoded_rows
        ],
        "user_profiles": user_emb,
        "pairs": [list(p) for p in pairs],
        "selected": selected,
    }
    text = json.dumps(oracle, indent=2, ensure_ascii=False)
    (out / "selection.json").write_text(text)
    state = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    np.savez(out / "selection.npz", **state)


def write_split(out: Path, official: Path) -> None:
    """Leave-two-out split and negative sampling (official `profiler/main.py`).

    `construct_dataset` loads BGE-M3, so the split lines are copied from it.
    `add_negative_samples` is called as it is. The official pool is built
    from a Python set, so its order depends on hash seeds. Here each pool is
    sorted, and the global `random` is seeded, so the package's sorted pool
    with `random.Random(seed)` gives the same draws.
    """
    from profiler.main import add_negative_samples

    rows = [
        (u, a, t)
        for u, a, t in [
            ("U1", "A1", 10),
            ("U1", "A2", 20),
            ("U1", "A3", 30),
            ("U1", "A4", 40),
            ("U2", "A2", 5),
            ("U2", "A5", 6),
            ("U2", "A1", 7),
            ("U3", "A3", 1),
            ("U3", "A5", 2),
            ("U4", "A4", 9),
            ("U4", "A6", 8),
            ("U4", "A1", 3),
            ("U4", "A2", 4),
            ("U4", "A3", 11),
            ("U4", "A5", 12),
        ]
    ]
    interactions = pd.DataFrame(rows, columns=["user_id", "parent_asin", "timestamp"])

    interactions_df = interactions.sort_values(["user_id", "timestamp"])
    interactions_df["rank"] = interactions_df.groupby("user_id").cumcount(
        ascending=False
    )
    test_df = interactions_df[interactions_df["rank"] == 0].drop(
        ["rank", "timestamp"], axis=1
    )
    valid_df = interactions_df[interactions_df["rank"] == 1].drop(
        ["rank", "timestamp"], axis=1
    )
    train_df = interactions_df[interactions_df["rank"] >= 2].drop(
        ["rank", "timestamp"], axis=1
    )

    unique_items = set(interactions_df["parent_asin"].unique())
    pool = {}
    for user in interactions_df["user_id"].unique():
        user_items = set(
            interactions_df[interactions_df["user_id"] == user]["parent_asin"]
        )
        pool[user] = sorted(unique_items - user_items)

    n_neg = 2
    random.seed(123)
    train_out = add_negative_samples(train_df, pool, n_neg)
    valid_out = add_negative_samples(valid_df, pool, n_neg)
    test_out = add_negative_samples(test_df, pool, n_neg)

    user_id_to_int = {u: i for i, u in enumerate(interactions_df["user_id"].unique())}
    asin_to_int = {a: i for i, a in enumerate(interactions_df["parent_asin"].unique())}

    def records(df):
        return [
            {
                "user_id": str(r.user_id),
                "parent_asin": str(r.parent_asin),
                "label": int(r.label),
            }
            for r in df.itertuples(index=False)
        ]

    oracle = {
        "interactions": [
            {"user_id": u, "parent_asin": a, "timestamp": t} for u, a, t in rows
        ],
        "n_neg_per_pos": n_neg,
        "seed": 123,
        "pool": pool,
        "train": records(train_out),
        "valid": records(valid_out),
        "test": records(test_out),
        "user_id_to_int": user_id_to_int,
        "parent_asin_to_int": asin_to_int,
    }
    (out / "split.json").write_text(json.dumps(oracle, indent=2, ensure_ascii=False))


BGE_TEXTS = [
    "No information",
    "Wireless noise-cancelling headphones with a 30-hour battery.",
    "Stainless steel",
    "The strap broke after two weeks, but the sound is great.",
    "Board game for 2-4 players, ages 8 and up",
    "Prefers lightweight, durable materials and neutral colors.",
    "빠른 배송, 포장 상태 좋아요.",
    "12.5",
]


def write_bge_embeddings(out: Path) -> None:
    """Dense BGE-M3 vectors from the official `BGEM3FlagModel`.

    The model is built as in `profiler/main.py` (`use_fp16=True`) and called as
    in `profiler/preprocess.py` (`batch_size=24, max_length=2048`). On CPU,
    `FlagEmbedding` turns fp16 off by itself, so the vectors are fp32; the
    effective setting is stored as `use_fp16_effective`.
    """
    from FlagEmbedding import BGEM3FlagModel

    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, devices="cpu")
    dense = model.encode(BGE_TEXTS, batch_size=24, max_length=2048)["dense_vecs"]
    np.savez(
        out / "bge_dense.npz",
        texts=np.array(BGE_TEXTS),
        dense_vecs=np.asarray(dense, dtype=np.float32),
        use_fp16_requested=np.array(True),
        use_fp16_effective=np.array(bool(model.use_fp16)),
    )


def write_key_discovery(out: Path, official: Path) -> None:
    """Key discovery end to end, with BGE-M3 and the LLM stubbed.

    `BGEM3FlagModel` and `ask_prompts` are replaced inside the official module,
    so `initialize_key_per_cluster` runs unchanged: KMeans, the chunked candidate
    prompts, and the iterative merges. Every call is recorded in order, with its
    prompts and answers, so the package can replay them.
    """
    import re
    import tempfile
    import zlib

    import extraction.objective_profile as objective_mod
    from extraction.objective_profile import initialize_key_per_cluster
    from utils.process_string import strip_markdown_code_fences

    domain = "Video Games"
    descriptions = [
        json.dumps(
            {
                "title": f"Item {i}",
                "features": [f"feature {i % 5}"],
                "description": f"text {i} " * (1 + i % 4),
            }
        )
        for i in range(60)
    ]
    descriptions[7] = descriptions[7] + "x" * 3000  # past the 2869-char cut

    def vector(text: str) -> np.ndarray:
        rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
        return rng.normal(size=8).astype(np.float32)

    class FakeBGE:
        """Fixed vector per text, in place of BGE-M3."""

        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts, batch_size=None, max_length=None):
            return {"dense_vecs": np.stack([vector(t) for t in texts])}

    def fake_answer(prompt: str) -> str:
        # Merge prompts contain earlier answers, so they name the keys they merge.
        names = sorted(set(re.findall(r"Key \d", prompt)))
        if not names:  # a candidate prompt: pick one key by hash
            names = [f"Key {zlib.crc32(prompt.encode('utf-8')) % 6}"]
        features = [
            {
                "feature_name": n,
                "feature_description": f"values of {n}",
                "reason_of_importance": "stub",
            }
            for n in names
        ]
        text = json.dumps({"features": features}, indent=2)
        if zlib.crc32(prompt.encode("utf-8")) % 3 == 0:
            text = "```json\n" + text + "\n```"  # some answers come fenced
        return text

    calls: list[dict] = []

    def fake_ask(client, prompts, *args, **kwargs):
        answers = [fake_answer(p) for p in prompts]
        calls.append({"prompts": list(prompts), "answers": answers})
        return answers

    original = (objective_mod.BGEM3FlagModel, objective_mod.ask_prompts)
    objective_mod.BGEM3FlagModel = FakeBGE
    objective_mod.ask_prompts = fake_ask
    try:
        with tempfile.TemporaryDirectory() as tmp:
            paths = {
                "feature_init_prompt_path": str(
                    official / "prompts" / "explore-keys.txt"
                ),
                "feature_agg_prompt_path": str(
                    official / "prompts" / "reassess-merge.txt"
                ),
                "domain_specific_key_save_path": str(Path(tmp) / "final_keys.json"),
            }
            labels = objective_mod.cluster_items(
                descriptions, paths, "0", n_clusters=20
            )
            final = initialize_key_per_cluster(
                None, domain, descriptions, paths, "0", max_chunk_size=4
            )
            init_template = Path(paths["feature_init_prompt_path"]).read_text(
                encoding="utf-8"
            )
            reduce_template = Path(paths["feature_agg_prompt_path"]).read_text(
                encoding="utf-8"
            )
    finally:
        objective_mod.BGEM3FlagModel, objective_mod.ask_prompts = original

    embeddings = np.stack([vector(d) for d in descriptions])
    oracle = {
        "dataset_domain": domain,
        "n_clusters": 20,
        "max_chunk_size": 4,
        "descriptions": descriptions,
        "embeddings": embeddings.tolist(),
        "cluster_labels": [int(x) for x in labels],
        "init_template": init_template,
        "reduce_template": reduce_template,
        "calls": calls,
        "final_answer": final,
        "features": json.loads(strip_markdown_code_fences(final)),
    }
    (out / "key_discovery.json").write_text(
        json.dumps(oracle, indent=2, ensure_ascii=False)
    )


def write_item_profiles(out: Path, official: Path) -> None:
    """Item subjective profiles: the official function with the LLM stubbed.

    `ask_prompts` is replaced in the official module, so prompt building, the
    grouping of aspects per item and the JSON parse run as in the official code.
    """
    import tempfile
    import zlib

    import extraction.subjective_profile as subj
    from extraction.subjective_profile import generate_subjective_profiles

    domain = "Video Games"
    asins = ["B2", "A1", "B2", "C3", "A1", "B2"]
    review_text = [
        ("great mug", "holds heat"),
        ("bad lid", "leaks"),
        ("cozy", "warm feel"),
        ("light cup", "easy to carry"),
        ("sturdy", "daily use"),
        ("plain", "fine"),
    ]
    reviews = pd.DataFrame(
        [
            {
                "parent_asin": a,
                "user_id": f"U{i}",
                "title": t,
                "text": x,
            }
            for i, (a, (t, x)) in enumerate(zip(asins, review_text, strict=True))
        ]
    )
    review_aspects = {i: f"aspect of review {i}" for i in range(len(asins))}
    objective_rows = [
        {
            "parent_asin": "A1",
            "Brand": "Acme",
            "Color": "red",
            "title": "Red Mug",
            "main_category": "Home",
            "average_rating": 4.5,
            "rating_number": 12,
            "price": 9.99,
            "store": "Acme",
        },
        {
            "parent_asin": "B2",
            "Brand": "Bolt",
            "Color": "blue",
            "title": "Blue Cup",
            "main_category": "Home",
            "average_rating": 3.5,
            "rating_number": 7,
            "price": 4.25,
            "store": "Cupco",
        },
        {
            "parent_asin": "C3",
            "Brand": "Zed",
            "Color": "green",
            "title": "Green Bowl",
            "main_category": "Kitchen",
            "average_rating": 4.0,
            "rating_number": 3,
            "price": 12.0,
            "store": "Bowlco",
        },
    ]
    # Every item has reviews. B2 comes first in the file, so sorting matters.

    def fake_answer(prompt: str) -> str:
        k = zlib.crc32(prompt.encode("utf-8")) % 3
        profiles = [
            {
                "ID": f"P{j + 1}",
                "Name": f"Trait {k}{j} é",
                "Description": "a stub trait",
                "Evidence_Rationale": "This profile is supported by the reviews.",
            }
            for j in range(k + 1)
        ]
        return json.dumps({"profiles": profiles})

    calls: list[dict] = []

    def fake_ask(client, prompts, *args, **kwargs):
        answers = [fake_answer(p) for p in prompts]
        calls.append({"prompts": list(prompts), "answers": answers})
        return answers

    original = subj.ask_prompts
    subj.ask_prompts = fake_ask
    try:
        with tempfile.TemporaryDirectory() as tmp:
            paths = {
                "subjective_profile_prompt_path": str(
                    official / "prompts" / "extract-sub.txt"
                ),
                "subjective_profiles_save_path": str(Path(tmp) / "subjective.json"),
            }
            profiles = generate_subjective_profiles(
                None,
                reviews.copy(),
                review_aspects,
                domain,
                pd.DataFrame(objective_rows),
                paths,
                chunk_size=8000,
            )
            template = Path(paths["subjective_profile_prompt_path"]).read_text(
                encoding="utf-8"
            )
    finally:
        subj.ask_prompts = original

    oracle = {
        "dataset_domain": domain,
        "chunk_size": 8000,
        "review_asins": asins,
        "review_aspects": [[i, a] for i, a in review_aspects.items()],
        "objective_rows": objective_rows,
        "template": template,
        "calls": calls,
        "profiles": profiles,
    }
    (out / "item_profiles.json").write_text(
        json.dumps(oracle, indent=2, ensure_ascii=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    load_official(args.official)
    args.out.mkdir(parents=True, exist_ok=True)

    write_metrics(args.out)
    write_rank_subjectives(args.out)
    write_adafs(args.out)
    write_rerank(args.out, args.official)
    write_extraction(args.out, args.official)
    write_aspects(args.out, args.official)
    write_user_profiles(args.out, args.official)
    write_train_step(args.out, args.official)
    write_categorical(args.out, args.official)
    write_adafs_categorical(args.out, args.official)
    write_train_step_categorical(args.out, args.official)
    write_evaluation(args.out, args.official)
    write_ablation(args.out, args.official)
    write_selection(args.out, args.official)
    write_split(args.out, args.official)
    write_bge_embeddings(args.out)
    write_key_discovery(args.out, args.official)
    write_item_profiles(args.out, args.official)

    meta = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "flagembedding": importlib.metadata.version("FlagEmbedding"),
        "transformers": importlib.metadata.version("transformers"),
        "device": "cpu",
        "files": sorted(p.name for p in args.out.iterdir() if p.name != "meta.json"),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(meta['files'])} files to {args.out}")


if __name__ == "__main__":
    main()
