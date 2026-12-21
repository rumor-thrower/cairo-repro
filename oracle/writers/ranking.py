"""Oracles for reranking metrics, rankings, prompts, ablations and selection."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch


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
