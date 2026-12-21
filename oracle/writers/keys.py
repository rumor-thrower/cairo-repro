"""Oracles for key extraction and key discovery (LLM and BGE-M3 stubbed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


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
