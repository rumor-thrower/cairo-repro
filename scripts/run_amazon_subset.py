"""Draw a user subset from Amazon Reviews 2023 and run the profiler on it, with stubs.

Usage:
    PYTHONPATH=. python scripts/run_amazon_subset.py \
        --raw ~/data/amazon2023/raw --users 100 --seed 0 \
        --out ~/data/amazon2023/subset100

LLM: `--llm stub` (default) runs offline. `--llm openai` calls the OpenAI API
with the key from the `OPENAI_API_KEY` environment variable. Set it in your own
terminal, for example `export OPENAI_API_KEY=...`. The key is never a
command-line argument and is never printed. `--max-llm-calls` caps the total
calls across all stages. With `--llm openai`, `--prompts-dir` points at the
official `prompts/` folder, so the real templates are used.

Users are drawn among those with at least `--min-interactions` reviews, with a
fixed seed. Their reviews and the metadata of the items they touched are written
to `--out`. The LLM and the embedder are the offline stubs, so the numbers show
the wiring works, not the quality of the profiles.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from cairo_repro.key_discovery import discover_keys
from cairo_repro.pipeline import (
    PipelineConfig,
    Templates,
    config_with_keys,
    item_description,
    run_profiler,
)
from cairo_repro.stubs import HashEncoder, StubLLM

# Placeholder descriptions for the hand-picked test keys. Real keys come from
# key discovery, which is not ported yet.
KEY_DESCRIPTIONS = {
    "color": "the main color of the item",
    "material": "the main material the item is made of",
}


class Budget:
    """Counts prompts sent across all stages, shared by every wrapper."""

    def __init__(self, cap: int):
        self.cap = cap
        self.sent = 0


class CappedChat:
    """Wraps a chat model; stops the run once the shared budget is spent."""

    def __init__(self, inner, budget: Budget):
        self.inner = inner
        self.budget = budget

    def complete(
        self,
        prompts: list[str],
        metas: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[str | None]:
        b = self.budget
        if b.sent + len(prompts) > b.cap:
            raise RuntimeError(
                f"LLM call cap reached: {b.sent} sent, {len(prompts)} more "
                f"would exceed --max-llm-calls={b.cap}"
            )
        b.sent += len(prompts)
        return self.inner.complete(prompts, metas)


def build_llms(args: argparse.Namespace) -> dict[str, object]:
    """One chat model per stage. Extraction and aspects ask for JSON."""
    if args.llm == "stub":
        stub = StubLLM()
        return {
            "extraction": stub,
            "aspect": stub,
            "profile": stub,
            "key_discovery": stub,
            "subjective": stub,
        }
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit(
            "OPENAI_API_KEY is not set. Run `export OPENAI_API_KEY=...` in this "
            "terminal, then rerun."
        )
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("The openai package is needed for --llm openai: pip install openai")
    from cairo_repro.llm import OpenAIChat

    client = OpenAI()
    log = args.out / "llm_calls.jsonl"
    budget = Budget(args.max_llm_calls)
    common = dict(
        model=args.openai_model,
        store=args.store_openai_logs,
        call_log=log,
        run_id=args.run_id,
    )
    # Stage names match the pipeline's `Templates` fields, so log lines and
    # segment sources agree. The keys are the roles `main` looks up.
    stages = {
        "extraction": ("extraction", True),
        "aspect": ("aspect", True),
        "profile": ("user_profile", False),
        # Own log stages, so discovery and subjective calls are not counted as
        # extraction. Both ask for JSON, as the extraction stage does.
        "key_discovery": ("key_discovery", True),
        "subjective": ("subjective", True),
    }
    return {
        "budget": budget,
        **{
            role: CappedChat(
                OpenAIChat(client, json_object=json_obj, stage=stage, **common),
                budget,
            )
            for role, (stage, json_obj) in stages.items()
        },
    }


def load_templates(prompts_dir: Path | None) -> Templates:
    """Stub templates by default; the official `prompts/` files when given."""
    if prompts_dir is None:
        return TEMPLATES
    return Templates(
        extraction=(prompts_dir / "extract-obj.txt").read_text(),
        aspect=(prompts_dir / "extract-aspects.txt").read_text(),
        user_profile=(prompts_dir / "extract-user-profile.txt").read_text(),
    )


TEMPLATES = Templates(
    extraction="EXTRACT {dataset_domain} {item_description} {features}",
    aspect="ASPECT {dataset_domain} {review}",
    user_profile="PROFILE {dataset_domain} {review_extractions}",
)


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--category", default="Video_Games")
    ap.add_argument("--users", type=int, default=100)
    ap.add_argument("--min-interactions", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--llm", choices=["stub", "openai"], default="stub")
    ap.add_argument("--openai-model", default="gpt-4o-mini")
    ap.add_argument("--max-llm-calls", type=int, default=1200)
    ap.add_argument(
        "--prompts-dir",
        type=Path,
        help="official prompts/ folder (with --llm openai only)",
    )
    ap.add_argument(
        "--store-openai-logs",
        action="store_true",
        help="keep requests in OpenAI dashboard logs (OpenAI stores the prompts)",
    )
    ap.add_argument(
        "--discover",
        action="store_true",
        help="discover keys and make subjective traits (needs --llm openai and "
        "--prompts-dir with explore-keys, reassess-merge and extract-sub files)",
    )
    ap.add_argument(
        "--run-id",
        default=time.strftime("%Y%m%dT%H%M%S"),
        help="tag written to every LLM log line (default: start time)",
    )
    args = ap.parse_args()
    if args.prompts_dir and args.llm != "openai":
        sys.exit("--prompts-dir needs --llm openai: the stub matches its own templates")
    if args.discover:
        if args.llm != "openai" or args.prompts_dir is None:
            sys.exit("--discover needs --llm openai and --prompts-dir")
    templates = load_templates(args.prompts_dir)
    llms = build_llms(args)  # checks the key before the slow file passes

    reviews_path = args.raw / "review_categories" / f"{args.category}.jsonl"
    meta_path = args.raw / "meta_categories" / f"meta_{args.category}.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    for r in read_jsonl(reviews_path):
        counts[r["user_id"]] += 1
    eligible = sorted(u for u, c in counts.items() if c >= args.min_interactions)
    chosen = set(random.Random(args.seed).sample(eligible, args.users))
    print(f"eligible users: {len(eligible)}; chosen: {len(chosen)}")

    rows = [
        {k: r[k] for k in ("user_id", "parent_asin", "timestamp", "title", "text")}
        for r in read_jsonl(reviews_path)
        if r["user_id"] in chosen
    ]
    reviews = pd.DataFrame(rows)
    items = set(reviews["parent_asin"])
    meta = [m for m in read_jsonl(meta_path) if m["parent_asin"] in items]
    print(f"reviews: {len(reviews)}; items: {len(items)}; meta rows: {len(meta)}")

    reviews.to_json(args.out / "reviews.jsonl", orient="records", lines=True)
    with (args.out / "metadata.jsonl").open("w") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    config = PipelineConfig(
        dataset_domain=args.category.replace("_", " "),
        templates=templates,
        keys=tuple(KEY_DESCRIPTIONS),
        key_descriptions=KEY_DESCRIPTIONS,
        n_neg_per_pos=1,
        seed=args.seed,
        batch_size=256,
        chunk_size=16,
        pretrain_epochs=2,
        search_epochs=2,
    )
    subjective_llm = None
    if args.discover:
        dataset_domain = config.dataset_domain
        descriptions = [item_description(m) for m in meta]
        embeddings = HashEncoder().encode(descriptions)["dense_vecs"]
        final_answer = discover_keys(
            descriptions,
            embeddings,
            dataset_domain,
            (args.prompts_dir / "explore-keys.txt").read_text(),
            (args.prompts_dir / "reassess-merge.txt").read_text(),
            llms["key_discovery"].complete,
            n_clusters=min(20, len(descriptions)),
            seed=args.seed,
        )
        config = config_with_keys(config, final_answer)
        print(f"discovered keys: {list(config.keys)}")
        config = replace(
            config,
            templates=replace(
                config.templates,
                subjective=(args.prompts_dir / "extract-sub.txt").read_text(),
            ),
        )
        subjective_llm = llms["subjective"]

    interactions = reviews[["user_id", "parent_asin", "timestamp"]]
    result = run_profiler(
        interactions,
        meta,
        reviews,
        config,
        llms["aspect"],
        HashEncoder(),
        extraction_llm=llms["extraction"],
        aspect_llm=llms["aspect"],
        profile_llm=llms["profile"],
        subjective_llm=subjective_llm,
    )
    if "budget" in llms:
        print(f"LLM prompts sent: {llms['budget'].sent}")

    print(f"test AUC: {result.auc:.4f}  logloss: {result.logloss:.4f}")
    for h in result.history:
        print(
            f"stage {h['stage']}: loss {h['loss']:.4f}, valid AUC {h['valid_auc']:.4f}"
        )
    print(f"selected: {len(result.selected)} users with features for test pairs")


if __name__ == "__main__":
    main()
