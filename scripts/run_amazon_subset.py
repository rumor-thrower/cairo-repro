"""Draw a user subset from Amazon Reviews 2023 and run the profiler on it, with stubs.

Usage:
    PYTHONPATH=. python scripts/run_amazon_subset.py \
        --raw ~/data/amazon2023/raw --users 100 --seed 0 \
        --out ~/data/amazon2023/subset100

Users are drawn among those with at least `--min-interactions` reviews, with a
fixed seed. Their reviews and the metadata of the items they touched are written
to `--out`. The LLM and the embedder are the offline stubs, so the numbers show
the wiring works, not the quality of the profiles.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from cairo_repro.pipeline import PipelineConfig, Templates, run_profiler
from cairo_repro.stubs import HashEncoder, StubLLM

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
    args = ap.parse_args()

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
        templates=TEMPLATES,
        keys=("color", "material"),
        n_neg_per_pos=1,
        seed=args.seed,
        batch_size=256,
        chunk_size=16,
        pretrain_epochs=2,
        search_epochs=2,
    )
    interactions = reviews[["user_id", "parent_asin", "timestamp"]]
    result = run_profiler(interactions, meta, reviews, config, StubLLM(), HashEncoder())

    print(f"test AUC: {result.auc:.4f}  logloss: {result.logloss:.4f}")
    for h in result.history:
        print(
            f"stage {h['stage']}: loss {h['loss']:.4f}, valid AUC {h['valid_auc']:.4f}"
        )
    print(f"selected: {len(result.selected)} users with features for test pairs")


if __name__ == "__main__":
    main()
