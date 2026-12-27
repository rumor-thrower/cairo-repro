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
to `--out`. `--llm` and `--embedder` pick the LLM and the embedder; the
defaults are offline stubs, so their numbers show wiring only.

After the profiler, the reranking stage runs once per user with a test pair
(stage `rerank`, same `--llm` switch, same `--max-llm-calls` cap). Its candidates
come from BPR-MF (`build_rerank_inputs`) and its traits from the profiler's subjective
profiles (`--discover`). The candidate rule is our own, so the numbers cannot be
compared with the paper's.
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

from cairo_repro.data.dataset import split_interactions
from cairo_repro.encoding.categorical import NUMERIC_FEATURES
from cairo_repro.output.artifacts import write_artifacts, write_rerank_artifact
from cairo_repro.output.events import EventLog
from cairo_repro.output.index import write_index
from cairo_repro.pipeline import (
    CATEGORICAL_ORDER,
    PipelineConfig,
    PipelineResult,
    Templates,
    config_with_keys,
    item_description,
    run_profiler,
    run_rerank,
)
from cairo_repro.profiling.key_discovery import KeyPrompts, discover_keys
from cairo_repro.rerank.bpr import fit_bpr, rerank_candidates
from cairo_repro.rerank.rerank import (
    Objectives,
    RerankInputs,
    RerankSample,
    subjectives_from_rows,
)
from cairo_repro.testing.stubs import HashEncoder, StubClient

# 19 negatives and the ground truth make 20 candidates, as the official prompt says.
RERANK_NEGATIVES = 19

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
    """One chat model per stage, each logging to `llm_calls.jsonl`.

    `--llm stub` goes through the same adapter with a stub client, so its log has
    the same lines as a real run. Only the real run is capped by `--max-llm-calls`.
    Extraction, aspects and reranking ask for JSON.
    """
    from cairo_repro.llm.adapter import OpenAIChat
    from cairo_repro.llm.replay import ReplayChat

    if args.llm == "replay":
        # Role -> log stage. The log names the profile stage `user_profile`.
        roles = {
            "extraction": "extraction",
            "aspect": "aspect",
            "profile": "user_profile",
            "rerank": "rerank",
            "key_discovery": "key_discovery",
            "subjective": "subjective",
        }
        return {
            role: ReplayChat(args.replay_log, stage) for role, stage in roles.items()
        }
    if args.llm == "stub":
        client, model, budget = StubClient(), "stub", None
    else:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            sys.exit(
                "OPENAI_API_KEY is not set. Run `export OPENAI_API_KEY=...` in this "
                "terminal, then rerun."
            )
        try:
            from openai import OpenAI
        except ImportError:
            sys.exit(
                "The openai package is needed for --llm openai: pip install openai"
            )
        client, model = OpenAI(), args.openai_model
        budget = Budget(args.max_llm_calls)

    log = args.out / "llm_calls.jsonl"
    common = dict(
        model=model,
        store=args.store_openai_logs,
        call_log=log,
        run_id=args.run_id,
        max_workers=args.max_workers,
    )
    # Stage names match the pipeline's `Templates` fields, so log lines and
    # segment sources agree. The keys are the roles `main` looks up.
    stages = {
        "extraction": ("extraction", True),
        "aspect": ("aspect", True),
        "profile": ("user_profile", False),
        "rerank": ("rerank", True),
        # Own log stages, so discovery and subjective calls are not counted as
        # extraction. Both ask for JSON, as the extraction stage does.
        "key_discovery": ("key_discovery", True),
        "subjective": ("subjective", True),
    }
    chats = {
        role: OpenAIChat(client, json_object=json_obj, stage=stage, **common)
        for role, (stage, json_obj) in stages.items()
    }
    if budget is None:
        return chats
    return {
        "budget": budget,
        **{role: CappedChat(chat, budget) for role, chat in chats.items()},
    }


def load_templates(prompts_dir: Path | None) -> Templates:
    """Stub templates by default; the official `prompts/` files when given."""
    if prompts_dir is None:
        return TEMPLATES
    return Templates(
        extraction=(prompts_dir / "extract-obj.txt").read_text(),
        aspect=(prompts_dir / "extract-aspects.txt").read_text(),
        user_profile=(prompts_dir / "extract-user-profile.txt").read_text(),
        rerank=(prompts_dir / "rerank.txt").read_text(),
    )


# The stub rerank prompt starts with "RERANK" (StubLLM relies on that) and ends
# with the candidate ids after "IDs:".
TEMPLATES = Templates(
    extraction="EXTRACT {dataset_domain} {item_description} {features}",
    aspect="ASPECT {dataset_domain} {review}",
    user_profile="PROFILE {dataset_domain} {review_extractions}",
    rerank=(
        "RERANK {dataset_domain}\nProfile: {user_profile}\n"
        "History:\n{history}\nCandidates:\n{candidates}\nIDs: {asin_list}"
    ),
)


def _embed(encoder, texts: list[str]) -> list[list[float]]:
    return encoder.encode(texts)["dense_vecs"].tolist() if texts else []


def build_rerank_inputs(
    interactions: pd.DataFrame,
    meta: Sequence[dict[str, Any]],
    result: PipelineResult,
    encoder,
    seed: int,
) -> tuple[list[RerankSample], dict[str, str], RerankInputs, int]:
    """Candidates from BPR-MF and the subjective traits of the profiler run.

    The candidates are a reproduction-side choice (see the design doc, O5), so the
    numbers cannot be compared with the paper's. The rules:
      * Ground truth: each user's last interaction, the test pair as in
        `split_interactions`. History: the user's earlier interactions, in order.
      * Candidates: BPR-MF is trained on the training split only (`fit_bpr`).
        The candidates are the ground truth plus 19 items drawn with
        `random.Random(seed)` from the top-50 unobserved items of that model
        (`rerank_candidates`). "Observed" means any interaction of the user, as
        in the official sample. The list is then shuffled. Users without enough
        such items, or without training rows, are skipped.
      * Traits: the subjective profiles of `result.subjective` (made when the
        profiler runs with `--discover`), with the embeddings the profiler gave
        them. Without `--discover` there are none, and no trait line is shown.
        The user's embedding comes from the same encoder as the profiles.
      * Masks: the profiler's selection, which covers test pairs only. Other
        items therefore show their title alone.

    Returns `(samples, gold, inputs, skipped_users)`.
    """
    known = {m["parent_asin"] for m in meta}
    interactions = interactions[interactions["parent_asin"].isin(known)]
    train, _, _ = split_interactions(interactions)
    items = sorted(known)
    bpr = fit_bpr(train, items, seed=seed)
    rng = random.Random(seed)
    samples: list[RerankSample] = []
    gold: dict[str, str] = {}
    skipped = 0
    for user, frame in interactions.sort_values(["user_id", "timestamp"]).groupby(
        "user_id", sort=True
    ):
        *history, target = frame["parent_asin"].tolist()
        if user not in bpr:
            skipped += 1
            continue
        candidates = rerank_candidates(
            bpr,
            user,
            set(frame["parent_asin"]),
            target,
            rng,
            n_negatives=RERANK_NEGATIVES,
        )
        if candidates is None:
            skipped += 1
            continue
        samples.append(RerankSample(user, history, candidates))
        gold[user] = target

    subjectives = subjectives_from_rows(result.subjective)
    if not subjectives:
        print(
            "warning: no subjective traits (run with --discover); reranking prompts "
            "will carry no trait lines"
        )
    users = list(result.profile_trace.texts)
    user_vecs = _embed(encoder, [result.profile_trace.texts[u] for u in users])
    columns = sorted({k for o in result.objectives for k in o} - {"parent_asin"})
    inputs = RerankInputs(
        subjectives=subjectives,
        objectives=Objectives(
            columns=columns,
            rows={o["parent_asin"]: o for o in result.objectives},
        ),
        masks=result.selected,
        user_embeddings=dict(zip(users, user_vecs, strict=True)),
        item_meta={m["parent_asin"]: m for m in meta},
    )
    return samples, gold, inputs, skipped


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--category", default="Video_Games")
    ap.add_argument("--users", type=int, default=100)
    ap.add_argument("--min-interactions", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--llm",
        choices=["stub", "openai", "replay"],
        default="stub",
        help="replay answers from --replay-log without calling any API",
    )
    ap.add_argument(
        "--replay-log",
        type=Path,
        help="llm_calls.jsonl of an earlier run (with --llm replay)",
    )
    ap.add_argument(
        "--save-index",
        type=Path,
        help="write the offline index (model, encoded items, traits, candidates) here",
    )
    ap.add_argument(
        "--embedder",
        choices=["stub", "bge"],
        default="stub",
        help="bge needs requirements-embed.txt and the cached BAAI/bge-m3 model",
    )
    ap.add_argument("--openai-model", default="gpt-4o-mini")
    ap.add_argument("--max-llm-calls", type=int, default=1200)
    ap.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="concurrent requests per stage call (answers keep prompt order; "
        "default 1 = sequential)",
    )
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
    return ap


def main() -> None:
    args = _build_parser().parse_args()
    if args.prompts_dir and args.llm == "stub":
        sys.exit("--prompts-dir needs --llm openai or replay (the stub has its own)")
    if args.discover:
        if args.llm not in ("openai", "replay") or args.prompts_dir is None:
            sys.exit("--discover needs --llm openai (or replay) and --prompts-dir")
    if (args.llm == "replay") != (args.replay_log is not None):
        sys.exit("--llm replay needs --replay-log, and only replay takes it")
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

    events = EventLog(args.out / "events.jsonl", args.run_id)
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
        descriptions = [item_description(m) for m in meta]
        embeddings = HashEncoder().encode(descriptions)["dense_vecs"]
        ask_key = llms["key_discovery"]
        final_answer = discover_keys(
            descriptions,
            embeddings,
            KeyPrompts(
                dataset_domain=config.dataset_domain,
                init_template=(args.prompts_dir / "explore-keys.txt").read_text(),
                reduce_template=(args.prompts_dir / "reassess-merge.txt").read_text(),
            ),
            lambda prompts: ask_key.complete(prompts, [{} for _ in prompts]),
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
    if args.embedder == "bge":
        from cairo_repro.encoding.embedding import BGEM3Embedder

        encoder = BGEM3Embedder()
    else:
        encoder = HashEncoder()
    result = run_profiler(
        interactions,
        meta,
        reviews,
        config,
        llms["aspect"],
        encoder,
        extraction_llm=llms["extraction"],
        aspect_llm=llms["aspect"],
        profile_llm=llms["profile"],
        subjective_llm=subjective_llm,
        events=events,
    )
    artifacts = write_artifacts(result, reviews, args.out)
    print(f"artifacts: {artifacts}")

    samples, gold, rerank_inputs, skipped = build_rerank_inputs(
        interactions, meta, result, encoder, args.seed
    )
    rerank = run_rerank(
        samples,
        gold,
        rerank_inputs,
        config,
        llms["rerank"],
        profiles=result.profile_trace.texts,
        events=events,
    )
    rerank_path = write_rerank_artifact(rerank, args.out)
    if args.save_index:
        vec_dim = len(result.user_profiles["embedding"].iloc[0])
        index_path = write_index(
            args.save_index,
            model=result.model,
            model_args={
                "num_vec": len(result.vector_names),
                "vector_input_dim": vec_dim,
                "embed_dim": config.embed_dim,
                "mlp_dims": list(config.mlp_dims),
                "k": config.k,
                "dropout": config.dropout,
                "controller": True,
                "categorical_field_dims": list(result.categorical_dims),
            },
            items=result.items,
            user_profiles=result.user_profiles,
            numeric_names=list(NUMERIC_FEATURES),
            categorical_order=list(CATEGORICAL_ORDER),
            vector_names=result.vector_names,
            objectives=result.objectives,
            subjectives=result.subjective,
            inputs=rerank_inputs,
            samples=samples,
            gold=gold,
            profiles=result.profile_trace.texts,
            rerank_rows=rerank.rows,
            run_info={
                "run_id": args.run_id,
                "seed": args.seed,
                "category": args.category,
                "users": args.users,
                "llm": args.llm,
                "embedder": args.embedder,
                "discover": args.discover,
                "keys": list(config.keys),
            },
        )
        print(f"offline index: {index_path}")
    statuses = Counter(row["status"] for row in rerank.rows)
    print(
        f"rerank: {len(samples)} users ranked, {skipped} skipped (too few "
        f"unobserved items); statuses {dict(statuses)}; artifact: {rerank_path}"
    )
    print(f"rerank metrics (own BPR-MF candidates, not the paper's): {rerank.metrics}")
    kinds = Counter()
    if events.path is not None and events.path.exists():
        kinds = Counter(json.loads(line)["kind"] for line in events.path.open())
    print(f"events: {dict(kinds) or 'none'}")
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
