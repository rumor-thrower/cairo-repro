"""Oracles for review aspects, user profiles and item subjective profiles."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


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
