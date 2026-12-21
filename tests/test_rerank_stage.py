"""The reranking stage with a scripted LLM: answers, failures, and the log/event rows.

Each user's answer is fixed in advance, so the tests check the stage's handling of
each answer kind (normal, None, broken, ground truth left out), not the model.
"""

import json
import math

import pytest

from cairo_repro.events import EventLog
from cairo_repro.pipeline import PipelineConfig, Templates, run_rerank
from cairo_repro.rerank import Objectives, RerankInputs, RerankSample

RERANK = (
    "Domain: {dataset_domain}\nProfile: {user_profile}\n"
    "History:\n{history}\nCandidates:\n{candidates}\nIDs: {asin_list}"
)


class ScriptedLLM:
    """Returns the answer set for each user (by `meta["user_id"]`)."""

    def __init__(self, answers):
        self.answers = answers
        self.prompts: list[str] = []
        self.metas: list[dict] = []

    def complete(self, prompts, metas=None):
        self.prompts.extend(prompts)
        self.metas.extend(metas)
        return [self.answers[m["user_id"]] for m in metas]


def _ranking(order):
    entries = [{"rank": i + 1, "asin": a, "evidence": "x"} for i, a in enumerate(order)]
    return json.dumps({"ranking": entries})


def _config():
    return PipelineConfig(
        dataset_domain="Video Games",
        templates=Templates(extraction="", aspect="", user_profile="", rerank=RERANK),
        keys=(),
        chunk_size=2,
    )


def _inputs():
    return RerankInputs(
        subjectives=[],
        objectives=Objectives(columns=["color"], rows={"H1": {"color": "red"}}),
        masks={"U1": {"C1": ["color"]}},
        user_embeddings={},
        item_meta={a: {"title": f"title {a}"} for a in ("H1", "H2", "C1", "C2", "C3")},
    )


def _samples():
    return [
        RerankSample("U1", ["H1", "H2"], ["C1", "C2", "C3"]),
        RerankSample("U2", ["H1"], ["C1", "C2", "C3"]),
    ]


GOLD = {"U1": "C2", "U2": "C1"}
PROFILES = {"U1": "likes red things"}


def _run(answers, tmp_path=None, **kwargs):
    events = EventLog(tmp_path / "events.jsonl", "run-1") if tmp_path else None
    llm = ScriptedLLM(answers)
    result = run_rerank(
        _samples(),
        GOLD,
        _inputs(),
        _config(),
        llm,
        profiles=PROFILES,
        events=events,
        **kwargs,
    )
    return result, llm


def _row(result, user):
    return next(r for r in result.rows if r["user_id"] == user)


def test_normal_answers_give_ranks_and_metrics():
    answers = {
        "U1": _ranking(["C1", "C2", "C3"]),  # gt C2 at rank 2
        "U2": _ranking(["C1", "C3", "C2"]),  # gt C1 at rank 1
    }
    result, _ = _run(answers)

    u1 = _row(result, "U1")
    assert u1["status"] == "ok"
    assert u1["gt_rank"] == 2
    assert u1["gt_listed"] is True
    assert u1["ranking"] == ["C1", "C2", "C3"]
    assert u1["shown_order"] == ["C1", "C2", "C3"]
    assert u1["metrics"]["Recall@5"] == 1.0
    assert u1["metrics"]["nDCG@5"] == pytest.approx(1 / math.log2(3))

    assert _row(result, "U2")["gt_rank"] == 1
    # Aggregate over the two users: ranks 2 and 1.
    assert result.metrics["nDCG@5"] == pytest.approx((1 / math.log2(3) + 1) / 2)
    assert result.metrics["Recall@10"] == 1.0


def test_none_answer_is_call_failed_and_left_out_of_metrics(tmp_path):
    answers = {"U1": None, "U2": _ranking(["C1", "C2", "C3"])}
    result, _ = _run(answers, tmp_path)

    failed = _row(result, "U1")
    assert failed["status"] == "call_failed"
    assert failed["gt_rank"] is None and failed["metrics"] is None
    assert failed["ranking"] == []
    # Only U2 counts, so the averages are U2's alone.
    assert result.metrics["Recall@5"] == 1.0

    events = [
        json.loads(x) for x in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert events == [
        {
            "time": events[0]["time"],
            "run_id": "run-1",
            "stage": "rerank",
            "kind": "call_failed",
            "user_id": "U1",
            "gt_asin": "C2",
        }
    ]


def test_broken_ranking_is_unparseable_and_logged(tmp_path):
    answers = {"U1": "this is not json", "U2": json.dumps({"ranking": "nope"})}
    result, _ = _run(answers, tmp_path)

    assert _row(result, "U1")["status"] == "unparseable"
    assert _row(result, "U2")["status"] == "unparseable"
    assert result.metrics == {}
    kinds = [
        json.loads(x)["kind"]
        for x in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert kinds == ["unparseable", "unparseable"]


def test_ground_truth_left_out_gets_the_last_rank():
    # U1's gt C2 is missing from the ranking; the other two candidates are listed.
    answers = {"U1": _ranking(["C3", "C1"]), "U2": _ranking(["C1", "C2", "C3"])}
    result, _ = _run(answers)

    u1 = _row(result, "U1")
    assert u1["status"] == "ok"
    assert u1["gt_listed"] is False
    assert u1["gt_rank"] == 3  # the number of candidates
    assert result.metrics["Recall@5"] == 1.0  # 3 <= 5, so still a hit at K=5
    assert result.metrics["Recall@20"] == 1.0


def test_unlisted_gt_with_more_candidates_misses_small_k():
    # With 20 candidates, a ground truth left out is at rank 20: a miss at K=5.
    samples = [RerankSample("U1", [], [f"C{i}" for i in range(20)])]
    gold = {"U1": "C0"}
    ranking = json.dumps({"ranking": [{"asin": f"C{i}"} for i in range(1, 20)]})
    result = run_rerank(
        samples,
        gold,
        _inputs(),
        _config(),
        ScriptedLLM({"U1": ranking}),
        profiles=PROFILES,
    )
    assert result.rows[0]["gt_rank"] == 20
    assert result.metrics["Recall@5"] == 0.0
    assert result.metrics["Recall@20"] == 1.0


def test_prompt_and_segments_are_logged():
    answers = {"U1": _ranking(["C1", "C2", "C3"]), "U2": _ranking(["C1", "C2", "C3"])}
    _, llm = _run(answers)

    assert llm.prompts[0].startswith("Domain: Video Games\nProfile: likes red things\n")
    assert "Profile: \n" in llm.prompts[1]  # U2 has no profile: empty string
    meta = llm.metas[0]
    assert meta["user_id"] == "U1"
    assert meta["gt_asin"] == "C2"
    assert meta["candidates"] == ["C1", "C2", "C3"]
    segments = {s["name"]: s for s in meta["segments"]}
    assert list(segments) == [
        "template",
        "dataset_domain",
        "user_profile",
        "history",
        "candidates",
        "selected_features",
    ]
    assert segments["template"]["text"] is None
    assert segments["template"]["source"] == "config.templates.rerank"
    assert segments["history"]["text"].startswith('"H1": {')
    assert '"C1": {' in segments["candidates"]["text"]
    assert json.loads(segments["selected_features"]["text"])["C1"] == ["color"]


def test_template_must_be_set():
    config = PipelineConfig(
        dataset_domain="Video Games",
        templates=Templates(extraction="", aspect="", user_profile=""),
        keys=(),
    )
    with pytest.raises(ValueError, match="rerank is not set"):
        run_rerank(_samples(), GOLD, _inputs(), config, ScriptedLLM({}))


def test_ground_truth_must_be_a_candidate():
    gold = {"U1": "H1", "U2": "C1"}  # H1 is history, not a candidate
    with pytest.raises(ValueError, match="not a candidate"):
        run_rerank(_samples(), gold, _inputs(), _config(), ScriptedLLM({}))
