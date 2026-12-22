"""ReplayChat: recorded answers come back per prompt, in call order."""

import json

import pytest

from cairo_repro.llm.replay import ReplayChat


def _log(tmp_path, rows):
    path = tmp_path / "llm_calls.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_repeated_prompt_gets_its_recorded_answers_in_order(tmp_path):
    path = _log(
        tmp_path,
        [
            {"stage": "aspect", "prompt": "same", "answer": "first"},
            {"stage": "aspect", "prompt": "same", "answer": "second"},
            {"stage": "aspect", "prompt": "other", "answer": "x"},
        ],
    )
    chat = ReplayChat(path, "aspect")
    assert chat.complete(["same"]) == ["first"]
    assert chat.complete(["other", "same"]) == ["x", "second"]


def test_failed_call_replays_as_none(tmp_path):
    path = _log(tmp_path, [{"stage": "rerank", "prompt": "p", "answer": None}])
    assert ReplayChat(path, "rerank").complete(["p"]) == [None]


def test_other_stages_are_ignored(tmp_path):
    path = _log(
        tmp_path,
        [
            {"stage": "aspect", "prompt": "p", "answer": "a"},
            {"stage": "rerank", "prompt": "p", "answer": "r"},
        ],
    )
    assert ReplayChat(path, "rerank").complete(["p"]) == ["r"]


def test_unrecorded_prompt_is_an_error(tmp_path):
    path = _log(tmp_path, [{"stage": "aspect", "prompt": "p", "answer": "a"}])
    with pytest.raises(KeyError, match="not in the recorded log"):
        ReplayChat(path, "aspect").complete(["q"])


def test_more_calls_than_recorded_is_an_error(tmp_path):
    path = _log(tmp_path, [{"stage": "aspect", "prompt": "p", "answer": "a"}])
    chat = ReplayChat(path, "aspect")
    chat.complete(["p"])
    with pytest.raises(KeyError, match="called 2 times"):
        chat.complete(["p"])
