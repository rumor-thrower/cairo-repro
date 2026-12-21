"""Check the chat adapter with a fake client. No network is used."""

import threading
import time
from types import SimpleNamespace

import pytest

from cairo_repro.llm import OpenAIChat


class FakeCompletions:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        ans = self.answers.pop(0)
        if isinstance(ans, Exception):
            raise ans
        msg = SimpleNamespace(content=ans)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _client(answers):
    completions = FakeCompletions(answers)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def test_answers_keep_prompt_order_and_use_official_defaults():
    client, fake = _client(["a", "b"])
    out = OpenAIChat(client).complete(["p1", "p2"])
    assert out == ["a", "b"]
    first = fake.calls[0]
    assert first["model"] == "gpt-4o-mini"
    assert first["temperature"] == 1.0
    assert first["max_tokens"] == 6000
    assert first["messages"] == [{"role": "user", "content": "p1"}]
    assert "response_format" not in first


def test_json_mode_and_system_message_are_sent():
    client, fake = _client(["{}"])
    OpenAIChat(client, json_object=True, system_message="be brief").complete(["p"])
    call = fake.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    assert call["messages"][0] == {"role": "system", "content": "be brief"}


class ConcurrencyProbe:
    """Echoes each prompt after a short delay and records peak in-flight calls."""

    def __init__(self):
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        with self.lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        time.sleep(0.05)
        with self.lock:
            self.in_flight -= 1
        content = kwargs["messages"][-1]["content"]
        if content == "bad":
            raise RuntimeError("boom")
        msg = SimpleNamespace(content=f"ans:{content}")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_concurrent_answers_keep_prompt_order_and_overlap():
    probe = ConcurrencyProbe()
    prompts = [f"p{i}" for i in range(8)]
    client = SimpleNamespace(chat=probe.chat)
    out = OpenAIChat(client, max_workers=4).complete(prompts)
    assert out == [f"ans:p{i}" for i in range(8)]
    assert probe.peak > 1


def test_concurrent_failure_is_none_in_its_own_slot():
    probe = ConcurrencyProbe()
    client = SimpleNamespace(chat=probe.chat)
    with pytest.warns(UserWarning) as rec:
        out = OpenAIChat(client, max_workers=3).complete(["a", "bad", "c"])
    assert out == ["ans:a", None, "ans:c"]
    texts = [str(w.message) for w in rec]
    assert any("boom" in t for t in texts)
    assert any("1 of 3" in t for t in texts)


def test_default_is_sequential():
    probe = ConcurrencyProbe()
    client = SimpleNamespace(chat=probe.chat)
    OpenAIChat(client).complete([f"p{i}" for i in range(4)])
    assert probe.peak == 1


def test_max_workers_must_be_positive():
    with pytest.raises(ValueError):
        OpenAIChat(None, max_workers=0)


def test_failed_call_gives_none_and_warns():
    client, _ = _client([RuntimeError("boom"), "ok"])
    with pytest.warns(UserWarning) as rec:
        out = OpenAIChat(client).complete(["p1", "p2"])
    assert out == [None, "ok"]
    texts = [str(w.message) for w in rec]
    assert any("boom" in t for t in texts)
    assert any("1 of 2" in t for t in texts)


def test_store_flag_is_sent_only_when_set():
    client, fake = _client(["a", "b"])
    OpenAIChat(client).complete(["p1"])
    OpenAIChat(client, store=True).complete(["p2"])
    assert "store" not in fake.calls[0]
    assert fake.calls[1]["store"] is True


def test_call_log_records_each_call_including_failures(tmp_path):
    import json

    client, _ = _client(["ok", RuntimeError("boom")])
    log = tmp_path / "calls.jsonl"
    with pytest.warns(UserWarning):
        OpenAIChat(client, call_log=log).complete(["p1", "p2"])
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["prompt"] for r in rows] == ["p1", "p2"]
    assert rows[0]["answer"] == "ok" and rows[0]["error"] is None
    assert rows[1]["answer"] is None and "boom" in rows[1]["error"]


def test_call_log_tags_each_line_with_stage_and_run(tmp_path):
    import json

    client, _ = _client(["ok"])
    log = tmp_path / "calls.jsonl"
    OpenAIChat(client, call_log=log, stage="extraction", run_id="run-1").complete(
        ["p1"]
    )
    row = json.loads(log.read_text())
    assert row["stage"] == "extraction"
    assert row["run_id"] == "run-1"


def test_call_log_tags_are_null_when_not_given(tmp_path):
    import json

    client, _ = _client(["ok"])
    log = tmp_path / "calls.jsonl"
    OpenAIChat(client, call_log=log).complete(["p1"])
    row = json.loads(log.read_text())
    assert row["stage"] is None and row["run_id"] is None


def test_meta_is_logged_per_prompt_and_not_sent(tmp_path):
    import json

    client, fake = _client(["a", "b"])
    log = tmp_path / "calls.jsonl"
    OpenAIChat(client, call_log=log).complete(
        ["p1", "p2"], [{"parent_asin": "B01"}, {"parent_asin": "B02"}]
    )
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["meta"] for r in rows] == [{"parent_asin": "B01"}, {"parent_asin": "B02"}]
    assert all("parent_asin" not in str(c["messages"]) for c in fake.calls)


def test_meta_count_must_match_prompts():
    client, _ = _client([])
    with pytest.raises(ValueError):
        OpenAIChat(client).complete(["p1", "p2"], [{"x": 1}])
