"""Check the chat adapter with a fake client. No network is used."""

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


def test_failed_call_gives_none_and_warns():
    client, _ = _client([RuntimeError("boom"), "ok"])
    with pytest.warns(UserWarning) as rec:
        out = OpenAIChat(client).complete(["p1", "p2"])
    assert out == [None, "ok"]
    texts = [str(w.message) for w in rec]
    assert any("boom" in t for t in texts)
    assert any("1 of 2" in t for t in texts)
