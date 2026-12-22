from contextlib import contextmanager

import pytest

from interview_practice import config, tracing
from interview_practice.cache import ResponseCache
from interview_practice.llm import Backend
from tests.test_llm import CountingClient, raw_text


class FakeObservation:
    def __init__(self, options):
        self.data = options

    def update(self, **changes):
        self.data.update(changes)


class FakeLangfuse:
    def __init__(self):
        self.observations = []

    @contextmanager
    def start_as_current_observation(self, **options):
        observation = FakeObservation(options)
        self.observations.append(observation.data)
        yield observation


@pytest.fixture
def langfuse(monkeypatch):
    fake = FakeLangfuse()
    monkeypatch.setattr(tracing, "client", lambda: fake)
    return fake


def ask(catalog, tmp_path):
    client = CountingClient(raw_text("Call Maria Lopez at maria@example.com", cost=0.02))
    backend = Backend(
        catalog, ResponseCache(tmp_path), api_key="k", client_factory=lambda provider: client
    )
    message = {"role": "user", "content": "I am Maria Lopez and I like RAG"}
    return backend.complete({"model": "openai/gpt-6-luna", "messages": [message]})


def test_nothing_happens_without_keys(monkeypatch, catalog, tmp_path):
    for name in config.LANGFUSE_ENV:
        monkeypatch.delenv(name, raising=False)
    tracing.client.cache_clear()
    with tracing.trace("turn", session_id="s"):
        assert ask(catalog, tmp_path).cost_usd == 0.02
    assert tracing.client() is None


def test_calls_are_traced_without_their_text_by_default(langfuse, catalog, tmp_path):
    with tracing.trace("turn", session_id="s"):
        ask(catalog, tmp_path)
    turn, call = langfuse.observations
    assert turn["name"] == "turn" and call["model"] == "openai/gpt-6-luna"
    assert call["cost_details"] == {"total": 0.02} and call["usage_details"]["input"] == 10
    assert call["input"] is None and call["output"] is None


def test_shared_interviews_carry_masked_text(langfuse, catalog, tmp_path):
    with tracing.trace("turn", session_id="s", share_text=True):
        ask(catalog, tmp_path)
    call = langfuse.observations[1]
    assert "RAG" in str(call["input"]) and "Lopez" not in str(call)
    assert "maria@example.com" not in str(call["output"])
    with tracing.model_call("m", "text"):
        pass
    assert langfuse.observations[-1]["input"] is None


def test_threads_keep_the_context(langfuse):
    def call(text):
        with tracing.model_call("m", text):
            return text

    with tracing.trace("turn", session_id="s", share_text=True):
        assert tracing.parallel_map(call, ["a", "b"], workers=2) == ["a", "b"]
    assert {item["input"] for item in langfuse.observations[1:]} == {"a", "b"}
