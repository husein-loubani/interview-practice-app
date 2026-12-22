"""Shared fixtures: a trimmed model catalog and a scripted fake backend."""

from __future__ import annotations

import json
import os
from pathlib import Path

import psycopg
import pytest

from interview_practice import config
from interview_practice.catalog import chat_models, load_catalog

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_path() -> Path:
    return FIXTURES / "openrouter_models.json"


@pytest.fixture
def catalog(fixture_path):
    models = load_catalog(fixture_path)
    gemma = chat_models(models, [config.LOCAL_CHAT_MODEL])[-1]
    return {**models, gemma.id: gemma}


@pytest.fixture
def luna(catalog):
    return catalog["openai/gpt-6-luna"]


@pytest.fixture
def gemma(catalog):
    return catalog[config.LOCAL_CHAT_MODEL]


@pytest.fixture
def image_model(catalog):
    return catalog[config.IMAGE_MODEL]


def fake_result(
    text: str = "",
    tool_calls=(),
    *,
    cost: float = 0.0,
    cached: bool = False,
    images=(),
    finish_reason: str = "stop",
):
    """An LLMResult as a backend would return it, for scripting the fake backend."""
    from interview_practice.llm import LLMResult, ToolCall

    calls = []
    for index, call in enumerate(tool_calls):
        name, arguments = call
        raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
        parsed = arguments if isinstance(arguments, dict) else None
        calls.append(ToolCall(id=f"call_{index}", name=name, arguments=parsed, raw_arguments=raw))
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.raw_arguments},
            }
            for call in calls
        ]
    return LLMResult(
        text=text,
        tool_calls=calls,
        finish_reason="tool_calls" if calls else finish_reason,
        refused=finish_reason == config.REFUSAL_FINISH_REASON,
        prompt_tokens=100,
        completion_tokens=50,
        reasoning_tokens=0,
        cost_usd=cost,
        latency_s=0.1,
        model_used="fake",
        images=list(images),
        cached=cached,
        request={},
        message=message,
    )


def decision_result(kind: str, *, p: float = 1.0, kinds=None, cost: float = 0.0):
    """A guard decision giving `kind` the probability `p` and sharing out the rest."""
    from interview_practice.llm import DecisionResult

    kinds = list(kinds or config.MESSAGE_KINDS)
    rest = (1 - p) / (len(kinds) - 1)
    probabilities = {name: p if name == kind else rest for name in kinds}
    answer = {"type": "choice", "choice": kind, "probabilities": probabilities}
    return DecisionResult({"kind": answer}, cost, 0.1, False)


def system_text(request: dict) -> str:
    """The system prompt of a request, whether sent as a string or as a cached text block."""
    content = request["messages"][0]["content"]
    return content if isinstance(content, str) else "".join(block["text"] for block in content)


class FakeBackend:
    """Returns scripted results in order and records every request it receives."""

    def __init__(self, responses, catalog, *, has_key: bool = True, embed=None, decisions=()):
        self.responses = list(responses)
        self.catalog = catalog
        self.requests: list[dict] = []
        self.decisions = list(decisions)
        self.decision_requests: list[dict] = []
        self.repeats: list[int] = []
        self.has_openrouter_key = has_key
        self._embed = embed

    def model(self, model_id: str):
        return self.catalog[model_id]

    def complete(self, request: dict, *, repeat: int = 0):
        self.requests.append(request)
        self.repeats.append(repeat)
        if not self.responses:
            raise AssertionError(f"FakeBackend ran out of responses at request {request}")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(request)
        response.request = request
        return response

    def decide(self, request: dict):
        self.decision_requests.append(request)
        if not self.decisions:
            raise AssertionError(f"FakeBackend ran out of decisions at {request}")
        decision = self.decisions.pop(0)
        if isinstance(decision, Exception):
            raise decision
        return decision

    def embed(self, texts):
        if self._embed is None:
            raise AssertionError("FakeBackend has no embedder")
        return self._embed(texts)


@pytest.fixture
def make_backend(catalog):
    def build(responses=(), **kwargs):
        return FakeBackend(responses, catalog, **kwargs)

    return build


@pytest.fixture(scope="session")
def database_url() -> str:
    """The development database. Tests that need it are skipped without one, except in CI."""
    url = os.environ.get(config.DATABASE_URL_ENV, config.DEFAULT_DATABASE_URL)
    try:
        psycopg.connect(url, connect_timeout=2).close()
    except psycopg.OperationalError:
        if os.environ.get("CI"):
            raise
        pytest.skip("PostgreSQL is not running: docker compose up -d")
    return url
