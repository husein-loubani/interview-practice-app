import base64
import json

import httpx
import numpy as np
import openai
import pytest

from interview_practice import config
from interview_practice.cache import ResponseCache
from interview_practice.ledger import SpendLedger
from interview_practice.llm import (
    Backend,
    BackendSource,
    LLMError,
    ModelRefusedError,
    SpendCapError,
    build_request,
    parse_response,
    seed_ledger,
    send,
)
from tests.conftest import fake_result

MESSAGES = [{"role": "user", "content": "Ask me about RAG"}]
SONNET = "anthropic/claude-sonnet-5.5"
LUNA = "openai/gpt-6-luna"
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def raw_text(text, *, cost=None, reasoning_tokens=0, prompt_tokens=10, completion_tokens=5):
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
    }
    if cost is not None:
        usage["cost"] = cost
    return {
        "model": "openai/gpt-6-luna",
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": usage,
    }


def raw_with_tool_args(arguments):
    raw = raw_text("")
    raw["choices"][0]["message"]["tool_calls"] = [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "record_assessment", "arguments": arguments},
        }
    ]
    raw["choices"][0]["finish_reason"] = "tool_calls"
    return raw


def raw_with_image(data):
    raw = raw_text("Here is the portrait")
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    raw["choices"][0]["message"]["images"] = [{"type": "image_url", "image_url": {"url": url}}]
    return raw


class CountingClient:
    """Stands in for the OpenAI client: counts calls and returns one fixed response."""

    def __init__(self, raw=None, error=None):
        self.calls = 0
        self.raw = raw or raw_text("hello", cost=0.001)
        self.error = error
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        if self.error is not None:
            raise self.error
        return type("Response", (), {"model_dump": lambda _self: self.raw})()


def status_error(code):
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(code, request=request, json={"error": {"message": "nope"}})
    return openai.APIStatusError("nope", response=response, body=None)


def backend_with(catalog, client, cache=None):
    return Backend(catalog, cache, api_key="test-key", client_factory=lambda provider: client)


def test_unsupported_settings_dropped(luna):
    body, dropped = build_request(luna, MESSAGES, {"temperature": 0.2, "max_tokens": 300})
    assert "temperature" not in body and dropped == ["temperature"] and body["max_tokens"] == 300


def test_reasoning_effort_nested(luna):
    body, _ = build_request(luna, MESSAGES, {"reasoning_effort": "low"})
    assert body["reasoning"] == {"effort": "low"} and "reasoning_effort" not in body


def test_gemma_keeps_temperature_and_drops_reasoning(gemma):
    body, dropped = build_request(gemma, MESSAGES, {"temperature": 0.9, "reasoning_effort": "low"})
    assert body["temperature"] == 0.9 and dropped == ["reasoning_effort"]


def test_openrouter_extras_only_on_openrouter(luna, gemma):
    luna_body, _ = build_request(luna, MESSAGES)
    assert luna_body["provider"] == config.PROVIDER_PREFERENCES
    assert luna_body["models"] == ["openai/gpt-6-luna", "openai/gpt-6.1-sol"]
    gemma_body, _ = build_request(gemma, MESSAGES)
    assert "provider" not in gemma_body and "models" not in gemma_body


def test_tools_and_format_passed_through(luna):
    tool = {"type": "function", "function": {"name": "f", "parameters": {}}}
    body, _ = build_request(
        luna, MESSAGES, tools=[tool], tool_choice="auto", response_format={"type": "json_object"}
    )
    assert body["tools"] == [tool] and body["tool_choice"] == "auto"
    assert body["response_format"] == {"type": "json_object"}


def test_parse_tool_call(luna):
    result = parse_response(
        raw_with_tool_args('{"overall": 4}'), model=luna, latency_s=1.0, cached=False, request={}
    )
    assert result.tool_calls[0].name == "record_assessment"
    assert result.tool_calls[0].arguments == {"overall": 4}
    assert result.message["tool_calls"][0]["id"] == "c1"


def test_parse_invalid_tool_json(luna):
    call = parse_response(
        raw_with_tool_args("{oops"), model=luna, latency_s=1.0, cached=False, request={}
    ).tool_calls[0]
    assert call.arguments is None and call.raw_arguments == "{oops"


def test_reported_cost_preferred_and_reasoning_tokens(luna):
    result = parse_response(
        raw_text("hi", cost=0.0123, reasoning_tokens=120),
        model=luna,
        latency_s=1.0,
        cached=False,
        request={},
    )
    assert result.cost_usd == 0.0123 and result.reasoning_tokens == 120


def test_cost_computed_without_report(luna):
    result = parse_response(
        raw_text("hi", prompt_tokens=1_000, completion_tokens=500),
        model=luna,
        latency_s=1.0,
        cached=False,
        request={},
    )
    assert result.cost_usd == pytest.approx(0.00035)


def test_images_decoded(image_model):
    result = parse_response(
        raw_with_image(PNG_BYTES), model=image_model, latency_s=1.0, cached=False, request={}
    )
    assert result.images == [PNG_BYTES]


def test_complete_uses_cache(tmp_path, catalog):
    client = CountingClient()
    backend = backend_with(catalog, client, ResponseCache(tmp_path))
    body, _ = build_request(catalog["openai/gpt-6-luna"], MESSAGES)
    first, second = backend.complete(body), backend.complete(body)
    assert client.calls == 1 and not first.cached and second.cached
    assert second.text == "hello"


def test_repeat_is_a_separate_call(tmp_path, catalog):
    client = CountingClient()
    backend = backend_with(catalog, client, ResponseCache(tmp_path))
    body, _ = build_request(catalog["anthropic/claude-sonnet-5.5"], MESSAGES)
    backend.complete(body, repeat=0)
    backend.complete(body, repeat=1)
    assert client.calls == 2


def test_nonstandard_fields_go_through_extra_body(catalog):
    client = CountingClient()
    body, _ = build_request(catalog["openai/gpt-6-luna"], MESSAGES, {"reasoning_effort": "low"})
    backend_with(catalog, client).complete(body)
    assert client.kwargs["model"] == "openai/gpt-6-luna"
    assert client.kwargs["extra_body"]["reasoning"] == {"effort": "low"}


def test_missing_key_raises_readable_error(catalog):
    body, _ = build_request(catalog["openai/gpt-6-luna"], MESSAGES)
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        Backend(catalog, None, api_key=None).complete(body)


def test_gemma_works_without_key(catalog):
    client = CountingClient()
    body, _ = build_request(catalog[config.LOCAL_CHAT_MODEL], MESSAGES)
    backend = Backend(catalog, None, api_key=None, client_factory=lambda provider: client)
    assert backend.complete(body).text == "hello"


def test_402_maps_to_credit_message(catalog):
    body, _ = build_request(catalog["openai/gpt-6-luna"], MESSAGES)
    with pytest.raises(LLMError, match="credit"):
        backend_with(catalog, CountingClient(error=status_error(402))).complete(body)


def test_ollama_down_maps_to_readable_error(catalog):
    request = httpx.Request("POST", config.OLLAMA_BASE_URL)
    error = openai.APIConnectionError(request=request)
    body, _ = build_request(catalog[config.LOCAL_CHAT_MODEL], MESSAGES)
    with pytest.raises(LLMError, match="Ollama"):
        backend_with(catalog, CountingClient(error=error)).complete(body)


def test_cached_files_hold_no_key(tmp_path, catalog):
    backend = backend_with(catalog, CountingClient(), ResponseCache(tmp_path))
    body, _ = build_request(catalog["openai/gpt-6-luna"], MESSAGES)
    backend.complete(body)
    stored = "".join(path.read_text() for path in tmp_path.rglob("*.json"))
    assert "test-key" not in stored and json.loads(stored)["request"] == body


def test_request_snapshot_does_not_follow_later_edits(luna):
    messages = [{"role": "user", "content": "first"}]
    body, _ = build_request(luna, messages)
    messages.append({"role": "assistant", "content": "later"})
    assert len(body["messages"]) == 1


def test_fallbacks_can_be_switched_off(luna):
    body, _ = build_request(luna, MESSAGES, fallbacks=False)
    assert "models" not in body and body["provider"] == config.PROVIDER_PREFERENCES


def test_model_used_reported(luna):
    raw = raw_text("hi")
    raw["model"] = "openai/gpt-6.1-sol"
    result = parse_response(raw, model=luna, latency_s=1.0, cached=False, request={})
    assert result.model_used == "openai/gpt-6.1-sol"


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_rate_limiter_spaces_requests():
    from interview_practice.llm import RateLimiter

    clock = FakeClock()
    limiter = RateLimiter(per_minute=2, clock=clock.time, sleep=clock.sleep)
    for _ in range(3):
        limiter.acquire()
    assert clock.now == pytest.approx(60.0)


def test_rate_limiter_allows_burst_within_window():
    from interview_practice.llm import RateLimiter

    clock = FakeClock()
    limiter = RateLimiter(per_minute=3, clock=clock.time, sleep=clock.sleep)
    for _ in range(3):
        limiter.acquire()
    assert clock.slept == []


def test_cache_hits_skip_the_limiter(tmp_path, catalog):
    client = CountingClient()
    backend = backend_with(catalog, client, ResponseCache(tmp_path))
    calls = []
    backend._limiter_for = lambda model: type("L", (), {"acquire": lambda self: calls.append(1)})()
    body, _ = build_request(catalog["openai/gpt-6-luna"], MESSAGES)
    backend.complete(body)
    backend.complete(body)
    assert len(calls) == 1


def test_embed_model_selectable(catalog):
    class EmbeddingClient:
        def __init__(self):
            self.embeddings = self
            self.models = []

        def create(self, model, input):
            self.models.append(model)
            data = [type("Item", (), {"embedding": [3.0, 4.0]})() for _ in input]
            return type("Response", (), {"data": data})()

    client = EmbeddingClient()
    backend = Backend(catalog, None, api_key=None, client_factory=lambda provider: client)
    vectors = backend.embed(["a"], model="qwen3-embedding:4b")
    assert client.models == ["qwen3-embedding:4b"] and vectors[0] == pytest.approx([0.6, 0.8])


def test_refusal_flagged_and_partial_output_discarded(luna):
    # A classifier refusal can cut a tool call mid-stream; the partial call must not be used.
    raw = raw_with_tool_args('{"strengths": ["cut off')
    raw["choices"][0]["finish_reason"] = config.REFUSAL_FINISH_REASON
    raw["choices"][0]["message"]["content"] = "half a sen"
    result = parse_response(raw, model=luna, latency_s=0.1, cached=False, request={})
    assert result.refused and result.tool_calls == [] and result.text == ""


def test_normal_reply_is_not_a_refusal(luna):
    result = parse_response(raw_text("hi"), model=luna, latency_s=0.1, cached=False, request={})
    assert not result.refused


def test_send_retries_a_refusal_on_the_fallback_model(make_backend):
    refused = fake_result(finish_reason=config.REFUSAL_FINISH_REASON, cost=0.01)
    backend = make_backend([refused, fake_result("Hello", cost=0.002)])
    result = send(backend, SONNET, MESSAGES, {"reasoning_effort": "low"})
    assert [request["model"] for request in backend.requests] == [SONNET, LUNA]
    assert result.text == "Hello" and result.fallback_from == SONNET and result.served_by == LUNA
    # The refused call was billed too.
    assert result.cost_usd == pytest.approx(0.012)


def test_send_raises_a_refusal_when_fallback_is_off(make_backend):
    backend = make_backend([fake_result(finish_reason=config.REFUSAL_FINISH_REASON, cost=0.01)])
    with pytest.raises(ModelRefusedError) as caught:
        send(backend, SONNET, MESSAGES, allow_fallback=False)
    assert caught.value.cost_usd == 0.01 and len(backend.requests) == 1
    assert caught.value.user_message == config.REFUSED_MESSAGE


def test_send_raises_when_the_fallback_refuses_too(make_backend):
    refused = [fake_result(finish_reason=config.REFUSAL_FINISH_REASON, cost=0.01) for _ in range(2)]
    with pytest.raises(ModelRefusedError) as caught:
        send(make_backend(refused), SONNET, MESSAGES)
    assert caught.value.cost_usd == pytest.approx(0.02)


def test_fallback_request_drops_the_first_models_reasoning_blocks(make_backend):
    history = [*MESSAGES, {"role": "assistant", "content": "Hi", "reasoning_details": [{"x": 1}]}]
    refused = fake_result(finish_reason=config.REFUSAL_FINISH_REASON)
    backend = make_backend([refused, fake_result("ok")])
    send(backend, SONNET, history)
    assert "reasoning_details" in backend.requests[0]["messages"][1]
    assert "reasoning_details" not in backend.requests[1]["messages"][1]


def test_send_passes_a_normal_reply_through(make_backend):
    backend = make_backend([fake_result("Hello")])
    result = send(backend, SONNET, MESSAGES)
    assert result.fallback_from is None and result.served_by == SONNET


def test_anthropic_system_prompt_gets_a_cache_breakpoint(catalog):
    messages = [{"role": "system", "content": "Rules"}, *MESSAGES]
    body, _ = build_request(catalog[SONNET], messages)
    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "Rules", "cache_control": {"type": "ephemeral"}}
    ]
    # The caller's history stays a plain string, so it can be sent to another model later.
    assert messages[0]["content"] == "Rules" and body["messages"][1] == MESSAGES[0]


def test_other_providers_keep_a_plain_system_prompt(luna, gemma):
    messages = [{"role": "system", "content": "Rules"}, *MESSAGES]
    for model in (luna, gemma):
        assert build_request(model, messages)[0]["messages"][0]["content"] == "Rules"


def test_cached_prompt_tokens_reported(luna):
    raw = raw_text("hi", prompt_tokens=2_000)
    raw["usage"]["prompt_tokens_details"] = {"cached_tokens": 1_800}
    result = parse_response(raw, model=luna, latency_s=0.1, cached=False, request={})
    assert result.cached_prompt_tokens == 1_800


def byok_raw(cost, created=config.BYOK_BUDGET_SINCE + 60):
    """A response billed to the user's own provider key: OpenRouter's own charge is zero."""
    raw = raw_text("hello", cost=0.0)
    raw["created"] = created
    raw["usage"].update(is_byok=True, cost_details={"upstream_inference_cost": cost})
    return raw


def test_own_key_cost_is_the_upstream_cost(catalog):
    result = parse_response(
        byok_raw(0.007), model=catalog[SONNET], latency_s=0.1, cached=False, request={}
    )
    assert result.cost_usd == 0.007 and result.byok


def test_balance_cost_ignores_the_upstream_copy(luna):
    raw = raw_text("hi", cost=0.002)
    raw["usage"].update(is_byok=False, cost_details={"upstream_inference_cost": 0.002})
    result = parse_response(raw, model=luna, latency_s=0.1, cached=False, request={})
    assert result.cost_usd == 0.002 and not result.byok


def capped_backend(catalog, tmp_path, client, cap=1.0):
    return Backend(
        catalog,
        ResponseCache(tmp_path),
        api_key="k",
        client_factory=lambda provider: client,
        byok_budget_usd=cap,
        ledger=SpendLedger(tmp_path / "spend.jsonl"),
    )


def test_own_key_spend_stops_at_the_cap(tmp_path, catalog):
    client = CountingClient(byok_raw(0.6))
    backend = capped_backend(catalog, tmp_path, client)
    body, _ = build_request(catalog[SONNET], MESSAGES)
    backend.complete(body, repeat=0)
    backend.complete(body, repeat=1)
    with pytest.raises(SpendCapError):
        backend.complete(body, repeat=2)
    assert client.calls == 2 and backend.byok_spent() == pytest.approx(1.2)


def test_cap_counts_what_earlier_sessions_spent(tmp_path, catalog):
    body, _ = build_request(catalog[SONNET], MESSAGES)
    first = capped_backend(catalog, tmp_path, CountingClient(byok_raw(0.6)))
    first.complete(body, repeat=0)
    first.complete(body, repeat=1)
    client = CountingClient(byok_raw(0.6))
    with pytest.raises(SpendCapError):
        capped_backend(catalog, tmp_path, client).complete(body, repeat=2)
    assert client.calls == 0


def test_spend_before_the_cap_was_set_does_not_count(tmp_path, catalog):
    body, _ = build_request(catalog[SONNET], MESSAGES)
    old = CountingClient(byok_raw(5.0, created=config.BYOK_BUDGET_SINCE - 60))
    capped_backend(catalog, tmp_path, old).complete(body, repeat=0)
    fresh = capped_backend(catalog, tmp_path, CountingClient(byok_raw(0.1)))
    assert fresh.byok_spent() == 0.0
    fresh.complete(body, repeat=1)


def test_cached_answers_stay_free_under_a_spent_cap(tmp_path, catalog):
    body, _ = build_request(catalog[SONNET], MESSAGES)
    backend = capped_backend(catalog, tmp_path, CountingClient(byok_raw(2.0)))
    backend.complete(body)
    assert backend.complete(body).cached


def test_cap_leaves_balance_models_alone(tmp_path, catalog):
    sonnet, _ = build_request(catalog[SONNET], MESSAGES)
    luna, _ = build_request(catalog[LUNA], MESSAGES)
    backend = capped_backend(catalog, tmp_path, CountingClient(byok_raw(2.0)))
    backend.complete(sonnet)
    assert backend.complete(luna).text == "hello"


class EmbeddingClient:
    """Stands in for the OpenAI client's embeddings endpoint and records what it was asked."""

    def __init__(self, provider, log):
        self.provider, self.log = provider, log
        self.embeddings = self

    def create(self, model, input, **kwargs):
        self.log.append((self.provider, model, list(input), kwargs))
        data = [type("Item", (), {"embedding": [3.0, 4.0 + len(text)]})() for text in input]
        return type("Response", (), {"data": data})()


def embedding_backend(catalog, tmp_path, log):
    return Backend(
        catalog,
        None,
        api_key="k",
        client_factory=lambda provider: EmbeddingClient(provider, log),
        embedding_cache_dir=tmp_path,
    )


def test_default_embeddings_come_from_openrouter(catalog, tmp_path):
    log = []
    vectors = embedding_backend(catalog, tmp_path, log).embed(["a"])
    provider, model, texts, options = log[0]
    assert (provider, model, texts) == ("openrouter", config.EMBEDDING_MODEL, ["a"])
    assert options == {"encoding_format": "float"}
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0)


def test_local_embedding_model_goes_to_ollama(catalog, tmp_path):
    log = []
    embedding_backend(catalog, tmp_path, log).embed(["a"], model=config.LOCAL_EMBEDDING_MODEL)
    assert log[0][0] == "ollama"


def test_embeddings_are_cached_per_text(catalog, tmp_path):
    log = []
    first = embedding_backend(catalog, tmp_path, log).embed(["one", "three"])
    # A new backend on the same folder: only the unseen text is requested, order is kept.
    again = embedding_backend(catalog, tmp_path, log).embed(["three", "seven!", "one"])
    assert [entry[2] for entry in log] == [["one", "three"], ["seven!"]]
    assert again[0] == pytest.approx(first[1]) and again[2] == pytest.approx(first[0])


def test_embedding_cache_keeps_models_apart(catalog, tmp_path):
    log = []
    backend = embedding_backend(catalog, tmp_path, log)
    backend.embed(["a"])
    backend.embed(["a"], model=config.LOCAL_EMBEDDING_MODEL)
    assert len(log) == 2


def test_embedding_instruction_is_prefixed_in_qwens_format(catalog, tmp_path):
    log = []
    backend = embedding_backend(catalog, tmp_path, log)
    backend.embed(["What is RAG?"], instruction="Find questions that ask the same thing")
    assert log[0][2] == ["Instruct: Find questions that ask the same thing\nQuery: What is RAG?"]
    # With and without the instruction are different vectors, so they are cached apart.
    backend.embed(["What is RAG?"])
    assert log[1][2] == ["What is RAG?"]


def private_backend(catalog, client, tmp_path):
    return Backend(
        catalog,
        None,
        api_key="k",
        client_factory=lambda provider: client,
        ledger=SpendLedger(tmp_path / "spend.jsonl"),
        private=True,
    )


def test_private_calls_ask_for_zero_retention_and_leave_only_the_cost(tmp_path, catalog):
    client = CountingClient(byok_raw(0.6))
    backend = private_backend(catalog, client, tmp_path)
    body, _ = build_request(catalog[SONNET], [{"role": "user", "content": "my private CV"}])
    backend.complete(body)
    assert client.kwargs["extra_body"]["provider"] == {"data_collection": "deny", "zdr": True}
    assert backend.byok_spent() == 0.6
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert [path.name for path in files] == ["spend.jsonl"]
    assert "private CV" not in files[0].read_text()


def test_a_private_backend_refuses_a_cache(tmp_path, catalog):
    with pytest.raises(ValueError):
        Backend(catalog, ResponseCache(tmp_path), api_key="k", private=True)


def test_evaluation_requests_keep_their_routing(tmp_path, catalog):
    # The response cache is keyed on the request, so the evaluation must not gain a field.
    client = CountingClient(raw_text("hi"))
    body, _ = build_request(catalog[LUNA], MESSAGES)
    backend_with(catalog, client).complete(body)
    assert client.kwargs["extra_body"]["provider"] == {"data_collection": "deny"}


def test_ledger_is_seeded_once_from_the_response_files(tmp_path, catalog):
    cache = ResponseCache(tmp_path / "responses")
    since = config.BYOK_BUDGET_SINCE
    for key, created in (("aa1", since + 60), ("bb2", since - 60)):
        cache.put(key, {"request": {"model": SONNET}, "response": byok_raw(0.6, created)})
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    seed_ledger(ledger, cache)
    seed_ledger(ledger, cache)
    assert ledger.spent(byok=True) == pytest.approx(1.2)
    assert ledger.spent(byok=True, since=since) == 0.6


def test_an_empty_model_list_is_not_remembered(catalog):
    built = [Backend({}, None, "k"), Backend(catalog, None, "k"), Backend({}, None, "k")]
    source = BackendSource(lambda: built.pop(0))
    assert source.get().catalog == {}
    online = source.get()
    assert online.catalog == catalog and source.get() is online


def decision_backend(catalog, tmp_path, handler, **options):
    """A backend whose Decisions API is `handler`, with the requests it received."""
    sent = []

    def post(url, *, json, headers, timeout):
        sent.append((url, json, headers))
        return handler(httpx.Request("POST", url))

    options.setdefault("cache", ResponseCache(tmp_path / "responses"))
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    return Backend(catalog, api_key="k", post=post, ledger=ledger, **options), sent


def decided(request):
    answer = {"type": "choice", "choice": "a", "probabilities": {"a": 0.9, "b": 0.1}}
    body = {"answers": {"kind": answer}, "usage": {"cost": 0.00002, "is_byok": False}}
    return httpx.Response(200, json=body, request=request)


def test_decisions_are_sent_cached_and_recorded_once(catalog, tmp_path):
    backend, sent = decision_backend(catalog, tmp_path, decided)
    first, second = (backend.decide({"model": "jev", "state": "text"}) for _ in range(2))
    [(url, body, headers)] = sent
    assert url == config.OPENROUTER_DECISIONS_URL and headers["Authorization"] == "Bearer k"
    assert body["provider"] == config.PROVIDER_PREFERENCES
    assert first.answers["kind"]["probabilities"]["a"] == 0.9 and first.cost_usd == 0.00002
    assert second.cached and not first.cached
    assert backend.ledger.spent(byok=False) == pytest.approx(0.00002)


def test_private_decisions_ask_for_zero_retention_and_leave_no_text(catalog, tmp_path):
    backend, sent = decision_backend(catalog, tmp_path, decided, cache=None, private=True)
    backend.decide({"model": "jev", "state": "my private answer"})
    assert sent[0][1]["provider"]["zdr"] is True
    assert "private answer" not in (tmp_path / "spend.jsonl").read_text()


@pytest.mark.parametrize("status", [402, 429, 503])
def test_a_failed_decision_is_a_readable_error_and_not_cached(catalog, tmp_path, status):
    backend, sent = decision_backend(
        catalog, tmp_path, lambda request: httpx.Response(status, request=request)
    )
    for _ in range(2):
        with pytest.raises(LLMError):
            backend.decide({"model": "jev", "state": "text"})
    assert len(sent) == 2
