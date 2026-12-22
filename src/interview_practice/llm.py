"""
One backend for OpenRouter and Ollama through the official OpenAI SDK.

`build_request` turns a model, messages and settings into the exact JSON body
sent to the provider, dropping any setting the model does not list as supported
(OpenRouter would otherwise ignore it silently). `Backend.complete` sends the
body, caches the raw response under a hash of the body, and parses cached and
fresh responses the same way.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import openai

from interview_practice import config, tracing
from interview_practice.cache import ResponseCache, request_key
from interview_practice.catalog import (
    CatalogError,
    ModelInfo,
    chat_models,
    local_models,
    refresh_catalog,
)
from interview_practice.ledger import SpendLedger

# Fields the SDK's create() takes by name; everything else travels in extra_body.
SDK_NAMED_FIELDS = ("model", "messages")


class LLMError(RuntimeError):
    """A provider call failed; `user_message` says why in plain words."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


class BilledError(LLMError):
    """The provider answered and was paid, and the answer is of no use."""

    def __init__(self, user_message: str, results: list[LLMResult]) -> None:
        super().__init__(user_message)
        # Every call behind the failure.
        self.results = results

    @property
    def cost_usd(self) -> float:
        return sum(result.cost_usd for result in self.results)


class ModelRefusedError(BilledError):
    """A safety classifier declined the request and no fallback answered."""

    def __init__(self, model_id: str, results: list[LLMResult]) -> None:
        super().__init__(config.REFUSED_MESSAGE, results)
        self.model_id = model_id


class NoReplyError(BilledError):
    """The model returned neither a reply nor an assessment."""

    def __init__(self, results: list[LLMResult]) -> None:
        super().__init__(config.NO_REPLY_MESSAGE, results)


class SpendCapError(LLMError):
    """The cap on own-key (BYOK) spend is reached; no new call was sent."""

    def __init__(self, cap_usd: float) -> None:
        super().__init__(
            f"The Claude budget for this project (${cap_usd:.2f}) is used up, so no new Claude "
            "call was sent. Pick another model, or raise BYOK_BUDGET_USD in config.py."
        )


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None
    raw_arguments: str


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCall]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost_usd: float
    latency_s: float
    model_used: str
    images: list[bytes]
    cached: bool
    request: dict
    message: dict = field(default_factory=dict)
    refused: bool = False
    # Catalog id of the model that answered, and the model that refused first, if any.
    served_by: str = ""
    fallback_from: str | None = None
    # Prompt tokens read from the provider's cache, and whether the user's own key was billed.
    cached_prompt_tokens: int = 0
    byok: bool = False
    # Pages a web search returned, as the API reports them.
    annotations: list[dict] = field(default_factory=list)


@dataclass
class DecisionResult:
    """A decision model's answers, keyed like the questions."""

    answers: dict
    cost_usd: float
    latency_s: float
    cached: bool


def build_request(
    model: ModelInfo,
    messages: list[dict],
    settings: Mapping[str, Any] | None = None,
    *,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    response_format: dict | None = None,
    modalities: list[str] | None = None,
    fallbacks: bool = True,
    cache_conversation: bool = False,
) -> tuple[dict, list[str]]:
    """The request body and the names of the settings dropped as unsupported."""
    body: dict[str, Any] = {"model": model.id, "messages": [dict(item) for item in messages]}
    dropped = []
    for name, value in (settings or {}).items():
        if value is None:
            continue
        if name not in model.supported_parameters:
            dropped.append(name)
        elif name == "reasoning_effort":
            body["reasoning"] = {"effort": value}
        else:
            body[name] = value
    if tools:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    if response_format is not None:
        body["response_format"] = response_format
    if modalities is not None:
        body["modalities"] = modalities
    if model.id.startswith(config.CACHE_CONTROL_PREFIXES):
        body["messages"] = _with_cache_breakpoints(
            body["messages"], conversation=cache_conversation
        )
    if model.provider == "openrouter":
        body["provider"] = dict(config.PROVIDER_PREFERENCES)
        backups = config.FALLBACK_MODELS.get(model.id) if fallbacks else None
        if backups:
            body["models"] = [model.id, *backups]
    return body, dropped


def _with_cache_breakpoints(messages: list[dict], *, conversation: bool) -> list[dict]:
    """Mark where a reusable prefix ends: after the system prompt (tools come before it) and,
    for a conversation that goes on, after the last user message.

    The second mark is read back by the calls of the same turn and by the next turn.
    """
    marks = {next((i for i, item in enumerate(messages) if item["role"] == "system"), None)}
    if conversation:
        users = [i for i, item in enumerate(messages) if item["role"] == "user"]
        marks.add(users[-1] if users else None)
    marked = []
    for index, message in enumerate(messages):
        if index in marks and isinstance(message["content"], str):
            block = {
                "type": "text",
                "text": message["content"],
                "cache_control": dict(config.CACHE_CONTROL),
            }
            message = {**message, "content": [block]}
        marked.append(message)
    return marked


def billed_cost(usage: Mapping[str, Any]) -> tuple[float | None, bool]:
    """What the call cost and whether the user's own provider key paid for it.

    For a bring-your-own-key call OpenRouter's own charge (`cost`) is zero and the
    provider's bill arrives as `cost_details.upstream_inference_cost`.
    """
    reported = usage.get("cost")
    byok = bool(usage.get("is_byok"))
    if byok:
        upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost") or 0.0
        return float(reported or 0.0) + float(upstream), True
    return (float(reported) if reported is not None else None), False


def _decode_image(url: str) -> bytes | None:
    if not url.startswith("data:") or "," not in url:
        return None
    try:
        return base64.b64decode(url.split(",", 1)[1], validate=True)
    except (binascii.Error, ValueError):
        return None


def parse_response(
    raw: dict, *, model: ModelInfo, latency_s: float, cached: bool, request: dict
) -> LLMResult:
    """Text, tool calls, images, token counts and cost from a chat completion dict."""
    choice = (raw.get("choices") or [{}])[0]
    refused = choice.get("finish_reason") == config.REFUSAL_FINISH_REASON
    # A refusal can arrive mid-stream; whatever was produced before it is incomplete.
    message = {} if refused else choice.get("message") or {}
    tool_calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw_arguments = function.get("arguments") or ""
        try:
            arguments = json.loads(raw_arguments) if raw_arguments else {}
        except json.JSONDecodeError:
            arguments = None
        if not isinstance(arguments, dict):
            arguments = None
        tool_calls.append(
            ToolCall(
                id=call.get("id", ""),
                name=function.get("name", ""),
                arguments=arguments,
                raw_arguments=raw_arguments,
            )
        )
    images = []
    for image in message.get("images") or []:
        decoded = _decode_image((image.get("image_url") or {}).get("url", ""))
        if decoded is not None:
            images.append(decoded)
    usage = raw.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    prompt_tokens = usage.get("prompt_tokens") or 0
    completion_tokens = usage.get("completion_tokens") or 0
    image_tokens = details.get("image_tokens") or 0
    reported, byok = billed_cost(usage)
    cost = (
        reported
        if reported is not None
        else model.cost_usd(prompt_tokens, completion_tokens - image_tokens, image_tokens)
    )
    history = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        history["tool_calls"] = message["tool_calls"]
    # Anthropic models need their reasoning blocks back when a tool call continues.
    if message.get("reasoning_details"):
        history["reasoning_details"] = message["reasoning_details"]
    return LLMResult(
        text=message.get("content") or "",
        tool_calls=tool_calls,
        finish_reason=choice.get("finish_reason") or "",
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=details.get("reasoning_tokens") or 0,
        cost_usd=cost,
        latency_s=latency_s,
        model_used=raw.get("model") or model.id,
        images=images,
        cached=cached,
        request=request,
        message=history,
        refused=refused,
        annotations=message.get("annotations") or [],
        served_by=model.id,
        cached_prompt_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        byok=byok,
    )


class RateLimiter:
    """At most `per_minute` acquisitions in any sliding window, shared across threads."""

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_minute = per_minute
        self.clock = clock
        self.sleep = sleep
        self.stamps: deque[float] = deque()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        with self.lock:
            while True:
                now = self.clock()
                while self.stamps and now - self.stamps[0] >= config.RATE_WINDOW_S:
                    self.stamps.popleft()
                if len(self.stamps) < self.per_minute:
                    self.stamps.append(now)
                    return
                self.sleep(config.RATE_WINDOW_S - (now - self.stamps[0]))


def _status_message(error: openai.APIStatusError) -> str:
    detail = str(error.message)[:300]
    messages = {
        401: f"OpenRouter rejected the API key. Check {config.OPENROUTER_KEY_ENV}.",
        402: "OpenRouter says the account is out of credit. Add credit on openrouter.ai.",
        403: f"The request was refused by a moderation or policy check ({detail}).",
        404: f"No provider could serve this request ({detail}).",
        408: "The model took too long to answer. Try again.",
        429: "Too many requests right now. Wait a moment and try again.",
    }
    return messages.get(error.status_code, f"The model call failed ({detail}).")


class Backend:
    """Sends requests to OpenRouter or Ollama, with caching and readable errors."""

    def __init__(
        self,
        catalog: dict[str, ModelInfo],
        cache: ResponseCache | None,
        api_key: str | None,
        *,
        client_factory: Callable[[str], Any] | None = None,
        byok_budget_usd: float | None = config.BYOK_BUDGET_USD,
        embedding_cache_dir: Path | None = None,
        ledger: SpendLedger | None = None,
        private: bool = False,
        post: Callable[..., httpx.Response] = httpx.post,
    ) -> None:
        if private and (cache is not None or embedding_cache_dir is not None):
            raise ValueError("A private backend must not write requests or vectors to disk")
        self.catalog = catalog
        self.cache = cache
        self.ledger = ledger if ledger is not None else SpendLedger()
        self.private = private
        self._post = post
        self.api_key = api_key
        self.byok_budget_usd = byok_budget_usd
        self.embedding_cache_dir = embedding_cache_dir
        self._client_factory = client_factory or self._make_client
        self._clients: dict[str, Any] = {}
        self._limiters: dict[str, RateLimiter] = {}
        self._limiters_lock = threading.Lock()

    @property
    def has_openrouter_key(self) -> bool:
        return bool(self.api_key)

    def _make_client(self, provider: str) -> openai.OpenAI:
        if provider == "ollama":
            return openai.OpenAI(
                base_url=config.OLLAMA_BASE_URL,
                api_key=config.OLLAMA_PLACEHOLDER_KEY,
                timeout=config.REQUEST_TIMEOUT_S,
                max_retries=config.CLIENT_MAX_RETRIES,
            )
        return openai.OpenAI(
            base_url=config.OPENROUTER_BASE_URL,
            api_key=self.api_key,
            timeout=config.REQUEST_TIMEOUT_S,
            max_retries=config.CLIENT_MAX_RETRIES,
        )

    def _client(self, provider: str) -> Any:
        if provider == "openrouter" and not self.api_key:
            raise LLMError(
                f"No OpenRouter key found. Set {config.OPENROUTER_KEY_ENV} in your shell, "
                "or pick the local Gemma model."
            )
        if provider not in self._clients:
            self._clients[provider] = self._client_factory(provider)
        return self._clients[provider]

    def _limiter_for(self, model: ModelInfo) -> RateLimiter | None:
        """One limiter per OpenRouter model billed to the balance (BYOK and Ollama are exempt)."""
        if model.provider != "openrouter" or model.id.startswith(config.BYOK_PREFIXES):
            return None
        with self._limiters_lock:
            if model.id not in self._limiters:
                self._limiters[model.id] = RateLimiter(config.OPENROUTER_REQUESTS_PER_MINUTE)
            return self._limiters[model.id]

    def byok_spent(self) -> float:
        """Own-key spend since the cap was set, over every process that shares the ledger."""
        return self.ledger.spent(byok=True, since=config.BYOK_BUDGET_SINCE)

    def _check_cap(self, model: ModelInfo) -> None:
        capped = self.byok_budget_usd is not None and model.id.startswith(config.BYOK_PREFIXES)
        if capped and self.byok_spent() >= self.byok_budget_usd:
            raise SpendCapError(self.byok_budget_usd)

    def model(self, model_id: str) -> ModelInfo:
        try:
            return self.catalog[model_id]
        except KeyError as error:
            raise LLMError(f"Model {model_id} is not available right now.") from error

    def complete(self, request: dict, *, repeat: int = 0) -> LLMResult:
        with tracing.model_call(request["model"], request["messages"]) as observation:
            result = self._complete(request, repeat)
            tracing.record(
                observation,
                output=result.message,
                cost_usd=result.cost_usd,
                input_tokens=result.prompt_tokens,
                output_tokens=result.completion_tokens,
            )
        return result

    def _complete(self, request: dict, repeat: int) -> LLMResult:
        model = self.model(request["model"])
        if self.private and model.provider == "openrouter":
            request = {**request, "provider": dict(config.PRIVATE_PROVIDER_PREFERENCES)}
        key = request_key(request, provider=model.provider, repeat=repeat)
        if self.cache is not None:
            stored = self.cache.get(key)
            if stored is not None:
                return parse_response(
                    stored["response"],
                    model=model,
                    latency_s=stored["latency_s"],
                    cached=True,
                    request=request,
                )
        self._check_cap(model)
        client = self._client(model.provider)
        limiter = self._limiter_for(model)
        if limiter is not None:
            limiter.acquire()
        extra = {name: value for name, value in request.items() if name not in SDK_NAMED_FIELDS}
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=request["model"], messages=request["messages"], extra_body=extra
            )
        except openai.APIConnectionError as error:
            where = (
                "Ollama (is `ollama serve` running?)"
                if model.provider == "ollama"
                else ("OpenRouter")
            )
            raise LLMError(f"Could not reach {where}.") from error
        except openai.APIStatusError as error:
            raise LLMError(_status_message(error)) from error
        latency = time.perf_counter() - started
        raw = response.model_dump()
        if self.cache is not None:
            self.cache.put(key, {"request": request, "response": raw, "latency_s": latency})
        result = parse_response(raw, model=model, latency_s=latency, cached=False, request=request)
        if model.provider == "openrouter":
            self.ledger.record(model.id, result.cost_usd, byok=result.byok, at=raw.get("created"))
        return result

    def decide(self, request: dict) -> DecisionResult:
        """Send one request to OpenRouter's Decisions API, which the OpenAI SDK does not cover."""
        with tracing.model_call(request["model"], request["state"]) as observation:
            result = self._decide(request)
            tracing.record(observation, output=result.answers, cost_usd=result.cost_usd)
        return result

    def _decide(self, request: dict) -> DecisionResult:
        preferences = (
            config.PRIVATE_PROVIDER_PREFERENCES if self.private else config.PROVIDER_PREFERENCES
        )
        request = {**request, "provider": dict(preferences)}
        key = request_key(request, provider="openrouter-decisions")
        stored = self.cache.get(key) if self.cache is not None else None
        if stored is None:
            if not self.api_key:
                raise LLMError(f"No OpenRouter key found. Set {config.OPENROUTER_KEY_ENV}.")
            started = time.perf_counter()
            try:
                response = self._post(
                    config.OPENROUTER_DECISIONS_URL,
                    json=request,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=config.DECISION_TIMEOUT_S,
                )
                response.raise_for_status()
                raw = response.json()
            except (httpx.HTTPError, ValueError) as error:
                raise LLMError("The guard model is unavailable.") from error
            stored = {"response": raw, "latency_s": time.perf_counter() - started}
            cost, byok = billed_cost(raw.get("usage") or {})
            self.ledger.record(request["model"], cost or 0.0, byok=byok)
            if self.cache is not None:
                self.cache.put(key, {"request": request, **stored})
            cached = False
        else:
            cached = True
        raw = stored["response"]
        cost, _ = billed_cost(raw.get("usage") or {})
        return DecisionResult(raw.get("answers") or {}, cost or 0.0, stored["latency_s"], cached)

    def _embedding_path(self, model: str, text: str) -> Path | None:
        if self.embedding_cache_dir is None:
            return None
        digest = hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()
        return Path(self.embedding_cache_dir) / digest[:2] / f"{digest}.npy"

    def _request_embeddings(self, texts: list[str], model: str) -> np.ndarray:
        hosted = "/" in model
        client = self._client("openrouter" if hosted else "ollama")
        # The SDK asks for base64 by default; OpenRouter is asked for plain floats.
        options = {"encoding_format": "float"} if hosted else {}
        try:
            response = client.embeddings.create(model=model, input=texts, **options)
        except (openai.APIConnectionError, openai.APIStatusError) as error:
            raise LLMError(f"The embedding model {model} is unavailable.") from error
        return np.array([item.embedding for item in response.data], dtype=float)

    def embed(
        self, texts: list[str], model: str = config.EMBEDDING_MODEL, *, instruction: str = ""
    ) -> np.ndarray:
        """Unit-length embeddings; each text is stored on disk under the model and the text.

        `instruction` is the task description Qwen3 embedding models expect before the text.
        """
        if instruction:
            texts = [
                config.EMBEDDING_INSTRUCTION_FORMAT.format(instruction=instruction, text=text)
                for text in texts
            ]
        paths = [self._embedding_path(model, text) for text in texts]
        vectors: list[np.ndarray | None] = [
            np.load(path) if path is not None and path.exists() else None for path in paths
        ]
        missing = [index for index, vector in enumerate(vectors) if vector is None]
        if missing:
            fresh = self._request_embeddings([texts[index] for index in missing], model)
            for index, vector in zip(missing, fresh, strict=True):
                vectors[index] = vector
                if paths[index] is not None:
                    paths[index].parent.mkdir(parents=True, exist_ok=True)
                    np.save(paths[index], vector)
        stacked = np.vstack(vectors)
        return stacked / np.linalg.norm(stacked, axis=1, keepdims=True)


def without_reasoning(messages: list[dict]) -> list[dict]:
    """The history without provider reasoning blocks, which only their own model can read."""
    return [
        {name: value for name, value in message.items() if name != "reasoning_details"}
        for message in messages
    ]


def send(
    backend: Backend,
    model_id: str,
    messages: list[dict],
    settings: Mapping[str, Any] | None = None,
    *,
    allow_fallback: bool = True,
    cache_conversation: bool = False,
    repeat: int = 0,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    response_format: dict | None = None,
) -> LLMResult:
    """Build and send one request; a refused request is retried once on the fallback model.

    The returned cost includes the refused attempt, which the provider bills. With no
    fallback (the evaluation, or a model that has none) the refusal is raised.
    """
    body, _ = build_request(
        backend.model(model_id),
        messages,
        settings,
        tools=tools,
        tool_choice=tool_choice,
        response_format=response_format,
        fallbacks=allow_fallback,
        cache_conversation=cache_conversation,
    )
    result = backend.complete(body, repeat=repeat)
    result.served_by = result.served_by or model_id
    if not result.refused:
        return result
    backup = config.REFUSAL_FALLBACKS.get(model_id) if allow_fallback else None
    if backup is None or backup not in backend.catalog:
        raise ModelRefusedError(model_id, [result])
    try:
        retry = send(
            backend,
            backup,
            without_reasoning(messages),
            settings,
            allow_fallback=False,
            cache_conversation=cache_conversation,
            repeat=repeat,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
        )
    except ModelRefusedError as error:
        error.results.insert(0, result)
        raise
    retry.cost_usd += result.cost_usd
    retry.fallback_from = model_id
    return retry


def seed_ledger(ledger: SpendLedger, cache: ResponseCache) -> None:
    """Carry the spend recorded in the response files over to a ledger that does not exist yet."""
    if ledger.exists:
        return
    for entry in cache.entries():
        response = entry.get("response") or {}
        cost, byok = billed_cost(response.get("usage") or {})
        if cost:
            model_id = (entry.get("request") or {}).get("model", "")
            ledger.record(model_id, cost, byok=byok, at=response.get("created") or 0)


def get_backend(*, private: bool = False) -> Backend:
    """Key from the environment, live catalog, local models and the shared spend ledger.

    `private` is what the practice pages use: nothing a candidate typed is written to disk.
    The evaluation and the interviewer portraits keep the response cache.
    """
    try:
        catalog = refresh_catalog()
    except CatalogError:
        catalog = {}
    for model in chat_models(catalog, local_models()):
        catalog.setdefault(model.id, model)
    cache = ResponseCache(config.RESPONSE_CACHE_DIR)
    ledger = SpendLedger(config.SPEND_LEDGER_PATH)
    seed_ledger(ledger, cache)
    return Backend(
        catalog,
        None if private else cache,
        os.environ.get(config.OPENROUTER_KEY_ENV),
        embedding_cache_dir=None if private else config.EMBEDDING_CACHE_DIR,
        ledger=ledger,
        private=private,
    )


class BackendSource:
    """Hands out one backend, and builds a new one while the model list is still missing.

    An app started without internet used to remember the empty list until it was restarted.
    A backend is kept only once it knows the default model.
    """

    def __init__(self, build: Callable[[], Backend]) -> None:
        self._build = build
        self._kept: Backend | None = None
        self._lock = threading.Lock()

    def get(self) -> Backend:
        with self._lock:
            if self._kept is not None:
                return self._kept
            backend = self._build()
            if config.DEFAULT_MODEL in backend.catalog:
                self._kept = backend
            return backend
