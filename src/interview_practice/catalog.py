"""Model prices and supported parameters, read from the OpenRouter catalog."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from interview_practice import config


class CatalogError(RuntimeError):
    """Neither the live catalog nor a saved copy could be read."""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    label: str
    provider: Literal["openrouter", "ollama"]
    prompt_price: float
    completion_price: float
    image_output_price: float
    supported_parameters: frozenset[str]
    context_length: int | None
    # Per token read from, or written to, the provider's prompt cache (five-minute lifetime).
    cache_read_price: float = 0.0
    cache_write_price: float = 0.0
    long_cache_write_price: float = 0.0

    def cost_usd(self, prompt_tokens: int, completion_tokens: int, image_tokens: int = 0) -> float:
        """Price per token times tokens; image tokens are billed at the image output rate."""
        return (
            prompt_tokens * self.prompt_price
            + completion_tokens * self.completion_price
            + image_tokens * self.image_output_price
        )


def _price(pricing: dict, field: str) -> float:
    return float(pricing.get(field) or 0.0)


def _model_from_entry(entry: dict) -> ModelInfo:
    pricing = entry.get("pricing", {})
    return ModelInfo(
        id=entry["id"],
        label=config.MODEL_LABELS.get(entry["id"], entry.get("name", entry["id"])),
        provider="openrouter",
        prompt_price=_price(pricing, "prompt"),
        completion_price=_price(pricing, "completion"),
        image_output_price=_price(pricing, "image_output"),
        supported_parameters=frozenset(entry.get("supported_parameters", [])),
        context_length=entry.get("context_length"),
        cache_read_price=_price(pricing, "input_cache_read"),
        cache_write_price=_price(pricing, "input_cache_write"),
        long_cache_write_price=_price(pricing, "input_cache_write_1h"),
    )


def load_catalog(path: Path = config.CATALOG_PATH) -> dict[str, ModelInfo]:
    """Parse a saved copy of the OpenRouter models endpoint."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    return {entry["id"]: _model_from_entry(entry) for entry in entries}


def refresh_catalog(path: Path = config.CATALOG_PATH) -> dict[str, ModelInfo]:
    """Fetch current prices, save them, and fall back to the saved copy when offline."""
    try:
        response = httpx.get(config.OPENROUTER_MODELS_URL, timeout=config.CATALOG_TIMEOUT_S)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as error:
        if Path(path).exists():
            return load_catalog(path)
        raise CatalogError(f"Model catalog unavailable: {error}") from error
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload), encoding="utf-8")
    return load_catalog(path)


def local_models() -> list[str]:
    """Model names Ollama serves on this machine, or an empty list when it is not running."""
    try:
        response = httpx.get(config.OLLAMA_TAGS_URL, timeout=config.OLLAMA_PROBE_TIMEOUT_S)
        response.raise_for_status()
        return [model["name"] for model in response.json().get("models", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        return []


def _local_model(model_id: str) -> ModelInfo:
    return ModelInfo(
        id=model_id,
        label=config.MODEL_LABELS.get(model_id, model_id),
        provider="ollama",
        prompt_price=0.0,
        completion_price=0.0,
        image_output_price=0.0,
        supported_parameters=frozenset(config.OLLAMA_SUPPORTED_PARAMETERS),
        context_length=None,
    )


def chat_models(catalog: dict[str, ModelInfo], local: list[str]) -> list[ModelInfo]:
    """The allowed OpenRouter chat models in config order, then Gemma if Ollama serves it."""
    models = [
        catalog[model_id] for model_id in config.OPENROUTER_CHAT_MODELS if model_id in catalog
    ]
    if config.LOCAL_CHAT_MODEL in local:
        models.append(_local_model(config.LOCAL_CHAT_MODEL))
    return models
