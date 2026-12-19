import shutil

import httpx
import pytest

from interview_practice import config
from interview_practice.catalog import (
    CatalogError,
    chat_models,
    load_catalog,
    local_models,
    refresh_catalog,
)


def raise_connect_error(*args, **kwargs):
    raise httpx.ConnectError("refused")


def test_luna_price(catalog):
    assert catalog["openai/gpt-6-luna"].cost_usd(1_000, 500) == pytest.approx(0.00035)


def test_image_output_price(catalog):
    assert catalog[config.IMAGE_MODEL].cost_usd(100, 0, image_tokens=1_000) == pytest.approx(
        100 * 0.5e-6 + 1_000 * 60e-6
    )


def test_supported_parameters(catalog):
    luna = catalog["openai/gpt-6-luna"]
    assert "temperature" not in luna.supported_parameters
    assert "reasoning_effort" in luna.supported_parameters


def test_labels_from_config(catalog):
    assert catalog["openai/gpt-6-luna"].label == config.MODEL_LABELS["openai/gpt-6-luna"]


def test_local_models_empty_when_ollama_down(monkeypatch):
    monkeypatch.setattr(httpx, "get", raise_connect_error)
    assert local_models() == []


def test_gemma_added_when_local(fixture_path):
    gemma = chat_models(load_catalog(fixture_path), ["gemma4:latest", "other:1b"])[-1]
    assert gemma.provider == "ollama" and gemma.cost_usd(10, 10) == 0
    assert "temperature" in gemma.supported_parameters


def test_chat_models_order_and_filter(fixture_path):
    models = chat_models(load_catalog(fixture_path), [])
    assert [model.id for model in models] == list(config.OPENROUTER_CHAT_MODELS)


def test_refresh_falls_back_to_saved_file(tmp_path, monkeypatch, fixture_path):
    saved = tmp_path / "models.json"
    shutil.copy(fixture_path, saved)
    monkeypatch.setattr(httpx, "get", raise_connect_error)
    assert "openai/gpt-6-luna" in refresh_catalog(saved)


def test_refresh_without_network_or_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(httpx, "get", raise_connect_error)
    with pytest.raises(CatalogError):
        refresh_catalog(tmp_path / "missing.json")
