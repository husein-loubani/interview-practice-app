"""Shared fixtures: a trimmed model catalog and a scripted fake backend."""

from __future__ import annotations

from pathlib import Path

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
