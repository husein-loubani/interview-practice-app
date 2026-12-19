import json

import pytest
from streamlit.testing.v1 import AppTest

from interview_practice import catalog, config, llm, ui
from interview_practice.schemas import GuardVerdict
from tests.conftest import FakeBackend, fake_result

PAGES = [
    "app_pages/mock_interview.py",
    "app_pages/prep_plan.py",
    "app_pages/guidelines.py",
    "app_pages/prompt_lab.py",
    "app_pages/security_lab.py",
    "app_pages/evaluation.py",
]
TIMEOUT = 30


def question(text):
    return {
        "question": text,
        "track": "rag_and_retrieval",
        "difficulty": "medium",
        "key_points": ["a", "b"],
        "follow_up": "Why?",
    }


ASSESSMENT = {
    "analysis": "Good.",
    "scores": {"correctness": 4, "depth": 3, "communication": 4, "structure": 4},
    "strengths": ["clear"],
    "gaps": ["no numbers"],
    "factual_errors": [],
    "overall": 4,
}
ALLOW = GuardVerdict(on_topic=True, injection_attempt=False, reason="answer").model_dump_json()


@pytest.fixture
def fake(catalog):
    return FakeBackend([], catalog)


@pytest.fixture
def patched_app(monkeypatch, fake):
    monkeypatch.setattr(ui, "backend", lambda: fake)
    monkeypatch.setattr(ui, "memory", lambda: None)
    monkeypatch.setattr(ui, "portrait", lambda persona, track: None)
    return AppTest.from_file("streamlit_app.py", default_timeout=TIMEOUT).run()


def test_app_loads_without_key(monkeypatch, fixture_path):
    monkeypatch.delenv(config.OPENROUTER_KEY_ENV, raising=False)
    monkeypatch.setattr(llm, "refresh_catalog", lambda: catalog.load_catalog(fixture_path))
    monkeypatch.setattr(llm, "local_models", lambda: [])
    ui._cached_backend.clear()
    at = AppTest.from_file("streamlit_app.py", default_timeout=TIMEOUT).run()
    ui._cached_backend.clear()
    assert not at.exception
    assert any(config.OPENROUTER_KEY_ENV in item.value for item in [*at.warning, *at.error])


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page, patched_app):
    assert not patched_app.switch_page(page).run().exception


def test_practice_page_has_no_model_settings(patched_app):
    labels = [item.label for item in [*patched_app.slider, *patched_app.select_slider]]
    assert not set(labels) & set(ui.SETTING_LABELS.values())


def test_mock_interview_flow(patched_app, fake):
    fake.responses = [
        fake_result(json.dumps({"questions": [question("Q1?"), question("Q2?")] * 3})),
        fake_result("Welcome! First question: Q1?"),
        fake_result(ALLOW),
        fake_result("", [("record_assessment", ASSESSMENT)], cost=0.001),
        fake_result("Good answer. Next: Q2?", cost=0.001),
    ]
    at = patched_app
    at.button(key="start_interview").click().run()
    assert not at.exception and any("Q1?" in item.value for item in at.markdown)
    at.chat_input[0].set_value("RAG retrieves passages before generating").run()
    assert not at.exception
    assert any("4/5" in item.value for item in at.markdown)
    assert any("Next: Q2?" in item.value for item in at.markdown)


def test_prompt_lab_hides_unsupported_settings(patched_app):
    at = patched_app.switch_page("app_pages/prompt_lab.py").run()
    labels = [item.label for item in [*at.slider, *at.select_slider]]
    assert "Temperature" not in labels and "Reasoning effort" in labels


def test_score_badge_levels():
    assert 'score-low">2/5' in ui.score_badge(2)
    assert 'score-mid">3/5' in ui.score_badge(3)
    assert 'score-high">5/5' in ui.score_badge(5)
