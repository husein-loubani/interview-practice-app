import json

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from interview_practice import catalog, config, llm, ui
from interview_practice.schemas import GuardVerdict, InterviewPlan
from tests.conftest import FakeBackend, fake_result

PAGES = [
    "app_pages/mock_interview.py",
    "app_pages/prep_plan.py",
    "app_pages/questions_to_ask.py",
    "app_pages/answer_coach.py",
    "app_pages/pitch_polisher.py",
    "app_pages/guidelines.py",
    "app_pages/prompt_lab.py",
    "app_pages/security_lab.py",
    "app_pages/evaluation.py",
    "app_pages/calibration.py",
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
    "summary": "Good.",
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
    at.button(key="generate_questions").click().run()
    # The whole question list is shown, numbered, before the interview starts.
    preview = " ".join(item.value for item in at.markdown)
    assert not at.exception and "Q1?" in preview and "Q2?" in preview
    assert 'class="step-number"' in preview and not at.chat_input
    at.button(key="start_interview").click().run()
    assert not at.exception and any("Welcome!" in item.value for item in at.markdown)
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


def test_calibration_page_saves_scores(patched_app, monkeypatch, tmp_path):
    sheet = tmp_path / "calibration.csv"
    pd.DataFrame(
        {
            "sample_id": [3, 7],
            "question": ["Q1?", "Q2?"],
            "answer": ["A1", "A2"],
            "planted_error": ["E1", None],
            "reply": ["R1", "R2"],
            "factual_errors": ["", ""],
            "human_caught": [None, None],
            "human_accuracy": [None, None],
            "human_actionability": [None, None],
        }
    ).to_csv(sheet, index=False)
    monkeypatch.setattr(config, "CALIBRATION_PATH", sheet)
    at = patched_app.switch_page("app_pages/calibration.py").run()
    assert not at.exception and any("1 of 2" in item.value for item in at.markdown)
    at.button(key="save_score").click().run()
    saved = pd.read_csv(sheet)
    assert saved.loc[0, "human_accuracy"] == 3 and not at.exception


def test_fallback_notice_names_both_models():
    notice = ui.fallback_notice("anthropic/claude-sonnet-5.5", "openai/gpt-6-luna")
    assert "Claude Sonnet 5.5" in notice and "GPT-6 Luna" in notice


def test_chips_escape_model_text():
    html = ui.chips_html(["RAG", "<script>alert(1)</script>"])
    assert html.count('class="chip"') == 2 and "<script>" not in html
    assert "&lt;script&gt;" in html and "\n" not in html


def test_steps_are_a_numbered_list_with_an_optional_second_line():
    html = ui.steps_html([("Learn BM25", "Read the scoring formula."), ("Build a retriever", "")])
    assert html.startswith('<ol class="steps">') and html.count("<li>") == 2
    assert '<span class="step-number" aria-hidden="true">2</span>' in html
    assert html.count('class="step-detail"') == 1 and "\n" not in html


def test_steps_escape_model_text_and_can_be_cards():
    html = ui.steps_html([("<b>Why</b>", "a & b")], cards=True)
    assert 'class="steps step-cards"' in html and "&lt;b&gt;" in html and "a &amp; b" in html


def test_generating_a_new_set_replaces_the_preview(patched_app, fake):
    fake.responses = [
        fake_result(json.dumps({"questions": [question("Old one?")] * 5})),
        fake_result(json.dumps({"questions": [question("New one?")] * 5})),
    ]
    at = patched_app
    at.button(key="generate_questions").click().run()
    at.button(key="regenerate_questions").click().run()
    preview = " ".join(item.value for item in at.markdown)
    assert not at.exception and "New one?" in preview and "Old one?" not in preview


def test_seniority_levels_map_to_the_three_difficulties(patched_app):
    levels = next(box for box in patched_app.selectbox if box.label == "Seniority level")
    assert levels.options == ["Junior (easy)", "Mid-level (medium)", "Senior (hard)"]
    assert levels.value == "medium"


PLAN = InterviewPlan(
    role_summary="Builds RAG systems.",
    key_skills=["RAG", "Evaluation"],
    interview_topics=["Chunking strategies"],
    rounds=[{"name": "Technical", "likely_questions": ["How do you chunk documents?"]}],
    study_plan=[{"title": "Rebuild a retriever", "detail": "Index 100 documents and measure it."}],
)


def test_job_analyzer_shows_skill_chips_topics_and_a_numbered_plan(patched_app):
    at = patched_app.switch_page("app_pages/prep_plan.py").run()
    at.session_state["prep_plan"] = ui.Kept(PLAN, ("", ""))
    at.run()
    page = " ".join(item.value for item in at.markdown)
    assert not at.exception and 'class="chip">RAG<' in page
    assert "Chunking strategies" in page and "Rebuild a retriever" in page
    assert 'class="step-number"' in page


def test_questions_to_ask_page_lists_numbered_cards(patched_app, fake):
    fake.responses = [
        fake_result(
            json.dumps(
                {
                    "questions": [
                        {"question": "How do you measure quality?", "why": "Shows their metrics."}
                    ]
                }
            )
        )
    ]
    at = patched_app.switch_page("app_pages/questions_to_ask.py").run()
    at.text_input(key="ask_company").set_value("Acme Robotics")
    at.text_input(key="ask_role").set_value("AI Engineer").run()
    at.button(key="suggest_questions").click().run()
    page = " ".join(item.value for item in at.markdown)
    assert not at.exception and "How do you measure quality?" in page
    assert "Shows their metrics." in page and "step-cards" in page
    assert "Acme Robotics" in fake.requests[0]["messages"][-1]["content"]


def test_plain_steps_drop_the_title_weight_for_long_sentences():
    assert 'class="steps step-plain"' in ui.steps_html([("A long question?", "")], plain=True)


def test_scoreboard_rows_show_one_badge_per_answer():
    html = ui.score_rows_html([4, 2])
    assert html.count('class="score-row"') == 2 and "Question 2" in html
    assert 'score-low">2/5' in html and 'score-high">4/5' in html


def test_kept_result_knows_when_its_inputs_changed():
    kept = ui.Kept("result", ("old text", "role"))
    assert not kept.stale(("old text", "role")) and kept.stale(("new text", "role"))


def test_changed_settings_block_starting_on_the_old_questions(patched_app, fake):
    fake.responses = [fake_result(json.dumps({"questions": [question("Q1?")] * 5}))]
    at = patched_app
    at.button(key="generate_questions").click().run()
    assert not at.button(key="start_interview").disabled
    next(box for box in at.selectbox if box.label == "Seniority level").select("hard").run()
    assert at.button(key="start_interview").disabled
    assert any("changed" in item.value for item in at.warning)


def test_polished_pitch_keeps_the_text_it_was_made_from(patched_app, fake):
    polish = {"polished": "Better.", "emphasize": ["impact"], "cut": ["filler"], "why": "x"}
    fake.responses = [fake_result(json.dumps(polish))]
    at = patched_app.switch_page("app_pages/pitch_polisher.py").run()
    pitch = next(area for area in at.text_area if area.label == "Your elevator pitch")
    pitch.set_value("First draft of my pitch").run()
    next(button for button in at.button if button.label == "Polish my pitch").click().run()
    pitch = next(area for area in at.text_area if area.label == "Your elevator pitch")
    pitch.set_value("A completely different pitch").run()
    page = " ".join(item.value for item in at.markdown)
    assert "First draft of my pitch" in page and not at.exception
    assert any(ui.STALE_NOTE in item.value for item in at.caption)


def test_candidate_can_end_the_interview_and_still_get_a_report(patched_app, fake):
    fake.responses = [
        fake_result(json.dumps({"questions": [question("Q1?"), question("Q2?")] * 3})),
        fake_result("Welcome! First question: Q1?"),
        fake_result(ALLOW),
        fake_result("", [("record_assessment", ASSESSMENT)]),
        fake_result("Good answer. Next: Q2?"),
    ]
    at = patched_app
    at.button(key="generate_questions").click().run()
    at.button(key="start_interview").click().run()
    at.chat_input[0].set_value("RAG retrieves passages before generating").run()
    at.button(key="end_interview").click().run()
    assert not at.exception and any(button.key == "final_report" for button in at.button)
    assert any("ended the interview" in item.value for item in at.success)


def test_interview_can_be_ended_before_the_first_answer(patched_app, fake):
    fake.responses = [
        fake_result(json.dumps({"questions": [question("Q1?")] * 5})),
        fake_result("Welcome! First question: Q1?"),
    ]
    at = patched_app
    at.button(key="generate_questions").click().run()
    at.button(key="start_interview").click().run()
    at.button(key="end_interview").click().run()
    assert not at.exception and any("no report" in item.value for item in at.info)


def test_guidelines_say_when_they_belong_to_another_choice(patched_app, fake):
    rubric = {
        "round_type": "technical",
        "criteria": [
            {
                "name": "Retrieval",
                "what_good_looks_like": "Explains trade-offs",
                "anchors": [{"level": 1, "description": "vague"}],
            }
        ],
        "red_flags": ["Cannot explain embeddings"],
    }
    fake.responses = [fake_result(json.dumps(rubric))]
    at = patched_app.switch_page("app_pages/guidelines.py").run()
    next(button for button in at.button if button.label == "Write the guidelines").click().run()
    assert not any(ui.STALE_NOTE in item.value for item in at.caption)
    at.radio[0].set_value("behavioral").run()
    assert any(ui.STALE_NOTE in item.value for item in at.caption) and not at.exception
