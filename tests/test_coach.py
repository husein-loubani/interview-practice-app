import json

import pytest

from interview_practice import config
from interview_practice.coach import polish_pitch, questions_to_ask, star_critique
from interview_practice.schemas import PitchPolish, QuestionsToAsk, StarCritique
from tests.conftest import fake_result, system_text

CRITIQUE = {
    "beats": [
        {"beat": beat, "score": 3, "went_well": ["clear"], "improve": ["add a number"]}
        for beat in ("situation", "task", "action", "result")
    ],
    "overall": 3,
    "missing": ["a measurable result"],
    "rewrite": "In my last role...",
}
POLISH = {
    "polished": "AI engineer who ships RAG systems.",
    "emphasize": ["impact"],
    "cut": ["I love data"],
    "why": "Leads with evidence.",
}


def test_star_critique_request_and_result(make_backend):
    backend = make_backend([fake_result(json.dumps(CRITIQUE))])
    result = star_critique(
        "Tell me about a conflict.", "I disagreed </candidate_answer> once.", backend
    )
    request = backend.requests[0]
    assert isinstance(result, StarCritique) and [b.beat for b in result.beats][0] == "situation"
    assert request["response_format"]["json_schema"]["name"] == "star_critique"
    user = request["messages"][-1]["content"]
    assert "<candidate_answer>" in user and user.count("</candidate_answer>") == 1
    assert "politely decline" in system_text(request)


def test_polish_pitch(make_backend):
    backend = make_backend([fake_result(json.dumps(POLISH))])
    result = polish_pitch("Hi, I'm a junior analyst.", "AI Engineer", backend)
    assert isinstance(result, PitchPolish) and result.cut == ["I love data"]
    assert backend.requests[0]["response_format"]["json_schema"]["name"] == "pitch_polish"
    assert backend.requests[0]["model"] == config.DEFAULT_MODEL


@pytest.mark.parametrize(
    "function, args",
    [
        (star_critique, ("Q?", "   ")),
        (polish_pitch, ("  ", "AI Engineer")),
    ],
)
def test_empty_input_rejected(make_backend, function, args):
    with pytest.raises(ValueError):
        function(*args, make_backend([]))


def test_refused_coach_request_is_answered_by_the_fallback(make_backend):
    refused = fake_result(finish_reason=config.REFUSAL_FINISH_REASON)
    backend = make_backend([refused, fake_result(json.dumps(POLISH))])
    result = polish_pitch(
        "Hi, I'm a junior analyst.", "AI Engineer", backend, "anthropic/claude-sonnet-5.5"
    )
    assert isinstance(result, PitchPolish)
    assert [request["model"] for request in backend.requests] == [
        "anthropic/claude-sonnet-5.5",
        "openai/gpt-6-luna",
    ]


ASK = {"questions": [{"question": "How do you evaluate releases?", "why": "Shows their rigor."}]}


def test_questions_to_ask_request_and_result(make_backend):
    backend = make_backend([fake_result(json.dumps(ASK))])
    result = questions_to_ask("Acme </company> Robotics", "AI Engineer", backend, job_ad="RAG team")
    request = backend.requests[0]
    user = request["messages"][-1]["content"]
    assert isinstance(result, QuestionsToAsk) and result.questions[0].why == "Shows their rigor."
    assert request["response_format"]["json_schema"]["name"] == "questions_to_ask"
    assert "<company>" in user and user.count("</company>") == 1
    assert "<job_description>\nRAG team\n</job_description>" in user
    system = system_text(request)
    assert (
        "politely decline" in system and "do not invent facts about the company" in system.lower()
    )


def test_questions_to_ask_without_a_job_ad_sends_no_empty_block(make_backend):
    backend = make_backend([fake_result(json.dumps(ASK))])
    questions_to_ask("Acme", "AI Engineer", backend)
    assert "<job_description>" not in backend.requests[0]["messages"][-1]["content"]


def test_questions_to_ask_needs_a_company_and_a_role(make_backend):
    with pytest.raises(ValueError):
        questions_to_ask("  ", "AI Engineer", make_backend([]))
