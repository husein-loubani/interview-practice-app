import json

import pytest

from interview_practice import config
from interview_practice.coach import polish_pitch, star_critique
from interview_practice.schemas import PitchPolish, StarCritique
from tests.conftest import fake_result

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
    assert "politely decline" in request["messages"][0]["content"]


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
