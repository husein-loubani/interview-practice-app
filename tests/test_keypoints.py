"""The second look at the key points a model wrote."""

import json

import pytest

from interview_practice import config
from interview_practice.interview import create_session, open_interview, prepare_questions
from interview_practice.keypoints import review_one, review_points
from interview_practice.llm import BilledError, LLMError
from interview_practice.schemas import InterviewQuestion, PlannedQuestion
from tests.conftest import fake_result, system_text
from tests.test_interview import CTX, question, question_set


def reviewed(*points, extra=(), cost=0.0):
    body = {"key_points": list(points), "extra_points": list(extra)}
    return fake_result(json.dumps(body), cost=cost)


def planned(text="Q1?"):
    return InterviewQuestion(**question(text))


def test_the_review_replaces_the_points_and_nothing_else(make_backend):
    backend = make_backend([reviewed("right", "added", extra=("nice",), cost=0.002)])
    result, cost = review_one(planned(), "hard", backend)
    assert result == PlannedQuestion(
        **question("Q1?") | {"key_points": ["right", "added"], "extra_points": ["nice"]}
    )
    assert cost == 0.002


def test_the_reviewer_sees_the_question_the_level_and_every_point(make_backend):
    backend = make_backend([reviewed("a")])
    review_one(planned(), "hard", backend)
    request = backend.requests[0]
    asked = request["messages"][-1]["content"]
    assert request["model"] == config.POINT_REVIEW_MODEL
    for part in ("Q1?", "Senior", "- point a", "- point b"):
        assert part in asked


@pytest.mark.parametrize(
    ("answer", "price"),
    [
        (LLMError("busy"), 0.0),
        (BilledError("refused", [fake_result(cost=0.01)]), 0.01),
        (fake_result("no json", cost=0.003), 0.003),
        (reviewed(cost=0.003), 0.003),
    ],
    ids=["failed", "failed and billed", "not readable", "no points"],
)
def test_a_review_that_fails_keeps_the_question_and_its_price(make_backend, answer, price):
    assert review_one(planned(), "easy", make_backend([answer])) == (planned(), price)


def test_several_reviews_keep_the_order_and_add_up(make_backend):
    def echo(request):
        name = request["messages"][-1]["content"].split("?")[0][-2:]
        return reviewed(f"points of {name}", cost=0.001)

    questions = [planned(f"Q{number}?") for number in range(1, 6)]
    results, cost = review_points(questions, "easy", make_backend([echo] * 5))
    assert [item.key_points for item in results] == [[f"points of Q{n}"] for n in range(1, 6)]
    assert cost == pytest.approx(0.005)
    assert review_points([], "easy", make_backend()) == ([], 0.0)


def test_the_interviewer_gets_the_reviewed_points(make_backend):
    script = [
        question_set("Q1?"),
        reviewed("checked point", extra=("bonus",), cost=0.002),
        fake_result("Hi! Q1?"),
    ]
    backend = make_backend(script)
    session = create_session(CTX)
    session.review_points = True
    stages = []
    prepare_questions(session, backend, None, use_guard=False, progress=stages.append)
    open_interview(session, backend)
    prompt = system_text(backend.requests[-1])
    assert "Key points: checked point" in prompt and "point a" not in prompt
    assert "never a gap when missing: bonus" in prompt
    assert stages == ["writing_questions", "reviewing_points"]
    assert session.spend_usd == pytest.approx(0.002)


def test_the_evaluated_setup_does_not_review(make_backend):
    session = create_session(CTX)
    backend = make_backend([question_set("Q1?")])
    prepare_questions(session, backend, None, use_guard=False)
    assert len(backend.requests) == 1
