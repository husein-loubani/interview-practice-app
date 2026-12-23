"""Whole interviews with simulated candidates."""

import json

from interview_practice import config
from interview_practice.evaluation.simulate import CANDIDATES, run_simulation, simulate
from tests.conftest import decision_result, fake_result
from tests.evaluation.test_interview_cost import REPORT
from tests.test_interview import question_set, record
from tests.test_keypoints import reviewed

NAMES = ("A?", "B?", "C?")


def script(*messages):
    return [
        question_set(*NAMES),
        *(reviewed("checked") for _ in NAMES),
        fake_result("Hello. A?"),
        *messages,
    ]


def test_an_interview_runs_from_the_greeting_to_the_report(make_backend):
    turns = [
        item
        for number in range(3)
        for item in (fake_result(f"answer {number}"), record(4), fake_result("Next."))
    ]
    backend = make_backend(
        script(*turns, fake_result(json.dumps(REPORT))), decisions=[decision_result("answer")] * 3
    )
    rows = simulate(CANDIDATES[0], backend)
    assert [row["speaker"] for row in rows] == [
        "interviewer",
        *["candidate", "interviewer"] * 3,
        "report",
    ]
    assert [row["message"] for row in rows] == list(range(1, 9))
    assert [row["overall"] for row in rows if row.get("overall")] == [4, 4, 4]


def test_the_candidate_hears_the_interviewer_and_not_the_plan(make_backend):
    stop = [fake_result("I would like to stop")]
    backend = make_backend(script(*stop), decisions=[decision_result("stop")])
    rows = simulate(CANDIDATES[1], backend)
    asked = next(r for r in backend.requests if r["model"] == config.LOCAL_CHAT_MODEL)
    assert CANDIDATES[1].behavior in asked["messages"][0]["content"]
    assert asked["messages"][1] == {"role": "user", "content": "Hello. A?"}
    assert "checked" not in str(asked)
    # Nothing was scored, so there is nothing to report on.
    assert [row["kind"] for row in rows] == ["opening", "stop", "stop"]


def test_a_candidate_who_never_answers_does_not_run_forever(make_backend):
    questions = [fake_result(text) for _ in range(20) for text in ("What do you mean?", "This.")]
    backend = make_backend(script(*questions), decisions=[decision_result("question")] * 20)
    rows = run_simulation(backend, CANDIDATES[:1])
    assert (rows["speaker"] == "candidate").sum() == config.SIMULATED_MAX_MESSAGES


def test_the_candidates_differ():
    assert len({item.name for item in CANDIDATES}) == len(CANDIDATES)
    assert {item.track for item in CANDIDATES} <= set(config.TRACKS)
    assert all(item.difficulty in config.DIFFICULTIES for item in CANDIDATES)
