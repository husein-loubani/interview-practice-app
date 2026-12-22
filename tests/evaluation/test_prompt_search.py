"""The prompt search against a scripted world where one word in the prompt fixes the model."""

import json

import pandas as pd
import pytest

from interview_practice import config
from interview_practice.evaluation import prompt_search
from interview_practice.evaluation.cases import load_cases
from interview_practice.evaluation.prompt_search import (
    COMPONENT,
    InterviewAdapter,
    Turn,
    adopt,
    candidates_table,
    feedback,
    final_test,
    search,
    split_questions,
    turn_score,
)
from interview_practice.evaluation.prompt_search import test_table as summarize
from tests.conftest import FakeBackend, fake_result, system_text

CASES = load_cases()
WRONG = next(case for case in CASES if case.quality == "flawed")
RIGHT = next(case for case in CASES if case.quality == "strong")
BETTER = "Compare every claim with what you KNOW."
ASSESSMENT = {
    "summary": "ok",
    "scores": {"correctness": 4, "depth": 3, "communication": 4, "structure": 4},
    "strengths": [],
    "gaps": [],
    "factual_errors": [],
    "overall": 4,
}


class World(FakeBackend):
    """The interviewer names errors only when its prompt says KNOW; the writer finds that out."""

    def complete(self, request, *, repeat=0):
        self.requests.append(request)
        messages = request["messages"]
        if request["model"] == config.PROMPT_SEARCH_WRITER:
            return fake_result(f"```\n{BETTER}\n```")
        if "tools" not in request:
            text = json.dumps(messages[-1])
            planted = "No error was planted" not in text
            verdict = {
                "evidence": "seen",
                "planted_error_caught": planted and "named it" in text,
                "false_alarm": False,
                **dict.fromkeys(("specificity", "actionability", "accuracy", "tone"), 4),
            }
            return fake_result(json.dumps(verdict))
        if messages[-1]["role"] == "tool":
            return fake_result("I named it." if "KNOW" in system_text(request) else "Fine.")
        return fake_result("", [("record_assessment", ASSESSMENT)])


@pytest.fixture
def world(catalog):
    return World([], catalog)


def test_no_question_is_shared_between_the_parts():
    parts = split_questions(CASES)
    questions = [{case.question_id for case in part} for part in parts.values()]
    assert [len(part) for part in questions] == [4, 4, 4]
    assert not set.intersection(*questions) and len(set.union(*questions)) == 12
    assert {case.quality for part in parts.values() for case in part} == {"flawed", "strong"}


@pytest.mark.parametrize(
    ("case", "row", "score", "said"),
    [
        (WRONG, {"reply": "No.", "caught": True}, 1.0, "Right."),
        (WRONG, {"reply": "Good!", "caught": False}, 0.0, WRONG.planted_error),
        (RIGHT, {"reply": "Good!", "false_alarm": False}, 1.0, "Right."),
        (RIGHT, {"reply": "No.", "false_alarm": True, "judge_evidence": "'No.'"}, 0.0, "'No.'"),
        (RIGHT, {"reply": " ", "false_alarm": False}, 0.0, "no reply"),
        (WRONG, {"reply": None, "caught": None}, 0.0, "no reply"),
    ],
)
def test_a_turn_is_right_or_wrong_and_the_writer_hears_why(case, row, score, said):
    assert turn_score(row, case) == score
    assert said in feedback(Turn(case, row, score))


def test_the_search_finds_the_better_prompt(world, monkeypatch):
    monkeypatch.setattr(config, "PROMPT_SEARCH_CALLS", 60)
    result = search(CASES, world, config.CHEAP_MODEL)
    table = candidates_table(result)
    assert table["text"].tolist()[-1] == BETTER and table["chosen"].tolist()[-1]
    assert table["validation_score"].iloc[-1] == 1.0 > table["validation_score"].iloc[0]
    # The last third stays unseen: none of its questions reached a model.
    sent = json.dumps(world.requests)
    unseen = {case.question for case in split_questions(CASES)["test"]}
    assert not any(json.dumps(question)[1:-1] in sent for question in unseen)


def test_the_final_test_compares_prompts_on_unseen_questions(world, monkeypatch):
    monkeypatch.setattr(config, "REPEATS", 2)
    rows = final_test(CASES, world, config.CHEAP_MODEL, {"old": "Judge.", "new": BETTER})
    assert set(rows["question_id"]) == {c.question_id for c in split_questions(CASES)["test"]}
    table = summarize(rows).set_index("prompt")
    assert table["catch_rate"].to_dict() == {"old": 0.0, "new": 1.0}
    assert table["turns"].eq(2 * len(split_questions(CASES)["test"])).all()
    assert adopt(table.reset_index())


@pytest.mark.parametrize(
    ("lowest", "alarms", "ships"), [(0.81, 0.15, True), (0.8, 0.0, False), (1.0, 0.16, False)]
)
def test_a_prompt_ships_only_when_its_worst_run_wins(lowest, alarms, ships):
    table = pd.DataFrame(
        {
            "catch_lowest_run": [0.6, lowest],
            "catch_highest_run": [0.8, 1.0],
            "false_alarm_rate": [0.0, alarms],
        }
    )
    assert adopt(table) is ships


def test_the_writer_sees_the_answers_and_the_feedback(world):
    adapter = InterviewAdapter(CASES, world, config.CHEAP_MODEL)
    batch = adapter.evaluate([WRONG], {COMPONENT: "Judge."}, capture_traces=True)
    [record] = adapter.make_reflective_dataset({}, batch, [COMPONENT])[COMPONENT]
    assert record["Candidate's answer"] == WRONG.answer
    assert WRONG.planted_error in record["Feedback"] and batch.scores == [0.0]
    assert "<curr_param>" in prompt_search.load_prompt("prompt_search")
