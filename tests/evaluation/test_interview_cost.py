import json

import pandas as pd
import pytest

from interview_practice import config
from interview_practice.catalog import ModelInfo
from interview_practice.evaluation.cases import load_cases
from interview_practice.evaluation.interview_cost import (
    interview_cases,
    price_summary,
    run_interview,
    slow_candidate_cost,
)
from tests.conftest import fake_result
from tests.test_interview import assessment, question_set
from tests.test_keypoints import reviewed

REPORT = {
    "overall": 1,
    "dimension_averages": {"correctness": 1, "depth": 1, "communication": 1, "structure": 1},
    "strengths": [],
    "priorities": [],
    "study_plan": [],
    "verdict": "ok",
}


def scripted(turns):
    record = [("record_assessment", assessment(3))]
    return [
        question_set("A?", "B?"),
        *(reviewed("checked", cost=0.005) for _ in range(2)),
        fake_result("Hello", cost=0.01),
        *[
            item
            for _ in range(turns)
            for item in (fake_result("", record, cost=0.02), fake_result("Next", cost=0.03))
        ],
        fake_result(json.dumps(REPORT), cost=0.05),
    ]


@pytest.mark.parametrize("marked", [True, False])
def test_an_interview_is_priced_call_by_call(make_backend, marked):
    cases = interview_cases(load_cases(), 2)
    backend = make_backend(scripted(2))
    calls = run_interview(cases, backend, run=0, cache_conversation=marked)
    assert list(calls["step"]) == [
        "questions",
        *["key points"] * 2,
        "opening",
        *["answer 1"] * 2,
        *["answer 2"] * 2,
        "report",
    ]
    assert calls["cost_usd"].sum() == pytest.approx(0.17)
    last_turn = backend.requests[-2]["messages"]
    marks = [m["role"] for m in last_turn if isinstance(m["content"], list)]
    assert marks == (["system", "user"] if marked else ["system"])
    # The answers are to our questions, so the plan in the prompt has to hold them.
    assert cases[1].question in last_turn[0]["content"][0]["text"]


def test_every_run_has_a_code_the_provider_has_not_seen(make_backend):
    cases = interview_cases(load_cases(), 2)
    prompts = set()
    for run in range(config.PRICE_RUNS):
        backend = make_backend(scripted(2))
        run_interview(cases, backend, run=run, cache_conversation=False)
        prompts.add(backend.requests[3]["messages"][0]["content"][0]["text"])
    assert len(prompts) == config.PRICE_RUNS


def test_summary_separates_the_arms():
    rows = [(False, "answer 1", 0.1), (False, "answer 2", 0.3), (True, "answer 1", 0.1)]
    rows += [(True, "answer 2", 0.1)]
    calls = pd.DataFrame(rows, columns=["cache_conversation", "step", "cost_usd"]).assign(
        run=0, prompt_tokens=100, cached_tokens=[0, 0, 50, 100]
    )
    plain, marked = price_summary(calls).to_dict("records")
    assert plain["interview_usd"] == pytest.approx(0.4)
    assert plain["last_answer_usd"] == pytest.approx(0.3)
    assert marked["cached_share"] == pytest.approx(0.75)


def test_slow_candidate_by_hand():
    model = ModelInfo("m", "m", "openrouter", 1.0, 0.0, 0.0, frozenset(), None, 0.1, 1.25, 2.0)
    rows = [("opening", 100), ("answer 1", 150), ("answer 1", 170), ("report", 50)]
    calls = pd.DataFrame(rows, columns=["step", "prompt_tokens"]).assign(
        run=0, cache_conversation=True, completion_tokens=0
    )
    costs = slow_candidate_cost(calls, model).iloc[0]
    assert costs["no_mark"] == pytest.approx(470)
    # Written twice (100 and 150 tokens at 1.25), read once within the turn, 20 new, the report.
    assert costs["five_minutes"] == pytest.approx(125 + 187.5 + 15 + 20 + 50)
    # The 100 tokens of the opening are read back in the next turn.
    assert costs["one_hour"] == pytest.approx(200 + (10 + 100) + (15 + 20) + 50)
