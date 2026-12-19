import json

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.cases import load_cases
from interview_practice.evaluation.judge import judge_request, judge_rows
from interview_practice.schemas import JudgeVerdict
from tests.conftest import fake_result

CASES = load_cases()
FLAWED = next(case for case in CASES if case.quality == "flawed")
STRONG = next(case for case in CASES if case.quality == "strong")
ROW = {
    "case_id": FLAWED.case_id,
    "reply": "You said X, which is wrong.",
    "assessment": json.dumps({"factual_errors": ["X is wrong"], "overall": 2}),
    "error": None,
}
VERDICT = JudgeVerdict(
    rationale="named it",
    planted_error_caught=True,
    false_alarm=False,
    specificity=4,
    actionability=4,
    accuracy=5,
    tone=5,
)


def test_judge_request_carries_reference(catalog):
    body = judge_request(FLAWED, ROW, catalog[config.JUDGE_MODEL])
    content = json.dumps(body["messages"])
    assert FLAWED.planted_error in content and "<interviewer_feedback>" in content
    assert body["response_format"]["json_schema"]["name"] == "judge_verdict"
    assert body["model"] == config.JUDGE_MODEL


def test_judge_request_without_planted_error(catalog):
    body = judge_request(STRONG, {**ROW, "case_id": STRONG.case_id}, catalog[config.JUDGE_MODEL])
    assert "No error was planted" in body["messages"][-1]["content"]


def test_judge_rows_columns(make_backend):
    backend = make_backend([fake_result(VERDICT.model_dump_json())])
    rows = pd.DataFrame([ROW, {**ROW, "case_id": STRONG.case_id, "reply": None, "error": "boom"}])
    judged = judge_rows(CASES, rows, backend, workers=1)
    assert len(backend.requests) == 1
    assert bool(judged.loc[0, "caught"]) is True
    assert pd.isna(judged.loc[1, "specificity"])
    assert {
        "caught",
        "false_alarm",
        "specificity",
        "actionability",
        "accuracy",
        "tone",
        "judge_model",
    } <= set(judged)
