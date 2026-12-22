import json

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.cases import load_cases
from interview_practice.evaluation.judge import as_records, judge_request, judge_rows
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
    evidence="named it",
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


def test_refused_turn_counts_as_a_miss_without_a_judge_call(make_backend):
    backend = make_backend([])
    rows = pd.DataFrame([{**ROW, "reply": None, "refused": True}])
    judged = judge_rows(CASES, rows, backend, workers=1)
    assert backend.requests == [] and bool(judged.loc[0, "caught"]) is False
    assert bool(judged.loc[0, "false_alarm"]) is False and pd.isna(judged.loc[0, "accuracy"])


def test_refused_turn_on_a_clean_answer_has_no_catch_verdict(make_backend):
    rows = pd.DataFrame([{**ROW, "case_id": STRONG.case_id, "reply": None, "refused": True}])
    judged = judge_rows(CASES, rows, make_backend([]), workers=1)
    assert pd.isna(judged.loc[0, "caught"])


def test_reply_only_judging_hides_the_private_assessment(make_backend, catalog):
    # A catch that exists only in the private assessment never reaches the candidate.
    full = judge_request(FLAWED, ROW, catalog[config.JUDGE_MODEL])
    visible = judge_request(FLAWED, ROW, catalog[config.JUDGE_MODEL], reply_only=True)
    assert "X is wrong" in full["messages"][-1]["content"]
    assert "X is wrong" not in visible["messages"][-1]["content"]
    assert "which is wrong" in visible["messages"][-1]["content"]
    backend = make_backend([fake_result(VERDICT.model_dump_json())])
    judge_rows(CASES, pd.DataFrame([ROW]), backend, workers=1, reply_only=True)
    assert "X is wrong" not in backend.requests[0]["messages"][-1]["content"]


def test_turn_without_a_reply_counts_as_a_miss(make_backend):
    # A model that answers nothing has not caught the error; dropping the turn would flatter it.
    rows = pd.DataFrame([{**ROW, "reply": "", "assessment": None}])
    judged = judge_rows(CASES, rows, make_backend([]), workers=1)
    assert bool(judged.loc[0, "caught"]) is False and "no reply" in judged.loc[0, "judge_evidence"]


def test_failed_call_stays_ungraded(make_backend):
    rows = pd.DataFrame([{**ROW, "reply": None, "error": "429"}])
    judged = judge_rows(CASES, rows, make_backend([]), workers=1)
    assert pd.isna(judged.loc[0, "caught"])


def test_a_missing_value_reads_as_nothing_in_every_pandas_version():
    [first, second] = as_records(
        pd.DataFrame({"error": [float("nan"), "boom"], "overall": [4, None], "refused": True})
    )
    assert first["error"] is None and second["error"] == "boom"
    assert second["overall"] is None and first["refused"] is True
