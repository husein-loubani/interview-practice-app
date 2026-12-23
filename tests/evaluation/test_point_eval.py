"""Do the reviewed key points close the gaps a person found?"""

import json

import pandas as pd
import pytest

from interview_practice import config
from interview_practice.evaluation.cases import load_cases
from interview_practice.evaluation.hand_checks import SHEETS, read_sheet
from interview_practice.evaluation.point_eval import (
    AS_WRITTEN,
    judge_points,
    load_remarks,
    point_table,
    run_point_review,
    score_change_table,
    sheet_question,
    with_reviewed_points,
)
from interview_practice.llm import LLMError
from tests.conftest import fake_result
from tests.test_keypoints import reviewed

SHEET_ROW = {
    "sample_id": "2",
    "track": "llm_fundamentals",
    "asked_level": "easy",
    "question": "What is attention?",
    "key_points": '["weights", "values"]',
}
REMARKS = pd.DataFrame(
    [
        ("2", "missing", "several heads"),
        ("2", "missing", "masking"),
        ("2", "wrong", "values are weights"),
    ],
    columns=["sample_id", "kind", "remark"],
)


def verdict(*statuses, wrong=()):
    remarks = [
        {"number": number, "evidence": "", "status": status}
        for number, status in enumerate(statuses, start=1)
    ]
    return fake_result(json.dumps({"remarks": remarks, "wrong_points": list(wrong)}))


def by_prompt(request):
    """One script for parallel calls: the reviewer and the judge have different system prompts."""
    asked = request["messages"][-1]["content"]
    if "Remarks:" not in asked:
        return reviewed("weights", "several heads", extra=("masking",), cost=0.004)
    if "A strong candidate may add:" in asked:
        return verdict("yes", "yes", "yes")
    return verdict("no", "no", "partly", wrong=["values are weights"])


def test_every_remark_belongs_to_a_checked_question_with_something_missing():
    sheet = read_sheet(SHEETS["questions"]).set_index("sample_id")
    remarks = load_remarks()
    assert set(remarks["kind"]) == {"missing", "wrong"}
    noted = sheet.loc[remarks["sample_id"].unique()]
    assert set(noted["points_fit"]) == {"partly"}
    assert len(noted) == (sheet["points_fit"] != "yes").sum()
    wrong = remarks.loc[remarks["kind"] == "wrong", "sample_id"].unique()
    assert set(wrong) == set(sheet.index[sheet["points_correct"] != "yes"])


def test_before_and_after_are_judged_on_the_same_remarks(make_backend):
    backend = make_backend([by_prompt] * 3)
    versions, checks = run_point_review(
        pd.DataFrame([SHEET_ROW]), REMARKS, backend, [config.POINT_REVIEW_MODEL]
    )
    before, after = point_table(versions, checks).to_dict("records")
    assert (before["points"], before["missing_added"], before["wrong_fixed"]) == (AS_WRITTEN, 0, 0)
    assert (before["questions_complete"], before["claims_judged_wrong"]) == (0, 1)
    assert (after["missing_added"], after["wrong_fixed"]) == (2, 1)
    assert after["questions_complete"] == 1
    assert (after["key_points"], after["extra_points"]) == (2, 1)
    assert after["cost_per_question"] == pytest.approx(0.004)


def test_the_reviewer_never_sees_the_remarks(make_backend):
    backend = make_backend([by_prompt] * 3)
    run_point_review(pd.DataFrame([SHEET_ROW]), REMARKS, backend, [config.POINT_REVIEW_MODEL])
    reviews = [r for r in backend.requests if "Remarks:" not in r["messages"][-1]["content"]]
    assert len(reviews) == 1 and "several heads" not in str(reviews[0])


def test_a_judge_that_skips_a_remark_is_an_error(make_backend):
    remarks = REMARKS.to_dict("records")
    with pytest.raises(ValueError, match="skipped a remark"):
        judge_points(sheet_question(SHEET_ROW), "easy", remarks, make_backend([verdict("yes")]))


def test_answers_to_one_question_share_its_reviewed_points(make_backend):
    cases = [case for case in load_cases() if case.question_id == "q01"]
    result = with_reviewed_points(cases, make_backend([reviewed("new", extra=("more",))]))
    assert len(result) == len(cases) > 1
    assert all(case.key_points == ["new"] and case.extra_points == ["more"] for case in result)
    assert [case.answer for case in result] == [case.answer for case in cases]


def test_a_failed_review_is_not_scored_with_the_old_points(make_backend):
    with pytest.raises(ValueError, match="review failed"):
        with_reviewed_points(load_cases()[:1], make_backend([LLMError("busy")]))


def test_the_score_change_compares_the_same_answers():
    before = pd.DataFrame(
        [("a", "strong", 5), ("a", "strong", 4), ("b", "strong", 4), ("x", "strong", 1)],
        columns=["case_id", "quality", "overall"],
    )
    after = pd.DataFrame(
        [("a", "strong", 3), ("b", "strong", 4)], columns=["case_id", "quality", "overall"]
    )
    row = score_change_table(before, after).iloc[0]
    assert (row["answers"], row["as_written"], row["reviewed"]) == (2, 4.25, 3.5)
    assert (row["mean_change"], row["lower_by_a_point"], row["higher_by_a_point"]) == (-0.75, 1, 0)
