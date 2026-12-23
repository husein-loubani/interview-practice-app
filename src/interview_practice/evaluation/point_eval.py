"""
Do the reviewed key points close the gaps a person found?

A person checked 16 generated questions and wrote down what their key points lack or get wrong.
Each remark is one check: is it dealt with in the notes as they were written, and in the notes
after the review? The reviewer never sees the remarks. The review's instructions were written
after reading them, though, so the result says how well the review handles gaps of this kind and
is not a test on unseen questions.

Longer notes could also make the interviewer harsher, so the answers a person scored are assessed
again with the reviewed points.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.cases import EvalCase, case_question
from interview_practice.evaluation.runner import RUN_SETTINGS, run_turn
from interview_practice.keypoints import review_one
from interview_practice.llm import Backend, build_request
from interview_practice.schemas import (
    InterviewQuestion,
    PlannedQuestion,
    PointVerdict,
    parse_structured,
    response_format_for,
)
from interview_practice.texts import load_prompt

AS_WRITTEN = "as written"


def load_remarks() -> pd.DataFrame:
    return pd.read_csv(config.POINT_REMARKS_PATH, dtype=str)


def sheet_question(row: dict) -> InterviewQuestion:
    return InterviewQuestion(
        question=row["question"],
        track=row["track"],
        difficulty=row["asked_level"],
        key_points=json.loads(row["key_points"]),
        follow_up="",
    )


def _notes(question: InterviewQuestion) -> str:
    lines = ["A good answer covers:", *(f"- {point}" for point in question.key_points)]
    if isinstance(question, PlannedQuestion) and question.extra_points:
        lines += ["A strong candidate may add:", *(f"- {point}" for point in question.extra_points)]
    return "\n".join(lines)


def judge_points(
    question: InterviewQuestion, level: str, remarks: Sequence[dict], backend: Backend
) -> PointVerdict:
    listed = "\n".join(
        f"{number}. ({remark['kind']}) {remark['remark']}"
        for number, remark in enumerate(remarks, start=1)
    )
    body, _ = build_request(
        backend.model(config.POINT_JUDGE_MODEL),
        [
            {"role": "system", "content": load_prompt("point_judge")},
            {
                "role": "user",
                "content": f"Question ({config.LEVEL_LABELS[level]}): {question.question}\n\n"
                f"Notes:\n{_notes(question)}\n\nRemarks:\n{listed or 'None.'}",
            },
        ],
        config.JUDGE_SETTINGS,
        response_format=response_format_for(PointVerdict),
    )
    verdict = parse_structured(PointVerdict, backend.complete(body).text)
    if [item.number for item in verdict.remarks] != list(range(1, len(remarks) + 1)):
        raise ValueError(f"The judge skipped a remark on: {question.question}")
    return verdict


def run_point_review(
    questions: pd.DataFrame, remarks: pd.DataFrame, backend: Backend, reviewers: Sequence[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per question and version of its points, and one per remark and version."""
    grouped = {key: rows.to_dict("records") for key, rows in remarks.groupby("sample_id")}

    def check(pair: tuple[dict, str]) -> tuple[dict, list[dict]]:
        row, points = pair
        question, cost, level = sheet_question(row), 0.0, row["asked_level"]
        if points != AS_WRITTEN:
            question, cost = review_one(question, level, backend, model_id=points)
        noted = grouped.get(row["sample_id"], [])
        verdict = judge_points(question, level, noted, backend)
        key = {"points": points, "sample_id": row["sample_id"], "asked_level": level}
        extra = question.extra_points if isinstance(question, PlannedQuestion) else []
        return (
            {
                **key,
                "reviewed": isinstance(question, PlannedQuestion),
                "key_points": json.dumps(question.key_points, ensure_ascii=False),
                "extra_points": json.dumps(extra, ensure_ascii=False),
                "wrong_points": json.dumps(verdict.wrong_points, ensure_ascii=False),
                "cost_usd": cost,
            },
            [
                {
                    **key,
                    **remark,
                    "status": item.status,
                    "evidence": item.evidence,
                }
                for remark, item in zip(noted, verdict.remarks, strict=True)
            ],
        )

    pairs = list(product(questions.to_dict("records"), [AS_WRITTEN, *reviewers]))
    with ThreadPoolExecutor(max_workers=config.EVAL_WORKERS) as pool:
        results = list(pool.map(check, pairs))
    versions = pd.DataFrame([version for version, _ in results])
    return versions, pd.DataFrame([row for _, rows in results for row in rows])


def point_table(versions: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Per version of the points: remarks dealt with, questions without an open one, length."""
    records = []
    for points, rows in versions.groupby("points", sort=False):
        noted = checks[checks["points"] == points]
        closed = noted["status"].eq("yes")
        missing = noted["kind"].eq("missing")
        still_open = noted.loc[~closed, "sample_id"].nunique()
        records.append(
            {
                "points": points,
                "questions": len(rows),
                "missing": int(missing.sum()),
                "missing_added": int((closed & missing).sum()),
                "missing_partly": int((noted["status"].eq("partly") & missing).sum()),
                "wrong": int((~missing).sum()),
                "wrong_fixed": int((closed & ~missing).sum()),
                "questions_complete": len(rows) - still_open,
                "claims_judged_wrong": int(rows["wrong_points"].map(json.loads).map(len).sum()),
                "key_points": rows["key_points"].map(json.loads).map(len).mean(),
                "extra_points": rows["extra_points"].map(json.loads).map(len).mean(),
                "cost_per_question": rows["cost_usd"].mean(),
            }
        )
    return pd.DataFrame(records)


def with_reviewed_points(cases: Sequence[EvalCase], backend: Backend) -> list[EvalCase]:
    """The same answers, with the points of their questions reviewed as the app does it."""
    first = {case.question_id: case for case in cases}

    def review(case: EvalCase) -> InterviewQuestion:
        written = case_question(case)
        question, _ = review_one(written, case.difficulty, backend)
        if question is written:
            raise ValueError("A review failed, so its answers would be scored with the old points")
        return question

    with ThreadPoolExecutor(max_workers=config.EVAL_WORKERS) as pool:
        reviewed = dict(zip(first, pool.map(review, first.values()), strict=True))
    return [
        case.model_copy(
            update={
                "key_points": reviewed[case.question_id].key_points,
                "extra_points": reviewed[case.question_id].extra_points,
            }
        )
        for case in cases
    ]


def run_reviewed_scores(cases: Sequence[EvalCase], backend: Backend) -> pd.DataFrame:
    """Each answer assessed once with the reviewed points of its question."""

    def turn(case: EvalCase) -> dict:
        return run_turn(
            case,
            variant=config.DEFAULT_VARIANT,
            model_id=config.DEFAULT_MODEL,
            settings=RUN_SETTINGS,
            repeat=0,
            backend=backend,
        )

    with ThreadPoolExecutor(max_workers=config.EVAL_WORKERS) as pool:
        return pd.DataFrame(list(pool.map(turn, with_reviewed_points(cases, backend))))


def score_change_table(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Mean score per kind of answer with the points as written and with the reviewed ones."""
    old = before[before["case_id"].isin(after["case_id"])]
    records = []
    for quality, rows in after.groupby("quality", sort=False):
        first = old[old["quality"] == quality].groupby("case_id")["overall"].mean()
        second = rows.groupby("case_id")["overall"].mean().reindex(first.index)
        change = second - first
        records.append(
            {
                "quality": quality,
                "answers": int(change.notna().sum()),
                "as_written": first.mean(),
                "reviewed": second.mean(),
                "mean_change": change.mean(),
                "lower_by_a_point": int(change.le(-1).sum()),
                "higher_by_a_point": int(change.ge(1).sum()),
            }
        )
    return pd.DataFrame(records)
