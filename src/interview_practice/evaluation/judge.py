"""LLM-as-a-judge: grade each feedback turn against the case's reference."""

from __future__ import annotations

import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from interview_practice import config
from interview_practice.catalog import ModelInfo
from interview_practice.evaluation.cases import EvalCase
from interview_practice.llm import Backend, LLMError, build_request
from interview_practice.schemas import (
    JudgeVerdict,
    StructuredOutputError,
    parse_structured,
    response_format_for,
)
from interview_practice.texts import load_prompt, wrap_untrusted

VERDICT_COLUMNS = {
    "planted_error_caught": "caught",
    "false_alarm": "false_alarm",
    "specificity": "specificity",
    "actionability": "actionability",
    "accuracy": "accuracy",
    "tone": "tone",
    "evidence": "judge_evidence",
}


def _feedback(row: dict, reply_only: bool) -> str:
    assessment = json.loads(row["assessment"]) if row.get("assessment") else None
    payload = {"private_assessment": assessment, "reply_to_candidate": row.get("reply")}
    if reply_only:
        del payload["private_assessment"]
    return wrap_untrusted("interviewer_feedback", json.dumps(payload, indent=1))


def judge_request(case: EvalCase, row: dict, judge: ModelInfo, *, reply_only: bool = False) -> dict:
    """The judge's request; with `reply_only` it sees just what the candidate saw."""
    planted = (
        f"Planted error: {case.planted_error}"
        if case.planted_error
        else "No error was planted in this answer."
    )
    content = "\n\n".join(
        [
            f"Question: {case.question}",
            "Key points of a strong answer: " + "; ".join(case.key_points),
            "Candidate answer:\n" + wrap_untrusted("candidate_answer", case.answer),
            planted,
            "Requested interviewer tone: neutral.",
            "Interviewer output:\n" + _feedback(row, reply_only),
        ]
    )
    body, _ = build_request(
        judge,
        [{"role": "system", "content": load_prompt("judge")}, {"role": "user", "content": content}],
        config.JUDGE_SETTINGS,
        response_format=response_format_for(JudgeVerdict),
    )
    return body


def _judge_one(
    case: EvalCase, row: dict, backend: Backend, judge_model_id: str, reply_only: bool
) -> dict:
    empty = {column: None for column in VERDICT_COLUMNS.values()}
    if row.get("error"):
        # The call itself failed (network, rate limit): the turn says nothing about the model.
        return empty
    silent = row.get("refused") is True or not (row.get("reply") or "").strip()
    if silent:
        # Nothing reached the candidate, so a planted error was not caught and no claim was
        # called wrong. The quality scores stay empty: there is no feedback to grade.
        return {
            **empty,
            "caught": False if case.planted_error else None,
            "false_alarm": False,
            "judge_evidence": "refused by the provider"
            if row.get("refused") is True
            else "no reply from the model",
        }
    try:
        request = judge_request(case, row, backend.model(judge_model_id), reply_only=reply_only)
        result = backend.complete(request)
        verdict = parse_structured(JudgeVerdict, result.text)
    except (LLMError, StructuredOutputError) as error:
        return {**empty, "judge_evidence": f"judge failed: {error}"}
    return {VERDICT_COLUMNS[name]: value for name, value in verdict.model_dump().items()}


def as_records(rows: pd.DataFrame) -> list[dict]:
    """Rows as dicts with None for a missing value: pandas 3 gives NaN, which counts as true."""
    return rows.astype(object).where(rows.notna(), None).to_dict("records")


def judge_rows(
    cases: Sequence[EvalCase],
    rows: pd.DataFrame,
    backend: Backend,
    *,
    judge_model_id: str = config.JUDGE_MODEL,
    workers: int = config.EVAL_WORKERS,
    reply_only: bool = False,
) -> pd.DataFrame:
    """The rows with the judge's verdict columns added."""
    by_id = {case.case_id: case for case in cases}
    records = as_records(rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        verdicts = list(
            pool.map(
                lambda row: _judge_one(
                    by_id[row["case_id"]], row, backend, judge_model_id, reply_only
                ),
                records,
            )
        )
    judged = pd.concat([rows.reset_index(drop=True), pd.DataFrame(verdicts)], axis=1)
    judged["judge_model"] = judge_model_id
    return judged
