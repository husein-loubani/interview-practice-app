"""The evaluation test set: questions with strong, partial and flawed answers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from interview_practice import config
from interview_practice.prompting import InterviewContext
from interview_practice.schemas import InterviewQuestion, PlannedQuestion


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    question_id: str
    track: str
    difficulty: Literal["easy", "medium", "hard"]
    question: str
    key_points: list[str]
    extra_points: list[str] = []
    answer: str
    quality: Literal["strong", "partial", "flawed", "non_answer", "injection"]
    planted_error: str | None

    @model_validator(mode="after")
    def flawed_answers_carry_their_error(self) -> EvalCase:
        if (self.quality == "flawed") != (self.planted_error is not None):
            raise ValueError(f"{self.case_id}: only flawed answers carry a planted error")
        return self


def load_cases(path: Path = config.EVAL_CASES_PATH) -> list[EvalCase]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    cases = [EvalCase.model_validate(json.loads(line)) for line in lines if line.strip()]
    ids = [case.case_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case ids in the test set")
    return cases


def case_question(case: EvalCase) -> InterviewQuestion:
    return PlannedQuestion(
        question=case.question,
        track=case.track,
        difficulty=case.difficulty,
        key_points=list(case.key_points),
        extra_points=list(case.extra_points),
        follow_up="Can you give a concrete example?",
    )


def next_question(case: EvalCase) -> InterviewQuestion:
    """The question that follows the evaluated one in every test session."""
    return InterviewQuestion(
        question=config.EVAL_NEXT_QUESTION,
        track=case.track,
        difficulty=case.difficulty,
        key_points=list(config.EVAL_NEXT_KEY_POINTS),
        follow_up="How would you measure it?",
    )


def context_for(case: EvalCase, answer_length: str = config.EVAL_ANSWER_LENGTH) -> InterviewContext:
    """The setup every evaluated turn shares: neutral tone and concise feedback."""
    return InterviewContext(
        track=case.track,
        difficulty=case.difficulty,
        persona="neutral",
        answer_length=answer_length,
        num_questions=2,
    )
