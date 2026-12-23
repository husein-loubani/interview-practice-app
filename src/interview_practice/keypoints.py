"""
A second look at the key points of each generated question, before the interview starts.

The model that writes a question also writes what its answer is compared with, so a wrong or
missing point would cost a good candidate marks. A person found the points right in 14 of 16
questions and complete in only 6, so a second call now corrects and completes them.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from interview_practice import config
from interview_practice.llm import Backend, BilledError, LLMError, build_request
from interview_practice.schemas import (
    InterviewQuestion,
    PlannedQuestion,
    ReviewedPoints,
    StructuredOutputError,
    parse_structured,
    response_format_for,
)
from interview_practice.texts import load_prompt


def review_request(
    question: InterviewQuestion, level: str, backend: Backend, model_id: str
) -> dict:
    points = "\n".join(f"- {point}" for point in question.key_points)
    body, _ = build_request(
        backend.model(model_id),
        [
            {"role": "system", "content": load_prompt("point_review")},
            {
                "role": "user",
                "content": f"Question: {question.question}\n\n"
                f"Level: {config.LEVEL_LABELS[level]}\n\nKey points:\n{points}",
            },
        ],
        config.POINT_REVIEW_SETTINGS,
        response_format=response_format_for(ReviewedPoints),
    )
    return body


def review_one(
    question: InterviewQuestion,
    level: str,
    backend: Backend,
    *,
    model_id: str = config.POINT_REVIEW_MODEL,
    repeat: int = 0,
) -> tuple[InterviewQuestion, float]:
    """The question with its reviewed points, and the price of the review.

    A review that fails leaves the question as it was written: the interview still works.
    """
    cost = 0.0
    try:
        result = backend.complete(review_request(question, level, backend, model_id), repeat=repeat)
        cost = result.cost_usd
        reviewed = parse_structured(ReviewedPoints, result.text)
    except BilledError as error:
        return question, error.cost_usd
    except (LLMError, StructuredOutputError):
        return question, cost
    if not reviewed.key_points:
        return question, cost
    fields = question.model_dump() | reviewed.model_dump()
    return PlannedQuestion(**fields), cost


def review_points(
    questions: Sequence[InterviewQuestion], level: str, backend: Backend
) -> tuple[list[InterviewQuestion], float]:
    """Every question reviewed at the same time, in the old order, and the total price."""
    if not questions:
        return [], 0.0
    with ThreadPoolExecutor(max_workers=len(questions)) as pool:
        reviewed = list(pool.map(lambda item: review_one(item, level, backend), questions))
    return [question for question, _ in reviewed], sum(cost for _, cost in reviewed)
