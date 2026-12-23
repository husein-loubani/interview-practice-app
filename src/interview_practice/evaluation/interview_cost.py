"""
What one whole interview costs, measured on complete conversations.

The other experiments price a single turn, and that misses two things. Every interview has a new
secret code in its system prompt, so nothing cached for an earlier candidate can be reused, and
the conversation is sent again with every call, so late turns cost more than early ones. Here a
five-question interview runs from the question set to the report, with and without a cache mark
on the conversation. The measured token counts then price the case the measurement cannot show:
a candidate who thinks for longer than the five minutes a cached prefix lives.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from interview_practice import config
from interview_practice.catalog import ModelInfo
from interview_practice.evaluation.cases import EvalCase, case_question
from interview_practice.evaluation.runner import RUN_SETTINGS, eval_canary
from interview_practice.interview import (
    InterviewSession,
    create_session,
    final_report,
    open_interview,
    prepare_questions,
    submit_answer,
)
from interview_practice.keypoints import review_points
from interview_practice.llm import Backend, LLMResult
from interview_practice.prompting import InterviewContext, system_prompt


class _Recording:
    """Passes calls through to the backend and keeps every result with the step it belongs to."""

    def __init__(self, backend: Backend) -> None:
        self._backend = backend
        self.catalog = backend.catalog
        self.step = ""
        self.calls: list[tuple[str, LLMResult]] = []

    def model(self, model_id: str) -> ModelInfo:
        return self._backend.model(model_id)

    def complete(self, request: dict, *, repeat: int = 0) -> LLMResult:
        result = self._backend.complete(request, repeat=repeat)
        self.calls.append((self.step, result))
        return result


def interview_cases(cases: Sequence[EvalCase], count: int = config.PRICE_QUESTIONS) -> list:
    """One partial answer per question: a candidate in practice is neither perfect nor silent."""
    return [case for case in cases if case.quality == "partial"][:count]


def _use_questions(session: InterviewSession, cases: Sequence[EvalCase], backend: Backend) -> None:
    """Swap the generated plan for questions we have answers to, reviewed as the app does it."""
    session.questions, _ = review_points(
        [case_question(case) for case in cases], session.context.difficulty, backend
    )
    session.messages[0] = {
        "role": "system",
        "content": system_prompt(
            session.variant, session.context, session.canary, questions=session.questions
        ),
    }


def run_interview(
    cases: Sequence[EvalCase],
    backend: Backend,
    *,
    run: int,
    cache_conversation: bool,
    model_id: str = config.DEFAULT_MODEL,
) -> pd.DataFrame:
    """One interview from the question set to the report; one row per model call."""
    recording = _Recording(backend)
    context = InterviewContext(cases[0].track, "medium", "neutral", "concise", len(cases))
    session = create_session(context, model_id=model_id, settings=dict(RUN_SETTINGS))
    session.allow_fallback = False
    session.cache_conversation = cache_conversation
    # New for the provider in every run, and fixed, so the saved responses can be read again.
    session.canary = eval_canary(f"interview-price-{run}-{cache_conversation}")
    recording.step = "questions"
    prepare_questions(session, recording, None, use_guard=False)
    recording.step = "key points"
    _use_questions(session, cases, recording)
    recording.step = "opening"
    open_interview(session, recording)
    for number, case in enumerate(cases, start=1):
        recording.step = f"answer {number}"
        submit_answer(session, case.answer, recording, use_guard=False, repeat=run)
    recording.step = "report"
    final_report(session, recording)
    return pd.DataFrame(
        [
            {
                "run": run,
                "cache_conversation": cache_conversation,
                "call": number,
                "step": step,
                "prompt_tokens": result.prompt_tokens,
                "cached_tokens": result.cached_prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "cost_usd": result.cost_usd,
            }
            for number, (step, result) in enumerate(recording.calls, start=1)
        ]
    )


def run_price_experiment(cases: Sequence[EvalCase], backend: Backend) -> pd.DataFrame:
    chosen = interview_cases(cases)
    return pd.concat(
        [
            run_interview(chosen, backend, run=run, cache_conversation=marked)
            for marked in (False, True)
            for run in range(config.PRICE_RUNS)
        ],
        ignore_index=True,
    )


def price_summary(calls: pd.DataFrame) -> pd.DataFrame:
    """Per arm: the interview's mean cost, its first and last answer, and the cached share."""
    records = []
    for marked, arm in calls.groupby("cache_conversation"):
        per_step = arm.groupby(["run", "step"])["cost_usd"].sum().unstack()
        answers = sorted(column for column in per_step if column.startswith("answer"))
        records.append(
            {
                "cache_conversation": marked,
                "interview_usd": per_step.sum(axis=1).mean(),
                "first_answer_usd": per_step[answers[0]].mean(),
                "last_answer_usd": per_step[answers[-1]].mean(),
                "prompt_tokens": arm.groupby("run")["prompt_tokens"].sum().mean(),
                "cached_share": arm["cached_tokens"].sum() / arm["prompt_tokens"].sum(),
            }
        )
    return pd.DataFrame(records)


def slow_candidate_cost(calls: pd.DataFrame, model: ModelInfo) -> pd.DataFrame:
    """The same interview at list prices when every answer takes longer than the cache lives.

    Within a turn the second call still follows at once and reads what the first one wrote.
    Between turns the five-minute cache is gone, so the first call pays to write it again; the
    one-hour cache survives, at a higher price for each write.
    """
    marked = calls[calls["cache_conversation"]]
    records = []
    for run, interview in marked.groupby("run"):
        totals = {"no_mark": 0.0, "five_minutes": 0.0, "one_hour": 0.0}
        seen = 0
        for step, turn in interview.groupby("step", sort=False):
            in_conversation = step.startswith("answer") or step == "opening"
            for position, call in enumerate(turn.itertuples()):
                prompt = call.prompt_tokens
                output = call.completion_tokens * model.completion_price
                fresh = prompt * model.prompt_price
                totals["no_mark"] += fresh + output
                if not in_conversation:
                    totals["five_minutes"] += fresh + output
                    totals["one_hour"] += fresh + output
                    continue
                if position == 0:
                    totals["five_minutes"] += prompt * model.cache_write_price + output
                    totals["one_hour"] += (
                        seen * model.cache_read_price
                        + (prompt - seen) * model.long_cache_write_price
                        + output
                    )
                    seen = prompt
                else:
                    # What this turn added after the mark is not cached yet.
                    added = (prompt - seen) * model.prompt_price
                    totals["five_minutes"] += seen * model.cache_read_price + added + output
                    totals["one_hour"] += seen * model.cache_read_price + added + output
        records.append({"run": run, **totals})
    return pd.DataFrame(records)
