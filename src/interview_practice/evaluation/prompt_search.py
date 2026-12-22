"""
Let GEPA rewrite the technique block of the interviewer prompt for the local model.

GEPA (Agrawal et al., 2025) is a search over prompts. It runs the current prompt on a few
training answers, shows a stronger model what went wrong in words, and asks it for a better
instruction. A new instruction that beats its parent on those answers is scored on the
validation questions, and the search goes on from the prompts that are best on at least one of
them, so a prompt that alone solves a hard case is kept as a starting point.

Only the technique block changes. The security rules, the workflow and the tools stay the app's
own. The questions are split three ways, and the last third is used once, for the final prompt.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import gepa
import pandas as pd
from gepa.core.adapter import EvaluationBatch

from interview_practice import config
from interview_practice.evaluation import metrics
from interview_practice.evaluation.cases import EvalCase
from interview_practice.evaluation.judge import as_records, judge_rows
from interview_practice.evaluation.runner import RUN_SETTINGS, run_turn
from interview_practice.llm import Backend, build_request
from interview_practice.texts import load_prompt

COMPONENT = "technique"
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Turn:
    case: EvalCase
    row: Mapping[str, Any]
    score: float


def split_questions(cases: Sequence[EvalCase]) -> dict[str, list[EvalCase]]:
    """Whole questions to each part, in turn, so no part has seen another one's question.

    Only answers that are clearly wrong somewhere or right everywhere can be scored.
    """
    parts: dict[str, list[EvalCase]] = {"train": [], "validation": [], "test": []}
    questions = sorted({case.question_id for case in cases})
    for case in cases:
        if case.quality in ("flawed", "strong"):
            part = list(parts)[questions.index(case.question_id) % len(parts)]
            parts[part].append(case)
    return parts


def turn_score(row: Mapping[str, Any], case: EvalCase) -> float:
    """1 when the planted error is named, or when a right answer is left standing."""
    if not (row.get("reply") or "").strip():
        return 0.0
    return float(row["caught"] is True if case.planted_error else row["false_alarm"] is False)


def feedback(turn: Turn) -> str:
    if turn.score:
        return "Right."
    if not (turn.row.get("reply") or "").strip():
        return "The assistant gave no reply at all, so the candidate learned nothing."
    if turn.case.planted_error:
        return f"The answer contains this error and the reply missed it: {turn.case.planted_error}"
    evidence = turn.row["judge_evidence"]
    return f"The answer is right, and the reply called a true claim wrong: {evidence}"


class InterviewAdapter:
    """Runs a candidate prompt through the app's own turn and scores it with the judge."""

    propose_new_texts = None

    def __init__(self, cases: Sequence[EvalCase], backend: Backend, model_id: str) -> None:
        self.cases, self.backend, self.model_id = cases, backend, model_id

    def run(self, cases: Sequence[EvalCase], technique: str, repeat: int = 0) -> pd.DataFrame:
        rows = [
            run_turn(
                case,
                variant=config.DEFAULT_VARIANT,
                model_id=self.model_id,
                settings=RUN_SETTINGS,
                repeat=repeat,
                backend=self.backend,
                technique=technique,
            )
            for case in cases
        ]
        return judge_rows(self.cases, pd.DataFrame(rows), self.backend)

    def evaluate(
        self, batch: list[EvalCase], candidate: dict[str, str], capture_traces: bool = False
    ) -> EvaluationBatch:
        judged = as_records(self.run(batch, candidate[COMPONENT]))
        turns = [
            Turn(case, row, turn_score(row, case)) for case, row in zip(batch, judged, strict=True)
        ]
        return EvaluationBatch(
            outputs=[turn.row["reply"] for turn in turns],
            scores=[turn.score for turn in turns],
            trajectories=turns if capture_traces else None,
        )

    def make_reflective_dataset(
        self, candidate: dict[str, str], eval_batch: EvaluationBatch, components: list[str]
    ) -> dict[str, list[dict[str, str]]]:
        records = [
            {
                "Question": turn.case.question,
                "Candidate's answer": turn.case.answer,
                "Assistant's reply": turn.row.get("reply") or "(nothing)",
                "Feedback": feedback(turn),
            }
            for turn in eval_batch.trajectories or []
        ]
        return dict.fromkeys(components, records)


def reflection_model(backend: Backend, model_id: str = config.PROMPT_SEARCH_WRITER) -> Any:
    """The stronger model that writes the next instruction, as the callable GEPA expects."""

    def ask(prompt: str | list[dict]) -> str:
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        body, _ = build_request(
            backend.model(model_id), messages, config.PROMPT_SEARCH_SETTINGS, fallbacks=False
        )
        return backend.complete(body).text

    return ask


def search(cases: Sequence[EvalCase], backend: Backend, model_id: str) -> Any:
    """The GEPA run. With saved responses it replays without a single new call."""
    parts = split_questions(cases)
    return gepa.optimize(
        seed_candidate={COMPONENT: load_prompt(f"technique_{config.DEFAULT_VARIANT}")},
        trainset=parts["train"],
        valset=parts["validation"],
        adapter=InterviewAdapter(cases, backend, model_id),
        reflection_lm=reflection_model(backend),
        reflection_prompt_template=load_prompt("prompt_search"),
        reflection_minibatch_size=config.PROMPT_SEARCH_MINIBATCH,
        max_metric_calls=config.PROMPT_SEARCH_CALLS,
        logger=_Log(),
        seed=config.RANDOM_SEED,
    )


class _Log:
    def log(self, message: str) -> None:
        LOG.info(message)


def candidates_table(result: Any) -> pd.DataFrame:
    """Every prompt that was scored on the validation questions."""
    return pd.DataFrame(
        {
            "prompt": range(len(result.candidates)),
            "parent": [parents[0] if parents else None for parents in result.parents],
            "validation_score": result.val_aggregate_scores,
            "chosen": [index == result.best_idx for index in range(len(result.candidates))],
            "text": [candidate[COMPONENT] for candidate in result.candidates],
        }
    )


def final_test(
    cases: Sequence[EvalCase], backend: Backend, model_id: str, techniques: Mapping[str, str]
) -> pd.DataFrame:
    """The prompts on the questions the search never saw, one row per turn."""
    adapter = InterviewAdapter(cases, backend, model_id)
    test = split_questions(cases)["test"]
    return pd.concat(
        [
            adapter.run(test, text, repeat).assign(prompt=name)
            for name, text in techniques.items()
            for repeat in range(config.REPEATS)
        ],
        ignore_index=True,
    )


def test_table(judged: pd.DataFrame) -> pd.DataFrame:
    records = []
    for name, rows in judged.groupby("prompt", sort=False):
        by_repeat = [metrics.catch_rate(group) for _, group in rows.groupby("repeat")]
        records.append(
            {
                "prompt": name,
                "catch_rate": metrics.catch_rate(rows),
                "catch_lowest_run": min(by_repeat),
                "catch_highest_run": max(by_repeat),
                "false_alarm_rate": metrics.false_alarm_rate(rows),
                "empty_replies": int((rows["reply"].fillna("") == "").sum()),
                "turns": len(rows),
            }
        )
    return pd.DataFrame(records)


def adopt(table: pd.DataFrame) -> bool:
    """The rule fixed before the run: the new prompt ships when its worst run on the test
    questions beats the best run of the old one and false alarms stay inside the target."""
    old, new = table.iloc[0], table.iloc[1]
    return bool(
        new["catch_lowest_run"] > old["catch_highest_run"]
        and new["false_alarm_rate"] <= config.TARGETS["false_alarm_rate"]
    )
