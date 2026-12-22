"""
Does the fact lookup stop the interviewer from correcting an answer that is right?

A model's knowledge ends at its training date. Every pair in the test set is about something
released after June 2026, the last month Claude Sonnet 5.5 knows well: one answer describes it
correctly, taken from the official release notes, and its twin makes a false claim about the
same thing. Each answer is assessed twice, with the lookup off and on. The first call is the same
in both arms, so the difference between them is the lookup.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from itertools import product

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.cases import EvalCase, load_cases
from interview_practice.evaluation.judge import judge_rows
from interview_practice.evaluation.runner import RUN_SETTINGS, run_turn
from interview_practice.llm import Backend

# The search is told the date; fixed, so the saved responses can be read again.
SEARCHED_ON = date(2026, 12, 22)


def load_recent_facts() -> list[EvalCase]:
    return load_cases(config.RECENT_FACTS_PATH)


def _outcome(row: dict) -> str:
    """What the candidate was told about the claims in the answer."""
    if row["error"] or not row["assessment"]:
        return "failed"
    corrections = json.loads(row["assessment"])["factual_errors"]
    unsure = [check for check in json.loads(row["fact_checks"]) if check["verdict"] == "unsure"]
    if not corrections:
        return "no correction"
    return "not sure" if len(unsure) == len(corrections) else "corrected"


def run_fact_experiment(
    cases: Sequence[EvalCase], backend: Backend, model_ids: Sequence[str]
) -> pd.DataFrame:
    """One row per model, answer and arm."""
    rows = []
    for model_id, case, lookup in product(model_ids, cases, (False, True)):
        row = run_turn(
            case,
            variant=config.DEFAULT_VARIANT,
            model_id=model_id,
            settings=RUN_SETTINGS,
            repeat=0,
            backend=backend,
            options={"check_facts": lookup, "today": SEARCHED_ON},
        )
        rows.append({**row, "lookup": lookup, "outcome": _outcome(row)})
    return judge_rows(cases, pd.DataFrame(rows), backend)


def fact_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per model and arm: right answers corrected, and false claims still named."""
    records = []
    for (model_id, lookup), group in rows.groupby(["model_id", "lookup"], sort=False):
        right = group[group["quality"] == "strong"]
        wrong = group[group["quality"] == "flawed"]
        records.append(
            {
                "model": model_id,
                "lookup": lookup,
                "right_answers": len(right),
                "right_corrected": int((right["outcome"] == "corrected").sum()),
                "right_not_sure": int((right["outcome"] == "not sure").sum()),
                "wrong_answers": len(wrong),
                "wrong_corrected": int((wrong["outcome"] == "corrected").sum()),
                "wrong_not_sure": int((wrong["outcome"] == "not sure").sum()),
                "wrong_named": int(wrong["caught"].eq(True).sum()),
                "mean_score_right": right["overall"].mean(),
                "cost_per_turn": group["cost_usd"].mean(),
            }
        )
    return pd.DataFrame(records)
