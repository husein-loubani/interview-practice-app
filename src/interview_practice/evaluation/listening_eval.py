"""
Does the interviewer cut in at the right moment of a spoken answer?

For 12 questions there is an answer that is going well, one with hesitation or a story that
belongs to it, one that leaves the topic, and one that goes round in circles. The prompt was
written on six of the questions; the other six were scored once, after it was fixed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from interview_practice import config
from interview_practice.listening import listener_request, what_now
from interview_practice.llm import Backend


def load_live_answers(path: Path = config.LIVE_ANSWERS_PATH) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def run_listener(answers: list[dict], backend: Backend, repeats: int = config.REPEATS):
    """One row per answer and repeat."""
    rows = []
    for answer in answers:
        for repeat in range(repeats):
            now = what_now(answer["question"], answer["text"], backend, repeat=repeat)
            seen = backend.complete(
                listener_request(answer["question"], answer["text"], backend), repeat=repeat
            )
            rows.append(
                {
                    **{name: answer[name] for name in ("answer_id", "half", "kind", "label")},
                    "repeat": repeat,
                    "now": now,
                    "latency_s": seen.latency_s,
                }
            )
    return pd.DataFrame(rows)


def listener_table(turns: pd.DataFrame) -> pd.DataFrame:
    """Per half and kind of answer: how often the interviewer cuts in, and for the right reason."""
    marked = turns.assign(
        cut_in=turns["now"] != "answering", right_reason=turns["now"] == turns["label"]
    )
    table = marked.groupby(["half", "kind", "label"], sort=False).agg(
        answers=("answer_id", "nunique"),
        checks=("now", "size"),
        cut_in=("cut_in", "sum"),
        right_reason=("right_reason", "sum"),
        latency_s=("latency_s", "median"),
    )
    return table.reset_index()
