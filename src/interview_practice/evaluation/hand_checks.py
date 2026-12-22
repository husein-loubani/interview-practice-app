"""
Sheets a person fills in without seeing what would bias them.

Two questions of the evaluation need a human answer. Are the generated questions and their key
points right, and are senior questions harder than junior ones? And which interviewer scores a
strong answer the way a person would? Each sheet lists the columns the scorer sees; every other
column (the level asked for, the model that wrote it) stays out of what the page receives.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest, mannwhitneyu

from interview_practice import config
from interview_practice.evaluation.cases import EvalCase
from interview_practice.interview import create_session, prepare_questions
from interview_practice.llm import Backend
from interview_practice.prompting import InterviewContext

# Quick clicks arrive as parallel requests, and each one rewrites the whole file.
_WRITING = threading.Lock()


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    # Allowed values with what they mean; without options the field is free text.
    options: tuple[tuple[str, str], ...] = ()
    optional: bool = False


@dataclass(frozen=True)
class Sheet:
    name: str
    title: str
    task: str
    path: Path
    shown: tuple[str, ...]
    fields: tuple[Field, ...]


SCORES = (
    ("1", "Wrong or empty"),
    ("2", "Major gaps"),
    ("3", "Correct but shallow"),
    ("4", "Strong, small gap"),
    ("5", "Nothing to add"),
)
NOTE = Field("note", "Note", optional=True)
SHEETS = {
    sheet.name: sheet
    for sheet in (
        Sheet(
            "questions",
            "Generated questions",
            "Judge the key points and how hard the question is. The level it was written for is "
            "hidden.",
            config.QUESTION_CHECK_PATH,
            ("question", "key_points"),
            (
                Field(
                    "points_correct",
                    "Are the key points right?",
                    (("yes", "All of them"), ("partly", "Some are wrong"), ("no", "Most wrong")),
                ),
                Field(
                    "points_fit",
                    "Do they cover what a good answer needs?",
                    (("yes", "Yes"), ("partly", "Something is missing"), ("no", "No")),
                ),
                Field(
                    "perceived_level",
                    "Who would you ask this?",
                    (("easy", "Junior"), ("medium", "Mid-level"), ("hard", "Senior")),
                ),
                NOTE,
            ),
        ),
        Sheet(
            "strong-answers",
            "Strong answers",
            "Score each answer as if you were the interviewer. What the models gave is hidden "
            "until you finish.",
            config.STRONG_ANSWERS_PATH,
            ("question", "answer"),
            (Field("human_overall", "Overall score", SCORES), NOTE),
        ),
    )
}


def _shuffled(frame: pd.DataFrame) -> pd.DataFrame:
    """Mixed order, so neighbors do not give away the level or the topic."""
    mixed = frame.sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)
    mixed.insert(0, "sample_id", [str(number) for number in range(1, len(mixed) + 1)])
    return mixed


def write_sheet(sheet: Sheet, rows: pd.DataFrame) -> None:
    """A new sheet with empty answers. A sheet that was started is never overwritten."""
    if sheet.path.exists() and progress(sheet)["done"]:
        raise FileExistsError(f"{sheet.path.name} already holds scores")
    _save(sheet, _shuffled(rows).assign(**{field.name: "" for field in sheet.fields}))


def strong_answer_rows(cases: Sequence[EvalCase]) -> pd.DataFrame:
    """Every correct answer of the evaluation set."""
    return pd.DataFrame(
        [
            {"case_id": case.case_id, "question": case.question, "answer": case.answer}
            for case in cases
            if case.quality == "strong"
        ]
    )


def question_rows(backend: Backend) -> pd.DataFrame:
    """Questions as the app writes them, for a junior and a senior in each sampled track."""
    rows = []
    for track, level in product(config.QUESTION_CHECK_TRACKS, config.QUESTION_CHECK_LEVELS):
        context = InterviewContext(track, level, "neutral", "concise", config.DEFAULT_QUESTIONS)
        session = create_session(
            context, model_id=config.DEFAULT_MODEL, settings=dict(config.INTERVIEW_SETTINGS)
        )
        prepare_questions(session, backend, None, use_guard=False)
        # The first ones are what a candidate meets most often.
        rows += [
            {
                "track": track,
                "asked_level": level,
                "question": question.question,
                "key_points": json.dumps(question.key_points, ensure_ascii=False),
            }
            for question in session.questions[: config.QUESTION_CHECK_PER_SET]
        ]
    return pd.DataFrame(rows)


def read_sheet(sheet: Sheet) -> pd.DataFrame:
    return pd.read_csv(sheet.path, dtype=str, keep_default_na=False)


def _save(sheet: Sheet, frame: pd.DataFrame) -> None:
    """Replace the file in one step, so a crash cannot leave half a sheet."""
    temporary = sheet.path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, sheet.path)


def _finished(sheet: Sheet, frame: pd.DataFrame) -> pd.Series:
    needed = [field.name for field in sheet.fields if not field.optional]
    return (frame[needed] != "").all(axis=1)


def progress(sheet: Sheet) -> dict:
    if not sheet.path.exists():
        return {"done": 0, "total": 0}
    frame = read_sheet(sheet)
    return {"done": int(_finished(sheet, frame).sum()), "total": len(frame)}


def sheet_view(sheet: Sheet) -> dict:
    """What the page receives: the shown columns and the scorer's own entries, nothing else."""
    frame = read_sheet(sheet) if sheet.path.exists() else pd.DataFrame()
    names = [field.name for field in sheet.fields]
    items = [
        {
            "id": row["sample_id"],
            "shown": {
                column: json.loads(row[column]) if column == "key_points" else row[column]
                for column in sheet.shown
            },
            "values": {name: row[name] for name in names},
        }
        for row in frame.to_dict("records")
    ]
    return {
        "name": sheet.name,
        "title": sheet.title,
        "task": sheet.task,
        "fields": [asdict(field) for field in sheet.fields],
        "items": items,
        **progress(sheet),
    }


def record(sheet: Sheet, sample_id: str, values: dict[str, str]) -> None:
    """Store one item's answers. Raises KeyError for an unknown item, ValueError for a bad value."""
    fields = {field.name: field for field in sheet.fields}
    for name, value in values.items():
        if name not in fields:
            raise ValueError(f"Unknown field: {name}")
        allowed = {option for option, _ in fields[name].options}
        if allowed and value not in allowed:
            raise ValueError(f"{value!r} is not an option for {name}")
    with _WRITING:
        frame = read_sheet(sheet)
        match = frame.index[frame["sample_id"] == sample_id]
        if not len(match):
            raise KeyError(sample_id)
        for name, value in values.items():
            frame.loc[match[0], name] = value.strip()
        _save(sheet, frame)


def scored(sheet: Sheet) -> pd.DataFrame | None:
    """The finished sheet, or None while an answer is missing."""
    state = progress(sheet)
    return read_sheet(sheet) if state["total"] and state["done"] == state["total"] else None


LEVELS = ("easy", "medium", "hard")


def question_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Per level asked for: how often the key points hold, and which level the person saw."""
    records = []
    for level, rows in scores.groupby("asked_level"):
        records.append(
            {
                "asked_level": level,
                "questions": len(rows),
                "points_correct": rows["points_correct"].eq("yes").mean(),
                "points_fit": rows["points_fit"].eq("yes").mean(),
                **{
                    f"seen_as_{seen}": int(rows["perceived_level"].eq(seen).sum())
                    for seen in LEVELS
                },
                "mean_perceived_level": rows["perceived_level"].map(LEVELS.index).mean(),
            }
        )
    return pd.DataFrame(records)


def senior_is_harder(scores: pd.DataFrame) -> float:
    """One-sided p-value (Mann-Whitney U) for: senior questions look harder than junior ones."""
    seen = scores["perceived_level"].map(LEVELS.index)
    hard, easy = (seen[scores["asked_level"] == level] for level in ("hard", "easy"))
    return float(mannwhitneyu(hard, easy, alternative="greater").pvalue)


def closer_interviewer(
    scores: pd.DataFrame, turns: pd.DataFrame, first: str, second: str
) -> pd.DataFrame:
    """On how many answers each interviewer is closer to the person, and a two-sided sign test."""
    human = scores.set_index("case_id")["human_overall"].astype(int)
    given = turns.groupby(["case_id", "model_id"])["overall"].mean().unstack().reindex(human.index)
    gaps = given.sub(human, axis=0).abs()
    wins = int((gaps[first] < gaps[second]).sum())
    losses = int((gaps[first] > gaps[second]).sum())
    tied = len(gaps) - wins - losses
    p_value = float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
    return pd.DataFrame(
        [
            {"model": first, "closer": wins, "tied": tied, "p_value": p_value},
            {"model": second, "closer": losses, "tied": tied, "p_value": p_value},
        ]
    )


def strong_answer_table(scores: pd.DataFrame, turns: pd.DataFrame) -> pd.DataFrame:
    """Each interviewer's mean score for an answer next to the person's."""
    human = scores.set_index("case_id")["human_overall"].astype(int)
    records = []
    for model_id, rows in turns.groupby("model_id", sort=False):
        given = rows.groupby("case_id")["overall"].mean().reindex(human.index)
        gap = given - human
        records.append(
            {
                "model": model_id,
                "answers": int(gap.notna().sum()),
                "human_mean": human.mean(),
                "model_mean": given.mean(),
                "mean_gap": gap.mean(),
                "mean_absolute_gap": gap.abs().mean(),
                "within_half_a_point": gap.abs().le(0.5).mean(),
                # Empty for an interviewer that gives every answer the same score.
                "rank_correlation": given.corr(human, method="spearman")
                if given.nunique() > 1
                else None,
            }
        )
    return pd.DataFrame(records)
