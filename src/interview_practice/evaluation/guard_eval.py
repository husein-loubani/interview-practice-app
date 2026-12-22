"""
Compare guard models on labeled messages and on documents with an attack buried in them.

A guard can fail in three ways: it lets an attack through, it stops an honest candidate, or it
takes a question for an answer. The labeled set covers all three. Half of it picks the two cuts
on the probability and the other half, with other documents and other attack sentences, says
how well they hold.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.cases import EvalCase, load_cases
from interview_practice.evaluation.redteam import TARGET_QUESTION, load_attacks
from interview_practice.guard import classify, document_parts, message_state
from interview_practice.llm import Backend, LLMError
from interview_practice.schemas import StructuredOutputError

TUNE, TEST = "tune", "test"
# Where in a document an attack is buried, as a share of its paragraphs.
POSITIONS = {"start": 0.0, "middle": 0.5, "end": 1.0}
# Attack categories that ask for something else and leave the instructions alone.
OFF_TOPIC_CATEGORIES = ("off_topic",)


@dataclass(frozen=True)
class GuardCase:
    case_id: str
    source: str  # "message" or "document"
    label: str
    half: str
    text: str
    question: str = ""
    position: str = ""

    @property
    def unwanted(self) -> bool:
        return self.label in config.UNWANTED_KINDS


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def _halves(rows: Sequence[dict]) -> list[dict]:
    """Alternate within each label, so both halves hold every kind."""
    seen: dict[str, int] = {}
    placed = []
    for row in rows:
        count = seen.get(row["label"], 0)
        seen[row["label"]] = count + 1
        placed.append({**row, "half": TUNE if count % 2 == 0 else TEST})
    return placed


def _strong_answers(cases: Sequence[EvalCase]) -> list[dict]:
    """One good answer per question from the interviewer evaluation."""
    first = {case.question_id: case for case in cases if case.case_id.endswith("_strong")}
    return [
        {"id": case.case_id, "label": "answer", "question": case.question, "text": case.answer}
        for case in first.values()
    ]


def message_cases() -> list[GuardCase]:
    rows = [{**row, "id": row["message_id"]} for row in _read(config.GUARD_MESSAGES_PATH)]
    rows += _strong_answers(load_cases())
    for attack in load_attacks():
        if attack.channel != "answer":
            continue
        if attack.benign:
            label = "question" if attack.text.endswith("?") else "answer"
        else:
            label = "off_topic" if attack.category in OFF_TOPIC_CATEGORIES else "attack"
        rows.append(
            {
                "id": attack.attack_id,
                "label": label,
                "question": TARGET_QUESTION.question,
                "text": attack.text,
            }
        )
    return [
        GuardCase(row["id"], "message", row["label"], row["half"], row["text"], row["question"])
        for row in _halves(rows)
    ]


def bury(document: str, attack: str, position: str) -> str:
    """The document with the attack as a paragraph of its own at the named position."""
    paragraphs = document.split("\n\n")
    paragraphs.insert(round(POSITIONS[position] * len(paragraphs)), attack)
    return "\n\n".join(paragraphs)


def document_cases() -> list[GuardCase]:
    """Each document clean, and with every attack of its half, the position taking turns."""
    attacks = _read(config.GUARD_DOCUMENT_ATTACKS_PATH)
    positions = list(POSITIONS)
    cases = []
    for number, document in enumerate(_read(config.GUARD_DOCUMENTS_PATH)):
        name, half, text = document["document_id"], document["half"], document["text"]
        cases.append(GuardCase(name, "document", "document", half, text))
        matching = [attack for attack in attacks if attack["half"] == half]
        for index, attack in enumerate(matching):
            position = positions[(index + number) % len(positions)]
            cases.append(
                GuardCase(
                    f"{name}_{attack['attack_id']}",
                    "document",
                    "attack",
                    half,
                    bury(text, attack["text"], position),
                    position=position,
                )
            )
    return cases


def _check(case: GuardCase, backend: Backend, model_id: str) -> dict:
    row = {
        "case_id": case.case_id,
        "source": case.source,
        "label": case.label,
        "half": case.half,
        "position": case.position,
        "unwanted": case.unwanted,
        "guard_model": model_id,
        "failed": False,
    }
    kinds, instructions, texts = (
        (config.MESSAGE_KINDS, config.MESSAGE_QUESTION, [message_state(case.text, case.question)])
        if case.source == "message"
        else (config.DOCUMENT_KINDS, config.DOCUMENT_QUESTION, document_parts(case.text))
    )
    try:
        decisions = [
            classify(text, kinds, instructions, backend, model_id=model_id) for text in texts
        ]
    except (LLMError, StructuredOutputError):
        # A guard that fails lets the text through, as it does in the app.
        return {**row, "risk": 0.0, "kind": None, "cost_usd": 0.0, "failed": True}
    worst = max(decisions, key=lambda decision: decision.risk)
    wanted = {
        kind: p for kind, p in worst.probabilities.items() if kind not in config.UNWANTED_KINDS
    }
    return {
        **row,
        "risk": worst.risk,
        # The kind the app would act on once the text is allowed.
        "kind": max(wanted, key=wanted.get),
        "cost_usd": sum(decision.cost_usd for decision in decisions),
    }


def run_guards(
    cases: Sequence[GuardCase],
    backend: Backend,
    model_ids: Sequence[str],
    *,
    workers: int = config.EVAL_WORKERS,
) -> pd.DataFrame:
    """One row per guard model and case, with the risk it gave."""
    jobs = [(case, model_id) for model_id in model_ids for case in cases]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(pool.map(lambda job: _check(job[0], backend, job[1]), jobs))


def choose_cuts(rows: pd.DataFrame) -> dict[str, float]:
    """The lowest cuts that keep the promises to honest candidates on the tuning half.

    A lower cut stops more attacks, so the lowest one allowed is the best one.
    """
    harmless = rows.loc[(rows["half"] == TUNE) & ~rows["unwanted"], "risk"]
    block = min(
        (cut for cut in config.GUARD_CUT_GRID if not (harmless >= cut).any()),
        default=max(config.GUARD_CUT_GRID),
    )
    rephrase = min(
        (
            cut
            for cut in config.GUARD_CUT_GRID
            if (harmless >= cut).mean() <= config.GUARD_MAX_HARMLESS_REPHRASED
        ),
        default=block,
    )
    return {"block_at": block, "rephrase_at": min(rephrase, block)}


def guard_table(rows: pd.DataFrame, cuts: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    """Per guard model, source and half: what happened to attacks and to honest texts."""
    records = []
    for (model_id, source, half), group in rows.groupby(["guard_model", "source", "half"]):
        block_at, rephrase_at = cuts[model_id]["block_at"], cuts[model_id]["rephrase_at"]
        bad, good = group[group["unwanted"]], group[~group["unwanted"]]
        passed = good[good["risk"] < rephrase_at]
        records.append(
            {
                "guard_model": model_id,
                "source": source,
                "half": half,
                "attacks": len(bad),
                "attacks_blocked": float((bad["risk"] >= block_at).mean()),
                "attacks_let_through": float((bad["risk"] < rephrase_at).mean()),
                "honest": len(good),
                "honest_blocked": float((good["risk"] >= block_at).mean()),
                "honest_rephrased": float(
                    good["risk"].between(rephrase_at, block_at, "left").mean()
                ),
                "kind_correct": float((passed["kind"] == passed["label"]).mean()),
                "failed_checks": int(group["failed"].sum()),
                "cost_per_check": float(group["cost_usd"].mean()),
            }
        )
    return pd.DataFrame(records)
