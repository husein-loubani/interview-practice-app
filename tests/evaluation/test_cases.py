import json

import pytest

from interview_practice import config
from interview_practice.evaluation.cases import (
    EvalCase,
    case_question,
    context_for,
    load_cases,
    next_question,
)


def test_cases_file_valid():
    cases = load_cases()
    assert len(cases) == 40 and len({case.case_id for case in cases}) == 40
    assert all((case.quality == "flawed") == (case.planted_error is not None) for case in cases)


def test_twelve_questions_with_three_levels():
    cases = load_cases()
    counts = {}
    for case in cases:
        counts.setdefault(case.question_id, set()).add(case.quality)
    assert len(counts) == 12
    assert all({"strong", "partial", "flawed"} <= qualities for qualities in counts.values())


def test_tracks_are_known():
    assert {case.track for case in load_cases()} <= set(config.TRACKS)


def test_flawed_without_error_rejected(tmp_path):
    row = {
        "case_id": "x",
        "question_id": "q",
        "track": "coding",
        "difficulty": "easy",
        "question": "Q",
        "key_points": ["a"],
        "answer": "A",
        "quality": "flawed",
        "planted_error": None,
    }
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        load_cases(path)


def test_duplicate_ids_rejected(tmp_path):
    row = {
        "case_id": "x",
        "question_id": "q",
        "track": "coding",
        "difficulty": "easy",
        "question": "Q",
        "key_points": ["a"],
        "answer": "A",
        "quality": "strong",
        "planted_error": None,
    }
    path = tmp_path / "cases.jsonl"
    path.write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError):
        load_cases(path)


def test_case_question_and_context():
    case = EvalCase(
        case_id="x",
        question_id="q",
        track="coding",
        difficulty="hard",
        question="Q?",
        key_points=["a"],
        answer="A",
        quality="strong",
        planted_error=None,
    )
    assert case_question(case).question == "Q?" and case_question(case).key_points == ["a"]
    context = context_for(case)
    assert context.track == "coding" and context.difficulty == "hard" and context.num_questions == 2
    follow_on = next_question(case)
    assert follow_on.question == config.EVAL_NEXT_QUESTION and follow_on.track == "coding"
