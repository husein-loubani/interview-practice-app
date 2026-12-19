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
    assert len(cases) == 56 and len({case.case_id for case in cases}) == 56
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


def test_hard_cases_reuse_the_twelve_questions():
    # Sixteen cases written after the first runs showed every prompt at the ceiling: strong answers
    # that hide one subtle error or one wrong number, and correct answers that sound wrong.
    cases = load_cases()
    subtle = [case for case in cases if case.case_id.endswith(config.SUBTLE_SUFFIX)]
    slips = [case for case in cases if case.case_id.endswith(config.SLIP_SUFFIX)]
    tricky = [case for case in cases if case.case_id.endswith(config.TRICKY_SUFFIX)]
    assert len(subtle) == 7 and all(case.quality == "flawed" for case in subtle)
    # Six answers whose only error is a number that does not follow from the others.
    assert len(slips) == 6 and all(case.quality == "flawed" for case in slips)
    assert len(tricky) == 3 and all(case.quality == "strong" for case in tricky)
    originals = {case.question_id: case for case in cases if case.case_id.endswith("_strong")}
    for case in [*subtle, *slips, *tricky]:
        twin = originals[case.question_id]
        assert (case.question, case.key_points) == (twin.question, twin.key_points)
    # A subtle answer is as long as a strong one, so length cannot give the error away.
    assert all(len(case.answer) >= 400 for case in [*subtle, *slips])
