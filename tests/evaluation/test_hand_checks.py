import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pandas as pd
import pytest

from interview_practice import config
from interview_practice.evaluation import hand_checks
from interview_practice.evaluation.hand_checks import (
    closer_interviewer,
    question_rows,
    question_table,
    scored,
    senior_is_harder,
    strong_answer_table,
)
from tests.conftest import fake_result


def test_junior_and_senior_questions_come_from_the_apps_own_generator(make_backend, monkeypatch):
    monkeypatch.setattr(config, "QUESTION_CHECK_TRACKS", ("coding",))
    plans = [
        {"questions": [{"question": f"{level} {number}?", "track": "coding", "difficulty": level,
                        "key_points": ["a", "ü"], "follow_up": ""} for number in range(5)]}
        for level in config.QUESTION_CHECK_LEVELS
    ]  # fmt: skip
    backend = make_backend([fake_result(json.dumps(plan)) for plan in plans])
    rows = question_rows(backend)
    assert rows["question"].tolist() == ["easy 0?", "easy 1?", "hard 0?", "hard 1?"]
    assert rows["asked_level"].tolist() == ["easy", "easy", "hard", "hard"]
    assert json.loads(rows["key_points"][0]) == ["a", "ü"]
    assert {request["model"] for request in backend.requests} == {config.DEFAULT_MODEL}


def test_the_question_table_counts_what_the_person_saw():
    scores = pd.DataFrame(
        {
            "asked_level": ["easy", "easy", "hard", "hard"],
            "points_correct": ["yes", "partly", "yes", "yes"],
            "points_fit": ["yes", "yes", "no", "yes"],
            "perceived_level": ["easy", "medium", "hard", "hard"],
        }
    )
    table = question_table(scores).set_index("asked_level")
    assert table["points_correct"].to_dict() == {"easy": 0.5, "hard": 1.0}
    assert table["mean_perceived_level"].to_dict() == {"easy": 0.5, "hard": 2.0}
    assert table.loc["hard", "seen_as_hard"] == 2 and table.loc["easy", "seen_as_hard"] == 0
    # Swapping the levels has to turn the evidence around.
    swapped = scores.assign(asked_level=scores["asked_level"].iloc[::-1].to_numpy())
    assert senior_is_harder(scores) < 0.2 < 0.8 < senior_is_harder(swapped)


def test_strong_answers_compare_each_model_with_the_person():
    scores = pd.DataFrame({"case_id": ["a", "b"], "human_overall": ["5", "4"]})
    turns = pd.DataFrame(
        {
            "model_id": ["m"] * 5,
            "case_id": ["a", "a", "b", "b", "other"],
            "overall": [4, 3, 4, 4, 1],
        }
    )
    [row] = strong_answer_table(scores, turns).to_dict("records")
    assert (row["human_mean"], row["model_mean"], row["mean_gap"]) == (4.5, 3.75, -0.75)
    assert row["within_half_a_point"] == 0.5 and row["answers"] == 2


def test_the_closer_interviewer_is_counted_per_answer():
    scores = pd.DataFrame({"case_id": list("abcdefg"), "human_overall": ["4"] * 6 + ["5"]})
    turns = pd.DataFrame(
        {
            "model_id": ["strict"] * 7 + ["kind"] * 7,
            "case_id": list("abcdefg") * 2,
            "overall": [4, 4, 4, 4, 4, 5, 4] + [5] * 7,
        }
    )
    strict, kind = closer_interviewer(scores, turns, "strict", "kind").to_dict("records")
    assert (strict["closer"], kind["closer"], strict["tied"]) == (5, 1, 1)
    # Two-sided sign test: 2 * (1 + 6) / 2**6.
    assert strict["p_value"] == pytest.approx(14 / 64)


def test_an_unfinished_sheet_has_no_result(tmp_path):
    sheet = replace(hand_checks.SHEETS["strong-answers"], path=tmp_path / "s.csv")
    assert scored(sheet) is None
    hand_checks.write_sheet(sheet, pd.DataFrame({"question": ["Q?"], "answer": ["A"]}))
    assert scored(sheet) is None
    hand_checks.record(sheet, "1", {"human_overall": "4"})
    assert scored(sheet)["human_overall"].tolist() == ["4"]
    with pytest.raises(FileExistsError):
        hand_checks.write_sheet(sheet, pd.DataFrame())


def test_quick_clicks_do_not_overwrite_each_other(tmp_path):
    sheet = replace(hand_checks.SHEETS["strong-answers"], path=tmp_path / "s.csv")
    rows = pd.DataFrame({"question": ["Q?"] * 30, "answer": ["A"] * 30})
    hand_checks.write_sheet(sheet, rows)
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(
            pool.map(
                lambda number: hand_checks.record(sheet, str(number), {"human_overall": "3"}),
                range(1, 31),
            )
        )
    assert hand_checks.progress(sheet) == {"done": 30, "total": 30}
