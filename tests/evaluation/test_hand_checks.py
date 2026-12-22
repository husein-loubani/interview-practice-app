import json

from interview_practice import config
from interview_practice.evaluation.hand_checks import question_rows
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
