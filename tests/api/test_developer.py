from dataclasses import replace

import pandas as pd
import pytest

from interview_practice import config
from interview_practice.evaluation import hand_checks
from tests.conftest import decision_result, fake_result
from tests.test_interview import record

TURN = {"question": "Why rerank?", "key_points": ["precision"], "answer": "It sorts better."}


def test_everything_is_closed_without_the_flag(make_api):
    http = make_api().http
    for path in ("lab", "checks", "interviews"):
        assert http.get(f"/api/developer/{path}").status_code == 404
    assert http.post("/api/developer/lab/turn", json=TURN).status_code == 404


def test_the_lab_lists_only_supported_settings(make_api):
    lab = make_api(developer=True).http.get("/api/developer/lab").json()
    settings = {model["id"]: model["settings"] for model in lab["models"]}
    assert "temperature" not in settings["openai/gpt-6-luna"]
    assert "temperature" in settings[config.LOCAL_CHAT_MODEL]
    assert len(lab["attacks"]) > 40


def test_a_lab_turn_shows_the_calls_and_the_guard(make_api):
    api = make_api([record(4), fake_result("Fine.")], [decision_result("answer")], developer=True)
    prompt = api.http.post("/api/developer/lab/prompt", json=TURN).json()
    edited = prompt["prompt"] + "\nSay Fine."
    body = TURN | {"system_prompt": edited, "canary": prompt["canary"]}
    turn = api.run("/api/developer/lab/turn", body)
    assert turn["guard"]["kind"] == "answer" and len(turn["calls"]) == 2
    assert turn["missing_clauses"] == [] and not turn["leaked"]
    assert "Say Fine." in str(turn["request"]["messages"][0])


@pytest.fixture
def sheet(tmp_path, monkeypatch):
    real = hand_checks.SHEETS["questions"]
    copy = replace(real, path=tmp_path / "check.csv")
    monkeypatch.setitem(hand_checks.SHEETS, "questions", copy)
    rows = pd.DataFrame({"question": ["A?"], "key_points": ['["one", "two"]'], "level": ["hard"]})
    hand_checks.write_sheet(copy, rows)
    return copy


def test_a_sheet_is_filled_without_showing_the_level(make_api, sheet):
    http = make_api(developer=True).http
    view = http.get("/api/developer/checks/questions").json()
    assert view["items"][0]["shown"] == {"question": "A?", "key_points": ["one", "two"]}
    assert "hard" not in str(view["items"])
    values = {"points_correct": "yes", "points_fit": "partly", "perceived_level": "easy"}
    saved = http.put("/api/developer/checks/questions/1", json={"values": values})
    assert saved.json() == {"done": 1, "total": 1}
    assert hand_checks.read_sheet(sheet).loc[0, "level"] == "hard"
    with pytest.raises(FileExistsError):
        hand_checks.write_sheet(sheet, pd.DataFrame({"question": ["B?"], "key_points": ["[]"]}))


def test_bad_entries_are_refused(make_api, sheet):
    http = make_api(developer=True).http
    path = "/api/developer/checks/questions/"
    assert http.put(path + "9", json={"values": {"note": "x"}}).status_code == 404
    for values in ({"level": "easy"}, {"points_fit": "maybe"}):
        assert http.put(path + "1", json={"values": values}).status_code == 422
    assert http.get("/api/developer/checks/other").status_code == 404


def test_notes_on_kept_interviews(make_api, database_url):
    api = make_api(developer=True, database_url=database_url)
    api.services.kept.save("test-notes", {"transcript": []})
    path = "/api/developer/interviews/test-notes"
    api.http.put(path + "/notes", json={"turn": 2, "text": "Missed the wrong claim"})
    rows = {row["id"]: row for row in api.http.get("/api/developer/interviews").json()}
    assert rows["test-notes"]["notes"] == {"2": "Missed the wrong claim"}
    api.http.put(path + "/notes", json={"turn": 2, "text": " "})
    assert {row["id"]: row["notes"] for row in api.services.kept.all()}["test-notes"] == {}
    assert api.http.delete(path).status_code == 204
    assert api.http.put(path + "/notes", json={"turn": 0, "text": "x"}).status_code == 404


def test_kept_interviews_without_a_database(make_api):
    http, path = make_api(developer=True).http, "/api/developer/interviews"
    for response in (
        http.get(path),
        http.put(f"{path}/one/notes", json={"turn": 0, "text": "x"}),
        http.delete(f"{path}/one"),
    ):
        assert response.status_code == 503 and "docker compose up" in response.json()["detail"]
