import json

from interview_practice import config, voice
from interview_practice.api import streaming
from tests.conftest import decision_result, fake_result

STAR = {"question": "Tell me about a conflict.", "answer": "We disagreed on the metric."}


def test_options_say_what_is_running(make_api):
    options = make_api().http.get("/api/options").json()
    assert options["tracks"] == config.TRACKS and options["developer"] is False
    assert options["status"] == {"key": True, "models": True, "memory": False}


def test_results_are_the_tracked_tables(make_api):
    results = make_api().http.get("/api/results").json()
    assert {row["model"] for row in results["models"]} >= {config.DEFAULT_MODEL}


def test_other_hosts_and_origins_are_refused(make_api):
    http = make_api().http
    assert http.get("/api/options", headers={"Host": "evil.example"}).status_code == 400
    response = http.get("/api/options", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_an_invalid_field_is_named_without_repeating_the_text(make_api):
    secret = "x" * (config.MAX_ANSWER_CHARS + 1)
    response = make_api().http.post("/api/coach/star", json={"question": secret, "answer": "a"})
    assert response.status_code == 422 and "xxx" not in response.text
    assert response.json()["detail"].startswith("question:")


def test_a_coach_checks_the_text_and_answers(make_api):
    critique = {
        "situation": {"score": 3, "comment": "ok"},
    }
    documents = [decision_result("document", kinds=config.DOCUMENT_KINDS)] * 2
    api = make_api([fake_result(json.dumps(critique))], documents)
    events = api.events("/api/coach/star", STAR)
    assert [item.get("stage") for item in events[:2]] == ["checking_documents", "writing"]
    # The scripted reply does not match the schema, which a person reads as "try again".
    assert events[-1] == {"event": "error", "kind": "retry", "message": streaming.UNREADABLE}


def test_unexpected_errors_do_not_log_what_was_typed(make_api, caplog):
    api = make_api([RuntimeError("quoted: We disagreed")], [])
    api.backend.decisions = [decision_result("document", kinds=config.DOCUMENT_KINDS)] * 2
    error = api.events("/api/coach/star", STAR)[-1]
    assert error["message"] == streaming.UNEXPECTED
    assert "RuntimeError" in caplog.text and "disagreed" not in caplog.text


def test_waiting_streams_send_heartbeats(monkeypatch):
    import threading

    monkeypatch.setattr(config, "STREAM_HEARTBEAT_S", 0.01)
    release = threading.Event()
    response = streaming.stream(lambda progress: release.wait(5) and {})

    async def read():
        first = None
        async for line in response.body_iterator:
            first = first or line
            release.set()
        return first

    import asyncio

    assert asyncio.run(read()) == "\n"


def test_speech_becomes_text(make_api, monkeypatch):
    monkeypatch.setattr(voice, "transcribe", lambda audio: f"{len(audio)} bytes from a@b.com")
    http = make_api().http
    text = http.post("/api/transcribe", content=b"12345").json()["text"]
    assert text.startswith("5 bytes") and "a@b.com" not in text
    monkeypatch.setattr(config, "MAX_AUDIO_BYTES", 3)
    assert http.post("/api/transcribe", content=b"12345").status_code == 413


def test_an_unreadable_recording_is_explained(make_api, monkeypatch):
    def fail(audio):
        raise voice.VoiceError("The recording could not be read. Try again or type.")

    monkeypatch.setattr(voice, "transcribe", fail)
    response = make_api().http.post("/api/transcribe", content=b"1")
    assert response.status_code == 422 and "Try again" in response.json()["detail"]
