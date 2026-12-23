import pytest

from interview_practice import config, listening, voice
from interview_practice.listening import LiveAnswer, react, sentence_for
from interview_practice.llm import LLMError
from interview_practice.voice import Segment
from tests.conftest import fake_result

QUESTION = "What is recall@k?"
LONG = " ".join(f"word{number}" for number in range(config.LISTENER_MIN_WORDS))


def says(now):
    return fake_result(f'{{"latest": "x", "now": "{now}"}}')


@pytest.fixture
def speech(monkeypatch):
    """Scripts what the speech model hears; returns the starting points it was asked for."""
    script, starts = [], []

    def heard(audio, start_s):
        starts.append(start_s)
        return script.pop(0)

    monkeypatch.setattr(voice, "segments_after", heard)
    return script, starts


def test_finished_sentences_are_read_once(speech):
    script, starts = speech
    script += [
        [Segment("Recall is a share.", 4.0), Segment("It counts the rel", 6.0)],
        [Segment("It counts the relevant ones.", 7.5), Segment("And", 8.0)],
        [Segment("And k is the cut.", 9.5)],
    ]
    answer = LiveAnswer()
    answer.hear(b"", finished=False)
    assert answer.text == "Recall is a share. It counts the rel"
    answer.hear(b"", finished=False)
    answer.hear(b"", finished=True)
    assert answer.text == "Recall is a share. It counts the relevant ones. And k is the cut."
    assert starts == [0.0, 4.0, 7.5]


def test_silence_at_the_end_drops_the_unfinished_guess(speech):
    speech[0].extend([[Segment("Recall", 1.0)], []])
    answer = LiveAnswer()
    answer.hear(b"", finished=False)
    answer.hear(b"", finished=True)
    assert answer.text == ""


def test_nobody_is_interrupted_at_the_start(make_backend):
    backend = make_backend()
    assert react(LiveAnswer(settled="A short start."), QUESTION, backend) == "wait"
    assert backend.requests == []


@pytest.mark.parametrize(
    ("now", "action"), [("answering", "wait"), ("drifting", "steer"), ("repeating", "stop")]
)
def test_what_the_candidate_does_decides(make_backend, now, action):
    assert react(LiveAnswer(settled=LONG), QUESTION, make_backend([says(now)])) == action


def test_a_second_drift_ends_the_answer_after_time_to_come_back(make_backend):
    backend = make_backend([says("drifting"), says("drifting")])
    answer = LiveAnswer(settled=LONG)
    assert react(answer, QUESTION, backend) == "steer"
    answer.settled += " and a few more words"
    assert react(answer, QUESTION, backend) == "wait" and len(backend.requests) == 1
    answer.settled += " " + LONG
    assert react(answer, QUESTION, backend) == "stop"


@pytest.mark.parametrize("reply", [LLMError("off"), fake_result("not json"), says("bored")])
def test_when_the_model_fails_the_interviewer_keeps_listening(make_backend, reply):
    assert react(LiveAnswer(settled=LONG), QUESTION, make_backend([reply])) == "wait"


def test_only_the_local_model_hears_the_candidate(make_backend):
    backend = make_backend([says("answering")])
    react(LiveAnswer(settled="early part " + LONG), QUESTION, backend)
    request = backend.requests[0]
    assert request["model"] == config.LOCAL_CHAT_MODEL and request["reasoning_effort"] == "none"
    earlier, latest = request["messages"][1]["content"].split("Latest words:")
    assert "early part" in earlier and "early part" not in latest


def test_the_interviewer_says_only_fixed_sentences():
    assert QUESTION in sentence_for("steer", QUESTION)
    assert sentence_for("stop", QUESTION) == listening.STOP and sentence_for("wait", "") is None
