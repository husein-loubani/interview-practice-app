from types import SimpleNamespace

import pytest

from interview_practice import config
from interview_practice.api.store import Interview, InterviewGoneError, InterviewStore


def test_idle_interviews_are_dropped():
    now = [0.0]
    store = InterviewStore(clock=lambda: now[0])
    interview = Interview(SimpleNamespace())
    store.add(interview)
    now[0] = config.INTERVIEW_LIFETIME_S - 1
    assert store.get(interview.id) is interview
    now[0] += config.INTERVIEW_LIFETIME_S + 1
    with pytest.raises(InterviewGoneError):
        store.get(interview.id)


def test_the_longest_idle_interview_makes_room(monkeypatch):
    monkeypatch.setattr(config, "MAX_INTERVIEWS", 2)
    now = [0.0]
    store = InterviewStore(clock=lambda: now[0])
    items = [Interview(SimpleNamespace()) for _ in range(3)]
    for item in items:
        now[0] += 1
        store.add(item)
    assert store.get(items[2].id) and store.get(items[1].id)
    with pytest.raises(InterviewGoneError):
        store.get(items[0].id)
