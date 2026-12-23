"""
Running interviews, in memory only.

A turn takes ten to thirty seconds, long enough for a phone to lose its connection or for a
second tab to send something. Each answer therefore carries an id chosen by the browser: sending
the same id again returns the turn that is running or finished instead of scoring it twice, and
an answer for a question that has moved on is refused.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from uuid import uuid4

from interview_practice import config
from interview_practice.interview import InterviewSession
from interview_practice.listening import LiveAnswer


class InterviewGoneError(LookupError):
    user_message = (
        "This interview is no longer in memory, because the server restarted or it was idle for "
        "hours. Your setup and draft are kept in this browser; start a new interview with them."
    )


class ConflictError(RuntimeError):
    def __init__(self, user_message: str) -> None:
        self.user_message = user_message
        super().__init__(user_message)


BUSY = "Another answer of this interview is still being assessed. Wait for it to finish."
MOVED_ON = "This question was already answered, probably in another tab. Reload to continue."


@dataclass
class Interview:
    session: InterviewSession
    share: bool = False
    id: str = field(default_factory=lambda: uuid4().hex)
    # What the candidate sees, in order.
    transcript: list[dict] = field(default_factory=list)
    report: dict | None = None
    touched: float = field(default_factory=time.monotonic)
    # The answer being spoken in a call, under the id the browser gave it.
    _live: tuple[str, LiveAnswer] | None = None
    _results: dict[str, dict] = field(default_factory=dict)
    _running: str | None = None
    _changed: threading.Condition = field(default_factory=threading.Condition)

    @property
    def current_report(self) -> dict | None:
        """The report, unless more answers were scored after it was written."""
        if self.report and self.report["answers"] == len(self.session.assessments):
            return self.report
        return None

    def live_answer(self, answer_id: str) -> LiveAnswer:
        """The spoken answer with this id; a new id starts a new one and drops the last."""
        with self._changed:
            if self._live is None or self._live[0] != answer_id:
                self._live = (answer_id, LiveAnswer())
            return self._live[1]

    def run_alone(self, work: Callable[[], dict]) -> dict:
        """A quick change that must not happen while an answer is being assessed."""
        return self.run_once(uuid4().hex, len(self.transcript), work)

    def run_once(self, request_id: str, version: int, work: Callable[[], dict]) -> dict:
        """Run `work` for a new request id; for a known one, wait for its result.

        `version` is the number of transcript entries the browser has seen.
        """
        with self._changed:
            while self._running == request_id:
                self._changed.wait()
            if request_id in self._results:
                return self._results[request_id]
            if self._running is not None:
                raise ConflictError(BUSY)
            if version != len(self.transcript):
                raise ConflictError(MOVED_ON)
            self._running = request_id
        try:
            result = work()
            self._results[request_id] = result
            return result
        finally:
            with self._changed:
                self._running = None
                self.touched = time.monotonic()
                self._changed.notify_all()


class InterviewStore:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._interviews: dict[str, Interview] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def _drop_old(self) -> None:
        limit = self._clock() - config.INTERVIEW_LIFETIME_S
        for key in [key for key, item in self._interviews.items() if item.touched < limit]:
            del self._interviews[key]
        while len(self._interviews) > config.MAX_INTERVIEWS:
            del self._interviews[min(self._interviews, key=lambda k: self._interviews[k].touched)]

    def add(self, interview: Interview) -> None:
        with self._lock:
            interview.touched = self._clock()
            self._interviews[interview.id] = interview
            self._drop_old()

    def get(self, interview_id: str) -> Interview:
        with self._lock:
            self._drop_old()
            interview = self._interviews.get(interview_id)
            if interview is None:
                raise InterviewGoneError(interview_id)
            interview.touched = self._clock()
            return interview

    def remove(self, interview_id: str) -> None:
        with self._lock:
            self._interviews.pop(interview_id, None)
