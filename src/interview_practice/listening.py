"""
The interviewer listens while a spoken answer is still going on.

Every few seconds the browser sends the recording so far. Finished sentences are written down
once and kept, so a long answer never has to be read from the start again. A local model then
says what the candidate is doing, and the interviewer waits, leads back to the question, or
stops the answer. The model only picks one of three words. The interviewer's sentences are
fixed, so nothing a candidate says can put words into the interviewer's mouth.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Literal

from interview_practice import config, voice
from interview_practice.llm import Backend, LLMError, build_request
from interview_practice.schemas import (
    Listening,
    StructuredOutputError,
    parse_structured,
    response_format_for,
)
from interview_practice.texts import load_prompt

Action = Literal["wait", "steer", "stop"]
STEER = "Let me stop you for a moment and come back to my question. {question}"
STOP = "Let me stop you there. That gives me enough for this question."


@dataclass
class LiveAnswer:
    """One spoken answer while it is being given."""

    settled: str = ""
    settled_until_s: float = 0.0
    # The last sentence can still change while the candidate is talking.
    open_end: str = ""
    # Words before this were already answered with "come back to my question".
    steered_at_word: int | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def text(self) -> str:
        return f"{self.settled} {self.open_end}".strip()

    def hear(self, audio: bytes, *, finished: bool) -> None:
        """Write down what is new in the recording, which always starts at the first word."""
        segments = voice.segments_after(audio, self.settled_until_s)
        done = segments if finished else segments[:-1]
        if done:
            self.settled = " ".join([self.settled, *(item.text for item in done)]).strip()
            self.settled_until_s = done[-1].end_s
        self.open_end = "" if finished or not segments else segments[-1].text


def listener_request(question: str, said: str, backend: Backend) -> dict:
    words = said.split()
    earlier = " ".join(words[: -config.LISTENER_LATEST_WORDS]) or "(nothing yet)"
    latest = " ".join(words[-config.LISTENER_LATEST_WORDS :])
    body, _ = build_request(
        backend.model(config.LISTENER_MODEL),
        [
            {"role": "system", "content": load_prompt("listener")},
            {
                "role": "user",
                "content": f"Question: {question}\n\nEarlier:\n<speech>\n{earlier}\n</speech>\n\n"
                f"Latest words:\n<speech>\n{latest}\n</speech>",
            },
        ],
        config.LISTENER_SETTINGS,
        response_format=response_format_for(Listening),
    )
    # Ollama reads this field; the shared request builder writes OpenRouter's form of it.
    return {**body, "reasoning_effort": config.LISTENER_REASONING}


def what_now(question: str, said: str, backend: Backend, *, repeat: int = 0) -> str:
    """What the candidate is doing. When the model cannot say, they are answering."""
    try:
        result = backend.complete(listener_request(question, said, backend), repeat=repeat)
        return parse_structured(Listening, result.text).now
    except (LLMError, StructuredOutputError):
        return "answering"


def react(answer: LiveAnswer, question: str, backend: Backend) -> Action:
    """Wait, lead back to the question once, or stop an answer that is over."""
    words = answer.text.split()
    since = answer.steered_at_word or 0
    if len(words) - since < config.LISTENER_MIN_WORDS:
        return "wait"
    now = what_now(question, answer.text, backend)
    if now == "answering":
        return "wait"
    if now == "drifting" and answer.steered_at_word is None:
        answer.steered_at_word = len(words)
        return "steer"
    return "stop"


def sentence_for(action: Action, question: str) -> str | None:
    if action == "steer":
        return STEER.format(question=question)
    return STOP if action == "stop" else None
