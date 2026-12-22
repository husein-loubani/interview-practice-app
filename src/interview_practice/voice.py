"""Spoken answers to text with faster-whisper, on this computer and without touching the disk."""

from __future__ import annotations

import io
import threading
from functools import lru_cache

from faster_whisper import WhisperModel

from interview_practice import config

# One recording at a time: two at once would only make both slower.
_one_at_a_time = threading.Lock()


class VoiceError(RuntimeError):
    """The recording could not be read."""


@lru_cache(maxsize=1)
def speech_model() -> WhisperModel:
    """Loaded on first use; the weights are downloaded once (about 480 MB)."""
    return WhisperModel(config.SPEECH_MODEL, device="cpu", compute_type="int8")


def transcribe(audio: bytes) -> str:
    """The spoken text. Silence is cut first, since Whisper invents words for it."""
    try:
        with _one_at_a_time:
            segments, _ = speech_model().transcribe(
                io.BytesIO(audio), vad_filter=True, hotwords=config.SPEECH_HOTWORDS
            )
            return " ".join(segment.text.strip() for segment in segments).strip()
    except (ValueError, RuntimeError, OSError) as error:
        raise VoiceError("The recording could not be read. Try again or type.") from error
