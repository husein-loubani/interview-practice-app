"""Spoken answers to text with faster-whisper, on this computer and without touching the disk."""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass
from functools import lru_cache

from faster_whisper import WhisperModel, decode_audio

from interview_practice import config

# One recording at a time: two at once would only make both slower.
_one_at_a_time = threading.Lock()


class VoiceError(RuntimeError):
    """The recording could not be read."""


@dataclass(frozen=True)
class Segment:
    """A stretch of speech, about a sentence, and when it ended in the recording."""

    text: str
    end_s: float


@lru_cache(maxsize=1)
def speech_model() -> WhisperModel:
    """Loaded on first use; the weights are downloaded once (about 480 MB)."""
    return WhisperModel(config.SPEECH_MODEL, device="cpu", compute_type="int8")


def transcribe(audio: bytes) -> str:
    """The spoken text of a whole recording."""
    return " ".join(segment.text for segment in segments_after(audio, 0.0))


def segments_after(audio: bytes, start_s: float) -> list[Segment]:
    """What is said after `start_s`. Silence is cut first, since Whisper invents words for it."""
    try:
        samples = decode_audio(io.BytesIO(audio), sampling_rate=config.SPEECH_SAMPLE_RATE)
        rest = samples[int(start_s * config.SPEECH_SAMPLE_RATE) :]
        if not len(rest):
            return []
        with _one_at_a_time:
            segments, _ = speech_model().transcribe(
                rest, vad_filter=True, hotwords=config.SPEECH_HOTWORDS
            )
            return [
                Segment(segment.text.strip(), start_s + segment.end)
                for segment in segments
                if segment.text.strip()
            ]
    except (ValueError, RuntimeError, OSError) as error:
        raise VoiceError("The recording could not be read. Try again or type.") from error
