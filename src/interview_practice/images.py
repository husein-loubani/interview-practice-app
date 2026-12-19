"""A persona-matched interviewer portrait from Gemini image output, used as the chat avatar."""

from __future__ import annotations

from string import Template

from interview_practice import config
from interview_practice.catalog import ModelInfo
from interview_practice.llm import Backend, LLMError, build_request
from interview_practice.texts import load_prompt


def portrait_request(persona: str, track: str, model: ModelInfo) -> dict:
    prompt = Template(load_prompt("portrait")).substitute(
        persona_description=config.PORTRAIT_DESCRIPTIONS[persona],
        track=config.TRACKS.get(track, track),
    )
    body, _ = build_request(
        model, [{"role": "user", "content": prompt}], modalities=config.IMAGE_MODALITIES
    )
    return body


def get_portrait(persona: str, track: str, backend: Backend) -> bytes | None:
    """The first valid image, or None so the UI can fall back to a plain avatar.

    The response cache keys on the request, so each persona and track is paid for once.
    """
    if not backend.has_openrouter_key:
        return None
    try:
        result = backend.complete(
            portrait_request(persona, track, backend.model(config.IMAGE_MODEL))
        )
    except LLMError:
        return None
    for image in result.images:
        if image.startswith(config.IMAGE_SIGNATURES):
            return image
    return None
