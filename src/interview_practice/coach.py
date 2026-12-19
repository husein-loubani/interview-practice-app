"""The two single-shot coaches from the brief's starter ideas: STAR answers and elevator pitches."""

from __future__ import annotations

from interview_practice import config
from interview_practice.llm import Backend, build_request
from interview_practice.schemas import (
    PitchPolish,
    StarCritique,
    parse_structured,
    response_format_for,
)
from interview_practice.security import validate_text, wrap_untrusted
from interview_practice.texts import load_prompt


def _ask(backend: Backend, model_id: str, system: str, user: str, schema):
    body, _ = build_request(
        backend.model(model_id),
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        config.REPORT_SETTINGS,
        response_format=response_format_for(schema),
    )
    return parse_structured(schema, backend.complete(body).text)


def _checked(text: str, limit: int) -> str:
    result = validate_text(text, max_chars=limit)
    if not result.ok:
        raise ValueError(" ".join(result.problems))
    return result.text


def star_critique(
    question: str, answer: str, backend: Backend, model_id: str = config.DEFAULT_MODEL
) -> StarCritique:
    """Per-beat STAR scores, gaps and a rewrite of a behavioral answer."""
    user = "\n\n".join(
        [
            "Question:\n" + wrap_untrusted("question", _checked(question, config.MAX_ANSWER_CHARS)),
            "Draft answer:\n"
            + wrap_untrusted("candidate_answer", _checked(answer, config.MAX_ANSWER_CHARS)),
        ]
    )
    return _ask(backend, model_id, load_prompt("star_coach"), user, StarCritique)


def polish_pitch(
    pitch: str, target_role: str, backend: Backend, model_id: str = config.DEFAULT_MODEL
) -> PitchPolish:
    """A rewritten self-introduction with what to emphasize and what to cut."""
    user = "\n\n".join(
        [
            "Target role:\n" + wrap_untrusted("target_role", _checked(target_role, 200)),
            "Pitch:\n" + wrap_untrusted("pitch", _checked(pitch, config.MAX_ANSWER_CHARS)),
        ]
    )
    return _ask(backend, model_id, load_prompt("pitch_polisher"), user, PitchPolish)
