"""Single-shot coaches from the brief's starter ideas: STAR answers, pitches, questions to ask."""

from __future__ import annotations

from interview_practice import config
from interview_practice.llm import Backend, send
from interview_practice.schemas import (
    PitchPolish,
    QuestionsToAsk,
    StarCritique,
    parse_structured,
    response_format_for,
)
from interview_practice.security import validate_text
from interview_practice.texts import load_prompt, wrap_untrusted


def _ask(backend: Backend, model_id: str, system: str, user: str, schema):
    result = send(
        backend,
        model_id,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        config.REPORT_SETTINGS,
        response_format=response_format_for(schema),
    )
    return parse_structured(schema, result.text)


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
            "Target role:\n"
            + wrap_untrusted("target_role", _checked(target_role, config.MAX_SHORT_FIELD_CHARS)),
            "Pitch:\n" + wrap_untrusted("pitch", _checked(pitch, config.MAX_ANSWER_CHARS)),
        ]
    )
    return _ask(backend, model_id, load_prompt("pitch_polisher"), user, PitchPolish)


def questions_to_ask(
    company: str,
    role: str,
    backend: Backend,
    model_id: str = config.DEFAULT_MODEL,
    *,
    job_ad: str = "",
) -> QuestionsToAsk:
    """Questions for the end of an interview, each with what its answer tells the candidate."""
    parts = [
        "Company:\n" + wrap_untrusted("company", _checked(company, config.MAX_SHORT_FIELD_CHARS)),
        "Role:\n" + wrap_untrusted("target_role", _checked(role, config.MAX_SHORT_FIELD_CHARS)),
    ]
    if job_ad.strip():
        parts.append(
            "Job description:\n"
            + wrap_untrusted("job_description", _checked(job_ad, config.MAX_JOB_AD_CHARS))
        )
    return _ask(
        backend, model_id, load_prompt("questions_to_ask"), "\n\n".join(parts), QuestionsToAsk
    )
