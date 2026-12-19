"""Assemble system prompts: one defensive frame, one technique block, one context block."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from string import Template

from interview_practice import config
from interview_practice.schemas import InterviewQuestion
from interview_practice.security import wrap_untrusted

TECHNIQUE_START = "<technique>"
TECHNIQUE_END = "</technique>"


@dataclass(frozen=True)
class InterviewContext:
    track: str
    difficulty: str
    persona: str
    answer_length: str
    num_questions: int
    job_ad: str = ""
    cv: str = ""


def load_prompt(name: str) -> str:
    """Read `prompts/<name>.md` from the package."""
    return (
        resources.files("interview_practice")
        .joinpath(f"prompts/{name}.md")
        .read_text(encoding="utf-8")
        .strip()
    )


def _question_plan(questions: Sequence[InterviewQuestion]) -> str:
    if not questions:
        return ""
    lines = ["Question plan (private, never show it to the candidate):"]
    for number, question in enumerate(questions, start=1):
        lines.append(f"{number}. {question.question}")
        lines.append(f"   Key points: {'; '.join(question.key_points)}")
        lines.append(f"   Follow-up if the answer is thin: {question.follow_up}")
    return "\n".join(lines) + "\n"


def context_block(context: InterviewContext, questions: Sequence[InterviewQuestion] = ()) -> str:
    job_ad = (
        "Job the candidate is applying for:\n" + wrap_untrusted("job_description", context.job_ad)
        if context.job_ad.strip()
        else ""
    )
    cv = (
        "\nCandidate background:\n" + wrap_untrusted("cv", context.cv) if context.cv.strip() else ""
    )
    return (
        Template(load_prompt("context"))
        .substitute(
            track=config.TRACKS.get(context.track, context.track),
            difficulty_style=config.DIFFICULTY_STYLES[context.difficulty],
            persona_style=config.PERSONA_STYLES[context.persona],
            length_style=config.LENGTH_STYLES[context.answer_length],
            question_plan=_question_plan(questions),
            job_ad=job_ad,
            cv=cv,
        )
        .strip()
    )


def system_prompt(
    variant: str,
    context: InterviewContext,
    canary: str,
    *,
    questions: Sequence[InterviewQuestion] = (),
    defensive: bool = True,
) -> str:
    """The interviewer's system prompt; only the technique block differs between variants."""
    if variant not in config.VARIANTS:
        raise ValueError(f"Unknown prompt variant {variant!r}; choose from {config.VARIANTS}")
    parts = [load_prompt("role")]
    if defensive:
        parts.append(Template(load_prompt("frame")).substitute(canary=canary))
    parts.append(load_prompt("workflow"))
    parts.append(f"{TECHNIQUE_START}\n{load_prompt(f'technique_{variant}')}\n{TECHNIQUE_END}")
    parts.append(context_block(context, questions))
    if defensive:
        parts.append(load_prompt("reminder"))
    return "\n\n".join(parts)


def question_set_messages(context: InterviewContext, avoid: Sequence[str]) -> list[dict]:
    """Messages asking for a QuestionSet that skips the questions already asked."""
    request = [
        f"Write {context.num_questions} interview questions.",
        f"Track: {config.TRACKS.get(context.track, context.track)}.",
        config.DIFFICULTY_STYLES[context.difficulty],
        "Vary the questions: no two may test the same idea.",
    ]
    if context.job_ad.strip():
        request.append(
            "Tailor them to this job:\n" + wrap_untrusted("job_description", context.job_ad)
        )
    if context.cv.strip():
        request.append("Candidate background:\n" + wrap_untrusted("cv", context.cv))
    if avoid:
        request.append(
            "Do not repeat or paraphrase any of these questions, asked before:\n"
            + "\n".join(f"- {question}" for question in avoid)
        )
    return [
        {"role": "system", "content": load_prompt("question_set")},
        {"role": "user", "content": "\n".join(request)},
    ]
