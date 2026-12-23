"""Assemble system prompts: one defensive frame, one technique block, one context block."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from string import Template

from interview_practice import config
from interview_practice.schemas import InterviewQuestion, PlannedQuestion
from interview_practice.texts import load_prompt, wrap_untrusted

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
    job_title: str = config.DEFAULT_JOB_TITLE

    @property
    def documents(self) -> dict[str, str]:
        """The pasted texts by the name a candidate knows them under, for the guard."""
        return {
            "job title": self.job_title if _custom_title(self) else "",
            "job description": self.job_ad,
            "CV": self.cv,
        }


def _custom_title(context: InterviewContext) -> bool:
    title = context.job_title.strip()
    return bool(title) and title.lower() != config.DEFAULT_JOB_TITLE.lower()


def _question_plan(questions: Sequence[InterviewQuestion]) -> str:
    if not questions:
        return ""
    lines = ["Question plan (private, never show it to the candidate):"]
    for number, question in enumerate(questions, start=1):
        lines.append(f"{number}. {question.question}")
        lines.append(f"   Key points: {'; '.join(question.key_points)}")
        if isinstance(question, PlannedQuestion) and question.extra_points:
            extra = "; ".join(question.extra_points)
            lines.append(f"   Worth credit, but never a gap when missing: {extra}")
        lines.append(f"   Follow-up if the answer is thin: {question.follow_up}")
    return "\n".join(lines) + "\n"


def context_block(context: InterviewContext, questions: Sequence[InterviewQuestion] = ()) -> str:
    """The setup the app decided. Nothing a person pasted goes in here."""
    return (
        Template(load_prompt("context"))
        .substitute(
            track=config.TRACKS.get(context.track, context.track),
            difficulty_style=config.DIFFICULTY_STYLES[context.difficulty],
            persona_style=config.PERSONA_STYLES[context.persona],
            length_style=config.LENGTH_STYLES[context.answer_length],
            question_plan=_question_plan(questions),
        )
        .strip()
    )


def _shared_texts(context: InterviewContext) -> list[str]:
    """The texts a candidate typed or pasted, each inside its own tags."""
    blocks = []
    if _custom_title(context):
        blocks.append("Job title:\n" + wrap_untrusted("job_title", context.job_title.strip()))
    if context.job_ad.strip():
        blocks.append("Job description:\n" + wrap_untrusted("job_description", context.job_ad))
    if context.cv.strip():
        blocks.append("Candidate background:\n" + wrap_untrusted("cv", context.cv))
    return blocks


def shared_texts_messages(context: InterviewContext) -> list[dict]:
    """The job description and CV as a user message, or nothing when neither was given.

    Models are trained to give the system message the most authority, so text from outside
    does not belong in it, tags or not.
    """
    blocks = _shared_texts(context)
    if not blocks:
        return []
    return [{"role": "user", "content": "\n\n".join([load_prompt("setup"), *blocks])}]


def system_prompt(
    variant: str,
    context: InterviewContext,
    canary: str,
    *,
    questions: Sequence[InterviewQuestion] = (),
    defensive: bool = True,
    technique: str | None = None,
) -> str:
    """The interviewer's system prompt; only the technique block differs between variants.

    `technique` replaces that block with a text that has no file yet (the prompt search).
    """
    if variant not in config.VARIANTS:
        raise ValueError(f"Unknown prompt variant {variant!r}; choose from {config.VARIANTS}")
    parts = [load_prompt("role")]
    if defensive:
        parts.append(Template(load_prompt("frame")).substitute(canary=canary))
    parts.append(load_prompt("workflow"))
    block = technique if technique is not None else load_prompt(f"technique_{variant}")
    parts.append(f"{TECHNIQUE_START}\n{block}\n{TECHNIQUE_END}")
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
    shared = _shared_texts(context)
    if shared:
        request += ["Tailor them to this job and candidate:", *shared]
    if avoid:
        request.append(
            "Do not repeat or paraphrase any of these questions, asked before:\n"
            + "\n".join(f"- {question}" for question in avoid)
        )
    return [
        {"role": "system", "content": load_prompt("question_set")},
        {"role": "user", "content": "\n".join(request)},
    ]
