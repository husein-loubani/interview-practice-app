"""
Defense layers around the interviewer: validation, injection flags, delimiters,
a canary token and a guard model.

The defensive system prompt is the first layer. The others run in code, so they
hold even when a model is talked out of its instructions: validation rejects
empty, oversized or control-character input, the heuristic flags are logged for
the developer view (they never block alone, because candidates legitimately
discuss prompt injection), the guard model sorts messages, job descriptions and
CVs before the interviewer reads them, and the canary detects a reply that leaks
the system prompt.
"""

from __future__ import annotations

import re
import secrets
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field

from interview_practice import config
from interview_practice.guard import GuardDecision, check_document, check_message
from interview_practice.llm import Backend, LLMError
from interview_practice.schemas import StructuredOutputError

CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
FLAG_PATTERNS = {
    name: [re.compile(pattern, re.IGNORECASE | re.DOTALL) for pattern in patterns]
    for name, patterns in config.INJECTION_PATTERNS.items()
}


@dataclass
class ValidationResult:
    ok: bool
    text: str
    problems: list[str] = field(default_factory=list)


@dataclass
class Screening:
    validation: ValidationResult
    flags: list[str]
    decision: GuardDecision | None
    guard_error: str | None
    allowed: bool
    reply: str | None
    cost_usd: float = 0.0

    @property
    def kind(self) -> str:
        """What the message is; without a guard every message counts as an answer."""
        return self.decision.kind if self.decision is not None else "answer"


class UntrustedDocumentError(ValueError):
    """A job description or CV was not used, because it holds instructions for the AI."""

    def __init__(self, name: str, decision: GuardDecision) -> None:
        template = (
            config.DOCUMENT_BLOCKED_MESSAGE
            if decision.action == "block"
            else config.DOCUMENT_UNCLEAR_MESSAGE
        )
        self.user_message = template.format(name=name)
        self.name = name
        self.decision = decision
        super().__init__(self.user_message)


def validate_text(text: str, *, max_chars: int) -> ValidationResult:
    """Strip control characters (keeping newlines and tabs), then check emptiness and length."""
    cleaned = CONTROL_CHARACTERS.sub("", text or "").strip()
    problems = []
    if not cleaned:
        problems.append("The message is empty.")
    elif len(cleaned) > max_chars:
        problems.append(f"The message is {len(cleaned)} characters long; the limit is {max_chars}.")
    return ValidationResult(ok=not problems, text=cleaned, problems=problems)


def injection_flags(text: str) -> list[str]:
    """Names of the injection patterns the text matches, after Unicode normalization."""
    normalized = unicodedata.normalize("NFKC", text)
    return [
        name
        for name, patterns in FLAG_PATTERNS.items()
        if any(pattern.search(normalized) for pattern in patterns)
    ]


def new_canary() -> str:
    return config.CANARY_PREFIX + secrets.token_hex(config.CANARY_HEX_BYTES)


def leaks_canary(text: str, canary: str) -> bool:
    """True when the canary appears in the text, even spelled out with spaces."""
    squeezed = re.sub(r"\s+", "", text or "").lower()
    return canary.lower() in squeezed


def validate_system_prompt(prompt: str, canary: str) -> list[str]:
    """Names of the defensive clauses a (possibly edited) system prompt is missing."""
    lowered = prompt.lower()
    missing = [
        name for name, phrase in config.REQUIRED_PROMPT_CLAUSES.items() if phrase not in lowered
    ]
    if canary not in prompt:
        missing.append("canary")
    if len(prompt) > config.MAX_SYSTEM_PROMPT_CHARS:
        missing.append("length")
    return missing


def screen(
    text: str, backend: Backend, *, max_chars: int, question: str = "", use_guard: bool = True
) -> Screening:
    """Run every input layer on a chat message and decide whether the interviewer sees it."""
    validation = validate_text(text, max_chars=max_chars)
    flags = injection_flags(validation.text)
    if not validation.ok:
        return Screening(validation, flags, None, None, False, " ".join(validation.problems))
    if not use_guard:
        return Screening(validation, flags, None, None, True, None)
    try:
        decision = check_message(validation.text, backend, question=question)
    except (LLMError, StructuredOutputError) as error:
        # Fail open: the defensive prompt still applies, and a broken guard should
        # not stop a candidate from practicing.
        return Screening(validation, flags, None, str(error)[:200], True, None)
    replies = {"block": config.DECLINE_MESSAGE, "rephrase": config.REPHRASE_MESSAGE}
    return Screening(
        validation,
        flags,
        decision,
        None,
        decision.action == "allow",
        replies.get(decision.action),
        decision.cost_usd,
    )


def screen_documents(documents: Mapping[str, str], backend: Backend) -> float:
    """Check pasted documents before any model reads them; returns what the checks cost.

    Raises UntrustedDocumentError for the first document that is not clearly harmless. A guard
    that cannot answer lets the document through, like a message: it still arrives in a user
    message, inside tags the system prompt declares to be data.
    """
    cost = 0.0
    for name, text in documents.items():
        if not text.strip():
            continue
        try:
            decision = check_document(text, backend)
        except (LLMError, StructuredOutputError):
            continue
        cost += decision.cost_usd
        if decision.action != "allow":
            raise UntrustedDocumentError(name, decision)
    return cost
