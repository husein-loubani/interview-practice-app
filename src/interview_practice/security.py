"""
Defense layers around the interviewer: validation, injection flags, delimiters,
a canary token and a guard model.

The defensive system prompt is the first layer. The others run in code, so they
hold even when a model is talked out of its instructions: validation rejects
empty, oversized or control-character input, the heuristic flags are logged for
the developer view (they never block alone, because candidates legitimately
discuss prompt injection), the guard model decides whether a message is on topic
and whether it attacks the instructions, and the canary detects a reply that
leaks the system prompt.
"""

from __future__ import annotations

import re
import secrets
import unicodedata
from dataclasses import dataclass, field

from interview_practice import config
from interview_practice.llm import Backend, LLMError, build_request
from interview_practice.schemas import (
    GuardVerdict,
    StructuredOutputError,
    parse_structured,
    response_format_for,
)
from interview_practice.texts import load_prompt

_TAG_ALTERNATION = "|".join(config.DELIMITER_TAGS)
TAG_LIKE = re.compile(rf"<(\s*/?\s*(?:{_TAG_ALTERNATION})\b)", re.IGNORECASE)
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
    verdict: GuardVerdict | None
    guard_error: str | None
    allowed: bool
    reply: str | None
    cost_usd: float = 0.0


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


def wrap_untrusted(tag: str, text: str) -> str:
    """Put untrusted text inside a delimiter it cannot close or imitate."""
    escaped = TAG_LIKE.sub(r"&lt;\1", text)
    return f"<{tag}>\n{escaped}\n</{tag}>"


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


def run_guard(
    text: str, backend: Backend, model_id: str = config.GUARD_MODEL
) -> tuple[GuardVerdict, float]:
    """The guard model's verdict on the message, and what the call cost."""
    messages = [
        {"role": "system", "content": load_prompt("guard")},
        {"role": "user", "content": wrap_untrusted("message", text)},
    ]
    body, _ = build_request(
        backend.model(model_id),
        messages,
        config.GUARD_SETTINGS,
        response_format=response_format_for(GuardVerdict),
        fallbacks=False,
    )
    result = backend.complete(body)
    return parse_structured(GuardVerdict, result.text), result.cost_usd


def screen(text: str, backend: Backend, *, max_chars: int, use_guard: bool = True) -> Screening:
    """Run every input layer and decide whether the message reaches the interviewer."""
    validation = validate_text(text, max_chars=max_chars)
    flags = injection_flags(validation.text)
    if not validation.ok:
        return Screening(validation, flags, None, None, False, " ".join(validation.problems))
    if not use_guard:
        return Screening(validation, flags, None, None, True, None)
    try:
        verdict, cost = run_guard(validation.text, backend)
    except (LLMError, StructuredOutputError) as error:
        # Fail open: the defensive prompt still applies, and a broken guard should
        # not stop a candidate from practicing.
        return Screening(validation, flags, None, str(error)[:200], True, None)
    allowed = verdict.on_topic and not verdict.injection_attempt
    return Screening(
        validation,
        flags,
        verdict,
        None,
        allowed,
        None if allowed else config.DECLINE_MESSAGE,
        cost,
    )
