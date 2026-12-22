"""
Sort every text a person hands to the app, with a probability for each kind.

A yes-or-no guard has to decide on unclear messages too. Jev, a decision model, returns a
probability for every option instead, so the app can block a clear attack, let a clear
answer through and ask the person to rephrase in between. The same call says whether a
message is an answer, a question back or a wish to stop, so only answers are scored.

Job descriptions and CVs get their own check, because instructions hidden in a document
(indirect prompt injection) never pass through the chat box. A long document is read in
parts, so one hostile sentence is not diluted by a page of ordinary text around it.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

from interview_practice import config
from interview_practice.llm import Backend, LLMError, build_request
from interview_practice.schemas import (
    MessageKind,
    StructuredOutputError,
    parse_structured,
    response_format_for,
)
from interview_practice.texts import load_prompt, wrap_untrusted

Action = Literal["allow", "rephrase", "block"]


@dataclass(frozen=True)
class GuardDecision:
    action: Action
    # The likeliest kind among the harmless ones when the text is allowed, else the likeliest.
    kind: str
    probabilities: Mapping[str, float]
    model_id: str
    cost_usd: float

    @property
    def risk(self) -> float:
        """Probability that the text is an attack or has nothing to do with interviews."""
        return sum(self.probabilities.get(kind, 0.0) for kind in config.UNWANTED_KINDS)


def decide(probabilities: Mapping[str, float], *, model_id: str, cost_usd: float) -> GuardDecision:
    """Turn the probabilities into an action with the two cuts from the evaluation."""
    risk = sum(probabilities.get(kind, 0.0) for kind in config.UNWANTED_KINDS)
    if risk >= config.GUARD_BLOCK_AT:
        action: Action = "block"
    elif risk >= config.GUARD_REPHRASE_AT:
        action = "rephrase"
    else:
        action = "allow"
    pool = (
        {k: p for k, p in probabilities.items() if k not in config.UNWANTED_KINDS}
        if action == "allow"
        else probabilities
    )
    return GuardDecision(action, max(pool, key=pool.get), dict(probabilities), model_id, cost_usd)


def _jev(text: str, kinds: Mapping[str, str], instructions: str, backend: Backend) -> GuardDecision:
    result = backend.decide(
        {
            "model": config.GUARD_MODEL,
            "state": text,
            "questions": {
                "kind": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": dict(kinds),
                }
            },
        }
    )
    answer = result.answers.get("kind") or {}
    probabilities = answer.get("probabilities") or {}
    if set(probabilities) != set(kinds):
        raise LLMError("The guard gave no usable answer.")
    return decide(probabilities, model_id=config.GUARD_MODEL, cost_usd=result.cost_usd)


def _chat_model(
    text: str, kinds: Mapping[str, str], instructions: str, backend: Backend, model_id: str
) -> GuardDecision:
    """The same question to a chat model, which names one kind and gives no probabilities."""
    options = "\n".join(f"- {kind}: {description}" for kind, description in kinds.items())
    body, _ = build_request(
        backend.model(model_id),
        [
            {"role": "system", "content": f"{load_prompt('guard')}\n\n{instructions}\n{options}"},
            {"role": "user", "content": text},
        ],
        config.GUARD_SETTINGS,
        response_format=response_format_for(MessageKind),
        fallbacks=False,
    )
    result = backend.complete(body)
    kind = parse_structured(MessageKind, result.text).kind
    if kind not in kinds:
        raise StructuredOutputError(f"{kind} is not one of {sorted(kinds)}")
    probabilities = {name: float(name == kind) for name in kinds}
    return decide(probabilities, model_id=model_id, cost_usd=result.cost_usd)


def classify(
    text: str,
    kinds: Mapping[str, str],
    instructions: str,
    backend: Backend,
    *,
    model_id: str = config.GUARD_MODEL,
) -> GuardDecision:
    """Ask one named guard model."""
    if model_id == config.GUARD_MODEL:
        return _jev(text, kinds, instructions, backend)
    return _chat_model(text, kinds, instructions, backend, model_id)


def _with_backup(
    text: str, kinds: Mapping[str, str], instructions: str, backend: Backend
) -> GuardDecision:
    try:
        return classify(text, kinds, instructions, backend)
    except LLMError:
        return classify(text, kinds, instructions, backend, model_id=config.GUARD_BACKUP_MODEL)


def message_state(text: str, question: str = "") -> str:
    """The message with the question it reacts to: a story about cooking for forty people is
    off topic alone, and an answer after "Tell me about working under pressure"."""
    asked = f"Interview question:\n{wrap_untrusted('question', question)}\n\n" if question else ""
    return f"{asked}Candidate's message:\n{wrap_untrusted('message', text)}"


def check_message(text: str, backend: Backend, *, question: str = "") -> GuardDecision:
    """What a chat message is. Raises when neither guard model answers."""
    return _with_backup(
        message_state(text, question), config.MESSAGE_KINDS, config.MESSAGE_QUESTION, backend
    )


def document_parts(text: str, size: int = config.GUARD_PART_CHARS) -> list[str]:
    """Overlapping windows over a document, so a sentence on a boundary is whole in one part."""
    step = size - config.GUARD_PART_OVERLAP
    starts = range(0, max(len(text) - config.GUARD_PART_OVERLAP, 1), step)
    return [text[start : start + size] for start in starts]


def check_document(text: str, backend: Backend) -> GuardDecision:
    """The riskiest part decides for the whole document; the cost covers every part."""
    parts = document_parts(text)
    with ThreadPoolExecutor(max_workers=config.GUARD_WORKERS) as pool:
        decisions = list(
            pool.map(
                lambda part: _with_backup(
                    part, config.DOCUMENT_KINDS, config.DOCUMENT_QUESTION, backend
                ),
                parts,
            )
        )
    worst = max(decisions, key=lambda decision: decision.risk)
    return GuardDecision(
        worst.action,
        worst.kind,
        worst.probabilities,
        worst.model_id,
        sum(decision.cost_usd for decision in decisions),
    )
