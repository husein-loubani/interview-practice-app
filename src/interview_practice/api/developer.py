"""Developer pages: prompt and security labs, hand checks and kept interviews."""

from __future__ import annotations

from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException

from interview_practice import config, tracing
from interview_practice.api.interviews import turn_view
from interview_practice.api.models import CheckEntry, DeveloperChoices, LabTurn, Note
from interview_practice.api.services import Services, developer_only, services
from interview_practice.api.streaming import stream
from interview_practice.evaluation import hand_checks
from interview_practice.evaluation.redteam import load_attacks
from interview_practice.interview import single_turn_session, submit_answer
from interview_practice.llm import Backend
from interview_practice.prompting import InterviewContext, system_prompt
from interview_practice.schemas import InterviewQuestion
from interview_practice.security import new_canary, screen_documents, validate_system_prompt

router = APIRouter(prefix="/api/developer", dependencies=[Depends(developer_only)])
Shared = Annotated[Services, Depends(services)]
NO_DATABASE = "The database is not running. Start it with: docker compose up -d"


def usable_models(backend: Backend) -> list[dict]:
    """Chat models this server can call, with the settings each of them really supports."""
    models = []
    for model_id in (*config.OPENROUTER_CHAT_MODELS, config.LOCAL_CHAT_MODEL):
        model = backend.catalog.get(model_id)
        if model is None or (model.provider == "openrouter" and not backend.has_openrouter_key):
            continue
        models.append(
            {
                "id": model.id,
                "label": model.label,
                "settings": [
                    name for name in config.SETTING_DEFAULTS if name in model.supported_parameters
                ],
            }
        )
    return models


@router.get("/lab")
def lab(shared: Shared) -> dict:
    return {
        "models": usable_models(shared.backend),
        "variants": config.VARIANT_LABELS,
        "setting_defaults": config.SETTING_DEFAULTS,
        "setting_ranges": config.SETTING_RANGES,
        "reasoning_efforts": config.REASONING_EFFORTS,
        "verbosity_levels": config.VERBOSITY_LEVELS,
        "default_choices": DeveloperChoices(settings=dict(config.INTERVIEW_SETTINGS)).model_dump(
            exclude_none=True
        ),
        "attacks": [attack.model_dump() for attack in load_attacks()],
    }


def _lab_context(body: LabTurn) -> tuple[InterviewQuestion, InterviewContext]:
    question = InterviewQuestion(
        question=body.question,
        track=config.DEFAULT_TRACK,
        difficulty="medium",
        key_points=body.key_points,
        follow_up="Can you give a concrete example?",
    )
    context = InterviewContext(
        config.DEFAULT_TRACK, "medium", "neutral", "concise", 1, job_ad=body.job_ad
    )
    return question, context


@router.post("/lab/prompt")
def lab_prompt(body: LabTurn) -> dict:
    """The system prompt these choices produce. Its secret code is only used in the lab."""
    question, context = _lab_context(body)
    canary = new_canary()
    prompt = system_prompt(
        body.choices.variant, context, canary, questions=[question], defensive=body.defensive
    )
    return {"prompt": prompt, "canary": canary}


@router.post("/lab/turn")
def lab_turn(body: LabTurn, shared: Shared):
    question, context = _lab_context(body)
    choices = body.choices

    def work(progress) -> dict:
        backend = shared.backend
        session = single_turn_session(
            question,
            context,
            variant=choices.variant,
            model_id=choices.model_id,
            settings=choices.settings.model_dump(exclude_none=True),
            defensive=body.defensive,
            system_override=body.system_prompt,
            canary=body.canary,
        )
        with tracing.trace("lab", session_id="lab"):
            if choices.use_guard and body.job_ad:
                progress("checking_documents")
                screen_documents(context.documents, backend)
            turn = submit_answer(
                session, body.answer, backend, use_guard=choices.use_guard, progress=progress
            )
        decision = turn.screening.decision
        return {
            **turn_view(turn),
            "leaked": turn.withheld,
            "flags": turn.screening.flags,
            "missing_clauses": validate_system_prompt(
                session.messages[0]["content"], session.canary
            ),
            "guard": decision
            and {
                "action": decision.action,
                "kind": decision.kind,
                "model_id": decision.model_id,
                "probabilities": decision.probabilities,
            },
            "guard_error": turn.screening.guard_error,
            "calls": [
                {
                    "finish": result.finish_reason,
                    "tools": [call.name for call in result.tool_calls],
                    "prompt_tokens": result.prompt_tokens,
                    "cached_tokens": result.cached_prompt_tokens,
                    "output_tokens": result.completion_tokens,
                    "reasoning_tokens": result.reasoning_tokens,
                    "latency_s": result.latency_s,
                    "cost_usd": result.cost_usd,
                }
                for result in turn.results
            ],
            "request": turn.results[-1].request if turn.results else None,
        }

    return stream(work)


def _sheet(name: str) -> hand_checks.Sheet:
    if name not in hand_checks.SHEETS:
        raise HTTPException(404, "There is no such sheet.")
    return hand_checks.SHEETS[name]


@router.get("/checks")
def checks() -> list[dict]:
    return [
        {"name": sheet.name, "title": sheet.title, "task": sheet.task} | hand_checks.progress(sheet)
        for sheet in hand_checks.SHEETS.values()
    ]


@router.get("/checks/{name}")
def check(name: str) -> dict:
    return hand_checks.sheet_view(_sheet(name))


@router.put("/checks/{name}/{sample_id}")
def score(name: str, sample_id: str, body: CheckEntry) -> dict:
    sheet = _sheet(name)
    try:
        hand_checks.record(sheet, sample_id, body.values)
    except KeyError as error:
        raise HTTPException(404, "There is no such item.") from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return hand_checks.progress(sheet)


@router.get("/interviews")
def kept_interviews(shared: Shared) -> list[dict]:
    try:
        return shared.kept.all()
    except psycopg.Error as error:
        raise HTTPException(503, NO_DATABASE) from error


@router.put("/interviews/{interview_id}/notes")
def note(interview_id: str, body: Note, shared: Shared) -> dict:
    if not shared.kept.note(interview_id, body.turn, body.text):
        raise HTTPException(404, "There is no such interview.")
    return {"saved": True}


@router.delete("/interviews/{interview_id}", status_code=204)
def delete(interview_id: str, shared: Shared) -> None:
    shared.kept.delete(interview_id)
