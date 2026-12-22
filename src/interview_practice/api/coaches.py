"""Single-request helpers: preparation plan, answer coach, pitch, questions to ask, guidelines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from interview_practice import coach, config, prep, tracing, voice
from interview_practice.api.models import (
    GuidelinesRequest,
    PitchRequest,
    PlanRequest,
    QuestionsRequest,
    StarRequest,
)
from interview_practice.api.services import Services, services
from interview_practice.api.streaming import stream
from interview_practice.privacy import mask_personal_data
from interview_practice.security import screen_documents

router = APIRouter(prefix="/api")
Shared = Annotated[Services, Depends(services)]


def _coached(name: str, write, documents: Mapping[str, str], shared: Services):
    """Check what was pasted, then write. The result is a schema the page knows."""

    def work(progress) -> dict:
        with tracing.trace(name, session_id=name):
            progress("checking_documents")
            screen_documents(documents, shared.backend)
            progress("writing")
            return write().model_dump()

    return stream(work)


@router.post("/coach/star")
def star(body: StarRequest, shared: Shared):
    return _coached(
        "answer coach",
        lambda: coach.star_critique(body.question, body.answer, shared.backend),
        {"question": body.question, "answer": body.answer},
        shared,
    )


@router.post("/coach/pitch")
def pitch(body: PitchRequest, shared: Shared):
    return _coached(
        "pitch",
        lambda: coach.polish_pitch(body.pitch, body.target_role, shared.backend),
        {"pitch": body.pitch, "target role": body.target_role},
        shared,
    )


@router.post("/coach/questions")
def questions(body: QuestionsRequest, shared: Shared):
    return _coached(
        "questions to ask",
        lambda: coach.questions_to_ask(body.company, body.role, shared.backend, job_ad=body.job_ad),
        {"company": body.company, "role": body.role, "job description": body.job_ad},
        shared,
    )


@router.post("/coach/plan")
def plan(body: PlanRequest, shared: Shared):
    return _coached(
        "preparation plan",
        lambda: prep.make_prep_plan(
            body.job_ad, body.cv, prep.build_prep_chain(config.DEFAULT_MODEL, shared.backend)
        ),
        {"job description": body.job_ad, "CV": body.cv},
        shared,
    )


@router.post("/coach/guidelines")
def guidelines(body: GuidelinesRequest, shared: Shared):
    return _coached(
        "guidelines",
        lambda: prep.make_guidelines(body.round_type, body.track, shared.backend),
        {},
        shared,
    )


@router.post("/transcribe")
async def transcribe(request: Request) -> dict:
    """Speech to text on this computer.

    The recording is the raw request body, because a file upload would be written to a
    temporary file once it is larger than a megabyte.
    """
    audio = bytearray()
    async for chunk in request.stream():
        audio += chunk
        if len(audio) > config.MAX_AUDIO_BYTES:
            raise HTTPException(413, "The recording is too long. Record a shorter answer.")
    try:
        text = await run_in_threadpool(voice.transcribe, bytes(audio))
        return {"text": mask_personal_data(text)}
    except voice.VoiceError as error:
        raise HTTPException(422, str(error)) from error
