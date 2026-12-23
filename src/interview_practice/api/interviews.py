"""The mock interview: set up, answer, stop, go back, report."""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from interview_practice import config, tracing, voice
from interview_practice.api.models import NewAnswer, NewInterview
from interview_practice.api.recordings import recording
from interview_practice.api.services import Services, services
from interview_practice.api.store import ConflictError, Interview
from interview_practice.api.streaming import stream
from interview_practice.interview import (
    InterviewSession,
    TurnResult,
    can_resume,
    create_session,
    end_early,
    final_report,
    open_interview,
    prepare_questions,
    report_markdown,
    resume,
    submit_answer,
)
from interview_practice.listening import LiveAnswer, react, sentence_for
from interview_practice.privacy import mask_personal_data
from interview_practice.prompting import InterviewContext

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
Shared = Annotated[Services, Depends(services)]


def new_session(body: NewInterview, *, developer: bool) -> InterviewSession:
    """A session with the evaluated defaults, or a developer's choices where those are allowed."""
    choices = body.developer if developer else None
    context = InterviewContext(
        track=body.track,
        difficulty=body.difficulty,
        persona=body.persona,
        answer_length=body.answer_length,
        num_questions=body.num_questions,
        job_ad=body.job_ad,
        cv=body.cv,
        job_title=body.job_title,
    )
    session = create_session(
        context,
        variant=choices.variant if choices else config.DEFAULT_VARIANT,
        model_id=choices.model_id if choices else config.DEFAULT_MODEL,
        settings=choices.settings.model_dump(exclude_none=True)
        if choices
        else dict(config.INTERVIEW_SETTINGS),
    )
    with_app_features(session)
    return session


def with_app_features(session: InterviewSession) -> None:
    """What practice uses on top of the evaluated prompt."""
    session.review_points = True
    session.use_calculator = session.model_id in config.CALCULATOR_MODELS
    session.check_facts = True
    session.cache_conversation = config.CACHE_CONVERSATION


def turn_view(turn: TurnResult) -> dict:
    return {
        "role": "interviewer",
        "text": turn.reply,
        "kind": turn.kind if turn.screening.allowed else "not_sent",
        "assessment": turn.assessment.model_dump() if turn.assessment else None,
        "fact_checks": [
            {name: value for name, value in asdict(check).items() if name != "cost_usd"}
            for check in turn.fact_checks
        ],
        "cost_usd": turn.cost_usd,
        "fallback_from": turn.fallback_from,
    }


def interview_view(interview: Interview) -> dict:
    """What the browser may know. The plan, the key points and the secret code stay here."""
    session = interview.session
    return {
        "id": interview.id,
        "status": session.status,
        "can_resume": can_resume(session),
        "current": session.current,
        # Shown before the start; during the interview they come one at a time.
        "questions": [] if interview.transcript else [item.question for item in session.questions],
        "total": len(session.questions),
        "transcript": interview.transcript,
        "report": interview.current_report,
        "spend_usd": session.spend_usd,
        "track": config.TRACKS[session.context.track],
        "persona": session.context.persona,
        "share": interview.share,
    }


def _keep(interview: Interview, shared: Services) -> None:
    """Save a shared interview after every turn; a missing database never costs the turn."""
    if not interview.share:
        return
    session = interview.session
    content = {
        "track": session.context.track,
        "difficulty": session.context.difficulty,
        "model_id": session.model_id,
        "transcript": interview.transcript,
    }
    try:
        shared.kept.save(interview.id, content)
    except psycopg.Error as error:
        logger.warning("The interview was not kept: %s", type(error).__name__)


@router.post("/interviews")
def prepare(body: NewInterview, shared: Shared):
    """Write the question set. The candidate can read it before the interview starts."""

    def work(progress) -> dict:
        session = new_session(body, developer=shared.developer)
        interview = Interview(session, share=body.share)
        use_guard = body.developer.use_guard if shared.developer and body.developer else True
        with tracing.trace("setup", session_id=interview.id, share_text=body.share):
            notes = prepare_questions(
                session, shared.backend, shared.memory, use_guard=use_guard, progress=progress
            )
        shared.interviews.add(interview)
        return {**interview_view(interview), "notes": notes}

    return stream(work)


@router.post("/interviews/{interview_id}/open")
def open_(interview_id: str, shared: Shared):
    """Start on the prepared questions."""
    interview = shared.interviews.get(interview_id)

    def work(progress) -> dict:
        progress("opening")
        with tracing.trace("opening", session_id=interview.id, share_text=interview.share):
            greeting = open_interview(interview.session, shared.backend, shared.memory)
        interview.transcript.append({"role": "interviewer", "text": greeting, "kind": "opening"})
        _keep(interview, shared)
        return interview_view(interview)

    return stream(lambda progress: interview.run_once("open", 0, lambda: work(progress)))


@router.get("/interviews/{interview_id}")
def read(interview_id: str, shared: Shared) -> dict:
    return interview_view(shared.interviews.get(interview_id))


@router.post("/interviews/{interview_id}/answers")
def answer(interview_id: str, body: NewAnswer, shared: Shared):
    interview = shared.interviews.get(interview_id)

    def turn(progress) -> dict:
        with tracing.trace("answer", session_id=interview.id, share_text=interview.share):
            result = submit_answer(interview.session, body.text, shared.backend, progress=progress)
        interview.transcript += [
            {"role": "candidate", "text": body.text, "kind": result.kind},
            turn_view(result),
        ]
        _keep(interview, shared)
        return interview_view(interview)

    return stream(
        lambda progress: interview.run_once(body.request_id, body.version, lambda: turn(progress))
    )


def _listen(live: LiveAnswer, audio: bytes, finished: bool, question: str, shared) -> dict:
    """What was heard, and whether the interviewer cuts in."""
    # One check at a time. The last one waits, because its text is the answer.
    if not live.lock.acquire(blocking=finished):
        return {"text": None, "action": "wait", "say": None}
    try:
        live.hear(audio, finished=finished)
        action = "wait" if finished else react(live, question, shared.backend)
        text = mask_personal_data(live.text)
    except voice.VoiceError as error:
        raise HTTPException(422, str(error)) from error
    finally:
        live.lock.release()
    return {"text": text, "action": action, "say": sentence_for(action, question)}


@router.post("/interviews/{interview_id}/listen")
async def listen(
    interview_id: str, answer_id: str, finished: bool, request: Request, shared: Shared
) -> dict:
    """The recording of an answer so far, sent every few seconds of a call."""
    interview = shared.interviews.get(interview_id)
    session = interview.session
    if session.status != "asking":
        raise ConflictError(config.ENDED_MESSAGE)
    question = session.questions[session.current].question
    live = interview.live_answer(answer_id)
    audio = await recording(request)
    return await run_in_threadpool(_listen, live, audio, finished, question, shared)


@router.post("/interviews/{interview_id}/end")
def end(interview_id: str, shared: Shared) -> dict:
    interview = shared.interviews.get(interview_id)

    def work() -> dict:
        end_early(interview.session)
        return interview_view(interview)

    return interview.run_alone(work)


@router.post("/interviews/{interview_id}/resume")
def go_back(interview_id: str, shared: Shared) -> dict:
    interview = shared.interviews.get(interview_id)

    def work() -> dict:
        if not can_resume(interview.session):
            raise ConflictError(config.ENDED_MESSAGE)
        resume(interview.session)
        return interview_view(interview)

    return interview.run_alone(work)


@router.post("/interviews/{interview_id}/report")
def report(interview_id: str, shared: Shared):
    interview = shared.interviews.get(interview_id)
    session = interview.session
    if session.status != "finished" or not session.assessments:
        raise HTTPException(409, "Finish the interview with at least one scored answer first.")

    def work(progress) -> dict:
        progress("writing_report")
        with tracing.trace("report", session_id=interview.id, share_text=interview.share):
            written = final_report(session, shared.backend)
        interview.report = {
            **written.model_dump(),
            "answers": len(session.assessments),
            "markdown": report_markdown(written, session),
            "questions": [
                {"question": session.questions[index].question, **item.model_dump()}
                for index, item in enumerate(session.assessments)
            ],
        }
        return interview_view(interview)

    # One report per number of scored answers, so two clicks pay for one.
    request_id = f"report-{len(session.assessments)}"
    version = len(interview.transcript)
    return stream(lambda progress: interview.run_once(request_id, version, lambda: work(progress)))


@router.delete("/interviews/{interview_id}", status_code=204)
def forget(interview_id: str, shared: Shared) -> None:
    shared.interviews.remove(interview_id)
