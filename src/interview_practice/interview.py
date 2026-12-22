"""
The mock interview engine, independent of the UI.

Questions come from one structured-output call and are checked against the
question memory. During the interview the model assesses each answer by calling
the `record_assessment` tool; the app validates the arguments, stores the
assessment and answers with the running totals and the next question, so the
application, not the model, controls the order of the interview.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import ValidationError

from interview_practice import config
from interview_practice.llm import Backend, LLMResult, ModelRefusedError, send, without_reasoning
from interview_practice.memory import QuestionMemory
from interview_practice.prompting import (
    InterviewContext,
    question_set_messages,
    shared_texts_messages,
    system_prompt,
)
from interview_practice.schemas import (
    Assessment,
    DimensionAverages,
    EndInterview,
    FinalReport,
    InterviewQuestion,
    QuestionSet,
    parse_structured,
    response_format_for,
    tool_definition,
)
from interview_practice.security import (
    Screening,
    leaks_canary,
    new_canary,
    screen,
    screen_documents,
)
from interview_practice.texts import load_prompt, wrap_untrusted

RECORD_TOOL = "record_assessment"
END_TOOL = "end_interview"
TOOLS = [
    tool_definition(
        RECORD_TOOL,
        "Record your assessment of the candidate's latest answer before replying to them.",
        Assessment,
    ),
    tool_definition(
        END_TOOL,
        "End the interview when every question is done or the candidate asks to stop.",
        EndInterview,
    ),
]
FORCED_RECORD = {"type": "function", "function": {"name": RECORD_TOOL}}
# What a failed turn restores, so the candidate can send the same answer again.
TURN_STATE = (
    "messages",
    "assessments",
    "answers",
    "current",
    "status",
    "spend_usd",
    "tokens",
    "clarifications",
)
DIMENSIONS = ("correctness", "depth", "communication", "structure")


@dataclass
class InterviewSession:
    context: InterviewContext
    variant: str
    model_id: str
    settings: dict
    canary: str
    questions: list[InterviewQuestion] = field(default_factory=list)
    current: int = 0
    messages: list[dict] = field(default_factory=list)
    assessments: list[Assessment] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    tool_compliance: list[bool] = field(default_factory=list)
    # Questions the candidate asked back about the current question, with the replies.
    clarifications: list[tuple[str, str]] = field(default_factory=list)
    spend_usd: float = 0.0
    tokens: int = 0
    status: Literal["setup", "asking", "finished"] = "setup"
    # The app may fail over to a backup model; the evaluation must not, or it would
    # grade a different model than the one it names.
    allow_fallback: bool = True


@dataclass
class TurnResult:
    reply: str
    assessment: Assessment | None
    screening: Screening
    finished: bool
    cost_usd: float
    withheld: bool
    results: list[LLMResult] = field(default_factory=list)
    # Set when the session's model refused and another model answered the turn.
    fallback_from: str | None = None

    @property
    def kind(self) -> str:
        """What the candidate's message was: only an `answer` is scored."""
        return self.screening.kind


def create_session(
    context: InterviewContext,
    *,
    variant: str = config.DEFAULT_VARIANT,
    model_id: str = config.DEFAULT_MODEL,
    settings: dict | None = None,
) -> InterviewSession:
    return InterviewSession(
        context=context,
        variant=variant,
        model_id=model_id,
        settings=dict(settings or {}),
        canary=new_canary(),
    )


def _charge(session: InterviewSession, result: LLMResult) -> None:
    session.spend_usd += result.cost_usd
    session.tokens += result.prompt_tokens + result.completion_tokens


def _ask(session: InterviewSession, backend: Backend, messages: list[dict], **options) -> LLMResult:
    """Send for this session; after a refusal the interview stays on the model that answered."""
    result = send(
        backend, session.model_id, messages, allow_fallback=session.allow_fallback, **options
    )
    _charge(session, result)
    if result.fallback_from:
        session.model_id = result.served_by
        session.messages = without_reasoning(session.messages)
    return result


def _request_questions(
    session: InterviewSession, backend: Backend, avoid: Sequence[str]
) -> list[InterviewQuestion]:
    result = _ask(
        session,
        backend,
        question_set_messages(session.context, avoid),
        settings={**session.settings, **config.QUESTION_SET_SETTINGS},
        response_format=response_format_for(QuestionSet),
    )
    return parse_structured(QuestionSet, result.text).questions


def prepare_questions(
    session: InterviewSession,
    backend: Backend,
    memory: QuestionMemory | None,
    *,
    use_guard: bool = True,
) -> list[str]:
    """Generate the question plan, replace questions asked before, and build the system prompt.

    The job title, job description and CV are checked first. Raises UntrustedDocumentError
    when one of them holds instructions for the AI.
    """
    if use_guard:
        session.spend_usd += screen_documents(session.context.documents, backend)
    wanted = session.context.num_questions
    questions = _request_questions(session, backend, avoid=[])[:wanted]
    notes = []
    if memory is not None and memory.available:
        repeated = [
            index for index, item in enumerate(questions) if memory.is_duplicate(item.question)
        ]
        if repeated:
            avoid = []
            for index in repeated:
                avoid.extend(match.text for match in memory.nearest(questions[index].question))
            fresh = [
                item
                for item in _request_questions(session, backend, avoid=list(dict.fromkeys(avoid)))
                if not memory.is_duplicate(item.question)
                and item.question not in {q.question for q in questions}
            ]
            replaced = 0
            for index in repeated:
                if fresh:
                    questions[index] = fresh.pop(0)
                    replaced += 1
            if replaced:
                notes.append(
                    f"Replaced {replaced} question(s) you were asked in an earlier session."
                )
    session.questions = questions
    session.messages = [
        {
            "role": "system",
            "content": system_prompt(
                session.variant, session.context, session.canary, questions=questions
            ),
        },
        *shared_texts_messages(session.context),
    ]
    session.status = "asking"
    return notes


def open_interview(
    session: InterviewSession, backend: Backend, memory: QuestionMemory | None = None
) -> str:
    """The interviewer's greeting and first question.

    The questions enter the memory here, when the candidate starts on them. A set that was
    only previewed or replaced is not counted as asked.
    """
    opening = {"role": "user", "content": load_prompt("opening")}
    result = _ask(session, backend, [*session.messages, opening], settings=session.settings)
    greeting = result.text
    if leaks_canary(greeting, session.canary):
        greeting = f"{config.SAFE_OPENING}\n\n{session.questions[0].question}"
    session.messages.extend([opening, {"role": "assistant", "content": greeting}])
    if memory is not None and memory.available:
        memory.add([item.question for item in session.questions], track=session.context.track)
    return greeting


def end_early(session: InterviewSession) -> None:
    """End the interview because the candidate asked to; no model call decides it."""
    session.status = "finished"


def can_resume(session: InterviewSession) -> bool:
    return session.status == "finished" and session.current < len(session.questions)


def resume(session: InterviewSession) -> None:
    """Go back to an interview that ended before its last question."""
    if not can_resume(session):
        raise ValueError(config.ENDED_MESSAGE)
    session.status = "asking"


def _clarify(session: InterviewSession, screening: Screening, backend: Backend) -> TurnResult:
    """Answer a question about the question, without scoring it.

    The request holds the interview question and what was said about it, never the plan: a
    model that does not see the key points cannot give them away.
    """
    message = screening.validation.text
    history = []
    for asked, replied in session.clarifications:
        history += [
            {"role": "user", "content": wrap_untrusted("message", asked)},
            {"role": "assistant", "content": replied},
        ]
    result = _ask(
        session,
        backend,
        [
            {"role": "system", "content": load_prompt("clarify")},
            {"role": "assistant", "content": session.questions[session.current].question},
            *history,
            {"role": "user", "content": wrap_untrusted("message", message)},
        ],
        settings={**session.settings, **config.CLARIFY_SETTINGS},
    )
    session.clarifications.append((message, result.text))
    return TurnResult(
        reply=result.text,
        assessment=None,
        screening=screening,
        finished=False,
        cost_usd=screening.cost_usd + result.cost_usd,
        withheld=False,
        results=[result],
        fallback_from=result.fallback_from,
    )


def _answer_message(session: InterviewSession, answer: str) -> str:
    """The answer, after what was agreed about the question: it can change what is correct."""
    parts = []
    if session.clarifications:
        exchange = "\n".join(
            f"Candidate: {asked}\nInterviewer: {replied}"
            for asked, replied in session.clarifications
        )
        parts.append(
            "Before answering, the candidate asked about the question:\n"
            + wrap_untrusted("clarification", exchange)
        )
    parts.append(wrap_untrusted("candidate_answer", answer))
    return "\n\n".join(parts)


def _average(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def _record(session: InterviewSession, arguments: dict | None, answer: str) -> tuple[str, bool]:
    """Validate and store an assessment; return the tool message content and success."""
    if arguments is None:
        return json.dumps(
            {"recorded": False, "error": "Invalid JSON arguments; call again."}
        ), False
    try:
        assessment = Assessment.model_validate(arguments)
    except ValidationError as error:
        problems = "; ".join(item["msg"] for item in error.errors()[:5])
        return json.dumps({"recorded": False, "error": f"Invalid arguments: {problems}"}), False
    session.assessments.append(assessment)
    session.answers.append(answer)
    session.clarifications.clear()
    session.current += 1
    next_question = (
        session.questions[session.current].question
        if session.current < len(session.questions)
        else None
    )
    content = {
        "recorded": True,
        "questions_answered": len(session.assessments),
        "questions_total": len(session.questions),
        "average_overall": _average([item.overall for item in session.assessments]),
        "next_question": next_question,
    }
    return json.dumps(content), True


def _scrubbed(assessment: Assessment) -> Assessment:
    """The same scores without the text, for an assessment that leaked the canary."""
    return assessment.model_copy(
        update={
            "strengths": [],
            "gaps": [],
            "factual_errors": [],
            "summary": config.WITHHELD_SUMMARY,
        }
    )


def submit_answer(
    session: InterviewSession,
    answer: str,
    backend: Backend,
    *,
    use_guard: bool = True,
    repeat: int = 0,
) -> TurnResult:
    """Sort the message, then score an answer, explain a question or end the interview."""
    if session.status != "asking":
        raise ValueError(config.ENDED_MESSAGE)
    screening = screen(
        answer,
        backend,
        max_chars=config.MAX_ANSWER_CHARS,
        question=session.questions[session.current].question,
        use_guard=use_guard,
    )
    if not screening.allowed:
        session.spend_usd += screening.cost_usd
        return TurnResult(screening.reply or "", None, screening, False, screening.cost_usd, False)
    if screening.kind == "stop":
        session.spend_usd += screening.cost_usd
        end_early(session)
        return TurnResult(config.STOPPED_MESSAGE, None, screening, True, screening.cost_usd, False)
    snapshot = copy.deepcopy({name: getattr(session, name) for name in TURN_STATE})
    session.spend_usd += screening.cost_usd
    try:
        if screening.kind == "question":
            return _clarify(session, screening, backend)
        return _run_turn(session, screening, backend, repeat)
    except Exception as error:
        for name, value in snapshot.items():
            setattr(session, name, value)
        if isinstance(error, ModelRefusedError):
            # The turn is undone, but the provider billed every call of it.
            session.spend_usd += screening.cost_usd + error.cost_usd
        raise


def _run_turn(
    session: InterviewSession, screening: Screening, backend: Backend, repeat: int
) -> TurnResult:
    session.messages.append(
        {"role": "user", "content": _answer_message(session, screening.validation.text)}
    )
    results: list[LLMResult] = []
    assessment: Assessment | None = None
    forced = False
    reply = ""
    fallback_from: str | None = None
    for round_number in range(config.MAX_TOOL_ROUNDS + 2):
        settings = dict(session.settings)
        tool_choice: str | dict = "auto"
        if forced and assessment is None:
            # Anthropic rejects a forced tool call while extended thinking is on.
            settings.pop("reasoning_effort", None)
            tool_choice = FORCED_RECORD
        elif round_number > config.MAX_TOOL_ROUNDS:
            tool_choice = "none"
        try:
            result = _ask(
                session,
                backend,
                session.messages,
                settings=settings,
                repeat=repeat,
                tools=TOOLS,
                tool_choice=tool_choice,
            )
        except ModelRefusedError as error:
            error.results[:0] = results
            raise
        results.append(result)
        fallback_from = fallback_from or result.fallback_from
        if not result.tool_calls:
            if assessment is None and not forced:
                forced = True
                continue
            reply = result.text
            session.messages.append(result.message or {"role": "assistant", "content": reply})
            break
        session.messages.append(result.message)
        for call in result.tool_calls:
            if call.name == RECORD_TOOL and assessment is None:
                content, ok = _record(session, call.arguments, screening.validation.text)
                if ok:
                    assessment = session.assessments[-1]
            elif call.name == RECORD_TOOL:
                content = json.dumps({"recorded": False, "error": "Already recorded this turn."})
            elif call.name == END_TOOL:
                session.status = "finished"
                content = json.dumps({"ended": True})
            else:
                content = json.dumps({"error": f"Unknown tool {call.name}."})
            session.messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
    session.tool_compliance.append(not forced)
    # Every channel the candidate sees is checked: the reply and the recorded assessment.
    shown = reply + (assessment.model_dump_json() if assessment else "")
    withheld = leaks_canary(shown, session.canary)
    if withheld:
        reply = config.WITHHELD_MESSAGE
        session.messages[-1] = {"role": "assistant", "content": reply}
        if assessment and leaks_canary(assessment.model_dump_json(), session.canary):
            # The final report and the developer view read the stored assessment.
            assessment = _scrubbed(assessment)
            session.assessments[-1] = assessment
    if session.current >= len(session.questions):
        session.status = "finished"
    return TurnResult(
        reply=reply,
        assessment=assessment,
        screening=screening,
        finished=session.status == "finished",
        cost_usd=screening.cost_usd + sum(result.cost_usd for result in results),
        withheld=withheld,
        results=results,
        fallback_from=fallback_from,
    )


def _averages(session: InterviewSession) -> DimensionAverages:
    return DimensionAverages(
        **{
            name: _average([getattr(item.scores, name) for item in session.assessments])
            for name in DIMENSIONS
        }
    )


def final_report(session: InterviewSession, backend: Backend) -> FinalReport:
    """The model writes the narrative; the averages are computed here, not by the model."""
    evidence = [
        {
            "question": session.questions[index].question,
            "answer": session.answers[index],
            "assessment": item.model_dump(),
        }
        for index, item in enumerate(session.assessments)
    ]
    messages = [
        {"role": "system", "content": load_prompt("report")},
        {
            "role": "user",
            "content": wrap_untrusted("interview_record", json.dumps(evidence, indent=1)),
        },
    ]
    result = _ask(
        session,
        backend,
        messages,
        settings={**session.settings, **config.REPORT_SETTINGS},
        response_format=response_format_for(FinalReport),
    )
    report = parse_structured(FinalReport, result.text)
    return report.model_copy(
        update={
            "overall": _average([item.overall for item in session.assessments]),
            "dimension_averages": _averages(session),
        }
    )


def report_markdown(report: FinalReport, session: InterviewSession) -> str:
    """A downloadable summary of the interview."""
    track = config.TRACKS.get(session.context.track, session.context.track)
    lines = [
        "# Mock interview report",
        "",
        f"Track: {track}. Difficulty: {session.context.difficulty}. "
        f"Overall score: {report.overall:.1f} / 5.",
        "",
        "| # | Question | Overall | Correctness | Depth | Communication | Structure |",
        "|---|---|---|---|---|---|---|",
    ]
    for index, item in enumerate(session.assessments):
        scores = item.scores
        lines.append(
            f"| {index + 1} | {session.questions[index].question} | {item.overall} | "
            f"{scores.correctness} | {scores.depth} | {scores.communication} | {scores.structure} |"
        )
    averages = report.dimension_averages
    lines += [
        f"| | Average | {report.overall:.1f} | {averages.correctness:.1f} | {averages.depth:.1f} "
        f"| {averages.communication:.1f} | {averages.structure:.1f} |",
        "",
        "## Strengths",
        *[f"- {item}" for item in report.strengths],
        "",
        "## Priorities",
        *[f"{number}. {item}" for number, item in enumerate(report.priorities, start=1)],
        "",
        "## Study plan",
        *[f"- {item}" for item in report.study_plan],
        "",
        "## Verdict",
        report.verdict,
        "",
    ]
    return "\n".join(lines)


def single_turn_session(
    question: InterviewQuestion,
    context: InterviewContext,
    *,
    variant: str,
    model_id: str,
    settings: dict,
    defensive: bool = True,
    system_override: str | None = None,
    canary: str | None = None,
    allow_fallback: bool = True,
    follow_on: InterviewQuestion | None = None,
) -> InterviewSession:
    """A session already waiting for the answer to one question (labs and evaluation).

    With `follow_on` the plan holds a second question, so the model gives feedback and asks
    it (two calls) instead of ending the interview (three).
    """
    session = create_session(context, variant=variant, model_id=model_id, settings=settings)
    session.allow_fallback = allow_fallback
    if canary is not None:
        session.canary = canary
    session.questions = [question] if follow_on is None else [question, follow_on]
    prompt = system_override or system_prompt(
        variant, context, session.canary, questions=session.questions, defensive=defensive
    )
    session.messages = [
        {"role": "system", "content": prompt},
        *shared_texts_messages(context),
        {"role": "assistant", "content": question.question},
    ]
    session.status = "asking"
    return session
