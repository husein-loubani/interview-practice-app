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
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import ValidationError

from interview_practice import config
from interview_practice.calculator import CALCULATE_TOOL, CALCULATOR, CalculatorError, calculate
from interview_practice.factcheck import FactCheck, check_corrections
from interview_practice.keypoints import review_points
from interview_practice.llm import (
    Backend,
    BilledError,
    LLMResult,
    ModelRefusedError,
    NoReplyError,
    send,
    without_reasoning,
)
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
    "tokens",
    "clarifications",
    "fact_checks",
)
# What a turn is doing, for a page that shows progress.
Progress = Callable[[str], None]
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
    # All three are off in the evaluated setup, which keeps its requests comparable over time.
    review_points: bool = False
    use_calculator: bool = False
    check_facts: bool = False
    # The date the lookup is told. None means the real one; the evaluation fixes it.
    today: date | None = None
    # Mark the conversation as a reusable prefix, next to the system prompt.
    cache_conversation: bool = False
    # Per scored answer, what the lookup said about each correction.
    fact_checks: list[list[FactCheck]] = field(default_factory=list)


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
    fact_checks: list[FactCheck] = field(default_factory=list)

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
    try:
        result = send(
            backend, session.model_id, messages, allow_fallback=session.allow_fallback, **options
        )
    except BilledError as error:
        session.spend_usd += error.cost_usd
        raise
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
    progress: Progress = lambda stage: None,
) -> list[str]:
    """Generate the question plan, replace questions asked before, and build the system prompt.

    The job title, job description and CV are checked first. Raises UntrustedDocumentError
    when one of them holds instructions for the AI.
    """
    if use_guard:
        progress("checking_documents")
        session.spend_usd += screen_documents(session.context.documents, backend)
    progress("writing_questions")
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
    if session.review_points:
        progress("reviewing_points")
        questions, cost = review_points(questions, session.context.difficulty, backend)
        session.spend_usd += cost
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
    result = _ask(
        session,
        backend,
        [*session.messages, opening],
        settings=session.settings,
        cache_conversation=session.cache_conversation,
    )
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
            "Before answering, the candidate asked about the question, and the app replied for "
            "you. The exchange is real and part of this interview:\n"
            + wrap_untrusted("clarification", exchange)
        )
    parts.append(wrap_untrusted("candidate_answer", answer))
    return "\n\n".join(parts)


def _average(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def _rejected(error: str) -> str:
    return json.dumps({"recorded": False, "error": error})


def _look_up(
    assessment: Assessment, known: dict[str, FactCheck], backend: Backend, today: date | None
) -> list[FactCheck]:
    """The check of every correction, searching only for those not looked up this turn."""
    new = [text for text in dict.fromkeys(assessment.factual_errors) if text not in known]
    known.update(zip(new, check_corrections(new, backend, today=today), strict=True))
    return [known[text] for text in assessment.factual_errors]


def _refuted_note(checks: Sequence[FactCheck]) -> str:
    """Sends the assessment back with the pages that contradict it."""
    refuted = [
        {"correction": check.correction, "source": check.url, "quote": check.quote}
        for check in checks
        if check.verdict == "refuted"
    ]
    return json.dumps(
        {
            "recorded": False,
            "error": "Published sources contradict these corrections, so the candidate was right. "
            "Assess the answer again without them and call record_assessment once more.",
            "contradicted": refuted,
        }
    )


def _store(
    session: InterviewSession, assessment: Assessment, answer: str, checks: Sequence[FactCheck]
) -> str:
    """Keep the assessment, move to the next question and tell the model where it stands."""
    session.assessments.append(assessment)
    session.answers.append(answer)
    session.fact_checks.append(list(checks))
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
    if checks:
        content["corrections_checked"] = [
            {"correction": check.correction, "verdict": check.verdict, "source": check.url}
            for check in checks
        ]
        content["note"] = (
            "State a supported correction plainly. Say of an unsure one that you could not "
            "confirm it and the candidate should look it up. Do not write out the links; the "
            "app shows them next to your feedback."
        )
    return json.dumps(content)


class _Recorder:
    """The `record_assessment` tool for one turn: validate, look up, store."""

    def __init__(self, session: InterviewSession, answer: str, backend: Backend) -> None:
        self.session = session
        self.answer = answer
        self.backend = backend
        self.checks: list[FactCheck] = []
        self.assessment: Assessment | None = None
        self._known: dict[str, FactCheck] = {}
        self._sent_back = False

    @property
    def cost_usd(self) -> float:
        return sum(check.cost_usd for check in self._known.values())

    def __call__(self, arguments: dict | None, progress: Progress) -> str:
        if self.assessment is not None:
            return _rejected("Already recorded this turn.")
        if arguments is None:
            return _rejected("Invalid JSON arguments; call again.")
        try:
            assessment = Assessment.model_validate(arguments)
        except ValidationError as error:
            problems = "; ".join(item["msg"] for item in error.errors()[:5])
            return _rejected(f"Invalid arguments: {problems}")
        if self.session.check_facts and assessment.factual_errors:
            progress("checking_facts")
            spent = self.cost_usd
            self.checks = _look_up(assessment, self._known, self.backend, self.session.today)
            self.session.spend_usd += self.cost_usd - spent
            refuted = {check.correction for check in self.checks if check.verdict == "refuted"}
            if refuted and not self._sent_back:
                self._sent_back = True
                return _refuted_note(self.checks)
            # A correction the model insists on although a source contradicts it is dropped.
            assessment.factual_errors = [
                text for text in assessment.factual_errors if text not in refuted
            ]
            self.checks = [check for check in self.checks if check.correction not in refuted]
        else:
            self.checks = []
        self.assessment = assessment
        return _store(self.session, assessment, self.answer, self.checks)


def _calculated(arguments: dict | None) -> str:
    try:
        return json.dumps({"result": calculate(str((arguments or {}).get("expression", "")))})
    except CalculatorError as error:
        return json.dumps({"error": str(error)})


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
    progress: Progress = lambda stage: None,
) -> TurnResult:
    """Sort the message, then score an answer, explain a question or end the interview."""
    if session.status != "asking":
        raise ValueError(config.ENDED_MESSAGE)
    progress("reading")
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
            progress("writing")
            return _clarify(session, screening, backend)
        return _run_turn(session, screening, backend, repeat, progress)
    except Exception:
        # The turn is undone, but what it cost stays on the bill.
        for name, value in snapshot.items():
            setattr(session, name, value)
        raise


def _run_turn(
    session: InterviewSession,
    screening: Screening,
    backend: Backend,
    repeat: int,
    progress: Progress,
) -> TurnResult:
    session.messages.append(
        {"role": "user", "content": _answer_message(session, screening.validation.text)}
    )
    results: list[LLMResult] = []
    record = _Recorder(session, screening.validation.text, backend)
    tools = [*TOOLS, CALCULATOR] if session.use_calculator else TOOLS
    max_rounds = config.MAX_TOOL_ROUNDS + (
        config.CALCULATOR_ROUNDS if session.use_calculator else 0
    )
    forced = False
    reply = ""
    fallback_from: str | None = None
    for round_number in range(max_rounds + 2):
        settings = dict(session.settings)
        tool_choice: str | dict = "auto"
        out_of_calculations = session.use_calculator and round_number >= config.CALCULATOR_ROUNDS
        if record.assessment is None and (forced or out_of_calculations):
            # Anthropic rejects a forced tool call while extended thinking is on.
            settings.pop("reasoning_effort", None)
            tool_choice = FORCED_RECORD
        elif round_number > max_rounds:
            tool_choice = "none"
        progress("assessing" if record.assessment is None else "writing")
        try:
            result = _ask(
                session,
                backend,
                session.messages,
                settings=settings,
                repeat=repeat,
                cache_conversation=session.cache_conversation,
                tools=tools,
                tool_choice=tool_choice,
            )
        except ModelRefusedError as error:
            error.results[:0] = results
            raise
        results.append(result)
        fallback_from = fallback_from or result.fallback_from
        if not result.tool_calls:
            if record.assessment is None and not forced:
                forced = True
                continue
            reply = result.text
            session.messages.append(result.message or {"role": "assistant", "content": reply})
            break
        session.messages.append(result.message)
        for call in result.tool_calls:
            if call.name == RECORD_TOOL:
                content = record(call.arguments, progress)
            elif call.name == CALCULATE_TOOL and session.use_calculator:
                content = _calculated(call.arguments)
            elif call.name == END_TOOL:
                session.status = "finished"
                content = json.dumps({"ended": True})
            else:
                content = json.dumps({"error": f"Unknown tool {call.name}."})
            session.messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
    assessment = record.assessment
    if assessment is None and not reply:
        # Rolled back like any failed call, so the candidate can send the answer again.
        raise NoReplyError(results)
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
            session.fact_checks[-1] = record.checks = []
    if session.current >= len(session.questions):
        session.status = "finished"
    return TurnResult(
        reply=reply,
        assessment=assessment,
        screening=screening,
        finished=session.status == "finished",
        cost_usd=screening.cost_usd + record.cost_usd + sum(result.cost_usd for result in results),
        withheld=withheld,
        results=results,
        fallback_from=fallback_from,
        fact_checks=record.checks,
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
    level = config.LEVEL_LABELS[session.context.difficulty]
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
            "content": f"The questions were asked at this level: {level}.\n\n"
            + wrap_untrusted("interview_record", json.dumps(evidence, indent=1)),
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
    technique: str | None = None,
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
        variant,
        context,
        session.canary,
        questions=session.questions,
        defensive=defensive,
        technique=technique,
    )
    session.messages = [
        {"role": "system", "content": prompt},
        *shared_texts_messages(context),
        {"role": "assistant", "content": question.question},
    ]
    session.status = "asking"
    return session
