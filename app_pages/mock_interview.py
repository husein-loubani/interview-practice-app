"""Practice page: a mock interview with scored feedback and a final report."""

import streamlit as st

from interview_practice import config, ui
from interview_practice.interview import (
    create_session,
    end_early,
    final_report,
    open_interview,
    prepare_questions,
    report_markdown,
    submit_answer,
)
from interview_practice.llm import LLMError
from interview_practice.prompting import InterviewContext
from interview_practice.schemas import StructuredOutputError
from interview_practice.security import validate_text

INTERVIEWER_FALLBACK = ":material/badge:"
CANDIDATE_AVATAR = ":material/person:"


def score_line(assessment) -> str:
    scores = assessment.scores
    return (
        f"{ui.score_badge(assessment.overall)}<span class='score-detail'>correctness "
        f"{scores.correctness} · depth {scores.depth} · communication {scores.communication} · "
        f"structure {scores.structure}</span>"
    )


def reset() -> None:
    for name in ("interview", "interview_draft", "chat", "notes", "report", "ended_early"):
        st.session_state.pop(name, None)


def end_now(session) -> None:
    end_early(session)
    st.session_state.ended_early = True


def setup_inputs() -> InterviewContext:
    """The left panel: what to practice. Returns the context the widgets describe."""
    st.markdown(":material/edit: **Your interview**")
    job_title = st.text_input(
        "Job title", config.DEFAULT_JOB_TITLE, max_chars=config.MAX_SHORT_FIELD_CHARS
    )
    difficulty = st.selectbox(
        "Seniority level",
        config.DIFFICULTIES,
        index=1,
        format_func=config.LEVEL_LABELS.get,
        help="Sets how hard the questions are.",
    )
    track = st.selectbox(
        "Round to practice",
        list(config.TRACKS),
        index=list(config.TRACKS).index(config.DEFAULT_TRACK),
        format_func=config.TRACKS.get,
    )
    persona = st.radio(
        "Interviewer style",
        config.PERSONAS,
        index=1,
        horizontal=True,
        format_func=str.capitalize,
        help="Friendly encourages, neutral stays even, strict presses on every vague claim.",
    )
    length = st.radio(
        "Feedback length", config.ANSWER_LENGTHS, horizontal=True, format_func=str.capitalize
    )
    low, high = config.QUESTION_COUNT_RANGE
    count = st.slider("Number of questions", low, high, config.DEFAULT_QUESTIONS)
    with st.expander("Tailor it to a job (optional)"):
        job_ad = st.text_area("Job description", height=160, max_chars=config.MAX_JOB_AD_CHARS)
        cv = st.text_area(
            "Your background or CV summary", height=120, max_chars=config.MAX_CV_CHARS
        )
    title = validate_text(job_title, max_chars=config.MAX_SHORT_FIELD_CHARS).text
    return InterviewContext(
        track=track,
        difficulty=difficulty,
        persona=persona,
        answer_length=length,
        num_questions=count,
        job_ad=validate_text(job_ad, max_chars=config.MAX_JOB_AD_CHARS).text if job_ad else "",
        cv=validate_text(cv, max_chars=config.MAX_CV_CHARS).text if cv else "",
        job_title=title or config.DEFAULT_JOB_TITLE,
    )


def generate_draft(context: InterviewContext) -> None:
    """Write the question set and keep it as a draft the candidate can read before starting."""
    variant, model_id, settings, _ = ui.developer_choices()
    session = create_session(context, variant=variant, model_id=model_id, settings=settings)
    try:
        with st.spinner("Writing your questions (about 15 seconds)..."):
            notes = prepare_questions(session, ui.backend(), ui.memory())
    except (LLMError, StructuredOutputError) as error:
        st.error(getattr(error, "user_message", str(error)))
        return
    st.session_state.interview_draft = {"session": session, "notes": notes}


def start_from_draft(draft: dict) -> bool:
    """Open the interview on the previewed questions; True when the greeting arrived."""
    session = draft["session"]
    try:
        with st.spinner("Your interviewer is joining..."):
            greeting = open_interview(session, ui.backend(), ui.memory())
    except (LLMError, StructuredOutputError) as error:
        st.error(getattr(error, "user_message", str(error)))
        return False
    st.session_state.interview = session
    st.session_state.chat = [{"role": "assistant", "content": greeting}]
    st.session_state.notes = draft["notes"]
    st.session_state.pop("interview_draft", None)
    return True


def question_preview(draft: dict | None, current: InterviewContext) -> tuple[bool, bool]:
    """The right panel: every planned question, numbered. Returns (start, regenerate) clicks."""
    st.markdown(":material/forum: **Interview questions**")
    if draft is None:
        st.caption(
            "Generate the questions to read them here before you start. In the interview you "
            "answer them one at a time."
        )
        return False, False
    session = draft["session"]
    context = session.context
    changed = context != current
    st.caption(
        f"{context.job_title} · {config.LEVEL_LABELS[context.difficulty]} · "
        f"{config.TRACKS.get(context.track, context.track)}"
    )
    for note in draft["notes"]:
        st.info(note)
    st.markdown(
        ui.steps_html([(item.question, "") for item in session.questions], plain=True),
        unsafe_allow_html=True,
    )
    if changed:
        st.warning(
            "You changed the settings after these questions were written. Generate a new set "
            "to use the new settings."
        )
    start_column, again_column = st.columns([3, 2])
    start = start_column.button(
        "Start the interview",
        type="primary",
        key="start_interview",
        width="stretch",
        disabled=changed,
    )
    again = again_column.button("Generate a new set", key="regenerate_questions", width="stretch")
    return start, again


def setup_view() -> bool:
    """Inputs on the left, the question list on the right; True once the interview has begun."""
    st.write(
        "Pick a round and a level. The interviewer asks one question at a time, scores each "
        "answer, and tells you what to fix."
    )
    inputs, preview = st.columns([4, 5], gap="large")
    with inputs, st.container(border=True):
        context = setup_inputs()
        generate = st.button(
            "Generate questions",
            type="primary",
            key="generate_questions",
            disabled=st.session_state.get("interview_draft") is not None,
            help="Already generated: start the interview or generate a new set on the right."
            if st.session_state.get("interview_draft") is not None
            else None,
        )
    if generate:
        generate_draft(context)
    with preview, st.container(border=True):
        start, again = question_preview(st.session_state.get("interview_draft"), context)
    if again:
        generate_draft(context)
        st.rerun()
    if start and start_from_draft(st.session_state.interview_draft):
        return True
    if generate and st.session_state.get("interview_draft") is not None:
        st.rerun()
    return False


def scoreboard(session) -> None:
    st.markdown("#### Your progress")
    answered, total = len(session.assessments), len(session.questions)
    st.progress(answered / total if total else 0.0, text=f"{answered} of {total} answered")
    if session.assessments:
        average = sum(item.overall for item in session.assessments) / answered
        st.metric("Average so far", f"{average:.1f} / 5")
        st.markdown(
            ui.score_rows_html([item.overall for item in session.assessments]),
            unsafe_allow_html=True,
        )
    ui.cost_caption(session.spend_usd, session.tokens)
    model = ui.backend().catalog.get(session.model_id)
    st.caption(f"Model: {model.label if model else session.model_id}")
    if session.status == "asking" and session.assessments:
        st.button(
            "End the interview",
            key="end_interview",
            on_click=end_now,
            args=(session,),
            help="Stop here and get a report on the answers you gave.",
        )
    st.button("Start a new interview", key="new_interview", on_click=reset)


def interviewer_card(session, avatar) -> None:
    context = session.context
    with st.container(border=True):
        picture, text = st.columns([1, 6], vertical_alignment="center")
        if isinstance(avatar, bytes):
            picture.image(avatar, width=72)
        else:
            picture.markdown(f"## {avatar}")
        text.markdown(
            f"**Your interviewer** · {context.persona} style  \n"
            f"{config.TRACKS.get(context.track, context.track)} · {context.difficulty} · "
            f"{len(session.questions)} questions"
        )


def render_message(message: dict, avatar) -> None:
    is_candidate = message["role"] == "user"
    with st.chat_message(message["role"], avatar=CANDIDATE_AVATAR if is_candidate else avatar):
        if message.get("score"):
            st.markdown(message["score"], unsafe_allow_html=True)
        st.markdown(message["content"])
        if message.get("details"):
            with st.expander("Strengths, gaps and errors"):
                st.markdown(message["details"])


def handle_answer(session, answer: str, avatar) -> bool:
    """Show the answer at once, then the interviewer's reply; True when the turn went through."""
    message = {"role": "user", "content": answer}
    render_message(message, avatar)
    with st.chat_message("assistant", avatar=avatar), st.spinner("Reading your answer..."):
        try:
            turn = submit_answer(session, answer, ui.backend(), use_guard=ui.developer_choices()[3])
        except (LLMError, StructuredOutputError) as error:
            st.error(getattr(error, "user_message", str(error)))
            return False
    if turn.fallback_from:
        st.session_state.setdefault("notes", []).append(
            ui.fallback_notice(turn.fallback_from, session.model_id)
        )
    entry = {"role": "assistant", "content": turn.reply}
    if turn.assessment is not None and not turn.withheld:
        item = turn.assessment
        entry["score"] = score_line(item)
        details = [f"- Strength: {text}" for text in item.strengths]
        details += [f"- Gap: {text}" for text in item.gaps]
        details += [f"- Factual error: {text}" for text in item.factual_errors]
        entry["details"] = "\n".join(details)
    st.session_state.chat.extend([message, entry])
    return True


def interview_view(session) -> None:
    avatar = ui.portrait(session.context.persona, session.context.track) or INTERVIEWER_FALLBACK
    answer = st.chat_input(
        "Type your answer", key="answer_input", disabled=session.status == "finished"
    )
    chat_column, side = st.columns([3, 1])
    with side:
        scoreboard(session)
    with chat_column:
        interviewer_card(session, avatar)
        for note in st.session_state.get("notes", []):
            st.info(note)
        for message in st.session_state.chat:
            render_message(message, avatar)
        if answer and handle_answer(session, answer, avatar):
            st.rerun()
        if session.status == "finished":
            report_section(session)


def report_section(session) -> None:
    if not session.assessments:
        st.info(
            "The interview ended before any answer was scored, so there is no report. "
            "Start a new interview to try again."
        )
        return
    if st.session_state.get("ended_early"):
        st.success("You ended the interview. Your report covers the answers you gave.")
    else:
        st.success("That was the last question. Your report is one click away.")
    if st.button("Write my final report", type="primary", key="final_report"):
        try:
            with st.spinner("Writing the report..."):
                st.session_state.report = final_report(session, ui.backend())
        except (LLMError, StructuredOutputError) as error:
            st.error(getattr(error, "user_message", str(error)))
    report = st.session_state.get("report")
    if report is not None:
        markdown = report_markdown(report, session)
        st.markdown(markdown)
        st.download_button(
            "Download the report",
            markdown,
            file_name="interview_report.md",
            mime="text/markdown",
        )


st.title("Mock interview")

ui.key_warning()
if st.session_state.get("interview") is None:
    setup_area = st.empty()
    with setup_area.container():
        started = setup_view()
    if started:
        setup_area.empty()
if st.session_state.get("interview") is not None:
    interview_view(st.session_state.interview)
