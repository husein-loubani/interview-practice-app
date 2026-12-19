"""Practice page: STAR critique of a behavioral answer, with a tighter rewrite."""

import streamlit as st

from interview_practice import ui
from interview_practice.coach import star_critique
from interview_practice.llm import LLMError
from interview_practice.schemas import StructuredOutputError

BEAT_ICONS = {
    "situation": ":material/groups:",
    "task": ":material/flag:",
    "action": ":material/bolt:",
    "result": ":material/trending_up:",
}
SAMPLE_QUESTION = "Tell me about a time you disagreed with a teammate."

st.title("STAR answer coach")
st.write(
    "Paste a draft answer to a behavioral question. You get a score for each STAR beat "
    "(Situation, Task, Action, Result), what to improve, and a tighter version."
)
ui.key_warning()
draft, critique_column = st.columns(2, gap="large")
with draft:
    question = st.text_input("Question", SAMPLE_QUESTION)
    answer = st.text_area(
        "Your draft answer", height=280, placeholder="When I worked on..., my teammate wanted to..."
    )
    run = st.button(
        "Critique my answer",
        type="primary",
        disabled=not ui.backend().has_openrouter_key or not answer.strip(),
    )
if run:
    try:
        with st.spinner("Reading your answer..."):
            st.session_state.star = ui.Kept(
                star_critique(question, answer, ui.backend()), (question, answer)
            )
    except (LLMError, StructuredOutputError, ValueError) as error:
        st.error(getattr(error, "user_message", str(error)))
kept = st.session_state.get("star")
with critique_column:
    if kept is None:
        st.caption("Your critique appears here.")
    else:
        critique = kept.result
        if kept.stale((question, answer)):
            st.caption(ui.STALE_NOTE)
        st.markdown(f"**Overall** {ui.score_badge(critique.overall)}", unsafe_allow_html=True)
        for beat in critique.beats:
            with st.container(border=True):
                # Name and score share the top line; the notes get the full width below.
                label, score = st.columns([4, 1], vertical_alignment="center")
                label.markdown(f"{BEAT_ICONS[beat.beat]} **{beat.beat.capitalize()}**")
                score.markdown(ui.score_badge(beat.score), unsafe_allow_html=True)
                st.markdown(
                    "\n".join(
                        [f"- {item}" for item in beat.went_well]
                        + [f"- To improve: {item}" for item in beat.improve]
                    )
                )
        if critique.missing:
            st.markdown("**An interviewer would still ask about:** " + "; ".join(critique.missing))
        st.markdown("**Tighter version**")
        st.info(critique.rewrite)
