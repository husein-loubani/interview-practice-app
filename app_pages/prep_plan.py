"""Practice page: the job description analyzer, built on a LangChain chain."""

import os

import streamlit as st

from interview_practice import config, ui
from interview_practice.prep import build_prep_chain, make_prep_plan

EMPTY_SECTIONS = (
    (":material/psychology:", "Key skills", "The skills the job asks for, as short labels."),
    (":material/forum:", "Likely interview topics", "What the interviews will probably cover."),
    (":material/menu_book:", "Study plan", "Numbered steps, in the order to do them."),
)

st.title("Job description analyzer")
st.write(
    "Paste a job description to get the key skills, the likely interview topics and a study plan."
)
ui.key_warning()
has_key = ui.backend().has_openrouter_key
source, results = st.columns([5, 6], gap="large")
with source, st.container(border=True):
    st.markdown(":material/description: **Job description**")
    job_ad = st.text_area(
        "Paste the job description below",
        height=340,
        max_chars=config.MAX_JOB_AD_CHARS,
        placeholder="Job title, about the role, responsibilities, requirements...",
        key="analyzer_job_ad",
    )
    cv = st.text_area(
        "Your background (optional)",
        height=100,
        max_chars=config.MAX_CV_CHARS,
        help="Skills your background does not show yet move to the top of the study plan.",
        key="analyzer_cv",
    )
    analyze = st.button(
        "Analyze the job",
        type="primary",
        key="analyze_job",
        disabled=not has_key or not job_ad.strip(),
    )
    if has_key and not job_ad.strip():
        st.caption("Paste a job description to enable the button.")
if analyze:
    try:
        with st.spinner("Reading the job description..."):
            chain = build_prep_chain(config.DEFAULT_MODEL, os.environ[config.OPENROUTER_KEY_ENV])
            st.session_state.prep_plan = ui.Kept(make_prep_plan(job_ad, cv, chain), (job_ad, cv))
    except Exception as error:  # LangChain wraps provider errors in its own types.
        detail = getattr(error, "user_message", str(error))[:200]
        st.error(f"The analysis did not finish ({detail}). Check your connection and try again.")
kept = st.session_state.get("prep_plan")
plan = kept.result if kept is not None else None
with results:
    if kept is not None and kept.stale((job_ad, cv)):
        st.caption(ui.STALE_NOTE)
    if plan is None:
        for icon, title, hint in EMPTY_SECTIONS:
            with st.container(border=True):
                st.markdown(f"{icon} **{title}**")
                st.caption(hint)
    else:
        with st.container(border=True):
            st.markdown(":material/psychology: **Key skills**")
            st.markdown(ui.chips_html(plan.key_skills), unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(":material/forum: **Likely interview topics**")
            st.markdown("\n".join(f"- {item}" for item in plan.interview_topics))
        with st.container(border=True):
            st.markdown(":material/menu_book: **Study plan**")
            st.markdown(
                ui.steps_html([(step.title, step.detail) for step in plan.study_plan]),
                unsafe_allow_html=True,
            )
if plan is not None:
    st.subheader("The role in one paragraph")
    st.write(plan.role_summary)
    with st.expander("Likely questions by interview round"):
        for item in plan.rounds:
            st.markdown(f"**{item.name}**")
            st.markdown("\n".join(f"- {question}" for question in item.likely_questions))
    download, onward = st.columns([1, 2], vertical_alignment="center")
    download.download_button(
        "Download as JSON",
        plan.model_dump_json(indent=2),
        file_name="job_analysis.json",
        mime="application/json",
    )
    onward.page_link(
        "app_pages/questions_to_ask.py",
        label="Next: questions to ask the interviewer",
        icon=":material/arrow_forward:",
    )
