"""Practice page: a preparation plan from a job description, built by a LangChain chain."""

import os

import streamlit as st

from interview_practice import config, ui
from interview_practice.prep import build_prep_chain, make_prep_plan

st.title("Prep plan")
st.write(
    "Paste a job description and get the skills to prove, the likely interview rounds and "
    "questions, a one-week study schedule and questions to ask the interviewers."
)
ui.key_warning()
job_ad = st.text_area("Job description", height=220, max_chars=config.MAX_JOB_AD_CHARS)
cv = st.text_area("Your background (optional)", height=100, max_chars=config.MAX_CV_CHARS)
has_key = ui.backend().has_openrouter_key
if has_key and not job_ad.strip():
    st.caption("Paste a job description to enable the button.")
if st.button("Build my plan", type="primary", disabled=not has_key or not job_ad.strip()):
    try:
        with st.spinner("Reading the job description..."):
            chain = build_prep_chain(config.DEFAULT_MODEL, os.environ[config.OPENROUTER_KEY_ENV])
            st.session_state.prep_plan = make_prep_plan(job_ad, cv, chain)
    except Exception as error:  # LangChain wraps provider errors in its own types.
        st.error(
            f"Couldn't build the plan ({str(error)[:200]}). Check your connection and try again."
        )
plan = st.session_state.get("prep_plan")
if plan is not None:
    st.subheader("The role")
    st.write(plan.role_summary)
    skills, rounds, schedule, ask = st.tabs(
        ["Skills to prove", "Likely rounds", "Study schedule", "Questions to ask"]
    )
    with skills:
        st.markdown("\n".join(f"- {item}" for item in plan.skills_to_prove))
    with rounds:
        for item in plan.rounds:
            st.markdown(f"**{item.name}**")
            st.markdown("\n".join(f"- {question}" for question in item.likely_questions))
    with schedule:
        for block in plan.study_schedule:
            st.markdown(f"**Day {block.day}: {block.focus}**")
            st.markdown("\n".join(f"- {task}" for task in block.tasks))
    with ask:
        st.markdown("\n".join(f"- {item}" for item in plan.questions_to_ask))
    st.download_button(
        "Download as JSON",
        plan.model_dump_json(indent=2),
        file_name="prep_plan.json",
        mime="application/json",
    )
