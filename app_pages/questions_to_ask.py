"""Practice page: questions to ask the interviewer, each with what its answer tells you."""

import streamlit as st

from interview_practice import config, ui
from interview_practice.coach import questions_to_ask
from interview_practice.llm import LLMError
from interview_practice.schemas import StructuredOutputError

st.title("Questions to ask the interviewer")
st.write(
    "Name the company and the role. You get questions for the end of the interview, each with "
    "what the answer tells you."
)
ui.key_warning()
# A reading column: the questions are sentences, so the line length stays comfortable.
main, _ = st.columns([7, 3])
with main:
    company_column, role_column = st.columns(2)
    company = company_column.text_input(
        "Company",
        placeholder="Enter company",
        max_chars=config.MAX_SHORT_FIELD_CHARS,
        key="ask_company",
    )
    role = role_column.text_input(
        "Role", config.DEFAULT_JOB_TITLE, max_chars=config.MAX_SHORT_FIELD_CHARS, key="ask_role"
    )
    with st.expander("Add the job description (optional)"):
        job_ad = st.text_area(
            "Job description",
            height=160,
            max_chars=config.MAX_JOB_AD_CHARS,
            help="The questions then refer to what the job description says about the team.",
            key="ask_job_ad",
        )
    ready = bool(company.strip() and role.strip())
    suggest = st.button(
        "Suggest questions",
        type="primary",
        key="suggest_questions",
        disabled=not ui.backend().has_openrouter_key or not ready,
    )
    if ui.backend().has_openrouter_key and not ready:
        st.caption("Enter a company and a role to enable the button.")
    if suggest:
        try:
            with st.spinner("Thinking about what to ask..."):
                st.session_state.ask = ui.Kept(
                    questions_to_ask(company, role, ui.backend(), job_ad=job_ad),
                    (company, role, job_ad),
                )
        except (LLMError, StructuredOutputError, ValueError) as error:
            st.error(getattr(error, "user_message", str(error)))
    kept = st.session_state.get("ask")
    if kept is not None:
        result = kept.result
        if kept.stale((company, role, job_ad)):
            st.caption(ui.STALE_NOTE)
        st.markdown(
            ui.steps_html([(item.question, item.why) for item in result.questions], cards=True),
            unsafe_allow_html=True,
        )
        st.caption(
            "The app knows only the company name you typed, so check each question against what "
            "you learn about the company before the interview."
        )
        st.download_button(
            "Download the questions",
            "\n".join(
                f"{number}. {item.question}\n   {item.why}"
                for number, item in enumerate(result.questions, start=1)
            ),
            file_name="questions_to_ask.txt",
            mime="text/plain",
        )
