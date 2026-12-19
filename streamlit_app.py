"""Entry point: `streamlit run streamlit_app.py`."""

import streamlit as st

from interview_practice import ui

st.set_page_config(
    page_title="AI Engineer Interview Practice",
    page_icon=":material/record_voice_over:",
    layout="wide",
)

pages = {
    "Practice": [
        st.Page(
            "app_pages/mock_interview.py",
            title="Mock interview",
            icon=":material/record_voice_over:",
            default=True,
        ),
        st.Page("app_pages/answer_coach.py", title="STAR answer coach", icon=":material/stars:"),
        st.Page(
            "app_pages/pitch_polisher.py",
            title="Self-introduction polisher",
            icon=":material/campaign:",
        ),
        st.Page("app_pages/prep_plan.py", title="Job description analyzer", icon=":material/work:"),
        st.Page(
            "app_pages/questions_to_ask.py",
            title="Questions to ask the interviewer",
            icon=":material/contact_support:",
        ),
        st.Page("app_pages/guidelines.py", title="Interviewer guidelines", icon=":material/rule:"),
    ],
    "Developer": [
        st.Page("app_pages/prompt_lab.py", title="Prompt lab", icon=":material/tune:"),
        st.Page("app_pages/security_lab.py", title="Security lab", icon=":material/shield:"),
        st.Page("app_pages/evaluation.py", title="Evaluation", icon=":material/monitoring:"),
        st.Page(
            "app_pages/calibration.py", title="Judge calibration", icon=":material/fact_check:"
        ),
    ],
}
ui.apply_styles()
st.navigation(pages).run()
