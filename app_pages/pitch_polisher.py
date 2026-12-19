"""Practice page: polish a 30-second self-introduction for the target role."""

import streamlit as st

from interview_practice import config, ui
from interview_practice.coach import polish_pitch
from interview_practice.llm import LLMError
from interview_practice.schemas import StructuredOutputError

st.title("Self-introduction polisher")
st.write(
    "Paste your 30-second elevator pitch. You get a version that leads with evidence, "
    "what to emphasize, and what to cut."
)
ui.key_warning()
role = st.text_input("Target role", config.DEFAULT_JOB_TITLE)
pitch = st.text_area(
    "Your elevator pitch", height=120, placeholder="Hi, I'm a data scientist who..."
)
if st.button(
    "Polish my pitch",
    type="primary",
    disabled=not ui.backend().has_openrouter_key or not pitch.strip(),
):
    try:
        with st.spinner("Polishing..."):
            st.session_state.pitch = ui.Kept(polish_pitch(pitch, role, ui.backend()), (pitch, role))
    except (LLMError, StructuredOutputError, ValueError) as error:
        st.error(getattr(error, "user_message", str(error)))
kept = st.session_state.get("pitch")
if kept is not None:
    result, (submitted, _) = kept.result, kept.inputs
    if kept.stale((pitch, role)):
        st.caption(ui.STALE_NOTE)
    original, polished = st.columns(2, gap="large")
    with original, st.container(border=True):
        st.markdown(":material/description: **Original**")
        st.markdown(submitted)
    with polished, st.container(border=True):
        st.markdown(":material/auto_awesome: **Polished**")
        st.markdown(result.polished)
    keep, cut = st.columns(2, gap="large")
    with keep, st.container(border=True):
        st.markdown(":material/target: **What to emphasize**")
        st.markdown("\n".join(f"- {item}" for item in result.emphasize))
    with cut, st.container(border=True):
        st.markdown(":material/cancel: **Cut these**")
        st.markdown("\n".join(f"- ~~{item}~~" for item in result.cut))
    st.caption(result.why)
