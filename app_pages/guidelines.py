"""Practice page: structured interviewer guidelines for a round."""

import streamlit as st

from interview_practice import config, ui
from interview_practice.llm import LLMError
from interview_practice.prep import make_guidelines
from interview_practice.schemas import StructuredOutputError

st.title("Interviewer guidelines")
st.write(
    "See how an interviewer would score you: the criteria for a technical or behavioral round, "
    "with what a 1, a 3 and a 5 look like."
)
ui.key_warning()
round_type = st.radio(
    "Round", ["technical", "behavioral"], horizontal=True, format_func=str.capitalize
)
track = st.selectbox("Focus", list(config.TRACKS), format_func=config.TRACKS.get)
if st.button("Write the guidelines", type="primary", disabled=not ui.backend().has_openrouter_key):
    try:
        with st.spinner("Writing guidelines..."):
            st.session_state.rubric = ui.Kept(
                make_guidelines(round_type, track, ui.backend()), (round_type, track)
            )
    except (LLMError, StructuredOutputError) as error:
        st.error(getattr(error, "user_message", str(error)))
kept = st.session_state.get("rubric")
if kept is not None:
    rubric = kept.result
    if kept.stale((round_type, track)):
        st.caption(ui.STALE_NOTE)
    for criterion in rubric.criteria:
        with st.container(border=True):
            st.markdown(f"**{criterion.name}**: {criterion.what_good_looks_like}")
            st.table(
                [
                    {"Level": anchor.level, "Looks like": anchor.description}
                    for anchor in sorted(criterion.anchors, key=lambda item: item.level)
                ]
            )
    st.markdown("**Red flags**")
    st.markdown("\n".join(f"- {item}" for item in rubric.red_flags))
