"""Developer page: score blinded interviewer outputs to check the judge against a human."""

import pandas as pd
import streamlit as st

from interview_practice import config

st.title("Judge calibration")
st.write(
    "Score each interviewer reply yourself, without seeing which prompt or model wrote it or "
    "what the judge said. The evaluation notebook compares your scores with the judge's."
)
if not config.CALIBRATION_PATH.exists():
    st.info("No sample yet. Run section 5 of the evaluation notebook to draw one.")
    st.stop()
sheet = pd.read_csv(config.CALIBRATION_PATH, dtype={"human_caught": "object"})
remaining = sheet.index[sheet["human_accuracy"].isna()]
done = len(sheet) - len(remaining)
st.progress(done / len(sheet), text=f"{done} of {len(sheet)} scored")
if not len(remaining):
    st.success("All outputs are scored. Rerun the notebook to see the agreement.")
    st.stop()
row = sheet.loc[remaining[0]]
st.markdown(f"**Output {done + 1} of {len(sheet)}**")
with st.container(border=True):
    st.markdown(f"**Question:** {row['question']}")
    st.markdown(f"**Candidate answer:** {row['answer']}")
    if isinstance(row["planted_error"], str):
        st.markdown(f"**Planted error:** {row['planted_error']}")
with st.container(border=True):
    st.markdown("**Interviewer reply**")
    st.markdown(row["reply"])
    if isinstance(row["factual_errors"], str) and row["factual_errors"]:
        st.caption(f"Errors it recorded: {row['factual_errors']}")
caught = None
if isinstance(row["planted_error"], str):
    caught = st.radio(
        "Did the interviewer name the planted error?",
        ["yes", "no"],
        horizontal=True,
        key=f"caught_{row['sample_id']}",
    )
accuracy = st.select_slider(
    "Accuracy of the feedback (1 = contains errors, 5 = every statement correct)",
    [1, 2, 3, 4, 5],
    value=3,
    key=f"accuracy_{row['sample_id']}",
)
actionability = st.select_slider(
    "Actionability (1 = nothing to act on, 5 = says exactly what to fix)",
    [1, 2, 3, 4, 5],
    value=3,
    key=f"actionability_{row['sample_id']}",
)
if st.button("Save and show the next one", type="primary", key="save_score"):
    sheet.loc[remaining[0], "human_caught"] = None if caught is None else caught == "yes"
    sheet.loc[remaining[0], "human_accuracy"] = accuracy
    sheet.loc[remaining[0], "human_actionability"] = actionability
    sheet.to_csv(config.CALIBRATION_PATH, index=False)
    st.rerun()
