"""Developer page: the evaluation results written by the notebook."""

import pandas as pd
import streamlit as st

from interview_practice import config

st.title("Evaluation")
st.write("Results from `notebooks/prompt_evaluation.ipynb`. Rerun the notebook to refresh them.")
tables = sorted(config.PROCESSED_DIR.glob("*.csv"))
figures = sorted(config.FIGURES_DIR.rglob("*.png"))
if not tables and not figures:
    st.info("No results yet. Run the evaluation notebook to create them.")
for path in tables:
    with st.expander(path.stem.replace("_", " ").capitalize()):
        st.dataframe(pd.read_csv(path), hide_index=True)
for path in figures:
    st.image(str(path), caption=path.stem.replace("_", " ").capitalize())
