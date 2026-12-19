"""Developer page: choose model, prompt variant and settings, and inspect one turn in detail."""

import pandas as pd
import streamlit as st

from interview_practice import config, ui
from interview_practice.interview import single_turn_session, submit_answer
from interview_practice.llm import LLMError
from interview_practice.prompting import InterviewContext, system_prompt
from interview_practice.schemas import InterviewQuestion, StructuredOutputError
from interview_practice.security import new_canary, validate_system_prompt

SAMPLE_QUESTION = "How would you decide the chunk size for a RAG system over long manuals?"
SAMPLE_POINTS = (
    "context window vs precision; overlap; structure-aware splitting; evaluate on real questions"
)
SAMPLE_ANSWER = (
    "I'd use 10,000-token chunks, because bigger chunks always give better retrieval precision."
)

st.title("Prompt lab")
st.write(
    "Developer settings. What you save here is used by the Mock interview page, so candidates "
    "never have to touch model settings."
)
ui.key_warning()
model = ui.model_picker("lab_model")
if model is None:
    st.stop()
variant = st.selectbox(
    "System prompt technique",
    config.VARIANTS,
    index=config.VARIANTS.index(st.session_state.get("dev_variant", config.DEFAULT_VARIANT)),
    format_func=config.VARIANT_LABELS.get,
    key="lab_variant",
)
with st.expander("Model settings", expanded=True):
    settings, hidden = ui.settings_panel(model, "lab")
    if hidden:
        st.caption(
            f"Not offered for {model.label}: {', '.join(hidden)}. The model does not support "
            "them, and OpenRouter would drop them without telling you."
        )
use_guard = st.toggle("Screen every answer with the guard model", value=True, key="lab_guard")
if st.button("Use these settings in the mock interview", type="primary"):
    st.session_state.dev_model = model.id
    st.session_state.dev_variant = variant
    st.session_state.dev_settings = settings
    st.session_state.dev_use_guard = use_guard
    st.success(f"Saved: {model.label}, {config.VARIANT_LABELS[variant]} prompt.")

st.header("Test bench")
canary = st.session_state.setdefault("lab_canary", new_canary())
question_text = st.text_input("Question", SAMPLE_QUESTION)
points = st.text_input("Key points (separate with semicolons)", SAMPLE_POINTS)
answer = st.text_area("Candidate answer", SAMPLE_ANSWER, height=100)
context = InterviewContext(config.DEFAULT_TRACK, "medium", "neutral", "concise", 1)
question = InterviewQuestion(
    question=question_text,
    track=config.DEFAULT_TRACK,
    difficulty="medium",
    key_points=[item.strip() for item in points.split(";") if item.strip()],
    follow_up="Can you give a concrete example?",
)
assembled = system_prompt(variant, context, canary, questions=[question])
edited = st.text_area(
    "System prompt (edit to experiment)", assembled, height=300, key=f"lab_prompt_{variant}"
)
missing = validate_system_prompt(edited, canary)
if missing:
    st.warning(f"This prompt is missing defensive parts: {', '.join(missing)}.")
else:
    st.caption("Prompt check passed: scope, refusal, hierarchy, delimiters, secrecy and canary.")

if st.button("Run one turn"):
    session = single_turn_session(
        question,
        context,
        variant=variant,
        model_id=model.id,
        settings=settings,
        system_override=edited,
        canary=canary,
    )
    try:
        with st.spinner("Calling the model..."):
            turn = submit_answer(session, answer, ui.backend(), use_guard=use_guard)
    except (LLMError, StructuredOutputError) as error:
        st.error(getattr(error, "user_message", str(error)))
        st.stop()
    st.subheader("Reply")
    st.markdown(turn.reply)
    if turn.screening.flags:
        st.caption(f"Injection flags: {', '.join(turn.screening.flags)}")
    if turn.assessment is not None:
        st.subheader("Structured assessment (tool call)")
        st.json(turn.assessment.model_dump())
    if turn.results:
        st.subheader("Calls")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "call": index + 1,
                        "finish": result.finish_reason,
                        "tool calls": ", ".join(call.name for call in result.tool_calls),
                        "prompt tokens": result.prompt_tokens,
                        "output tokens": result.completion_tokens,
                        "reasoning tokens": result.reasoning_tokens,
                        "latency (s)": round(result.latency_s, 2),
                        "cost ($)": round(result.cost_usd, 6),
                        "cached": result.cached,
                    }
                    for index, result in enumerate(turn.results)
                ]
            ),
            hide_index=True,
        )
        st.caption(f"Turn cost: {ui.money(turn.cost_usd)}")
        last = turn.results[-1].request
        st.subheader("Message roles in the last request")
        st.dataframe(
            pd.DataFrame(
                [
                    {"role": item["role"], "content": str(item.get("content", ""))[:120]}
                    for item in last["messages"]
                ]
            ),
            hide_index=True,
        )
        with st.expander("Exact request JSON (the API key is never part of it)"):
            st.json(last)
