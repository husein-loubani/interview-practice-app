"""
The job-ad preparation plan, built as a LangChain chain, and interviewer guidelines.

The chain is `prompt | model call | parser`: the prompt template wraps the job ad and
CV in delimiters, the model step asks for a strict JSON schema, and the parser returns
a validated InterviewPlan.
"""

from __future__ import annotations

from string import Template
from typing import Literal

from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda

from interview_practice import config
from interview_practice.llm import Backend, send
from interview_practice.schemas import (
    InterviewPlan,
    InterviewRubric,
    parse_structured,
    response_format_for,
)
from interview_practice.texts import load_prompt, wrap_untrusted


def _delimited(inputs: dict) -> dict:
    """Wrap the untrusted fields before they reach the template."""
    cv = inputs.get("cv", "").strip()
    return {
        "job_ad_block": wrap_untrusted("job_description", inputs["job_ad"].strip()),
        "cv_block": "\n\nCandidate CV:\n" + wrap_untrusted("cv", cv) if cv else "",
    }


def prep_prompt() -> Runnable:
    template = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("prep_plan")),
            ("human", "Job description:\n{job_ad_block}{cv_block}"),
        ]
    )
    return RunnableLambda(_delimited) | template


def build_prep_chain(model_id: str, backend: Backend) -> Runnable:
    """Prompt, model call and validation as one chain.

    The model step goes through the app's own backend, so this page has the same privacy
    routing, refusal fallback and spend record as every other one.
    """

    def ask(prompt: ChatPromptValue) -> str:
        messages = [
            {"role": "system" if message.type == "system" else "user", "content": message.content}
            for message in prompt.to_messages()
        ]
        return send(
            backend,
            model_id,
            messages,
            config.REPORT_SETTINGS,
            response_format=response_format_for(InterviewPlan),
        ).text

    return (
        prep_prompt()
        | RunnableLambda(ask)
        | RunnableLambda(lambda text: parse_structured(InterviewPlan, text))
    )


def make_prep_plan(job_ad: str, cv: str, chain: Runnable) -> InterviewPlan:
    if not job_ad.strip():
        raise ValueError("Paste a job description first.")
    return chain.invoke({"job_ad": job_ad, "cv": cv})


def make_guidelines(
    round_type: Literal["technical", "behavioral"], track: str, backend: Backend
) -> InterviewRubric:
    """Structured interviewer guidelines for one round, through the plain backend."""
    request = Template(load_prompt("rubric")).substitute(
        round_type=round_type, track=config.TRACKS.get(track, track)
    )
    result = send(
        backend,
        config.DEFAULT_MODEL,
        [{"role": "user", "content": request}],
        config.REPORT_SETTINGS,
        response_format=response_format_for(InterviewRubric),
    )
    return parse_structured(InterviewRubric, result.text)
