"""
The job-ad preparation plan, built as a LangChain chain, and interviewer guidelines.

The chain is `prompt | ChatOpenAI(...).with_structured_output(InterviewPlan)`:
the prompt template wraps the job ad and CV in delimiters, the model points at
OpenRouter, and the structured-output wrapper returns a validated InterviewPlan.
"""

from __future__ import annotations

from string import Template
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI

from interview_practice import config
from interview_practice.llm import Backend, ModelRefusedError, send
from interview_practice.schemas import (
    InterviewPlan,
    InterviewRubric,
    parse_structured,
    response_format_for,
)
from interview_practice.security import wrap_untrusted
from interview_practice.texts import load_prompt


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


def prep_model(model_id: str, api_key: str) -> ChatOpenAI:
    return ChatOpenAI(
        model=model_id,
        base_url=config.OPENROUTER_BASE_URL,
        api_key=api_key,
        max_tokens=config.REPORT_SETTINGS["max_tokens"],
        reasoning_effort=config.REPORT_SETTINGS["reasoning_effort"],
        extra_body={"provider": dict(config.PROVIDER_PREFERENCES)},
        timeout=config.REQUEST_TIMEOUT_S,
    )


def with_refusal_fallback(primary: Runnable, backup: Runnable | None) -> Runnable:
    """Run `backup` when `primary` was refused.

    A safety-classifier refusal carries no JSON, so LangChain's structured-output parser
    either raises or returns nothing. Both count as a failed first attempt.
    """

    def require_plan(plan: InterviewPlan | None) -> InterviewPlan:
        if plan is None:
            raise ModelRefusedError("", [])
        return plan

    checked = primary | RunnableLambda(require_plan)
    return checked.with_fallbacks([backup]) if backup is not None else checked


def build_prep_chain(model_id: str, api_key: str) -> Runnable:
    def structured(chosen: str) -> Runnable:
        return prep_model(chosen, api_key).with_structured_output(
            InterviewPlan, method="json_schema", strict=True
        )

    backup = config.REFUSAL_FALLBACKS.get(model_id)
    return prep_prompt() | with_refusal_fallback(
        structured(model_id), structured(backup) if backup else None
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
