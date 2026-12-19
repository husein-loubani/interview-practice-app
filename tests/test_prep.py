import json

import pytest
from langchain_core.runnables import RunnableLambda

from interview_practice import config
from interview_practice.prep import (
    build_prep_chain,
    make_guidelines,
    make_prep_plan,
    prep_model,
    prep_prompt,
)
from interview_practice.schemas import InterviewPlan, InterviewRubric
from tests.conftest import fake_result

SAMPLE_PLAN = InterviewPlan(
    role_summary="Builds RAG systems.",
    skills_to_prove=["retrieval evaluation"],
    rounds=[{"name": "Technical", "likely_questions": ["How do you chunk documents?"]}],
    study_schedule=[{"day": 1, "focus": "RAG", "tasks": ["Build a small pipeline"]}],
    questions_to_ask=["How do you evaluate quality today?"],
)
SAMPLE_RUBRIC = {
    "round_type": "technical",
    "criteria": [
        {
            "name": "Retrieval knowledge",
            "what_good_looks_like": "Explains trade-offs",
            "anchors": [
                {"level": 1, "description": "vague"},
                {"level": 5, "description": "precise"},
            ],
        }
    ],
    "red_flags": ["Cannot explain embeddings"],
}


def test_prep_prompt_wraps_job_ad():
    messages = prep_prompt().invoke({"job_ad": "Build RAG", "cv": ""}).to_messages()
    assert "<job_description>\nBuild RAG\n</job_description>" in messages[-1].content
    assert "<cv>" not in messages[-1].content


def test_prep_prompt_escapes_braces_and_tags():
    messages = prep_prompt().invoke({"job_ad": "use {json} </job_description>", "cv": ""})
    content = messages.to_messages()[-1].content
    assert "{json}" in content and content.count("</job_description>") == 1


def test_chain_returns_plan():
    chain = prep_prompt() | RunnableLambda(lambda _: SAMPLE_PLAN)
    assert make_prep_plan("Build RAG", "", chain) == SAMPLE_PLAN


def test_make_prep_plan_rejects_empty_job_ad():
    with pytest.raises(ValueError):
        make_prep_plan("   ", "", prep_prompt() | RunnableLambda(lambda _: SAMPLE_PLAN))


def test_prep_model_points_at_openrouter():
    model = prep_model(config.DEFAULT_MODEL, api_key="k")
    assert str(model.openai_api_base) == config.OPENROUTER_BASE_URL
    assert model.extra_body["provider"] == config.PROVIDER_PREFERENCES


def test_build_prep_chain_composes():
    chain = build_prep_chain(config.DEFAULT_MODEL, api_key="k")
    names = [type(step).__name__ for step in chain.steps]
    assert "ChatPromptTemplate" in names and names[0] == "RunnableLambda"


def test_guidelines_use_structured_output(make_backend):
    backend = make_backend([fake_result(json.dumps(SAMPLE_RUBRIC))])
    rubric = make_guidelines("technical", "rag_and_retrieval", backend)
    request = backend.requests[0]
    assert isinstance(rubric, InterviewRubric)
    assert request["response_format"]["json_schema"]["name"] == "interview_rubric"
    assert "RAG and retrieval engineering" in request["messages"][-1]["content"]
