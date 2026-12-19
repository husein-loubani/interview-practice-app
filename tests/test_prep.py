import json

import pytest
from langchain_core.runnables import RunnableLambda

from interview_practice import config, prep
from interview_practice.llm import ModelRefusedError
from interview_practice.prep import (
    build_prep_chain,
    make_guidelines,
    make_prep_plan,
    prep_model,
    prep_prompt,
    with_refusal_fallback,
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


def test_guidelines_fall_back_after_a_refusal(make_backend, monkeypatch):
    monkeypatch.setattr(config, "DEFAULT_MODEL", "anthropic/claude-sonnet-5.5")
    refused = fake_result(finish_reason=config.REFUSAL_FINISH_REASON)
    backend = make_backend([refused, fake_result(json.dumps(SAMPLE_RUBRIC))])
    assert isinstance(make_guidelines("technical", "rag_and_retrieval", backend), InterviewRubric)
    assert backend.requests[-1]["model"] == "openai/gpt-6-luna"


def raising(_):
    raise RuntimeError("refused")


@pytest.mark.parametrize("primary", [RunnableLambda(lambda _: None), RunnableLambda(raising)])
def test_refused_plan_comes_from_the_backup_chain(primary):
    # A refusal reaches LangChain as an empty parse or as an exception, depending on the version.
    chain = with_refusal_fallback(primary, RunnableLambda(lambda _: SAMPLE_PLAN))
    assert chain.invoke({}) == SAMPLE_PLAN


def test_answered_plan_never_touches_the_backup_chain():
    chain = with_refusal_fallback(RunnableLambda(lambda _: SAMPLE_PLAN), RunnableLambda(raising))
    assert chain.invoke({}) == SAMPLE_PLAN


def test_plan_refused_without_a_backup_is_a_readable_error():
    chain = with_refusal_fallback(RunnableLambda(lambda _: None), None)
    with pytest.raises(ModelRefusedError):
        chain.invoke({})


def test_prep_chain_builds_the_refusal_backup_model(monkeypatch):
    built = []
    original = prep.prep_model
    monkeypatch.setattr(
        prep,
        "prep_model",
        lambda model_id, api_key: built.append(model_id) or original(model_id, api_key),
    )
    build_prep_chain("anthropic/claude-sonnet-5.5", api_key="k")
    assert built == ["anthropic/claude-sonnet-5.5", "openai/gpt-6-luna"]
