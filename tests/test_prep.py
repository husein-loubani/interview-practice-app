import json

import pytest
from langchain_core.runnables import RunnableLambda

from interview_practice import config
from interview_practice.prep import (
    build_prep_chain,
    make_guidelines,
    make_prep_plan,
    prep_prompt,
)
from interview_practice.schemas import InterviewPlan, InterviewRubric
from tests.conftest import fake_result

SAMPLE_PLAN = InterviewPlan(
    role_summary="Builds RAG systems.",
    key_skills=["Retrieval evaluation"],
    interview_topics=["Chunking strategies"],
    rounds=[{"name": "Technical", "likely_questions": ["How do you chunk documents?"]}],
    study_plan=[{"title": "Build a small pipeline", "detail": "Index 100 documents."}],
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


def test_chain_asks_for_a_plan_and_validates_it(make_backend):
    backend = make_backend([fake_result(SAMPLE_PLAN.model_dump_json())])
    chain = build_prep_chain("openai/gpt-6-luna", backend)
    assert make_prep_plan("Build RAG", "Python", chain) == SAMPLE_PLAN
    [request] = backend.requests
    assert [message["role"] for message in request["messages"]] == ["system", "user"]
    assert request["response_format"]["json_schema"]["name"] == "interview_plan"


def test_refused_plan_comes_from_the_backup_model(make_backend):
    refused = fake_result(finish_reason=config.REFUSAL_FINISH_REASON)
    backend = make_backend([refused, fake_result(SAMPLE_PLAN.model_dump_json())])
    chain = build_prep_chain("anthropic/claude-sonnet-5.5", backend)
    assert make_prep_plan("Build RAG", "", chain) == SAMPLE_PLAN
    assert backend.requests[-1]["model"] == "openai/gpt-6-luna"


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
