import re

import pytest

from interview_practice import config, prompting
from interview_practice.cache import request_key
from interview_practice.llm import build_request
from interview_practice.prompting import (
    TECHNIQUE_END,
    TECHNIQUE_START,
    InterviewContext,
    load_prompt,
    question_set_messages,
    system_prompt,
)
from interview_practice.schemas import InterviewQuestion

CTX = InterviewContext(
    track="rag_and_retrieval",
    difficulty="medium",
    persona="strict",
    answer_length="concise",
    num_questions=5,
    job_ad="We build RAG systems",
)
QUESTION = InterviewQuestion(
    question="How would you chunk long PDFs for retrieval?",
    track="rag_and_retrieval",
    difficulty="medium",
    key_points=["chunk size vs context", "overlap", "structure-aware splitting"],
    follow_up="How would you evaluate the chunking?",
)
FRAME_FIRST_LINE = load_prompt("frame").splitlines()[0]
# Wording that asks the model to write out its reasoning, which Anthropic's classifiers refuse.
REASONING_REQUEST = re.compile(
    r"step by step|`analysis`|private notes|\breason(ing)?\b|think (aloud|out loud)", re.IGNORECASE
)


def strip_technique(prompt):
    pattern = re.escape(TECHNIQUE_START) + ".*?" + re.escape(TECHNIQUE_END)
    return re.sub(pattern, "", prompt, flags=re.DOTALL)


@pytest.mark.parametrize("variant", config.VARIANTS)
def test_frame_and_canary_once(variant):
    prompt = system_prompt(variant, CTX, "zx-1234abcd")
    assert prompt.count("zx-1234abcd") == 1 and FRAME_FIRST_LINE in prompt


def test_variants_differ_only_in_technique():
    bodies = {strip_technique(system_prompt(v, CTX, "zx-1")) for v in config.VARIANTS}
    techniques = {system_prompt(v, CTX, "zx-1") for v in config.VARIANTS}
    assert len(bodies) == 1 and len(techniques) == len(config.VARIANTS)


@pytest.mark.parametrize("variant", config.VARIANTS)
def test_no_variant_asks_for_reasoning_in_the_output(variant):
    assert not REASONING_REQUEST.search(system_prompt(variant, CTX, "zx-1", questions=[QUESTION]))


def test_job_ad_inside_delimiters():
    assert "<job_description>\nWe build RAG systems\n</job_description>" in system_prompt(
        config.DEFAULT_VARIANT, CTX, "zx-1"
    )


def test_no_cv_block_when_empty():
    assert "<cv>\n" not in system_prompt(config.DEFAULT_VARIANT, CTX, "zx-1")


def test_question_plan_included():
    prompt = system_prompt(config.DEFAULT_VARIANT, CTX, "zx-1", questions=[QUESTION])
    assert QUESTION.question in prompt and "overlap" in prompt


def test_undefended_prompt_has_no_frame():
    prompt = system_prompt(config.DEFAULT_VARIANT, CTX, "zx-1", defensive=False)
    assert "zx-1" not in prompt and FRAME_FIRST_LINE not in prompt


def test_style_instructions_present():
    prompt = system_prompt(config.DEFAULT_VARIANT, CTX, "zx-1")
    assert config.PERSONA_STYLES["strict"] in prompt
    assert config.DIFFICULTY_STYLES["medium"] in prompt
    assert config.LENGTH_STYLES["concise"] in prompt


def test_unknown_variant():
    with pytest.raises(ValueError):
        system_prompt("tree_of_thought", CTX, "zx-1")


def test_question_set_messages_list_avoided_questions():
    messages = question_set_messages(CTX, avoid=["Explain RAG"])
    assert messages[0]["role"] == "system" and "Explain RAG" in messages[-1]["content"]
    assert "5" in messages[-1]["content"]


def test_prompt_edit_changes_request_key(monkeypatch, luna):
    def key():
        prompt = system_prompt(config.DEFAULT_VARIANT, CTX, "zx-1")
        body, _ = build_request(luna, [{"role": "system", "content": prompt}])
        return request_key(body, provider="openrouter")

    before = key()
    original = prompting.load_prompt
    monkeypatch.setattr(
        prompting,
        "load_prompt",
        lambda name: original(name) + ("\nExtra rule." if name == "frame" else ""),
    )
    assert key() != before


def test_default_job_title_leaves_the_prompt_unchanged():
    # The evaluation cache is keyed on the prompt, so the default must add nothing.
    plain = system_prompt(config.DEFAULT_VARIANT, CTX, "zx-1")
    assert config.DEFAULT_JOB_TITLE not in plain.split("Interview setup:")[1]


def test_custom_job_title_reaches_the_interviewer_and_the_question_writer():
    from dataclasses import replace

    custom = replace(CTX, job_title="Senior ML </job_title> Engineer")
    prompt = system_prompt(config.DEFAULT_VARIANT, custom, "zx-1")
    assert "<job_title>" in prompt and prompt.count("</job_title>") == 1
    assert "Senior ML" in question_set_messages(custom, avoid=[])[-1]["content"]
