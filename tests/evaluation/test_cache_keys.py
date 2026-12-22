"""The evaluated requests must not drift: each one is the key of a paid, stored answer."""

import pytest

from interview_practice import config
from interview_practice.cache import request_key
from interview_practice.evaluation.cases import (
    case_question,
    context_for,
    load_cases,
    next_question,
)
from interview_practice.evaluation.runner import RUN_SETTINGS, eval_canary
from interview_practice.interview import TOOLS, single_turn_session
from interview_practice.llm import build_request
from interview_practice.security import wrap_untrusted


@pytest.mark.parametrize(
    "model_id, extra, key",
    [
        (
            "anthropic/claude-sonnet-5.5",
            {},
            "43737f5905ed92febdd607ec6b61f9589f9cf5083634d052b59976b2899dac9b",
        ),
        (
            "openai/gpt-6.1-sol",
            {"seed": config.SEEDS[0]},
            "3cee566122270dda6d254367c77d6596345e507905bfb0ddad9a4e14bb8e9a54",
        ),
    ],
)
def test_first_call_of_an_evaluated_turn_keeps_its_cache_key(catalog, model_id, extra, key):
    case = next(item for item in load_cases() if item.case_id == "q04_subtle")
    session = single_turn_session(
        case_question(case),
        context_for(case),
        variant="zero_shot",
        model_id=model_id,
        settings=RUN_SETTINGS,
        canary=eval_canary(case.question_id),
        allow_fallback=False,
        follow_on=next_question(case),
    )
    answer = {"role": "user", "content": wrap_untrusted("candidate_answer", case.answer)}
    body, _ = build_request(
        catalog[model_id],
        [*session.messages, answer],
        {**RUN_SETTINGS, **extra},
        tools=TOOLS,
        tool_choice="auto",
        fallbacks=False,
    )
    assert request_key(body, provider="openrouter") == key
