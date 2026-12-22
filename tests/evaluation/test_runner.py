import json

import pandas as pd
import pytest

from interview_practice import config
from interview_practice.evaluation.cases import load_cases
from interview_practice.evaluation.judge import judge_rows
from interview_practice.evaluation.runner import (
    BudgetExceededError,
    eval_canary,
    run_grid,
    run_turn,
    temperature_probe,
)
from interview_practice.llm import LLMError
from tests.conftest import fake_result, system_text

CASES = load_cases()
CASE = CASES[0]
ASSESSMENT = {
    "summary": "ok",
    "scores": {"correctness": 4, "depth": 3, "communication": 4, "structure": 4},
    "strengths": ["a"],
    "gaps": ["b"],
    "factual_errors": [],
    "overall": 4,
}


def turn_responses(cost=0.0):
    return [
        fake_result("", [("record_assessment", ASSESSMENT)], cost=cost),
        fake_result("Feedback.", cost=cost),
    ]


def scripted(request):
    """Answer every request: a tool call first, then text after the tool result."""
    if request["messages"][-1]["role"] == "tool":
        return fake_result("Feedback.", cost=1.0)
    return fake_result("", [("record_assessment", ASSESSMENT)], cost=1.0)


def test_run_turn_uses_app_prompt(make_backend):
    backend = make_backend(turn_responses())
    row = run_turn(
        CASE,
        variant="few_shot",
        model_id=config.CHEAP_MODEL,
        settings={},
        repeat=0,
        backend=backend,
    )
    system = system_text(backend.requests[0])
    assert row["tool_called"] and row["overall"] == 4 and row["reply"] == "Feedback."
    assert "Follow the pattern of these worked examples" in system
    assert eval_canary(CASE.question_id) in system
    assert backend.requests[0]["messages"][-1]["content"].startswith("<candidate_answer>")


def test_evaluated_turn_is_two_calls(make_backend):
    backend = make_backend(turn_responses())
    row = run_turn(
        CASE,
        variant="zero_shot",
        model_id=config.CHEAP_MODEL,
        settings={},
        repeat=0,
        backend=backend,
    )
    tool_message = backend.requests[1]["messages"][-1]
    assert json.loads(tool_message["content"])["next_question"] == config.EVAL_NEXT_QUESTION
    assert row["calls"] == 2


def test_cases_of_one_question_share_the_system_prompt(make_backend):
    # The system prompt is the cached prefix, so it must not vary with the answer under test.
    same_question = [case for case in CASES if case.question_id == CASE.question_id]
    assert len(same_question) > 1
    prompts = set()
    for case in same_question:
        backend = make_backend(turn_responses())
        run_turn(
            case,
            variant="zero_shot",
            model_id="anthropic/claude-sonnet-5.5",
            settings={},
            repeat=0,
            backend=backend,
        )
        prompts.add(json.dumps(backend.requests[0]["messages"][0]))
    assert len(prompts) == 1


def test_run_stops_when_the_own_key_cap_is_reached(make_backend):
    from interview_practice.llm import SpendCapError

    backend = make_backend([scripted, scripted, SpendCapError(1.0)])
    with pytest.raises(BudgetExceededError) as stopped:
        run_grid(
            CASES[:3],
            variants=["zero_shot"],
            model_ids=["anthropic/claude-sonnet-5.5"],
            settings_list=[{}],
            repeats=1,
            backend=backend,
            workers=1,
        )
    assert len(stopped.value.rows) == 1


def test_canary_is_stable():
    assert eval_canary("x") == eval_canary("x") != eval_canary("y")


def test_seed_per_repeat(make_backend):
    backend = make_backend(turn_responses())
    run_turn(
        CASE,
        variant="zero_shot",
        model_id=config.CHEAP_MODEL,
        settings={},
        repeat=2,
        backend=backend,
    )
    assert backend.requests[0]["seed"] == config.SEEDS[2] and backend.repeats[0] == 2


def test_explicit_seed_kept(make_backend):
    backend = make_backend(turn_responses())
    run_turn(
        CASE,
        variant="zero_shot",
        model_id=config.CHEAP_MODEL,
        settings={"seed": 5},
        repeat=1,
        backend=backend,
    )
    assert backend.requests[0]["seed"] == 5


def test_seedless_model_gets_no_seed(make_backend):
    backend = make_backend(turn_responses())
    run_turn(
        CASE,
        variant="zero_shot",
        model_id="anthropic/claude-sonnet-5.5",
        settings={},
        repeat=1,
        backend=backend,
    )
    assert "seed" not in backend.requests[0]


def test_error_becomes_a_row(make_backend):
    row = run_turn(
        CASE,
        variant="zero_shot",
        model_id=config.CHEAP_MODEL,
        settings={},
        repeat=0,
        backend=make_backend([LLMError("boom")]),
    )
    assert row["error"] == "boom" and not row["tool_called"]


def test_grid_rows(make_backend):
    backend = make_backend([scripted] * 8)
    df = run_grid(
        CASES[:2],
        variants=["zero_shot", "few_shot"],
        model_ids=[config.CHEAP_MODEL],
        settings_list=[{}],
        repeats=1,
        backend=backend,
        workers=1,
        max_spend_usd=100,
    )
    assert len(df) == 4 and set(df["variant"]) == {"zero_shot", "few_shot"}
    assert json.loads(df["settings"].iloc[0]) == {}


def test_grid_stops_at_budget(make_backend):
    backend = make_backend([scripted] * 20)
    with pytest.raises(BudgetExceededError) as stopped:
        run_grid(
            CASES[:5],
            variants=["zero_shot"],
            model_ids=[config.CHEAP_MODEL],
            settings_list=[{}],
            repeats=1,
            backend=backend,
            max_spend_usd=2.5,
            workers=1,
        )
    assert 2 <= len(stopped.value.rows) <= 3


def test_byok_models_do_not_count_toward_budget(make_backend):
    backend = make_backend([scripted] * 8)
    df = run_grid(
        CASES[:2],
        variants=["zero_shot"],
        model_ids=["anthropic/claude-sonnet-5.5"],
        settings_list=[{}],
        repeats=2,
        backend=backend,
        max_spend_usd=0.5,
        workers=1,
    )
    assert len(df) == 4


def test_temperature_probe_forces_parameter(make_backend):
    backend = make_backend([fake_result(f"Q{index}") for index in range(4)])
    df = temperature_probe(backend, config.CHEAP_MODEL, temperatures=[0.0, 2.0], samples=2)
    assert [request["temperature"] for request in backend.requests] == [0.0, 0.0, 2.0, 2.0]
    seeds = [request["seed"] for request in backend.requests]
    assert seeds[0] != seeds[1] and seeds[0] == seeds[2]
    assert list(df["text"]) == ["Q0", "Q1", "Q2", "Q3"]


def test_run_experiment_passes_workers(make_backend):
    from interview_practice.evaluation.runner import run_experiment

    backend = make_backend([scripted] * 400)
    df = run_experiment("sol", backend, workers=2, max_spend_usd=1_000)
    flawed_or_strong = [case for case in CASES if case.quality in ("flawed", "strong")]
    assert len(df) == len(flawed_or_strong) * config.REPEATS
    assert set(df["quality"]) == {"flawed", "strong"}


def test_evaluation_pins_the_model(make_backend):
    backend = make_backend(turn_responses())
    row = run_turn(
        CASE,
        variant="zero_shot",
        model_id=config.CHEAP_MODEL,
        settings={},
        repeat=0,
        backend=backend,
    )
    assert all("models" not in request for request in backend.requests)
    assert row["model_used"] == "fake"


def test_refused_turn_is_a_row_with_its_cost(make_backend):
    refused = fake_result(finish_reason=config.REFUSAL_FINISH_REASON, cost=0.01)
    backend = make_backend([refused])
    row = run_turn(
        CASE,
        variant="zero_shot",
        model_id="anthropic/claude-sonnet-5.5",
        settings={},
        repeat=0,
        backend=backend,
    )
    # No fallback in the evaluation, and no forced second call after a refusal.
    assert row["refused"] and row["reply"] is None and row["error"] is None
    assert row["cost_usd"] == 0.01 and row["calls"] == 1 and len(backend.requests) == 1


def test_a_turn_without_a_reply_counts_as_a_missed_error(make_backend):
    """Left out as a failed call, silence would raise the catch rate of a silent model."""
    backend = make_backend([fake_result("", cost=0.01, finish_reason="length")] * 2)
    flawed = next(case for case in CASES if case.planted_error)
    row = run_turn(
        flawed,
        variant="zero_shot",
        model_id=config.CHEAP_MODEL,
        settings={},
        repeat=0,
        backend=backend,
    )
    assert row["reply"] == "" and row["error"] is None and row["finish_reason"] == "length"
    assert row["cost_usd"] == 0.02 and row["calls"] == 2
    judged = judge_rows(CASES, pd.DataFrame([row]), make_backend([]))
    assert judged["caught"].tolist() == [False]


def test_answered_turn_is_not_refused(make_backend):
    row = run_turn(
        CASE,
        variant="zero_shot",
        model_id=config.CHEAP_MODEL,
        settings={},
        repeat=0,
        backend=make_backend(turn_responses()),
    )
    assert row["refused"] is False


def test_pilot_is_twelve_turns_per_technique_on_the_main_model(make_backend):
    from interview_practice.evaluation.runner import run_experiment

    df = run_experiment("pilot", make_backend([scripted] * 200), workers=2, max_spend_usd=1_000)
    assert len(df) == 12 * len(config.VARIANTS) and set(df["model_id"]) == {config.DEFAULT_MODEL}
    assert df.groupby("variant").size().eq(12).all() and set(df["repeat"]) == {0}
    assert {"flawed", "strong", "partial"} <= set(df["quality"])


def test_length_experiment_changes_the_prompt_not_the_settings(make_backend):
    from interview_practice.evaluation.runner import run_experiment

    backend = make_backend([scripted] * 200)
    df = run_experiment("length", backend, workers=1, max_spend_usd=1_000)
    assert set(df["answer_length"]) == set(config.ANSWER_LENGTHS)
    assert len(df) == len(config.SETTINGS_CASE_IDS) * 2 and df["settings"].nunique() == 1
    prompts = {system_text(request) for request in backend.requests}
    assert any(config.LENGTH_STYLES["detailed"] in prompt for prompt in prompts)
    assert any(config.LENGTH_STYLES["concise"] in prompt for prompt in prompts)


def test_effort_compares_low_with_high_on_the_main_model():
    from interview_practice.evaluation.runner import EXPERIMENTS

    efforts = [item["reasoning_effort"] for item in EXPERIMENTS["effort"]["settings"]]
    assert efforts == ["low", "high"] and EXPERIMENTS["effort"]["models"] == [config.DEFAULT_MODEL]
    # Sonnet takes no seed, so the seed experiment stays on a model that does.
    assert EXPERIMENTS["seed"]["models"] == [config.CHEAP_MODEL]
