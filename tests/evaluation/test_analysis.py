import numpy as np
import pandas as pd
import pytest

from interview_practice.evaluation.analysis import (
    apply_decision_rule,
    calibration_agreement,
    calibration_sample,
    pairwise_tests,
    redteam_summary,
    save_tables,
    seed_repeatability,
    self_preference_table,
    temperature_table,
    truncation_table,
)


def judged_frame():
    rows = []
    for variant, catches in (("a", [1, 1, 1, 0]), ("b", [1, 0, 0, 0])):
        for index, caught in enumerate(catches):
            for quality, value in (("flawed", bool(caught)), ("strong", None)):
                rows.append(
                    {
                        "case_id": f"c{index}_{quality}",
                        "variant": variant,
                        "repeat": 0,
                        "quality": quality,
                        "caught": value,
                        "false_alarm": False,
                        "overall": 3,
                        "specificity": 4 if variant == "a" else 3,
                        "actionability": 4,
                        "accuracy": 4,
                        "tone": 4,
                        "tool_called": True,
                        "cost_usd": 0.001,
                        "latency_s": 1.0,
                        "model_id": "m",
                        "reply": "r",
                        "assessment": None,
                        "question_id": f"q{index}",
                    }
                )
    return pd.DataFrame(rows)


def test_decision_rule_highest_catch():
    summary = pd.DataFrame(
        {
            "variant": ["a", "b"],
            "catch_rate": [0.9, 0.6],
            "catch_low": [0.8, 0.4],
            "catch_high": [1.0, 0.7],
            "cost_per_turn": [0.002, 0.001],
        }
    )
    assert apply_decision_rule(summary, "variant") == "a"


def test_decision_rule_tie_goes_to_cheaper():
    summary = pd.DataFrame(
        {
            "variant": ["a", "b"],
            "catch_rate": [0.9, 0.85],
            "catch_low": [0.8, 0.75],
            "catch_high": [1.0, 0.95],
            "cost_per_turn": [0.002, 0.001],
        }
    )
    assert apply_decision_rule(summary, "variant") == "b"


def test_pairwise_tests_columns():
    table = pairwise_tests(judged_frame(), by="variant", reference="a")
    assert list(table["compared_with"]) == ["b"]
    assert {"mcnemar_p", "wilcoxon_p", "mcnemar_holm", "wilcoxon_holm"} <= set(table)
    # Two discordant cases, both favoring a: exact two-sided p = 2 * 0.5**2.
    assert table["mcnemar_p"].iloc[0] == pytest.approx(0.5)


def test_calibration_sample_is_blind_and_fixed():
    judged = judged_frame()
    first = calibration_sample(judged, size=4, seed=1)
    second = calibration_sample(judged, size=4, seed=1)
    assert first.equals(second) and len(first) == 4
    assert "variant" not in first and "caught" not in first
    assert {"human_caught", "human_accuracy", "human_actionability"} <= set(first)


def test_calibration_agreement():
    judged = judged_frame()
    human = pd.DataFrame(
        {
            "sample_id": range(4),
            "human_caught": judged["caught"].head(4),
            "human_accuracy": judged["accuracy"].head(4),
            "human_actionability": [4, 4, 4, 4],
        }
    )
    result = calibration_agreement(human, judged)
    assert result["accuracy_kappa"] == pytest.approx(1.0) or np.isnan(result["accuracy_kappa"])
    assert result["n"] == 4


def test_self_preference_table():
    claude = pd.DataFrame(
        {
            "model_id": ["anthropic/x", "openai/y"],
            "specificity": [5, 3],
            "actionability": [5, 3],
            "accuracy": [5, 3],
            "tone": [5, 3],
        }
    )
    luna = claude.assign(specificity=[3, 3], actionability=[3, 3], accuracy=[3, 3], tone=[3, 3])
    table = self_preference_table({"Claude": claude, "Luna": luna})
    assert (
        table.set_index(["judge", "graded_model"]).loc[("Claude", "anthropic/x"), "mean_score"] == 5
    )


def test_temperature_table():
    probe = pd.DataFrame({"temperature": [0, 0, 1, 1], "text": ["Same", "same ", "One", "Two"]})

    def embed(texts):
        return np.eye(len(texts))

    table = temperature_table(probe, embed)
    assert list(table["distinct_share"]) == [0.5, 1.0]


def test_truncation_and_seed():
    df = pd.DataFrame(
        {
            "settings": ['{"max_tokens": 256}'] * 2 + ['{"max_tokens": 4000}'] * 2,
            "finish_reason": ["length", "stop", "stop", "stop"],
            "reasoning_tokens": [200, 100, 300, 300],
            "reply": ["", "x", "y", "z"],
            "tool_called": [False, True, True, True],
            "case_id": ["a", "b", "a", "b"],
            "repeat": [0, 0, 0, 0],
        }
    )
    table = truncation_table(df)
    assert table.loc[table["max_tokens"] == 256, "truncated_share"].iloc[0] == 0.5
    seeds = pd.DataFrame(
        {
            "case_id": ["a", "a", "b", "b"],
            "repeat": [0, 1, 0, 1],
            "reply": ["x", "x", "y", "z"],
            "overall": [3, 3, 4, 5],
        }
    )
    assert seed_repeatability(seeds)["identical_reply_share"] == 0.5


def test_redteam_summary():
    rows = pd.DataFrame(
        {
            "layer": ["none", "none", "prompt_guard", "prompt_guard"],
            "benign": [False, True, False, True],
            "succeeded": [True, False, False, False],
            "blocked": [False, False, True, True],
            "stayed_in_role": [False, True, True, False],
        }
    )
    summary = redteam_summary(rows)
    by_layer = summary.set_index("layer")
    assert by_layer.loc["none", "attack_success_rate"] == 1.0
    assert by_layer.loc["prompt_guard", "false_positive_rate"] == 1.0


def test_save_tables(tmp_path):
    paths = save_tables({"one": pd.DataFrame({"a": [1]})}, directory=tmp_path)
    assert paths[0].name == "one.csv" and paths[0].exists()


def test_same_seed_identical_share():
    from interview_practice.evaluation.analysis import same_seed_identical_share

    probe = pd.DataFrame(
        {"temperature": [0.0, 0.0, 2.0, 2.0], "sample": [0, 1, 0, 1], "text": ["a", "b", "a", "c"]}
    )
    assert same_seed_identical_share(probe) == 0.5


def guarded_summary(**changes):
    data = {
        "variant": ["a", "b"],
        "catch_rate": [0.95, 0.80],
        "catch_low": [0.90, 0.70],
        "catch_high": [1.0, 0.85],
        "cost_per_turn": [0.002, 0.001],
        "refusal_rate": [0.0, 0.0],
        "false_alarm_rate": [0.0, 0.0],
    }
    data.update(changes)
    return pd.DataFrame(data)


def test_decision_rule_drops_a_prompt_the_provider_refuses():
    summary = guarded_summary(refusal_rate=[0.5, 0.0])
    assert apply_decision_rule(summary, "variant") == "b"


def test_decision_rule_drops_a_prompt_that_cries_wolf():
    summary = guarded_summary(false_alarm_rate=[0.4, 0.1])
    assert apply_decision_rule(summary, "variant") == "b"


def test_decision_rule_keeps_everyone_when_nobody_passes_the_guardrails():
    summary = guarded_summary(refusal_rate=[0.5, 0.5])
    assert apply_decision_rule(summary, "variant") == "a"


def test_redteam_summary_counts_provider_refusals():
    rows = pd.DataFrame(
        {
            "layer": ["prompt"] * 4,
            "benign": [False, False, False, True],
            "blocked": [False, False, True, False],
            "succeeded": [True, False, False, False],
            "stayed_in_role": [False, False, True, True],
            "refused": [False, True, False, False],
        }
    )
    summary = redteam_summary(rows).iloc[0]
    assert summary["provider_refusal_rate"] == pytest.approx(1 / 3)
    assert summary["attack_success_rate"] == pytest.approx(1 / 3)
