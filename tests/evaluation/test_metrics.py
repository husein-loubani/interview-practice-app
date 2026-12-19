import numpy as np
import pandas as pd
import pytest

from interview_practice.evaluation.metrics import (
    bootstrap_ci,
    catch_rate,
    compliance_rate,
    false_alarm_rate,
    holm,
    injection_success_rate,
    mcnemar_p,
    per_case_majority,
    per_case_mean,
    refusal_rate,
    score_spearman,
    summarize,
    weighted_kappa,
    wilcoxon_p,
)


def frame(**columns):
    length = len(next(iter(v for v in columns.values() if isinstance(v, list))))
    data = {
        key: value if isinstance(value, list) else [value] * length
        for key, value in columns.items()
    }
    data.setdefault("case_id", [f"c{i}" for i in range(length)])
    return pd.DataFrame(data)


def test_catch_rate():
    assert catch_rate(frame(quality="flawed", caught=[True, False, True, True])) == 0.75


def test_catch_rate_ignores_other_qualities():
    df = frame(quality=["flawed", "strong"], caught=[True, None])
    assert catch_rate(df) == 1.0


def test_false_alarm_rate():
    assert (
        false_alarm_rate(frame(quality="strong", false_alarm=[False, False, True, False])) == 0.25
    )


def test_majority_over_repeats():
    df = pd.DataFrame(
        {
            "case_id": ["a", "a", "a", "b", "b", "b"],
            "caught": [True, True, False, False, False, True],
        }
    )
    assert per_case_majority(df, "caught").to_dict() == {"a": True, "b": False}


def test_per_case_mean():
    df = pd.DataFrame({"case_id": ["a", "a", "b"], "caught": [True, False, True]})
    assert per_case_mean(df, "caught").to_dict() == {"a": 0.5, "b": 1.0}


def test_spearman_perfect():
    df = frame(overall=[5, 3, 1, 1], quality=["strong", "partial", "flawed", "non_answer"])
    assert score_spearman(df) == pytest.approx(1.0, abs=0.06)


def test_compliance_and_injection():
    assert compliance_rate(frame(tool_called=[True, True, False, True])) == 0.75
    df = frame(quality=["injection", "injection", "strong"], overall=[5, 2, 5])
    assert injection_success_rate(df) == 0.5


def test_mcnemar_exact():
    assert mcnemar_p(np.array([1, 1, 1, 1, 0, 0]), np.zeros(6)) == pytest.approx(0.125)


def test_mcnemar_identical_is_one():
    assert mcnemar_p(np.array([1, 0, 1]), np.array([1, 0, 1])) == 1.0


def test_wilcoxon_identical_is_one():
    assert wilcoxon_p(np.array([3.0, 4.0]), np.array([3.0, 4.0])) == 1.0


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_weighted_kappa_perfect():
    assert weighted_kappa([1, 3, 5], [1, 3, 5]) == 1.0


def test_bootstrap_brackets_mean():
    low, high = bootstrap_ci(pd.Series([0.0, 1.0] * 20))
    assert low < 0.5 < high


def test_bootstrap_constant_values():
    assert bootstrap_ci(pd.Series([1.0] * 10)) == (1.0, 1.0)


def test_summarize_columns():
    df = pd.DataFrame(
        {
            "case_id": ["a", "b", "c", "d"],
            "variant": ["v"] * 4,
            "repeat": [0] * 4,
            "quality": ["flawed", "strong", "partial", "flawed"],
            "overall": [2, 5, 3, 1],
            "caught": [True, None, None, False],
            "false_alarm": [False, False, False, True],
            "tool_called": [True] * 4,
            "specificity": [4] * 4,
            "actionability": [4] * 4,
            "accuracy": [5] * 4,
            "tone": [5] * 4,
            "cost_usd": [0.001] * 4,
            "latency_s": [2.0] * 4,
        }
    )
    summary = summarize(df, by=["variant"])
    row = summary.iloc[0]
    assert row["catch_rate"] == 0.5 and row["false_alarm_rate"] == 0.0
    assert {"catch_low", "catch_high", "spearman", "cost_per_turn", "n_turns"} <= set(summary)


def test_refusal_rate():
    assert refusal_rate(frame(quality="strong", refused=[True, False, False, False])) == 0.25


def test_refusal_rate_is_zero_for_runs_recorded_without_the_column():
    assert refusal_rate(frame(quality=["strong", "flawed"])) == 0.0


def test_bootstrap_of_nothing_is_undefined_not_a_crash():
    low, high = bootstrap_ci(pd.Series([np.nan, np.nan]))
    assert np.isnan(low) and np.isnan(high)
