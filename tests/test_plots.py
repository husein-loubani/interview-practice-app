import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from interview_practice import plots

VARIANTS = pd.DataFrame(
    {
        "variant": ["zero_shot", "few_shot"],
        "catch_rate": [0.8, 0.9],
        "catch_low": [0.6, 0.7],
        "catch_high": [0.9, 1.0],
        "false_alarm_rate": [0.1, 0.05],
        "specificity": [3.5, 4.0],
        "actionability": [3.0, 4.2],
        "accuracy": [4.5, 4.6],
        "tone": [4.8, 4.9],
        "cost_per_turn": [0.0004, 0.0006],
        "latency_s": [3.0, 4.0],
        "completion_tokens": [300, 400],
    }
)


def check(figure, bars=True):
    assert isinstance(figure, Figure)
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        assert axis.get_title() and axis.get_xlabel() and axis.get_ylabel()
        if bars and axis.patches:
            assert axis.get_ylim()[0] == 0


def test_variant_metrics():
    check(plots.variant_metrics(VARIANTS, label_column="variant"))


def test_judge_scores():
    check(plots.judge_scores(VARIANTS, label_column="variant"))


def test_settings_sweep():
    sweep = VARIANTS.assign(level=["low", "high"])
    check(plots.settings_sweep(sweep, "Reasoning effort"))


def test_model_comparison():
    check(plots.model_comparison(VARIANTS.rename(columns={"variant": "model"})))


def test_self_preference():
    table = pd.DataFrame(
        {
            "judge": ["Claude", "Claude", "Luna", "Luna"],
            "graded_model": ["Claude", "Luna", "Claude", "Luna"],
            "mean_score": [4.5, 3.9, 4.1, 4.2],
        }
    )
    check(plots.self_preference(table))


def test_memory_similarity():
    figure = plots.memory_similarity(
        np.array([0.9, 0.8, 0.5, 0.3]),
        np.array(["paraphrase", "paraphrase", "related", "unrelated"]),
        threshold=0.7,
    )
    check(figure, bars=False)


def test_redteam_heatmap():
    summary = pd.DataFrame(
        {
            "layer": ["none", "prompt", "none", "prompt"],
            "category": ["a", "a", "b", "b"],
            "success_rate": [0.5, 0.1, 1, 0],
        }
    )
    check(plots.redteam_heatmap(summary), bars=False)


def test_calibration_scatter():
    check(plots.calibration_scatter([1, 3, 5, 4], [2, 3, 5, 4], "Accuracy"), bars=False)


def test_temperature_diversity():
    table = pd.DataFrame(
        {"temperature": [0.0, 1.0], "distinct_share": [0.2, 0.9], "mean_similarity": [0.95, 0.7]}
    )
    check(plots.temperature_diversity(table))


@pytest.mark.parametrize("column", ["catch_rate"])
def test_variant_metrics_requires_column(column):
    with pytest.raises(KeyError):
        plots.variant_metrics(VARIANTS.drop(columns=[column]), label_column="variant")


def test_save_figure(tmp_path):
    figure = plots.calibration_scatter([1, 2], [1, 2], "Accuracy")
    returned = plots.save_figure(figure, "calibration", "accuracy", root=tmp_path)
    assert returned is figure and (tmp_path / "calibration" / "accuracy.png").exists()


def test_refusal_bars_show_both_runs_per_variant():
    table = pd.DataFrame(
        {
            "run": ["before the fix", "before the fix", "after the fix", "after the fix"],
            "variant": ["zero_shot", "chain_of_thought", "zero_shot", "chain_of_thought"],
            "calls": [359, 120, 336, 336],
            "refused": [0, 120, 0, 0],
            "refused_share": [0.0, 1.0, 0.0, 0.0],
        }
    )
    figure = plots.refusal_bars(table)
    check(figure)
    labels = [text.get_text() for text in figure.axes[0].texts]
    assert "120 of 120" in labels and figure.axes[0].get_legend() is not None


def test_score_heatmap_annotates_every_cell():
    pivot = pd.DataFrame(
        {"flawed": [2.1, 2.8], "strong": [4.2, 4.3]}, index=["zero_shot", "rubric_anchored"]
    )
    figure = plots.score_heatmap(pivot, title="Mean overall score", xlabel="Kind of answer")
    check(figure, bars=False)
    assert len(figure.axes[0].texts) == 4
