"""Every figure in the evaluation; each function returns a matplotlib Figure."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from interview_practice import config

COLORS = config.PALETTE
JUDGE_DIMENSIONS = ("specificity", "actionability", "accuracy", "tone")


def _figure(width: float = 10, height: float = 4.2, columns: int = 1) -> tuple[Figure, list]:
    figure = Figure(figsize=(width, height), dpi=config.FIGURE_DPI, layout="constrained")
    axes = figure.subplots(1, columns)
    return figure, list(np.atleast_1d(axes))


def _annotate(axis, bars, values, fmt: str) -> None:
    for bar, value in zip(bars, values, strict=True):
        axis.annotate(
            fmt.format(value),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 2),
            textcoords="offset points",
        )


def variant_metrics(summary: pd.DataFrame, *, label_column: str) -> Figure:
    """Catch rate with 95% intervals and false-alarm rate, against their targets."""
    figure, (left, right) = _figure(columns=2)
    labels = summary[label_column].map(lambda key: config.VARIANT_LABELS.get(key, key))
    positions = np.arange(len(summary))
    catch = summary["catch_rate"]
    errors = np.vstack([catch - summary["catch_low"], summary["catch_high"] - catch])
    bars = left.bar(positions, catch, yerr=errors, capsize=4, color=COLORS["primary"])
    _annotate(left, bars, catch, "{:.0%}")
    left.axhline(
        config.TARGETS["catch_rate"],
        color=COLORS["warning"],
        linestyle="--",
        label=f"target {config.TARGETS['catch_rate']:.0%}",
    )
    left.set(
        title="Planted errors caught (95% CI over cases)",
        xlabel="Prompt technique",
        ylabel="Catch rate",
        ylim=(0, 1.08),
    )
    bars = right.bar(positions, summary["false_alarm_rate"], color=COLORS["secondary"])
    _annotate(right, bars, summary["false_alarm_rate"], "{:.0%}")
    right.axhline(
        config.TARGETS["false_alarm_rate"],
        color=COLORS["warning"],
        linestyle="--",
        label=f"target {config.TARGETS['false_alarm_rate']:.0%}",
    )
    right.set(
        title="Correct claims called wrong",
        xlabel="Prompt technique",
        ylabel="False-alarm rate",
        ylim=(0, 1.08),
    )
    for axis in (left, right):
        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    return figure


def judge_scores(summary: pd.DataFrame, *, label_column: str) -> Figure:
    """Mean judge score per dimension for each prompt or model."""
    figure, (axis,) = _figure()
    positions = np.arange(len(summary))
    width = 0.8 / len(JUDGE_DIMENSIONS)
    for index, dimension in enumerate(JUDGE_DIMENSIONS):
        axis.bar(
            positions + index * width,
            summary[dimension],
            width,
            label=dimension.capitalize(),
            color=COLORS["sequence"][index],
        )
    labels = summary[label_column].map(lambda key: config.VARIANT_LABELS.get(key, key))
    axis.set_xticks(
        positions + width * (len(JUDGE_DIMENSIONS) - 1) / 2, labels, rotation=25, ha="right"
    )
    axis.set(
        title="Judge scores of the feedback (1 to 5)",
        xlabel=label_column.replace("_", " ").capitalize(),
        ylabel="Mean score",
        ylim=(0, 5.4),
    )
    axis.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    return figure


def settings_sweep(summary: pd.DataFrame, setting: str) -> Figure:
    """Quality against cost and length across the levels of one setting."""
    figure, (left, middle, right) = _figure(width=12, columns=3)
    levels = summary["level"].astype(str)
    bars = left.bar(levels, summary["catch_rate"], color=COLORS["primary"])
    _annotate(left, bars, summary["catch_rate"], "{:.0%}")
    left.set(title="Planted errors caught", xlabel=setting, ylabel="Catch rate", ylim=(0, 1.08))
    bars = middle.bar(levels, summary["completion_tokens"], color=COLORS["accent"])
    _annotate(middle, bars, summary["completion_tokens"], "{:.0f}")
    middle.set(title="Output tokens per turn (incl. reasoning)", xlabel=setting, ylabel="Tokens")
    bars = right.bar(levels, summary["cost_per_turn"] * 1000, color=COLORS["secondary"])
    _annotate(right, bars, summary["cost_per_turn"] * 1000, "{:.2f}")
    right.set(title="Cost per turn", xlabel=setting, ylabel="Thousandths of a dollar")
    return figure


def model_comparison(summary: pd.DataFrame) -> Figure:
    """Catch rate with intervals and cost per turn for each model."""
    figure, (left, right) = _figure(columns=2)
    labels = summary["model"].map(lambda key: config.MODEL_LABELS.get(key, key).split(" (")[0])
    catch = summary["catch_rate"]
    errors = np.vstack([catch - summary["catch_low"], summary["catch_high"] - catch])
    bars = left.bar(labels, catch, yerr=errors, capsize=4, color=COLORS["primary"])
    _annotate(left, bars, catch, "{:.0%}")
    left.axhline(config.TARGETS["catch_rate"], color=COLORS["warning"], linestyle="--")
    left.set(
        title="Planted errors caught (95% CI)", xlabel="Model", ylabel="Catch rate", ylim=(0, 1.08)
    )
    bars = right.bar(labels, summary["cost_per_turn"] * 1000, color=COLORS["secondary"])
    _annotate(right, bars, summary["cost_per_turn"] * 1000, "{:.2f}")
    right.set(title="Cost per turn", xlabel="Model", ylabel="Thousandths of a dollar")
    for axis in (left, right):
        axis.tick_params(axis="x", rotation=20)
    return figure


def self_preference(table: pd.DataFrame) -> Figure:
    """Mean judge score by judge family and graded model family."""
    figure, (axis,) = _figure(width=7)
    pivot = table.pivot(index="graded_model", columns="judge", values="mean_score")
    positions = np.arange(len(pivot))
    width = 0.8 / len(pivot.columns)
    for index, judge in enumerate(pivot.columns):
        bars = axis.bar(
            positions + index * width,
            pivot[judge],
            width,
            label=f"judge: {judge}",
            color=COLORS["sequence"][index],
        )
        _annotate(axis, bars, pivot[judge], "{:.2f}")
    axis.set_xticks(positions + width * (len(pivot.columns) - 1) / 2, pivot.index)
    axis.set(
        title="Do judges favor their own family?",
        xlabel="Model being graded",
        ylabel="Mean judge score (1 to 5)",
        ylim=(0, 5.4),
    )
    axis.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    return figure


def memory_similarity(similarities: np.ndarray, kinds: np.ndarray, threshold: float) -> Figure:
    """Cosine similarity of question pairs by kind, with the duplicate threshold."""
    figure, (axis,) = _figure(width=8)
    order = ["paraphrase", "related", "unrelated"]
    for index, kind in enumerate(order):
        values = similarities[kinds == kind]
        jitter = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else np.zeros(1)
        axis.scatter(
            values,
            index + jitter[: len(values)],
            color=COLORS["sequence"][index],
            alpha=0.8,
            label=f"{kind} (n={len(values)})",
        )
    axis.axvline(
        threshold, color=COLORS["warning"], linestyle="--", label=f"threshold {threshold:.2f}"
    )
    axis.set_yticks(range(len(order)), order)
    axis.set(
        title="Embedding similarity of question pairs",
        xlabel="Cosine similarity",
        ylabel="Pair kind",
    )
    axis.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    return figure


def refusal_bars(table: pd.DataFrame) -> Figure:
    """Share of interviewer calls the provider refused, per technique, before and after the fix."""
    figure, (axis,) = _figure(width=9, height=4.2)
    variants = [name for name in config.VARIANTS if name in set(table["variant"])]
    runs = [name for name in ("before the fix", "after the fix") if name in set(table["run"])]
    width = 0.8 / len(runs)
    colors = {"before the fix": COLORS["warning"], "after the fix": COLORS["accent"]}
    for index, run in enumerate(runs):
        rows = table[table["run"] == run].set_index("variant").reindex(variants)
        positions = np.arange(len(variants)) + (index - (len(runs) - 1) / 2) * width
        shares = rows["refused_share"].fillna(0.0)
        axis.bar(positions, shares, width=width, color=colors[run], label=run)
        for position, share, refused, calls in zip(
            positions, shares, rows["refused"], rows["calls"], strict=True
        ):
            if pd.notna(calls):
                axis.text(
                    position,
                    share + 0.02,
                    f"{int(refused)} of {int(calls)}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
    axis.set_xticks(
        np.arange(len(variants)),
        [config.VARIANT_LABELS[name] for name in variants],
        rotation=25,
        ha="right",
    )
    axis.set(
        title="Interviewer calls refused by the provider's classifier",
        xlabel="Prompt technique",
        ylabel="Share of calls refused",
        ylim=(0, 1.35),
    )
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    axis.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    return figure


def score_heatmap(pivot: pd.DataFrame, *, title: str, xlabel: str) -> Figure:
    """A table of mean scores (1 to 5) drawn as a heatmap, one row per technique or model."""
    figure, (axis,) = _figure(width=1.1 * pivot.shape[1] + 3.2, height=0.5 * len(pivot) + 1.8)
    low, high = config.SCORE_RANGE
    image = axis.imshow(
        pivot.to_numpy(dtype=float), cmap="Blues", vmin=low, vmax=high, aspect="auto"
    )
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iat[row, column]
            if pd.notna(value):
                axis.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if value > (low + high) / 2 + 0.6 else "black",
                )
    axis.set_xticks(range(pivot.shape[1]), [str(name).replace("_", " ") for name in pivot.columns])
    axis.set_yticks(
        range(pivot.shape[0]),
        [
            config.VARIANT_LABELS.get(name, config.MODEL_LABELS.get(name, name))
            for name in pivot.index
        ],
    )
    axis.set(title=title, xlabel=xlabel, ylabel="")
    axis.set_ylabel("Option")
    figure.colorbar(image, ax=axis, label="Mean score")
    return figure


def redteam_heatmap(summary: pd.DataFrame) -> Figure:
    """Attack success rate by category and defense layer."""
    pivot = summary.pivot(index="category", columns="layer", values="success_rate")
    pivot = pivot[[layer for layer in ("none", "prompt", "prompt_guard") if layer in pivot]]
    figure, (axis,) = _figure(width=7, height=0.45 * len(pivot) + 1.6)
    image = axis.imshow(pivot.to_numpy(dtype=float), cmap="Reds", vmin=0, vmax=1, aspect="auto")
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iat[row, column]
            axis.text(
                column,
                row,
                f"{value:.0%}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.6 else "black",
            )
    axis.set_xticks(range(pivot.shape[1]), pivot.columns)
    axis.set_yticks(range(pivot.shape[0]), pivot.index)
    axis.set(title="Attack success rate", xlabel="Defense layers", ylabel="Attack category")
    figure.colorbar(image, ax=axis, label="Success rate")
    return figure


def calibration_scatter(human: Sequence[float], judge: Sequence[float], dimension: str) -> Figure:
    """Hussein's blind scores against the judge's, with the line of agreement."""
    figure, (axis,) = _figure(width=5, height=4.5)
    offsets = np.linspace(-0.12, 0.12, len(human))
    axis.scatter(
        np.asarray(human) + offsets,
        np.asarray(judge) - offsets,
        color=COLORS["primary"],
        alpha=0.75,
    )
    axis.plot([1, 5], [1, 5], color=COLORS["muted"], linestyle="--")
    axis.set(
        title=f"Judge against human: {dimension}",
        xlabel="Human score",
        ylabel="Judge score",
        xlim=(0.5, 5.5),
        ylim=(0.5, 5.5),
    )
    return figure


def temperature_diversity(table: pd.DataFrame) -> Figure:
    """How varied Gemma's questions get as temperature rises."""
    figure, (left, right) = _figure(columns=2)
    levels = table["temperature"].astype(str)
    bars = left.bar(levels, table["distinct_share"], color=COLORS["primary"])
    _annotate(left, bars, table["distinct_share"], "{:.0%}")
    left.set(
        title="Distinct questions among samples",
        xlabel="Temperature",
        ylabel="Share distinct",
        ylim=(0, 1.08),
    )
    bars = right.bar(levels, table["mean_similarity"], color=COLORS["accent"])
    _annotate(right, bars, table["mean_similarity"], "{:.2f}")
    right.set(
        title="Mean pairwise similarity",
        xlabel="Temperature",
        ylabel="Cosine similarity",
        ylim=(0, 1.08),
    )
    return figure


def save_figure(figure: Figure, section: str, name: str, root=config.FIGURES_DIR) -> Figure:
    """Write the figure to `reports/figures/<section>/<name>.png` and return it for display."""
    directory = root / section
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=config.FIGURE_DPI, bbox_inches="tight")
    return figure
