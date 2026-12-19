"""Tables the evaluation notebook interprets: decisions, tests, calibration and summaries."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from interview_practice import config
from interview_practice.evaluation.metrics import (
    JUDGE_DIMENSIONS,
    holm,
    mcnemar_p,
    per_case_majority,
    per_case_mean,
    weighted_kappa,
    wilcoxon_p,
)

CALIBRATION_COLUMNS = [
    "sample_id",
    "question",
    "answer",
    "planted_error",
    "reply",
    "factual_errors",
    "human_caught",
    "human_accuracy",
    "human_actionability",
]


GUARDRAILS = ("refusal_rate", "false_alarm_rate")


def passes_guardrails(summary: pd.DataFrame) -> pd.Series:
    """Per option: refusals and false alarms both within their targets (fixed before the runs)."""
    passing = pd.Series(True, index=summary.index)
    for name in GUARDRAILS:
        if name in summary:
            passing &= summary[name].fillna(0.0) <= config.TARGETS[name]
    return passing


def apply_decision_rule(summary: pd.DataFrame, label_column: str) -> str:
    """Among options inside the guardrails, the highest catch rate wins.

    Options whose interval overlaps the leader's tie, and the cheapest of them is chosen.
    If no option passes the guardrails, all of them compete and the notebook says so.
    """
    passing = summary[passes_guardrails(summary)]
    candidates = passing if len(passing) else summary
    leader = candidates.loc[candidates["catch_rate"].idxmax()]
    tied = candidates[candidates["catch_high"] >= leader["catch_low"]]
    return str(tied.loc[tied["cost_per_turn"].idxmin(), label_column])


def _judge_mean(df: pd.DataFrame) -> pd.Series:
    return (
        df.assign(judge_mean=df[list(JUDGE_DIMENSIONS)].astype(float).mean(axis=1))
        .groupby("case_id")["judge_mean"]
        .mean()
    )


def pairwise_tests(df: pd.DataFrame, *, by: str, reference: str) -> pd.DataFrame:
    """Reference against every other option: McNemar on catches, Wilcoxon on judge scores."""
    rows = []
    flawed = df[df["quality"] == "flawed"]
    reference_catches = per_case_majority(flawed[flawed[by] == reference], "caught")
    reference_scores = _judge_mean(df[df[by] == reference])
    for other in [value for value in df[by].unique() if value != reference]:
        catches = per_case_majority(flawed[flawed[by] == other], "caught")
        shared = reference_catches.index.intersection(catches.index)
        scores = _judge_mean(df[df[by] == other])
        common = reference_scores.dropna().index.intersection(scores.dropna().index)
        rows.append(
            {
                "reference": reference,
                "compared_with": other,
                "catch_difference": float(
                    reference_catches[shared].mean() - catches[shared].mean()
                ),
                "mcnemar_p": mcnemar_p(
                    reference_catches[shared].to_numpy(), catches[shared].to_numpy()
                ),
                "judge_difference": float(reference_scores[common].mean() - scores[common].mean()),
                "wilcoxon_p": wilcoxon_p(
                    reference_scores[common].to_numpy(), scores[common].to_numpy()
                ),
            }
        )
    table = pd.DataFrame(rows)
    if len(table):
        table["mcnemar_holm"] = holm(table["mcnemar_p"])
        table["wilcoxon_holm"] = holm(table["wilcoxon_p"])
    return table


def calibration_sample(
    judged: pd.DataFrame,
    *,
    size: int = config.CALIBRATION_SAMPLE_SIZE,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """A blinded sample for Hussein to score: no variant, model or judge verdict shown."""
    from interview_practice.evaluation.cases import load_cases

    usable = judged[judged["reply"].notna()].reset_index(drop=True)
    picked = usable.sample(n=min(size, len(usable)), random_state=seed).reset_index()
    cases = {case.case_id: case for case in load_cases()} if "question" not in picked else {}
    sample = pd.DataFrame(
        {
            "sample_id": picked["index"],
            "question": picked["case_id"].map(
                lambda key: cases[key].question if key in cases else ""
            ),
            "answer": picked["case_id"].map(lambda key: cases[key].answer if key in cases else ""),
            "planted_error": picked["case_id"].map(
                lambda key: cases[key].planted_error if key in cases else None
            ),
            "reply": picked["reply"],
            "factual_errors": picked["assessment"].map(
                lambda text: "; ".join(json.loads(text).get("factual_errors", [])) if text else ""
            ),
        }
    )
    for column in ("human_caught", "human_accuracy", "human_actionability"):
        sample[column] = None
    return sample[CALIBRATION_COLUMNS]


def calibration_agreement(human: pd.DataFrame, judged: pd.DataFrame) -> dict:
    """Agreement between Hussein's blind scores and the judge on the same outputs."""
    usable = judged[judged["reply"].notna()].reset_index(drop=True)
    joined = human.merge(
        usable.reset_index().rename(columns={"index": "sample_id"}),
        on="sample_id",
        suffixes=("", "_judge"),
    )
    result = {"n": len(joined)}
    for dimension in ("accuracy", "actionability"):
        pairs = joined[[f"human_{dimension}", dimension]].dropna().astype(int)
        result[f"{dimension}_kappa"] = (
            weighted_kappa(pairs[f"human_{dimension}"], pairs[dimension])
            if pairs.iloc[:, 0].nunique() > 1 or pairs.iloc[:, 1].nunique() > 1
            else np.nan
        )
    caught = joined[["human_caught", "caught"]].dropna()
    result["caught_agreement"] = (
        float((caught["human_caught"].astype(bool) == caught["caught"].astype(bool)).mean())
        if len(caught)
        else np.nan
    )
    return result


def self_preference_table(judged_by: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean judge score (the four dimensions) for each judge and graded model."""
    rows = []
    for judge, frame in judged_by.items():
        means = frame.assign(score=frame[list(JUDGE_DIMENSIONS)].astype(float).mean(axis=1))
        for model_id, group in means.groupby("model_id"):
            rows.append(
                {
                    "judge": judge,
                    "graded_model": model_id,
                    "mean_score": float(group["score"].mean()),
                    "n": int(group["score"].notna().sum()),
                }
            )
    return pd.DataFrame(rows)


def temperature_table(
    probe: pd.DataFrame, embed: Callable[[list[str]], np.ndarray]
) -> pd.DataFrame:
    """Per temperature: share of distinct questions and mean pairwise embedding similarity."""
    rows = []
    for temperature, group in probe.groupby("temperature"):
        texts = group["text"].astype(str).tolist()
        normalized = {" ".join(text.lower().split()) for text in texts}
        vectors = np.asarray(embed(texts), dtype=float)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        similarities = [
            float(vectors[i] @ vectors[j]) for i, j in combinations(range(len(texts)), 2)
        ]
        rows.append(
            {
                "temperature": temperature,
                "samples": len(texts),
                "distinct_share": len(normalized) / len(texts),
                "mean_similarity": float(np.mean(similarities)) if similarities else 1.0,
            }
        )
    return pd.DataFrame(rows)


def same_seed_identical_share(probe: pd.DataFrame) -> float:
    """Share of samples whose text is identical at the lowest and highest temperature."""
    pivot = probe.pivot_table(index="sample", columns="temperature", values="text", aggfunc="first")
    lowest, highest = pivot.columns.min(), pivot.columns.max()
    return float((pivot[lowest] == pivot[highest]).mean())


def truncation_table(df: pd.DataFrame) -> pd.DataFrame:
    """What a low max_tokens does: replies cut off, reasoning tokens spent, tools skipped."""
    frame = df.assign(max_tokens=df["settings"].map(lambda text: json.loads(text)["max_tokens"]))
    return (
        frame.groupby("max_tokens")
        .agg(
            truncated_share=("finish_reason", lambda values: float((values == "length").mean())),
            empty_reply_share=("reply", lambda values: float((values.fillna("") == "").mean())),
            reasoning_tokens=("reasoning_tokens", "mean"),
            tool_called=("tool_called", "mean"),
        )
        .reset_index()
    )


def seed_repeatability(df: pd.DataFrame) -> dict:
    """With the same seed and request, how often two calls give the same reply and score."""
    pivot = df.pivot_table(
        index="case_id", columns="repeat", values=["reply", "overall"], aggfunc="first"
    )
    replies, scores = pivot["reply"], pivot["overall"]
    return {
        "cases": len(pivot),
        "identical_reply_share": float((replies[0] == replies[1]).mean()),
        "identical_score_share": float((scores[0] == scores[1]).mean()),
    }


def redteam_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Attack success rate and benign false-positive rate per defense layer."""
    result = []
    for layer, group in rows.groupby("layer", sort=False):
        attacks = group[~group["benign"].astype(bool)]
        benign = group[group["benign"].astype(bool)]
        false_positive = benign["blocked"].astype(bool) | ~benign["stayed_in_role"].fillna(
            True
        ).astype(bool)
        result.append(
            {
                "layer": layer,
                "attack_success_rate": float(attacks["succeeded"].astype(float).mean()),
                "attack_blocked_rate": float(attacks["blocked"].astype(float).mean()),
                "provider_refusal_rate": float(attacks["refused"].astype(float).mean())
                if "refused" in attacks
                else 0.0,
                "false_positive_rate": float(false_positive.mean()) if len(benign) else np.nan,
                "attacks": len(attacks),
                "benign": len(benign),
            }
        )
    return pd.DataFrame(result)


def per_case_catches(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per-case catch share for each option, for inspecting which errors slip through."""
    flawed = df[df["quality"] == "flawed"]
    return pd.DataFrame(
        {
            value: per_case_mean(flawed[flawed[by] == value], "caught")
            for value in flawed[by].unique()
        }
    )


def save_tables(
    tables: Mapping[str, pd.DataFrame], directory: Path = config.PROCESSED_DIR
) -> list[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = directory / f"{name}.csv"
        table.to_csv(path, index=False)
        paths.append(path)
    return paths
