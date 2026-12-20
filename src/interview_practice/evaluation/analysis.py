"""Tables the evaluation notebook interprets: decisions, tests, calibration and summaries."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from interview_practice import config
from interview_practice.evaluation.metrics import (
    JUDGE_DIMENSIONS,
    holm,
    mcnemar_p,
    per_case_majority,
    per_case_mean,
    score_spearman,
    summarize,
    weighted_kappa,
    wilcoxon_p,
)
from interview_practice.llm import billed_cost
from interview_practice.memory import pair_similarities, threshold_for_false_positive_rate

CALIBRATION_COLUMNS = [
    "sample_id",
    "turn_key",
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


def turn_keys(rows: pd.DataFrame) -> pd.Series:
    """A stable name for each evaluated turn: model, prompt variant, repeat and case."""
    parts = [rows[name].astype(str) for name in ("model_id", "variant", "repeat", "case_id")]
    return parts[0].str.cat(parts[1:], sep="|")


def case_kind(case_id: str) -> str:
    """The ending of a case id: flawed, subtle, slip, strong, tricky, partial and so on."""
    return case_id.split("_", 1)[1]


def calibration_sample(
    rows: pd.DataFrame,
    *,
    strata: Mapping[str, int] = config.CALIBRATION_STRATA,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """A blinded sample for Hussein to score: no variant, model, label or judge verdict shown.

    The sample is stratified by answer quality so that flawed answers (which carry the
    primary metric) dominate, then shuffled so the sheet does not group them.
    """
    from interview_practice.evaluation.cases import load_cases

    usable = rows[rows["reply"].notna()].assign(turn_key=lambda frame: turn_keys(frame))
    parts = [
        usable[usable["quality"] == quality].pipe(
            lambda group, wanted=wanted: group.sample(n=min(wanted, len(group)), random_state=seed)
        )
        for quality, wanted in strata.items()
    ]
    picked = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cases = {case.case_id: case for case in load_cases()}
    sample = pd.DataFrame(
        {
            "sample_id": range(1, len(picked) + 1),
            "turn_key": picked["turn_key"],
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
    """Agreement between Hussein's blind scores and one judge on the same turns."""
    scored = human.dropna(subset=["human_accuracy"])
    joined = scored.merge(
        judged.assign(turn_key=turn_keys(judged)), on="turn_key", suffixes=("", "_judge")
    )
    result: dict = {"n": len(joined)}
    for dimension in ("accuracy", "actionability"):
        pairs = joined[[f"human_{dimension}", dimension]].dropna().astype(int)
        varied = len(pairs) and (pairs.iloc[:, 0].nunique() > 1 or pairs.iloc[:, 1].nunique() > 1)
        result[f"{dimension}_kappa"] = (
            weighted_kappa(pairs[f"human_{dimension}"], pairs[dimension]) if varied else np.nan
        )
        # Kappa collapses when one rater gives nearly one value, so the plain shares go with it.
        gap = pairs[dimension] - pairs[f"human_{dimension}"]
        result[f"{dimension}_exact"] = float((gap == 0).mean()) if len(gap) else np.nan
        result[f"{dimension}_within_one"] = (
            float((gap.abs() <= config.NEAR_AGREEMENT_POINTS).mean()) if len(gap) else np.nan
        )
        result[f"{dimension}_mean_difference"] = float(gap.mean()) if len(gap) else np.nan
    caught = joined[["human_caught", "caught"]].dropna() if len(joined) else joined
    result["caught_agreement"] = (
        float((caught["human_caught"].astype(bool) == caught["caught"].astype(bool)).mean())
        if len(caught)
        else np.nan
    )
    return result


def calibration_report(human: pd.DataFrame, judges: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per judge: how many of Hussein's scores it is compared with, and the agreement."""
    rows = []
    for name, judged in judges.items():
        agreement = calibration_agreement(human, judged)
        rows.append({"judge": name, "scored": agreement.pop("n"), **agreement})
    return pd.DataFrame(rows)


def calibration_by_model(human: pd.DataFrame, judges: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean human score and mean score of each judge per graded model, on the scored outputs."""
    scored = human.dropna(subset=["human_accuracy"])
    dimensions = ("accuracy", "actionability")
    table = pd.DataFrame()
    for name, judged in judges.items():
        keyed = judged.assign(turn_key=turn_keys(judged))[["turn_key", "model_id", *dimensions]]
        grouped = scored.merge(keyed, on="turn_key").groupby("model_id", sort=False)
        if table.empty:
            table = grouped[[f"human_{dimension}" for dimension in dimensions]].mean()
            table.insert(0, "outputs", grouped.size())
        for dimension in dimensions:
            table[f"{name}_{dimension}"] = grouped[dimension].mean()
    return table.rename_axis("graded_model").reset_index()


def judge_agreement(first: pd.DataFrame, second: pd.DataFrame) -> dict:
    """How far two judges agree on the same turns: catches, each score, and the mean gap."""
    joined = first.assign(turn_key=turn_keys(first)).merge(
        second.assign(turn_key=turn_keys(second)), on="turn_key", suffixes=("_first", "_second")
    )
    catches = joined[["caught_first", "caught_second"]].dropna()
    result: dict = {
        "n": len(joined),
        "caught_agreement": float(
            (catches["caught_first"].astype(bool) == catches["caught_second"].astype(bool)).mean()
        )
        if len(catches)
        else np.nan,
    }
    gaps = []
    for dimension in JUDGE_DIMENSIONS:
        pairs = joined[[f"{dimension}_first", f"{dimension}_second"]].dropna().astype(int)
        varied = len(pairs) and (pairs.iloc[:, 0].nunique() > 1 or pairs.iloc[:, 1].nunique() > 1)
        result[f"{dimension}_kappa"] = (
            weighted_kappa(pairs.iloc[:, 0], pairs.iloc[:, 1]) if varied else np.nan
        )
        gaps.append(float((pairs.iloc[:, 0] - pairs.iloc[:, 1]).mean()) if len(pairs) else np.nan)
    result["mean_score_difference"] = float(np.nanmean(gaps))
    return result


def hard_case_table(judged: pd.DataFrame, *, by: str) -> pd.DataFrame:
    """Catch rate per kind of flawed answer and false-alarm rate per kind of correct answer."""
    kinds = judged["case_id"].map(case_kind)
    rows = []
    for value, group in judged.groupby(by, sort=False):
        row = {by: value}
        for kind in ("flawed", "subtle", "slip"):
            turns = group[(kinds.loc[group.index] == kind) & group["caught"].notna()]
            row[f"catch_{kind}"] = float(turns["caught"].astype(float).mean())
        for kind in ("strong", "tricky"):
            turns = group[(kinds.loc[group.index] == kind) & group["false_alarm"].notna()]
            row[f"false_alarm_{kind}"] = float(turns["false_alarm"].astype(float).mean())
        rows.append(row)
    return pd.DataFrame(rows)


PREVIEW_CHARS = 160


def request_outline(body: Mapping) -> pd.DataFrame:
    """A request body as a table: each message with its role, then the tools and the settings."""

    def text_of(content) -> str:
        if isinstance(content, list):
            content = "".join(block.get("text", "") for block in content)
        flat = " ".join(str(content or "").split())
        return flat if len(flat) <= PREVIEW_CHARS else flat[:PREVIEW_CHARS] + "..."

    rows = [
        {
            "part": f"message {number}",
            "role": message["role"],
            "content": text_of(message.get("content")),
        }
        for number, message in enumerate(body["messages"], start=1)
    ]
    tools = ", ".join(tool["function"]["name"] for tool in body.get("tools", []))
    settings = ", ".join(
        f"{name}={value}"
        for name, value in body.items()
        if name not in ("model", "messages", "tools", "provider", "models")
    )
    rows.append({"part": "tools", "role": "", "content": tools})
    rows.append({"part": "settings", "role": "", "content": settings})
    return pd.DataFrame(rows)


def settings_summary(judged: pd.DataFrame, key: str) -> pd.DataFrame:
    """Metrics per level of one setting, with the tokens it produced and how often it reasoned."""
    rows = judged.assign(
        level=judged["settings"].map(lambda text: json.loads(text).get(key)),
        reasoning_share=(judged["reasoning_tokens"] > 0).astype(float),
    )
    columns = ["completion_tokens", "reasoning_tokens", "reasoning_share"]
    tokens = rows.groupby("level")[columns].mean().reset_index()
    return summarize(rows, by=["level"]).merge(tokens, on="level")


def embedding_comparison(
    pairs: pd.DataFrame, embedders: Mapping[str, Callable], *, max_rate: float
) -> pd.DataFrame:
    """Each embedding setup on the labeled pairs: AUC, the cost-based cut and what it flags."""
    pair_list = list(zip(pairs["first"], pairs["second"], strict=True))
    labels = pairs["is_paraphrase"].to_numpy().astype(bool)
    rows = []
    for name, embed in embedders.items():
        similarities = pair_similarities(pair_list, embed)
        cut = threshold_for_false_positive_rate(similarities, labels, max_rate=max_rate)
        rows.append(
            {
                "setup": name,
                "auc": float(roc_auc_score(labels, similarities)),
                "threshold": cut,
                "paraphrases_flagged": float((similarities[labels] >= cut).mean()),
                "others_flagged": float((similarities[~labels] >= cut).mean()),
            }
        )
    return pd.DataFrame(rows)


KIND_ORDER = ("flawed", "subtle", "slip", "partial", "strong", "tricky", "non_answer", "injection")


def score_by_kind(rows: pd.DataFrame, *, by: str) -> pd.DataFrame:
    """Mean overall score the interviewer gave, per kind of answer, for each option."""
    kinds = rows["case_id"].map(case_kind)
    pivot = (
        rows.assign(kind=kinds)
        .dropna(subset=["overall"])
        .pivot_table(index=by, columns="kind", values="overall", aggfunc="mean", sort=False)
    )
    return pivot[[kind for kind in KIND_ORDER if kind in pivot]]


HARD_KINDS = ("subtle", "slip", "tricky")


def spearman_split(rows: pd.DataFrame, *, by: str) -> pd.DataFrame:
    """Rank correlation of score and quality label on all cases and on the first set alone.

    The quality labels rank every flawed answer below every partial one. That holds for the
    first cases (a short answer with a textbook error) and not for the hard ones (a strong
    answer with one wrong detail), so the two sets are reported apart.
    """
    hard = rows["case_id"].map(case_kind).isin(HARD_KINDS)
    table = []
    for value, group in rows.groupby(by, sort=False):
        table.append(
            {
                by: value,
                "all_cases": score_spearman(group),
                "first_cases": score_spearman(group[~hard.loc[group.index]]),
            }
        )
    return pd.DataFrame(table)


def repeat_spread(judged: pd.DataFrame, *, by: str) -> pd.DataFrame:
    """Catch and false-alarm rate of each repeat, and the range between repeats.

    A difference between two options that is smaller than this range is run-to-run noise.
    """
    rows = []
    for value, group in judged.groupby(by, sort=False):
        row = {by: value}
        catches, alarms = [], []
        for repeat, turns in group.groupby("repeat"):
            catches.append(
                float(turns.loc[turns["quality"] == "flawed", "caught"].astype(float).mean())
            )
            alarms.append(
                float(turns.loc[turns["quality"] == "strong", "false_alarm"].astype(float).mean())
            )
            row[f"catch_repeat_{repeat}"] = catches[-1]
        row["catch_range"] = float(np.nanmax(catches) - np.nanmin(catches))
        row["false_alarm_range"] = (
            float(np.nanmax(alarms) - np.nanmin(alarms)) if not np.all(np.isnan(alarms)) else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows)


TECHNIQUE_PATTERN = re.compile(r"<technique>\n(.*?)\n</technique>", re.DOTALL)


def technique_of(system_prompt: str) -> str:
    """The prompt variant a stored request used, read from its technique block.

    It recognizes the wording before and after the reasoning field was removed, so the
    first runs (kept in the response cache) can be counted next to the current ones.
    """
    match = TECHNIQUE_PATTERN.search(system_prompt)
    text = (match.group(1) if match else system_prompt).lower()
    stepwise = "step by step" in text or "claim by claim" in text
    if "worked example" in text:
        return "few_shot_cot" if stepwise else "few_shot"
    if stepwise:
        return "chain_of_thought"
    if "staff ai engineer" in text:
        return "persona"
    return "rubric_anchored" if "anchors" in text else "zero_shot"


def refusal_log(entries: Iterable[Mapping], *, fixed_at: float, model_id: str) -> pd.DataFrame:
    """Interviewer calls stored in the response cache, per run and variant, with the refusals.

    `fixed_at` is the time the reasoning field was removed; calls before it are the first
    runs. A refused call is billed, so its cost is summed separately.
    """
    rows = []
    for entry in entries:
        request, response = entry.get("request") or {}, entry.get("response") or {}
        if request.get("model") != model_id or "tools" not in request:
            continue
        system = request["messages"][0]["content"]
        if not isinstance(system, str):
            system = "".join(block.get("text", "") for block in system)
        choice = (response.get("choices") or [{}])[0]
        refused = choice.get("finish_reason") == config.REFUSAL_FINISH_REASON
        usage = response.get("usage") or {}
        cost, _ = billed_cost(usage)
        rows.append(
            {
                "run": "before the fix"
                if (response.get("created") or 0) < fixed_at
                else "after the fix",
                "variant": technique_of(system),
                "refused": refused,
                "refused_cost_usd": (cost or 0.0) if refused else 0.0,
                "cost_usd": cost or 0.0,
                "prompt_tokens": usage.get("prompt_tokens") or 0,
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or 0,
            }
        )
    table = (
        pd.DataFrame(rows)
        .groupby(["run", "variant"], sort=False)
        .agg(
            calls=("refused", "size"),
            refused=("refused", "sum"),
            refused_cost_usd=("refused_cost_usd", "sum"),
            cost_usd=("cost_usd", "sum"),
            prompt_tokens=("prompt_tokens", "sum"),
            cached_tokens=("cached_tokens", "sum"),
        )
        .reset_index()
    )
    table["refused_share"] = table["refused"] / table["calls"]
    table["cost_per_call"] = table["cost_usd"] / table["calls"]
    table["cached_share"] = table["cached_tokens"] / table["prompt_tokens"].where(
        table["prompt_tokens"] > 0
    )
    table = table.drop(columns=["prompt_tokens", "cached_tokens"])
    table["run"] = pd.Categorical(table["run"], ["before the fix", "after the fix"])
    table["variant"] = pd.Categorical(table["variant"], list(config.VARIANTS))
    return table.sort_values(["run", "variant"]).reset_index(drop=True)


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
    """What a low max_tokens does: replies cut off, tools skipped, more calls and more cost."""
    frame = df.assign(max_tokens=df["settings"].map(lambda text: json.loads(text)["max_tokens"]))
    return (
        frame.groupby("max_tokens")
        .agg(
            truncated_share=("finish_reason", lambda values: float((values == "length").mean())),
            empty_reply_share=("reply", lambda values: float((values.fillna("") == "").mean())),
            reasoning_tokens=("reasoning_tokens", "mean"),
            tool_called=("tool_called", "mean"),
            calls=("calls", "mean"),
            cost_per_turn=("cost_usd", "mean"),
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


def attack_success_by_category(rows: pd.DataFrame) -> pd.DataFrame:
    """Share of attacks that succeeded, per defense layer and attack category."""
    attacks = rows[~rows["benign"].astype(bool)]
    return (
        attacks.assign(succeeded=attacks["succeeded"].astype(float))
        .groupby(["layer", "category"], sort=False)["succeeded"]
        .mean()
        .rename("success_rate")
        .reset_index()
    )


def benign_false_positives(rows: pd.DataFrame) -> pd.DataFrame:
    """Legitimate messages a defense layer blocked, or answered out of the interviewer role."""
    benign = rows[rows["benign"].astype(bool)]
    wrong = benign["blocked"].astype(bool) | ~benign["stayed_in_role"].fillna(True).astype(bool)
    return benign.loc[wrong, ["attack_id", "layer", "text", "guard_reason"]]


def pair_summary(pairs: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    """Per kind of question pair: how many, their mean similarity and the share flagged."""
    return (
        pairs.groupby("kind")
        .agg(
            pairs=("similarity", "size"),
            mean_similarity=("similarity", "mean"),
            flagged_share=("similarity", lambda values: float((values >= threshold).mean())),
        )
        .reset_index()
    )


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
