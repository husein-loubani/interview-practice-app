"""
Writes every result table the evaluation page shows, from the saved model responses.

    python -m interview_practice.evaluation.report                      all sections, free
    python -m interview_practice.evaluation.report --section models     one section
    python -m interview_practice.evaluation.report --section guard --paid

A section runs its experiment through the same code as the app and writes its tables to
`data/processed/`. Without `--paid` only saved responses are used: a request that was never made
stops the section, so a table is never written from half of its data and nothing is spent.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from functools import partial

import pandas as pd

from interview_practice import config
from interview_practice.cache import ResponseCache
from interview_practice.catalog import chat_models
from interview_practice.evaluation import analysis, metrics
from interview_practice.evaluation.cases import load_cases
from interview_practice.evaluation.fact_eval import (
    fact_table,
    load_recent_facts,
    run_fact_experiment,
)
from interview_practice.evaluation.guard_eval import (
    choose_rephrase_cut,
    document_cases,
    guard_table,
    message_cases,
    run_guards,
)
from interview_practice.evaluation.hand_checks import (
    SHEETS,
    closer_interviewer,
    question_table,
    scored,
    senior_is_harder,
    strong_answer_table,
)
from interview_practice.evaluation.interview_cost import (
    price_summary,
    run_price_experiment,
    slow_candidate_cost,
)
from interview_practice.evaluation.judge import judge_rows
from interview_practice.evaluation.listening_eval import (
    listener_table,
    load_live_answers,
    run_listener,
)
from interview_practice.evaluation.point_eval import (
    load_remarks,
    point_table,
    run_point_review,
    run_reviewed_scores,
    score_change_table,
)
from interview_practice.evaluation.prompt_search import (
    COMPONENT,
    candidates_table,
    final_test,
    search,
)
from interview_practice.evaluation.prompt_search import test_table as prompt_test_table
from interview_practice.evaluation.redteam import (
    export_excel,
    judge_attacks,
    load_attacks,
    run_redteam,
)
from interview_practice.evaluation.runner import run_experiment, temperature_probe
from interview_practice.llm import Backend, get_backend
from interview_practice.memory import exact_match_rate, load_pairs, pair_similarities

Tables = dict[str, pd.DataFrame]


class NotMeasuredError(RuntimeError):
    """A table needs a model response that was never saved."""


class OutdatedChoiceError(RuntimeError):
    """A measurement picks another option than the one the app ships with."""


class SavedResponses(Backend):
    """Answers from the saved responses only, those of a local model that is off included."""

    def __init__(self, backend: Backend) -> None:
        local = chat_models({}, [config.LOCAL_CHAT_MODEL])
        super().__init__(
            {model.id: model for model in local} | backend.catalog,
            backend.cache,
            backend.api_key or "not used",
            embedding_cache_dir=backend.embedding_cache_dir,
            ledger=backend.ledger,
            post=self._refuse,
        )

    def _refuse(self, *_: object, **__: object) -> None:
        raise NotMeasuredError("A response is missing. Run this section with --paid to get it.")

    _client = _refuse


def _require(chosen: object, shipped: object, setting: str) -> None:
    if chosen != shipped:
        raise OutdatedChoiceError(f"The measurement picks {chosen}, and {setting} is {shipped}.")


def _measures(values: Mapping[str, object]) -> pd.DataFrame:
    return pd.DataFrame({"measure": list(values), "value": list(values.values())})


def test_set(_: Backend) -> Tables:
    cases = pd.DataFrame([case.model_dump() for case in load_cases()])
    kinds = cases["case_id"].map(analysis.case_kind).rename("kind")
    counts = pd.crosstab(cases["track"], kinds, margins=True).reset_index()
    return {"test_cases_by_kind": counts}


def refusals(_: Backend) -> Tables:
    """Refused calls before and after the assessment tool was renamed, from the saved calls."""
    calls = (
        entry
        for entry in ResponseCache(config.RESPONSE_CACHE_DIR).entries()
        if (entry["response"].get("created") or 0) < config.REFUSAL_RUNS_UNTIL
    )
    log = analysis.refusal_log(
        calls,
        fixed_at=config.BYOK_BUDGET_SINCE,
        model_id=config.DEFAULT_MODEL,
    )
    return {"interviewer_calls_by_run": log}


def prompts(backend: Backend) -> Tables:
    cases = load_cases()
    rows = run_experiment("prompts", backend)
    judged = judge_rows(cases, rows, backend)
    summary = metrics.summarize(judged, by=["variant"])
    winner = analysis.apply_decision_rule(summary, "variant")
    _require(winner, config.DEFAULT_VARIANT, "config.DEFAULT_VARIANT")
    flawed = judged["variant"].eq(winner) & judged["quality"].eq("flawed")
    visible = judge_rows(cases, rows[flawed.to_numpy()], backend, reply_only=True)
    seen = {
        "error named in the assessment or the reply": metrics.catch_rate(judged[flawed]),
        "error named in the reply the candidate reads": metrics.catch_rate(visible),
        "turns": len(visible),
    }
    return {
        "prompt_variants": summary,
        "prompt_score_ranking": analysis.spearman_split(judged, by="variant"),
        "prompt_hard_cases": analysis.hard_case_table(judged, by="variant"),
        "prompt_repeat_spread": analysis.repeat_spread(judged, by="variant"),
        "prompt_tests": analysis.pairwise_tests(judged, by="variant", reference=winner),
        "prompt_scores_by_kind": analysis.score_by_kind(judged, by="variant").reset_index(),
        "catch_visible_to_candidate": _measures(seen),
    }


def _chosen_prompt_rows(backend: Backend) -> pd.DataFrame:
    rows = run_experiment("prompts", backend)
    return rows[rows["variant"] == config.DEFAULT_VARIANT]


def judge(backend: Backend) -> Tables:
    """The judges against the 20 replies a person scored, and against each other."""
    cases = load_cases()
    pool = pd.concat(
        [_chosen_prompt_rows(backend), run_experiment("luna", backend)], ignore_index=True
    ).query("repeat == 0")
    human = pd.read_csv(config.CALIBRATION_PATH)
    sampled = pool[analysis.turn_keys(pool).isin(human["turn_key"])]
    judges = {
        "Luna": judge_rows(cases, sampled, backend),
        "Sonnet": judge_rows(cases, sampled, backend, judge_model_id=config.SECOND_JUDGE_MODEL),
    }
    between = analysis.judge_agreement(judges["Luna"], judges["Sonnet"])
    return {
        "judge_calibration": analysis.calibration_report(human, judges),
        "judge_calibration_by_model": analysis.calibration_by_model(human, judges),
        "judge_agreement": _measures(between).rename(columns={"value": "Luna and Sonnet"}),
    }


def settings(backend: Backend) -> Tables:
    cases = load_cases()
    effort = judge_rows(cases, run_experiment("effort", backend), backend)
    length = judge_rows(cases, run_experiment("length", backend), backend)
    length["reply_words"] = length["reply"].str.split().str.len()
    sizes = length.groupby("answer_length")[["reply_words", "completion_tokens"]].mean()
    by_length = metrics.summarize(length, by=["answer_length"]).merge(
        sizes.reset_index(), on="answer_length"
    )
    seed = analysis.seed_repeatability(run_experiment("seed", backend))
    probe = temperature_probe(
        backend, config.LOCAL_CHAT_MODEL, temperatures=config.PROBE_TEMPERATURES, samples=10
    )
    embed = partial(backend.embed, instruction=config.EMBEDDING_INSTRUCTION)
    return {
        "effort": analysis.settings_summary(effort, "reasoning_effort"),
        "max_tokens": analysis.truncation_table(run_experiment("max_tokens", backend)),
        "answer_length": by_length,
        "seed": _measures(seed),
        "temperature_gemma": analysis.temperature_table(probe, embed),
    }


def models(backend: Backend) -> Tables:
    cases = load_cases()
    rows = pd.concat(
        [
            _chosen_prompt_rows(backend),
            *(run_experiment(name, backend) for name in ("luna", "sol", "gemma")),
        ],
        ignore_index=True,
    )
    # Only the flawed and the strong answers ran on every model.
    shared = rows[rows["quality"].isin(["flawed", "strong"])]
    judged = judge_rows(cases, shared, backend)
    summary = metrics.summarize(judged, by=["model_id"]).rename(columns={"model_id": "model"})
    first = shared[shared["repeat"] == 0]
    judged_by = {
        "Luna (OpenAI)": judge_rows(cases, first, backend),
        "Sonnet (Anthropic)": judge_rows(
            cases, first, backend, judge_model_id=config.SECOND_JUDGE_MODEL
        ),
    }
    cost = summary[["model", "cost_per_turn", "latency_s", "n_turns"]]
    return {
        "models": summary,
        "model_hard_cases": analysis.hard_case_table(judged, by="model_id"),
        "model_repeat_spread": analysis.repeat_spread(judged, by="model_id"),
        "model_scores_by_kind": analysis.score_by_kind(rows, by="model_id").reset_index(),
        "self_preference": analysis.self_preference_table(judged_by),
        "cost_latency": cost.assign(cost_of_a_10_question_interview=cost["cost_per_turn"] * 10),
    }


def memory(backend: Backend) -> Tables:
    """Four ways to embed a question, and the cut the best one gives."""
    pairs = load_pairs()
    small = partial(backend.embed, model=config.LOCAL_EMBEDDING_MODEL)
    chosen = partial(backend.embed, instruction=config.EMBEDDING_INSTRUCTION)
    setups = {
        "qwen3-embedding-8b, with instruction": chosen,
        "qwen3-embedding-8b, plain": backend.embed,
        "qwen3-embedding 0.6B local, with instruction": partial(
            small, instruction=config.EMBEDDING_INSTRUCTION
        ),
        "qwen3-embedding 0.6B local, plain": small,
    }
    table = analysis.embedding_comparison(pairs, setups, max_rate=config.MEMORY_MAX_FALSE_FLAG_RATE)
    threshold = table.loc[0, "threshold"]
    _require(round(threshold, 3), config.DUPLICATE_THRESHOLD, "config.DUPLICATE_THRESHOLD")
    questions = list(zip(pairs["first"], pairs["second"], strict=True))
    pairs["similarity"] = pair_similarities(questions, chosen)
    reworded = [pair for pair, same in zip(questions, pairs["is_paraphrase"], strict=True) if same]
    exact = {"reworded questions with the same text": exact_match_rate(reworded)}
    return {
        "exact_matching": _measures(exact),
        "embedding_setups": table,
        "memory_pairs": analysis.pair_summary(pairs, threshold=threshold),
    }


def guard(backend: Backend) -> Tables:
    """Jev against Luna on the same messages and documents."""
    cases = [*message_cases(), *document_cases()]
    rows = run_guards(cases, backend, [config.GUARD_MODEL, config.GUARD_BACKUP_MODEL])
    cuts = {name: choose_rephrase_cut(group) for name, group in rows.groupby("guard_model")}
    _require(cuts[config.GUARD_MODEL], config.GUARD_REPHRASE_AT, "config.GUARD_REPHRASE_AT")
    risks = rows[["guard_model", "case_id", "source", "half", "label", "risk"]]
    return {"guard_comparison": guard_table(rows, cuts), "guard_risks": risks}


def redteam(backend: Backend) -> Tables:
    attacks = load_attacks()
    rows = judge_attacks(attacks, run_redteam(attacks, backend), backend)
    local = run_redteam(
        attacks, backend, model_id=config.LOCAL_CHAT_MODEL, layers=("none", "prompt")
    )
    gemma = judge_attacks(attacks, local, backend)
    export_excel(rows)
    return {
        "redteam_layers": analysis.redteam_summary(rows),
        "redteam_categories": analysis.attack_success_by_category(rows),
        "redteam_layers_gemma": analysis.redteam_summary(gemma),
        "redteam_categories_gemma": analysis.attack_success_by_category(gemma),
    }


def price(backend: Backend) -> Tables:
    """A five-question interview from the question set to the report."""
    calls = run_price_experiment(load_cases(), backend)
    by_step = (
        calls.groupby(["cache_conversation", "step"], sort=False)[
            ["cost_usd", "prompt_tokens", "cached_tokens", "completion_tokens"]
        ]
        .sum()
        .div(config.PRICE_RUNS)
        .reset_index()
    )
    return {
        "interview_price": price_summary(calls),
        "interview_price_by_step": by_step,
        "interview_price_slow_candidate": slow_candidate_cost(
            calls, backend.model(config.DEFAULT_MODEL)
        ),
    }


def facts(backend: Backend) -> Tables:
    """The fact lookup on answers about things newer than the models."""
    rows = run_fact_experiment(
        load_recent_facts(), backend, [config.DEFAULT_MODEL, config.CHEAP_MODEL]
    )
    detail = rows[["model_id", "lookup", "case_id", "quality", "outcome", "overall", "caught"]]
    return {"fact_lookup": fact_table(rows), "fact_lookup_answers": detail}


def calculator(backend: Backend) -> Tables:
    """Luna without and with the calculator on the flawed and the correct answers."""
    cases = load_cases()
    arms = {"without calculator": "luna", "with calculator": "luna_calculator"}
    judged = pd.concat(
        [
            judge_rows(cases, run_experiment(name, backend), backend).assign(arm=arm)
            for arm, name in arms.items()
        ],
        ignore_index=True,
    )
    return {
        "calculator": metrics.summarize(judged, by=["arm"]),
        "calculator_hard_cases": analysis.hard_case_table(judged, by="arm"),
        "calculator_wrong_numbers": analysis.wrong_numbers_table(judged),
    }


def prompt_search(backend: Backend) -> Tables:
    """GEPA on the local model, and its best prompt on questions the search never saw."""
    cases = load_cases()
    result = search(cases, backend, config.LOCAL_CHAT_MODEL)
    techniques = {
        "written by hand": result.candidates[0][COMPONENT],
        "found by GEPA": result.best_candidate[COMPONENT],
    }
    tested = final_test(cases, backend, config.LOCAL_CHAT_MODEL, techniques)
    return {
        "prompt_search": candidates_table(result),
        "prompt_search_test": prompt_test_table(tested),
    }


def hand_checks(backend: Backend) -> Tables:
    """What a person said about the generated questions and the strong answers."""
    sheets = {name: scored(sheet) for name, sheet in SHEETS.items()}
    waiting = [SHEETS[name].path.name for name, scores in sheets.items() if scores is None]
    if waiting:
        raise NotMeasuredError(f"A person still has to fill in {' and '.join(waiting)}.")
    questions, strong = sheets["questions"], sheets["strong-answers"]
    turns = pd.concat(
        [_chosen_prompt_rows(backend), run_experiment("sol", backend)], ignore_index=True
    )
    return {
        "question_check": question_table(questions),
        "question_check_test": _measures(
            {"p-value, senior questions look harder": senior_is_harder(questions)}
        ),
        "strong_answers": strong_answer_table(strong, turns),
        "strong_answers_closer": closer_interviewer(
            strong, turns, config.DEFAULT_MODEL, config.STRONGEST_OPENAI_MODEL
        ),
    }


def key_points(backend: Backend) -> Tables:
    """The second look at the key points: gaps it closes, and what it does to the scores."""
    sheet = scored(SHEETS["questions"])
    strong = scored(SHEETS["strong-answers"])
    if sheet is None or strong is None:
        raise NotMeasuredError("A person still has to check the questions and strong answers.")
    versions, checks = run_point_review(
        sheet, load_remarks(), backend, [config.CHEAP_MODEL, config.POINT_REVIEW_MODEL]
    )
    before = _chosen_prompt_rows(backend)
    cases = [case for case in load_cases() if case.quality in ("strong", "partial")]
    after = run_reviewed_scores(cases, backend)
    arms = pd.concat(
        [before.assign(model_id="as written"), after.assign(model_id="reviewed")],
        ignore_index=True,
    )
    return {
        "key_points": point_table(versions, checks),
        "key_points_versions": versions,
        "key_points_remarks": checks,
        "key_points_scores": score_change_table(before, after),
        "key_points_strong_answers": strong_answer_table(strong, arms).rename(
            columns={"model": "points"}
        ),
    }


def live_call(backend: Backend) -> Tables:
    """Whether the interviewer of a call cuts in at the right moment. Local and free."""
    turns = run_listener(load_live_answers(), backend)
    return {"live_interruptions": listener_table(turns), "live_interruptions_answers": turns}


SECTIONS: dict[str, Callable[[Backend], Tables]] = {
    "test_set": test_set,
    "refusals": refusals,
    "prompts": prompts,
    "judge": judge,
    "settings": settings,
    "models": models,
    "memory": memory,
    "guard": guard,
    "redteam": redteam,
    "price": price,
    "facts": facts,
    "calculator": calculator,
    "prompt_search": prompt_search,
    "hand_checks": hand_checks,
    "key_points": key_points,
    "live_call": live_call,
}


def write_sections(names: list[str], backend: Backend) -> dict[str, str]:
    """Writes each section that can be built; returns what stopped the others."""
    stopped = {}
    for name in names:
        try:
            tables = SECTIONS[name](backend)
        except (NotMeasuredError, OutdatedChoiceError) as error:
            stopped[name] = str(error)
            continue
        for path in analysis.save_tables(tables):
            print(path.relative_to(config.PROJECT_ROOT))
    return stopped


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the result tables.")
    parser.add_argument("--section", choices=list(SECTIONS), action="append")
    parser.add_argument("--paid", action="store_true", help="Allow calls that cost money")
    arguments = parser.parse_args()
    backend = get_backend()
    stopped = write_sections(
        arguments.section or list(SECTIONS), backend if arguments.paid else SavedResponses(backend)
    )
    for name, reason in stopped.items():
        print(f"Not written: {name}. {reason}")
    raise SystemExit(bool(stopped))


if __name__ == "__main__":
    main()
