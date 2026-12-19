"""
Run the evaluation grid through the same code path as the app.

Each evaluated turn builds a one-question session with `single_turn_session`
and sends the case's answer through `submit_answer`, so the prompt, tools,
validation and retries are exactly the app's. The grid runs in threads, stops
scheduling new work once uncached OpenRouter spend passes the budget, and every
call is cached, so a rerun (or a resumed run) costs nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.cases import (
    EvalCase,
    case_question,
    context_for,
    load_cases,
    next_question,
)
from interview_practice.evaluation.judge import judge_rows
from interview_practice.evaluation.metrics import summarize
from interview_practice.interview import single_turn_session, submit_answer
from interview_practice.llm import (
    Backend,
    LLMError,
    LLMResult,
    ModelRefusedError,
    SpendCapError,
    build_request,
    get_backend,
)
from interview_practice.schemas import StructuredOutputError

SUBSET_QUALITIES = ("flawed", "strong")
RUN_SETTINGS = {"reasoning_effort": "low", "max_tokens": 2000}
EXPERIMENTS = {
    "prompts": {
        "variants": list(config.VARIANTS),
        "models": [config.DEFAULT_MODEL],
        "settings": [RUN_SETTINGS],
        "repeats": config.REPEATS,
        "subset": None,
    },
    "prompts_claude": {
        "variants": list(config.VARIANTS),
        "models": [config.JUDGE_MODEL],
        "settings": [RUN_SETTINGS],
        "repeats": config.REPEATS,
        "subset": None,
    },
    "effort": {
        "variants": None,
        "models": [config.DEFAULT_MODEL],
        "settings": [
            {"reasoning_effort": effort, "max_tokens": 2000} for effort in config.REASONING_EFFORTS
        ],
        "repeats": config.REPEATS,
        "subset": SUBSET_QUALITIES,
    },
    "verbosity": {
        "variants": None,
        "models": [config.DEFAULT_MODEL],
        "settings": [{**RUN_SETTINGS, "verbosity": level} for level in config.VERBOSITY_LEVELS],
        "repeats": config.REPEATS,
        "subset": SUBSET_QUALITIES,
    },
    "max_tokens": {
        "variants": None,
        "models": [config.DEFAULT_MODEL],
        "settings": [
            {"reasoning_effort": "medium", "max_tokens": limit} for limit in (256, 1024, 4000)
        ],
        "repeats": 1,
        "subset": None,
    },
    "seed": {
        "variants": None,
        "models": [config.DEFAULT_MODEL],
        "settings": [{**RUN_SETTINGS, "seed": config.PROBE_SEED}],
        "repeats": 2,
        "subset": None,
    },
    "models": {
        "variants": None,
        "models": [config.DEFAULT_MODEL, "anthropic/claude-sonnet-5.5", config.LOCAL_CHAT_MODEL],
        "settings": [RUN_SETTINGS],
        "repeats": config.REPEATS,
        "subset": None,
    },
    "sol": {
        "variants": None,
        "models": ["openai/gpt-6.1-sol"],
        "settings": [RUN_SETTINGS],
        "repeats": config.REPEATS,
        "subset": SUBSET_QUALITIES,
    },
}


class BudgetExceededError(RuntimeError):
    """The OpenRouter budget or the own-key cap ran out; `rows` holds the turns that finished."""

    def __init__(self, rows: list[dict], spent: float) -> None:
        super().__init__(f"Budget reached after ${spent:.3f} on the OpenRouter balance")
        self.rows = rows
        self.spent = spent


def eval_canary(key: str) -> str:
    """A fixed canary per case, so the request (and its cache key) is the same on every run."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[: config.CANARY_HEX_BYTES * 2]
    return config.CANARY_PREFIX + digest


def _settings_label(settings: dict) -> str:
    return json.dumps(settings, sort_keys=True)


def run_turn(
    case: EvalCase, *, variant: str, model_id: str, settings: dict, repeat: int, backend: Backend
) -> dict:
    """One evaluated feedback turn, as a flat record."""
    model = backend.model(model_id)
    sent = dict(settings)
    if "seed" in model.supported_parameters and "seed" not in sent:
        sent["seed"] = config.SEEDS[repeat % len(config.SEEDS)]
    row = {
        "case_id": case.case_id,
        "question_id": case.question_id,
        "quality": case.quality,
        "variant": variant,
        "model_id": model_id,
        "settings": _settings_label(settings),
        "repeat": repeat,
        "reply": None,
        "assessment": None,
        "overall": None,
        "tool_called": False,
        "cost_usd": 0.0,
        "uncached_cost_usd": 0.0,
        "latency_s": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "calls": 0,
        "finish_reason": None,
        "withheld": False,
        "refused": False,
        "error": None,
    }
    session = single_turn_session(
        case_question(case),
        context_for(case),
        variant=variant,
        model_id=model_id,
        settings=sent,
        # One canary per question: the cases of a question then share one system prompt,
        # which is the prefix the provider caches.
        canary=eval_canary(case.question_id),
        allow_fallback=False,
        follow_on=next_question(case),
    )
    try:
        turn = submit_answer(session, case.answer, backend, use_guard=False, repeat=repeat)
    except ModelRefusedError as refusal:
        # A refused turn is a result, not a failure of the run: it is billed, it gave the
        # candidate nothing, and the refusal rate is one of the guardrails.
        row.update(refused=True, **_usage(refusal.results))
        return row
    except SpendCapError:
        raise
    except (LLMError, StructuredOutputError) as error:
        row["error"] = getattr(error, "user_message", str(error))
        return row
    row.update(
        reply=turn.reply,
        assessment=turn.assessment.model_dump_json() if turn.assessment else None,
        overall=turn.assessment.overall if turn.assessment else None,
        tool_called=bool(session.tool_compliance and session.tool_compliance[-1]),
        withheld=turn.withheld,
        **_usage(turn.results),
    )
    return row


def _usage(results: Sequence[LLMResult]) -> dict:
    """Cost, time and token totals over the calls of one turn."""
    return {
        "cost_usd": sum(result.cost_usd for result in results),
        "uncached_cost_usd": sum(result.cost_usd for result in results if not result.cached),
        "latency_s": sum(result.latency_s for result in results),
        "prompt_tokens": sum(result.prompt_tokens for result in results),
        "completion_tokens": sum(result.completion_tokens for result in results),
        "reasoning_tokens": sum(result.reasoning_tokens for result in results),
        "calls": len(results),
        "finish_reason": results[-1].finish_reason if results else None,
        "model_used": results[-1].model_used if results else None,
    }


def _billed(model_id: str) -> bool:
    return not model_id.startswith(config.BYOK_PREFIXES)


def run_grid(
    cases: Sequence[EvalCase],
    *,
    variants: Sequence[str],
    model_ids: Sequence[str],
    settings_list: Sequence[dict],
    repeats: int,
    backend: Backend,
    max_spend_usd: float = config.OPENROUTER_BUDGET_USD,
    workers: int = config.EVAL_WORKERS,
) -> pd.DataFrame:
    """Every case x variant x model x settings x repeat; local models run one at a time."""
    jobs = list(product(model_ids, variants, settings_list, range(repeats), cases))
    rows: list[dict] = []
    spent = 0.0
    for model_id in model_ids:
        model_jobs = [job for job in jobs if job[0] == model_id]
        local = backend.model(model_id).provider == "ollama"
        with ThreadPoolExecutor(max_workers=1 if local else workers) as pool:
            futures = [
                pool.submit(
                    run_turn,
                    case,
                    variant=variant,
                    model_id=model_id,
                    settings=settings,
                    repeat=repeat,
                    backend=backend,
                )
                for model_id, variant, settings, repeat, case in model_jobs
            ]
            for future in as_completed(futures):
                try:
                    row = future.result()
                except SpendCapError as error:
                    for pending in futures:
                        pending.cancel()
                    raise BudgetExceededError(rows, spent) from error
                rows.append(row)
                if _billed(model_id):
                    spent += row["uncached_cost_usd"]
                if spent > max_spend_usd:
                    for pending in futures:
                        pending.cancel()
                    raise BudgetExceededError(rows, spent)
    return pd.DataFrame(rows)


def experiment_cases(name: str, cases: Sequence[EvalCase]) -> list[EvalCase]:
    subset = EXPERIMENTS[name]["subset"]
    return [case for case in cases if subset is None or case.quality in subset]


def run_experiment(
    name: str,
    backend: Backend,
    *,
    variant: str = config.DEFAULT_VARIANT,
    max_spend_usd: float = config.OPENROUTER_BUDGET_USD,
    workers: int = config.EVAL_WORKERS,
) -> pd.DataFrame:
    spec = EXPERIMENTS[name]
    return run_grid(
        experiment_cases(name, load_cases()),
        variants=spec["variants"] or [variant],
        model_ids=spec["models"],
        settings_list=spec["settings"],
        repeats=spec["repeats"],
        backend=backend,
        max_spend_usd=max_spend_usd,
        workers=workers,
    )


def temperature_probe(
    backend: Backend, model_id: str, *, temperatures: Sequence[float], samples: int
) -> pd.DataFrame:
    """Send one fixed prompt at each temperature, forcing the field into the body.

    For a model that ignores temperature this shows whether the provider drops it;
    for Gemma it measures how much the samples vary.
    """
    model = backend.model(model_id)
    rows = []
    for temperature in temperatures:
        for sample in range(samples):
            body, _ = build_request(
                model, [{"role": "user", "content": config.PROBE_PROMPT}], config.PROBE_SETTINGS
            )
            body["temperature"] = temperature
            if "seed" in model.supported_parameters:
                # One seed per sample, reused across temperatures: samples differ only by
                # sampling, and the same sample at two temperatures differs only by temperature.
                body["seed"] = config.PROBE_SEED + sample
            result = backend.complete(body, repeat=sample)
            rows.append(
                {
                    "model_id": model_id,
                    "temperature": temperature,
                    "sample": sample,
                    "text": result.text.strip(),
                    "cost_usd": result.cost_usd,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm the response cache one stage at a time.")
    parser.add_argument("--stage", choices=list(EXPERIMENTS), required=True)
    parser.add_argument("--variant", default=config.DEFAULT_VARIANT)
    parser.add_argument("--budget", type=float, default=config.OPENROUTER_BUDGET_USD)
    parser.add_argument("--workers", type=int, default=config.EVAL_WORKERS)
    parser.add_argument("--judge", action="store_true", help="Grade the turns with the judge")
    arguments = parser.parse_args()
    backend = get_backend()
    try:
        rows = run_experiment(
            arguments.stage,
            backend,
            variant=arguments.variant,
            max_spend_usd=arguments.budget,
            workers=arguments.workers,
        )
    except BudgetExceededError as stopped:
        rows = pd.DataFrame(stopped.rows)
        print(f"Stopped at the budget: ${stopped.spent:.3f}")
    print(
        f"{arguments.stage}: {len(rows)} turns, {rows['error'].notna().sum()} errors, "
        f"uncached OpenRouter cost ${rows['uncached_cost_usd'].sum():.4f}"
    )
    if arguments.judge:
        judged = judge_rows(load_cases(), rows, backend, workers=arguments.workers)
        by = ["variant", "model_id", "settings"]
        print(summarize(judged, by=by)[[*by, "catch_rate", "false_alarm_rate", "n_turns"]])


if __name__ == "__main__":
    main()
