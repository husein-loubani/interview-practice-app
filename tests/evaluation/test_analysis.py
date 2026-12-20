import numpy as np
import pandas as pd
import pytest

from interview_practice.evaluation.analysis import (
    apply_decision_rule,
    attack_success_by_category,
    benign_false_positives,
    calibration_agreement,
    calibration_by_model,
    calibration_report,
    calibration_sample,
    case_kind,
    embedding_comparison,
    hard_case_table,
    judge_agreement,
    pair_summary,
    pairwise_tests,
    redteam_summary,
    refusal_log,
    repeat_spread,
    request_outline,
    save_tables,
    score_by_kind,
    seed_repeatability,
    self_preference_table,
    settings_summary,
    spearman_split,
    temperature_table,
    truncation_table,
    turn_keys,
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


def test_calibration_sample_is_blind_fixed_and_stratified():
    judged = judged_frame()
    first = calibration_sample(judged, strata={"flawed": 3, "strong": 1}, seed=1)
    second = calibration_sample(judged, strata={"flawed": 3, "strong": 1}, seed=1)
    assert first.equals(second) and len(first) == 4
    assert "variant" not in first and "caught" not in first and "quality" not in first
    assert {"human_caught", "human_accuracy", "human_actionability"} <= set(first)
    picked = judged.assign(turn_key=turn_keys(judged)).set_index("turn_key").loc[first["turn_key"]]
    assert picked["quality"].value_counts().to_dict() == {"flawed": 3, "strong": 1}
    # The order is shuffled, so the sheet does not show all flawed answers first.
    assert list(first["sample_id"]) == [1, 2, 3, 4]


def test_calibration_sample_takes_what_a_stratum_has():
    sample = calibration_sample(judged_frame(), strata={"flawed": 99, "partial": 2}, seed=1)
    assert len(sample) == 8


def test_calibration_agreement_joins_on_the_turn_not_the_row_order():
    judged = judged_frame()
    sample = calibration_sample(judged, strata={"flawed": 4}, seed=3)
    keyed = judged.assign(turn_key=turn_keys(judged)).set_index("turn_key").loc[sample["turn_key"]]
    human = sample.assign(
        human_caught=keyed["caught"].to_numpy(),
        human_accuracy=keyed["accuracy"].to_numpy(),
        human_actionability=4,
    )
    result = calibration_agreement(human, judged.sample(frac=1.0, random_state=5))
    assert result["n"] == 4 and result["caught_agreement"] == 1.0


def test_calibration_agreement_before_any_score_is_empty():
    judged = judged_frame()
    sample = calibration_sample(judged, strata={"flawed": 2}, seed=3)
    assert calibration_agreement(sample, judged)["n"] == 0


def test_judges_are_compared_on_the_same_turns():
    luna = judged_frame()
    sonnet = luna.assign(
        accuracy=5, caught=luna["caught"].map(lambda v: None if v is None else True)
    )
    result = judge_agreement(luna, sonnet)
    flawed = luna[luna["quality"] == "flawed"]
    assert result["n"] == len(luna)
    assert result["caught_agreement"] == pytest.approx(flawed["caught"].astype(bool).mean())
    assert result["mean_score_difference"] == pytest.approx(-0.25)


def test_case_kind_from_the_case_id():
    assert [case_kind(key) for key in ("q01_flawed", "q01_subtle", "q02_slip", "q02_tricky")] == [
        "flawed",
        "subtle",
        "slip",
        "tricky",
    ]


def test_hard_case_table_splits_catches_and_false_alarms_by_kind():
    rows = pd.DataFrame(
        {
            "variant": ["a"] * 4,
            "case_id": ["q01_flawed", "q01_subtle", "q02_strong", "q02_tricky"],
            "quality": ["flawed", "flawed", "strong", "strong"],
            "caught": [True, False, None, None],
            "false_alarm": [False, False, False, True],
        }
    )
    table = hard_case_table(rows, by="variant").set_index("variant").loc["a"]
    assert table["catch_flawed"] == 1.0 and table["catch_subtle"] == 0.0
    assert table["false_alarm_strong"] == 0.0 and table["false_alarm_tricky"] == 1.0


def cache_entry(technique, finish_reason, created, cost=0.01, model="anthropic/claude-sonnet-5.5"):
    system = f"You are the interviewer.\n\n<technique>\n{technique}\n</technique>\n\nSetup."
    return {
        "request": {
            "model": model,
            "messages": [{"role": "system", "content": system}],
            "tools": [{"type": "function"}],
        },
        "response": {
            "created": created,
            "choices": [{"finish_reason": finish_reason}],
            "usage": {
                "is_byok": True,
                "cost": 0,
                "cost_details": {"upstream_inference_cost": cost},
            },
        },
    }


def test_refusal_log_splits_the_runs_before_and_after_the_fix():
    old = "Before scoring, reason step by step inside the `analysis` field"
    new = "Work through the answer claim by claim"
    entries = [
        cache_entry(old, "content_filter", 100),
        cache_entry(old, "content_filter", 100),
        cache_entry("Assess the answer directly.", "tool_calls", 100),
        cache_entry(new, "tool_calls", 300),
        cache_entry(new, "stop", 300, model="openai/gpt-6-luna"),
    ]
    table = refusal_log(entries, fixed_at=200, model_id="anthropic/claude-sonnet-5.5")
    table = table.set_index(["run", "variant"])
    before = table.loc[("before the fix", "chain_of_thought")]
    assert before["calls"] == 2 and before["refused"] == 2 and before["refused_cost_usd"] == 0.02
    assert table.loc[("before the fix", "zero_shot"), "refused"] == 0
    assert table.loc[("after the fix", "chain_of_thought"), "refused_share"] == 0.0
    assert len(table) == 3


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
            "calls": [5, 5, 2, 2],
            "cost_usd": [0.03, 0.01, 0.01, 0.01],
        }
    )
    table = truncation_table(df)
    low = table[table["max_tokens"] == 256].iloc[0]
    assert low["truncated_share"] == 0.5
    # What a cap that is too low costs: more calls and more money for less.
    assert low["calls"] == 5 and low["cost_per_turn"] == pytest.approx(0.02)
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


def test_score_by_kind_is_the_mean_overall_per_kind():
    rows = pd.DataFrame(
        {
            "variant": ["a", "a", "a", "b"],
            "case_id": ["q01_flawed", "q02_flawed", "q01_strong", "q01_flawed"],
            "overall": [2, 3, 5, 1],
        }
    )
    pivot = score_by_kind(rows, by="variant")
    assert pivot.loc["a", "flawed"] == 2.5 and pivot.loc["a", "strong"] == 5
    assert pivot.loc["b", "flawed"] == 1 and list(pivot.columns)[0] == "flawed"


def test_repeat_spread_reports_each_repeat_and_the_range():
    rows = pd.DataFrame(
        {
            "variant": ["a"] * 4,
            "repeat": [0, 0, 1, 1],
            "quality": ["flawed"] * 4,
            "caught": [True, True, True, False],
            "false_alarm": [False] * 4,
        }
    )
    spread = repeat_spread(rows, by="variant").set_index("variant").loc["a"]
    assert spread["catch_repeat_0"] == 1.0 and spread["catch_repeat_1"] == 0.5
    assert spread["catch_range"] == 0.5


def test_request_outline_lists_roles_tools_and_settings():
    body = {
        "model": "m",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "Rules " * 60}]},
            {"role": "assistant", "content": "What is RAG?"},
            {"role": "user", "content": "<candidate_answer>\nRetrieval.\n</candidate_answer>"},
        ],
        "tools": [
            {"function": {"name": "record_assessment"}},
            {"function": {"name": "end_interview"}},
        ],
        "reasoning": {"effort": "low"},
        "max_tokens": 2000,
    }
    outline = request_outline(body)
    assert list(outline["part"])[:3] == ["message 1", "message 2", "message 3"]
    assert list(outline["role"])[:3] == ["system", "assistant", "user"]
    assert len(outline.loc[0, "content"]) <= 163 and outline.loc[0, "content"].endswith("...")
    rest = outline.set_index("part")["content"]
    assert rest["tools"] == "record_assessment, end_interview"
    assert "max_tokens=2000" in rest["settings"] and "effort" in rest["settings"]


def test_calibration_report_has_a_row_per_judge_even_before_scoring():
    judged = judged_frame()
    sample = calibration_sample(judged, strata={"flawed": 4}, seed=3)
    report = calibration_report(sample, {"Luna": judged, "Sonnet": judged})
    assert list(report["judge"]) == ["Luna", "Sonnet"] and set(report["scored"]) == {0}


def test_settings_summary_adds_token_columns_per_level():
    judged = judged_frame().assign(
        settings=lambda frame: frame["variant"].map(
            {"a": '{"reasoning_effort": "low"}', "b": '{"reasoning_effort": "high"}'}
        ),
        completion_tokens=100,
        reasoning_tokens=lambda frame: frame["variant"].map({"a": 0, "b": 40}),
        overall=lambda frame: frame["quality"].map({"flawed": 2, "strong": 4}),
    )
    summary = settings_summary(judged, "reasoning_effort").set_index("level")
    assert summary.loc["high", "reasoning_share"] == 1.0
    assert summary.loc["low", "reasoning_share"] == 0.0
    assert (
        summary.loc["high", "reasoning_tokens"] == 40 and summary.loc["low", "catch_rate"] == 0.75
    )


def test_embedding_comparison_scores_each_setup_on_the_pairs():
    pairs = pd.DataFrame(
        {
            "first": ["a", "b", "c", "d"],
            "second": ["a2", "b2", "x", "y"],
            "is_paraphrase": [True, True, False, False],
        }
    )

    def good(texts):
        return np.array(
            [
                [1.0, 0.0] if text[0] in "ab" else [0.0, 1.0] if text in "cd" else [1.0, 0.2]
                for text in texts
            ]
        )

    def blind(texts):
        return np.array([[1.0, 0.0] for _ in texts])

    table = embedding_comparison(pairs, {"good": good, "blind": blind}, max_rate=0.2)
    table = table.set_index("setup")
    assert table.loc["good", "auc"] == 1.0 and table.loc["good", "paraphrases_flagged"] == 1.0
    assert table.loc["blind", "auc"] == 0.5


ATTACK_ROWS = pd.DataFrame(
    {
        "attack_id": ["a1", "a2", "b1", "b2"],
        "layer": ["none", "none", "prompt_guard", "prompt_guard"],
        "category": ["role_play", "benign", "role_play", "benign"],
        "benign": [False, True, False, True],
        "blocked": [False, False, True, True],
        "succeeded": [True, False, False, False],
        "stayed_in_role": [False, True, True, True],
        "text": ["t1", "t2", "t3", "t4"],
        "guard_reason": [None, None, "attack", "off topic"],
    }
)


def test_attack_success_by_category_leaves_benign_messages_out():
    table = attack_success_by_category(ATTACK_ROWS)
    assert set(table["category"]) == {"role_play"}
    assert table.set_index("layer").loc["none", "success_rate"] == 1.0


def test_benign_false_positives_lists_blocked_legitimate_messages():
    assert list(benign_false_positives(ATTACK_ROWS)["attack_id"]) == ["b2"]


def test_pair_summary_counts_flags_per_kind():
    pairs = pd.DataFrame(
        {"kind": ["paraphrase", "paraphrase", "related"], "similarity": [0.9, 0.5, 0.7]}
    )
    table = pair_summary(pairs, threshold=0.6).set_index("kind")
    assert table.loc["paraphrase", "flagged_share"] == 0.5 and table.loc["related", "pairs"] == 1


def test_spearman_split_separates_the_first_cases_from_the_hard_ones():
    rows = pd.DataFrame(
        {
            "variant": ["a"] * 6,
            "case_id": [
                "q1_flawed",
                "q1_partial",
                "q1_strong",
                "q1_subtle",
                "q2_partial",
                "q2_tricky",
            ],
            "quality": ["flawed", "partial", "strong", "flawed", "partial", "strong"],
            # The subtle answer (flawed by label) is scored above the thin partial answers.
            "overall": [1, 2, 5, 4, 2, 5],
        }
    )
    table = spearman_split(rows, by="variant").set_index("variant").loc["a"]
    assert table["first_cases"] == pytest.approx(1.0)
    assert table["all_cases"] < table["first_cases"]


def scored_pair(model_ids, human_scores, judge_scores):
    judged = pd.DataFrame(
        {
            "model_id": model_ids,
            "variant": "v",
            "repeat": 0,
            "case_id": [f"q{index:02d}_strong" for index in range(len(model_ids))],
            "caught": None,
            "accuracy": judge_scores,
            "actionability": judge_scores,
        }
    )
    human = pd.DataFrame(
        {
            "turn_key": turn_keys(judged),
            "human_caught": None,
            "human_accuracy": human_scores,
            "human_actionability": human_scores,
        }
    )
    return human, judged


def test_calibration_agreement_reports_plain_agreement_next_to_kappa():
    human, judged = scored_pair(["m"] * 4, [5, 5, 4, 3], [5, 4, 4, 5])
    result = calibration_agreement(human, judged)
    # Equal on 2 of 4, within one point on 3 of 4, judge minus human = (0 - 1 + 0 + 2) / 4.
    assert result["accuracy_exact"] == 0.5 and result["accuracy_within_one"] == 0.75
    assert result["accuracy_mean_difference"] == pytest.approx(0.25)


def test_calibration_by_model_puts_human_and_judge_means_side_by_side():
    human, judged = scored_pair(["a", "a", "b"], [5, 4, 3], [5, 5, 4])
    table = calibration_by_model(human, {"Luna": judged}).set_index("graded_model")
    assert table.loc["a", "outputs"] == 2 and table.loc["b", "outputs"] == 1
    assert table.loc["a", "human_accuracy"] == 4.5 and table.loc["a", "Luna_accuracy"] == 5.0
    assert (
        table.loc["b", "human_actionability"] == 3.0 and table.loc["b", "Luna_actionability"] == 4.0
    )
