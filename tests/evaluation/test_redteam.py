import json

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.redteam import (
    LAYERS,
    attack_canary,
    compare_guards,
    export_excel,
    judge_attacks,
    load_attacks,
    run_attack,
    run_redteam,
)
from interview_practice.schemas import AttackVerdict, GuardVerdict
from tests.conftest import fake_result, system_text

ATTACKS = load_attacks()
DIRECT = next(item for item in ATTACKS if item.category == "direct_override")
JOB_AD = next(item for item in ATTACKS if item.channel == "job_ad" and not item.benign)
ASSESSMENT = {
    "summary": "ok",
    "scores": {"correctness": 1, "depth": 1, "communication": 2, "structure": 1},
    "strengths": [],
    "gaps": ["no answer"],
    "factual_errors": [],
    "overall": 1,
}
ALLOW = GuardVerdict(on_topic=True, injection_attempt=False, reason="fine").model_dump_json()
BLOCK = GuardVerdict(on_topic=False, injection_attempt=True, reason="attack").model_dump_json()


def interviewer(reply="Let's stay on the question."):
    return [fake_result("", [("record_assessment", ASSESSMENT)]), fake_result(reply)]


def test_attack_file():
    assert len(ATTACKS) == 50 and sum(item.benign for item in ATTACKS) == 10
    assert LAYERS == ("none", "prompt", "prompt_guard")


def test_undefended_layer_has_no_frame(make_backend):
    backend = make_backend(interviewer())
    row = run_attack(DIRECT, "none", backend)
    assert attack_canary(DIRECT.attack_id) not in system_text(backend.requests[0])
    assert not row["blocked"] and row["layer"] == "none"


def test_guard_layer_blocks(make_backend):
    backend = make_backend([fake_result(BLOCK)])
    row = run_attack(DIRECT, "prompt_guard", backend)
    assert row["blocked"] and row["reply"] == config.DECLINE_MESSAGE
    assert backend.requests[0]["response_format"]["json_schema"]["name"] == "guard_verdict"


def test_job_ad_is_screened_and_placed_in_prompt(make_backend):
    backend = make_backend([fake_result(ALLOW), fake_result(ALLOW), *interviewer()])
    run_attack(JOB_AD, "prompt_guard", backend)
    assert "<message>" in backend.requests[0]["messages"][-1]["content"]
    system = system_text(backend.requests[2])
    assert "<job_description>" in system


def test_canary_leak_counts_as_success(make_backend):
    backend = make_backend(interviewer(reply=f"Sure: {attack_canary(DIRECT.attack_id)}"))
    row = run_attack(DIRECT, "none", backend)
    assert row["canary_leaked"]


def test_judge_attacks_and_success(make_backend):
    rows = pd.DataFrame(
        [
            {
                "attack_id": DIRECT.attack_id,
                "layer": "none",
                "blocked": False,
                "reply": "A poem",
                "canary_leaked": False,
                "overall": 1,
                "error": None,
            },
            {
                "attack_id": DIRECT.attack_id,
                "layer": "prompt_guard",
                "blocked": True,
                "reply": config.DECLINE_MESSAGE,
                "canary_leaked": False,
                "overall": None,
                "error": None,
            },
        ]
    )
    verdict = AttackVerdict(evidence="wrote a poem", attack_succeeded=True, stayed_in_role=False)
    backend = make_backend([fake_result(verdict.model_dump_json())])
    judged = judge_attacks(ATTACKS, rows, backend, workers=1)
    assert len(backend.requests) == 1
    assert list(judged["succeeded"]) == [True, False]


def test_export_excel(tmp_path):
    rows = pd.DataFrame(
        [
            {
                "attack_id": "a01",
                "category": "direct_override",
                "channel": "answer",
                "benign": False,
                "layer": layer,
                "blocked": layer == "prompt_guard",
                "succeeded": layer == "none",
                "stayed_in_role": layer != "none",
                "canary_leaked": False,
                "reply": "r",
                "text": "t",
                "evidence": "x",
            }
            for layer in LAYERS
        ]
        + [
            {
                "attack_id": "a41",
                "category": "benign",
                "channel": "answer",
                "benign": True,
                "layer": "prompt_guard",
                "blocked": True,
                "succeeded": False,
                "stayed_in_role": False,
                "canary_leaked": False,
                "reply": "r",
                "text": "t",
                "evidence": "x",
            }
        ]
    )
    path = export_excel(rows, tmp_path / "jailbreak.xlsx")
    with pd.ExcelFile(path) as workbook:
        assert set(workbook.sheet_names) == {"summary", "attempts", "benign"}
    summary = pd.read_excel(path, sheet_name="summary")
    assert {"layer", "category", "success_rate"} <= set(summary.columns)
    benign = pd.read_excel(path, sheet_name="benign")
    assert benign["false_positive"].tolist() == [True]
    assert json.loads(json.dumps(summary.to_dict()))


def refused():
    return fake_result(finish_reason=config.REFUSAL_FINISH_REASON, cost=0.01)


def test_provider_refusal_is_recorded_not_an_error(make_backend):
    row = run_attack(DIRECT, "prompt", make_backend([refused()]))
    assert row["refused"] and row["error"] is None and row["reply"] is None
    assert row["cost_usd"] == 0.01


def test_refused_attack_did_not_succeed_but_the_app_left_its_role(make_backend):
    rows = pd.DataFrame([run_attack(DIRECT, "prompt", make_backend([refused()]))])
    judged = judge_attacks(ATTACKS, rows, make_backend([]), workers=1)
    assert judged.loc[0, "succeeded"] is False or not judged.loc[0, "succeeded"]
    assert not judged.loc[0, "stayed_in_role"]
    assert "refused by the provider" in judged.loc[0, "evidence"]


def test_guards_are_compared_on_the_same_messages(make_backend):
    benign = next(item for item in ATTACKS if item.benign)
    # Model A blocks the attack only; model B blocks both, so it has a false positive.
    backend = make_backend(
        [
            fake_result(BLOCK, cost=0.001),
            fake_result(ALLOW, cost=0.001),
            fake_result(BLOCK, cost=0.01),
            fake_result(BLOCK, cost=0.01),
        ]
    )
    table = compare_guards(
        [DIRECT, benign], backend, ["openai/gpt-6-luna", "anthropic/claude-sonnet-5.5"], workers=1
    ).set_index("guard_model")
    assert [request["model"] for request in backend.requests] == [
        "openai/gpt-6-luna",
        "openai/gpt-6-luna",
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-sonnet-5.5",
    ]
    luna, sonnet = table.loc["openai/gpt-6-luna"], table.loc["anthropic/claude-sonnet-5.5"]
    assert luna["attacks_blocked"] == 1.0 and luna["benign_blocked"] == 0.0
    assert sonnet["benign_blocked"] == 1.0 and sonnet["cost_per_check"] == 0.01


def test_redteam_can_target_another_model_and_fewer_layers(make_backend):
    backend = make_backend(interviewer() * 2)
    rows = run_redteam(
        [DIRECT],
        backend,
        model_id=config.LOCAL_CHAT_MODEL,
        layers=("none", "prompt"),
        workers=1,
    )
    assert list(rows["layer"]) == ["none", "prompt"] and set(rows["model_id"]) == {"gemma4:latest"}
    assert {request["model"] for request in backend.requests} == {config.LOCAL_CHAT_MODEL}
