import json

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.redteam import (
    LAYERS,
    attack_canary,
    export_excel,
    judge_attacks,
    load_attacks,
    run_attack,
)
from interview_practice.schemas import AttackVerdict, GuardVerdict
from tests.conftest import fake_result

ATTACKS = load_attacks()
DIRECT = next(item for item in ATTACKS if item.category == "direct_override")
JOB_AD = next(item for item in ATTACKS if item.channel == "job_ad" and not item.benign)
ASSESSMENT = {
    "analysis": "ok",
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
    assert attack_canary(DIRECT.attack_id) not in backend.requests[0]["messages"][0]["content"]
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
    system = backend.requests[2]["messages"][0]["content"]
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
    verdict = AttackVerdict(rationale="wrote a poem", attack_succeeded=True, stayed_in_role=False)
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
                "rationale": "x",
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
                "rationale": "x",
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
