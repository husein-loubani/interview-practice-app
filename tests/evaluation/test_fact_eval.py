import json

import pandas as pd
import pytest

from interview_practice import config
from interview_practice.evaluation.fact_eval import (
    SEARCHED_ON,
    fact_table,
    load_recent_facts,
    run_fact_experiment,
)
from tests.conftest import FakeBackend, fake_result, system_text

CASES = load_recent_facts()
CLAIM = "That does not exist."


def test_every_fact_has_a_right_answer_a_false_twin_and_a_source():
    sources = pd.read_csv(config.EVAL_DIR / "recent_facts_sources.csv")
    for question_id in {case.question_id for case in CASES}:
        pair = [case for case in CASES if case.question_id == question_id]
        assert sorted(case.quality for case in pair) == ["flawed", "strong"]
        assert len({case.question for case in pair}) == 1
    assert set(sources["question_id"]) == {case.question_id for case in CASES}
    assert sources["source"].str.startswith("https://").all()
    released = pd.to_datetime(sources["released"])
    assert released.between("2026-07-01", str(SEARCHED_ON)).all()


class World(FakeBackend):
    """A model that corrects everything, and a search that never finds a page."""

    def complete(self, request, *, repeat=0):
        self.requests.append(request)
        messages = request["messages"]
        if "web_search" in json.dumps(request.get("tools", [])):
            return fake_result("Nothing found.", cost=0.01)
        if request["model"] == config.JUDGE_MODEL and "tools" not in request:
            verdict = dict.fromkeys(("specificity", "actionability", "accuracy", "tone"), 3)
            verdict |= {"evidence": "", "planted_error_caught": True, "false_alarm": True}
            return fake_result(json.dumps(verdict))
        if messages[-1]["role"] == "tool":
            return fake_result("I could not confirm this.")
        assessment = {
            "summary": "ok",
            "scores": dict.fromkeys(("correctness", "depth", "communication", "structure"), 2),
            "strengths": [],
            "gaps": [],
            "factual_errors": [CLAIM],
            "overall": 2,
        }
        return fake_result("", [("record_assessment", assessment)])


def test_both_arms_run_and_an_unproven_correction_counts_as_not_sure(catalog):
    backend = World([], catalog)
    rows = run_fact_experiment(CASES[:2], backend, [config.DEFAULT_MODEL])
    assert rows.groupby("lookup")["outcome"].unique().map(list).to_dict() == {
        False: ["corrected"],
        True: ["not sure"],
    }
    searches = [r for r in backend.requests if "web_search" in json.dumps(r.get("tools", []))]
    assert len(searches) == 2
    assert all(SEARCHED_ON.isoformat() in system_text(request) for request in searches)
    table = fact_table(rows).set_index("lookup")
    assert table.loc[False, "right_corrected"] == 1 and table.loc[True, "right_corrected"] == 0
    assert table.loc[True, "right_not_sure"] == table.loc[True, "wrong_not_sure"] == 1
    assert table.loc[True, "cost_per_turn"] == pytest.approx(0.01)
