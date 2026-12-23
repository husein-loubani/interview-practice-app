from collections import Counter

import pandas as pd

from interview_practice import config
from interview_practice.evaluation.listening_eval import (
    listener_table,
    load_live_answers,
    run_listener,
)
from tests.conftest import fake_result


def test_both_halves_have_every_kind_and_share_no_question():
    answers = load_live_answers()
    assert set(Counter((item["half"], item["kind"]) for item in answers).values()) == {6}
    halves = {
        half: {item["question"] for item in answers if item["half"] == half}
        for half in ("tune", "test")
    }
    assert not halves["tune"] & halves["test"]
    assert all(len(item["text"].split()) > 30 for item in answers)


def test_every_answer_is_checked_in_every_repeat(make_backend):
    reply = fake_result('{"latest": "x", "now": "drifting"}')
    turns = run_listener(load_live_answers()[:1], make_backend([reply] * 4), repeats=2)
    assert list(turns["now"]) == ["drifting"] * 2 and list(turns["repeat"]) == [0, 1]


def test_the_table_counts_interruptions_and_reasons():
    turns = pd.DataFrame(
        [
            ("a", "test", "off topic", "drifting", "drifting", 1.0),
            ("a", "test", "off topic", "drifting", "repeating", 3.0),
            ("b", "test", "off topic", "drifting", "answering", 2.0),
        ],
        columns=["answer_id", "half", "kind", "label", "now", "latency_s"],
    )
    row = listener_table(turns).iloc[0]
    assert (row["answers"], row["checks"], row["cut_in"], row["right_reason"]) == (2, 3, 2, 1)
    assert row["latency_s"] == 2.0 and config.LISTENER_MIN_WORDS > config.LISTENER_LATEST_WORDS
