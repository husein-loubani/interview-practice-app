from interview_practice.ledger import SpendLedger


def test_totals_are_split_by_who_is_billed(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl")
    ledger.record("anthropic/claude-sonnet-5.5", 0.5, byok=True, at=100)
    ledger.record("anthropic/claude-sonnet-5.5", 0.25, byok=True, at=200)
    ledger.record("openai/gpt-6-luna", 0.1, byok=False, at=200)
    assert ledger.spent(byok=True) == 0.75
    assert ledger.spent(byok=True, since=150) == 0.25
    assert ledger.spent(byok=False) == 0.1


def test_a_second_process_sees_the_first_ones_spend(tmp_path):
    first, second = (SpendLedger(tmp_path / "spend.jsonl") for _ in range(2))
    first.record("m", 0.2, byok=True)
    assert second.spent(byok=True) == 0.2


def test_the_file_holds_amounts_and_no_text(tmp_path):
    path = tmp_path / "spend.jsonl"
    SpendLedger(path).record("m", 0.2, byok=True, at=1)
    assert path.read_text() == '{"at": 1, "model_id": "m", "cost_usd": 0.2, "byok": true}\n'


def test_a_ledger_without_a_path_lives_in_memory():
    ledger = SpendLedger()
    assert not ledger.exists and ledger.spent(byok=True) == 0
    ledger.record("m", 0.2, byok=True)
    assert ledger.exists and ledger.spent(byok=True) == 0.2
