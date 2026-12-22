import pandas as pd
import pytest

from interview_practice import config
from interview_practice.cache import ResponseCache
from interview_practice.evaluation import report
from interview_practice.llm import Backend, build_request


@pytest.fixture
def saved_only(catalog, tmp_path):
    def no_network(*_, **__):
        raise AssertionError("The report tried to call a model.")

    paid = Backend(
        catalog, ResponseCache(tmp_path), "key", client_factory=no_network, post=no_network
    )
    return report.SavedResponses(paid)


@pytest.mark.parametrize("model_id", [config.DEFAULT_MODEL, config.LOCAL_CHAT_MODEL])
def test_a_response_that_was_never_saved_stops_the_report(saved_only, model_id):
    body, _ = build_request(saved_only.model(model_id), [{"role": "user", "content": "Hi"}])
    with pytest.raises(report.NotMeasuredError):
        saved_only.complete(body)


def test_missing_vectors_and_guard_answers_stop_it_too(saved_only):
    with pytest.raises(report.NotMeasuredError):
        saved_only.embed(["a question"])
    with pytest.raises(report.NotMeasuredError):
        saved_only.decide({"model": config.GUARD_MODEL, "state": "Hi", "questions": {}})


def test_saved_gemma_answers_count_while_ollama_is_off(catalog, tmp_path):
    del catalog[config.LOCAL_CHAT_MODEL]
    backend = report.SavedResponses(Backend(catalog, ResponseCache(tmp_path), None))
    assert backend.model(config.LOCAL_CHAT_MODEL).provider == "ollama"


def test_a_stopped_section_writes_nothing_and_the_others_go_on(monkeypatch, tmp_path, capsys):
    def missing(_):
        raise report.NotMeasuredError("A response is missing.")

    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        report,
        "SECTIONS",
        {"bad": missing, "good": lambda _: {"table": pd.DataFrame({"a": [1]})}},
    )
    written = {}
    monkeypatch.setattr(
        report.analysis,
        "save_tables",
        lambda tables: written.update(tables) or [tmp_path / f"{name}.csv" for name in tables],
    )
    assert report.write_sections(["bad", "good"], None) == {"bad": "A response is missing."}
    assert list(written) == ["table"] and capsys.readouterr().out == "table.csv\n"


def test_a_measurement_that_disagrees_with_the_app_is_not_written():
    report._require("zero_shot", "zero_shot", "config.DEFAULT_VARIANT")
    with pytest.raises(report.OutdatedChoiceError, match="config.DEFAULT_VARIANT is zero_shot"):
        report._require("persona", "zero_shot", "config.DEFAULT_VARIANT")
