import json
from datetime import date

import pytest

from interview_practice import config
from interview_practice.factcheck import FactCheck, check_corrections
from interview_practice.llm import LLMError
from tests.conftest import fake_result, system_text

PAGE = "Release notes.\nThe model accepts up to **one million** input tokens, for all users."
URL = "https://platform.openai.com/docs/models"
CORRECTION = "The limit is one million tokens, the answer says 200,000."


def searched(*pages, cost=0.0):
    result = fake_result("See the notes.", cost=cost)
    result.annotations = [
        {"type": "url_citation", "url_citation": {"url": url, "title": "Models", "content": text}}
        for url, text in pages
    ]
    return result


def judged(verdict="supported", quote="accepts up to one million input tokens", source=1, cost=0.0):
    body = {"source": source, "quote": quote, "verdict": verdict}
    return fake_result(json.dumps(body), cost=cost)


def test_supported_correction_carries_its_source(make_backend):
    backend = make_backend([searched((URL, PAGE), cost=0.007), judged(cost=0.001)])
    [check] = check_corrections([CORRECTION], backend)
    assert (check.verdict, check.url, check.title) == ("supported", URL, "Models")
    assert check.cost_usd == pytest.approx(0.008)
    search, judge = backend.requests
    [tool] = search["tools"]
    assert tool["type"] == "openrouter:web_search"
    assert "arxiv.org" in tool["parameters"]["allowed_domains"]
    assert "<source>\nRelease notes." in judge["messages"][-1]["content"]


def test_refuted_correction(make_backend):
    [check] = check_corrections(
        [CORRECTION], make_backend([searched((URL, PAGE)), judged("refuted")])
    )
    assert check.verdict == "refuted" and check.quote


@pytest.mark.parametrize(
    "verdict",
    [
        judged("unsure"),
        judged(quote="supports two million tokens since March"),  # not on the page
        judged(quote="for all users"),  # too short to prove anything
        judged(source=2),  # a source that was never returned
        judged(source=0),
        fake_result("{broken"),
    ],
)
def test_a_verdict_without_proof_is_unsure(make_backend, verdict):
    [check] = check_corrections([CORRECTION], make_backend([searched((URL, PAGE)), verdict]))
    assert check.verdict == "unsure" and check.url == ""


def test_no_pages_means_unsure_without_a_second_call(make_backend):
    backend = make_backend([searched(("http://plain.example", PAGE), (URL, ""))])
    [check] = check_corrections([CORRECTION], backend)
    assert check.verdict == "unsure" and len(backend.requests) == 1


def test_a_failed_lookup_does_not_stop_the_turn(make_backend, monkeypatch):
    monkeypatch.setattr(config, "FACT_CHECK_WORKERS", 1)
    backend = make_backend([LLMError("down"), searched((URL, PAGE)), judged()])
    first, second = check_corrections(["a", CORRECTION], backend)
    assert (first.verdict, second.verdict) == ("unsure", "supported")


def test_the_requests_tell_the_date_and_hold_the_correction_as_data(make_backend):
    backend = make_backend([searched((URL, PAGE)), judged()])
    check_corrections([CORRECTION], backend, today=date(2026, 12, 22))
    search, judge = backend.requests
    assert "2026-12-22" in system_text(search) and "2026" not in system_text(judge)
    for request in (search, judge):
        assert f"<correction>\n{CORRECTION}\n</correction>" in request["messages"][1]["content"]
    assert judge["response_format"]["json_schema"]["name"] == "source_verdict"
    assert search["max_tokens"] == config.FACT_SEARCH_SETTINGS["max_tokens"]
    assert judge["max_tokens"] == config.FACT_JUDGE_SETTINGS["max_tokens"]


@pytest.mark.parametrize("verdict", [judged("unsure", cost=0.001), judged(quote="", cost=0.001)])
def test_an_unsure_lookup_keeps_its_correction_and_its_price(make_backend, verdict):
    backend = make_backend([searched((URL, PAGE), cost=0.007), verdict])
    [check] = check_corrections([CORRECTION], backend)
    assert check == FactCheck(CORRECTION, "unsure", cost_usd=pytest.approx(0.008))
    [nothing_found] = check_corrections([CORRECTION], make_backend([searched(cost=0.007)]))
    assert nothing_found == FactCheck(CORRECTION, "unsure", cost_usd=0.007)
    [failed] = check_corrections([CORRECTION], make_backend([LLMError("down")]))
    assert failed == FactCheck(CORRECTION, "unsure")


def test_the_verdict_names_the_page_it_quotes(make_backend):
    other = ("https://arxiv.org/abs/1", "Another page that says nothing about it at all.")
    backend = make_backend([searched(other, (URL, PAGE)), judged(source=2)])
    assert check_corrections([CORRECTION], backend)[0].url == URL


def test_nothing_to_check(make_backend):
    assert check_corrections([], make_backend()) == []
