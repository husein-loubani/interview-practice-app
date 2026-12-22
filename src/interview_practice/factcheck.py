"""
Look a correction up before the candidate hears it.

A model's knowledge ends at its training date, so it can "correct" an answer that is right
about something newer. Each correction is searched in official documentation and papers, and a
second call decides whether those pages support it, contradict it or leave it open. The code
does not take that verdict on trust: the link has to be one the search returned, and the quoted
sentence has to occur in that page. Otherwise the correction counts as unsure.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

from pydantic import Field

from interview_practice import config
from interview_practice.llm import Backend, LLMError, send
from interview_practice.schemas import (
    StrictModel,
    StructuredOutputError,
    parse_structured,
    response_format_for,
)
from interview_practice.texts import load_prompt, wrap_untrusted
from interview_practice.tracing import parallel_map

Verdict = Literal["supported", "refuted", "unsure"]
SEARCH_TOOL = {"type": "openrouter:web_search", "parameters": dict(config.SEARCH_PARAMETERS)}


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    text: str


@dataclass(frozen=True)
class FactCheck:
    correction: str
    verdict: Verdict
    title: str = ""
    url: str = ""
    quote: str = ""
    cost_usd: float = 0.0


class SourceVerdict(StrictModel):
    source: int = Field(description="Number of the source that decides, or 0 when none does.")
    quote: str = Field(
        description="The sentence of that source that decides, copied word for word, or empty."
    )
    verdict: Literal["supported", "refuted", "unsure"] = Field(
        description="supported: the source agrees with the correction. refuted: the source shows "
        "that the candidate was right. unsure: no source settles it."
    )


def _squeezed(text: str) -> str:
    """Letters and digits only, so line breaks, quotes and markdown do not break a match."""
    return re.sub(r"\W+", "", text).lower()


def _sources(annotations: Sequence[dict]) -> list[Source]:
    found: dict[str, Source] = {}
    for annotation in annotations:
        citation = annotation.get("url_citation") or {}
        url, text = citation.get("url", ""), citation.get("content") or ""
        if url.startswith("https://") and text and url not in found:
            text = text[: config.SOURCE_MAX_CHARS]
            found[url] = Source(citation.get("title") or url, url, text)
    return list(found.values())[: config.SEARCH_PARAMETERS["max_results"]]


def _judge_messages(correction: str, sources: Sequence[Source]) -> list[dict]:
    pages = "\n\n".join(
        f"Source {number}: {source.title}\n{wrap_untrusted('source', source.text)}"
        for number, source in enumerate(sources, start=1)
    )
    return [
        {"role": "system", "content": load_prompt("fact_judge")},
        {
            "role": "user",
            "content": f"Correction:\n{wrap_untrusted('correction', correction)}\n\n{pages}",
        },
    ]


def check_correction(correction: str, backend: Backend, *, today: date | None = None) -> FactCheck:
    """Search for one correction and decide from the pages found."""
    today = today or date.today()
    search = send(
        backend,
        config.FACT_CHECK_MODEL,
        [
            {
                "role": "system",
                "content": f"{load_prompt('fact_search')}\nToday is {today.isoformat()}.",
            },
            {"role": "user", "content": wrap_untrusted("correction", correction)},
        ],
        config.FACT_SEARCH_SETTINGS,
        tools=[SEARCH_TOOL],
    )
    sources = _sources(search.annotations)
    if not sources:
        return FactCheck(correction, "unsure", cost_usd=search.cost_usd)
    judged = send(
        backend,
        config.FACT_CHECK_MODEL,
        _judge_messages(correction, sources),
        config.FACT_JUDGE_SETTINGS,
        response_format=response_format_for(SourceVerdict),
    )
    cost = search.cost_usd + judged.cost_usd
    verdict = parse_structured(SourceVerdict, judged.text)
    if verdict.verdict == "unsure" or not 1 <= verdict.source <= len(sources):
        return FactCheck(correction, "unsure", cost_usd=cost)
    source = sources[verdict.source - 1]
    quote = _squeezed(verdict.quote)
    if len(quote) < config.QUOTE_MIN_CHARS or quote not in _squeezed(source.text):
        return FactCheck(correction, "unsure", cost_usd=cost)
    return FactCheck(
        correction, verdict.verdict, source.title, source.url, verdict.quote.strip(), cost
    )


def check_corrections(
    corrections: Sequence[str], backend: Backend, *, today: date | None = None
) -> list[FactCheck]:
    """All corrections of one answer, in order. A lookup that fails leaves its one unsure."""

    def check(correction: str) -> FactCheck:
        try:
            return check_correction(correction, backend, today=today)
        except (LLMError, StructuredOutputError):
            return FactCheck(correction, "unsure")

    if not corrections:
        return []
    return parallel_map(check, corrections, workers=config.FACT_CHECK_WORKERS)
