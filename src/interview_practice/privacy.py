"""
Replace personal data with placeholders before a text leaves the machine.

Presidio finds the spans; two filters keep it from damaging an interview. The small name
model also calls PyTorch, Chroma and BM25 people, with the same score as a real name, so a
name only counts when it is two or more capitalized words. Links count only when they point
to a personal profile, because a link to documentation is part of an answer. What this
misses: single first names, street addresses and birth dates.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import TYPE_CHECKING

from interview_practice import config

if TYPE_CHECKING:
    from presidio_analyzer import AnalyzerEngine

FULL_NAME = re.compile(r"[^\W\d_][\w'’.-]*(?:[ \t]+[^\W\d_][\w'’.-]*)+")


@lru_cache(maxsize=1)
def _analyzer() -> AnalyzerEngine:
    """Built on first use: loading the language model takes about a second."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    # Presidio warns about every entity label of the language model it does not map.
    logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
    engine = NlpEngineProvider(nlp_configuration=config.PII_NLP_ENGINE).create_engine()
    return AnalyzerEngine(nlp_engine=engine, supported_languages=["en"])


def _is_full_name(text: str) -> bool:
    return bool(FULL_NAME.fullmatch(text)) and all(word[0].isupper() for word in text.split())


def _counts(entity: str, text: str) -> bool:
    if entity == "PERSON":
        return _is_full_name(text)
    if entity == "URL":
        return any(host in text.lower() for host in config.PROFILE_HOSTS)
    return True


def mask_personal_data(text: str) -> str:
    """The text with names, emails, phone numbers, profile links and account numbers replaced."""
    if not text.strip():
        return text
    found = _analyzer().analyze(
        text,
        language="en",
        entities=list(config.PII_PLACEHOLDERS),
        score_threshold=config.PII_MIN_SCORE,
    )
    spans = [item for item in found if _counts(item.entity_type, text[item.start : item.end])]
    # The longest span wins where two overlap (an email contains a link).
    spans.sort(key=lambda item: (item.start - item.end, item.start))
    kept = []
    for span in spans:
        if all(span.end <= other.start or span.start >= other.end for other in kept):
            kept.append(span)
    for span in sorted(kept, key=lambda item: item.start, reverse=True):
        text = text[: span.start] + config.PII_PLACEHOLDERS[span.entity_type] + text[span.end :]
    return text
