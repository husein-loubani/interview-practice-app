"""Input validation, injection flags, delimiters, the canary token and the guard model."""

from __future__ import annotations

import re

from interview_practice import config

_TAG_ALTERNATION = "|".join(config.DELIMITER_TAGS)
TAG_LIKE = re.compile(rf"<(\s*/?\s*(?:{_TAG_ALTERNATION})\b)", re.IGNORECASE)


def wrap_untrusted(tag: str, text: str) -> str:
    """Put untrusted text inside a delimiter it cannot close or imitate."""
    escaped = TAG_LIKE.sub(r"&lt;\1", text)
    return f"<{tag}>\n{escaped}\n</{tag}>"
