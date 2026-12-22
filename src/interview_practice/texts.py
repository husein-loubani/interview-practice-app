"""Prompt text files shipped inside the package, and the delimiters around outside text."""

from __future__ import annotations

import re
from importlib import resources

from interview_practice import config

_TAG_ALTERNATION = "|".join(config.DELIMITER_TAGS)
TAG_LIKE = re.compile(rf"<(\s*/?\s*(?:{_TAG_ALTERNATION})\b)", re.IGNORECASE)


def load_prompt(name: str) -> str:
    """Read `prompts/<name>.md` from the package."""
    path = resources.files("interview_practice").joinpath(f"prompts/{name}.md")
    return path.read_text(encoding="utf-8").strip()


def wrap_untrusted(tag: str, text: str) -> str:
    """Put untrusted text inside a delimiter it cannot close or imitate."""
    escaped = TAG_LIKE.sub(r"&lt;\1", text)
    return f"<{tag}>\n{escaped}\n</{tag}>"
