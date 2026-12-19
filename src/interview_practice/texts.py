"""Prompt text files shipped inside the package."""

from __future__ import annotations

from importlib import resources


def load_prompt(name: str) -> str:
    """Read `prompts/<name>.md` from the package."""
    path = resources.files("interview_practice").joinpath(f"prompts/{name}.md")
    return path.read_text(encoding="utf-8").strip()
