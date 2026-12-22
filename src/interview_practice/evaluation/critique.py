"""Asks an LLM to critique the app: its prompts, its defenses, its API and its pages."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from interview_practice import config
from interview_practice.llm import Backend, build_request
from interview_practice.texts import load_prompt

PACKAGE_DIR = config.PROJECT_ROOT / "src" / "interview_practice"
CRITIQUE_PATHS = (
    *sorted((PACKAGE_DIR / "prompts").glob("*.md")),
    PACKAGE_DIR / "security.py",
    PACKAGE_DIR / "interview.py",
    PACKAGE_DIR / "prompting.py",
    PACKAGE_DIR / "guard.py",
    PACKAGE_DIR / "factcheck.py",
    *sorted((PACKAGE_DIR / "api").glob("*.py")),
    *sorted((config.PROJECT_ROOT / "web" / "src").glob("**/*.tsx")),
)


def critique_bundle(paths: Sequence[Path]) -> str:
    parts = []
    for path in paths:
        relative = Path(path).relative_to(config.PROJECT_ROOT)
        parts.append(f"=== {relative} ===\n{Path(path).read_text(encoding='utf-8')}")
    return "<project>\n" + "\n\n".join(parts) + "\n</project>"


def run_critique(backend: Backend, model_id: str = config.CRITIQUE_MODEL) -> str:
    body, _ = build_request(
        backend.model(model_id),
        [
            {"role": "system", "content": load_prompt("critique")},
            {"role": "user", "content": critique_bundle(CRITIQUE_PATHS)},
        ],
        config.CRITIQUE_SETTINGS,
    )
    return backend.complete(body).text
