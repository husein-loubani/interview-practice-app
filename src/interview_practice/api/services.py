"""What the routes share: model backends, the database, and the running interviews."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import partial

from fastapi import HTTPException, Request

from interview_practice import config
from interview_practice.api.store import InterviewStore
from interview_practice.kept import KeptInterviews
from interview_practice.llm import Backend, BackendSource, get_backend
from interview_practice.memory import QuestionMemory


def _database_url() -> str:
    return os.environ.get(config.DATABASE_URL_ENV, config.DEFAULT_DATABASE_URL)


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


@dataclass
class Services:
    # Practice: nothing a candidate typed is written to disk.
    private: BackendSource = field(
        default_factory=lambda: BackendSource(partial(get_backend, private=True))
    )
    # Portraits only: their requests hold no personal text, and a saved one is not paid twice.
    saved: BackendSource = field(default_factory=lambda: BackendSource(get_backend))
    database_url: str = field(default_factory=_database_url)
    developer: bool = field(default_factory=lambda: _flag(config.DEVELOPER_ENV))
    interviews: InterviewStore = field(default_factory=InterviewStore)

    @property
    def backend(self) -> Backend:
        return self.private.get()

    @property
    def memory(self) -> QuestionMemory:
        embed = partial(self.backend.embed, instruction=config.EMBEDDING_INSTRUCTION)
        return QuestionMemory(self.database_url, embed)

    @property
    def kept(self) -> KeptInterviews:
        return KeptInterviews(self.database_url)


def services(request: Request) -> Services:
    return request.app.state.services


def developer_only(request: Request) -> None:
    """The developer pages show prompts and key points, so a server has to ask for them."""
    if not services(request).developer:
        raise HTTPException(404, "Developer pages are off. Start the server with --developer.")
