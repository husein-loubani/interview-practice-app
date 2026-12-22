"""
Traces of what the app did during an interview, for error analysis in Langfuse.

Without Langfuse keys in the environment every function here does nothing. With them, each
turn becomes a trace holding its model calls with model, tokens, cost and time. The texts are
left out unless the candidate agreed to share the interview, and then they are masked again.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import lru_cache
from typing import Any, TypeVar

from langfuse import Langfuse, propagate_attributes

from interview_practice import config
from interview_practice.privacy import mask_personal_data

T = TypeVar("T")
R = TypeVar("R")
_share_text: ContextVar[bool] = ContextVar("share_text", default=False)


def parallel_map(function: Callable[[T], R], items: Iterable[T], *, workers: int) -> list[R]:
    """`map` over threads that keep the current trace, which new threads would otherwise lose."""
    jobs = [(copy_context(), item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: job[0].run(function, job[1]), jobs))


def masked(value: Any) -> Any:
    """The value with personal data replaced in every text inside it."""
    if isinstance(value, str):
        return mask_personal_data(value)
    if isinstance(value, dict):
        return {key: masked(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [masked(item) for item in value]
    return value


@lru_cache(maxsize=1)
def client() -> Langfuse | None:
    if not all(os.environ.get(name) for name in config.LANGFUSE_ENV):
        return None
    return Langfuse()


@contextmanager
def trace(name: str, *, session_id: str, share_text: bool = False, **metadata: str) -> Iterator:
    """One turn (or another user action) as a trace; model calls inside it become its children."""
    langfuse = client()
    if langfuse is None:
        yield
        return
    token = _share_text.set(share_text)
    try:
        with (
            propagate_attributes(session_id=session_id, metadata=metadata),
            langfuse.start_as_current_observation(name=name),
        ):
            yield
    finally:
        _share_text.reset(token)


class _Silent:
    def update(self, **_: Any) -> None:
        """Nothing is recorded without Langfuse."""


@contextmanager
def model_call(model_id: str, text: Any) -> Iterator[Any]:
    """One model call; the caller reports tokens, cost and output through `record`."""
    langfuse = client()
    if langfuse is None:
        yield _Silent()
        return
    with langfuse.start_as_current_observation(
        name="model call",
        as_type="generation",
        model=model_id,
        input=masked(text) if _share_text.get() else None,
    ) as observation:
        yield observation


def record(
    observation: Any, *, output: Any, cost_usd: float, input_tokens: int = 0, output_tokens: int = 0
) -> None:
    if isinstance(observation, _Silent):
        return
    observation.update(
        output=masked(output) if _share_text.get() else None,
        usage_details={"input": input_tokens, "output": output_tokens},
        cost_details={"total": cost_usd},
    )
