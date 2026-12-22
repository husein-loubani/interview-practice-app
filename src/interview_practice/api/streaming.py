"""Long requests as a stream of JSON lines: what is happening now, then the result or an error."""

from __future__ import annotations

import json
import logging
import threading
import traceback
from collections.abc import Callable, Iterator
from contextvars import copy_context
from queue import Empty, SimpleQueue

from fastapi.responses import StreamingResponse

from interview_practice import config
from interview_practice.api.store import ConflictError
from interview_practice.interview import Progress
from interview_practice.llm import LLMError
from interview_practice.schemas import StructuredOutputError
from interview_practice.security import UntrustedDocumentError

logger = logging.getLogger(__name__)
UNREADABLE = "The model's reply could not be read. Nothing was scored; try again."
UNEXPECTED = "Something went wrong on the server. Your text is kept; try again."


def readable(error: Exception) -> dict:
    """What a person can do about an error."""
    if isinstance(error, UntrustedDocumentError):
        return {"kind": "document", "message": error.user_message, "document": error.name}
    if isinstance(error, ConflictError):
        return {"kind": "conflict", "message": error.user_message}
    if isinstance(error, LLMError):
        return {"kind": "retry", "message": error.user_message}
    if isinstance(error, StructuredOutputError):
        return {"kind": "retry", "message": UNREADABLE}
    # Where it happened, without the message: that can quote what the person wrote.
    frames = "".join(traceback.format_tb(error.__traceback__))
    logger.error("Unexpected %s\n%s", type(error).__name__, frames)
    return {"kind": "retry", "message": UNEXPECTED}


def stream(work: Callable[[Progress], dict]) -> StreamingResponse:
    """Run `work` in a thread that finishes even when the browser disconnects."""
    events: SimpleQueue[dict | None] = SimpleQueue()

    def run() -> None:
        try:
            result = work(lambda stage: events.put({"event": "progress", "stage": stage}))
            events.put({"event": "result", "data": result})
        except Exception as error:
            events.put({"event": "error", **readable(error)})
        finally:
            events.put(None)

    threading.Thread(target=copy_context().run, args=(run,), daemon=True).start()

    def lines() -> Iterator[str]:
        while True:
            try:
                event = events.get(timeout=config.STREAM_HEARTBEAT_S)
            except Empty:
                # An empty line keeps proxies from closing a connection they think is dead.
                yield "\n"
                continue
            if event is None:
                return
            yield json.dumps(event) + "\n"

    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        # A proxy that compresses or buffers would hold the progress back until the end.
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
    )
