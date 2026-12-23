"""Reading a recording from a request."""

from __future__ import annotations

from fastapi import HTTPException, Request

from interview_practice import config


async def recording(request: Request) -> bytes:
    """The raw request body. A file upload would be written to a temporary file once it is
    larger than a megabyte."""
    audio = bytearray()
    async for chunk in request.stream():
        audio += chunk
        if len(audio) > config.MAX_AUDIO_BYTES:
            raise HTTPException(413, "The recording is too long. Record a shorter answer.")
    return bytes(audio)
