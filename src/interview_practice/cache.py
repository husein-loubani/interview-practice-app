"""
A disk cache for API responses, keyed by the full request.

The key hashes the exact JSON body sent to the provider, the provider name and a
repeat index. The body already carries everything that shapes the answer (the
rendered system prompt with its technique and defenses, the conversation, the
model, every setting, the tool and output schemas), so editing a prompt file, a
style constant or a schema produces a new key and a fresh call. The repeat index
never reaches the provider; it keeps the three runs of a seedless model as three
separate entries instead of one reused answer. Results derived from responses
are recomputed on every run and never cached.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any


def request_key(payload: Mapping[str, Any], *, provider: str, repeat: int = 0) -> str:
    """SHA-256 over the canonical JSON of the request, the provider and the repeat index."""
    canonical = json.dumps(
        {"payload": payload, "provider": provider, "repeat": repeat},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """JSON files at `root/<first two key characters>/<key>.json`."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def entries(self) -> Iterator[dict]:
        """Every stored request and response, in no particular order."""
        for path in self.root.glob("*/*.json"):
            try:
                yield json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue

    def put(self, key: str, response: dict) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the target and rename, so a crash never leaves half a file.
        handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(response, stream, ensure_ascii=False)
        Path(temporary).replace(path)
