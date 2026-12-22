"""
What every model call cost, kept apart from what was said in it.

The spending cap used to be counted from the response files, so the files could not be
switched off without losing the count. The ledger holds one line per call with the time,
the model, the price and who was billed, and never any text, so practice calls can stay
off the disk while the cap keeps working.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class SpendLedger:
    """Append-only JSON lines at `path`, or a list in memory when there is no path.

    The file is read again on every question, because the app and an evaluation run are two
    processes that spend from the same budget.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._memory: list[dict] = []
        self._lock = threading.Lock()

    @property
    def exists(self) -> bool:
        return self.path.exists() if self.path is not None else bool(self._memory)

    def record(
        self, model_id: str, cost_usd: float, *, byok: bool, at: float | None = None
    ) -> None:
        entry = {
            "at": time.time() if at is None else at,
            "model_id": model_id,
            "cost_usd": cost_usd,
            "byok": byok,
        }
        with self._lock:
            if self.path is None:
                self._memory.append(entry)
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # One short write in append mode, so two processes cannot interleave a line.
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(entry) + "\n")

    def entries(self) -> list[dict]:
        if self.path is None:
            return list(self._memory)
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def spent(self, *, byok: bool, since: float = 0.0) -> float:
        """Total since a moment: on the user's own provider key, or on the OpenRouter balance."""
        return sum(
            entry["cost_usd"]
            for entry in self.entries()
            if entry["byok"] is byok and entry["at"] >= since
        )
