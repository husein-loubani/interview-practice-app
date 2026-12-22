"""
Interviews a candidate agreed to keep for error analysis, with the notes taken on them.

Nothing arrives here unless the box on the setup page is ticked. The texts were masked before
the interview started, and deleting an interview removes it with its notes.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from interview_practice import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS kept_interviews (
    id text PRIMARY KEY,
    kept_at timestamptz NOT NULL DEFAULT now(),
    content jsonb NOT NULL,
    notes jsonb NOT NULL DEFAULT '{}'
)
"""


class KeptInterviews:
    def __init__(self, url: str) -> None:
        self.url = url

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(
            self.url,
            autocommit=True,
            row_factory=dict_row,
            connect_timeout=config.DATABASE_CONNECT_TIMEOUT_S,
        ) as connection:
            connection.execute(SCHEMA)
            yield connection

    def save(self, interview_id: str, content: dict) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO kept_interviews (id, content) VALUES (%s, %s) "
                "ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content",
                (interview_id, Jsonb(content)),
            )

    def all(self) -> list[dict]:
        """Newest first."""
        with self._connect() as connection:
            return connection.execute(
                "SELECT id, kept_at, content, notes FROM kept_interviews ORDER BY kept_at DESC"
            ).fetchall()

    def note(self, interview_id: str, turn: int, text: str) -> bool:
        """Write (or, with an empty text, remove) the note on one turn."""
        with self._connect() as connection:
            if text.strip():
                change = "notes = notes || jsonb_build_object(%s::text, %s::text)"
                values = (str(turn), text.strip(), interview_id)
            else:
                change, values = "notes = notes - %s::text", (str(turn), interview_id)
            result = connection.execute(
                f"UPDATE kept_interviews SET {change} WHERE id = %s", values
            )
            return result.rowcount == 1

    def delete(self, interview_id: str) -> bool:
        with self._connect() as connection:
            result = connection.execute(
                "DELETE FROM kept_interviews WHERE id = %s", (interview_id,)
            )
            return result.rowcount == 1
