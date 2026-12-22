"""
A persistent memory of asked questions, so a new interview avoids paraphrased repeats.

Exact string matching misses "Explain RAG" against "What is retrieval-augmented
generation?", so each question is embedded with the Qwen3 embedding model and stored in
PostgreSQL through the pgvector extension. A new question whose nearest stored neighbor is
more similar than the threshold counts as a repeat. The search compares with every row
instead of using an approximate index: pgvector's indexes stop at 4,000 dimensions and the
8B model has 4,096, and a full scan over a few thousand questions takes milliseconds and
never misses the nearest one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from pgvector.psycopg import register_vector
from sklearn.metrics import roc_curve

from interview_practice import config
from interview_practice.llm import LLMError

Embedder = Callable[[list[str]], np.ndarray]
SCHEMA = """
CREATE TABLE IF NOT EXISTS asked_questions (
    collection text NOT NULL,
    id text NOT NULL,
    question text NOT NULL,
    track text NOT NULL,
    embedding vector NOT NULL,
    asked_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (collection, id)
)
"""


@dataclass
class Match:
    text: str
    similarity: float


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _question_id(text: str) -> str:
    return hashlib.sha256(_normalize(text).encode("utf-8")).hexdigest()[:32]


class QuestionMemory:
    """Asked questions in PostgreSQL. Without the database or the embeddings it stays quiet.

    Every operation opens its own connection, so the memory comes back by itself after the
    database was stopped and started again.
    """

    def __init__(
        self, url: str, embed: Embedder, *, collection: str = config.MEMORY_COLLECTION
    ) -> None:
        self.url = url
        self.embed = embed
        self.collection = collection

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection]:
        with psycopg.connect(
            self.url, autocommit=True, connect_timeout=config.DATABASE_CONNECT_TIMEOUT_S
        ) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(connection)
            connection.execute(SCHEMA)
            yield connection

    @property
    def available(self) -> bool:
        try:
            with self._connect():
                return True
        except psycopg.Error:
            return False

    def _vectors(self, texts: list[str]) -> np.ndarray | None:
        try:
            return np.asarray(self.embed(texts), dtype=np.float32)
        except LLMError:
            return None

    def count(self) -> int:
        with self._connect() as connection:
            query = "SELECT count(*) FROM asked_questions WHERE collection = %s"
            return connection.execute(query, (self.collection,)).fetchone()[0]

    def add(self, questions: Sequence[str], *, track: str) -> None:
        unique = {_question_id(text): text.strip() for text in questions if text.strip()}
        vectors = self._vectors(list(unique.values())) if unique else None
        if vectors is None:
            return
        rows = [
            (self.collection, key, text, track, vector)
            for (key, text), vector in zip(unique.items(), vectors, strict=True)
        ]
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO asked_questions (collection, id, question, track, embedding) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (collection, id) DO UPDATE SET asked_at = now()",
                rows,
            )

    def nearest(self, question: str, k: int = config.MEMORY_NEIGHBORS) -> list[Match]:
        vectors = self._vectors([question])
        if vectors is None:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                # <=> is the cosine distance.
                "SELECT question, 1 - (embedding <=> %s) FROM asked_questions "
                "WHERE collection = %s ORDER BY embedding <=> %s LIMIT %s",
                (vectors[0], self.collection, vectors[0], k),
            ).fetchall()
        return [Match(text, float(similarity)) for text, similarity in rows]

    def is_duplicate(self, question: str, threshold: float = config.DUPLICATE_THRESHOLD) -> bool:
        matches = self.nearest(question, k=1)
        return bool(matches) and matches[0].similarity >= threshold

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM asked_questions WHERE collection = %s", (self.collection,)
            )


def load_pairs(path: Path = config.QUESTION_PAIRS_PATH) -> pd.DataFrame:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return pd.DataFrame(rows)


def exact_match_rate(pairs: Sequence[tuple[str, str]]) -> float:
    """Share of pairs a normalized string comparison calls identical."""
    return float(np.mean([_normalize(first) == _normalize(second) for first, second in pairs]))


def pair_similarities(pairs: Sequence[tuple[str, str]], embed: Embedder) -> np.ndarray:
    """Cosine similarity of each pair, from unit-length embeddings."""
    firsts = np.asarray(embed([first for first, _ in pairs]), dtype=float)
    seconds = np.asarray(embed([second for _, second in pairs]), dtype=float)
    firsts /= np.linalg.norm(firsts, axis=1, keepdims=True)
    seconds /= np.linalg.norm(seconds, axis=1, keepdims=True)
    return np.sum(firsts * seconds, axis=1)


def choose_threshold(similarities: np.ndarray, is_paraphrase: np.ndarray) -> float:
    """The cut that maximizes Youden's J (true-positive rate minus false-positive rate)."""
    false_positive, true_positive, thresholds = roc_curve(is_paraphrase, similarities)
    best = int(np.argmax(true_positive - false_positive))
    return float(min(thresholds[best], 1.0))


def threshold_for_false_positive_rate(
    similarities: np.ndarray, is_paraphrase: np.ndarray, *, max_rate: float
) -> float:
    """The lowest cut whose share of different questions flagged stays within `max_rate`.

    A false flag costs one regenerated question; a missed repeat costs the candidate a
    question they have already practiced. The rate states how many false flags are acceptable.
    """
    false_positive, _, thresholds = roc_curve(is_paraphrase, similarities)
    allowed = thresholds[false_positive <= max_rate]
    return float(min(allowed.min(), 1.0))
