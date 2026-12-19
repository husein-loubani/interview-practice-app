"""
A persistent memory of asked questions, so a new interview avoids paraphrased repeats.

Exact string matching misses "Explain RAG" against "What is retrieval-augmented
generation?", so each question is embedded with the local Qwen3 embedding model
and stored in a Chroma collection with cosine distance. A new question whose
nearest stored neighbor is more similar than the threshold counts as a repeat.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from interview_practice import config
from interview_practice.llm import LLMError

Embedder = Callable[[list[str]], np.ndarray]


@dataclass
class Match:
    text: str
    similarity: float


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _question_id(text: str) -> str:
    return hashlib.sha256(_normalize(text).encode("utf-8")).hexdigest()[:32]


class QuestionMemory:
    """Chroma collection of asked questions; switches itself off if embedding fails."""

    def __init__(self, path: Path, embed: Embedder) -> None:
        self.embed = embed
        self.available = True
        client = chromadb.PersistentClient(path=str(path))
        self.collection = client.get_or_create_collection(
            name=config.MEMORY_COLLECTION,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        self._client = client

    def _vectors(self, texts: list[str]) -> np.ndarray | None:
        if not self.available:
            return None
        try:
            return np.asarray(self.embed(texts), dtype=float)
        except LLMError:
            self.available = False
            return None

    def count(self) -> int:
        return self.collection.count()

    def add(self, questions: Sequence[str], *, track: str) -> None:
        unique = list(dict.fromkeys(question.strip() for question in questions if question.strip()))
        if not unique:
            return
        vectors = self._vectors(unique)
        if vectors is None:
            return
        self.collection.upsert(
            ids=[_question_id(question) for question in unique],
            embeddings=vectors.tolist(),
            documents=unique,
            metadatas=[{"track": track} for _ in unique],
        )

    def nearest(self, question: str, k: int = config.MEMORY_NEIGHBORS) -> list[Match]:
        if self.count() == 0:
            return []
        vectors = self._vectors([question])
        if vectors is None:
            return []
        result = self.collection.query(
            query_embeddings=vectors.tolist(),
            n_results=min(k, self.count()),
            include=["documents", "distances"],
        )
        return [
            Match(text=document, similarity=1.0 - distance)
            for document, distance in zip(
                result["documents"][0], result["distances"][0], strict=True
            )
        ]

    def is_duplicate(self, question: str, threshold: float = config.DUPLICATE_THRESHOLD) -> bool:
        matches = self.nearest(question, k=1)
        return bool(matches) and matches[0].similarity >= threshold

    def clear(self) -> None:
        self._client.delete_collection(config.MEMORY_COLLECTION)
        self.collection = self._client.get_or_create_collection(
            name=config.MEMORY_COLLECTION,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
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
