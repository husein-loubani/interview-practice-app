import hashlib
import re

import numpy as np
import pytest

from interview_practice.llm import LLMError
from interview_practice.memory import (
    QuestionMemory,
    choose_threshold,
    exact_match_rate,
    load_pairs,
    pair_similarities,
)

DIMENSIONS = 64


def fake_embed(texts):
    """Hashed bag of words: identical texts match exactly, shared words raise similarity."""
    vectors = np.zeros((len(texts), DIMENSIONS))
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
            vectors[row, bucket] += 1.0
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def failing_embed(texts):
    raise LLMError("Ollama is down")


def test_duplicate_detected(tmp_path):
    memory = QuestionMemory(tmp_path, fake_embed)
    memory.add(["What is retrieval augmented generation?"], track="rag")
    assert memory.is_duplicate("What is retrieval augmented generation?", threshold=0.9)


def test_different_question_not_duplicate(tmp_path):
    memory = QuestionMemory(tmp_path, fake_embed)
    memory.add(["What is retrieval augmented generation?"], track="rag")
    assert not memory.is_duplicate("How do you monitor latency in production?", threshold=0.9)


def test_persists_across_instances(tmp_path):
    QuestionMemory(tmp_path, fake_embed).add(["Explain beam search"], track="llm")
    match = QuestionMemory(tmp_path, fake_embed).nearest("Explain beam search")[0]
    assert match.text == "Explain beam search" and match.similarity > 0.99


def test_same_question_stored_once(tmp_path):
    memory = QuestionMemory(tmp_path, fake_embed)
    memory.add(["Explain beam search", "Explain beam search"], track="llm")
    memory.add(["Explain beam search"], track="llm")
    assert memory.count() == 1


def test_empty_memory_has_no_matches(tmp_path):
    assert QuestionMemory(tmp_path, fake_embed).nearest("anything") == []


def test_clear(tmp_path):
    memory = QuestionMemory(tmp_path, fake_embed)
    memory.add(["Explain beam search"], track="llm")
    memory.clear()
    assert memory.count() == 0


def test_memory_unavailable_when_embedder_fails(tmp_path):
    memory = QuestionMemory(tmp_path, failing_embed)
    memory.add(["x"], track="rag")
    assert not memory.available and not memory.is_duplicate("x") and memory.nearest("x") == []


def test_exact_match_rate():
    assert exact_match_rate([("a", "a"), ("What is RAG?", "Explain RAG")]) == 0.5


def test_exact_match_ignores_case_and_spacing():
    assert exact_match_rate([("What is RAG?", "  what is rag? ")]) == 1.0


def test_pair_similarities_shape():
    similarities = pair_similarities([("a b", "a b"), ("a", "c")], fake_embed)
    assert similarities.shape == (2,) and similarities[0] > 0.99


def test_choose_threshold_separates():
    threshold = choose_threshold(np.array([0.95, 0.9, 0.4, 0.3]), np.array([1, 1, 0, 0]))
    assert 0.4 < threshold <= 0.9


def test_pairs_file_valid():
    pairs = load_pairs()
    assert len(pairs) == 40 and pairs["pair_id"].is_unique
    assert pairs["is_paraphrase"].sum() == 15


def test_threshold_for_false_positive_rate():
    from interview_practice.memory import threshold_for_false_positive_rate

    similarities = np.array([0.95, 0.9, 0.85, 0.8, 0.7, 0.6])
    is_paraphrase = np.array([1, 1, 0, 1, 0, 0])
    threshold = threshold_for_false_positive_rate(similarities, is_paraphrase, max_rate=0.0)
    assert threshold == pytest.approx(0.9)
    looser = threshold_for_false_positive_rate(similarities, is_paraphrase, max_rate=0.34)
    assert looser == pytest.approx(0.8)
