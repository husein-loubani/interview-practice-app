import hashlib
import re
from uuid import uuid4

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


@pytest.fixture
def memory(database_url):
    store = QuestionMemory(database_url, fake_embed, collection=f"test_{uuid4().hex}")
    yield store
    store.clear()


def test_duplicate_detected(memory):
    memory.add(["What is retrieval augmented generation?"], track="rag")
    assert memory.is_duplicate("What is retrieval augmented generation?", threshold=0.9)
    assert not memory.is_duplicate("How do you monitor latency in production?", threshold=0.9)


def test_nearest_first_and_at_most_k(memory):
    memory.add(["Explain beam search", "Explain greedy search", "What is a token?"], track="llm")
    matches = memory.nearest("Explain beam search", k=2)
    assert [match.text for match in matches] == ["Explain beam search", "Explain greedy search"]
    assert matches[0].similarity == pytest.approx(1.0) and matches[1].similarity < 0.99


def test_persists_across_instances(memory):
    memory.add(["Explain beam search"], track="llm")
    again = QuestionMemory(memory.url, fake_embed, collection=memory.collection)
    assert again.nearest("Explain beam search")[0].text == "Explain beam search"


def test_collections_do_not_mix(memory):
    # Vectors of another embedding model can have another length, which pgvector refuses to compare.
    other = QuestionMemory(
        memory.url, lambda texts: np.ones((len(texts), 3)), collection=memory.collection + "_b"
    )
    other.add(["Explain beam search"], track="llm")
    memory.add(["What is a token?"], track="llm")
    assert [match.text for match in memory.nearest("Explain beam search")] == ["What is a token?"]
    other.clear()
    assert memory.count() == 1


def test_same_question_stored_once(memory):
    memory.add(["Explain beam search", "explain  Beam search"], track="llm")
    memory.add(["Explain beam search", " "], track="llm")
    assert memory.count() == 1


def test_empty_memory_has_no_matches(memory):
    assert memory.available and memory.nearest("anything") == []


def test_failed_embeddings_leave_the_interview_alone(database_url):
    memory = QuestionMemory(database_url, failing_embed, collection="test_failing")
    memory.add(["x"], track="rag")
    assert not memory.is_duplicate("x") and memory.nearest("x") == []


def test_unavailable_without_a_database():
    url = "postgresql://nobody@localhost:1/none"
    assert not QuestionMemory(url, fake_embed).available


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
