from interview_practice.cache import ResponseCache, request_key

PAYLOAD = {"model": "openai/gpt-6-luna", "messages": [{"role": "user", "content": "hi"}]}


def test_same_request_same_key():
    reordered = {"messages": PAYLOAD["messages"], "model": PAYLOAD["model"]}
    assert request_key(PAYLOAD, provider="openrouter") == request_key(
        reordered, provider="openrouter"
    )


def test_repeat_changes_key():
    assert request_key(PAYLOAD, provider="openrouter", repeat=0) != request_key(
        PAYLOAD, provider="openrouter", repeat=1
    )


def test_provider_changes_key():
    assert request_key(PAYLOAD, provider="openrouter") != request_key(PAYLOAD, provider="ollama")


def test_content_changes_key():
    edited = {**PAYLOAD, "messages": [{"role": "user", "content": "hi!"}]}
    assert request_key(PAYLOAD, provider="openrouter") != request_key(edited, provider="openrouter")


def test_round_trip(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.put("ab" * 32, {"x": 1})
    assert cache.get("ab" * 32) == {"x": 1}


def test_missing_and_corrupt_entries_are_misses(tmp_path):
    cache = ResponseCache(tmp_path)
    assert cache.get("cd" * 32) is None
    cache.put("ef" * 32, {"x": 1})
    next(tmp_path.rglob("*.json")).write_text("{")
    assert cache.get("ef" * 32) is None
