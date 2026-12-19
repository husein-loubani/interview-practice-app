from interview_practice import config
from interview_practice.images import get_portrait, portrait_request
from interview_practice.llm import LLMError
from tests.conftest import fake_result

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16


def test_portrait_request_shape(image_model):
    body = portrait_request("strict", "rag_and_retrieval", image_model)
    assert body["modalities"] == ["image", "text"] and body["model"] == config.IMAGE_MODEL
    prompt = body["messages"][0]["content"]
    assert config.PORTRAIT_DESCRIPTIONS["strict"] in prompt and "RAG" in prompt


def test_portrait_returned(make_backend):
    assert (
        get_portrait("friendly", "agents_and_tools", make_backend([fake_result(images=[PNG])]))
        == PNG
    )


def test_non_image_bytes_rejected(make_backend):
    assert (
        get_portrait("friendly", "agents_and_tools", make_backend([fake_result(images=[b"hello"])]))
        is None
    )


def test_no_image_returns_none(make_backend):
    assert get_portrait("neutral", "coding", make_backend([fake_result("sorry")])) is None


def test_failure_returns_none(make_backend):
    assert get_portrait("neutral", "coding", make_backend([LLMError("402")])) is None


def test_no_key_returns_none_without_calling(make_backend):
    backend = make_backend([], has_key=False)
    assert get_portrait("neutral", "coding", backend) is None and backend.requests == []
