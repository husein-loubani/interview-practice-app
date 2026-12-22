import io

import pytest
from PIL import Image

from interview_practice import config
from interview_practice.images import get_portrait, make_missing, portrait_request, save_portrait
from interview_practice.llm import LLMError
from tests.conftest import fake_result


def png(size=(1200, 1600), color="navy"):
    """A tall picture whose top half has another color, so a crop shows where it was taken."""
    picture = Image.new("RGB", size, color)
    picture.paste("white", (0, 0, size[0], size[1] // 2))
    data = io.BytesIO()
    picture.save(data, "PNG")
    return data.getvalue()


def test_portrait_request_shape(image_model):
    body = portrait_request("strict", "rag_and_retrieval", image_model)
    assert body["modalities"] == ["image", "text"] and body["model"] == config.IMAGE_MODEL
    prompt = body["messages"][0]["content"]
    assert config.PORTRAIT_DESCRIPTIONS["strict"] in prompt and "RAG" in prompt


def test_the_first_real_image_is_used(make_backend):
    image = png()
    backend = make_backend([fake_result(images=[b"hello", image])])
    assert get_portrait("friendly", "agents_and_tools", backend) == image


@pytest.mark.parametrize("images", [[], [b"hello"]])
def test_a_reply_without_a_picture_is_an_error(make_backend, images):
    with pytest.raises(LLMError, match="no picture"):
        get_portrait("neutral", "coding", make_backend([fake_result("sorry", images=images)]))


def test_the_saved_portrait_is_a_square_from_the_top(tmp_path):
    save_portrait(png(), tmp_path / "faces" / "strict.webp")
    with Image.open(tmp_path / "faces" / "strict.webp") as saved:
        assert saved.format == "WEBP" and saved.size == (config.PORTRAIT_PIXELS,) * 2
        # 800 of the 1200 kept rows are white, so the crop starts at the top edge.
        assert saved.getpixel((10, 10))[0] > 240 and saved.getpixel((10, 760))[0] < 40


def test_only_missing_portraits_are_paid_for(make_backend, tmp_path):
    save_portrait(png(), tmp_path / "friendly.webp")
    backend = make_backend([fake_result(images=[png()]), fake_result(images=[png()])])
    assert make_missing(backend, tmp_path) == ["neutral", "strict"]
    assert make_missing(backend, tmp_path) == [] and len(backend.requests) == 2


def test_every_interviewer_ships_with_a_portrait():
    assert set(config.PORTRAIT_DESCRIPTIONS) == set(config.PERSONAS)
    for persona in config.PERSONAS:
        assert (config.PORTRAITS_DIR / f"{persona}.webp").stat().st_size < 60_000
