"""The interviewers' portraits, made once with Gemini image output and shipped with the web app.

`python -m interview_practice.images` makes the ones that are missing. The app itself never
generates a picture, so a page load costs nothing and needs no image model.
"""

from __future__ import annotations

import io
from pathlib import Path
from string import Template

from PIL import Image, ImageOps

from interview_practice import config
from interview_practice.catalog import ModelInfo
from interview_practice.llm import Backend, LLMError, build_request, get_backend
from interview_practice.texts import load_prompt


def portrait_request(persona: str, track: str, model: ModelInfo) -> dict:
    prompt = Template(load_prompt("portrait")).substitute(
        persona_description=config.PORTRAIT_DESCRIPTIONS[persona],
        track=config.TRACKS.get(track, track),
    )
    body, _ = build_request(
        model, [{"role": "user", "content": prompt}], modalities=config.IMAGE_MODALITIES
    )
    return body


def get_portrait(persona: str, track: str, backend: Backend) -> bytes:
    """The first valid image of the reply. The response cache keys on the request."""
    result = backend.complete(portrait_request(persona, track, backend.model(config.IMAGE_MODEL)))
    for image in result.images:
        if image.startswith(config.IMAGE_SIGNATURES):
            return image
    raise LLMError("The image model returned no picture.")


def save_portrait(image: bytes, path: Path) -> None:
    """A small square cut from the top of the picture, where the face is."""
    picture = Image.open(io.BytesIO(image)).convert("RGB")
    size = (config.PORTRAIT_PIXELS, config.PORTRAIT_PIXELS)
    path.parent.mkdir(parents=True, exist_ok=True)
    ImageOps.fit(picture, size, centering=(0.5, 0)).save(path, "WEBP", quality=85)


def make_missing(backend: Backend, folder: Path = config.PORTRAITS_DIR) -> list[str]:
    """The personas that got a new portrait."""
    made = [name for name in config.PORTRAIT_DESCRIPTIONS if not (folder / f"{name}.webp").exists()]
    for persona in made:
        image = get_portrait(persona, config.DEFAULT_TRACK, backend)
        save_portrait(image, folder / f"{persona}.webp")
    return made


if __name__ == "__main__":
    print("Made:", ", ".join(make_missing(get_backend())) or "nothing, all portraits exist")
