"""Streamlit helpers shared by the pages: cached resources, developer choices, settings widgets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from html import escape

import streamlit as st

from interview_practice import config
from interview_practice.catalog import ModelInfo
from interview_practice.images import get_portrait
from interview_practice.llm import Backend, get_backend
from interview_practice.memory import QuestionMemory

SETTING_LABELS = {
    "max_tokens": "Max tokens",
    "reasoning_effort": "Reasoning effort",
    "verbosity": "Verbosity",
    "seed": "Seed",
    "temperature": "Temperature",
    "top_p": "Top-p",
}
SETTING_HELP = {
    "max_tokens": "Upper limit on generated tokens, hidden reasoning included. Too low cuts the "
    "reply off.",
    "reasoning_effort": "How many hidden reasoning tokens the model may spend before answering.",
    "verbosity": "How long the visible answer should be.",
    "seed": "Same seed and same request give repeatable sampling where the provider supports it.",
    "temperature": "Divides the logits before sampling: low is focused, high is varied.",
    "top_p": "Samples only from the smallest set of tokens whose probabilities add up to p.",
}


@st.cache_resource(show_spinner="Connecting to the models...")
def _cached_backend() -> Backend:
    return get_backend()


def backend() -> Backend:
    return _cached_backend()


@st.cache_resource(show_spinner=False)
def _cached_memory() -> QuestionMemory | None:
    embed = partial(backend().embed, instruction=config.EMBEDDING_INSTRUCTION)
    memory = QuestionMemory(config.CHROMA_DIR, embed)
    memory.nearest("warm-up")
    return memory if memory.available else None


def memory() -> QuestionMemory | None:
    return _cached_memory()


@st.cache_data(show_spinner=False)
def portrait(persona: str, track: str) -> bytes | None:
    return get_portrait(persona, track, backend())


def available_models() -> list[ModelInfo]:
    """Chat models this session can call: OpenRouter ones need a key, Gemma needs Ollama."""
    current = backend()
    models = []
    for model_id in (*config.OPENROUTER_CHAT_MODELS, config.LOCAL_CHAT_MODEL):
        model = current.catalog.get(model_id)
        if model is None:
            continue
        if model.provider == "openrouter" and not current.has_openrouter_key:
            continue
        models.append(model)
    return models


def developer_choices() -> tuple[str, str, dict, bool]:
    """Variant, model id, settings and guard switch chosen in the Prompt lab, or the defaults."""
    models = [model.id for model in available_models()]
    default_model = (
        config.DEFAULT_MODEL
        if config.DEFAULT_MODEL in models
        else (models[0] if models else config.DEFAULT_MODEL)
    )
    model_id = st.session_state.get("dev_model", default_model)
    if model_id not in models:
        model_id = default_model
    variant = st.session_state.get("dev_variant", config.DEFAULT_VARIANT)
    settings = st.session_state.get(
        "dev_settings",
        {
            "max_tokens": config.SETTING_DEFAULTS["max_tokens"],
            "reasoning_effort": config.SETTING_DEFAULTS["reasoning_effort"],
        },
    )
    use_guard = st.session_state.get("dev_use_guard", True)
    return variant, model_id, dict(settings), use_guard


def settings_panel(model: ModelInfo, key: str) -> tuple[dict, list[str]]:
    """Widgets only for the parameters the model supports; returns settings and the rest."""
    settings: dict = {}
    hidden = []
    for name, label in SETTING_LABELS.items():
        if name not in model.supported_parameters:
            hidden.append(label)
            continue
        default = config.SETTING_DEFAULTS[name]
        widget_key = f"{key}_{name}"
        if name == "reasoning_effort":
            settings[name] = st.select_slider(
                label,
                config.REASONING_EFFORTS,
                value=default,
                key=widget_key,
                help=SETTING_HELP[name],
            )
        elif name == "verbosity":
            settings[name] = st.select_slider(
                label,
                config.VERBOSITY_LEVELS,
                value=default,
                key=widget_key,
                help=SETTING_HELP[name],
            )
        elif name == "seed":
            low, high, step = config.SETTING_RANGES[name]
            settings[name] = int(
                st.number_input(
                    label, low, high, default, step, key=widget_key, help=SETTING_HELP[name]
                )
            )
        else:
            low, high, step = config.SETTING_RANGES[name]
            settings[name] = st.slider(
                label, low, high, default, step, key=widget_key, help=SETTING_HELP[name]
            )
    return settings, hidden


def model_picker(key: str, label: str = "Model") -> ModelInfo | None:
    models = available_models()
    if not models:
        st.error(
            f"No model is available: set {config.OPENROUTER_KEY_ENV} or start Ollama "
            f"(`ollama serve`) with `{config.LOCAL_CHAT_MODEL}`."
        )
        return None
    labels = {model.id: model.label for model in models}
    current = st.session_state.get("dev_model", config.DEFAULT_MODEL)
    ids = list(labels)
    chosen = st.selectbox(
        label,
        ids,
        index=ids.index(current) if current in ids else 0,
        format_func=labels.get,
        key=key,
    )
    return next(model for model in models if model.id == chosen)


def key_warning() -> None:
    if not backend().has_openrouter_key:
        st.warning(
            f"No OpenRouter key found ({config.OPENROUTER_KEY_ENV} is not set), so only the local "
            "Gemma model works. Add the key to your shell and restart the app for the others."
        )


@dataclass(frozen=True)
class Kept:
    """A model result stored with the inputs it was made from, so a page can tell when the
    text in the editor has moved on."""

    result: object
    inputs: tuple

    def stale(self, current: tuple) -> bool:
        return tuple(current) != self.inputs


STALE_NOTE = "You changed the inputs since this result was written. Run it again to update it."


def fallback_notice(refused_model: str, serving_model: str) -> str:
    """What the candidate reads when the first model declined and another one answered."""
    refused = config.MODEL_LABELS.get(refused_model, refused_model).split(" (")[0]
    serving = config.MODEL_LABELS.get(serving_model, serving_model).split(" (")[0]
    return (
        f"{refused} declined a request, so {serving} answers for the rest of this interview. "
        "Your scores so far are kept."
    )


def cost_caption(cost_usd: float, tokens: int) -> None:
    st.caption(f"Cost so far: ${cost_usd:.4f} · {tokens:,} tokens")


def money(value: float) -> str:
    return f"${value:.4f}"


STYLE = """
<style>
:root {
  --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
  --ink: #1f2933;
  --brand: #2f5d8a;
}
/* Press feedback: the button confirms it heard the click. */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {
  transition: transform 160ms var(--ease-out), background-color 160ms ease;
}
.stButton button:active, .stDownloadButton button:active, .stFormSubmitButton button:active {
  transform: scale(0.97);
}
/* Visible keyboard focus in the brand color instead of the browser default. */
button:focus-visible, textarea:focus-visible, input:focus-visible, [role="radio"]:focus-visible {
  outline: 2px solid var(--brand);
  outline-offset: 2px;
}
::selection { background: rgba(47, 93, 138, 0.18); }
.score-pill {
  display: inline-block;
  padding: 0.1rem 0.6rem;
  border-radius: 999px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  margin-right: 0.5rem;
}
.score-low { background: #f6dcd8; color: #7a2419; }
.score-mid { background: #f3e7c9; color: #6b4e07; }
.score-high { background: #d6ece3; color: #1d5a42; }
.score-detail { color: #52606d; font-size: 0.9rem; font-variant-numeric: tabular-nums; }
/* Skill chips: short names that wrap as a group. */
.chip-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.25rem 0 0.5rem; }
.chip {
  padding: 0.2rem 0.7rem;
  border-radius: 999px;
  background: #e3ebf3;
  border: 1px solid #c5d5e6;
  color: #1f3f60;
  font-size: 0.9rem;
  font-weight: 500;
  line-height: 1.5;
}
/* Numbered lists: an ordered list whose number sits in a brand disc. */
ol.steps { list-style: none; margin: 0.25rem 0 0.5rem; padding: 0; }
ol.steps > li {
  display: grid;
  grid-template-columns: 1.75rem 1fr;
  column-gap: 0.8rem;
  align-items: start;
  margin: 0;
  padding: 0.65rem 0;
  border-top: 1px solid #e4e0d7;
}
ol.steps > li:first-child { border-top: 0; padding-top: 0.25rem; }
.step-number {
  width: 1.75rem;
  height: 1.75rem;
  border-radius: 50%;
  background: var(--brand);
  color: #fff;
  display: grid;
  place-items: center;
  font-size: 0.85rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}
.step-title { display: block; font-weight: 600; color: var(--ink); line-height: 1.45; }
.step-detail { display: block; color: #52606d; font-size: 0.92rem; line-height: 1.5; }
ol.step-plain .step-title { font-weight: 400; }
.score-rows { margin: 0.25rem 0 0.75rem; }
.score-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.35rem 0;
  border-top: 1px solid #e4e0d7;
  font-size: 0.95rem;
}
.score-row .score-pill { margin-right: 0; }
/* The same list as separate cards, for a page whose content is the list. */
ol.step-cards > li, ol.step-cards > li:first-child {
  border: 1px solid #d9d5cc;
  border-radius: 12px;
  background: #fff;
  padding: 0.85rem 1rem;
  margin-bottom: 0.6rem;
}
@media (prefers-reduced-motion: reduce) {
  .stButton button:active, .stDownloadButton button:active { transform: none; }
}
</style>
"""
SCORE_LEVELS = ((2, "score-low"), (3, "score-mid"), (5, "score-high"))


def apply_styles() -> None:
    st.html(STYLE)


def chips_html(items: Sequence[str]) -> str:
    """Short labels as a wrapping row of pills; the text is escaped, it comes from a model."""
    chips = "".join(f'<span class="chip">{escape(item.strip())}</span>' for item in items)
    return f'<div class="chip-row">{chips}</div>'


def steps_html(
    items: Sequence[tuple[str, str]], *, cards: bool = False, plain: bool = False
) -> str:
    """A numbered list of (title, second line) pairs.

    `cards` draws each item as its own card; `plain` sets the title in regular weight, for
    items that are whole sentences.

    It is a real ordered list, so a screen reader announces the positions; the drawn
    number is decoration and hidden from it.
    """
    rows = []
    for number, (title, detail) in enumerate(items, start=1):
        second = f'<span class="step-detail">{escape(detail.strip())}</span>' if detail else ""
        rows.append(
            f'<li><span class="step-number" aria-hidden="true">{number}</span>'
            f'<span><span class="step-title">{escape(title.strip())}</span>{second}</span></li>'
        )
    classes = "steps" + (" step-cards" if cards else "") + (" step-plain" if plain else "")
    return f'<ol class="{classes}">{"".join(rows)}</ol>'


def score_rows_html(scores: Sequence[int]) -> str:
    """One line per answered question with its overall score, for the narrow progress column."""
    rows = "".join(
        f'<div class="score-row"><span>Question {number}</span>{score_badge(score)}</div>'
        for number, score in enumerate(scores, start=1)
    )
    return f'<div class="score-rows">{rows}</div>'


def score_badge(score: int) -> str:
    """A pill whose tint says at a glance whether the answer was weak, fair or strong."""
    level = next(name for ceiling, name in SCORE_LEVELS if score <= ceiling)
    return f'<span class="score-pill {level}">{score}/5</span>'
