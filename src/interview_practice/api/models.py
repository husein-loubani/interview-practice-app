"""Request bodies, with the same limits the engine enforces."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

from interview_practice import config
from interview_practice.privacy import mask_personal_data
from interview_practice.security import validate_text


def _clean(text: str) -> str:
    return validate_text(text, max_chars=len(text)).text


def _sized(limit: int, required: bool) -> StringConstraints:
    return StringConstraints(
        strip_whitespace=True, min_length=1 if required else 0, max_length=limit
    )


def private_text(limit: int, *, required: bool = False) -> Any:
    """A text a person typed or pasted. Everything after this line sees the masked version."""
    return Annotated[
        str, _sized(limit, required), AfterValidator(_clean), AfterValidator(mask_personal_data)
    ]


Answer = private_text(config.MAX_ANSWER_CHARS, required=True)
# Job titles, roles and company names stay as typed: the masking would take some company
# names for people, and they are not personal data.
ShortField = Annotated[str, _sized(config.MAX_SHORT_FIELD_CHARS, True), AfterValidator(_clean)]
JobAd = private_text(config.MAX_JOB_AD_CHARS)
CV = private_text(config.MAX_CV_CHARS)
Track = Literal[tuple(config.TRACKS)]
Difficulty = Literal[config.DIFFICULTIES]
Persona = Literal[config.PERSONAS]
AnswerLength = Literal[config.ANSWER_LENGTHS]
Variant = Literal[config.VARIANTS]
RequestId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9-]{8,64}$")]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _limits(name: str) -> Any:
    low, high, _ = config.SETTING_RANGES[name]
    return Field(default=None, ge=low, le=high)


class ModelSettings(Body):
    max_tokens: int | None = _limits("max_tokens")
    reasoning_effort: Literal[config.REASONING_EFFORTS] | None = None
    verbosity: Literal[config.VERBOSITY_LEVELS] | None = None
    seed: int | None = _limits("seed")
    temperature: float | None = _limits("temperature")
    top_p: float | None = _limits("top_p")


class DeveloperChoices(Body):
    model_id: str = Field(default=config.DEFAULT_MODEL, max_length=100)
    variant: Variant = config.DEFAULT_VARIANT
    settings: ModelSettings = ModelSettings()
    use_guard: bool = True


class NewInterview(Body):
    track: Track = config.DEFAULT_TRACK
    difficulty: Difficulty = "medium"
    persona: Persona = "neutral"
    answer_length: AnswerLength = "concise"
    num_questions: int = Field(
        default=config.DEFAULT_QUESTIONS,
        ge=config.QUESTION_COUNT_RANGE[0],
        le=config.QUESTION_COUNT_RANGE[1],
    )
    job_title: ShortField = config.DEFAULT_JOB_TITLE
    job_ad: JobAd = ""
    cv: CV = ""
    # Keep this interview for error analysis. Off unless the candidate ticks the box.
    share: bool = False
    developer: DeveloperChoices | None = None


class NewAnswer(Body):
    request_id: RequestId
    # How many messages the page showed when the answer was sent.
    version: int = Field(ge=0)
    text: Answer


class StarRequest(Body):
    question: Answer
    answer: Answer


class PitchRequest(Body):
    pitch: Answer
    target_role: ShortField


class QuestionsRequest(Body):
    company: ShortField
    role: ShortField
    job_ad: JobAd = ""


class PlanRequest(Body):
    job_ad: private_text(config.MAX_JOB_AD_CHARS, required=True)
    cv: CV = ""


class GuidelinesRequest(Body):
    round_type: Literal["technical", "behavioral"]
    track: Track = config.DEFAULT_TRACK


class LabTurn(Body):
    question: Answer
    key_points: list[Annotated[str, StringConstraints(max_length=500)]] = Field(max_length=10)
    answer: Answer
    job_ad: JobAd = ""
    choices: DeveloperChoices = DeveloperChoices()
    defensive: bool = True
    # An edited system prompt, with the secret code it was assembled with.
    system_prompt: str | None = Field(default=None, max_length=config.MAX_SYSTEM_PROMPT_CHARS)
    canary: str | None = Field(default=None, max_length=50)


class Note(Body):
    turn: int = Field(ge=0)
    text: str = Field(max_length=2000)


class CheckEntry(Body):
    values: dict[str, Annotated[str, StringConstraints(max_length=1000)]]
