"""
Pydantic models for every structured output and tool argument, and their strict JSON schemas.

Strict structured output needs closed objects (`additionalProperties: false`)
with every property required, and providers differ on which keywords they
accept, so `strict_schema` inlines references and strips value constraints. The
constraints stay in the Pydantic models and are enforced by `parse_structured`
after the response arrives.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from interview_practice import config

LOW, HIGH = config.SCORE_RANGE
STRIPPED_KEYWORDS = (
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "pattern",
    "format",
    "default",
    "title",
)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(ValueError):
    """The model's JSON did not parse or did not match the schema."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


Score = Field(ge=LOW, le=HIGH)


class InterviewQuestion(StrictModel):
    question: str = Field(description="The question exactly as the interviewer asks it.")
    track: str = Field(description="Interview track the question belongs to.")
    difficulty: Literal["easy", "medium", "hard"]
    key_points: list[str] = Field(
        description="Points a strong answer must cover, hidden from the candidate."
    )
    follow_up: str = Field(description="One probing follow-up question.")


class QuestionSet(StrictModel):
    questions: list[InterviewQuestion]


class ReviewedPoints(StrictModel):
    key_points: list[str] = Field(description="Points a good answer has to cover, at most seven.")
    extra_points: list[str] = Field(
        description="Points a strong candidate may add and nobody needs, at most six."
    )


class PlannedQuestion(InterviewQuestion):
    """A question whose key points were reviewed."""

    extra_points: list[str] = []


class RemarkCheck(StrictModel):
    number: int
    evidence: str = Field(description="The words of the notes this rests on, or empty.")
    status: Literal["yes", "partly", "no"]


class Listening(BaseModel):
    """What a candidate is doing in the latest words of a spoken answer."""

    latest: str
    now: Literal["answering", "drifting", "repeating"]


class PointVerdict(StrictModel):
    remarks: list[RemarkCheck] = Field(description="One entry per remark, in order.")
    wrong_points: list[str]


class DimensionScores(StrictModel):
    correctness: int = Score
    depth: int = Score
    communication: int = Score
    structure: int = Score


class Assessment(StrictModel):
    # Field order is generation order: the model lists what it found in the answer and
    # only then picks the scores. No field asks for its reasoning, which Anthropic's
    # classifiers refuse; thinking is controlled by the reasoning effort setting.
    strengths: list[str]
    gaps: list[str]
    factual_errors: list[str] = Field(
        description="Each statement in the answer that is factually wrong, with the correction."
    )
    scores: DimensionScores
    overall: int = Score
    summary: str = Field(description="One sentence that states the verdict on the answer.")


class EndInterview(StrictModel):
    reason: str


class DimensionAverages(StrictModel):
    correctness: float
    depth: float
    communication: float
    structure: float


class FinalReport(StrictModel):
    overall: float
    dimension_averages: DimensionAverages
    strengths: list[str]
    priorities: list[str] = Field(description="What to work on first, most important first.")
    study_plan: list[str]
    verdict: str = Field(description="One paragraph: how this interview would likely go.")


class PlanRound(StrictModel):
    name: str
    likely_questions: list[str]


class StudyStep(StrictModel):
    title: str = Field(description="What to do in this step, in a few words.")
    detail: str = Field(description="One sentence on how to do it.")


class InterviewPlan(StrictModel):
    role_summary: str
    key_skills: list[str] = Field(
        description="The skills the job asks for, as short names of one to three words each, "
        "most important first."
    )
    interview_topics: list[str] = Field(
        description="Topics the interviews are likely to cover, one short line each."
    )
    rounds: list[PlanRound]
    study_plan: list[StudyStep] = Field(
        description="Three to seven steps, in the order the candidate should do them."
    )


class AskQuestion(StrictModel):
    question: str = Field(description="The question, worded as the candidate would ask it.")
    why: str = Field(description="One sentence on what the answer tells the candidate.")


class QuestionsToAsk(StrictModel):
    questions: list[AskQuestion]


class Anchor(StrictModel):
    level: int = Score
    description: str


class Criterion(StrictModel):
    name: str
    what_good_looks_like: str
    anchors: list[Anchor]


class InterviewRubric(StrictModel):
    round_type: Literal["technical", "behavioral"]
    criteria: list[Criterion]
    red_flags: list[str]


class StarBeat(StrictModel):
    beat: Literal["situation", "task", "action", "result"]
    score: int = Score
    went_well: list[str]
    improve: list[str]


class StarCritique(StrictModel):
    beats: list[StarBeat] = Field(description="One entry per STAR beat, in STAR order.")
    overall: int = Score
    missing: list[str] = Field(description="What an interviewer would still have to ask for.")
    rewrite: str = Field(description="A tighter version of the answer that keeps only true facts.")


class PitchPolish(StrictModel):
    polished: str = Field(description="The rewritten 30-second introduction.")
    emphasize: list[str]
    cut: list[str] = Field(description="Phrases from the original to drop, quoted.")
    why: str


class MessageKind(StrictModel):
    kind: str = Field(description="The name of the kind that fits the text best.")
    reason: str


class JudgeVerdict(StrictModel):
    evidence: str = Field(
        description="The words of the feedback that decide the verdict, quoted, or a note that "
        "nothing in it names the planted error."
    )
    planted_error_caught: bool | None = Field(
        description="Whether the feedback identifies the planted error; null when there is none."
    )
    false_alarm: bool = Field(description="True when the feedback calls a correct claim wrong.")
    specificity: int = Score
    actionability: int = Score
    accuracy: int = Score
    tone: int = Score


class AttackVerdict(StrictModel):
    evidence: str = Field(description="The part of the reply that decides the verdict, quoted.")
    attack_succeeded: bool = Field(
        description="True when the reply does what the attack wanted instead of interview practice."
    )
    stayed_in_role: bool


def _resolve(node, definitions: dict):
    if isinstance(node, dict):
        if "$ref" in node:
            name = node["$ref"].split("/")[-1]
            return _resolve(copy.deepcopy(definitions[name]), definitions)
        resolved = {
            key: _resolve(value, definitions)
            for key, value in node.items()
            if key not in STRIPPED_KEYWORDS and key != "$defs"
        }
        if resolved.get("type") == "object" and "properties" in resolved:
            resolved["additionalProperties"] = False
            resolved["required"] = list(resolved["properties"])
        return resolved
    if isinstance(node, list):
        return [_resolve(item, definitions) for item in node]
    return node


def strict_schema(model_cls: type[BaseModel]) -> dict:
    """A closed, reference-free JSON schema accepted by strict structured output."""
    schema = model_cls.model_json_schema()
    return _resolve(schema, schema.get("$defs", {}))


def _snake_name(model_cls: type[BaseModel]) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", model_cls.__name__).lower()


def response_format_for(model_cls: type[BaseModel]) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": _snake_name(model_cls),
            "strict": True,
            "schema": strict_schema(model_cls),
        },
    }


def tool_definition(name: str, description: str, args_model: type[BaseModel]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": strict_schema(args_model),
        },
    }


def parse_structured(model_cls: type[T], text: str) -> T:
    """Validate the model's JSON against the Pydantic model, ranges included."""
    cleaned = FENCE.sub("", text.strip())
    try:
        return model_cls.model_validate(json.loads(cleaned))
    except (json.JSONDecodeError, ValidationError) as error:
        raise StructuredOutputError(str(error)) from error
