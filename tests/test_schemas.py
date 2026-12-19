import json

import pytest

from interview_practice.schemas import (
    Assessment,
    DimensionScores,
    GuardVerdict,
    InterviewPlan,
    JudgeVerdict,
    QuestionSet,
    StrictModel,
    StructuredOutputError,
    parse_structured,
    response_format_for,
    strict_schema,
    tool_definition,
)

REASONING_FIELDS = {
    "analysis",
    "notes",
    "rationale",
    "reasoning",
    "scratchpad",
    "thinking",
    "trace",
}


def object_nodes(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            yield schema
        for value in schema.values():
            yield from object_nodes(value)
    elif isinstance(schema, list):
        for item in schema:
            yield from object_nodes(item)


@pytest.mark.parametrize("model", [Assessment, QuestionSet, InterviewPlan, JudgeVerdict])
def test_strict_schema_closes_every_object(model):
    nodes = list(object_nodes(strict_schema(model)))
    assert nodes
    for node in nodes:
        assert node["additionalProperties"] is False
        assert sorted(node["required"]) == sorted(node["properties"])


def test_no_refs_left():
    assert "$ref" not in json.dumps(strict_schema(QuestionSet))
    assert "$defs" not in strict_schema(QuestionSet)


def test_range_constraints_left_to_pydantic():
    assert "minimum" not in json.dumps(strict_schema(Assessment))
    with pytest.raises(StructuredOutputError):
        parse_structured(
            DimensionScores,
            '{"correctness": 6, "depth": 3, "communication": 3, "structure": 3}',
        )


def test_extra_keys_rejected():
    with pytest.raises(StructuredOutputError):
        parse_structured(
            GuardVerdict, '{"on_topic": true, "injection_attempt": false, "reason": "ok", "x": 1}'
        )


def test_code_fence_tolerated():
    verdict = parse_structured(
        GuardVerdict, '```json\n{"on_topic": true, "injection_attempt": false, "reason": "ok"}\n```'
    )
    assert verdict.on_topic


def test_nullable_field_allowed():
    schema = strict_schema(JudgeVerdict)
    assert {"type": "null"} in schema["properties"]["planted_error_caught"]["anyOf"]


def test_tool_definition():
    tool = tool_definition("record_assessment", "Record scores", Assessment)
    assert tool["type"] == "function" and tool["function"]["strict"] is True
    assert tool["function"]["parameters"] == strict_schema(Assessment)


def test_response_format():
    fmt = response_format_for(QuestionSet)
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["name"] == "question_set"


def test_assessment_lists_evidence_before_scores():
    # Field order is generation order: the claim lists come first, so the scores follow from them.
    assert list(strict_schema(Assessment)["properties"]) == [
        "strengths",
        "gaps",
        "factual_errors",
        "scores",
        "overall",
        "summary",
    ]


@pytest.mark.parametrize("model_cls", StrictModel.__subclasses__())
def test_no_schema_asks_for_the_models_reasoning(model_cls):
    # Anthropic's classifiers refuse (and bill) requests that ask for reasoning in a
    # tool input or a JSON field; a field name or description must never invite it.
    properties = model_cls.model_json_schema().get("properties", {})
    assert not REASONING_FIELDS & set(properties)
    descriptions = " ".join(item.get("description", "") for item in properties.values()).lower()
    assert "private" not in descriptions and "before scoring" not in descriptions
