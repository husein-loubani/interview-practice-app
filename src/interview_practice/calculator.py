"""
Arithmetic for models that are bad at it.

A language model predicts the digits of a product instead of computing them, so a small model
misses a cost or a latency that does not follow from the other numbers in an answer. The tool
parses the expression into a syntax tree and evaluates only the node types listed here: names,
calls and attributes are refused, so a candidate cannot reach Python through the model.
"""

from __future__ import annotations

import ast
import operator

from pydantic import Field

from interview_practice import config
from interview_practice.schemas import StrictModel, tool_definition

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class CalculatorError(ValueError):
    """The expression is not plain arithmetic, or its result is out of range."""


class Calculate(StrictModel):
    expression: str = Field(
        description="Plain arithmetic with + - * / // % ** and parentheses, "
        "for example 1200 * 30 * 0.002"
    )


CALCULATE_TOOL = "calculate"
CALCULATOR = tool_definition(
    CALCULATE_TOOL,
    "Compute one arithmetic expression. When the answer contains a number that follows from "
    "other numbers (a cost, a latency, a token count, a percentage), compute it with this tool "
    "before you record the assessment, and compare the result with what the candidate said.",
    Calculate,
)


def _value(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # Floats overflow to an error; nested powers of integers would grow without end.
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](_value(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left, right = _value(node.left), _value(node.right)
        return BINARY[type(node.op)](left, right)
    raise CalculatorError("Only numbers, + - * / // % ** and parentheses are allowed.")


def calculate(expression: str) -> float:
    """The value of an arithmetic expression; raises CalculatorError for anything else."""
    if len(expression) > config.CALCULATOR_MAX_CHARS:
        raise CalculatorError("The expression is too long.")
    try:
        value = _value(ast.parse(expression.strip(), mode="eval").body)
        if isinstance(value, complex):
            raise CalculatorError("The result is not a real number.")
    except (SyntaxError, ZeroDivisionError, OverflowError, RecursionError, MemoryError) as error:
        raise CalculatorError(f"Could not compute this: {type(error).__name__}.") from error
    if value != value or abs(value) == float("inf"):
        raise CalculatorError("The result is out of range.")
    return value
