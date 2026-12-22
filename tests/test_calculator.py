import pytest

from interview_practice.calculator import CALCULATOR, CalculatorError, calculate


@pytest.mark.parametrize(
    ("expression", "value"),
    [
        ("1200 * 30 * 0.002", 72.0),
        ("(4096 - 1000) / 512", 6.046875),
        ("-3 + +2", -1.0),
        ("7 // 2 + 7 % 4", 6.0),
        ("2 ** 10", 1024.0),
        (" 1 + 1 ", 2.0),
    ],
)
def test_arithmetic(expression, value):
    assert calculate(expression) == pytest.approx(value)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('ls')",
        "open('x')",
        "price * 2",
        "[1, 2]",
        "'a' * 3",
        "True + 1",
        "1 if 1 else 2",
        "lambda: 1",
        "1j * 1j",
        "",
        "1 +",
        "1 / 0",
        "9 ** 9 ** 9",
        "(-8) ** 0.5",
        "1e308 * 10",
        "1 + " * 100 + "1",
    ],
)
def test_anything_else_is_refused(expression):
    with pytest.raises(CalculatorError):
        calculate(expression)


def test_the_tool_is_strict():
    assert CALCULATOR["function"]["strict"] and CALCULATOR["function"]["name"] == "calculate"
