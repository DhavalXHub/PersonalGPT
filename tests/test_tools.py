"""Built-in tools: exact arithmetic without eval, unit conversion and strict argument checks."""

import datetime as dt
import math
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from assistant.db import Database
from assistant.tools import ToolBox, ToolInputError, _number, calculate, check_args, convert


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("2^10", 1024),
        ("7 // 2", 3),
        ("-3 + 1", -2),
        ("sqrt(16)", 4.0),
    ],
)
def test_calculator_arithmetic(expression: str, expected: float) -> None:
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('dir')",
        "open('x').read()",
        "(1).__class__",
        "[x for x in range(9)]",
        "lambda: 1",
        "a = 1",
        "9 ** 99999",
        "'text' * 3",
        "x" * 300,
    ],
)
def test_calculator_refuses_anything_but_arithmetic(expression: str) -> None:
    with pytest.raises(ToolInputError):
        calculate(expression)


@pytest.mark.parametrize("expression", ["sqrt()", "abs(1, 2)", "round(10 / 3, 2.0)", "(-8) ** 0.5"])
def test_calculator_reports_wrong_arguments_and_complex_results_as_input_errors(expression: str) -> None:
    """A wrong argument count raised TypeError, which the chat took for a model crash and restarted a
    healthy model; a negative number to a fractional power gave a complex result (round 2 review M2)."""
    with pytest.raises(ToolInputError):
        calculate(expression)


@pytest.mark.parametrize("expression", ["round(1, -400)", "round(1, -10**6)", "round(2.5, 10**6)"])
def test_calculator_refuses_rounding_to_huge_digit_counts(expression: str) -> None:
    """round(1, -10**8) works out 10**(10**8) and froze the server (round 3 review H3)."""
    with pytest.raises(ToolInputError, match="round to at most"):
        calculate(expression)


def test_calculator_still_rounds() -> None:
    assert calculate("round(1234.5678, 2)") == 1234.57
    assert calculate("round(1234, -2)") == 1200


def test_calculator_reports_division_by_zero() -> None:
    with pytest.raises(ToolInputError):
        calculate("1 / 0")


@given(st.integers(-(10**6), 10**6), st.integers(-(10**6), 10**6))
def test_calculator_matches_python_for_integers(a: int, b: int) -> None:
    assert calculate(f"{a} + {b} * 3") == a + b * 3


def test_unit_conversion() -> None:
    assert convert(1, "mi", "km") == pytest.approx(1.609344)
    assert convert(100, "c", "f") == pytest.approx(212)
    assert convert(32, "F", "C") == pytest.approx(0)
    assert convert(1, "gib", "mb") == pytest.approx(1073.741824)
    with pytest.raises(ToolInputError, match="cannot convert"):
        convert(1, "kg", "km")
    with pytest.raises(ToolInputError, match="unknown unit"):
        convert(1, "furlong", "m")
    with pytest.raises(ToolInputError, match="unknown unit 'ton'"):
        convert(1, "ton", "kg")  # ambiguous (short, long or metric), so refused rather than guessed


@pytest.mark.parametrize(
    ("value", "source", "target", "expected"),
    [
        (75, "miles", "kilometres", 120.7008),
        (12, "pounds", "kilograms", 5.44310844),
        (12, "degrees Fahrenheit", "Celsius", -11.1111111),
        (3, "litres", "cups", 12.6802585),
        (100, "acres", "hectares", 40.4685642),
        (2.5, "hours", "minutes", 150),
        (10, "square feet", "m²", 0.9290304),
        (100, "km/h", "miles per hour", 62.1371192),
        (1, "°C", "K", 274.15),
    ],
)
def test_units_by_name(value: float, source: str, target: str, expected: float) -> None:
    assert convert(value, source, target) == pytest.approx(expected)


@given(st.floats(-1e6, 1e6, allow_nan=False), st.sampled_from(["m", "ft", "km", "in", "mi"]))
def test_conversion_round_trips(value: float, unit: str) -> None:
    assert math.isclose(convert(convert(value, unit, "cm"), "cm", unit), value, rel_tol=1e-9, abs_tol=1e-9)


def test_strict_arguments() -> None:
    schema = {
        "type": "object",
        "properties": {"text": {"type": "string", "maxLength": 5}, "n": {"type": "integer"}},
        "required": ["text"],
    }
    assert check_args(schema, '{"text": "hi", "n": 2}') == {"text": "hi", "n": 2}
    bad_inputs = [
        '{"n": 2}',
        '{"text": 3}',
        '{"text": "toolong"}',
        '{"text": "a", "extra": 1}',
        "[1]",
        "{bad json",
        '{"text": "a", "n": true}',
    ]
    for bad in bad_inputs:
        with pytest.raises(ToolInputError):
            check_args(schema, bad)


def test_date_time_uses_the_clock_and_time_zones(tmp_path: Path) -> None:
    fixed = dt.datetime(2026, 3, 1, 9, 30, tzinfo=dt.UTC)
    box = ToolBox(Database(tmp_path / "t.db"), clock=lambda: fixed)
    run = box.tools["date_time"].run
    assert run({}).startswith("Sunday 01 March 2026, 09:30")
    assert "15:00" in run({"timezone": "Asia/Kolkata"})
    with pytest.raises(ToolInputError):
        run({"timezone": "Mars/Olympus"})


def test_every_side_effect_tool_describes_its_action(tmp_path: Path) -> None:
    box = ToolBox(Database(tmp_path / "t.db"))
    for tool in box.tools.values():
        assert tool.spec.parameters["additionalProperties"] is False
        if tool.side_effect:
            assert tool.describe is not None


def test_huge_powers_are_refused_quickly_and_never_reach_the_model_process() -> None:
    """A nested power once ran for minutes and stalled every request; 9**9999 could not be shown and
    the error was taken for a crashed model (Phase 10 review, H1)."""
    import time

    for expression in ("(9**9999)**9999", "9**9999", "((2**100)**100)**100", "2**9999 * 2**9999 * 2**9999"):
        started = time.perf_counter()
        with pytest.raises(ToolInputError, match="too large"):
            _number(calculate(expression))
        assert time.perf_counter() - started < 0.5
    assert _number(calculate("2**64")) == "18446744073709551616"
    assert _number(calculate("1.5**200")) == f"{1.5**200:.10g}"


def test_an_empty_notebook_says_none(tmp_path: Path) -> None:
    run = ToolBox(Database(tmp_path / "t.db")).tools["list_notes_and_todos"].run
    assert run({}) == "Notes:\n- none\nTo-dos:\n- none"
