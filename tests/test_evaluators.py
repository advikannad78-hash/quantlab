"""Tests for all task evaluators."""

from __future__ import annotations

import pytest

from quantlab.evaluators import evaluate_task
from quantlab.types import BenchmarkTask


def _task(evaluator: str, expected=None, options=None) -> BenchmarkTask:
    return BenchmarkTask(
        id="t1",
        category="test",
        prompt="prompt",
        evaluator=evaluator,
        expected=expected,
        options=options or {},
    )


def test_exact_match() -> None:
    t = _task("exact_match", expected="Paris")
    assert evaluate_task(t, "  paris! ").passed is True
    assert evaluate_task(t, "Lyon").passed is False

    t_sub = _task("exact_match", expected=["NO", "FALSE"], options={"allow_substring": True})
    assert evaluate_task(t_sub, "Answer: NO, it does not follow.").passed is True


def test_numeric_tolerance_formats() -> None:
    t = _task("numeric_tolerance", expected=1425.75, options={"abs_tol": 0.01})
    assert evaluate_task(t, "Total is $1,425.75.").passed is True
    assert evaluate_task(t, "Let's check... #### 1,425.75").passed is True
    assert evaluate_task(t, "No numbers here").passed is False
    assert evaluate_task(t, "#### 1420.00").passed is False

    t_sci = _task("numeric_tolerance", expected=1e-3, options={"abs_tol": 1e-5})
    assert evaluate_task(t_sci, "Result: 1.0e-3").passed is True


def test_json_schema_validation_and_expected_values() -> None:
    schema = {
        "type": "object",
        "required": ["id", "amount", "paid"],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "string", "pattern": "^INV-\\d+$"},
            "amount": {"type": "number", "minimum": 0},
            "paid": {"type": "boolean"},
        },
    }
    t = _task("json_schema", expected=schema, options={"expected_values": {"id": "INV-9", "paid": True}})
    fenced = 'Sure!\n```json\n{"id": "INV-9", "amount": 42.5, "paid": true}\n```'
    assert evaluate_task(t, fenced).passed is True

    # Schema valid but wrong extracted value -> partial score 0.5, failed
    wrong_val = '{"id": "INV-8", "amount": 42.5, "paid": true}'
    res = evaluate_task(t, wrong_val)
    assert res.passed is False
    assert res.score == 0.5

    # Boolean must not satisfy integer/number type
    bad_type = '{"id": "INV-9", "amount": true, "paid": true}'
    assert evaluate_task(t, bad_type).passed is False

    # Missing required field
    assert evaluate_task(t, '{"id": "INV-9"}').passed is False
    # Malformed JSON
    assert evaluate_task(t, "not json at all").passed is False


def test_keywords_and_synonyms() -> None:
    t = _task("keywords", expected=[["rate limit", "too many requests"], "retry-after", "backoff"], options={"pass_threshold": 0.66})
    res_ok = evaluate_task(t, "HTTP 429 indicates Too Many Requests; use exponential backoff.")
    assert res_ok.passed is True
    assert res_ok.score == pytest.approx(2 / 3, abs=0.01)

    res_fail = evaluate_task(t, "Server exploded.")
    assert res_fail.passed is False
    assert res_fail.score == 0.0


def test_regex_evaluator() -> None:
    t = _task("regex", expected=r"^2\.5\.0$")
    assert evaluate_task(t, "2.5.0").passed is True
    assert evaluate_task(t, "version 2.5.0").passed is False


def test_code_block_evaluator_python_ast_and_sql() -> None:
    t_py = _task(
        "code_block",
        options={"language": "python", "check_syntax": True, "required_patterns": [r"def\s+add\s*\("]},
    )
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    assert evaluate_task(t_py, good).passed is True
    assert evaluate_task(t_py, good).score == 1.0

    bad_syntax = "```python\ndef add(a, b)\n    return a + b\n```"
    res = evaluate_task(t_py, bad_syntax)
    assert res.passed is False
    assert "syntax error" in res.detail

    assert evaluate_task(t_py, "no code block").passed is False

    t_sql = _task(
        "code_block",
        options={"language": "sql", "check_syntax": False, "required_patterns": [r"(?i)SELECT", r"(?i)ROW_NUMBER"]},
    )
    assert evaluate_task(t_sql, "```sql\nSELECT ROW_NUMBER() OVER () AS rn FROM t;\n```").passed is True
    assert evaluate_task(t_sql, "```python\nprint(1)\n```").passed is False


def test_unknown_evaluator_raises() -> None:
    with pytest.raises(ValueError, match="Unknown evaluator"):
        evaluate_task(_task("nonexistent"), "hi")
