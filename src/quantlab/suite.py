"""Loading, validating, and persisting benchmark suites and run results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .types import BenchmarkRun, BenchmarkSuite


def load_suite(path: str | Path) -> BenchmarkSuite:
    """Load and validate a benchmark suite JSON file."""
    suite_path = Path(path)
    if not suite_path.is_file():
        raise FileNotFoundError(f"Benchmark suite not found: {suite_path}")
    data = json.loads(suite_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Suite JSON root must be an object.")
    tasks = data.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Suite JSON must contain a non-empty 'tasks' list.")
    seen_ids: set[str] = set()
    for idx, t in enumerate(tasks):
        if not isinstance(t, dict) or not t.get("id") or not t.get("prompt") or not t.get("evaluator"):
            raise ValueError(f"Task at index {idx} must define 'id', 'prompt', and 'evaluator'.")
        tid = str(t["id"])
        if tid in seen_ids:
            raise ValueError(f"Duplicate task id '{tid}' in suite.")
        seen_ids.add(tid)
    return BenchmarkSuite.from_dict(data)


def save_run(run: BenchmarkRun, path: str | Path) -> Path:
    """Write a ``BenchmarkRun`` to JSON with pretty formatting."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(run.to_dict(), indent=2), encoding="utf-8")
    return out_path


def load_run(path: str | Path) -> BenchmarkRun:
    """Load a persisted ``BenchmarkRun`` JSON file."""
    run_path = Path(path)
    if not run_path.is_file():
        raise FileNotFoundError(f"Benchmark run file not found: {run_path}")
    data = json.loads(run_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "summaries" not in data:
        raise ValueError("Invalid quantlab results JSON: missing 'summaries' key.")
    return BenchmarkRun.from_dict(data)


def default_suite_path() -> Path | None:
    """Locate ``examples/suite.json`` when running from a repository checkout."""
    candidate = Path(__file__).resolve().parents[2] / "examples" / "suite.json"
    return candidate if candidate.is_file() else None


def built_in_suite() -> BenchmarkSuite:
    """Compact fallback suite used when ``examples/suite.json`` is unavailable."""
    raw: dict[str, Any] = {
        "name": "quantlab-core-mini",
        "version": "1.0",
        "description": "Compact built-in evaluation suite covering 5 core LLM capabilities.",
        "tasks": [
            {
                "id": "reason_bat_ball",
                "category": "reasoning",
                "prompt": "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. How much does the ball cost in dollars? Reply with just the number.",
                "evaluator": "numeric_tolerance",
                "expected": 0.05,
                "options": {"abs_tol": 0.001, "demo_pass_response": "0.05", "demo_fail_response": "0.10"},
            },
            {
                "id": "json_invoice",
                "category": "json_extraction",
                "prompt": "Extract JSON with keys invoice_id (string), total_usd (number), paid (boolean) from: Invoice INV-402 for $128.50 has been paid.",
                "evaluator": "json_schema",
                "expected": {
                    "type": "object",
                    "required": ["invoice_id", "total_usd", "paid"],
                    "properties": {
                        "invoice_id": {"type": "string"},
                        "total_usd": {"type": "number"},
                        "paid": {"type": "boolean"},
                    },
                },
                "options": {
                    "expected_values": {"invoice_id": "INV-402", "total_usd": 128.5, "paid": True},
                    "demo_pass_response": '```json\n{"invoice_id": "INV-402", "total_usd": 128.5, "paid": true}\n```',
                    "demo_fail_response": '{"invoice_id": "INV-402", "total": "128.50"}',
                },
            },
            {
                "id": "code_is_prime",
                "category": "coding",
                "prompt": "Write a Python function `is_prime(n)` returning True iff integer n is prime.",
                "evaluator": "code_block",
                "options": {
                    "language": "python",
                    "check_syntax": True,
                    "required_patterns": [r"def\s+is_prime\s*\(", r"return\s+"],
                    "demo_pass_response": "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n```",
                    "demo_fail_response": "```python\ndef is_prime(n)\n    return n % 2 == 1\n```",
                },
            },
            {
                "id": "math_compound",
                "category": "math",
                "prompt": "What is 1000 * (1.05)^2? End with #### followed by the number.",
                "evaluator": "numeric_tolerance",
                "expected": 1102.5,
                "options": {"abs_tol": 0.01, "demo_pass_response": "1000 * 1.1025 = #### 1102.5", "demo_fail_response": "About #### 1100"},
            },
            {
                "id": "qa_http_429",
                "category": "qa",
                "prompt": "Explain HTTP status code 429 and the recommended client retry strategy.",
                "evaluator": "keywords",
                "expected": [["rate limit", "too many requests"], "retry-after", "backoff"],
                "options": {
                    "pass_threshold": 0.66,
                    "demo_pass_response": "HTTP 429 means Too Many Requests (rate limiting). Clients should honor Retry-After and use exponential backoff.",
                    "demo_fail_response": "HTTP 429 means a server error occurred.",
                },
            },
        ],
    }
    return BenchmarkSuite.from_dict(raw)


def load_default_suite() -> BenchmarkSuite:
    """Load ``examples/suite.json`` when present, otherwise fall back to ``built_in_suite()``."""
    path = default_suite_path()
    if path is not None:
        return load_suite(path)
    return built_in_suite()
