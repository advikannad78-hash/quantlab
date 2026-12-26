"""Task evaluators for grading LLM responses with zero external dependencies."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass
from typing import Any

from .types import BenchmarkTask


@dataclass(frozen=True)
class EvaluationResult:
    """Result of scoring a single model response against a task specification."""

    score: float
    passed: bool
    detail: str


def _normalize_text(text: str, case_sensitive: bool = False, strip_punctuation: bool = False) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if strip_punctuation:
        cleaned = re.sub(r"[^\w\s]", "", cleaned)
    if not case_sensitive:
        cleaned = cleaned.lower()
    return cleaned


def eval_exact_match(response: str, expected: Any, options: dict[str, Any]) -> EvaluationResult:
    """Score exact match against a string or list of accepted strings."""
    case_sensitive = bool(options.get("case_sensitive", False))
    strip_punctuation = bool(options.get("strip_punctuation", True))
    allow_substring = bool(options.get("allow_substring", False))

    candidates = expected if isinstance(expected, list) else [expected]
    norm_resp = _normalize_text(response, case_sensitive=case_sensitive, strip_punctuation=strip_punctuation)

    for cand in candidates:
        norm_cand = _normalize_text(str(cand), case_sensitive=case_sensitive, strip_punctuation=strip_punctuation)
        if norm_resp == norm_cand:
            return EvaluationResult(1.0, True, f"exact match: '{cand}'")
        if allow_substring and norm_cand and re.search(rf"\b{re.escape(norm_cand)}\b", norm_resp):
            return EvaluationResult(1.0, True, f"matched token: '{cand}'")

    return EvaluationResult(0.0, False, f"expected one of {candidates!r}, got '{response.strip()[:80]}'")


_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _extract_number(text: str, strategy: str = "last") -> float | None:
    """Extract a numeric answer from free-form text (handles commas, sci notation, ``#### 42``)."""
    # Prefer explicit GSM8K-style marker when present.
    marker = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text)
    if marker:
        try:
            return float(marker.group(1).replace(",", ""))
        except ValueError:
            pass

    matches = _NUMBER_RE.findall(text)
    if not matches:
        return None
    raw = matches[0] if strategy == "first" else matches[-1]
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def eval_numeric_tolerance(response: str, expected: Any, options: dict[str, Any]) -> EvaluationResult:
    """Extract a numeric value from ``response`` and verify it falls within tolerance."""
    if expected is None:
        return EvaluationResult(0.0, False, "missing expected numeric value")

    target = float(expected)
    abs_tol = float(options.get("abs_tol", 1e-4))
    rel_tol = float(options.get("rel_tol", 1e-4))
    strategy = str(options.get("strategy", "last"))

    extracted = _extract_number(response, strategy=strategy)
    if extracted is None:
        return EvaluationResult(0.0, False, f"no number found in response: '{response.strip()[:80]}'")

    if math.isclose(extracted, target, rel_tol=rel_tol, abs_tol=abs_tol):
        return EvaluationResult(1.0, True, f"numeric match: {extracted} ≈ {target}")

    diff = abs(extracted - target)
    return EvaluationResult(0.0, False, f"extracted {extracted}, expected {target} (diff={diff:.6g})")


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _extract_json_payload(text: str) -> tuple[Any, str | None]:
    """Attempt to parse raw JSON or extract the first JSON object/array from a response."""
    stripped = text.strip()
    try:
        return json.loads(stripped), None
    except json.JSONDecodeError:
        pass

    for match in _FENCED_JSON_RE.finditer(text):
        block = match.group(1).strip()
        try:
            return json.loads(block), None
        except json.JSONDecodeError:
            continue

    # Fallback: locate outermost {...} or [...]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = stripped.find(open_ch)
        end = stripped.rfind(close_ch)
        if start != -1 and end > start:
            candidate = stripped[start : end + 1]
            try:
                return json.loads(candidate), None
            except json.JSONDecodeError:
                continue

    return None, "invalid or missing JSON payload"


def _validate_schema(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate a decoded JSON value against a lightweight JSON Schema subset."""
    errors: list[str] = []
    expected_type = schema.get("type")

    type_map = {
        "object": dict,
        "array": list,
        "string": str,
        "number": (int, float),
        "integer": int,
        "boolean": bool,
        "null": type(None),
    }

    if expected_type is not None:
        allowed_types = expected_type if isinstance(expected_type, list) else [expected_type]
        matched = False
        for t in allowed_types:
            py_type = type_map.get(t)
            if py_type is None:
                continue
            if t in ("integer", "number") and isinstance(value, bool):
                continue
            if isinstance(value, py_type):
                matched = True
                break
        if not matched:
            errors.append(f"{path}: expected type {expected_type}, got {type(value).__name__}")
            return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: len({len(value)}) < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: len({len(value)}) > maxLength {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: '{value}' does not match pattern /{schema['pattern']}/")

    if isinstance(value, dict):
        required = schema.get("required", [])
        for key in required:
            if key not in value:
                errors.append(f"{path}: missing required key '{key}'")
        properties = schema.get("properties", {})
        for key, prop_schema in properties.items():
            if key in value:
                errors.extend(_validate_schema(value[key], prop_schema, f"{path}.{key}"))
        if schema.get("additionalProperties") is False and properties:
            extras = [k for k in value if k not in properties]
            if extras:
                errors.append(f"{path}: unexpected keys {extras}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: len({len(value)}) < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: len({len(value)}) > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(_validate_schema(item, item_schema, f"{path}[{idx}]"))

    return errors


def eval_json_schema(response: str, expected: Any, options: dict[str, Any]) -> EvaluationResult:
    """Validate that a response contains valid JSON matching a JSON Schema definition."""
    payload, err = _extract_json_payload(response)
    if err is not None:
        return EvaluationResult(0.0, False, err)

    schema = expected if isinstance(expected, dict) else options.get("schema", {})
    if not schema:
        return EvaluationResult(1.0, True, "valid JSON")

    errors = _validate_schema(payload, schema)
    if not errors:
        # Optional exact field checks (e.g., verify extracted values match source text).
        expected_values = options.get("expected_values") or {}
        value_mismatches = []
        if isinstance(payload, dict):
            for k, exp_v in expected_values.items():
                actual_v = payload.get(k)
                if isinstance(actual_v, str) and isinstance(exp_v, str):
                    if actual_v.strip().lower() != exp_v.strip().lower():
                        value_mismatches.append(f"{k}: got {actual_v!r}, expected {exp_v!r}")
                elif actual_v != exp_v:
                    value_mismatches.append(f"{k}: got {actual_v!r}, expected {exp_v!r}")
        if not value_mismatches:
            return EvaluationResult(1.0, True, "valid JSON matching schema")
        return EvaluationResult(0.5, False, "schema valid; value mismatch: " + "; ".join(value_mismatches))

    return EvaluationResult(0.0, False, "; ".join(errors[:4]))


def eval_keywords(response: str, expected: Any, options: dict[str, Any]) -> EvaluationResult:
    """Score coverage of required keywords (or synonym groups) in ``response``."""
    keywords = expected if isinstance(expected, list) else options.get("keywords", [])
    if not keywords:
        return EvaluationResult(1.0, True, "no keywords configured")

    case_sensitive = bool(options.get("case_sensitive", False))
    pass_threshold = float(options.get("pass_threshold", 0.8))
    haystack = response if case_sensitive else response.lower()

    matched = []
    missing = []
    for item in keywords:
        # Allow synonym list: ["big-o", "o(n log n)"]
        group = item if isinstance(item, list) else [item]
        hit = any((str(g) if case_sensitive else str(g).lower()) in haystack for g in group)
        if hit:
            matched.append(group[0])
        else:
            missing.append(group[0])

    score = len(matched) / len(keywords)
    passed = score >= pass_threshold
    detail = f"matched {len(matched)}/{len(keywords)} keywords"
    if missing:
        detail += f" (missing: {', '.join(str(m) for m in missing[:4])})"
    return EvaluationResult(round(score, 4), passed, detail)


def eval_regex(response: str, expected: Any, options: dict[str, Any]) -> EvaluationResult:
    """Match a regular expression pattern against ``response``."""
    pattern = str(expected)
    flags = 0
    if options.get("ignore_case", True):
        flags |= re.IGNORECASE
    if options.get("multiline", True):
        flags |= re.MULTILINE
    if options.get("dotall", False):
        flags |= re.DOTALL

    match = re.search(pattern, response, flags=flags)
    if match:
        return EvaluationResult(1.0, True, f"regex matched: '{match.group(0)[:60]}'")
    return EvaluationResult(0.0, False, f"regex /{pattern}/ did not match response")


_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+\-]*)\n([\s\S]*?)```")


def eval_code_block(response: str, expected: Any, options: dict[str, Any]) -> EvaluationResult:
    """Verify fenced code block presence, optional language, required constructs, and Python AST syntax."""
    required_lang = str(options.get("language", "")).strip().lower()
    check_syntax = bool(options.get("check_syntax", True))
    required_patterns = options.get("required_patterns") or (expected if isinstance(expected, list) else [])

    blocks = _CODE_BLOCK_RE.findall(response)
    if not blocks:
        return EvaluationResult(0.0, False, "no fenced code block found")

    selected_code = None
    selected_lang = ""
    for lang, code in blocks:
        lang_norm = lang.strip().lower()
        if not required_lang or lang_norm == required_lang or (required_lang == "python" and lang_norm in ("py", "")):
            selected_lang = lang_norm or required_lang
            selected_code = code
            break

    if selected_code is None:
        found = [b[0] or "plain" for b in blocks]
        return EvaluationResult(0.0, False, f"expected '{required_lang}' block, found {found}")

    issues: list[str] = []
    score_parts: list[float] = [0.25]  # Has valid fenced code block

    if check_syntax and selected_lang in ("python", "py"):
        try:
            ast.parse(selected_code)
            score_parts.append(0.35)
        except SyntaxError as exc:
            issues.append(f"python syntax error line {exc.lineno}: {exc.msg}")
            score_parts.append(0.0)
    else:
        score_parts.append(0.35)

    if required_patterns:
        hits = 0
        for pat in required_patterns:
            pat_str = str(pat)
            if re.search(pat_str, selected_code):
                hits += 1
            else:
                issues.append(f"missing pattern '{pat_str}'")
        score_parts.append(0.40 * (hits / len(required_patterns)))
    else:
        score_parts.append(0.40)

    total_score = round(sum(score_parts), 4)
    passed = not issues
    detail = "code block valid" if passed else "; ".join(issues[:4])
    return EvaluationResult(total_score, passed, detail)


_EVALUATORS = {
    "exact_match": eval_exact_match,
    "numeric_tolerance": eval_numeric_tolerance,
    "json_schema": eval_json_schema,
    "keywords": eval_keywords,
    "regex": eval_regex,
    "code_block": eval_code_block,
}


def evaluate_task(task: BenchmarkTask, response: str) -> EvaluationResult:
    """Dispatch response grading to the task's configured evaluator."""
    fn = _EVALUATORS.get(task.evaluator)
    if fn is None:
        raise ValueError(
            f"Unknown evaluator '{task.evaluator}' on task '{task.id}'. "
            f"Available: {', '.join(_EVALUATORS.keys())}"
        )
    return fn(response, task.expected, task.options)
