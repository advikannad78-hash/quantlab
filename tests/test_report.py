"""Tests for self-contained zero-CDN interactive HTML report generation."""

from __future__ import annotations

import json
import re

from quantlab.report import render_html_report
from quantlab.runner import BenchmarkRunner
from quantlab.suite import load_default_suite
from quantlab.types import ModelSpec


def test_html_report_zero_cdn_and_all_panels() -> None:
    suite = load_default_suite()
    models = [
        ModelSpec("llama3.1:8b (FP16)", "llama3.1:8b-fp16", "mock", 8.0, "FP16"),
        ModelSpec("llama3.1:8b (Q4_K_M)", "llama3.1:8b-q4_k_m", "mock", 8.0, "Q4_K_M"),
    ]
    run = BenchmarkRunner(seed=7).run(suite, models)
    html_text = render_html_report(run)

    # Zero external CDN links/scripts
    assert not re.search(r'<script[^>]+src=["\']https?://', html_text, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html_text, re.IGNORECASE)

    # Required interactive panels & controls
    for marker in [
        'id="paretoChart"',
        'id="vramChart"',
        'id="catChart"',
        'id="whiskerChart"',
        'id="summaryTable"',
        'id="rawTable"',
        'id="btnCopyMd"',
        'id="btnDlMd"',
        'id="btnDlSumCsv"',
        'id="btnDlRawCsv"',
        'id="btnTheme"',
        "DEMO / CALIBRATION DATA",
    ]:
        assert marker in html_text

    # Embedded JSON parses cleanly
    match = re.search(r'<script id="quantlab-data" type="application/json">(.*?)</script>', html_text, re.DOTALL)
    assert match is not None
    embedded = json.loads(match.group(1))
    assert embedded["run"]["suite_name"] == suite.name
    assert len(embedded["run"]["summaries"]) == 2


def test_html_report_escapes_script_breakout() -> None:
    suite = load_default_suite()
    models = [ModelSpec("m1", "m1", "mock", 8.0, "Q4_K_M")]
    run = BenchmarkRunner(seed=1).run(suite, models, categories=["qa"])
    run.results[0].eval_detail = "</script><script>alert(1)</script>"
    html_text = render_html_report(run)
    assert "</script><script>alert(1)</script>" not in html_text
    assert "<\\/script>" in html_text
