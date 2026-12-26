"""End-to-end tests for suite loading, runner orchestration, comparison, and CLI commands."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from quantlab.cli import main
from quantlab.formatting import format_markdown, format_summaries_csv
from quantlab.runner import BenchmarkRunner, compare_summaries
from quantlab.suite import load_default_suite, load_run, load_suite
from quantlab.types import BenchmarkTask, ModelSpec


def test_examples_suite_valid_and_covers_all_categories() -> None:
    suite = load_default_suite()
    cats = {t.category for t in suite.tasks}
    assert {"reasoning", "json_extraction", "coding", "math", "qa"}.issubset(cats)
    assert len(suite.tasks) >= 15


def test_suite_validation_rejects_duplicates(tmp_path: Path) -> None:
    bad = tmp_path / "bad_suite.json"
    bad.write_text(
        json.dumps(
            {
                "name": "bad",
                "tasks": [
                    {"id": "dup", "category": "qa", "prompt": "a", "evaluator": "exact_match"},
                    {"id": "dup", "category": "qa", "prompt": "b", "evaluator": "exact_match"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate task id"):
        load_suite(bad)


def test_runner_captures_backend_errors_without_aborting() -> None:
    class FlakyClient:
        def generate(self, spec: ModelSpec, task: BenchmarkTask):
            raise RuntimeError("simulated timeout")

    runner = BenchmarkRunner(client_factory=lambda _spec: FlakyClient())
    suite = load_default_suite()
    run = runner.run(suite, [ModelSpec("flaky", "flaky", "mock", 8.0, "Q4_K_M")], categories=["qa"])
    assert run.summaries[0].errors == len([t for t in suite.tasks if t.category == "qa"])
    assert run.summaries[0].accuracy == 0.0


def test_compare_summaries_and_markdown_csv() -> None:
    suite = load_default_suite()
    models = [
        ModelSpec("m-fp16", "llama3.1:8b-fp16", "mock", 8.0, "FP16"),
        ModelSpec("m-q4km", "llama3.1:8b-q4_k_m", "mock", 8.0, "Q4_K_M"),
    ]
    run = BenchmarkRunner(seed=42).run(suite, models, repeats=1)
    assert run.is_mock is True
    assert "mock" in run.disclaimer.lower() or "illustrative" in run.disclaimer.lower()

    base, rows = compare_summaries(run.summaries, baseline_label="m-fp16")
    assert base.label == "m-fp16"
    q4_row = next(r for r in rows if r.label == "m-q4km")
    assert q4_row.speedup_x > 1.5
    assert q4_row.vram_saved_pct > 50.0

    md = format_markdown(run)
    assert "## quantlab Benchmark Results" in md
    assert "| Model | Quant | VRAM (GB)" in md
    assert "Quantization Delta" in md

    csv_text = format_summaries_csv(run)
    assert "total_vram_gb" in csv_text
    assert "m-q4km" in csv_text


def test_cli_demo_compare_report_markdown_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    demo_dir = tmp_path / "demo_out"
    rc = main(["demo", "--output-dir", str(demo_dir), "--seed", "42"])
    assert rc == 0

    results_json = demo_dir / "results.json"
    report_html = demo_dir / "report.html"
    bench_md = demo_dir / "BENCHMARK.md"
    assert results_json.is_file() and results_json.stat().st_size > 1000
    assert report_html.is_file() and report_html.stat().st_size > 10000
    assert bench_md.is_file() and bench_md.stat().st_size > 400

    loaded = load_run(results_json)
    assert loaded.is_mock is True
    assert any(s.pareto_optimal for s in loaded.summaries)

    capsys.readouterr()
    assert main(["compare", str(results_json), "--baseline", "llama3.1:8b (FP16)"]) == 0
    assert "FP16" in capsys.readouterr().out

    out_md = tmp_path / "table.md"
    assert main(["markdown", str(results_json), "-o", str(out_md)]) == 0
    assert out_md.is_file() and "Accuracy by Category" in out_md.read_text(encoding="utf-8")

    out_html = tmp_path / "custom.html"
    assert main(["report", str(results_json), "-o", str(out_html)]) == 0
    assert out_html.is_file() and "paretoChart" in out_html.read_text(encoding="utf-8")


def test_cli_run_mock_and_categories(tmp_path: Path) -> None:
    out_json = tmp_path / "run.json"
    out_html = tmp_path / "run.html"
    rc = main(
        [
            "run",
            "--backend",
            "mock",
            "--models",
            "llama3.1:8b@FP16",
            "llama3.1:8b@Q4_K_M",
            "--categories",
            "math,reasoning",
            "--repeats",
            "2",
            "--output",
            str(out_json),
            "--html",
            str(out_html),
            "--quiet",
        ]
    )
    assert rc == 0
    run = load_run(out_json)
    assert set(run.categories) == {"math", "reasoning"}
    assert len(run.summaries) == 2
    assert out_html.is_file()


def test_cli_list_ollama_loopback(capsys: pytest.CaptureFixture[str]) -> None:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps(
                {
                    "models": [
                        {
                            "name": "mistral:7b-q4_k_m",
                            "size": 4_200_000_000,
                            "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"},
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        rc = main(["list-ollama", "--url", f"http://127.0.0.1:{port}"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "mistral:7b-q4_k_m" in out
        assert "Q4_K_M" in out
    finally:
        server.shutdown()
        server.server_close()
