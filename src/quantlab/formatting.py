"""GitHub-flavored Markdown, CSV, and terminal text formatters for benchmark results."""

from __future__ import annotations

import csv
import io

from .runner import compare_summaries
from .types import BenchmarkRun


def _fmt_ppl(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "—"


_CATEGORY_LABELS = {
    "qa": "QA",
    "json_extraction": "JSON Extraction",
}


def _fmt_category(cat: str) -> str:
    return _CATEGORY_LABELS.get(cat.lower(), cat.replace("_", " ").title())


def format_markdown(run: BenchmarkRun, baseline: str | None = None, include_categories: bool = True) -> str:
    """Render a copy-paste GitHub Markdown benchmark summary table."""
    lines: list[str] = []
    title = f"## quantlab Benchmark Results — `{run.suite_name}` (v{run.suite_version})"
    lines.append(title)
    lines.append("")
    if run.is_mock or run.disclaimer:
        note = run.disclaimer or "Generated with offline mock calibration backend (illustrative data)."
        lines.append(f"> **Note:** {note}")
        lines.append("")

    ordered = sorted(run.summaries, key=lambda s: (-s.accuracy, -s.tps_mean))
    headers = [
        "Model",
        "Quant",
        "VRAM (GB)",
        "Accuracy",
        "TTFT p50 / p95 (ms)",
        "Speed tok/s (p50/p95)",
        "Latency p50 (ms)",
        "PPL",
        "Qual/GB",
        "Pareto",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

    for s in ordered:
        pareto_badge = "★ Optimal" if s.pareto_optimal else "—"
        lines.append(
            f"| `{s.label}` | `{s.quant}` | {s.total_vram_gb:.2f} | "
            f"{s.accuracy * 100:.1f}% | {s.ttft_p50_ms:.0f} / {s.ttft_p95_ms:.0f} | "
            f"{s.tps_mean:.1f} ({s.tps_p50:.1f}/{s.tps_p95:.1f}) | "
            f"{s.latency_p50_ms:.0f} | {_fmt_ppl(s.perplexity)} | {s.quality_per_gb:.2f} | {pareto_badge} |"
        )

    if include_categories and run.categories:
        lines.append("")
        lines.append("### Accuracy by Category")
        lines.append("")
        cat_headers = ["Model"] + [_fmt_category(c) for c in run.categories]
        lines.append("| " + " | ".join(cat_headers) + " |")
        lines.append("| :--- | " + " | ".join("---:" for _ in run.categories) + " |")
        for s in ordered:
            vals = [f"{s.category_scores.get(c, 0.0) * 100:.0f}%" for c in run.categories]
            lines.append(f"| `{s.label}` | " + " | ".join(vals) + " |")

    if len(run.summaries) >= 2:
        base_summary, rows = compare_summaries(ordered, baseline_label=baseline)
        lines.append("")
        lines.append(f"### Quantization Delta vs. `{base_summary.label}`")
        lines.append("")
        lines.append("| Model | Δ Acc (pp) | Speedup | Δ TTFT p50 | VRAM Saved | Δ PPL |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for r in rows:
            acc_str = "baseline" if r.is_baseline else f"{r.delta_accuracy_pp:+.2f}"
            spd_str = "1.00×" if r.is_baseline else f"{r.speedup_x:.2f}×"
            ttft_str = "baseline" if r.is_baseline else f"{r.delta_ttft_ms:+.0f} ms"
            vram_str = "baseline" if r.is_baseline else f"{r.vram_saved_pct:+.1f}%"
            ppl_str = "—" if r.delta_perplexity is None else ("baseline" if r.is_baseline else f"{r.delta_perplexity:+.2f}")
            lines.append(f"| `{r.label}` | {acc_str} | {spd_str} | {ttft_str} | {vram_str} | {ppl_str} |")

    lines.append("")
    lines.append(
        f"_Run `{run.run_id}` • {run.created_at} • {run.metadata.get('task_count', len(run.results))} tasks_"
    )
    return "\n".join(lines) + "\n"


def format_comparison_text(run: BenchmarkRun, baseline: str | None = None) -> str:
    """Render a compact ASCII comparison table suitable for terminal output."""
    base_summary, rows = compare_summaries(run.summaries, baseline_label=baseline)
    out: list[str] = []
    if run.is_mock:
        out.append("[DEMO / MOCK DATA] Offline calibration run — not live GPU measurements.")
    out.append(f"Suite: {run.suite_name} v{run.suite_version} | Baseline: {base_summary.label}")
    out.append("-" * 102)
    header = (
        f"{'Model':<26} {'Quant':<7} {'VRAM':>7} {'Saved':>7} {'Acc%':>6} {'Δpp':>6} "
        f"{'tok/s':>7} {'Spd':>6} {'TTFT50':>7} {'PPL':>6} {'Par':>4}"
    )
    out.append(header)
    out.append("-" * 102)
    for r in rows:
        ppl_str = f"{r.perplexity:.2f}" if r.perplexity is not None else "—"
        par_str = "★" if r.pareto_optimal else ""
        out.append(
            f"{r.label[:26]:<26} {r.quant:<7} {r.total_vram_gb:>6.2f}G {r.vram_saved_pct:>+6.1f}% "
            f"{r.accuracy_pct:>5.1f}% {r.delta_accuracy_pp:>+5.1f} {r.tps_mean:>7.1f} "
            f"{r.speedup_x:>5.2f}x {r.ttft_p50_ms:>6.0f}m {ppl_str:>6} {par_str:>4}"
        )
    out.append("-" * 102)
    return "\n".join(out)


def format_summaries_csv(run: BenchmarkRun) -> str:
    """Export model summary metrics as CSV."""
    buf = io.StringIO()
    cat_cols = [f"cat_{c}" for c in run.categories]
    fieldnames = [
        "label",
        "model_id",
        "backend",
        "params_b",
        "quant",
        "bits_per_weight",
        "context_length",
        "weights_gb",
        "kv_cache_gb",
        "overhead_gb",
        "total_vram_gb",
        "accuracy",
        "pass_rate",
        "tasks_total",
        "tasks_passed",
        "errors",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "tps_mean",
        "tps_p50",
        "tps_p95",
        "latency_p50_ms",
        "latency_p95_ms",
        "perplexity",
        "entropy",
        "quality_per_gb",
        "pareto_optimal",
    ] + cat_cols

    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for s in run.summaries:
        row = {k: getattr(s, k) for k in fieldnames if not k.startswith("cat_")}
        for c in run.categories:
            row[f"cat_{c}"] = s.category_scores.get(c, "")
        writer.writerow(row)
    return buf.getvalue()


def format_results_csv(run: BenchmarkRun) -> str:
    """Export raw per-task results as CSV."""
    buf = io.StringIO()
    fieldnames = [
        "model_label",
        "task_id",
        "category",
        "evaluator",
        "trial",
        "passed",
        "score",
        "ttft_ms",
        "latency_ms",
        "tokens_per_sec",
        "prompt_tokens",
        "completion_tokens",
        "perplexity",
        "entropy",
        "eval_detail",
        "error",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in run.results:
        writer.writerow({k: getattr(r, k) for k in fieldnames})
    return buf.getvalue()
