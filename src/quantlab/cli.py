"""Command-line interface for quantlab."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .clients import BackendError, OllamaClient
from .formatting import format_comparison_text, format_markdown, format_summaries_csv
from .memory import QUANT_PROFILES, infer_params_and_quant, normalize_quant_name
from .report import write_html_report
from .runner import BenchmarkRunner
from .suite import load_default_suite, load_run, load_suite, save_run
from .types import ModelSpec


def _parse_model_spec(raw: str, default_backend: str, default_base_url: str | None, context_length: int) -> ModelSpec:
    """Parse ``model_id`` or ``model_id@quant`` or ``label=model_id@quant:8b`` into a ``ModelSpec``."""
    spec_str = raw.strip()
    label_override: str | None = None
    if "=" in spec_str:
        label_override, spec_str = spec_str.split("=", 1)
        label_override = label_override.strip()

    quant_override: str | None = None
    if "@" in spec_str:
        spec_str, quant_part = spec_str.rsplit("@", 1)
        quant_override = normalize_quant_name(quant_part)

    model_id = spec_str.strip()
    params_b, inferred_quant = infer_params_and_quant(model_id, default_params_b=8.0, default_quant="Q4_K_M")
    quant = quant_override or inferred_quant
    label = label_override or f"{model_id} ({quant})"

    return ModelSpec(
        label=label,
        model_id=model_id,
        backend=default_backend,
        params_b=params_b,
        quant=quant,
        context_length=context_length,
        base_url=default_base_url,
    )


def _cmd_list_ollama(args: argparse.Namespace) -> int:
    client = OllamaClient(base_url=args.url, timeout=args.timeout)
    try:
        models = client.list_models()
    except BackendError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not models:
        print(f"No models installed at {args.url}.")
        return 0

    print(f"Installed Ollama models at {args.url} ({len(models)} total):")
    print(f"{'Model Tag':<34} {'Size (GB)':>10} {'Params':>9} {'Quant':>9}")
    print("-" * 66)
    for m in models:
        name = str(m.get("name") or m.get("model") or "unknown")
        size_gb = float(m.get("size") or 0) / (1024 ** 3)
        details = m.get("details") or {}
        param_size = str(details.get("parameter_size") or "")
        quant_lvl = str(details.get("quantization_level") or "")
        if not param_size or not quant_lvl:
            p_b, q_inferred = infer_params_and_quant(name)
            param_size = param_size or f"{p_b:g}B"
            quant_lvl = quant_lvl or q_inferred
        print(f"{name:<34} {size_gb:>9.2f}G {param_size:>9} {quant_lvl:>9}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite) if args.suite else load_default_suite()
    models = [
        _parse_model_spec(m, args.backend, args.base_url, args.context_length)
        for m in args.models
    ]
    categories = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None

    runner = BenchmarkRunner(
        timeout=args.timeout,
        api_key=args.api_key,
        request_logprobs=not args.no_logprobs,
        seed=args.seed,
    )
    run = runner.run(
        suite=suite,
        models=models,
        repeats=args.repeats,
        warmup=args.warmup,
        categories=categories,
        progress_cb=(None if args.quiet else lambda msg: print(msg)),
    )

    out_json = Path(args.output)
    save_run(run, out_json)
    print(f"\nSaved results JSON -> {out_json}")

    if args.html:
        out_html = write_html_report(run, args.html)
        print(f"Saved interactive HTML report -> {out_html}")

    if args.markdown:
        out_md = Path(args.markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(format_markdown(run), encoding="utf-8")
        print(f"Saved Markdown summary -> {out_md}")

    if args.csv:
        out_csv = Path(args.csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_csv.write_text(format_summaries_csv(run), encoding="utf-8")
        print(f"Saved CSV summary -> {out_csv}")

    if not args.quiet:
        print()
        print(format_comparison_text(run))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    run = load_run(args.results)
    if args.format == "markdown":
        print(format_markdown(run, baseline=args.baseline), end="")
    elif args.format == "csv":
        print(format_summaries_csv(run), end="")
    else:
        print(format_comparison_text(run, baseline=args.baseline))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run = load_run(args.results)
    out = write_html_report(run, args.output)
    print(f"Generated interactive HTML report -> {out}")
    return 0


def _cmd_markdown(args: argparse.Namespace) -> int:
    run = load_run(args.results)
    md = format_markdown(run, baseline=args.baseline, include_categories=not args.no_categories)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"Saved Markdown benchmark table -> {out}")
    else:
        print(md, end="")
    return 0


def demo_model_specs(context_length: int = 4096) -> list[ModelSpec]:
    """Curated multi-quant Llama-3.1-8B lineup for the offline ``quantlab demo`` showcase."""
    return [
        ModelSpec("llama3.1:8b (FP16)", "llama3.1:8b-instruct-fp16", "mock", 8.0, "FP16", context_length),
        ModelSpec("llama3.1:8b (Q8_0)", "llama3.1:8b-instruct-q8_0", "mock", 8.0, "Q8_0", context_length),
        ModelSpec("llama3.1:8b (Q6_K)", "llama3.1:8b-instruct-q6_k", "mock", 8.0, "Q6_K", context_length),
        ModelSpec("llama3.1:8b (Q5_K_M)", "llama3.1:8b-instruct-q5_k_m", "mock", 8.0, "Q5_K_M", context_length),
        ModelSpec("llama3.1:8b (Q4_K_M)", "llama3.1:8b-instruct-q4_k_m", "mock", 8.0, "Q4_K_M", context_length),
        ModelSpec("llama3.1:8b (Q4_0)", "llama3.1:8b-instruct-q4_0", "mock", 8.0, "Q4_0", context_length),
        ModelSpec("llama3.1:8b (Q3_K_M)", "llama3.1:8b-instruct-q3_k_m", "mock", 8.0, "Q3_K_M", context_length),
        ModelSpec("llama3.1:8b (Q2_K)", "llama3.1:8b-instruct-q2_k", "mock", 8.0, "Q2_K", context_length),
    ]


def _cmd_demo(args: argparse.Namespace) -> int:
    suite = load_suite(args.suite) if args.suite else load_default_suite()
    models = demo_model_specs(context_length=args.context_length)
    runner = BenchmarkRunner(seed=args.seed)
    run = runner.run(
        suite=suite,
        models=models,
        repeats=args.repeats,
        warmup=False,
        run_id="demo-llama31-8b-quants",
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = save_run(run, out_dir / "results.json")
    html_path = write_html_report(run, out_dir / "report.html")
    md_path = out_dir / "BENCHMARK.md"
    md_path.write_text(format_markdown(run, baseline="llama3.1:8b (FP16)"), encoding="utf-8")
    csv_path = out_dir / "summaries.csv"
    csv_path.write_text(format_summaries_csv(run), encoding="utf-8")

    print(format_comparison_text(run, baseline="llama3.1:8b (FP16)"))
    print()
    print(f"Artifacts written to {out_dir}:")
    print(f"  JSON results : {json_path}")
    print(f"  HTML report  : {html_path}")
    print(f"  Markdown     : {md_path}")
    print(f"  CSV summary  : {csv_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantlab",
        description="Local LLM Benchmark & Quantization Lab (Ollama / llama.cpp / OpenAI-compatible)",
        epilog=f"Supported quantization profiles: {', '.join(QUANT_PROFILES.keys())}",
    )
    parser.add_argument("--version", action="version", version=f"quantlab {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # list-ollama
    p_list = sub.add_parser("list-ollama", help="List locally installed models from an Ollama server")
    p_list.add_argument("--url", default="http://127.0.0.1:11434", help="Ollama base URL")
    p_list.add_argument("--timeout", type=float, default=15.0, help="Request timeout in seconds")
    p_list.set_defaults(func=_cmd_list_ollama)

    # run
    p_run = sub.add_parser("run", help="Run a benchmark suite against one or more models/quantizations")
    p_run.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model specs: e.g. llama3.1:8b@Q4_K_M or custom=model_id@Q8_0",
    )
    p_run.add_argument(
        "--backend",
        default="ollama",
        choices=["ollama", "openai", "llamacpp", "mock"],
        help="Inference backend (default: ollama)",
    )
    p_run.add_argument("--base-url", default=None, help="Override server base URL")
    p_run.add_argument("--api-key", default=None, help="Optional bearer token for OpenAI-compatible APIs")
    p_run.add_argument("--suite", default=None, help="Path to benchmark suite JSON (default: built-in/examples)")
    p_run.add_argument("--categories", default=None, help="Comma-separated category filter")
    p_run.add_argument("--context-length", type=int, default=4096, help="Context length for KV cache estimation & num_ctx")
    p_run.add_argument("--repeats", type=int, default=1, help="Trials per task")
    p_run.add_argument("--warmup", action="store_true", help="Run one unmeasured warmup request per model")
    p_run.add_argument("--no-logprobs", action="store_true", help="Disable logprobs request on OpenAI/llama.cpp")
    p_run.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds")
    p_run.add_argument("--seed", type=int, default=42, help="Deterministic seed for mock backend")
    p_run.add_argument("-o", "--output", default="quantlab_results.json", help="Output JSON results path")
    p_run.add_argument("--html", default=None, help="Optional interactive HTML report output path")
    p_run.add_argument("--markdown", default=None, help="Optional Markdown summary output path")
    p_run.add_argument("--csv", default=None, help="Optional CSV summary output path")
    p_run.add_argument("-q", "--quiet", action="store_true", help="Suppress progress logs")
    p_run.set_defaults(func=_cmd_run)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare quantizations in a saved results JSON against a baseline")
    p_cmp.add_argument("results", help="Path to quantlab results JSON")
    p_cmp.add_argument("--baseline", default=None, help="Baseline model label, quant, or model_id")
    p_cmp.add_argument("--format", choices=["table", "markdown", "csv"], default="table", help="Output format")
    p_cmp.set_defaults(func=_cmd_compare)

    # report
    p_rep = sub.add_parser("report", help="Generate a self-contained interactive HTML lab report (zero CDN)")
    p_rep.add_argument("results", help="Path to quantlab results JSON")
    p_rep.add_argument("-o", "--output", default="quantlab_report.html", help="Output HTML file path")
    p_rep.set_defaults(func=_cmd_report)

    # markdown
    p_md = sub.add_parser("markdown", help="Export copy-paste GitHub Markdown benchmark table")
    p_md.add_argument("results", help="Path to quantlab results JSON")
    p_md.add_argument("--baseline", default=None, help="Baseline model label for delta table")
    p_md.add_argument("--no-categories", action="store_true", help="Omit per-category breakdown table")
    p_md.add_argument("-o", "--output", default=None, help="Write Markdown to file instead of stdout")
    p_md.set_defaults(func=_cmd_markdown)

    # demo
    p_demo = sub.add_parser("demo", help="Run offline deterministic multi-quant demo and generate HTML/JSON/MD/CSV")
    p_demo.add_argument("--output-dir", default="quantlab_demo", help="Directory for generated demo artifacts")
    p_demo.add_argument("--suite", default=None, help="Optional custom suite JSON path")
    p_demo.add_argument("--context-length", type=int, default=4096, help="Context length for VRAM estimation")
    p_demo.add_argument("--repeats", type=int, default=1, help="Trials per task")
    p_demo.add_argument("--seed", type=int, default=42, help="Seed for deterministic mock calibration backend")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
