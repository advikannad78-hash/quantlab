"""quantlab — Local LLM Benchmark & Quantization Lab."""

from .evaluators import EvaluationResult, evaluate_task
from .memory import (
    QUANT_PROFILES,
    MemoryEstimate,
    QuantProfile,
    estimate_vram_gb,
    infer_params_and_quant,
)
from .metrics import (
    compute_model_summary,
    compute_pareto_frontier,
    compute_perplexity_and_entropy,
    percentile,
)
from .report import render_html_report
from .runner import BenchmarkRunner
from .suite import load_run, load_suite, save_run
from .types import (
    BenchmarkRun,
    BenchmarkSuite,
    BenchmarkTask,
    ModelSpec,
    ModelSummary,
    TaskResult,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BenchmarkRun",
    "BenchmarkRunner",
    "BenchmarkSuite",
    "BenchmarkTask",
    "EvaluationResult",
    "MemoryEstimate",
    "ModelSpec",
    "ModelSummary",
    "QUANT_PROFILES",
    "QuantProfile",
    "TaskResult",
    "compute_model_summary",
    "compute_pareto_frontier",
    "compute_perplexity_and_entropy",
    "estimate_vram_gb",
    "evaluate_task",
    "infer_params_and_quant",
    "load_run",
    "load_suite",
    "percentile",
    "render_html_report",
    "save_run",
]
