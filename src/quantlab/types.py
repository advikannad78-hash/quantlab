"""Core data models for quantlab benchmark suites, executions, and summaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchmarkTask:
    """Single evaluation prompt with an evaluator specification."""

    id: str
    category: str
    prompt: str
    evaluator: str
    expected: Any = None
    system: str | None = None
    max_tokens: int = 256
    temperature: float = 0.0
    options: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkTask:
        return cls(
            id=str(data["id"]),
            category=str(data["category"]),
            prompt=str(data["prompt"]),
            evaluator=str(data["evaluator"]),
            expected=data.get("expected"),
            system=data.get("system"),
            max_tokens=int(data.get("max_tokens", 256)),
            temperature=float(data.get("temperature", 0.0)),
            options=dict(data.get("options") or {}),
            description=str(data.get("description", "")),
            weight=float(data.get("weight", 1.0)),
        )


@dataclass(frozen=True)
class BenchmarkSuite:
    """Collection of benchmark tasks."""

    name: str
    version: str
    description: str
    tasks: list[BenchmarkTask]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "metadata": self.metadata,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkSuite:
        tasks = [BenchmarkTask.from_dict(t) for t in data.get("tasks", [])]
        return cls(
            name=str(data.get("name", "unnamed-suite")),
            version=str(data.get("version", "1.0")),
            description=str(data.get("description", "")),
            tasks=tasks,
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ModelSpec:
    """Model & quantization configuration evaluated by a backend."""

    label: str
    model_id: str
    backend: str = "ollama"
    params_b: float = 8.0
    quant: str = "Q4_K_M"
    context_length: int = 4096
    base_url: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSpec:
        return cls(
            label=str(data["label"]),
            model_id=str(data["model_id"]),
            backend=str(data.get("backend", "ollama")),
            params_b=float(data.get("params_b", 8.0)),
            quant=str(data.get("quant", "Q4_K_M")),
            context_length=int(data.get("context_length", 4096)),
            base_url=data.get("base_url"),
            notes=str(data.get("notes", "")),
        )


@dataclass
class TaskResult:
    """Raw output, timing telemetry, optional logprobs stats, and grading for one task trial."""

    model_label: str
    task_id: str
    category: str
    evaluator: str
    trial: int
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    latency_ms: float
    tokens_per_sec: float
    response_text: str
    score: float
    passed: bool
    eval_detail: str = ""
    perplexity: float | None = None
    entropy: float | None = None
    error: str | None = None
    token_logprobs_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskResult:
        return cls(
            model_label=str(data["model_label"]),
            task_id=str(data["task_id"]),
            category=str(data["category"]),
            evaluator=str(data.get("evaluator", "")),
            trial=int(data.get("trial", 1)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            ttft_ms=float(data.get("ttft_ms", 0.0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            tokens_per_sec=float(data.get("tokens_per_sec", 0.0)),
            response_text=str(data.get("response_text", "")),
            score=float(data.get("score", 0.0)),
            passed=bool(data.get("passed", False)),
            eval_detail=str(data.get("eval_detail", "")),
            perplexity=float(data["perplexity"]) if data.get("perplexity") is not None else None,
            entropy=float(data["entropy"]) if data.get("entropy") is not None else None,
            error=str(data["error"]) if data.get("error") is not None else None,
            token_logprobs_count=int(data.get("token_logprobs_count", 0)),
        )


@dataclass
class ModelSummary:
    """Aggregated benchmark metrics for a single model/quantization entry."""

    label: str
    model_id: str
    backend: str
    params_b: float
    quant: str
    bits_per_weight: float
    context_length: int
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_vram_gb: float
    accuracy: float
    pass_rate: float
    tasks_total: int
    tasks_passed: int
    errors: int
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_min_ms: float
    ttft_max_ms: float
    tps_mean: float
    tps_p50: float
    tps_p95: float
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_min_ms: float
    latency_max_ms: float
    perplexity: float | None
    entropy: float | None
    quality_per_gb: float
    pareto_optimal: bool = False
    category_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSummary:
        return cls(
            label=str(data["label"]),
            model_id=str(data["model_id"]),
            backend=str(data.get("backend", "unknown")),
            params_b=float(data.get("params_b", 0.0)),
            quant=str(data.get("quant", "UNKNOWN")),
            bits_per_weight=float(data.get("bits_per_weight", 0.0)),
            context_length=int(data.get("context_length", 4096)),
            weights_gb=float(data.get("weights_gb", 0.0)),
            kv_cache_gb=float(data.get("kv_cache_gb", 0.0)),
            overhead_gb=float(data.get("overhead_gb", 0.0)),
            total_vram_gb=float(data.get("total_vram_gb", 0.0)),
            accuracy=float(data.get("accuracy", 0.0)),
            pass_rate=float(data.get("pass_rate", 0.0)),
            tasks_total=int(data.get("tasks_total", 0)),
            tasks_passed=int(data.get("tasks_passed", 0)),
            errors=int(data.get("errors", 0)),
            ttft_mean_ms=float(data.get("ttft_mean_ms", 0.0)),
            ttft_p50_ms=float(data.get("ttft_p50_ms", 0.0)),
            ttft_p95_ms=float(data.get("ttft_p95_ms", 0.0)),
            ttft_min_ms=float(data.get("ttft_min_ms", 0.0)),
            ttft_max_ms=float(data.get("ttft_max_ms", 0.0)),
            tps_mean=float(data.get("tps_mean", 0.0)),
            tps_p50=float(data.get("tps_p50", 0.0)),
            tps_p95=float(data.get("tps_p95", 0.0)),
            latency_mean_ms=float(data.get("latency_mean_ms", 0.0)),
            latency_p50_ms=float(data.get("latency_p50_ms", 0.0)),
            latency_p95_ms=float(data.get("latency_p95_ms", 0.0)),
            latency_min_ms=float(data.get("latency_min_ms", 0.0)),
            latency_max_ms=float(data.get("latency_max_ms", 0.0)),
            perplexity=float(data["perplexity"]) if data.get("perplexity") is not None else None,
            entropy=float(data["entropy"]) if data.get("entropy") is not None else None,
            quality_per_gb=float(data.get("quality_per_gb", 0.0)),
            pareto_optimal=bool(data.get("pareto_optimal", False)),
            category_scores={str(k): float(v) for k, v in (data.get("category_scores") or {}).items()},
        )


@dataclass
class BenchmarkRun:
    """Complete persisted output of a quantlab benchmark execution."""

    run_id: str
    created_at: str
    suite_name: str
    suite_version: str
    categories: list[str]
    models: list[ModelSpec]
    summaries: list[ModelSummary]
    results: list[TaskResult]
    is_mock: bool = False
    disclaimer: str = ""
    hardware: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "run_id": self.run_id,
            "created_at": self.created_at,
            "suite_name": self.suite_name,
            "suite_version": self.suite_version,
            "categories": self.categories,
            "is_mock": self.is_mock,
            "disclaimer": self.disclaimer,
            "hardware": self.hardware,
            "metadata": self.metadata,
            "models": [m.to_dict() for m in self.models],
            "summaries": [s.to_dict() for s in self.summaries],
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkRun:
        return cls(
            run_id=str(data.get("run_id", "unknown")),
            created_at=str(data.get("created_at", "")),
            suite_name=str(data.get("suite_name", "")),
            suite_version=str(data.get("suite_version", "1.0")),
            categories=[str(c) for c in data.get("categories", [])],
            models=[ModelSpec.from_dict(m) for m in data.get("models", [])],
            summaries=[ModelSummary.from_dict(s) for s in data.get("summaries", [])],
            results=[TaskResult.from_dict(r) for r in data.get("results", [])],
            is_mock=bool(data.get("is_mock", False)),
            disclaimer=str(data.get("disclaimer", "")),
            hardware=dict(data.get("hardware") or {}),
            metadata=dict(data.get("metadata") or {}),
        )
