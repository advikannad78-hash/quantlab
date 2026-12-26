"""Tests for statistical metrics, perplexity/entropy, and Pareto frontier."""

from __future__ import annotations

import math

import pytest

from quantlab.metrics import (
    compute_model_summary,
    compute_pareto_frontier,
    compute_perplexity_and_entropy,
    percentile,
)
from quantlab.types import ModelSpec, TaskResult


def test_percentile_linear_interpolation() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([10.0], 95) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)
    assert percentile([10.0, 20.0, 30.0, 40.0], 0) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 100) == 40.0


def test_perplexity_and_entropy_math() -> None:
    # Uniform logprobs = -ln(4) => perplexity = 4.0, entropy = ln(4)
    lp = -math.log(4.0)
    ppl, ent = compute_perplexity_and_entropy([lp, lp, lp])
    assert ppl == pytest.approx(4.0, rel=1e-3)
    assert ent == pytest.approx(math.log(4.0), rel=1e-3)

    # With top-k logprobs distribution (two equal candidates -> entropy ln(2))
    ppl2, ent2 = compute_perplexity_and_entropy(
        [-0.5, -0.5],
        top_logprob_lists=[[-0.693147, -0.693147], [-1.0, -1.0]],
    )
    assert ppl2 == pytest.approx(math.exp(0.5), rel=1e-3)
    assert ent2 == pytest.approx(math.log(2.0), rel=1e-3)

    assert compute_perplexity_and_entropy([]) == (None, None)


def test_model_summary_and_quality_per_gb() -> None:
    spec = ModelSpec("m-q4", "llama3:8b-q4_k_m", "openai", 8.0, "Q4_K_M", 4096)
    rows = [
        TaskResult("m-q4", "t1", "math", "numeric_tolerance", 1, 20, 40, 100.0, 600.0, 80.0, "ok", 1.0, True, perplexity=4.0, entropy=0.9, token_logprobs_count=40),
        TaskResult("m-q4", "t2", "qa", "keywords", 1, 20, 60, 140.0, 900.0, 60.0, "ok", 0.5, False, perplexity=9.0, entropy=1.2, token_logprobs_count=60),
    ]
    summary = compute_model_summary(spec, rows)
    assert summary.accuracy == pytest.approx(0.75)
    assert summary.pass_rate == pytest.approx(0.5)
    assert summary.ttft_p50_ms == pytest.approx(120.0)
    assert summary.tps_mean == pytest.approx(70.0)
    assert summary.quality_per_gb == pytest.approx((75.0 / summary.total_vram_gb), rel=1e-2)
    assert summary.perplexity is not None and 4.0 < summary.perplexity < 9.0
    assert summary.category_scores == {"math": 1.0, "qa": 0.5}


def test_pareto_frontier_excludes_dominated_points() -> None:
    def _mk(label: str, quant: str, acc: float, tps: float) -> ModelSpec:
        return ModelSpec(label, label, "mock", 8.0, quant)

    s_a = compute_model_summary(_mk("A", "FP16", 0.95, 20.0), [TaskResult("A", "t", "c", "e", 1, 1, 1, 10, 50, 20.0, "", 0.95, True)])
    s_b = compute_model_summary(_mk("B", "Q8_0", 0.93, 40.0), [TaskResult("B", "t", "c", "e", 1, 1, 1, 10, 50, 40.0, "", 0.93, True)])
    s_c = compute_model_summary(_mk("C", "Q4_0", 0.80, 35.0), [TaskResult("C", "t", "c", "e", 1, 1, 1, 10, 50, 35.0, "", 0.80, True)])  # Dominated by B!
    s_d = compute_model_summary(_mk("D", "Q4_K_M", 0.85, 65.0), [TaskResult("D", "t", "c", "e", 1, 1, 1, 10, 50, 65.0, "", 0.85, True)])

    frontier = compute_pareto_frontier([s_a, s_b, s_c, s_d])
    assert frontier == ["A", "B", "D"]
    assert s_a.pareto_optimal is True
    assert s_b.pareto_optimal is True
    assert s_c.pareto_optimal is False
    assert s_d.pareto_optimal is True
