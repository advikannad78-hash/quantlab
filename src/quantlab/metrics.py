"""Statistical aggregations, perplexity/entropy, VRAM efficiency, and Pareto frontier math."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

from .memory import estimate_vram_gb
from .types import ModelSpec, ModelSummary, TaskResult


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0 <= pct <= 100)."""
    if not values:
        return 0.0
    if pct <= 0:
        return float(min(values))
    if pct >= 100:
        return float(max(values))
    ordered = sorted(float(v) for v in values)
    rank = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean returning 0.0 for empty sequences."""
    return sum(values) / len(values) if values else 0.0


def compute_perplexity_and_entropy(
    token_logprobs: Sequence[float],
    top_logprob_lists: Sequence[Sequence[float]] | None = None,
) -> tuple[float | None, float | None]:
    """Compute token-level perplexity and average predictive entropy (nats) from log-probabilities.

    Perplexity is ``exp(-mean(logprobs))``.
    Entropy is computed from top-k candidate logprobs per token when provided
    (renormalized over the returned support), or approximated from token surprisal
    ``-mean(logprobs)`` (cross-entropy) when only chosen-token logprobs exist.
    """
    valid_lp = [float(lp) for lp in token_logprobs if lp is not None and math.isfinite(float(lp))]
    if not valid_lp:
        return None, None

    # Clamp negative mean log-prob to avoid OverflowError on corrupted streams
    avg_nll = max(0.0, min(20.0, -mean(valid_lp)))
    ppl = math.exp(avg_nll)

    entropy_values: list[float] = []
    if top_logprob_lists:
        for candidates in top_logprob_lists:
            finite = [float(c) for c in candidates if c is not None and math.isfinite(float(c))]
            if not finite:
                continue
            max_lp = max(finite)
            probs = [math.exp(c - max_lp) for c in finite]
            z = sum(probs)
            if z <= 0:
                continue
            norm_probs = [p / z for p in probs]
            h = -sum(p * math.log(p) for p in norm_probs if p > 0)
            entropy_values.append(h)

    entropy = mean(entropy_values) if entropy_values else avg_nll
    return round(ppl, 4), round(entropy, 4)


def compute_model_summary(spec: ModelSpec, results: Iterable[TaskResult]) -> ModelSummary:
    """Aggregate raw trial results into a ``ModelSummary`` with VRAM & efficiency metrics."""
    rows = [r for r in results if r.model_label == spec.label]
    mem = estimate_vram_gb(spec.params_b, spec.quant, context_length=spec.context_length)

    ok_rows = [r for r in rows if not r.error]
    errors = len(rows) - len(ok_rows)

    ttfts = [r.ttft_ms for r in ok_rows if r.ttft_ms >= 0]
    tps_vals = [r.tokens_per_sec for r in ok_rows if r.tokens_per_sec >= 0]
    latencies = [r.latency_ms for r in ok_rows if r.latency_ms >= 0]

    scores = [r.score for r in rows]
    passed_count = sum(1 for r in rows if r.passed and not r.error)

    accuracy = mean(scores) if rows else 0.0
    pass_rate = (passed_count / len(rows)) if rows else 0.0

    # Per-category mean accuracy
    by_cat: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_cat[r.category].append(r.score)
    category_scores = {cat: round(mean(vals), 4) for cat, vals in sorted(by_cat.items())}

    # Perplexity & entropy weighted by number of logprob tokens when present
    ppl_weighted_sum = 0.0
    ppl_weight = 0
    ent_weighted_sum = 0.0
    ent_weight = 0
    for r in ok_rows:
        w = r.token_logprobs_count if r.token_logprobs_count > 0 else 1
        if r.perplexity is not None and r.perplexity > 0:
            ppl_weighted_sum += math.log(r.perplexity) * w
            ppl_weight += w
        if r.entropy is not None and r.entropy >= 0:
            ent_weighted_sum += r.entropy * w
            ent_weight += w

    agg_ppl = round(math.exp(ppl_weighted_sum / ppl_weight), 4) if ppl_weight > 0 else None
    agg_ent = round(ent_weighted_sum / ent_weight, 4) if ent_weight > 0 else None

    # Quality-per-GB: accuracy percentage points per GiB of estimated VRAM
    quality_per_gb = round((accuracy * 100.0) / mem.total_vram_gb, 3) if mem.total_vram_gb > 0 else 0.0

    return ModelSummary(
        label=spec.label,
        model_id=spec.model_id,
        backend=spec.backend,
        params_b=mem.params_b,
        quant=mem.quant,
        bits_per_weight=mem.bits_per_weight,
        context_length=mem.context_length,
        weights_gb=mem.weights_gb,
        kv_cache_gb=mem.kv_cache_gb,
        overhead_gb=mem.overhead_gb,
        total_vram_gb=mem.total_vram_gb,
        accuracy=round(accuracy, 4),
        pass_rate=round(pass_rate, 4),
        tasks_total=len(rows),
        tasks_passed=passed_count,
        errors=errors,
        ttft_mean_ms=round(mean(ttfts), 2),
        ttft_p50_ms=round(percentile(ttfts, 50), 2),
        ttft_p95_ms=round(percentile(ttfts, 95), 2),
        ttft_min_ms=round(min(ttfts), 2) if ttfts else 0.0,
        ttft_max_ms=round(max(ttfts), 2) if ttfts else 0.0,
        tps_mean=round(mean(tps_vals), 2),
        tps_p50=round(percentile(tps_vals, 50), 2),
        tps_p95=round(percentile(tps_vals, 95), 2),
        latency_mean_ms=round(mean(latencies), 2),
        latency_p50_ms=round(percentile(latencies, 50), 2),
        latency_p95_ms=round(percentile(latencies, 95), 2),
        latency_min_ms=round(min(latencies), 2) if latencies else 0.0,
        latency_max_ms=round(max(latencies), 2) if latencies else 0.0,
        perplexity=agg_ppl,
        entropy=agg_ent,
        quality_per_gb=quality_per_gb,
        pareto_optimal=False,
        category_scores=category_scores,
    )


def compute_pareto_frontier(summaries: Sequence[ModelSummary]) -> list[str]:
    """Identify the 2D Pareto-optimal (non-dominated) set maximizing speed (tps_mean) and quality (accuracy).

    Returns the labels ordered by increasing ``tps_mean`` (ideal for drawing a frontier polyline).
    Also mutates ``summary.pareto_optimal`` in place for convenience.
    """
    eps = 1e-9
    frontier: list[ModelSummary] = []

    for candidate in summaries:
        dominated = False
        for other in summaries:
            if other is candidate:
                continue
            no_worse_speed = other.tps_mean >= candidate.tps_mean - eps
            no_worse_quality = other.accuracy >= candidate.accuracy - eps
            strictly_better = (other.tps_mean > candidate.tps_mean + eps) or (
                other.accuracy > candidate.accuracy + eps
            )
            if no_worse_speed and no_worse_quality and strictly_better:
                dominated = True
                break
        candidate.pareto_optimal = not dominated
        if candidate.pareto_optimal:
            frontier.append(candidate)

    frontier.sort(key=lambda s: (s.tps_mean, -s.accuracy))
    return [s.label for s in frontier]
