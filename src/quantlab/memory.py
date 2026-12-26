"""Quantization profiles and VRAM/RAM footprint estimation."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class QuantProfile:
    """Effective bit-width and metadata for a GGUF / float quantization format."""

    name: str
    bits_per_weight: float
    kv_bits: float
    runtime_overhead_factor: float
    notes: str


# Effective bits per weight account for block quantization scales/zero-points
# (e.g., Q4_K_M ~ 4.85 bpw in llama.cpp GGML layouts, Q4_0 = 4.5 bpw with FP16 block scales).
QUANT_PROFILES: dict[str, QuantProfile] = {
    "FP16": QuantProfile("FP16", 16.00, 16.0, 1.08, "Half-precision baseline weights (16-bit)"),
    "Q8_0": QuantProfile("Q8_0", 8.50, 16.0, 1.08, "8-bit round-to-nearest with FP16 scales"),
    "Q6_K": QuantProfile("Q6_K", 6.57, 16.0, 1.08, "6-bit k-quant super-blocks"),
    "Q5_K_M": QuantProfile("Q5_K_M", 5.69, 16.0, 1.08, "5-bit mixed k-quant (recommended mid-tier)"),
    "Q4_K_M": QuantProfile("Q4_K_M", 4.85, 16.0, 1.09, "4-bit mixed k-quant (popular sweet spot)"),
    "Q4_0": QuantProfile("Q4_0", 4.50, 16.0, 1.09, "4-bit legacy uniform block quantization"),
    "Q3_K_M": QuantProfile("Q3_K_M", 3.91, 16.0, 1.10, "3-bit mixed k-quant (compact, mild degradation)"),
    "Q2_K": QuantProfile("Q2_K", 3.00, 16.0, 1.10, "2-bit aggressive k-quant (highest compression)"),
}

# Common aliases normalized onto canonical QUANT_PROFILES keys.
_QUANT_ALIASES: dict[str, str] = {
    "F16": "FP16",
    "BF16": "FP16",
    "FLOAT16": "FP16",
    "INT8": "Q8_0",
    "Q8": "Q8_0",
    "INT4": "Q4_0",
    "Q4": "Q4_K_M",
    "Q4_K": "Q4_K_M",
    "Q5_K": "Q5_K_M",
    "Q3_K": "Q3_K_M",
}


@dataclass(frozen=True)
class MemoryEstimate:
    """Breakdown of estimated GPU VRAM / unified RAM footprint in GiB."""

    params_b: float
    quant: str
    bits_per_weight: float
    context_length: int
    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_vram_gb: float


def normalize_quant_name(quant: str) -> str:
    """Normalize a quantization tag (case-insensitive) to a canonical key."""
    key = quant.strip().upper().replace("-", "_")
    if key in QUANT_PROFILES:
        return key
    if key in _QUANT_ALIASES:
        return _QUANT_ALIASES[key]
    raise ValueError(
        f"Unsupported quantization '{quant}'. Supported: {', '.join(QUANT_PROFILES.keys())}"
    )


def get_quant_profile(quant: str) -> QuantProfile:
    """Return the ``QuantProfile`` for the given quantization label."""
    return QUANT_PROFILES[normalize_quant_name(quant)]


def _estimate_kv_cache_gb(params_b: float, context_length: int, kv_bits: float) -> float:
    """Approximate KV cache footprint using GQA-aware scaling by model size.

    In modern decoder-only LLMs (e.g., Llama 3 8B/70B, Qwen 2.5, Mistral),
    KV bytes/token scale roughly with layer count * kv_heads * head_dim * 2 (K+V).
    Using GQA defaults (~0.128 MiB/token at FP16 for 8B, scaled smoothly with params_b).
    """
    if context_length <= 0 or params_b <= 0:
        return 0.0
    # Calibration points (FP16 KV cache bytes per token):
    # ~3B -> 0.06 MiB/tok, ~8B -> 0.125 MiB/tok, ~32B -> 0.25 MiB/tok, ~70B -> 0.31 MiB/tok
    fp16_mib_per_tok = 0.044 * (params_b ** 0.5)
    bytes_per_tok = fp16_mib_per_tok * (1024 * 1024) * (kv_bits / 16.0)
    return (bytes_per_tok * context_length) / (1024 ** 3)


def estimate_vram_gb(
    params_b: float,
    quant: str,
    context_length: int = 4096,
    kv_bits: float | None = None,
    runtime_base_gb: float = 0.35,
) -> MemoryEstimate:
    """Estimate model memory footprint (weights + KV cache + compute buffer overhead) in GiB.

    Args:
        params_b: Parameter count in billions (e.g., ``8.0`` for an 8B model).
        quant: Quantization scheme (``FP16``, ``Q8_0``, ``Q6_K``, ``Q5_K_M``, ``Q4_K_M``, ``Q4_0``, ``Q3_K_M``, ``Q2_K``).
        context_length: Active context window in tokens for KV cache sizing.
        kv_bits: Optional override for KV cache precision (defaults to profile ``kv_bits``, usually 16).
        runtime_base_gb: Fixed CUDA/Metal/compute-scratch baseline in GiB.
    """
    if params_b <= 0:
        raise ValueError(f"params_b must be positive, got {params_b}")
    if context_length < 0:
        raise ValueError(f"context_length must be non-negative, got {context_length}")

    profile = get_quant_profile(quant)
    effective_kv_bits = profile.kv_bits if kv_bits is None else kv_bits

    # 1B params = 1e9 parameters; convert bits -> bytes -> GiB (1024^3)
    weights_gb = (params_b * 1e9 * (profile.bits_per_weight / 8.0)) / (1024 ** 3)
    kv_cache_gb = _estimate_kv_cache_gb(params_b, context_length, effective_kv_bits)
    # Activation & allocator fragmentation overhead
    overhead_gb = runtime_base_gb + weights_gb * (profile.runtime_overhead_factor - 1.0)
    total_vram_gb = weights_gb + kv_cache_gb + overhead_gb

    return MemoryEstimate(
        params_b=round(params_b, 3),
        quant=profile.name,
        bits_per_weight=profile.bits_per_weight,
        context_length=context_length,
        weights_gb=round(weights_gb, 3),
        kv_cache_gb=round(kv_cache_gb, 3),
        overhead_gb=round(overhead_gb, 3),
        total_vram_gb=round(total_vram_gb, 3),
    )


_PARAMS_RE = re.compile(r"(?:^|[:\-_/])(\d+(?:\.\d+)?)\s*[bB](?:$|[:\-_/])")
_QUANT_RE = re.compile(
    r"(FP16|F16|BF16|Q8_0|Q6_K|Q5_K_M|Q4_K_M|Q4_0|Q3_K_M|Q2_K|INT8|INT4)",
    re.IGNORECASE,
)


def infer_params_and_quant(
    model_id: str,
    default_params_b: float = 8.0,
    default_quant: str = "Q4_K_M",
) -> tuple[float, str]:
    """Best-effort extraction of parameter count (billions) and quant label from a model tag."""
    params_match = _PARAMS_RE.search(model_id)
    params_b = float(params_match.group(1)) if params_match else default_params_b

    quant_match = _QUANT_RE.search(model_id)
    if quant_match:
        try:
            quant = normalize_quant_name(quant_match.group(1))
        except ValueError:
            quant = normalize_quant_name(default_quant)
    else:
        quant = normalize_quant_name(default_quant)
    return params_b, quant
