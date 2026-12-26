"""Tests for quantization profiles and VRAM/RAM footprint estimation."""

from __future__ import annotations

import pytest

from quantlab.memory import (
    QUANT_PROFILES,
    estimate_vram_gb,
    infer_params_and_quant,
    normalize_quant_name,
)


EXPECTED_QUANTS = ["FP16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]


def test_all_expected_quant_profiles_present() -> None:
    for q in EXPECTED_QUANTS:
        assert q in QUANT_PROFILES


def test_vram_strictly_decreases_as_quant_compresses() -> None:
    totals = [estimate_vram_gb(8.0, q, context_length=4096).total_vram_gb for q in EXPECTED_QUANTS]
    assert totals == sorted(totals, reverse=True)
    assert totals[0] > 14.0  # FP16 8B should exceed ~14 GB
    assert totals[-1] < 6.0  # Q2_K 8B should fit comfortably under 6 GB


def test_vram_components_sum_to_total() -> None:
    est = estimate_vram_gb(7.0, "Q4_K_M", context_length=8192)
    assert est.total_vram_gb == pytest.approx(
        est.weights_gb + est.kv_cache_gb + est.overhead_gb, abs=0.01
    )


def test_kv_cache_scales_with_context_length() -> None:
    c2k = estimate_vram_gb(8.0, "Q4_K_M", context_length=2048)
    c8k = estimate_vram_gb(8.0, "Q4_K_M", context_length=8192)
    assert c8k.weights_gb == c2k.weights_gb
    assert c8k.kv_cache_gb == pytest.approx(c2k.kv_cache_gb * 4.0, rel=0.02)


def test_quant_alias_normalization() -> None:
    assert normalize_quant_name("f16") == "FP16"
    assert normalize_quant_name("bf16") == "FP16"
    assert normalize_quant_name("int8") == "Q8_0"
    assert normalize_quant_name("q4-k-m") == "Q4_K_M"
    with pytest.raises(ValueError):
        normalize_quant_name("Q99_FAKE")


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        estimate_vram_gb(0.0, "Q4_K_M")
    with pytest.raises(ValueError):
        estimate_vram_gb(8.0, "Q4_K_M", context_length=-1)


@pytest.mark.parametrize(
    ("model_id", "exp_params", "exp_quant"),
    [
        ("llama3.1:8b-instruct-q4_k_m", 8.0, "Q4_K_M"),
        ("qwen2.5-coder:32b-q8_0", 32.0, "Q8_0"),
        ("phi-3.5:3.8b-fp16", 3.8, "FP16"),
        ("mistral:7b", 7.0, "Q4_K_M"),
        ("custom-model", 8.0, "Q4_K_M"),
    ],
)
def test_infer_params_and_quant(model_id: str, exp_params: float, exp_quant: str) -> None:
    params_b, quant = infer_params_and_quant(model_id)
    assert params_b == exp_params
    assert quant == exp_quant
