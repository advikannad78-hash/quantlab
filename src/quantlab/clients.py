"""HTTP streaming clients for Ollama, OpenAI-compatible/llama.cpp, and deterministic mock calibration."""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from .memory import get_quant_profile
from .metrics import compute_perplexity_and_entropy
from .types import BenchmarkTask, ModelSpec


class BackendError(RuntimeError):
    """Raised when an inference server returns an error or invalid stream."""


@dataclass(frozen=True)
class GenerationSample:
    """Single streaming generation telemetry snapshot."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    latency_ms: float
    tokens_per_sec: float
    perplexity: float | None = None
    entropy: float | None = None
    token_logprobs_count: int = 0


class LLMClient(Protocol):
    """Minimal protocol implemented by all quantlab inference backends."""

    def generate(self, spec: ModelSpec, task: BenchmarkTask) -> GenerationSample: ...


def _estimate_token_count(text: str) -> int:
    """Lightweight heuristic token counter (~4 chars/token) used only when server omits usage counts."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, round(len(stripped) / 4.0))


class OllamaClient:
    """Zero-dependency streaming client for Ollama (``/api/tags``, ``/api/generate``)."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_models(self) -> list[dict[str, Any]]:
        """Fetch installed models via ``GET /api/tags``."""
        url = f"{self.base_url}/api/tags"
        req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise BackendError(f"Ollama /api/tags returned HTTP {exc.code}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise BackendError(f"Unable to reach Ollama at {self.base_url}: {exc.reason}") from exc
        return list(payload.get("models", []))

    def generate(self, spec: ModelSpec, task: BenchmarkTask) -> GenerationSample:
        """Stream a completion from ``POST /api/generate`` measuring real TTFT and tokens/sec."""
        url = f"{(spec.base_url or self.base_url).rstrip('/')}/api/generate"
        body: dict[str, Any] = {
            "model": spec.model_id,
            "prompt": task.prompt,
            "stream": True,
            "options": {
                "temperature": task.temperature,
                "num_predict": task.max_tokens,
                "num_ctx": spec.context_length,
            },
        }
        if task.system:
            body["system"] = task.system

        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
        )

        chunks: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        eval_duration_ns = 0

        t_start = time.perf_counter()
        t_first: float | None = None

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise BackendError(f"Ollama stream error: {event['error']}")
                    piece = event.get("response", "")
                    if piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks.append(piece)
                    if event.get("done"):
                        prompt_tokens = int(event.get("prompt_eval_count") or 0)
                        completion_tokens = int(event.get("eval_count") or 0)
                        eval_duration_ns = int(event.get("eval_duration") or 0)
                        break
        except urllib.error.HTTPError as exc:
            raise BackendError(f"Ollama /api/generate returned HTTP {exc.code}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise BackendError(f"Unable to reach Ollama at {url}: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise BackendError(f"Malformed NDJSON from Ollama: {exc}") from exc

        t_end = time.perf_counter()
        text = "".join(chunks)
        latency_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else latency_ms

        if prompt_tokens <= 0:
            prompt_tokens = _estimate_token_count((task.system or "") + "\n" + task.prompt)
        if completion_tokens <= 0:
            completion_tokens = _estimate_token_count(text)

        # Prefer Ollama's server-side eval_duration when present, else wall-clock decode span.
        if eval_duration_ns > 0 and completion_tokens > 0:
            tps = completion_tokens / (eval_duration_ns / 1e9)
        else:
            decode_s = max(1e-6, (t_end - (t_first if t_first is not None else t_start)))
            tps = completion_tokens / decode_s if completion_tokens > 0 else 0.0

        return GenerationSample(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2),
            latency_ms=round(latency_ms, 2),
            tokens_per_sec=round(tps, 2),
        )


class OpenAICompatClient:
    """Zero-dependency SSE streaming client for OpenAI-compatible & llama.cpp ``/v1/chat/completions``."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        api_key: str | None = None,
        timeout: float = 120.0,
        request_logprobs: bool = True,
        top_logprobs: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.request_logprobs = request_logprobs
        self.top_logprobs = top_logprobs

    def _endpoint(self, base_url: str) -> str:
        clean = base_url.rstrip("/")
        if clean.endswith("/v1"):
            return f"{clean}/chat/completions"
        return f"{clean}/v1/chat/completions"

    def generate(self, spec: ModelSpec, task: BenchmarkTask) -> GenerationSample:
        """Stream SSE chunks from ``/v1/chat/completions``, optionally collecting token logprobs."""
        url = self._endpoint(spec.base_url or self.base_url)
        messages: list[dict[str, str]] = []
        if task.system:
            messages.append({"role": "system", "content": task.system})
        messages.append({"role": "user", "content": task.prompt})

        body: dict[str, Any] = {
            "model": spec.model_id,
            "messages": messages,
            "stream": True,
            "temperature": task.temperature,
            "max_tokens": task.max_tokens,
        }
        if self.request_logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = self.top_logprobs

        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers=headers)

        chunks: list[str] = []
        token_logprobs: list[float] = []
        top_logprob_lists: list[list[float]] = []
        prompt_tokens = 0
        completion_tokens = 0
        stream_token_events = 0

        t_start = time.perf_counter()
        t_first: float | None = None

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    event = json.loads(payload_str)
                    if "error" in event:
                        raise BackendError(f"OpenAI-compatible stream error: {event['error']}")

                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                        completion_tokens = int(usage.get("completion_tokens") or completion_tokens)

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks.append(content)
                        stream_token_events += 1

                    logprobs_obj = choice.get("logprobs")
                    if isinstance(logprobs_obj, dict):
                        content_lp = logprobs_obj.get("content") or []
                        for item in content_lp:
                            if not isinstance(item, dict):
                                continue
                            lp_val = item.get("logprob")
                            if lp_val is not None:
                                token_logprobs.append(float(lp_val))
                            tops = item.get("top_logprobs") or []
                            top_vals = [
                                float(t["logprob"])
                                for t in tops
                                if isinstance(t, dict) and t.get("logprob") is not None
                            ]
                            if top_vals:
                                top_logprob_lists.append(top_vals)
        except urllib.error.HTTPError as exc:
            raise BackendError(f"Server {url} returned HTTP {exc.code}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise BackendError(f"Unable to reach {url}: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise BackendError(f"Malformed SSE JSON event: {exc}") from exc

        t_end = time.perf_counter()
        text = "".join(chunks)
        latency_ms = (t_end - t_start) * 1000.0
        ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else latency_ms

        if prompt_tokens <= 0:
            prompt_tokens = _estimate_token_count((task.system or "") + "\n" + task.prompt)
        if completion_tokens <= 0:
            completion_tokens = max(stream_token_events, _estimate_token_count(text))

        decode_s = max(1e-6, t_end - (t_first if t_first is not None else t_start))
        tps = completion_tokens / decode_s if completion_tokens > 0 else 0.0

        ppl, ent = compute_perplexity_and_entropy(
            token_logprobs,
            top_logprob_lists if top_logprob_lists else None,
        )

        return GenerationSample(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2),
            latency_ms=round(latency_ms, 2),
            tokens_per_sec=round(tps, 2),
            perplexity=ppl,
            entropy=ent,
            token_logprobs_count=len(token_logprobs),
        )


# Deterministic quality/speed calibration curve for the CI/demo mock backend ONLY.
# Clearly labeled as synthetic calibration data — never presented as live GPU measurements.
_MOCK_QUANT_CALIBRATION: dict[str, dict[str, float]] = {
    "FP16":   {"pass_prob": 0.96, "tps_mult": 1.00, "ttft_ms": 215.0, "ppl_base": 5.18, "ent_base": 0.84},
    "Q8_0":   {"pass_prob": 0.94, "tps_mult": 1.68, "ttft_ms": 148.0, "ppl_base": 5.24, "ent_base": 0.87},
    "Q6_K":   {"pass_prob": 0.92, "tps_mult": 2.02, "ttft_ms": 128.0, "ppl_base": 5.36, "ent_base": 0.91},
    "Q5_K_M": {"pass_prob": 0.88, "tps_mult": 2.34, "ttft_ms": 112.0, "ppl_base": 5.55, "ent_base": 0.96},
    "Q4_K_M": {"pass_prob": 0.84, "tps_mult": 2.78, "ttft_ms": 96.0,  "ppl_base": 5.84, "ent_base": 1.03},
    "Q4_0":   {"pass_prob": 0.76, "tps_mult": 2.95, "ttft_ms": 91.0,  "ppl_base": 6.42, "ent_base": 1.15},
    "Q3_K_M": {"pass_prob": 0.65, "tps_mult": 3.22, "ttft_ms": 84.0,  "ppl_base": 7.45, "ent_base": 1.32},
    "Q2_K":   {"pass_prob": 0.48, "tps_mult": 3.55, "ttft_ms": 79.0,  "ppl_base": 10.8, "ent_base": 1.68},
}


class MockCalibrationClient:
    """Deterministic offline calibration backend for CI, unit tests, and demo previews.

    Simulates realistic quantization trade-offs (memory bandwidth speedup vs. quality/perplexity
    degradation) using seeded hashes so runs are 100% reproducible without a GPU or live server.
    """

    def __init__(self, seed: int = 42, base_fp16_tps_8b: float = 24.5) -> None:
        self.seed = seed
        self.base_fp16_tps_8b = base_fp16_tps_8b

    def _unit_hash(self, *parts: Any) -> float:
        digest = hashlib.sha256("::".join(str(p) for p in parts).encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / float(2 ** 64)

    def _synthesize_response(self, task: BenchmarkTask, should_pass: bool) -> str:
        """Build a realistic valid or subtly degraded response for the task evaluator."""
        demo_pass = task.options.get("demo_pass_response")
        demo_fail = task.options.get("demo_fail_response")
        if should_pass and demo_pass is not None:
            return str(demo_pass)
        if not should_pass and demo_fail is not None:
            return str(demo_fail)

        if task.evaluator == "exact_match":
            if should_pass:
                val = task.expected[0] if isinstance(task.expected, list) else task.expected
                return str(val)
            return "Unable to determine definitively."

        if task.evaluator == "numeric_tolerance":
            if should_pass:
                return f"Working through the steps carefully, the final answer is #### {task.expected}"
            wrong = float(task.expected) * 1.15 + 3.0
            return f"After estimating the terms, the result is approximately {wrong:.2f}."

        if task.evaluator == "json_schema":
            if should_pass:
                sample = task.options.get("expected_values") or {}
                return "```json\n" + json.dumps(sample, indent=2) + "\n```"
            return '{"status": "partial", "note": "missing required fields"}'

        if task.evaluator == "keywords":
            kws = task.expected if isinstance(task.expected, list) else task.options.get("keywords", [])
            picked = [k[0] if isinstance(k, list) else str(k) for k in kws]
            if should_pass:
                return "Key points: " + ", ".join(picked) + "."
            return "Overview: " + ", ".join(picked[: max(0, len(picked) // 3)]) + "."

        if task.evaluator == "code_block":
            lang = str(options_lang := task.options.get("language", "python"))
            if should_pass:
                return f"```{lang}\ndef solution(x):\n    return x\n```"
            return f"```{options_lang}\ndef solution(x)\n    return x\n```"

        if task.evaluator == "regex":
            if should_pass:
                return str(task.expected)
            return "no matching pattern"

        return "sample response"

    def generate(self, spec: ModelSpec, task: BenchmarkTask) -> GenerationSample:
        profile = get_quant_profile(spec.quant)
        cal = _MOCK_QUANT_CALIBRATION.get(profile.name, _MOCK_QUANT_CALIBRATION["Q4_K_M"])

        # Deterministic category sensitivity: aggressive quants degrade harder on math/json/coding.
        cat_penalty = {
            "json_extraction": 0.04 if profile.bits_per_weight < 5.0 else 0.0,
            "math": 0.06 if profile.bits_per_weight < 5.0 else 0.0,
            "coding": 0.05 if profile.bits_per_weight < 5.0 else 0.0,
            "reasoning": 0.03 if profile.bits_per_weight < 4.6 else 0.0,
            "qa": 0.01 if profile.bits_per_weight < 4.0 else 0.0,
        }.get(task.category, 0.0)

        p_pass = max(0.10, min(0.99, cal["pass_prob"] - cat_penalty))
        u_pass = self._unit_hash(self.seed, spec.label, task.id, "pass")
        should_pass = u_pass < p_pass

        response_text = self._synthesize_response(task, should_pass)

        # Size scaling: memory-bandwidth-bound decode speed scales inversely with parameter count.
        size_factor = (8.0 / max(0.5, spec.params_b)) ** 0.72
        jitter_tps = 0.90 + 0.22 * self._unit_hash(self.seed, spec.label, task.id, "tps")
        jitter_ttft = 0.84 + 0.36 * self._unit_hash(self.seed, spec.label, task.id, "ttft")
        tps = self.base_fp16_tps_8b * cal["tps_mult"] * size_factor * jitter_tps
        ttft_ms = cal["ttft_ms"] * (1.0 / max(0.25, size_factor)) * jitter_ttft

        prompt_tokens = _estimate_token_count((task.system or "") + " " + task.prompt) + 18
        completion_tokens = max(24, min(task.max_tokens, _estimate_token_count(response_text) + 28))
        decode_ms = (completion_tokens / max(0.1, tps)) * 1000.0
        latency_ms = ttft_ms + decode_ms

        # Simulate token logprobs -> consistent perplexity & entropy values.
        ppl_jitter = 0.95 + 0.12 * self._unit_hash(self.seed, spec.label, task.id, "ppl")
        perplexity = cal["ppl_base"] * ppl_jitter
        ent_jitter = 0.94 + 0.12 * self._unit_hash(self.seed, spec.label, task.id, "ent")
        entropy = cal["ent_base"] * ent_jitter
        # Sanity ensure finite values
        perplexity = round(max(1.01, perplexity), 4)
        entropy = round(max(0.01, math.fabs(entropy)), 4)

        return GenerationSample(
            text=response_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=round(ttft_ms, 2),
            latency_ms=round(latency_ms, 2),
            tokens_per_sec=round(tps, 2),
            perplexity=perplexity,
            entropy=entropy,
            token_logprobs_count=completion_tokens,
        )


def build_client(
    backend: str,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
    request_logprobs: bool = True,
    seed: int = 42,
) -> LLMClient:
    """Factory creating the requested inference backend client."""
    key = backend.strip().lower()
    if key == "ollama":
        return OllamaClient(base_url=base_url or "http://127.0.0.1:11434", timeout=timeout)
    if key in ("openai", "llamacpp", "llama.cpp", "vllm"):
        return OpenAICompatClient(
            base_url=base_url or "http://127.0.0.1:8080",
            api_key=api_key,
            timeout=timeout,
            request_logprobs=request_logprobs,
        )
    if key == "mock":
        return MockCalibrationClient(seed=seed)
    raise ValueError(f"Unsupported backend '{backend}'. Choose from: ollama, openai, llamacpp, mock.")
