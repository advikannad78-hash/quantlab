# quantlab — Local LLM Benchmark & Quantization Lab

**Benchmark, compare, and visualize local LLM quantizations (`FP16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `Q4_0`, `Q3_K_M`, `Q2_K`) with zero mandatory third-party dependencies.**

`quantlab` streams real completions from **Ollama**, **llama.cpp**, or any **OpenAI-compatible** server using Python's standard library (`urllib`), measures true **TTFT**, **tokens/sec**, **end-to-end latency**, optional **perplexity & predictive entropy** from `logprobs`, estimates **VRAM/RAM footprints**, computes the **speed-vs-quality Pareto frontier**, and generates a **self-contained, zero-CDN interactive HTML lab report**.

---

## Features

- **Zero runtime dependencies** — pure Python ≥ 3.10 stdlib (`urllib`, `json`, `ast`, `re`, `csv`, `argparse`).
- **Three inference backends:**
  - **Ollama** (`GET /api/tags`, `POST /api/generate` NDJSON streaming with server-side `eval_duration` support).
  - **OpenAI-compatible / llama.cpp / vLLM** (`POST /v1/chat/completions` SSE streaming + optional `logprobs` / `top_logprobs` perplexity & entropy).
  - **Deterministic `mock` calibration backend** — offline, reproducible smoke-testing & CI preview mode (**clearly labeled as synthetic/illustrative demo data**, never mixed with live GPU runs).
- **Six task evaluators** in [`src/quantlab/evaluators.py`](src/quantlab/evaluators.py):
  - `exact_match` (case/punctuation normalization, synonym list, optional word-boundary match)
  - `numeric_tolerance` (comma-formatted numbers, scientific notation, GSM8K-style `#### 42`)
  - `json_schema` (stdlib schema validator for `type`, `required`, `properties`, `items`, `enum`, `minimum`/`maximum`, `minLength`/`maxLength`, `pattern`, `additionalProperties`, plus optional `expected_values`)
  - `keywords` (required terms or synonym groups with configurable pass threshold)
  - `regex` (configurable flags)
  - `code_block` (fenced block extraction, language tag check, Python AST syntax verification, required regex patterns)
- **Quantization & systems metrics:**
  - **TTFT** (mean / p50 / p95 / min / max ms)
  - **Throughput** (tokens/sec mean / p50 / p95)
  - **End-to-end latency** (mean / p50 / p95 / min / max ms)
  - **VRAM / RAM footprint estimator** (weights + GQA-aware KV cache + runtime overhead) across 8 canonical GGUF/float profiles
  - **Perplexity & predictive entropy** (weighted across token counts when `logprobs` are returned)
  - **Quality-per-GB** efficiency (`accuracy_pct / total_vram_gb`)
  - **2D Pareto frontier** (non-dominated set maximizing throughput and accuracy)
- **Self-contained interactive HTML report (zero CDN):**
  - SVG **Pareto Frontier scatter chart** (Speed vs. Quality, bubble size = VRAM, dashed frontier polyline)
  - SVG **VRAM footprint breakdown** (weights / KV cache / overhead stacked bars)
  - SVG **Grouped accuracy-by-category bars**
  - SVG **TTFT & end-to-end latency whiskers** (min–max + p50–p95 bar + median marker)
  - Sortable summary table & searchable/filterable raw results table
  - **Copy Markdown**, **Export `.md`**, **Export Summary CSV**, **Export Raw CSV**
  - **Dark / light theme toggle**
- **Copy-paste GitHub Markdown** benchmark tables with per-category accuracy and baseline delta comparisons.

---

## Installation

```bash
git clone https://github.com/advikannad78-hash/quantlab.git
cd quantlab
pip install -e ".[dev]"
```

Or run directly from a checkout without installing:

```bash
PYTHONPATH=src python -m quantlab --help
```

---

## Quick Start

### 1. Run the offline multi-quant demo (no GPU required)

```bash
quantlab demo --output-dir ./quantlab_demo
```

Generates:
- `quantlab_demo/results.json` — full run telemetry & raw per-task evaluations
- `quantlab_demo/report.html` — interactive zero-CDN HTML report (open in any browser)
- `quantlab_demo/BENCHMARK.md` — GitHub-ready benchmark comparison tables
- `quantlab_demo/summaries.csv` — flat summary table for spreadsheets/notebooks

### 2. Inspect locally installed Ollama models

```bash
quantlab list-ollama --url http://127.0.0.1:11434
```

### 3. Benchmark live Ollama quantizations

```bash
quantlab run \
  --backend ollama \
  --models llama3.1:8b-instruct-fp16@FP16 llama3.1:8b-instruct-q8_0@Q8_0 llama3.1:8b-instruct-q4_k_m@Q4_K_M llama3.1:8b-instruct-q4_0@Q4_0 \
  --suite examples/suite.json \
  --repeats 3 \
  --warmup \
  --context-length 4096 \
  -o results.json \
  --html report.html \
  --markdown BENCHMARK.md
```

### 4. Benchmark llama.cpp / OpenAI-compatible server with logprobs perplexity

```bash
quantlab run \
  --backend llamacpp \
  --base-url http://127.0.0.1:8080 \
  --models "q4km=llama-3.1-8b-Q4_K_M.gguf@Q4_K_M" \
  --suite examples/suite.json \
  -o llamacpp_results.json \
  --html llamacpp_report.html
```

### 5. Compare, export Markdown, or re-render HTML from saved JSON

```bash
quantlab compare examples/sample_results.json --baseline "llama3.1:8b (FP16)"
quantlab markdown examples/sample_results.json --baseline "llama3.1:8b (FP16)" -o BENCHMARK.md
quantlab report examples/sample_results.json -o report.html
```

---

## Sample Output (Illustrative Demo Data)

> **Disclosure:** The table below comes directly from [`examples/sample_results.json`](examples/sample_results.json), produced by `quantlab`'s deterministic offline **`mock` calibration backend** (`--seed 42`) over [`examples/suite.json`](examples/suite.json) (20 tasks across 5 categories). It illustrates report formatting and quantization trade-offs — **it is not a live GPU measurement**.

| Model | Quant | VRAM (GB) | Accuracy | TTFT p50 / p95 (ms) | Speed tok/s (p50/p95) | Latency p50 (ms) | PPL | Qual/GB | Pareto |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `llama3.1:8b (FP16)` | `FP16` | 16.94 | 100.0% | 213 / 252 | 24.5 (24.3/26.4) | 2356 | 5.33 | 5.90 | ★ Optimal |
| `llama3.1:8b (Q4_K_M)` | `Q4_K_M` | 5.77 | 95.0% | 100 / 112 | 68.6 (69.3/75.5) | 829 | 5.85 | 16.46 | ★ Optimal |
| `llama3.1:8b (Q8_0)` | `Q8_0` | 9.40 | 95.0% | 152 / 172 | 41.5 (41.7/45.0) | 1438 | 5.24 | 10.11 | — |
| `llama3.1:8b (Q4_0)` | `Q4_0` | 5.42 | 82.2% | 93 / 105 | 72.4 (72.4/79.4) | 753 | 6.41 | 15.17 | ★ Optimal |

| Model | Reasoning | JSON Extraction | Coding | Math | QA |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `llama3.1:8b (FP16)` | 100% | 100% | 100% | 100% | 100% |
| `llama3.1:8b (Q4_K_M)` | 100% | 75% | 100% | 100% | 100% |
| `llama3.1:8b (Q8_0)` | 100% | 75% | 100% | 100% | 100% |
| `llama3.1:8b (Q4_0)` | 100% | 50% | 86% | 75% | 100% |

| Model | Δ Acc (pp) | Speedup | Δ TTFT p50 | VRAM Saved | Δ PPL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `llama3.1:8b (FP16)` | baseline | 1.00× | baseline | baseline | baseline |
| `llama3.1:8b (Q4_K_M)` | -5.00 | 2.80× | -113 ms | +65.9% | +0.52 |
| `llama3.1:8b (Q8_0)` | -5.00 | 1.69× | -60 ms | +44.5% | -0.08 |
| `llama3.1:8b (Q4_0)` | -17.83 | 2.96× | -119 ms | +68.0% | +1.09 |

---

## Supported Quantization Profiles

Effective bits per weight (`bpw`) include GGML block scale/zero-point overhead:

| Quant | Effective bpw | 8B @ 4k ctx Est. VRAM | Notes |
| :--- | ---: | ---: | :--- |
| `FP16` | 16.00 | 16.94 GiB | Half-precision baseline |
| `Q8_0` | 8.50 | 9.40 GiB | 8-bit uniform w/ FP16 scales |
| `Q6_K` | 6.57 | 7.46 GiB | 6-bit k-quant super-blocks |
| `Q5_K_M` | 5.69 | 6.57 GiB | 5-bit mixed k-quant |
| `Q4_K_M` | 4.85 | 5.77 GiB | 4-bit mixed k-quant sweet spot |
| `Q4_0` | 4.50 | 5.42 GiB | 4-bit legacy uniform blocks |
| `Q3_K_M` | 3.91 | 4.85 GiB | 3-bit mixed k-quant |
| `Q2_K` | 3.00 | 3.92 GiB | 2-bit aggressive compression |

> VRAM figures are analytical estimates (`weights + GQA-scaled KV cache + compute buffer overhead`). Actual runtime usage varies by backend, GPU architecture, and KV cache quantization.

---

## Writing Custom Benchmark Suites

Suites are plain JSON files validated on load (`examples/suite.json` ships 20 tasks across `reasoning`, `json_extraction`, `coding`, `math`, and `qa`):

```json
{
  "name": "my-domain-suite",
  "version": "1.0",
  "description": "Custom evaluation suite",
  "tasks": [
    {
      "id": "extract_ticket",
      "category": "json_extraction",
      "prompt": "Return JSON with keys priority (string) and ticket_id (integer)...",
      "evaluator": "json_schema",
      "expected": {
        "type": "object",
        "required": ["priority", "ticket_id"],
        "properties": {
          "priority": { "type": "string", "enum": ["P1", "P2", "P3"] },
          "ticket_id": { "type": "integer", "minimum": 1 }
        }
      }
    }
  ]
}
```

### Model Spec Syntax

`--models` accepts three forms:
- `llama3.1:8b-q4_k_m` (infers parameter count and quantization tag)
- `llama3.1:8b@Q4_K_M` (explicitly overrides quantization profile)
- `my-label=model_id@Q8_0` (custom display label + explicit quantization profile)

---

## Project Layout

```text
quantlab/
├── .github/workflows/ci.yml    # GitHub Actions (Python 3.10–3.12, pytest + CLI smoke tests)
├── examples/
│   ├── suite.json              # 20-task multi-category benchmark suite
│   └── sample_results.json     # Illustrative multi-quant demo results (FP16/Q8_0/Q4_K_M/Q4_0)
├── src/quantlab/
│   ├── cli.py                  # argparse CLI (list-ollama, run, compare, report, markdown, demo)
│   ├── clients.py              # stdlib Ollama NDJSON, OpenAI/llama.cpp SSE + logprobs, mock client
│   ├── evaluators.py           # exact_match, numeric_tolerance, json_schema, keywords, regex, code_block
│   ├── formatting.py           # GitHub Markdown, CSV, and ASCII comparison table renderers
│   ├── memory.py               # Quant profiles & VRAM/KV cache footprint estimator
│   ├── metrics.py              # Percentiles, perplexity/entropy, quality/GB, Pareto frontier
│   ├── report.py               # Zero-CDN interactive HTML + inline SVG report generator
│   ├── runner.py               # Benchmark orchestrator & baseline delta comparison
│   ├── suite.py                # Suite/run JSON loader, validator, and persistence
│   └── types.py                # Typed dataclasses
├── tests/                      # pytest suite incl. loopback HTTP streaming/SSE tests
├── LICENSE                     # MIT
└── pyproject.toml              # src-layout package config (console script: quantlab)
```

---

## Development & Testing

```bash
pytest
```

The test suite covers VRAM estimation, all 6 evaluators, percentile/perplexity/entropy/Pareto math, **live loopback `http.server` streaming tests** for Ollama NDJSON and OpenAI/llama.cpp SSE + `logprobs`, zero-CDN HTML report validation & XSS escaping, suite validation, and CLI round-trips.

---

## License

MIT © 2026 [advikannad78-hash](https://github.com/advikannad78-hash)
