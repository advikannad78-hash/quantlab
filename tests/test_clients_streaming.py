"""Live loopback HTTP server tests for Ollama NDJSON streaming and OpenAI SSE + logprobs."""

from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from quantlab.clients import (
    BackendError,
    MockCalibrationClient,
    OllamaClient,
    OpenAICompatClient,
)
from quantlab.types import BenchmarkTask, ModelSpec


class _MockLLMHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    last_auth_header: str | None = None

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/tags":
            self._send_json(
                200,
                {
                    "models": [
                        {
                            "name": "llama3.1:8b-instruct-q4_k_m",
                            "size": int(4.92 * 1024 ** 3),
                            "details": {"parameter_size": "8B", "quantization_level": "Q4_K_M"},
                        },
                        {
                            "name": "qwen2.5:7b-q8_0",
                            "size": int(8.10 * 1024 ** 3),
                            "details": {"parameter_size": "7B", "quantization_level": "Q8_0"},
                        },
                    ]
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _MockLLMHandler.last_auth_header = self.headers.get("Authorization")

        if self.path == "/api/generate":
            if body.get("model") == "bad-model":
                self._send_json(500, {"error": "model crashed"})
                return
            if body.get("model") == "stream-error":
                line = (json.dumps({"error": "out of memory"}) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(line)))
                self.end_headers()
                self.wfile.write(line)
                return

            events = [
                {"response": "Hello ", "done": False},
                {"response": "world", "done": False},
                {
                    "response": "!",
                    "done": True,
                    "prompt_eval_count": 12,
                    "eval_count": 40,
                    "eval_duration": 500_000_000,  # 0.5s => 80 tok/s
                },
            ]
            chunks = [(json.dumps(ev) + "\n").encode("utf-8") for ev in events]
            total_len = sum(len(c) for c in chunks)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(total_len))
            self.end_headers()
            time.sleep(0.025)
            self.wfile.write(chunks[0])
            self.wfile.flush()
            time.sleep(0.03)
            self.wfile.write(chunks[1])
            self.wfile.flush()
            self.wfile.write(chunks[2])
            self.wfile.flush()
            return

        if self.path == "/v1/chat/completions":
            if body.get("model") == "http-err":
                self._send_json(401, {"error": "unauthorized"})
                return
            sse_lines = [
                ": keep-alive comment\n\n",
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "delta": {"content": "42"},
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "42",
                                            "logprob": -math.log(2.0),
                                            "top_logprobs": [
                                                {"token": "42", "logprob": -0.693147},
                                                {"token": "41", "logprob": -0.693147},
                                            ],
                                        }
                                    ]
                                },
                            }
                        ]
                    }
                )
                + "\n\n",
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "delta": {"content": "."},
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": ".",
                                            "logprob": -math.log(2.0),
                                            "top_logprobs": [
                                                {"token": ".", "logprob": -0.693147},
                                                {"token": "!", "logprob": -0.693147},
                                            ],
                                        }
                                    ]
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 15, "completion_tokens": 2},
                    }
                )
                + "\n\n",
                "data: [DONE]\n\n",
            ]
            encoded = [s.encode("utf-8") for s in sse_lines]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(sum(len(e) for e in encoded)))
            self.end_headers()
            time.sleep(0.025)
            for idx, part in enumerate(encoded):
                self.wfile.write(part)
                self.wfile.flush()
                if idx == 1:
                    time.sleep(0.025)
            return

        self._send_json(404, {"error": "unknown path"})


@pytest.fixture()
def mock_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_ollama_list_models(mock_server: str) -> None:
    client = OllamaClient(base_url=mock_server)
    models = client.list_models()
    assert len(models) == 2
    assert models[0]["name"] == "llama3.1:8b-instruct-q4_k_m"


def test_ollama_streaming_generate_timing(mock_server: str) -> None:
    client = OllamaClient(base_url=mock_server)
    spec = ModelSpec("ollama-q4", "llama3.1:8b-instruct-q4_k_m", "ollama", 8.0, "Q4_K_M")
    task = BenchmarkTask("t1", "qa", "Say hi", "exact_match", expected="Hello world!")
    sample = client.generate(spec, task)

    assert sample.text == "Hello world!"
    assert sample.prompt_tokens == 12
    assert sample.completion_tokens == 40
    assert sample.tokens_per_sec == pytest.approx(80.0, rel=1e-3)
    assert sample.ttft_ms > 10.0
    assert sample.latency_ms > sample.ttft_ms


def test_ollama_error_handling(mock_server: str) -> None:
    client = OllamaClient(base_url=mock_server)
    task = BenchmarkTask("t1", "qa", "hi", "exact_match", expected="hi")
    with pytest.raises(BackendError, match="HTTP 500"):
        client.generate(ModelSpec("bad", "bad-model", "ollama"), task)
    with pytest.raises(BackendError, match="out of memory"):
        client.generate(ModelSpec("err", "stream-error", "ollama"), task)


def test_openai_sse_streaming_with_logprobs(mock_server: str) -> None:
    client = OpenAICompatClient(base_url=mock_server, api_key="secret-test-key", request_logprobs=True)
    spec = ModelSpec("llama-cpp", "model.gguf", "llamacpp", 8.0, "Q4_K_M")
    task = BenchmarkTask("t1", "math", "What is 6*7?", "numeric_tolerance", expected=42)
    sample = client.generate(spec, task)

    assert _MockLLMHandler.last_auth_header == "Bearer secret-test-key"
    assert sample.text == "42."
    assert sample.prompt_tokens == 15
    assert sample.completion_tokens == 2
    assert sample.token_logprobs_count == 2
    assert sample.perplexity == pytest.approx(2.0, rel=1e-2)
    assert sample.entropy == pytest.approx(math.log(2.0), rel=1e-2)
    assert sample.ttft_ms > 10.0
    assert sample.latency_ms > sample.ttft_ms


def test_openai_http_error(mock_server: str) -> None:
    client = OpenAICompatClient(base_url=mock_server)
    task = BenchmarkTask("t1", "math", "hi", "exact_match", expected="hi")
    with pytest.raises(BackendError, match="HTTP 401"):
        client.generate(ModelSpec("err", "http-err", "openai"), task)


def test_mock_calibration_client_deterministic() -> None:
    c1 = MockCalibrationClient(seed=123)
    c2 = MockCalibrationClient(seed=123)
    c3 = MockCalibrationClient(seed=999)
    spec_fp16 = ModelSpec("m-fp16", "llama3:8b-fp16", "mock", 8.0, "FP16")
    spec_q4 = ModelSpec("m-q4", "llama3:8b-q4_k_m", "mock", 8.0, "Q4_K_M")
    task = BenchmarkTask("math_1", "math", "2+2?", "numeric_tolerance", expected=4)

    assert c1.generate(spec_fp16, task) == c2.generate(spec_fp16, task)
    assert c1.generate(spec_fp16, task).tokens_per_sec < c1.generate(spec_q4, task).tokens_per_sec
    assert c1.generate(spec_fp16, task).ttft_ms != c3.generate(spec_fp16, task).ttft_ms
