"""Tests for BenchmarkClient streaming, SSE framing, usage parsing, retries, and errors."""

from __future__ import annotations

import asyncio

import pytest

from performance_bench.client import (
    BenchmarkClient,
    classify_error,
    deep_merge,
    extract_error_message,
    sanitize_url,
)
from performance_bench.config import BenchmarkConfig, EndpointMode, WorkloadType
from performance_bench.corpus import build_prompt
from performance_bench.metrics import ErrorKind
from tests.mock_server import MockOpenAIServer


def test_deep_merge_preserves_inputs() -> None:
    base = {"model": "m", "chat_template_kwargs": {"a": 1, "b": 2}}
    extra = {"chat_template_kwargs": {"b": 99, "c": 3}, "top_k": 20}
    merged = deep_merge(base, extra)
    assert merged["chat_template_kwargs"] == {"a": 1, "b": 99, "c": 3}
    assert merged["top_k"] == 20
    assert base["chat_template_kwargs"]["b"] == 2


def test_sanitize_url_strips_credentials() -> None:
    assert sanitize_url("https://user:secret@api.example.com:8443/v1") == (
        "https://api.example.com:8443/v1"
    )
    assert sanitize_url("http://localhost:8000/v1") == "http://localhost:8000/v1"


def test_classify_error_word_boundaries_and_categories() -> None:
    assert classify_error(400, "prompt exceeds the maximum context length") is (
        ErrorKind.CONTEXT_LIMIT
    )
    assert classify_error(413, "payload exceeds max tokens") is ErrorKind.CONTEXT_LIMIT
    assert classify_error(413, "nginx body too large") is ErrorKind.HTTP_ERROR
    assert classify_error(503, "no available slot") is ErrorKind.CAPACITY_OR_OOM
    assert classify_error(500, "CUDA out of memory") is ErrorKind.CAPACITY_OR_OOM
    # Word boundary & transient guards
    assert classify_error(500, "not enough headroom for request") is ErrorKind.HTTP_ERROR
    assert classify_error(500, "invalid id_slot parameter") is ErrorKind.HTTP_ERROR
    assert classify_error(503, "model is loading, retry shortly") is ErrorKind.HTTP_ERROR
    assert classify_error(429, "rate limit exceeded") is ErrorKind.HTTP_ERROR
    assert classify_error(401, "invalid api key") is ErrorKind.HTTP_ERROR


def test_extract_error_message_formats() -> None:
    assert extract_error_message('{"error":{"message":"bad key"}}', 401) == "HTTP 401: bad key"
    assert extract_error_message('{"error":"boom"}', 500) == "HTTP 500: boom"
    assert extract_error_message("plain failure", 502) == "HTTP 502: plain failure"
    assert extract_error_message("", 503) == "HTTP 503"


async def test_stream_chat_captures_reasoning_ttfa_and_separate_usage(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.separate_usage_chunk = True
    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        reasoning_effort="low",
        extra_body={"chat_template_kwargs": {"preserve_thinking": True}},
    )
    async with BenchmarkClient(cfg) as client:
        info = await client.discover_server_info()
        assert info.selected_model == "test-model"
        assert info.max_model_len == 131_072

        prompt = build_prompt(workload=WorkloadType.PROSE, block_count=2.0, salt="s1", seed=1)
        res = await client.stream_request(
            worker_id=0, model=info.selected_model, prompt=prompt, max_tokens=16
        )
        assert res.status == "ok"
        assert res.usage_source == "server"
        assert res.completion_tokens == 8
        assert res.reasoning_tokens == 2
        assert res.cached_tokens == 0
        assert res.ttft_ms is not None
        assert res.ttfa_ms is not None
        assert res.ttfa_ms >= res.ttft_ms
        assert res.decode_tps is not None
        assert res.decode_tps > 0

        last_req = mock_server.state.requests[-1]["body"]
        assert last_req["reasoning_effort"] == "low"
        assert last_req["chat_template_kwargs"] == {"preserve_thinking": True}


async def test_discover_reads_llamacpp_props_and_ignores_n_ctx_train(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.max_model_len = None
    mock_server.state.n_ctx_train = 262_144
    mock_server.state.props_n_ctx = 32_768
    cfg = BenchmarkConfig(base_url=mock_server.base_url)
    async with BenchmarkClient(cfg) as client:
        info = await client.discover_server_info()
        assert info.max_model_len == 32_768


async def test_discover_raises_when_no_model_and_models_404(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.expose_models = False
    cfg = BenchmarkConfig(base_url=mock_server.base_url)
    async with BenchmarkClient(cfg) as client:
        with pytest.raises(RuntimeError, match="Pass --model explicitly"):
            await client.discover_server_info()


async def test_stream_completions_endpoint_and_multiline_sse(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.multiline_sse = True
    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        model="test-model",
        endpoint=EndpointMode.COMPLETIONS,
    )
    async with BenchmarkClient(cfg) as client:
        prompt = build_prompt(
            workload=WorkloadType.CODE,
            block_count=2.0,
            salt="s1",
            seed=1,
            endpoint=EndpointMode.COMPLETIONS,
        )
        res = await client.stream_request(
            worker_id=0, model="test-model", prompt=prompt, max_tokens=16
        )
        assert res.status == "ok"
        assert res.completion_tokens == 8
        assert mock_server.state.requests[-1]["path"] == "/v1/completions"


async def test_concurrent_stream_options_422_retries_all_workers(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.reject_stream_options = True
    mock_server.state.emit_usage = False
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model", concurrencies=(3,))
    async with BenchmarkClient(cfg) as client:
        prompts = [
            build_prompt(workload=WorkloadType.PROSE, block_count=1.0, salt=f"s{i}", seed=i)
            for i in range(3)
        ]
        results = await asyncio.gather(
            *[
                client.stream_request(
                    worker_id=i,
                    model="test-model",
                    prompt=prompts[i],
                    max_tokens=16,
                    estimated_prompt_tokens=300,
                )
                for i in range(3)
            ]
        )
        assert all(r.status == "ok" for r in results)
        assert client.supports_stream_options is False
        assert all(r.usage_source == "estimated" for r in results)


async def test_mid_stream_error_and_truncated_stream_are_errors(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.mid_stream_error_after = 2
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model")
    async with BenchmarkClient(cfg) as client:
        prompt = build_prompt(workload=WorkloadType.PROSE, block_count=1.0, salt="s1", seed=1)
        res = await client.stream_request(
            worker_id=0, model="test-model", prompt=prompt, max_tokens=16
        )
        assert res.status == "error"
        assert res.error_kind is ErrorKind.CAPACITY_OR_OOM
        assert "out of memory" in (res.error_message or "").lower()

    mock_server.state.mid_stream_error_after = None
    mock_server.state.truncate_after = 2
    async with BenchmarkClient(cfg) as client:
        prompt = build_prompt(workload=WorkloadType.PROSE, block_count=1.0, salt="s2", seed=2)
        res = await client.stream_request(
            worker_id=0, model="test-model", prompt=prompt, max_tokens=16
        )
        assert res.status == "error"
        assert res.error_kind is ErrorKind.CONNECTION_ERROR


async def test_malformed_usage_and_llamacpp_timings_fallback(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.malformed_usage = True
    mock_server.state.emit_llamacpp_timings = True
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model")
    async with BenchmarkClient(cfg) as client:
        prompt = build_prompt(workload=WorkloadType.PROSE, block_count=1.0, salt="s1", seed=1)
        res = await client.stream_request(
            worker_id=0, model="test-model", prompt=prompt, max_tokens=16
        )
        assert res.status == "ok"
        assert res.usage_source == "server_timings"
        assert res.completion_tokens == 8
        assert res.cached_tokens == 0


async def test_unreported_cached_tokens_returns_none(mock_server: MockOpenAIServer) -> None:
    mock_server.state.emit_cached_tokens = False
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model")
    async with BenchmarkClient(cfg) as client:
        prompt = build_prompt(workload=WorkloadType.PROSE, block_count=1.0, salt="s1", seed=1)
        res = await client.stream_request(
            worker_id=0, model="test-model", prompt=prompt, max_tokens=16
        )
        assert res.status == "ok"
        assert res.cached_tokens is None
        assert res.cache_hit_ratio is None


async def test_request_timeout_preserves_elapsed_start(mock_server: MockOpenAIServer) -> None:
    mock_server.state.prefill_delay_s = 0.4
    cfg = BenchmarkConfig(base_url=mock_server.base_url, model="test-model", timeout_s=0.05)
    async with BenchmarkClient(cfg) as client:
        prompt = build_prompt(workload=WorkloadType.PROSE, block_count=1.0, salt="s1", seed=1)
        res = await client.stream_request(
            worker_id=0, model="test-model", prompt=prompt, max_tokens=16
        )
        assert res.status == "error"
        assert res.error_kind is ErrorKind.TIMEOUT
        assert res.t_done is not None
        assert (res.t_done - res.t_start) >= 0.04
