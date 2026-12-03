"""End-to-end runner tests against MockOpenAIServer."""

from __future__ import annotations

import asyncio

import pytest

from performance_bench.config import BenchmarkConfig, CacheMode, WorkloadType
from performance_bench.metrics import CellStatus
from performance_bench.reporting import render_markdown_report
from performance_bench.runner import run_benchmark
from tests.mock_server import MockOpenAIServer


async def test_runner_cold_zero_cache_warm_high_cache_and_privacy(
    mock_server: MockOpenAIServer,
) -> None:
    # Embed credentials in URL, custom secret headers, and secret extra_body field.
    url_with_creds = mock_server.base_url.replace("http://", "http://alice:url-secret@")
    cfg = BenchmarkConfig(
        base_url=url_with_creds,
        label="Sanitized Benchmark",
        api_key="super-secret-token",
        headers={
            "CF-Access-Client-Secret": "cf-secret-val",
            "X-Custom": "hdr-val",
        },
        extra_body={"top_k": 20, "nested_token": "extra-secret-val"},
        redact_endpoint=True,
        contexts=(1000, 2000),
        concurrencies=(1, 2),
        workloads=(WorkloadType.PROSE, WorkloadType.STRUCTURED),
        cache_mode=CacheMode.BOTH,
        max_tokens=16,
        runs=1,
        warmup=1,
    )
    report = await run_benchmark(cfg)
    assert report.interrupted is False
    assert report.model == "test-model"
    assert report.display_title() == "Sanitized Benchmark"
    assert len(report.cells) == 16

    cold_cells = [c for c in report.cells if c.cache_mode == "cold"]
    cached_cells = [c for c in report.cells if c.cache_mode == "cached-prefix"]
    assert all(c.status is CellStatus.OK for c in cold_cells)
    assert all(c.status is CellStatus.OK for c in cached_cells)

    # Real LCP mock cache: cold hits literally 0%, warm hits >= 85% (1k) / >= 92% (2k).
    assert all(c.cache_hit_ratio_median == 0.0 for c in cold_cells)
    for c in cached_cells:
        min_hit = 0.92 if c.target_context >= 2000 else 0.85
        assert (c.cache_hit_ratio_median or 0.0) >= min_hit
    assert all(c.prefill_tps_per_user is None for c in cached_cells)
    assert all(c.prefill_tps_aggregate is None for c in cached_cells)

    # Privacy checks across BOTH JSON and Markdown outputs.
    dumped_json = str(report.to_dict())
    dumped_md = render_markdown_report(report)
    for secret in ("super-secret-token", "cf-secret-val", "hdr-val", "url-secret", "extra-secret"):
        assert secret not in dumped_json
        assert secret not in dumped_md
    assert "127.0.0.1" not in dumped_json
    assert "127.0.0.1" not in dumped_md
    assert report.base_url == "<redacted>"


async def test_runner_warm_cache_miss_adds_note(mock_server: MockOpenAIServer) -> None:
    mock_server.state.enable_prefix_cache = False
    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        contexts=(1000,),
        concurrencies=(1,),
        workloads=(WorkloadType.PROSE,),
        cache_mode=CacheMode.CACHED_PREFIX,
        max_tokens=16,
        warmup=0,
    )
    report = await run_benchmark(cfg)
    assert len(report.cells) == 1
    assert report.cells[0].status is CellStatus.OK
    assert "cache miss" in (report.cells[0].note or "")


async def test_runner_auto_skips_above_advertised_max_model_len(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.max_model_len = 2500
    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        contexts=(1000, 5000),
        concurrencies=(1, 2),
        workloads=(WorkloadType.PROSE,),
        max_tokens=16,
        runs=1,
        warmup=0,
    )
    report = await run_benchmark(cfg)
    by_ctx = {(c.target_context, c.concurrency): c for c in report.cells}
    assert by_ctx[(1000, 1)].status is CellStatus.OK
    assert by_ctx[(1000, 2)].status is CellStatus.OK
    assert by_ctx[(5000, 1)].status is CellStatus.SKIPPED
    assert by_ctx[(5000, 2)].status is CellStatus.SKIPPED


async def test_runner_handles_runtime_context_limit_and_oom_skip(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.max_model_len = None
    mock_server.state.fail_above_prompt_tokens = 2500
    mock_server.state.oom_at_concurrency = 1  # triggers only when enabled below
    mock_server.state.oom_at_concurrency = None
    mock_server.state.max_concurrent_slots = 1
    mock_server.state.prefill_delay_s = 0.05

    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        contexts=(1000, 4000),
        concurrencies=(1, 2, 3),
        workloads=(WorkloadType.PROSE,),
        max_tokens=16,
        runs=1,
        warmup=0,
    )
    report = await run_benchmark(cfg)
    by_ctx = {(c.target_context, c.concurrency): c for c in report.cells}
    assert by_ctx[(1000, 1)].status is CellStatus.OK
    # At 2x with max_concurrent_slots=1 and 50ms prefill, 1 succeeds and 1 gets 503 -> PARTIAL.
    assert by_ctx[(1000, 2)].status is CellStatus.PARTIAL
    assert by_ctx[(4000, 1)].status is CellStatus.ERROR
    assert by_ctx[(4000, 2)].status is CellStatus.SKIPPED
    assert by_ctx[(4000, 3)].status is CellStatus.SKIPPED


async def test_runner_full_oom_at_2x_skips_3x_and_4x(mock_server: MockOpenAIServer) -> None:
    mock_server.state.max_concurrent_slots = 0  # every request at C>=1 fails with 503 OOM
    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        contexts=(1000,),
        concurrencies=(1, 2, 3),
        workloads=(WorkloadType.PROSE,),
        max_tokens=16,
        runs=1,
        warmup=0,
    )
    report = await run_benchmark(cfg)
    by_c = {c.concurrency: c for c in report.cells}
    assert by_c[1].status is CellStatus.ERROR
    assert by_c[2].status is CellStatus.SKIPPED
    assert by_c[3].status is CellStatus.SKIPPED


async def test_runner_failed_prime_records_error_and_respects_no_auto_skip(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.fail_above_prompt_tokens = 100
    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        contexts=(1000,),
        concurrencies=(1, 2),
        workloads=(WorkloadType.PROSE,),
        cache_mode=CacheMode.CACHED_PREFIX,
        max_tokens=16,
        warmup=0,
        auto_skip_context=False,
    )
    report = await run_benchmark(cfg)
    assert [c.status for c in report.cells] == [CellStatus.ERROR, CellStatus.ERROR]
    assert all("prefix priming failed" in (c.note or "") for c in report.cells)


async def test_runner_warmup_fatal_auth_fails_fast(mock_server: MockOpenAIServer) -> None:
    mock_server.state.force_http_status = 401
    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        model="test-model",
        contexts=(1000,),
        concurrencies=(1,),
        workloads=(WorkloadType.PROSE,),
        warmup=1,
    )
    with pytest.raises(RuntimeError, match="Warmup failed"):
        await run_benchmark(cfg)


async def test_runner_mid_cell_cancellation_retains_completed_batches(
    mock_server: MockOpenAIServer,
) -> None:
    mock_server.state.prefill_delay_s = 0.04
    cfg = BenchmarkConfig(
        base_url=mock_server.base_url,
        contexts=(1000,),
        concurrencies=(1,),
        workloads=(WorkloadType.PROSE,),
        max_tokens=16,
        runs=5,
        warmup=0,
    )
    task = asyncio.create_task(run_benchmark(cfg))
    # Let 1-2 repeats finish before cancelling mid-cell.
    await asyncio.sleep(0.14)
    task.cancel()
    report = await task
    assert report.interrupted is True
    assert len(report.cells) == 1
    assert 1 <= len(report.cells[0].runs) < 5
