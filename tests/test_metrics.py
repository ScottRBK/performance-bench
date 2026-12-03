"""Unit tests for streaming and batch metrics calculations."""

from __future__ import annotations

import pytest

from performance_bench.metrics import (
    CellStatus,
    ErrorKind,
    StreamResult,
    percentile,
    summarize_batch,
    summarize_cell,
)


def test_stream_result_formulas() -> None:
    r = StreamResult(
        worker_id=0,
        status="ok",
        t_start=10.0,
        t_first_token=10.5,  # TTFT = 500 ms
        t_first_answer=10.8,  # TTFA = 800 ms
        t_last_token=11.5,  # decode_s = 1.0 s, e2e_s = 1.5 s
        t_done=11.55,
        prompt_tokens=5000,
        cached_tokens=1000,
        completion_tokens=101,
        reasoning_tokens=30,
    )
    assert r.ttft_ms == pytest.approx(500.0)
    assert r.ttfa_ms == pytest.approx(800.0)
    assert r.prefill_tps == pytest.approx(10_000.0)
    assert r.uncached_prefill_tps == pytest.approx(8_000.0)
    assert r.cache_hit_ratio == pytest.approx(0.2)
    assert r.decode_tps == pytest.approx(100.0)
    assert r.tpot_ms == pytest.approx(10.0)
    assert r.e2e_tps == pytest.approx(101.0 / 1.5)


def test_unreported_cache_tokens_stays_none() -> None:
    r = StreamResult(
        worker_id=0,
        status="ok",
        t_start=0.0,
        t_first_token=0.2,
        t_last_token=1.2,
        t_done=1.2,
        prompt_tokens=1000,
        cached_tokens=None,
        completion_tokens=51,
    )
    assert r.cache_hit_ratio is None
    assert r.uncached_prompt_tokens is None
    batch = summarize_batch(0, 1, [r])
    assert batch.mean_cache_hit_ratio is None
    assert batch.total_cached_tokens is None


def test_stream_result_single_token_guards_against_div_zero() -> None:
    r = StreamResult(
        worker_id=0,
        status="ok",
        t_start=1.0,
        t_first_token=1.2,
        t_last_token=1.2,
        t_done=1.25,
        prompt_tokens=100,
        completion_tokens=1,
    )
    assert r.decode_s is None
    assert r.decode_tps is None
    assert r.tpot_ms is None
    assert r.prefill_tps == pytest.approx(500.0)


def test_serialized_concurrency_does_not_inflate_aggregate_decode() -> None:
    s0 = StreamResult(
        worker_id=0,
        status="ok",
        t_start=0.0,
        t_first_token=0.5,
        t_last_token=1.5,
        t_done=1.5,
        prompt_tokens=1000,
        completion_tokens=101,
    )
    s1 = StreamResult(
        worker_id=1,
        status="ok",
        t_start=0.0,
        t_first_token=2.0,
        t_last_token=3.0,
        t_done=3.0,
        prompt_tokens=1000,
        completion_tokens=101,
    )
    batch = summarize_batch(0, 2, [s0, s1])
    assert batch.per_user_decode_tps_mean == pytest.approx(100.0)
    assert batch.aggregate_decode_tps == pytest.approx(80.0)
    assert batch.aggregate_prefill_tps == pytest.approx(1000.0)


def test_parallel_concurrency_scales_aggregate_decode() -> None:
    streams = [
        StreamResult(
            worker_id=i,
            status="ok",
            t_start=0.0,
            t_first_token=0.5,
            t_last_token=1.5,
            t_done=1.5,
            prompt_tokens=1000,
            completion_tokens=101,
        )
        for i in range(2)
    ]
    batch = summarize_batch(0, 2, streams)
    assert batch.per_user_decode_tps_mean == pytest.approx(100.0)
    assert batch.aggregate_decode_tps == pytest.approx(200.0)


def test_partial_batch_with_slow_timeout_reflects_occupied_wall_time() -> None:
    # Stream 0 finishes 100 tokens in 1.0s; stream 1 times out at 10.0s.
    ok_stream = StreamResult(
        worker_id=0,
        status="ok",
        t_start=0.0,
        t_first_token=0.1,
        t_last_token=1.0,
        t_done=1.0,
        prompt_tokens=500,
        completion_tokens=100,
    )
    timeout_stream = StreamResult(
        worker_id=1,
        status="error",
        t_start=0.0,
        t_done=10.0,
        error_kind=ErrorKind.TIMEOUT,
        error_message="Request timed out after 10.0s",
    )
    batch = summarize_batch(0, 2, [ok_stream, timeout_stream])
    assert batch.batch_wall_s == pytest.approx(10.0)
    assert batch.aggregate_e2e_tps == pytest.approx(10.0)


def test_usage_only_stream_excluded_from_decode_aggregate() -> None:
    normal = StreamResult(
        worker_id=0,
        status="ok",
        t_start=0.0,
        t_first_token=0.1,
        t_last_token=1.1,
        t_done=1.1,
        prompt_tokens=500,
        completion_tokens=101,
    )
    # Missing t_first_token/t_last_token must not inflate numerator over normal's 1.0s span.
    usage_only = StreamResult(
        worker_id=1,
        status="ok",
        t_start=0.0,
        t_done=1.1,
        prompt_tokens=500,
        completion_tokens=1000,
    )
    batch = summarize_batch(0, 2, [normal, usage_only])
    assert batch.aggregate_decode_tps == pytest.approx(100.0)


def test_cached_prefix_suppresses_prefill_tps_and_flags_cache_miss() -> None:
    hit_stream = StreamResult(
        worker_id=0,
        status="ok",
        t_start=0.0,
        t_first_token=0.1,
        t_last_token=1.1,
        t_done=1.1,
        prompt_tokens=20_000,
        cached_tokens=19_800,
        completion_tokens=101,
    )
    warm_hit = summarize_cell(
        cache_mode="cached-prefix",
        workload="prose",
        target_context=20_000,
        concurrency=1,
        runs=[summarize_batch(0, 1, [hit_stream])],
    )
    assert warm_hit.prefill_tps_per_user is None
    assert warm_hit.prefill_tps_aggregate is None
    assert warm_hit.note is None

    miss_stream = StreamResult(
        worker_id=0,
        status="ok",
        t_start=0.0,
        t_first_token=2.0,
        t_last_token=3.0,
        t_done=3.0,
        prompt_tokens=20_000,
        cached_tokens=50,
        completion_tokens=101,
    )
    warm_miss = summarize_cell(
        cache_mode="cached-prefix",
        workload="prose",
        target_context=20_000,
        concurrency=1,
        runs=[summarize_batch(0, 1, [miss_stream])],
    )
    assert warm_miss.prefill_tps_aggregate is None
    assert "cache miss" in (warm_miss.note or "")


def test_summarize_cell_partial_includes_error_and_ttfa_count() -> None:
    ok_answered = StreamResult(
        worker_id=0,
        status="ok",
        t_start=0.0,
        t_first_token=0.1,
        t_first_answer=0.3,
        t_last_token=1.1,
        t_done=1.1,
        prompt_tokens=500,
        completion_tokens=51,
    )
    ok_reasoning_only = StreamResult(
        worker_id=1,
        status="ok",
        t_start=0.0,
        t_first_token=0.1,
        t_first_answer=None,
        t_last_token=1.1,
        t_done=1.1,
        prompt_tokens=500,
        completion_tokens=51,
    )
    err_stream = StreamResult(
        worker_id=2,
        status="error",
        t_start=0.0,
        t_done=0.05,
        error_kind=ErrorKind.CAPACITY_OR_OOM,
        error_message="HTTP 503: no slot",
    )
    partial = summarize_cell(
        cache_mode="cold",
        workload="prose",
        target_context=5000,
        concurrency=3,
        runs=[summarize_batch(0, 3, [ok_answered, ok_reasoning_only, err_stream])],
    )
    assert partial.status is CellStatus.PARTIAL
    assert partial.ok_streams == 2
    assert partial.total_streams == 3
    assert partial.ttfa_answered == 1
    assert "HTTP 503: no slot" in (partial.note or "")


def test_percentile_interpolation() -> None:
    assert percentile([], 95) is None
    assert percentile([42.0], 95) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)
