"""Metrics data models and statistical aggregation for LLM performance benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import mean, median
from typing import Any


class CellStatus(StrEnum):
    """Execution status of a benchmark matrix cell."""

    OK = "ok"
    PARTIAL = "partial"
    SKIPPED = "skipped"
    ERROR = "error"


class ErrorKind(StrEnum):
    """Classified failure reason for graceful matrix handling."""

    NONE = "none"
    CONTEXT_LIMIT = "context_limit"
    CAPACITY_OR_OOM = "capacity_or_oom"
    TIMEOUT = "timeout"
    HTTP_ERROR = "http_error"
    CONNECTION_ERROR = "connection_error"
    EMPTY_RESPONSE = "empty_response"


@dataclass(slots=True)
class StreamResult:
    """Raw measurements and derived throughput metrics for one streamed request."""

    worker_id: int
    status: str  # "ok" or "error"
    t_start: float
    t_first_token: float | None = None
    t_first_answer: float | None = None
    t_last_token: float | None = None
    t_done: float | None = None
    prompt_tokens: int = 0
    cached_tokens: int | None = None
    completion_tokens: int = 0
    reasoning_tokens: int | None = None
    sse_token_chunks: int = 0
    output_chars: int = 0
    reasoning_chars: int = 0
    content_text: str | None = None
    reasoning_text: str | None = None
    finish_reason: str | None = None
    usage_source: str = "server"  # "server", "server_timings", or "estimated"
    error_kind: ErrorKind = ErrorKind.NONE
    error_message: str | None = None
    http_status: int | None = None
    server_timings: dict[str, Any] | None = None

    @property
    def uncached_prompt_tokens(self) -> int | None:
        if self.cached_tokens is None:
            return None
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def cache_hit_ratio(self) -> float | None:
        if self.cached_tokens is None or self.prompt_tokens <= 0:
            return None
        return min(1.0, max(0.0, self.cached_tokens / self.prompt_tokens))

    @property
    def ttft_s(self) -> float | None:
        if self.t_first_token is None:
            return None
        delta = self.t_first_token - self.t_start
        return delta if delta > 0 else None

    @property
    def ttft_ms(self) -> float | None:
        return self.ttft_s * 1000.0 if self.ttft_s is not None else None

    @property
    def ttfa_ms(self) -> float | None:
        if self.t_first_answer is None:
            return None
        delta = self.t_first_answer - self.t_start
        return delta * 1000.0 if delta > 0 else None

    @property
    def decode_s(self) -> float | None:
        if self.t_first_token is None or self.t_last_token is None:
            return None
        delta = self.t_last_token - self.t_first_token
        return delta if delta > 0 else None

    @property
    def e2e_s(self) -> float | None:
        end = self.t_last_token if self.t_last_token is not None else self.t_done
        if end is None:
            return None
        delta = end - self.t_start
        return delta if delta > 0 else None

    @property
    def prefill_tps(self) -> float | None:
        """Effective client-side prompt throughput: prompt_tokens / ttft_s."""
        if self.prompt_tokens <= 0 or self.ttft_s is None:
            return None
        return self.prompt_tokens / self.ttft_s

    @property
    def uncached_prefill_tps(self) -> float | None:
        uncached = self.uncached_prompt_tokens
        if uncached is None or uncached <= 0 or self.ttft_s is None:
            return None
        return uncached / self.ttft_s

    @property
    def decode_tps(self) -> float | None:
        """Per-stream decode speed using ITL convention: (completion_tokens - 1) / decode_s."""
        if self.completion_tokens <= 1 or self.decode_s is None:
            return None
        return (self.completion_tokens - 1) / self.decode_s

    @property
    def tpot_ms(self) -> float | None:
        """Time per output token (inter-token latency) in milliseconds."""
        if self.completion_tokens <= 1 or self.decode_s is None:
            return None
        return (self.decode_s * 1000.0) / (self.completion_tokens - 1)

    @property
    def e2e_tps(self) -> float | None:
        if self.completion_tokens <= 0 or self.e2e_s is None:
            return None
        return self.completion_tokens / self.e2e_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "status": self.status,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "uncached_prompt_tokens": self.uncached_prompt_tokens,
            "cache_hit_ratio": _round_opt(self.cache_hit_ratio, 4),
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "sse_token_chunks": self.sse_token_chunks,
            "finish_reason": self.finish_reason,
            "usage_source": self.usage_source,
            "ttft_ms": _round_opt(self.ttft_ms, 2),
            "ttfa_ms": _round_opt(self.ttfa_ms, 2),
            "decode_s": _round_opt(self.decode_s, 4),
            "e2e_s": _round_opt(self.e2e_s, 4),
            "prefill_tps": _round_opt(self.prefill_tps, 2),
            "uncached_prefill_tps": _round_opt(self.uncached_prefill_tps, 2),
            "decode_tps": _round_opt(self.decode_tps, 2),
            "tpot_ms": _round_opt(self.tpot_ms, 3),
            "e2e_tps": _round_opt(self.e2e_tps, 2),
            "error_kind": self.error_kind.value,
            "error_message": self.error_message,
            "http_status": self.http_status,
            "server_timings": self.server_timings,
        }


@dataclass(slots=True)
class BatchRunSummary:
    """Wall-clock and per-stream metrics for one concurrent batch execution."""

    run_index: int
    concurrency: int
    streams: list[StreamResult]
    ok_count: int = 0
    error_count: int = 0
    ttfa_answered_count: int = 0
    batch_wall_s: float | None = None
    prefill_span_s: float | None = None
    decode_span_s: float | None = None
    total_prompt_tokens: int = 0
    total_cached_tokens: int | None = None
    total_completion_tokens: int = 0
    total_reasoning_tokens: int | None = None
    mean_prompt_tokens: float | None = None
    mean_cached_tokens: float | None = None
    mean_cache_hit_ratio: float | None = None
    mean_completion_tokens: float | None = None
    ttft_ms_median: float | None = None
    ttft_ms_p95: float | None = None
    ttfa_ms_median: float | None = None
    tpot_ms_median: float | None = None
    per_user_prefill_tps_mean: float | None = None
    per_user_decode_tps_mean: float | None = None
    aggregate_prefill_tps: float | None = None
    aggregate_decode_tps: float | None = None
    aggregate_e2e_tps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_index": self.run_index,
            "concurrency": self.concurrency,
            "ok_count": self.ok_count,
            "error_count": self.error_count,
            "ttfa_answered_count": self.ttfa_answered_count,
            "batch_wall_s": _round_opt(self.batch_wall_s, 4),
            "prefill_span_s": _round_opt(self.prefill_span_s, 4),
            "decode_span_s": _round_opt(self.decode_span_s, 4),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "mean_prompt_tokens": _round_opt(self.mean_prompt_tokens, 1),
            "mean_cached_tokens": _round_opt(self.mean_cached_tokens, 1),
            "mean_cache_hit_ratio": _round_opt(self.mean_cache_hit_ratio, 4),
            "mean_completion_tokens": _round_opt(self.mean_completion_tokens, 1),
            "ttft_ms_median": _round_opt(self.ttft_ms_median, 2),
            "ttft_ms_p95": _round_opt(self.ttft_ms_p95, 2),
            "ttfa_ms_median": _round_opt(self.ttfa_ms_median, 2),
            "tpot_ms_median": _round_opt(self.tpot_ms_median, 3),
            "per_user_prefill_tps_mean": _round_opt(self.per_user_prefill_tps_mean, 2),
            "per_user_decode_tps_mean": _round_opt(self.per_user_decode_tps_mean, 2),
            "aggregate_prefill_tps": _round_opt(self.aggregate_prefill_tps, 2),
            "aggregate_decode_tps": _round_opt(self.aggregate_decode_tps, 2),
            "aggregate_e2e_tps": _round_opt(self.aggregate_e2e_tps, 2),
            "streams": [s.to_dict() for s in self.streams],
        }


@dataclass(slots=True)
class CellSummary:
    """Aggregated result for one (cache_mode, workload, target_context, concurrency) cell."""

    cache_mode: str
    workload: str
    target_context: int
    concurrency: int
    status: CellStatus
    note: str | None = None
    runs: list[BatchRunSummary] = field(default_factory=list)
    ok_streams: int = 0
    total_streams: int = 0
    ttfa_answered: int = 0
    usage_sources: list[str] = field(default_factory=list)
    prompt_tokens_median: float | None = None
    cached_tokens_median: float | None = None
    cache_hit_ratio_median: float | None = None
    completion_tokens_median: float | None = None
    ttft_ms_median: float | None = None
    ttft_ms_p95: float | None = None
    ttfa_ms_median: float | None = None
    tpot_ms_median: float | None = None
    prefill_tps_per_user: float | None = None
    prefill_tps_aggregate: float | None = None
    decode_tps_per_user: float | None = None
    decode_tps_aggregate: float | None = None
    e2e_tps_aggregate: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_mode": self.cache_mode,
            "workload": self.workload,
            "target_context": self.target_context,
            "concurrency": self.concurrency,
            "status": self.status.value,
            "note": self.note,
            "ok_streams": self.ok_streams,
            "total_streams": self.total_streams,
            "ttfa_answered": self.ttfa_answered,
            "usage_sources": self.usage_sources,
            "prompt_tokens_median": _round_opt(self.prompt_tokens_median, 1),
            "cached_tokens_median": _round_opt(self.cached_tokens_median, 1),
            "cache_hit_ratio_median": _round_opt(self.cache_hit_ratio_median, 4),
            "completion_tokens_median": _round_opt(self.completion_tokens_median, 1),
            "ttft_ms_median": _round_opt(self.ttft_ms_median, 2),
            "ttft_ms_p95": _round_opt(self.ttft_ms_p95, 2),
            "ttfa_ms_median": _round_opt(self.ttfa_ms_median, 2),
            "tpot_ms_median": _round_opt(self.tpot_ms_median, 3),
            "prefill_tps_per_user": _round_opt(self.prefill_tps_per_user, 2),
            "prefill_tps_aggregate": _round_opt(self.prefill_tps_aggregate, 2),
            "decode_tps_per_user": _round_opt(self.decode_tps_per_user, 2),
            "decode_tps_aggregate": _round_opt(self.decode_tps_aggregate, 2),
            "e2e_tps_aggregate": _round_opt(self.e2e_tps_aggregate, 2),
            "runs": [r.to_dict() for r in self.runs],
        }


@dataclass(slots=True)
class BenchmarkReport:
    """Top-level benchmark report containing metadata, calibration, and matrix results."""

    version: str
    timestamp_utc: str
    base_url: str
    model: str
    endpoint: str
    server_max_model_len: int | None
    config: dict[str, Any]
    calibrations: dict[str, dict[str, Any]]
    cells: list[CellSummary]
    label: str | None = None
    interrupted: bool = False
    elapsed_s: float = 0.0

    def display_title(self) -> str:
        return self.label or self.model

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "timestamp_utc": self.timestamp_utc,
            "label": self.label,
            "base_url": self.base_url,
            "model": self.model,
            "endpoint": self.endpoint,
            "server_max_model_len": self.server_max_model_len,
            "config": self.config,
            "calibrations": self.calibrations,
            "interrupted": self.interrupted,
            "elapsed_s": round(self.elapsed_s, 2),
            "cells": [c.to_dict() for c in self.cells],
        }


def percentile(values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile p in [0, 100]."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def summarize_batch(
    run_index: int, concurrency: int, streams: list[StreamResult]
) -> BatchRunSummary:
    """Aggregate one concurrent batch execution from its individual stream results."""
    ok = [s for s in streams if s.status == "ok"]
    summary = BatchRunSummary(
        run_index=run_index,
        concurrency=concurrency,
        streams=streams,
        ok_count=len(ok),
        error_count=len(streams) - len(ok),
    )

    # Occupied batch wall-clock span includes failed/timed-out peers so partial batches
    # do not overstate delivered end-to-end throughput.
    all_starts = [s.t_start for s in streams]
    all_ends = [
        end
        for s in streams
        for end in (s.t_last_token if s.status == "ok" and s.t_last_token else s.t_done,)
        if end is not None
    ]
    if all_starts and all_ends:
        wall = max(all_ends) - min(all_starts)
        if wall > 0:
            summary.batch_wall_s = wall

    if not ok:
        return summary

    summary.total_prompt_tokens = sum(s.prompt_tokens for s in ok)
    summary.total_completion_tokens = sum(s.completion_tokens for s in ok)

    cached_vals = [s.cached_tokens for s in ok if s.cached_tokens is not None]
    if cached_vals:
        summary.total_cached_tokens = sum(cached_vals)
        summary.mean_cached_tokens = mean(cached_vals)

    reasoning_vals = [s.reasoning_tokens for s in ok if s.reasoning_tokens is not None]
    if reasoning_vals:
        summary.total_reasoning_tokens = sum(reasoning_vals)

    summary.mean_prompt_tokens = mean(s.prompt_tokens for s in ok)
    summary.mean_completion_tokens = mean(s.completion_tokens for s in ok)

    ratios = [s.cache_hit_ratio for s in ok if s.cache_hit_ratio is not None]
    if ratios:
        summary.mean_cache_hit_ratio = mean(ratios)

    ttfts = [s.ttft_ms for s in ok if s.ttft_ms is not None]
    if ttfts:
        summary.ttft_ms_median = median(ttfts)
        summary.ttft_ms_p95 = percentile(ttfts, 95.0)

    ttfas = [s.ttfa_ms for s in ok if s.ttfa_ms is not None]
    summary.ttfa_answered_count = len(ttfas)
    if ttfas:
        summary.ttfa_ms_median = median(ttfas)

    tpots = [s.tpot_ms for s in ok if s.tpot_ms is not None]
    if tpots:
        summary.tpot_ms_median = median(tpots)

    prefills = [s.prefill_tps for s in ok if s.prefill_tps is not None]
    if prefills:
        summary.per_user_prefill_tps_mean = mean(prefills)

    decodes = [s.decode_tps for s in ok if s.decode_tps is not None]
    if decodes:
        summary.per_user_decode_tps_mean = mean(decodes)

    if summary.batch_wall_s and summary.total_completion_tokens > 0:
        summary.aggregate_e2e_tps = summary.total_completion_tokens / summary.batch_wall_s

    # Align numerator and denominator to the exact same eligible streams.
    prefill_eligible = [s for s in ok if s.t_first_token is not None and s.prompt_tokens > 0]
    if prefill_eligible:
        prefill_span = max(s.t_first_token for s in prefill_eligible) - min(  # type: ignore[type-var]
            s.t_start for s in prefill_eligible
        )
        if prefill_span > 0:
            summary.prefill_span_s = prefill_span
            summary.aggregate_prefill_tps = (
                sum(s.prompt_tokens for s in prefill_eligible) / prefill_span
            )

    decode_eligible = [
        s
        for s in ok
        if s.t_first_token is not None and s.t_last_token is not None and s.completion_tokens > 1
    ]
    if decode_eligible:
        decode_span = max(s.t_last_token for s in decode_eligible) - min(  # type: ignore[type-var]
            s.t_first_token
            for s in decode_eligible  # type: ignore[type-var]
        )
        decode_tokens = sum(s.completion_tokens - 1 for s in decode_eligible)
        if decode_span > 0 and decode_tokens > 0:
            summary.decode_span_s = decode_span
            summary.aggregate_decode_tps = decode_tokens / decode_span

    return summary


def summarize_cell(
    *,
    cache_mode: str,
    workload: str,
    target_context: int,
    concurrency: int,
    runs: list[BatchRunSummary],
) -> CellSummary:
    """Aggregate repeated runs of a single matrix cell using medians."""
    ok_streams = sum(r.ok_count for r in runs)
    total_streams = sum(r.ok_count + r.error_count for r in runs)
    valid_runs = [r for r in runs if r.ok_count > 0]

    first_err: str | None = None
    for r in runs:
        for s in r.streams:
            if s.error_message:
                first_err = s.error_message
                break
        if first_err:
            break

    if not valid_runs:
        return CellSummary(
            cache_mode=cache_mode,
            workload=workload,
            target_context=target_context,
            concurrency=concurrency,
            status=CellStatus.ERROR,
            note=first_err or "all requests failed",
            runs=runs,
            ok_streams=0,
            total_streams=total_streams,
        )

    status = CellStatus.OK if ok_streams == total_streams else CellStatus.PARTIAL
    notes: list[str] = []
    if status is CellStatus.PARTIAL:
        partial_msg = f"{ok_streams}/{total_streams} streams succeeded"
        if first_err:
            partial_msg = f"{partial_msg}; first error: {first_err}"
        notes.append(partial_msg)

    ok_stream_objs = [s for r in valid_runs for s in r.streams if s.status == "ok"]
    all_ttfts = [s.ttft_ms for s in ok_stream_objs if s.ttft_ms is not None]
    all_ttfas = [s.ttfa_ms for s in ok_stream_objs if s.ttfa_ms is not None]
    usage_sources = sorted({s.usage_source for s in ok_stream_objs})
    cache_ratio_med = _med([r.mean_cache_hit_ratio for r in valid_runs])

    if cache_mode == "cached-prefix":
        if cache_ratio_med is None:
            notes.append("server did not report cached_tokens")
        elif cache_ratio_med < 0.5:
            notes.append("prefix cache miss (<50% cached) — timings reflect cold prefill")

    # Suppress prefill tok/s on cached-prefix cells so cached tokens are not credited as prefill.
    is_warm = cache_mode == "cached-prefix"
    prefill_u = None if is_warm else _med([r.per_user_prefill_tps_mean for r in valid_runs])
    prefill_agg = None if is_warm else _med([r.aggregate_prefill_tps for r in valid_runs])

    return CellSummary(
        cache_mode=cache_mode,
        workload=workload,
        target_context=target_context,
        concurrency=concurrency,
        status=status,
        note="; ".join(notes) if notes else None,
        runs=runs,
        ok_streams=ok_streams,
        total_streams=total_streams,
        ttfa_answered=len(all_ttfas),
        usage_sources=usage_sources,
        prompt_tokens_median=_med([r.mean_prompt_tokens for r in valid_runs]),
        cached_tokens_median=_med([r.mean_cached_tokens for r in valid_runs]),
        cache_hit_ratio_median=cache_ratio_med,
        completion_tokens_median=_med([r.mean_completion_tokens for r in valid_runs]),
        ttft_ms_median=_med([r.ttft_ms_median for r in valid_runs]),
        ttft_ms_p95=percentile(all_ttfts, 95.0),
        ttfa_ms_median=median(all_ttfas) if all_ttfas else None,
        tpot_ms_median=_med([r.tpot_ms_median for r in valid_runs]),
        prefill_tps_per_user=prefill_u,
        prefill_tps_aggregate=prefill_agg,
        decode_tps_per_user=_med([r.per_user_decode_tps_mean for r in valid_runs]),
        decode_tps_aggregate=_med([r.aggregate_decode_tps for r in valid_runs]),
        e2e_tps_aggregate=_med([r.aggregate_e2e_tps for r in valid_runs]),
    )


def _med(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return median(clean) if clean else None


def _round_opt(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None
