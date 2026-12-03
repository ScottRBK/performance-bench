"""Benchmark matrix orchestrator for cold and cached-prefix sweeps."""

from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from performance_bench import __version__
from performance_bench.client import BenchmarkClient, ServerInfo, sanitize_url
from performance_bench.config import BenchmarkConfig, CacheMode
from performance_bench.corpus import build_prompt
from performance_bench.metrics import (
    BatchRunSummary,
    BenchmarkReport,
    CellStatus,
    CellSummary,
    ErrorKind,
    StreamResult,
    summarize_batch,
    summarize_cell,
)
from performance_bench.tokenizer import TokenCalibrator

ProgressCallback = Callable[[str], None]
CellCallback = Callable[[CellSummary, int, int], None]

_SENSITIVE_KEY_PARTS = ("key", "token", "secret", "password", "auth")
_FATAL_WARMUP_HTTP = frozenset({401, 403, 404})


def derive_seed(base_seed: int, *parts: object) -> int:
    """Derive a cross-process deterministic integer seed using SHA-256."""
    material = "|".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:8], "big")


def _sanitize_extra_body(obj: Any) -> Any:
    """Recursively redact values under secret-like keys in extra_body."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if any(part in k.lower() for part in _SENSITIVE_KEY_PARTS):
                out[k] = "<redacted>"
            else:
                out[k] = _sanitize_extra_body(v)
        return out
    if isinstance(obj, list):
        return [_sanitize_extra_body(item) for item in obj]
    return obj


def _safe_config_snapshot(config: BenchmarkConfig) -> dict[str, Any]:
    """Return config metadata with api_key, all header values, and secret extra_body redacted."""
    safe_headers = dict.fromkeys(config.headers, "<redacted>")
    return {
        "endpoint": config.endpoint.value,
        "contexts": list(config.contexts),
        "concurrencies": list(config.concurrencies),
        "workloads": [w.value for w in config.workloads],
        "cache_mode": config.cache_mode.value,
        "max_tokens": config.max_tokens,
        "runs": config.runs,
        "warmup": config.warmup,
        "timeout_s": config.timeout_s,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "seed": config.seed,
        "reasoning_effort": config.reasoning_effort,
        "extra_body": _sanitize_extra_body(config.extra_body),
        "headers": safe_headers,
        "auto_skip_context": config.auto_skip_context,
        "redact_endpoint": config.redact_endpoint,
    }


def _cache_modes_to_run(mode: CacheMode) -> list[str]:
    if mode is CacheMode.COLD:
        return ["cold"]
    if mode is CacheMode.CACHED_PREFIX:
        return ["cached-prefix"]
    return ["cold", "cached-prefix"]


async def run_benchmark(
    config: BenchmarkConfig,
    *,
    on_status: ProgressCallback | None = None,
    on_cell: CellCallback | None = None,
    stop_event: asyncio.Event | None = None,
) -> BenchmarkReport:
    """Execute the configured benchmark matrix and return a complete (or partial) report."""
    config.validate()
    started = time.perf_counter()
    timestamp_utc = datetime.now(UTC).isoformat(timespec="seconds")
    run_uid = uuid.uuid4().hex[:10]

    def emit(msg: str) -> None:
        if on_status is not None:
            on_status(msg)

    def should_stop() -> bool:
        return stop_event is not None and stop_event.is_set()

    cells: list[CellSummary] = []
    interrupted = False
    server_info: ServerInfo | None = None
    calibrations: dict[str, dict[str, Any]] = {}
    reported_url = (
        "<redacted>" if config.redact_endpoint else sanitize_url(config.normalized_base_url())
    )

    async with BenchmarkClient(config) as client:
        try:
            emit(f"Probing {reported_url} ...")
            server_info = await client.discover_server_info()
            model = server_info.selected_model
            emit(
                f"Target model: {model} "
                f"(advertised context: {server_info.max_model_len or 'unknown'})"
            )

            ct_kwargs = config.extra_body.get("chat_template_kwargs")
            calibrator = TokenCalibrator(
                client=client,
                model=model,
                endpoint=config.endpoint,
                reasoning_effort=config.reasoning_effort,
                chat_template_kwargs=ct_kwargs if isinstance(ct_kwargs, dict) else None,
                base_seed=config.seed,
            )

            for workload in config.workloads:
                if should_stop():
                    interrupted = True
                    break
                cal = await calibrator.calibrate(workload)
                emit(
                    f"Calibrated {workload.value}: {cal.tokens_per_block:.1f} tok/block, "
                    f"overhead {cal.overhead_tokens:.0f} tok ({cal.method})"
                )
            calibrations = calibrator.all_calibrations()

            if not interrupted and config.warmup > 0:
                emit(f"Running {config.warmup} warmup request(s)...")
                for w_idx in range(config.warmup):
                    if should_stop():
                        interrupted = True
                        break
                    warm_prompt = build_prompt(
                        workload=config.workloads[0],
                        block_count=1.0,
                        salt=f"warmup-{run_uid}-{w_idx}",
                        seed=derive_seed(config.seed, "warmup", w_idx),
                        endpoint=config.endpoint,
                    )
                    warm_res = await client.stream_request(
                        worker_id=0,
                        model=model,
                        prompt=warm_prompt,
                        max_tokens=min(32, config.max_tokens),
                    )
                    if warm_res.status != "ok" and (
                        warm_res.error_kind is ErrorKind.CONNECTION_ERROR
                        or warm_res.http_status in _FATAL_WARMUP_HTTP
                    ):
                        raise RuntimeError(
                            f"Warmup failed against {reported_url}: {warm_res.error_message}"
                        )

            cache_modes = _cache_modes_to_run(config.cache_mode)
            ordered_contexts = sorted(config.contexts)
            ordered_concurrencies = sorted(config.concurrencies)
            min_concurrency = ordered_concurrencies[0]
            total_cells = (
                len(cache_modes)
                * len(ordered_contexts)
                * len(config.workloads)
                * len(ordered_concurrencies)
            )
            completed_cells = 0

            # Learned only at min_concurrency so high-concurrency limits don't blacklist a context.
            context_limit_hit: set[int] = set()

            for c_mode in cache_modes:
                if interrupted or should_stop():
                    interrupted = True
                    break
                for target_ctx in ordered_contexts:
                    if interrupted or should_stop():
                        interrupted = True
                        break
                    for workload in config.workloads:
                        if interrupted or should_stop():
                            interrupted = True
                            break
                        capacity_threshold: int | None = None
                        shared_prefix_salt = f"prefix-{run_uid}-c{target_ctx}-{workload.value}"
                        shared_prefix_seed = derive_seed(
                            config.seed, "cached-prefix", target_ctx, workload.value
                        )
                        prefix_primed = False
                        prefix_prime_error: StreamResult | None = None
                        prime_asst_content: str | None = None
                        prime_asst_reasoning: str | None = None

                        for concurrency in ordered_concurrencies:
                            if should_stop():
                                interrupted = True
                                break
                            completed_cells += 1

                            if (
                                config.auto_skip_context
                                and server_info.max_model_len is not None
                                and (target_ctx + config.max_tokens) > server_info.max_model_len
                            ):
                                cell = CellSummary(
                                    cache_mode=c_mode,
                                    workload=workload.value,
                                    target_context=target_ctx,
                                    concurrency=concurrency,
                                    status=CellStatus.SKIPPED,
                                    note=(
                                        f"target {target_ctx} + max_tokens {config.max_tokens} "
                                        f"> server max_model_len {server_info.max_model_len}"
                                    ),
                                )
                                cells.append(cell)
                                if on_cell:
                                    on_cell(cell, completed_cells, total_cells)
                                continue

                            if config.auto_skip_context and target_ctx in context_limit_hit:
                                cell = CellSummary(
                                    cache_mode=c_mode,
                                    workload=workload.value,
                                    target_context=target_ctx,
                                    concurrency=concurrency,
                                    status=CellStatus.SKIPPED,
                                    note=f"context {target_ctx} exceeded server context limit",
                                )
                                cells.append(cell)
                                if on_cell:
                                    on_cell(cell, completed_cells, total_cells)
                                continue

                            if (
                                config.auto_skip_context
                                and capacity_threshold is not None
                                and concurrency > capacity_threshold
                            ):
                                cell = CellSummary(
                                    cache_mode=c_mode,
                                    workload=workload.value,
                                    target_context=target_ctx,
                                    concurrency=concurrency,
                                    status=CellStatus.SKIPPED,
                                    note=(
                                        f"skipped after capacity/timeout failure at "
                                        f"{capacity_threshold}x concurrency"
                                    ),
                                )
                                cells.append(cell)
                                if on_cell:
                                    on_cell(cell, completed_cells, total_cells)
                                continue

                            block_count, est_tokens = await calibrator.resolve_block_count(
                                workload=workload,
                                target_tokens=target_ctx,
                                cache_mode=c_mode,
                                refine=True,
                            )

                            # Prime once per (workload, ctx); re-attempt if --no-auto-skip.
                            need_prime = c_mode == "cached-prefix" and (
                                not prefix_primed
                                or (not config.auto_skip_context and prefix_prime_error is not None)
                            )
                            if need_prime:
                                prime_prompt = build_prompt(
                                    workload=workload,
                                    block_count=block_count,
                                    salt=shared_prefix_salt,
                                    seed=shared_prefix_seed,
                                    endpoint=config.endpoint,
                                    prime_only=True,
                                )
                                prime_res = await client.stream_request(
                                    worker_id=0,
                                    model=model,
                                    prompt=prime_prompt,
                                    max_tokens=min(32, config.max_tokens),
                                    estimated_prompt_tokens=est_tokens,
                                    capture_text=True,
                                )
                                prefix_primed = True
                                if prime_res.status != "ok":
                                    prefix_prime_error = prime_res
                                else:
                                    prefix_prime_error = None
                                    prime_asst_content = prime_res.content_text or ""
                                    prime_asst_reasoning = prime_res.reasoning_text

                            if c_mode == "cached-prefix" and prefix_prime_error is not None:
                                if (
                                    prefix_prime_error.error_kind is ErrorKind.CONTEXT_LIMIT
                                    and concurrency == min_concurrency
                                ):
                                    context_limit_hit.add(target_ctx)
                                elif prefix_prime_error.error_kind in (
                                    ErrorKind.CAPACITY_OR_OOM,
                                    ErrorKind.TIMEOUT,
                                ):
                                    capacity_threshold = concurrency
                                cell = CellSummary(
                                    cache_mode=c_mode,
                                    workload=workload.value,
                                    target_context=target_ctx,
                                    concurrency=concurrency,
                                    status=CellStatus.ERROR,
                                    note=(
                                        f"prefix priming failed: {prefix_prime_error.error_message}"
                                    ),
                                )
                                cells.append(cell)
                                if on_cell:
                                    on_cell(cell, completed_cells, total_cells)
                                continue

                            batch_runs: list[BatchRunSummary] = []
                            try:
                                for run_idx in range(config.runs):
                                    if should_stop():
                                        interrupted = True
                                        break
                                    prompts = []
                                    for worker_id in range(concurrency):
                                        if c_mode == "cold":
                                            w_seed = derive_seed(
                                                config.seed,
                                                c_mode,
                                                target_ctx,
                                                workload.value,
                                                concurrency,
                                                run_idx,
                                                worker_id,
                                            )
                                            # Lead with a per-request hash so byte 0 diverges
                                            # immediately across concurrent workers and runs.
                                            req_hex = f"{w_seed:016x}"
                                            salt = (
                                                f"{req_hex}-{run_uid}-c{target_ctx}"
                                                f"-{workload.value}-x{concurrency}"
                                                f"-r{run_idx}-w{worker_id}"
                                            )
                                            prompt = build_prompt(
                                                workload=workload,
                                                block_count=block_count,
                                                salt=salt,
                                                seed=w_seed,
                                                endpoint=config.endpoint,
                                            )
                                        else:
                                            prompt = build_prompt(
                                                workload=workload,
                                                block_count=block_count,
                                                salt=shared_prefix_salt,
                                                seed=shared_prefix_seed,
                                                endpoint=config.endpoint,
                                                follow_up_salt=(
                                                    f"turn-x{concurrency}-r{run_idx}-w{worker_id}"
                                                ),
                                                prime_assistant_content=prime_asst_content,
                                                prime_assistant_reasoning=prime_asst_reasoning,
                                            )
                                        prompts.append(prompt)

                                    streams = list(
                                        await asyncio.gather(
                                            *[
                                                client.stream_request(
                                                    worker_id=worker_id,
                                                    model=model,
                                                    prompt=prompts[worker_id],
                                                    max_tokens=config.max_tokens,
                                                    estimated_prompt_tokens=est_tokens,
                                                )
                                                for worker_id in range(concurrency)
                                            ]
                                        )
                                    )
                                    batch_summary = summarize_batch(run_idx, concurrency, streams)
                                    batch_runs.append(batch_summary)

                                    if batch_summary.ok_count == 0 and config.auto_skip_context:
                                        kinds = {s.error_kind for s in streams}
                                        if (
                                            ErrorKind.CONTEXT_LIMIT in kinds
                                            and concurrency == min_concurrency
                                        ):
                                            context_limit_hit.add(target_ctx)
                                            break
                                        if (
                                            ErrorKind.CAPACITY_OR_OOM in kinds
                                            or ErrorKind.TIMEOUT in kinds
                                        ):
                                            capacity_threshold = concurrency
                                            break
                            except (KeyboardInterrupt, asyncio.CancelledError):
                                interrupted = True
                                if batch_runs:
                                    cells.append(
                                        summarize_cell(
                                            cache_mode=c_mode,
                                            workload=workload.value,
                                            target_context=target_ctx,
                                            concurrency=concurrency,
                                            runs=batch_runs,
                                        )
                                    )
                                raise

                            if batch_runs:
                                cell = summarize_cell(
                                    cache_mode=c_mode,
                                    workload=workload.value,
                                    target_context=target_ctx,
                                    concurrency=concurrency,
                                    runs=batch_runs,
                                )
                                cells.append(cell)
                                if on_cell:
                                    on_cell(cell, completed_cells, total_cells)
        except (KeyboardInterrupt, asyncio.CancelledError):
            interrupted = True
            emit("Benchmark interrupted; finalizing partial report...")

    return BenchmarkReport(
        version=__version__,
        timestamp_utc=timestamp_utc,
        label=config.label,
        base_url=reported_url,
        model=server_info.selected_model if server_info else (config.model or "unknown"),
        endpoint=config.endpoint.value,
        server_max_model_len=server_info.max_model_len if server_info else None,
        config=_safe_config_snapshot(config),
        calibrations=calibrations,
        cells=cells,
        interrupted=interrupted,
        elapsed_s=time.perf_counter() - started,
    )
