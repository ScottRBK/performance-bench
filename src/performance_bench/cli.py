"""Command-line interface for performance-bench."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

from rich.console import Console

from performance_bench import __version__
from performance_bench.config import (
    DEFAULT_CONCURRENCIES,
    DEFAULT_CONTEXTS,
    DEFAULT_WORKLOADS,
    BenchmarkConfig,
    CacheMode,
    EndpointMode,
    WorkloadType,
)
from performance_bench.metrics import BenchmarkReport, CellStatus, CellSummary
from performance_bench.reporting import (
    format_cell_progress,
    render_console_report,
    write_json_report,
    write_markdown_report,
)
from performance_bench.runner import run_benchmark


def parse_context_list(raw: str) -> tuple[int, ...]:
    """Parse comma-separated token counts with optional k/K or m/M suffix."""
    values: list[int] = []
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if token.endswith("k"):
            count = round(float(token[:-1]) * 1000)
        elif token.endswith("m"):
            count = round(float(token[:-1]) * 1_000_000)
        else:
            count = int(token)
        if count <= 0:
            raise ValueError(f"Context size must be positive: {part!r}")
        values.append(count)
    if not values:
        raise ValueError("At least one context size must be specified")
    return tuple(dict.fromkeys(values))


def parse_concurrency_list(raw: str) -> tuple[int, ...]:
    """Parse comma-separated concurrency levels (supports '1,2,3,4' or '1x,2x,3x,4x')."""
    values: list[int] = []
    for part in raw.split(","):
        token = part.strip().lower().rstrip("x")
        if not token:
            continue
        count = int(token)
        if count <= 0:
            raise ValueError(f"Concurrency must be positive: {part!r}")
        values.append(count)
    if not values:
        raise ValueError("At least one concurrency level must be specified")
    return tuple(dict.fromkeys(values))


def parse_workload_list(raw: str) -> tuple[WorkloadType, ...]:
    """Parse comma-separated workload types (prose, code, structured)."""
    values: list[WorkloadType] = []
    valid = {w.value: w for w in WorkloadType}
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if token not in valid:
            choices = ", ".join(valid)
            raise ValueError(f"Unknown workload type {part!r}; choose from: {choices}")
        values.append(valid[token])
    if not values:
        raise ValueError("At least one workload type must be specified")
    return tuple(dict.fromkeys(values))


def parse_headers(raw_headers: list[str] | None) -> dict[str, str]:
    """Parse repeated 'Key: Value' CLI header flags."""
    headers: dict[str, str] = {}
    for item in raw_headers or []:
        if ":" not in item:
            raise ValueError(f"Header must be in 'Key: Value' format: {item!r}")
        key, value = item.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Header key cannot be empty: {item!r}")
        headers[key] = value.strip()
    return headers


def parse_extra_body(raw: str | None) -> dict[str, Any]:
    """Parse optional JSON object passed via --extra-body."""
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--extra-body must be a JSON object")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-perf-bench",
        description=(
            "Generic OpenAI-compatible LLM performance benchmark measuring prefill speed, "
            "decode speed, TTFT/TTFA, TPOT, and concurrent throughput across context lengths "
            "and workload types."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL"),
        help=(
            "OpenAI-compatible base URL (e.g. http://localhost:8000/v1). "
            "Defaults to OPENAI_BASE_URL env var."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model ID to benchmark. Auto-discovered from GET /models if omitted.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Optional display label for report titles (useful when model ID is a file path).",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "no-key"),
        help="API key (defaults to OPENAI_API_KEY env var or 'no-key').",
    )
    parser.add_argument(
        "--endpoint",
        choices=[m.value for m in EndpointMode],
        default=EndpointMode.CHAT.value,
        help="Target endpoint: 'chat' (/chat/completions) or 'completions' (/completions).",
    )
    parser.add_argument(
        "--contexts",
        default=",".join(f"{c // 1000}k" for c in DEFAULT_CONTEXTS),
        help="Comma-separated target prompt token counts (default: 5k,20k,50k,120k,200k).",
    )
    parser.add_argument(
        "--concurrency",
        default=",".join(str(c) for c in DEFAULT_CONCURRENCIES),
        help="Comma-separated concurrent stream counts (default: 1,2,3,4).",
    )
    parser.add_argument(
        "--types",
        default=",".join(w.value for w in DEFAULT_WORKLOADS),
        help="Comma-separated workload types: prose,code,structured (default: all).",
    )
    parser.add_argument(
        "--cache-mode",
        choices=[m.value for m in CacheMode],
        default=CacheMode.COLD.value,
        help="KV cache mode: 'cold' (cache-busted prefill), 'cached-prefix', or 'both'.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum generated tokens per request (default: 512).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Repeated runs per matrix cell; medians are reported (default: 1).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Short warmup requests before timed sweep (default: 1; 0 disables).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-request timeout in seconds (default: 600).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature (omitted by default to use server defaults).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Optional top_p sampling parameter.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for deterministic corpus generation (default: 42).",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help=(
            "Optional OpenAI-style reasoning_effort value "
            "(e.g. none, minimal, low, medium, high, xhigh, max)."
        ),
    )
    parser.add_argument(
        "--extra-body",
        default=None,
        help="Optional JSON object merged into every request payload (e.g. chat_template_kwargs).",
    )
    parser.add_argument(
        "--header",
        action="append",
        default=None,
        help="Additional HTTP header in 'Key: Value' format (repeatable).",
    )
    parser.add_argument(
        "--no-auto-skip",
        action="store_true",
        help="Do not auto-skip cells exceeding advertised max_model_len or after OOM/timeout.",
    )
    parser.add_argument(
        "--redact-endpoint",
        action="store_true",
        help="Replace base_url with '<redacted>' in terminal, JSON, and Markdown reports.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path to write full JSON benchmark report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Path to write Markdown summary report.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live per-cell progress lines (still prints final summary table).",
    )
    return parser


def parse_args_to_config(argv: list[str] | None = None) -> BenchmarkConfig:
    """Parse CLI arguments into a validated BenchmarkConfig."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.base_url:
        parser.error("--base-url is required (or set OPENAI_BASE_URL)")

    try:
        contexts = parse_context_list(args.contexts)
        concurrencies = parse_concurrency_list(args.concurrency)
        workloads = parse_workload_list(args.types)
        headers = parse_headers(args.header)
        extra_body = parse_extra_body(args.extra_body)
    except ValueError as exc:
        parser.error(str(exc))

    config = BenchmarkConfig(
        base_url=args.base_url,
        model=args.model,
        label=args.label,
        api_key=args.api_key,
        endpoint=EndpointMode(args.endpoint),
        contexts=contexts,
        concurrencies=concurrencies,
        workloads=workloads,
        cache_mode=CacheMode(args.cache_mode),
        max_tokens=args.max_tokens,
        runs=args.runs,
        warmup=args.warmup,
        timeout_s=args.timeout,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        reasoning_effort=args.reasoning_effort,
        extra_body=extra_body,
        headers=headers,
        auto_skip_context=not args.no_auto_skip,
        redact_endpoint=args.redact_endpoint,
        output_json=args.output_json,
        output_md=args.output_md,
        quiet=args.quiet,
    )
    try:
        config.validate()
    except ValueError as exc:
        parser.error(str(exc))
    return config


async def _run_with_signal_handling(
    config: BenchmarkConfig,
    console: Console,
) -> BenchmarkReport:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def on_status(msg: str) -> None:
        if not config.quiet:
            console.print(f"[dim]{msg}[/dim]")

    def on_cell(cell: CellSummary, idx: int, total: int) -> None:
        if not config.quiet:
            console.print(format_cell_progress(cell, idx, total))

    task = asyncio.create_task(
        run_benchmark(config, on_status=on_status, on_cell=on_cell, stop_event=stop_event)
    )

    def _handle_stop(sig_name: str) -> None:
        if not stop_event.is_set():
            stop_event.set()
            console.print(
                f"\n[yellow]{sig_name} received — stopping and saving partial results...[/yellow]"
            )
            task.cancel()
        else:
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError):
                    loop.remove_signal_handler(sig)
            raise KeyboardInterrupt

    for sig, name in ((signal.SIGINT, "Ctrl+C"), (signal.SIGTERM, "SIGTERM")):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _handle_stop, name)

    try:
        return await task
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.remove_signal_handler(sig)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    config = parse_args_to_config(argv)
    console = Console()

    try:
        report = asyncio.run(_run_with_signal_handling(config, console))
    except RuntimeError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1

    # Write configured artifacts before rendering console output so partial runs persist safely.
    if config.output_json:
        write_json_report(report, config.output_json)
    if config.output_md:
        write_markdown_report(report, config.output_md)

    console.print()
    render_console_report(report, console)

    if config.output_json:
        console.print(f"\n[dim]JSON report written to {config.output_json}[/dim]")
    if config.output_md:
        console.print(f"[dim]Markdown report written to {config.output_md}[/dim]")

    if report.interrupted:
        return 130

    attempted = [c for c in report.cells if c.status is not CellStatus.SKIPPED]
    succeeded = [c for c in attempted if c.status in (CellStatus.OK, CellStatus.PARTIAL)]
    if attempted and not succeeded:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
