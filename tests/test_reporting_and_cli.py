"""Tests for CLI parsing, exit codes, and JSON/Markdown/Rich reporting."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
from pathlib import Path

import pytest
from rich.console import Console

from performance_bench.cli import (
    main,
    parse_args_to_config,
    parse_concurrency_list,
    parse_context_list,
    parse_extra_body,
    parse_headers,
    parse_workload_list,
)
from performance_bench.config import CacheMode, EndpointMode, WorkloadType
from performance_bench.metrics import BenchmarkReport, CellStatus, CellSummary
from performance_bench.reporting import (
    format_cell_progress,
    render_console_report,
    render_markdown_report,
)
from performance_bench.runner import run_benchmark
from tests.mock_server import MockOpenAIServer


def test_parsers_handle_shorthand_and_deduplicate() -> None:
    assert parse_context_list("5k, 20K, 50000, 5k") == (5000, 20000, 50000)
    assert parse_concurrency_list("1x, 2, 3x, 4x, 2") == (1, 2, 3, 4)
    assert parse_workload_list("prose, CODE, structured") == (
        WorkloadType.PROSE,
        WorkloadType.CODE,
        WorkloadType.STRUCTURED,
    )
    assert parse_headers(["X-Foo: bar", "X-Num: 1:2"]) == {"X-Foo": "bar", "X-Num": "1:2"}
    assert parse_extra_body('{"top_k": 20}') == {"top_k": 20}


def test_parsers_reject_invalid_values() -> None:
    with pytest.raises(ValueError, match="positive"):
        parse_context_list("0k")
    with pytest.raises(ValueError, match="positive"):
        parse_concurrency_list("-1")
    with pytest.raises(ValueError, match="Unknown workload"):
        parse_workload_list("invalid")
    with pytest.raises(ValueError, match="Key: Value"):
        parse_headers(["missing-colon"])
    with pytest.raises(ValueError, match="JSON object"):
        parse_extra_body("[1, 2, 3]")


def test_parse_args_rejects_reserved_extra_body_and_duplicate_outputs(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args_to_config(
            [
                "--base-url",
                "http://example.invalid:8000/v1",
                "--extra-body",
                '{"n": 2}',
            ]
        )
    same = str(tmp_path / "same.out")
    with pytest.raises(SystemExit):
        parse_args_to_config(
            [
                "--base-url",
                "http://example.invalid:8000/v1",
                "--output-json",
                same,
                "--output-md",
                same,
            ]
        )


def test_parse_args_to_config_defaults_and_overrides() -> None:
    cfg = parse_args_to_config(
        [
            "--base-url",
            "http://example.invalid:8000/v1",
            "--label",
            "My Model",
            "--redact-endpoint",
            "--endpoint",
            "completions",
            "--cache-mode",
            "both",
            "--reasoning-effort",
            "high",
            "--max-tokens",
            "256",
            "--runs",
            "3",
        ]
    )
    assert cfg.contexts == (5000, 20000, 50000, 120000, 200000)
    assert cfg.concurrencies == (1, 2, 3, 4)
    assert cfg.label == "My Model"
    assert cfg.redact_endpoint is True
    assert cfg.endpoint is EndpointMode.COMPLETIONS
    assert cfg.cache_mode is CacheMode.BOTH
    assert cfg.reasoning_effort == "high"
    assert cfg.max_tokens == 256
    assert cfg.runs == 3


async def test_reporting_renders_all_statuses_and_progress(mock_server: MockOpenAIServer) -> None:
    cfg = parse_args_to_config(
        [
            "--base-url",
            mock_server.base_url,
            "--contexts",
            "1k",
            "--concurrency",
            "1,2",
            "--types",
            "prose,code",
            "--max-tokens",
            "16",
            "--warmup",
            "0",
        ]
    )
    report = await run_benchmark(cfg)

    # Append synthetic skipped, error, and partial/estimated rows to verify full formatting.
    report.cells.extend(
        [
            CellSummary(
                cache_mode="cold",
                workload="prose",
                target_context=200_000,
                concurrency=1,
                status=CellStatus.SKIPPED,
                note="exceeds max_model_len",
            ),
            CellSummary(
                cache_mode="cold",
                workload="code",
                target_context=50_000,
                concurrency=4,
                status=CellStatus.PARTIAL,
                note="2/4 streams succeeded; first error: HTTP 503: no slot",
                ok_streams=2,
                total_streams=4,
                ttfa_answered=1,
                usage_sources=["estimated"],
                prompt_tokens_median=50_000.0,
                ttft_ms_median=1200.0,
                ttfa_ms_median=2246.0,
                decode_tps_per_user=80.0,
                decode_tps_aggregate=155.0,
            ),
            CellSummary(
                cache_mode="cold",
                workload="structured",
                target_context=120_000,
                concurrency=4,
                status=CellStatus.ERROR,
                note="HTTP 503: OOM",
            ),
        ]
    )

    progress_lines = [
        format_cell_progress(c, idx + 1, len(report.cells)) for idx, c in enumerate(report.cells)
    ]
    assert any("-> OK" in line for line in progress_lines)
    assert any("-> SKIP" in line for line in progress_lines)
    assert any("-> ERROR" in line for line in progress_lines)

    console = Console(record=True, width=160)
    render_console_report(report, console)
    text = console.export_text()
    assert "test-model" in text
    assert "exceeds max_model_len" in text
    assert "HTTP 503: OOM" in text

    md = render_markdown_report(report)
    assert "# LLM Performance Benchmark: `test-model`" in md
    assert "2,246 (1/2)" in md
    assert "~50,000" in md
    assert "## Notes / Skips / Errors" in md


def test_cli_main_exits_nonzero_against_closed_port() -> None:
    # Bind and immediately close a local ephemeral port to guarantee connection refused.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    rc = main(
        [
            "--base-url",
            f"http://127.0.0.1:{port}/v1",
            "--model",
            "dead-model",
            "--contexts",
            "1k",
            "--concurrency",
            "1",
            "--types",
            "prose",
            "--max-tokens",
            "8",
            "--warmup",
            "1",
            "--quiet",
        ]
    )
    assert rc == 1


def test_cli_main_writes_json_and_md_end_to_end(tmp_path: Path) -> None:
    srv = MockOpenAIServer()
    ready = threading.Event()
    stop_evt_holder: dict[str, object] = {}

    def _serve() -> None:
        async def _inner() -> None:
            await srv.start()
            evt = asyncio.Event()
            stop_evt_holder["loop"] = asyncio.get_running_loop()
            stop_evt_holder["evt"] = evt
            ready.set()
            await evt.wait()
            await srv.stop()

        asyncio.run(_inner())

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    try:
        out_json = tmp_path / "out.json"
        out_md = tmp_path / "out.md"
        rc = main(
            [
                "--base-url",
                srv.base_url,
                "--contexts",
                "1k",
                "--concurrency",
                "1",
                "--types",
                "prose",
                "--max-tokens",
                "16",
                "--warmup",
                "0",
                "--quiet",
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
            ]
        )
        assert rc == 0
        assert out_json.exists()
        assert out_md.exists()
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        assert parsed["model"] == "test-model"
        assert len(parsed["cells"]) == 1
        assert parsed["cells"][0]["status"] == "ok"
    finally:
        loop = stop_evt_holder["loop"]
        evt = stop_evt_holder["evt"]
        loop.call_soon_threadsafe(evt.set)  # type: ignore[attr-defined]
        thread.join(timeout=5.0)


def test_report_display_title_prefers_label() -> None:
    rep = BenchmarkReport(
        version="0.1.0",
        timestamp_utc="2026-01-01T00:00:00+00:00",
        label="Clean Label",
        base_url="<redacted>",
        model="/local/path/model.gguf",
        endpoint="chat",
        server_max_model_len=None,
        config={},
        calibrations={},
        cells=[],
    )
    assert rep.display_title() == "Clean Label"
