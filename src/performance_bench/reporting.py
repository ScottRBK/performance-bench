"""Terminal (Rich), JSON, and Markdown reporting for benchmark results."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from performance_bench.metrics import BenchmarkReport, CellStatus, CellSummary


def _fmt_ctx(tokens: int) -> str:
    if tokens >= 1_000 and tokens % 1_000 == 0:
        return f"{tokens // 1_000}k"
    return f"{tokens:,}"


def _fmt_num(val: float | None, decimals: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:,.{decimals}f}"


def _fmt_int(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{round(val):,}"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.0f}%"


def _fmt_ttfa(cell: CellSummary) -> str:
    if cell.ttfa_ms_median is None or cell.ttfa_answered <= 0:
        return "—"
    ms = _fmt_num(cell.ttfa_ms_median, 0)
    if cell.ok_streams > 0 and cell.ttfa_answered < cell.ok_streams:
        return f"{ms} ({cell.ttfa_answered}/{cell.ok_streams})"
    return ms


def format_cell_progress(cell: CellSummary, index: int, total: int) -> str:
    """Format a compact one-line progress update for a finished cell."""
    tag = (
        f"[{index}/{total}] {cell.cache_mode} | {cell.workload:10s} | "
        f"{_fmt_ctx(cell.target_context):>4s} | {cell.concurrency}x"
    )
    if cell.status is CellStatus.SKIPPED:
        return f"{tag} -> SKIP ({cell.note})"
    if cell.status is CellStatus.ERROR:
        return f"{tag} -> ERROR ({cell.note})"

    cache_part = ""
    if cell.cache_hit_ratio_median is not None and (
        cell.cache_mode == "cached-prefix" or cell.cache_hit_ratio_median >= 0.01
    ):
        cache_part = f" cache={_fmt_pct(cell.cache_hit_ratio_median)}"

    pf_part = (
        f"prefill={_fmt_num(cell.prefill_tps_aggregate, 1)} t/s | "
        if cell.prefill_tps_aggregate is not None
        else ""
    )

    return (
        f"{tag} -> {cell.status.value.upper()} | "
        f"prompt={_fmt_int(cell.prompt_tokens_median)}{cache_part} | "
        f"gen={_fmt_int(cell.completion_tokens_median)} | "
        f"TTFT={_fmt_num(cell.ttft_ms_median, 0)}ms | "
        f"{pf_part}"
        f"decode={_fmt_num(cell.decode_tps_per_user, 1)}/u "
        f"({_fmt_num(cell.decode_tps_aggregate, 1)} agg)"
    )


def render_console_report(report: BenchmarkReport, console: Console) -> None:
    """Render header panel, matrix table, and diagnostics to a Rich Console."""
    status_line = "INTERRUPTED (partial results)" if report.interrupted else "COMPLETED"
    max_ctx_str = f"{report.server_max_model_len:,}" if report.server_max_model_len else "unknown"
    header = (
        f"[bold]Model:[/bold] {report.display_title()}    "
        f"[bold]Endpoint:[/bold] {report.endpoint} ({report.base_url})\n"
        f"[bold]Advertised Max Context:[/bold] {max_ctx_str}    "
        f"[bold]Elapsed:[/bold] {report.elapsed_s:.1f}s    "
        f"[bold]Status:[/bold] {status_line}"
    )
    console.print(Panel(header, title="LLM Performance Benchmark", expand=False))

    show_mode = len({c.cache_mode for c in report.cells}) > 1 or any(
        c.cache_mode != "cold" for c in report.cells
    )
    show_cache = show_mode or any((c.cache_hit_ratio_median or 0.0) >= 0.02 for c in report.cells)
    wide = console.width >= 112

    table = Table(title="Benchmark Matrix", show_lines=False, pad_edge=False, padding=(0, 1))
    if show_mode:
        table.add_column("Mode", style="dim", no_wrap=True)
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Ctx", justify="right", no_wrap=True)
    if wide:
        table.add_column("Prompt", justify="right", no_wrap=True)
    table.add_column("C", justify="right", no_wrap=True)
    table.add_column("St", no_wrap=True)
    if show_cache:
        table.add_column("Cache", justify="right", no_wrap=True)
    table.add_column("TTFT", justify="right", no_wrap=True)
    if wide:
        table.add_column("PF/u", justify="right", no_wrap=True)
    table.add_column("PF Agg", justify="right", no_wrap=True)
    table.add_column("Dec/u", justify="right", no_wrap=True)
    table.add_column("Dec Agg", justify="right", no_wrap=True)
    if wide:
        table.add_column("TPOT", justify="right", no_wrap=True)

    for c in report.cells:
        status_style = {
            CellStatus.OK: "[green]ok[/green]",
            CellStatus.PARTIAL: "[yellow]part[/yellow]",
            CellStatus.SKIPPED: "[dim]skip[/dim]",
            CellStatus.ERROR: "[red]err[/red]",
        }[c.status]
        mode_short = "warm" if c.cache_mode == "cached-prefix" else c.cache_mode
        row: list[str] = []
        if show_mode:
            row.append(mode_short)
        row.extend([c.workload if wide else c.workload[:6], _fmt_ctx(c.target_context)])
        if wide:
            row.append(_fmt_int(c.prompt_tokens_median))
        row.extend([f"{c.concurrency}x", status_style])
        if show_cache:
            row.append(_fmt_pct(c.cache_hit_ratio_median))
        row.append(_fmt_num(c.ttft_ms_median, 0))
        if wide:
            row.append(_fmt_num(c.prefill_tps_per_user, 0))
        row.extend(
            [
                _fmt_num(c.prefill_tps_aggregate, 0),
                _fmt_num(c.decode_tps_per_user, 1),
                _fmt_num(c.decode_tps_aggregate, 1),
            ]
        )
        if wide:
            row.append(_fmt_num(c.tpot_ms_median, 1))
        table.add_row(*row)
    console.print(table)

    flagged = [c for c in report.cells if c.note]
    if flagged:
        console.print("\n[bold]Notes / Skips / Errors:[/bold]")
        for c in flagged:
            console.print(
                f"  - {c.cache_mode} | {c.workload} | {_fmt_ctx(c.target_context)} | "
                f"{c.concurrency}x [{c.status.value}]: {c.note}"
            )


def render_markdown_report(report: BenchmarkReport) -> str:
    """Render a clean GitHub-Flavored Markdown benchmark report."""
    max_ctx_str = f"{report.server_max_model_len:,}" if report.server_max_model_len else "unknown"
    usage_set = sorted({src for c in report.cells for src in c.usage_sources})
    usage_note = ", ".join(usage_set) if usage_set else "n/a"

    lines: list[str] = [
        f"# LLM Performance Benchmark: `{report.display_title()}`",
        "",
        f"- **Timestamp (UTC):** `{report.timestamp_utc}`",
        f"- **Endpoint:** `{report.endpoint}` (`{report.base_url}`)",
        f"- **Advertised Context Window:** `{max_ctx_str}`",
        f"- **Usage Telemetry Source:** `{usage_note}`",
        f"- **Max Output Tokens:** `{report.config.get('max_tokens')}` | "
        f"**Runs/Cell:** `{report.config.get('runs')}` | "
        f"**Reasoning Effort:** `{report.config.get('reasoning_effort') or 'default'}`",
        f"- **Elapsed:** `{report.elapsed_s:.1f}s`"
        + (" *(interrupted — partial results)*" if report.interrupted else ""),
        "",
        "## Full Results Matrix",
        "",
        (
            "| Mode | Type | Target | Prompt Tok | Conc | Status | Cache Hit | "
            "TTFT (ms) | TTFA (ms) | Prefill/u (t/s) | Prefill Agg (t/s) | "
            "Decode/u (t/s) | Decode Agg (t/s) | TPOT (ms) | E2E Agg (t/s) |"
        ),
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for c in report.cells:
        prompt_str = _fmt_int(c.prompt_tokens_median)
        if c.usage_sources == ["estimated"] and prompt_str != "—":
            prompt_str = f"~{prompt_str}"
        lines.append(
            f"| {c.cache_mode} | {c.workload} | {_fmt_ctx(c.target_context)} | "
            f"{prompt_str} | {c.concurrency}x | {c.status.value} | "
            f"{_fmt_pct(c.cache_hit_ratio_median)} | {_fmt_num(c.ttft_ms_median, 0)} | "
            f"{_fmt_ttfa(c)} | {_fmt_num(c.prefill_tps_per_user, 1)} | "
            f"{_fmt_num(c.prefill_tps_aggregate, 1)} | {_fmt_num(c.decode_tps_per_user, 1)} | "
            f"{_fmt_num(c.decode_tps_aggregate, 1)} | {_fmt_num(c.tpot_ms_median, 2)} | "
            f"{_fmt_num(c.e2e_tps_aggregate, 1)} |"
        )

    ok_cold = [c for c in report.cells if c.cache_mode == "cold" and c.status is CellStatus.OK]
    if ok_cold:
        by_ctx_conc: dict[tuple[int, int], list[CellSummary]] = defaultdict(list)
        for c in ok_cold:
            by_ctx_conc[(c.target_context, c.concurrency)].append(c)

        if len({c.workload for c in ok_cold}) > 1:
            lines.extend(
                [
                    "",
                    "## Median Across Workload Types (Cold Prefill)",
                    "",
                    (
                        "| Context | Conc | TTFT (ms) | Prefill/u (t/s) | Prefill Agg (t/s) | "
                        "Decode/u (t/s) | Decode Agg (t/s) |"
                    ),
                    "|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for (ctx, conc), group in sorted(by_ctx_conc.items()):
                ttft = _opt_median([g.ttft_ms_median for g in group])
                pf_u = _opt_median([g.prefill_tps_per_user for g in group])
                pf_a = _opt_median([g.prefill_tps_aggregate for g in group])
                dc_u = _opt_median([g.decode_tps_per_user for g in group])
                dc_a = _opt_median([g.decode_tps_aggregate for g in group])
                lines.append(
                    f"| {_fmt_ctx(ctx)} | {conc}x | {_fmt_num(ttft, 0)} | "
                    f"{_fmt_num(pf_u, 1)} | {_fmt_num(pf_a, 1)} | "
                    f"{_fmt_num(dc_u, 1)} | {_fmt_num(dc_a, 1)} |"
                )

    flagged = [c for c in report.cells if c.note]
    if flagged:
        lines.extend(["", "## Notes / Skips / Errors", ""])
        for c in flagged:
            lines.append(
                f"- `{c.cache_mode}` | `{c.workload}` | `{_fmt_ctx(c.target_context)}` | "
                f"`{c.concurrency}x` (**{c.status.value}**): {c.note}"
            )

    lines.append("")
    return "\n".join(lines)


def _opt_median(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return median(clean) if clean else None


def write_json_report(report: BenchmarkReport, path: Path) -> None:
    """Write machine-readable JSON report, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")


def write_markdown_report(report: BenchmarkReport, path: Path) -> None:
    """Write Markdown report, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown_report(report), encoding="utf-8")
