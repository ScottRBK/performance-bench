"""Configuration models and defaults for performance-bench."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class WorkloadType(StrEnum):
    """Workload prompt/output profile."""

    PROSE = "prose"
    CODE = "code"
    STRUCTURED = "structured"


class EndpointMode(StrEnum):
    """OpenAI-compatible inference endpoint type."""

    CHAT = "chat"
    COMPLETIONS = "completions"


class CacheMode(StrEnum):
    """KV prefix cache benchmark mode."""

    COLD = "cold"
    CACHED_PREFIX = "cached-prefix"
    BOTH = "both"


DEFAULT_CONTEXTS: tuple[int, ...] = (5_000, 20_000, 50_000, 120_000, 200_000)
DEFAULT_CONCURRENCIES: tuple[int, ...] = (1, 2, 3, 4)
DEFAULT_WORKLOADS: tuple[WorkloadType, ...] = (
    WorkloadType.PROSE,
    WorkloadType.CODE,
    WorkloadType.STRUCTURED,
)
HEURISTIC_CHARS_PER_TOKEN: dict[WorkloadType, float] = {
    WorkloadType.PROSE: 3.8,
    WorkloadType.CODE: 3.2,
    WorkloadType.STRUCTURED: 3.0,
}
RESERVED_EXTRA_BODY_KEYS: frozenset[str] = frozenset(
    {"model", "messages", "prompt", "stream", "stream_options", "max_tokens", "n"}
)


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Immutable configuration for a benchmark run."""

    base_url: str
    model: str | None = None
    label: str | None = None
    api_key: str = "no-key"
    endpoint: EndpointMode = EndpointMode.CHAT
    contexts: tuple[int, ...] = DEFAULT_CONTEXTS
    concurrencies: tuple[int, ...] = DEFAULT_CONCURRENCIES
    workloads: tuple[WorkloadType, ...] = DEFAULT_WORKLOADS
    cache_mode: CacheMode = CacheMode.COLD
    max_tokens: int = 512
    runs: int = 1
    warmup: int = 1
    timeout_s: float = 600.0
    temperature: float | None = None
    top_p: float | None = None
    seed: int = 42
    reasoning_effort: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    auto_skip_context: bool = True
    redact_endpoint: bool = False
    output_json: Path | None = None
    output_md: Path | None = None
    quiet: bool = False

    def normalized_base_url(self) -> str:
        """Return base_url without trailing slashes."""
        return self.base_url.rstrip("/")

    def validate(self) -> None:
        """Validate configuration invariants, raising ValueError on bad input."""
        if not self.base_url or not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if not self.contexts:
            raise ValueError("contexts must be non-empty")
        if any(c <= 0 for c in self.contexts):
            raise ValueError("all context sizes must be positive integers")
        if not self.concurrencies:
            raise ValueError("concurrencies must be non-empty")
        if any(c <= 0 for c in self.concurrencies):
            raise ValueError("all concurrency levels must be positive integers")
        if not self.workloads:
            raise ValueError("workloads must be non-empty")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.runs <= 0:
            raise ValueError("runs must be positive")
        if self.warmup < 0:
            raise ValueError("warmup must be >= 0")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        reserved_hit = sorted(RESERVED_EXTRA_BODY_KEYS.intersection(self.extra_body))
        if reserved_hit:
            keys = ", ".join(reserved_hit)
            raise ValueError(f"extra_body cannot override reserved benchmark field(s): {keys}")
        if (
            self.output_json is not None
            and self.output_md is not None
            and self.output_json.resolve() == self.output_md.resolve()
        ):
            raise ValueError("--output-json and --output-md must point to distinct files")
