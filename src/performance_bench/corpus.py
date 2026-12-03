"""Deterministic, realistic procedural corpus and prompt builders.

Generates varied, non-repetitive prose, code, and structured JSON contexts so
benchmarks avoid degenerate repetition patterns and can either bust KV prefix
caches (cold prefill) or intentionally reuse prefixes (cached-prefix mode).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from performance_bench.config import EndpointMode, WorkloadType

# Pools for procedural variation (zero external datasets, fast even at 200k+ tokens).
_DOMAINS = (
    "distributed storage",
    "query planning",
    "packet scheduling",
    "consensus replication",
    "memory compaction",
    "edge routing",
    "stream ingestion",
    "telemetry indexing",
    "artifact signing",
    "scheduler fairness",
    "cache invalidation",
    "checkpoint recovery",
)

_COMPONENTS = (
    "ingest-gateway",
    "ledger-coordinator",
    "shard-balancer",
    "index-compactor",
    "snapshot-archiver",
    "quota-enforcer",
    "routing-control-plane",
    "batch-dispatcher",
    "replica-verifier",
    "schema-registry",
    "wal-segmenter",
    "metrics-aggregator",
)

_REGIONS = ("us-east", "us-west", "eu-central", "eu-north", "ap-south", "ap-east")
_PROTOCOLS = ("gRPC", "HTTP/3", "QUIC", "RESP3", "AMQP", "NATS")
_STRATEGIES = (
    "adaptive backpressure",
    "epoch-based reclamation",
    "token-bucket pacing",
    "consistent hash rings",
    "log-structured merging",
    "hedged tail retries",
    "lease-based leadership",
    "tiered bloom filters",
    "work-stealing queues",
    "copy-on-write snapshots",
)
_FAILURE_MODES = (
    "tail latency amplification during compaction bursts",
    "stale metadata leases across asymmetric network partitions",
    "unbounded retry queues starving foreground control traffic",
    "head-of-line blocking under mixed payload sizes",
    "cache stampedes following synchronized TTL expiration",
    "write amplification caused by fragmented page flushes",
    "clock skew triggering premature leader step-down",
    "memory fragmentation under high connection churn",
)

_PY_TYPES = ("str", "int", "float", "bool", "dict[str, Any]", "list[str]", "bytes")
_HTTP_STATUSES = (200, 200, 200, 201, 204, 400, 404, 429, 500, 503)
_SEVERITIES = ("debug", "info", "info", "warn", "error")
_OPERATIONS = (
    "append_segment",
    "commit_batch",
    "compact_range",
    "verify_checksum",
    "acquire_lease",
    "flush_memtable",
    "route_query",
    "evict_bucket",
    "sync_snapshot",
    "rebalance_partition",
)


@dataclass(frozen=True, slots=True)
class BuiltPrompt:
    """Rendered prompt ready for either /v1/chat/completions or /v1/completions."""

    workload: WorkloadType
    messages: list[dict[str, str]]
    prompt_text: str
    char_count: int
    block_count: float
    salt: str


def _prose_block(index: int, rng: random.Random) -> str:
    domain = rng.choice(_DOMAINS)
    comp_a = rng.choice(_COMPONENTS)
    comp_b = rng.choice(_COMPONENTS)
    region = rng.choice(_REGIONS)
    proto = rng.choice(_PROTOCOLS)
    strategy = rng.choice(_STRATEGIES)
    failure = rng.choice(_FAILURE_MODES)
    p50 = round(rng.uniform(1.8, 18.5), 2)
    p99 = round(p50 * rng.uniform(3.2, 9.5), 2)
    throughput = rng.randint(4_200, 98_500)
    queue_cap = rng.choice((128, 256, 512, 1024, 2048, 4096))
    quarter = f"202{rng.randint(3, 6)}-Q{rng.randint(1, 4)}"
    ticket = f"ENG-{rng.randint(1000, 9999)}"
    sample_pct = round(rng.uniform(0.5, 12.5), 2)

    return (
        f"## Section {index + 1}: {domain.title()} Review ({ticket}, {quarter})\n"
        f"During the {quarter} capacity audit in {region}, the {comp_a} service handled "
        f"{throughput:,} operations/sec over {proto} while forwarding state digests to {comp_b}. "
        f"Baseline telemetry recorded median latency at {p50} ms and p99 latency at {p99} ms with "
        f"bounded worker queues capped at {queue_cap} in-flight items.\n"
        f"Operators observed {failure} whenever background maintenance overlapped peak traffic "
        f"windows. Introducing {strategy} reduced p99 variance by {rng.randint(14, 58)}% across "
        f"{rng.randint(6, 42)} canary nodes without altering wire compatibility. Remaining action "
        f"items track telemetry sampling at {sample_pct}%, stricter admission budgets between "
        f"{comp_a} and {comp_b}, and automated rollback thresholds tied to saturation ratios.\n\n"
    )


def _code_block(index: int, rng: random.Random) -> str:
    comp = rng.choice(_COMPONENTS).replace("-", "_")
    cls_name = f"{''.join(part.title() for part in comp.split('_'))}V{index + 1}"
    op = rng.choice(_OPERATIONS)
    proto = rng.choice(_PROTOCOLS).lower().replace("/", "_")
    field_a = f"limit_{rng.randint(10, 99)}"
    field_b = f"window_ms_{rng.randint(10, 99)}"
    field_c = f"tag_{rng.randint(10, 99)}"
    t_a = rng.choice(_PY_TYPES[:3])
    max_batch = rng.choice((32, 64, 128, 256, 512))
    retry_budget = rng.randint(2, 7)
    threshold = round(rng.uniform(0.65, 0.96), 3)

    return (
        f"# file: services/{comp}_{index + 1}.py\n"
        f"@dataclass(slots=True)\n"
        f"class {cls_name}Config:\n"
        f'    """Runtime parameters for {comp} shard worker #{index + 1}."""\n'
        f"    {field_a}: {t_a} = {rng.randint(16, 4096) if t_a != 'str' else repr(proto)}\n"
        f"    {field_b}: int = {rng.randint(50, 5000)}\n"
        f"    {field_c}: str = {f'{comp}-{rng.choice(_REGIONS)}'!r}\n"
        f"    max_batch: int = {max_batch}\n"
        f"    retry_budget: int = {retry_budget}\n\n"
        f"class {cls_name}Worker:\n"
        f"    def __init__(self, cfg: {cls_name}Config) -> None:\n"
        f"        self._cfg = cfg\n"
        f"        self._inflight: dict[str, float] = {{}}\n"
        f"        self._dropped: int = 0\n\n"
        f"    def {op}(self, batch_id: str, payload: list[dict[str, object]]) -> dict[str, int]:\n"
        f"        if len(payload) > self._cfg.max_batch:\n"
        f"            self._dropped += len(payload) - self._cfg.max_batch\n"
        f"            payload = payload[: self._cfg.max_batch]\n"
        f"        load = len(self._inflight) / max(1, self._cfg.max_batch)\n"
        f"        if load >= {threshold}:\n"
        f'            return {{"accepted": 0, "deferred": len(payload), '
        f'"dropped": self._dropped}}\n'
        f"        self._inflight[batch_id] = load\n"
        f'        return {{"accepted": len(payload), "deferred": 0, '
        f'"dropped": self._dropped}}\n\n'
    )


def _structured_block(index: int, rng: random.Random) -> str:
    records = []
    for sub in range(3):
        rec_id = f"evt-{index:05d}-{sub}-{rng.randrange(16**6):06x}"
        lat = round(rng.uniform(0.4, 240.0), 2)
        records.append(
            {
                "event_id": rec_id,
                "seq": index * 3 + sub + 1,
                "service": rng.choice(_COMPONENTS),
                "region": rng.choice(_REGIONS),
                "operation": rng.choice(_OPERATIONS),
                "protocol": rng.choice(_PROTOCOLS),
                "severity": rng.choice(_SEVERITIES),
                "http_status": rng.choice(_HTTP_STATUSES),
                "latency_ms": lat,
                "bytes_in": rng.randint(256, 65_536),
                "bytes_out": rng.randint(128, 32_768),
                "retries": rng.randint(0, 4),
                "flags": {
                    "canary": rng.random() < 0.2,
                    "hedged": rng.random() < 0.35,
                    "degraded": lat > 120.0,
                },
            }
        )
    return "\n".join(json.dumps(r, separators=(",", ":")) for r in records) + "\n"


def generate_block(workload: WorkloadType, index: int, rng: random.Random) -> str:
    """Generate a single realistic corpus block for the given workload type."""
    if workload is WorkloadType.PROSE:
        return _prose_block(index, rng)
    if workload is WorkloadType.CODE:
        return _code_block(index, rng)
    if workload is WorkloadType.STRUCTURED:
        return _structured_block(index, rng)
    raise ValueError(f"Unsupported workload type: {workload}")


def _system_prompt(workload: WorkloadType) -> str:
    if workload is WorkloadType.PROSE:
        return (
            "You are a principal distributed systems engineer writing clear, thorough "
            "technical analyses based on architecture review documents."
        )
    if workload is WorkloadType.CODE:
        return (
            "You are a senior Python systems engineer. Output clean, well-typed, "
            "production-grade Python code directly without filler."
        )
    if workload is WorkloadType.STRUCTURED:
        return (
            "You are a telemetry analysis engine. Respond with strictly valid JSON only, "
            "with no surrounding markdown fences or prose."
        )
    raise ValueError(f"Unsupported workload type: {workload}")


def _task_instruction(workload: WorkloadType, follow_up_salt: str | None) -> str:
    tag = f" (Task Ref: {follow_up_salt})" if follow_up_salt else ""
    if workload is WorkloadType.PROSE:
        return (
            f"\n\n---\nTask{tag}: Synthesize the key operational bottlenecks, latency drivers, "
            "and mitigation strategies across the review sections above into a comprehensive, "
            "multi-section engineering memorandum with concrete architectural recommendations, "
            "rollout phases, and observability criteria. Write in detailed prose paragraphs."
        )
    if workload is WorkloadType.CODE:
        return (
            f"\n\n---\nTask{tag}: Write a complete, self-contained Python module implementing "
            "a unified CoordinatorPipeline that orchestrates batching, adaptive backpressure, "
            "bounded retry budgets, circuit breaking, and structured metrics collection "
            "compatible with the worker patterns above. Include full type annotations, "
            "dataclasses, docstrings, and helper methods. Output Python code only."
        )
    if workload is WorkloadType.STRUCTURED:
        return (
            f"\n\n---\nTask{tag}: Produce a comprehensive JSON object with keys "
            '"report_id", "summary", "service_audits" (an array of detailed per-service '
            "objects with latency_profile, reliability_risks, retry_analysis, and "
            '"recommended_limits"), and "priority_actions" based on the event records above. '
            "Output strictly valid JSON only with rich detail across all observed services."
        )
    raise ValueError(f"Unsupported workload type: {workload}")


def build_prompt(
    *,
    workload: WorkloadType,
    block_count: float,
    salt: str,
    seed: int,
    endpoint: EndpointMode = EndpointMode.CHAT,
    follow_up_salt: str | None = None,
    prime_only: bool = False,
    prime_assistant_content: str | None = None,
    prime_assistant_reasoning: str | None = None,
) -> BuiltPrompt:
    """Build a deterministic prompt with fractional block precision.

    Args:
        workload: Workload profile (prose, code, structured).
        block_count: Number of corpus blocks (fractional part trims the final block at line
            boundaries for tight token calibration).
        salt: Prefix salt included at the start of the document. Vary per request for cold
            prefill; hold constant across requests for cached-prefix mode.
        seed: Deterministic RNG seed for corpus generation.
        endpoint: Chat completions vs legacy completions formatting.
        follow_up_salt: Optional suffix salt placed only in the final task instruction
            (used in cached-prefix mode so the suffix varies while the prefix hits KV cache).
        prime_only: When True, emit the priming turn (`[system, user(context)]`) whose
            exact prefix will be extended by subsequent `follow_up_salt` turns.
        prime_assistant_content: Assistant text returned by the prime turn (replayed in
            multi-turn cached-prefix follow-ups for strict prefix extension).
        prime_assistant_reasoning: Optional reasoning text returned by the prime turn.
    """
    if block_count <= 0:
        raise ValueError("block_count must be positive")

    rng = random.Random(seed)
    whole_blocks = int(block_count)
    frac = block_count - whole_blocks

    header = f"[Benchmark Context ID: {salt}]\n\n"
    parts: list[str] = [header]
    for i in range(whole_blocks):
        parts.append(generate_block(workload, i, rng))

    if frac > 0.01:
        tail = generate_block(workload, whole_blocks, rng)
        target_chars = max(1, int(len(tail) * frac))
        # Trim cleanly at a newline or space boundary so tokens stay realistic.
        cut = tail.rfind("\n", 0, target_chars)
        if cut < target_chars // 2:
            cut = tail.rfind(" ", 0, target_chars)
        if cut <= 0:
            cut = target_chars
        parts.append(tail[:cut].rstrip() + "\n")

    instruction = _task_instruction(workload, follow_up_salt)
    context_doc = "".join(parts).rstrip()
    base_sys = _system_prompt(workload)
    # In cold mode, prepend the unique salt to the system prompt too so even the
    # leading system tokens cannot hit a prefix cache across cold requests.
    is_cold = follow_up_salt is None and not prime_only
    sys_content = f"{salt} | {base_sys}" if is_cold else base_sys
    prime_user_content = f"{context_doc}\n\nAcknowledge briefly that you have reviewed the context."

    if endpoint is EndpointMode.CHAT:
        if prime_only:
            messages = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": prime_user_content},
            ]
            prompt_text = f"{sys_content}\n\n{prime_user_content}"
        elif follow_up_salt is not None:
            # Strict multi-turn extension of the priming turn so checkpoint-based and
            # radix/paged KV prefix caches hit ~99% of the shared document.
            asst_msg: dict[str, str] = {
                "role": "assistant",
                "content": (
                    prime_assistant_content
                    if prime_assistant_content is not None
                    else "Understood."
                ),
            }
            if prime_assistant_reasoning:
                asst_msg["reasoning_content"] = prime_assistant_reasoning
            messages = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": prime_user_content},
                asst_msg,
                {"role": "user", "content": instruction.lstrip()},
            ]
            prompt_text = (
                f"{sys_content}\n\n{prime_user_content}\n\n"
                f"{asst_msg['content']}\n\n{instruction.lstrip()}"
            )
        else:
            user_content = context_doc + instruction
            messages = [
                {"role": "system", "content": sys_content},
                {"role": "user", "content": user_content},
            ]
            prompt_text = f"{sys_content}\n\n{user_content}"
    else:
        if prime_only:
            prompt_text = f"System: {sys_content}\n\nUser:\n{prime_user_content}\n\nAssistant:\n"
        elif follow_up_salt is not None:
            reply = prime_assistant_content or "Understood."
            prompt_text = (
                f"System: {sys_content}\n\nUser:\n{prime_user_content}\n\n"
                f"Assistant:\n{reply}\n\nUser:\n{instruction.lstrip()}\n\nAssistant:\n"
            )
        else:
            user_content = context_doc + instruction
            prompt_text = f"System: {sys_content}\n\nUser:\n{user_content}\n\nAssistant:\n"
        messages = []

    return BuiltPrompt(
        workload=workload,
        messages=messages,
        prompt_text=prompt_text,
        char_count=len(prompt_text),
        block_count=block_count,
        salt=salt,
    )
