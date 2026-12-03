"""Unit tests for procedural corpus generation."""

from __future__ import annotations

import json
import random

import pytest

from performance_bench.config import EndpointMode, WorkloadType
from performance_bench.corpus import build_prompt, generate_block


@pytest.mark.parametrize("workload", list(WorkloadType))
def test_generate_block_is_deterministic_and_non_repetitive(workload: WorkloadType) -> None:
    b0_a = generate_block(workload, 0, random.Random(123))
    b0_b = generate_block(workload, 0, random.Random(123))
    assert b0_a == b0_b

    rng = random.Random(123)
    blocks = [generate_block(workload, i, rng) for i in range(10)]
    assert len(set(blocks)) == 10


def test_structured_block_emits_valid_jsonl() -> None:
    block = generate_block(WorkloadType.STRUCTURED, 3, random.Random(7))
    lines = [line for line in block.strip().splitlines() if line]
    assert len(lines) == 3
    for line in lines:
        parsed = json.loads(line)
        assert "event_id" in parsed
        assert "latency_ms" in parsed


def test_cold_vs_cached_prefix_prompt_structure() -> None:
    # Cold prompts with different salts differ at byte 0 of BOTH system and user content.
    p1 = build_prompt(
        workload=WorkloadType.PROSE,
        block_count=4.0,
        salt="cold-a",
        seed=1,
        endpoint=EndpointMode.CHAT,
    )
    p2 = build_prompt(
        workload=WorkloadType.PROSE,
        block_count=4.0,
        salt="cold-b",
        seed=2,
        endpoint=EndpointMode.CHAT,
    )
    assert p1.messages[0]["content"][:25] != p2.messages[0]["content"][:25]
    assert p1.messages[1]["content"][:30] != p2.messages[1]["content"][:30]

    # Prime turn produces the exact [system, user] prefix extended by cached-prefix follow-ups.
    prime = build_prompt(
        workload=WorkloadType.CODE,
        block_count=6.0,
        salt="shared-prefix",
        seed=99,
        endpoint=EndpointMode.CHAT,
        prime_only=True,
    )
    c1 = build_prompt(
        workload=WorkloadType.CODE,
        block_count=6.0,
        salt="shared-prefix",
        seed=99,
        endpoint=EndpointMode.CHAT,
        follow_up_salt="turn-1",
        prime_assistant_content="OK",
        prime_assistant_reasoning="reviewed",
    )
    c2 = build_prompt(
        workload=WorkloadType.CODE,
        block_count=6.0,
        salt="shared-prefix",
        seed=99,
        endpoint=EndpointMode.CHAT,
        follow_up_salt="turn-2",
        prime_assistant_content="OK",
        prime_assistant_reasoning="reviewed",
    )
    assert len(prime.messages) == 2
    assert len(c1.messages) == 4
    assert c1.messages[:2] == prime.messages
    assert c1.messages[:3] == c2.messages[:3]
    assert c1.messages[2]["reasoning_content"] == "reviewed"
    assert c1.messages[3] != c2.messages[3]


def test_fractional_block_trimming_and_completions_endpoint() -> None:
    small = build_prompt(
        workload=WorkloadType.PROSE,
        block_count=2.25,
        salt="s",
        seed=10,
        endpoint=EndpointMode.COMPLETIONS,
    )
    big = build_prompt(
        workload=WorkloadType.PROSE,
        block_count=2.85,
        salt="s",
        seed=10,
        endpoint=EndpointMode.COMPLETIONS,
    )
    assert small.messages == []
    assert small.prompt_text.endswith("Assistant:\n")
    assert small.char_count < big.char_count


def test_invalid_block_count_raises() -> None:
    with pytest.raises(ValueError, match="positive"):
        build_prompt(workload=WorkloadType.PROSE, block_count=0.0, salt="x", seed=1)
