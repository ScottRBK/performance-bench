"""Prompt token calibration across arbitrary OpenAI-compatible servers.

Probes /v1/tokenize or /tokenize when available, falls back to a tiny
max_tokens=1 completion probe reading usage.prompt_tokens, and finally falls
back to workload-specific char/token heuristics if the server omits usage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from performance_bench.client import BenchmarkClient, root_url
from performance_bench.config import HEURISTIC_CHARS_PER_TOKEN, EndpointMode, WorkloadType
from performance_bench.corpus import BuiltPrompt, build_prompt


@dataclass(frozen=True, slots=True)
class WorkloadCalibration:
    """Linear model mapping corpus block count -> prompt tokens for one workload."""

    workload: WorkloadType
    method: str  # "tokenize_endpoint", "usage_probe", or "heuristic"
    overhead_tokens: float
    tokens_per_block: float
    tokenize_url: str | None = None
    tokenize_style: str | None = None  # "openai_chat", "openai_prompt", "llamacpp"

    def estimate_blocks(self, target_tokens: int) -> float:
        """Estimate block_count required to produce target_tokens prompt tokens."""
        usable = max(1.0, float(target_tokens) - self.overhead_tokens)
        return max(0.2, usable / max(1.0, self.tokens_per_block))

    def estimate_tokens(self, block_count: float) -> int:
        return max(1, round(self.overhead_tokens + block_count * self.tokens_per_block))

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration metadata without exposing endpoint URLs."""
        return {
            "workload": self.workload.value,
            "method": self.method,
            "overhead_tokens": round(self.overhead_tokens, 2),
            "tokens_per_block": round(self.tokens_per_block, 2),
            "tokenize_style": self.tokenize_style,
        }


def _parse_token_count(body: Any) -> int | None:
    if not isinstance(body, dict):
        return None
    count = body.get("count")
    if isinstance(count, int) and count > 0:
        return count
    for key in ("tokens", "token_ids", "input_ids"):
        seq = body.get(key)
        if isinstance(seq, list) and seq:
            return len(seq)
    return None


async def _call_tokenize(
    http: httpx.AsyncClient,
    url: str,
    style: str,
    model: str,
    prompt: BuiltPrompt,
    reasoning_effort: str | None,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> int | None:
    if style == "openai_chat":
        payload: dict[str, Any] = {"model": model, "messages": prompt.messages}
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = chat_template_kwargs
    elif style == "openai_prompt":
        payload = {"model": model, "prompt": prompt.prompt_text}
    elif style == "llamacpp":
        payload = {"content": prompt.prompt_text}
    else:
        return None

    try:
        resp = await http.post(url, json=payload, timeout=20.0)
        if resp.status_code != 200:
            return None
        return _parse_token_count(resp.json())
    except (httpx.HTTPError, ValueError):
        return None


class TokenCalibrator:
    """Calibrates corpus block counts to hit exact target prompt token budgets."""

    def __init__(
        self,
        client: BenchmarkClient,
        model: str,
        endpoint: EndpointMode,
        reasoning_effort: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        base_seed: int = 42,
    ) -> None:
        self._client = client
        self._model = model
        self._endpoint = endpoint
        self._reasoning_effort = reasoning_effort
        self._chat_template_kwargs = chat_template_kwargs
        self._base_seed = base_seed
        self._cache: dict[WorkloadType, WorkloadCalibration] = {}
        self._block_count_cache: dict[tuple[WorkloadType, int, str], tuple[float, int]] = {}
        self._detected_tokenize: tuple[str, str] | bool | None = False  # False = unprobed

    async def _detect_tokenize_endpoint(self, sample_prompt: BuiltPrompt) -> tuple[str, str] | None:
        if self._detected_tokenize is not False:
            return self._detected_tokenize  # type: ignore[return-value]

        base = self._client.base_url
        root = root_url(base)
        candidates: list[tuple[str, str]] = []
        if self._endpoint is EndpointMode.CHAT:
            candidates.append((f"{base}/tokenize", "openai_chat"))
            if root != base:
                # vLLM serves /tokenize at the server root and accepts messages.
                candidates.append((f"{root}/tokenize", "openai_chat"))
        candidates.append((f"{base}/tokenize", "openai_prompt"))
        if root != base:
            candidates.append((f"{root}/tokenize", "llamacpp"))
            candidates.append((f"{root}/tokenize", "openai_prompt"))
        else:
            candidates.append((f"{base}/tokenize", "llamacpp"))

        for url, style in candidates:
            count = await _call_tokenize(
                self._client.http,
                url,
                style,
                self._model,
                sample_prompt,
                self._reasoning_effort,
                self._chat_template_kwargs,
            )
            if count is not None and count > 0:
                self._detected_tokenize = (url, style)
                return self._detected_tokenize

        self._detected_tokenize = None
        return None

    async def calibrate(self, workload: WorkloadType) -> WorkloadCalibration:
        """Calibrate tokens_per_block and overhead_tokens for a workload type."""
        if workload in self._cache:
            return self._cache[workload]

        p_small = build_prompt(
            workload=workload,
            block_count=2.0,
            salt="cal-small",
            seed=self._base_seed + 101,
            endpoint=self._endpoint,
        )
        p_large = build_prompt(
            workload=workload,
            block_count=8.0,
            salt="cal-large",
            seed=self._base_seed + 101,
            endpoint=self._endpoint,
        )

        # Strategy 1: server tokenize endpoint
        tok_ep = await self._detect_tokenize_endpoint(p_small)
        if tok_ep is not None:
            url, style = tok_ep
            t_small = await _call_tokenize(
                self._client.http,
                url,
                style,
                self._model,
                p_small,
                self._reasoning_effort,
                self._chat_template_kwargs,
            )
            t_large = await _call_tokenize(
                self._client.http,
                url,
                style,
                self._model,
                p_large,
                self._reasoning_effort,
                self._chat_template_kwargs,
            )
            if t_small and t_large and t_large > t_small:
                slope = (t_large - t_small) / 6.0
                overhead = max(0.0, t_small - 2.0 * slope)
                cal = WorkloadCalibration(
                    workload=workload,
                    method="tokenize_endpoint",
                    overhead_tokens=overhead,
                    tokens_per_block=slope,
                    tokenize_url=url,
                    tokenize_style=style,
                )
                self._cache[workload] = cal
                return cal

        # Strategy 2: tiny max_tokens=1 usage probe
        u_small = await self._client.probe_usage_prompt_tokens(self._model, p_small)
        u_large = await self._client.probe_usage_prompt_tokens(self._model, p_large)
        if u_small and u_large and u_large > u_small:
            slope = (u_large - u_small) / 6.0
            overhead = max(0.0, u_small - 2.0 * slope)
            cal = WorkloadCalibration(
                workload=workload,
                method="usage_probe",
                overhead_tokens=overhead,
                tokens_per_block=slope,
            )
            self._cache[workload] = cal
            return cal

        # Strategy 3: char-per-token heuristic fallback
        cpt = HEURISTIC_CHARS_PER_TOKEN[workload]
        est_small = p_small.char_count / cpt
        est_large = p_large.char_count / cpt
        slope = max(50.0, (est_large - est_small) / 6.0)
        overhead = max(0.0, est_small - 2.0 * slope)
        cal = WorkloadCalibration(
            workload=workload,
            method="heuristic",
            overhead_tokens=overhead,
            tokens_per_block=slope,
        )
        self._cache[workload] = cal
        return cal

    def _make_probe_prompt(
        self,
        workload: WorkloadType,
        block_count: float,
        cache_mode: str,
    ) -> BuiltPrompt:
        follow_up = "cal-turn-0" if cache_mode == "cached-prefix" else None
        return build_prompt(
            workload=workload,
            block_count=block_count,
            salt="cal-target-probe",
            seed=self._base_seed + 202,
            endpoint=self._endpoint,
            follow_up_salt=follow_up,
        )

    async def resolve_block_count(
        self,
        *,
        workload: WorkloadType,
        target_tokens: int,
        cache_mode: str = "cold",
        refine: bool = True,
    ) -> tuple[float, int]:
        """Resolve and cache (block_count, estimated_tokens) for (workload, target, mode)."""
        key = (workload, target_tokens, cache_mode)
        if key in self._block_count_cache:
            return self._block_count_cache[key]

        cal = await self.calibrate(workload)
        blocks = cal.estimate_blocks(target_tokens)
        est_tokens = cal.estimate_tokens(blocks)

        if refine and cal.tokenize_url and cal.tokenize_style:
            probe_prompt = self._make_probe_prompt(workload, blocks, cache_mode)
            actual = await _call_tokenize(
                self._client.http,
                cal.tokenize_url,
                cal.tokenize_style,
                self._model,
                probe_prompt,
                self._reasoning_effort,
                self._chat_template_kwargs,
            )
            if actual and actual > 0:
                est_tokens = actual
                rel_err = abs(actual - target_tokens) / max(1, target_tokens)
                if rel_err > 0.02:
                    effective_body = max(1.0, actual - cal.overhead_tokens)
                    desired_body = max(1.0, target_tokens - cal.overhead_tokens)
                    blocks = max(0.2, blocks * (desired_body / effective_body))
                    refined_prompt = self._make_probe_prompt(workload, blocks, cache_mode)
                    refined = await _call_tokenize(
                        self._client.http,
                        cal.tokenize_url,
                        cal.tokenize_style,
                        self._model,
                        refined_prompt,
                        self._reasoning_effort,
                        self._chat_template_kwargs,
                    )
                    if refined and refined > 0:
                        est_tokens = refined

        self._block_count_cache[key] = (blocks, est_tokens)
        return blocks, est_tokens

    def all_calibrations(self) -> dict[str, dict[str, Any]]:
        return {w.value: cal.to_dict() for w, cal in self._cache.items()}
