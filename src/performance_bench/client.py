"""Async OpenAI-compatible HTTP client with SSE streaming and timing capture."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from performance_bench.config import (
    HEURISTIC_CHARS_PER_TOKEN,
    BenchmarkConfig,
    EndpointMode,
)
from performance_bench.corpus import BuiltPrompt
from performance_bench.metrics import ErrorKind, StreamResult

_REASONING_DELTA_FIELDS = ("reasoning_content", "reasoning", "reasoning_text")
_ERROR_FINISH_REASONS = frozenset({"error", "content_filter", "network_error"})
_VALID_TERMINAL_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "function_call", "end"})

_CONTEXT_LIMIT_RE = re.compile(
    r"\b("
    r"context length|maximum context|max_model_len|n_ctx|context window|"
    r"too many tokens|prompt is too long|input is too long|longer than the model|"
    r"exceeds (?:the )?(?:available )?context"
    r")\b",
    re.IGNORECASE,
)
_TRANSIENT_503_RE = re.compile(
    r"\b(loading model|model is loading|starting up|warming up)\b",
    re.IGNORECASE,
)
_CAPACITY_OOM_RE = re.compile(
    r"\b("
    r"out of memory|cuda oom|oom|kv[\s_]cache|insufficient memory|"
    r"no available slots?|no slots?|slot unavailable|max_inflight|"
    r"queue full|too many concurrent|at capacity|server busy|overloaded"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ServerInfo:
    """Metadata discovered from GET /models (and llama.cpp /props) when available."""

    models: tuple[str, ...]
    selected_model: str
    max_model_len: int | None


def sanitize_url(url: str) -> str:
    """Strip any embedded userinfo (user:pass@) from a URL before logging or reporting."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if not parts.username and not parts.password:
        return url
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def root_url(base_url: str) -> str:
    """Strip trailing /v1 from an OpenAI base URL to reach server root endpoints."""
    stripped = base_url.rstrip("/")
    if stripped.endswith("/v1"):
        return stripped[:-3]
    return stripped


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict recursively merging overrides onto base without mutating either."""
    merged = dict(base)
    for key, value in overrides.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def classify_error(http_status: int | None, message: str) -> ErrorKind:
    """Classify an error into context-limit, capacity/OOM, or generic HTTP error."""
    if http_status == 429:
        return ErrorKind.HTTP_ERROR

    if _CONTEXT_LIMIT_RE.search(message):
        return ErrorKind.CONTEXT_LIMIT

    if http_status == 413 and ("token" in message.lower() or "context" in message.lower()):
        return ErrorKind.CONTEXT_LIMIT

    if _TRANSIENT_503_RE.search(message):
        return ErrorKind.HTTP_ERROR

    if _CAPACITY_OOM_RE.search(message):
        return ErrorKind.CAPACITY_OR_OOM

    if http_status == 503:
        return ErrorKind.CAPACITY_OR_OOM

    return ErrorKind.HTTP_ERROR


def extract_error_message(body_text: str, status_code: int | None) -> str:
    """Extract a concise human-readable error message from an OpenAI-style error body."""
    prefix = f"HTTP {status_code}: " if status_code is not None else ""
    stripped = body_text.strip()
    if not stripped:
        return f"HTTP {status_code}" if status_code is not None else "Unknown error"
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                return f"{prefix}{err['message']}"
            if isinstance(err, str):
                return f"{prefix}{err}"
            if parsed.get("message"):
                return f"{prefix}{parsed['message']}"
    except json.JSONDecodeError:
        pass
    snippet = stripped[:240].replace("\n", " ")
    return f"{prefix}{snippet}"


def _safe_int(value: Any) -> int | None:
    """Safely coerce a numeric JSON value to int without raising on malformed strings."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _extract_usage(
    obj: dict[str, Any],
) -> tuple[int | None, int | None, int | None, int | None] | None:
    """Parse (prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens).

    Missing fields return None so unreported cache/reasoning telemetry is not confused with 0.
    """
    if not isinstance(obj, dict):
        return None

    prompt_tokens = _safe_int(obj.get("prompt_tokens"))
    completion_tokens = _safe_int(obj.get("completion_tokens"))

    cached_tokens: int | None = None
    prompt_details = obj.get("prompt_tokens_details")
    if isinstance(prompt_details, dict) and "cached_tokens" in prompt_details:
        cached_tokens = _safe_int(prompt_details.get("cached_tokens"))
    elif "prompt_cache_hit_tokens" in obj:
        cached_tokens = _safe_int(obj.get("prompt_cache_hit_tokens"))
    elif "cached_tokens" in obj:
        cached_tokens = _safe_int(obj.get("cached_tokens"))

    reasoning_tokens: int | None = None
    comp_details = obj.get("completion_tokens_details")
    if isinstance(comp_details, dict) and "reasoning_tokens" in comp_details:
        reasoning_tokens = _safe_int(comp_details.get("reasoning_tokens"))
    elif "reasoning_tokens" in obj:
        reasoning_tokens = _safe_int(obj.get("reasoning_tokens"))

    if (
        prompt_tokens is None
        and cached_tokens is None
        and completion_tokens is None
        and reasoning_tokens is None
    ):
        return None
    return prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens


def _extract_max_model_len(entry: dict[str, Any]) -> int | None:
    """Extract configured serving context window (never training-only n_ctx_train)."""
    for key in ("max_model_len", "context_length", "max_context_length"):
        val = _safe_int(entry.get(key))
        if val is not None and val > 0:
            return val
    return None


class BenchmarkClient:
    """Async streaming OpenAI-compatible client wrapping httpx.AsyncClient."""

    def __init__(self, config: BenchmarkConfig) -> None:
        self._config = config
        self._base_url = config.normalized_base_url()
        self.supports_stream_options = True
        max_conc = max(config.concurrencies)
        headers: dict[str, str] = {
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
        }
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        headers.update(config.headers)

        # follow_redirects=False prevents custom auth headers from leaking across origins.
        self._http = httpx.AsyncClient(
            headers=headers,
            limits=httpx.Limits(
                max_connections=max(64, max_conc * 4),
                max_keepalive_connections=max(32, max_conc * 2),
            ),
            timeout=httpx.Timeout(
                connect=15.0,
                read=config.timeout_s,
                write=60.0,
                pool=15.0,
            ),
            follow_redirects=False,
        )

    async def __aenter__(self) -> BenchmarkClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    @property
    def http(self) -> httpx.AsyncClient:
        return self._http

    @property
    def base_url(self) -> str:
        return self._base_url

    async def _probe_llamacpp_props_n_ctx(self) -> int | None:
        """Read runtime n_ctx from llama.cpp GET /props when /v1/models omits it."""
        props_url = f"{root_url(self._base_url)}/props"
        try:
            resp = await self._http.get(props_url, timeout=10.0)
            if resp.status_code != 200:
                return None
            body = resp.json()
            if isinstance(body, dict):
                dgs = body.get("default_generation_settings")
                if isinstance(dgs, dict):
                    n_ctx = _safe_int(dgs.get("n_ctx"))
                    if n_ctx is not None and n_ctx > 0:
                        return n_ctx
        except (httpx.HTTPError, ValueError):
            return None
        return None

    async def discover_server_info(self) -> ServerInfo:
        """Query GET /models (and /props fallback) for model ID and runtime context limit."""
        models: list[str] = []
        entries_by_id: dict[str, dict[str, Any]] = {}
        try:
            resp = await self._http.get(f"{self._base_url}/models", timeout=15.0)
            if resp.status_code == 200:
                body = resp.json()
                data = body.get("data") if isinstance(body, dict) else None
                if isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict) and isinstance(item.get("id"), str):
                            mid = item["id"]
                            models.append(mid)
                            entries_by_id[mid] = item
        except (httpx.HTTPError, ValueError):
            pass

        selected = self._config.model
        if not selected:
            if models:
                selected = models[0]
            else:
                raise RuntimeError(
                    "No --model specified and GET /models did not return any models. "
                    "Pass --model explicitly."
                )

        entry = entries_by_id.get(selected)
        max_len = _extract_max_model_len(entry) if entry else None
        if max_len is None:
            max_len = await self._probe_llamacpp_props_n_ctx()
        return ServerInfo(
            models=tuple(models),
            selected_model=selected,
            max_model_len=max_len,
        )

    def build_request_payload(
        self,
        *,
        model: str,
        prompt: BuiltPrompt,
        max_tokens: int,
        stream: bool,
        include_usage: bool = True,
    ) -> dict[str, Any]:
        """Construct the OpenAI request JSON payload for chat or legacy completions."""
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if self._config.endpoint is EndpointMode.CHAT:
            payload["messages"] = prompt.messages
        else:
            payload["prompt"] = prompt.prompt_text

        if stream and include_usage and self.supports_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if self._config.temperature is not None:
            payload["temperature"] = self._config.temperature
        if self._config.top_p is not None:
            payload["top_p"] = self._config.top_p
        if self._config.reasoning_effort is not None:
            payload["reasoning_effort"] = self._config.reasoning_effort

        if self._config.extra_body:
            payload = deep_merge(payload, self._config.extra_body)
        return payload

    def endpoint_url(self) -> str:
        if self._config.endpoint is EndpointMode.CHAT:
            return f"{self._base_url}/chat/completions"
        return f"{self._base_url}/completions"

    async def probe_usage_prompt_tokens(self, model: str, prompt: BuiltPrompt) -> int | None:
        """Send a minimal max_tokens=1 non-streaming probe to read exact prompt_tokens."""
        payload = self.build_request_payload(
            model=model,
            prompt=prompt,
            max_tokens=1,
            stream=False,
            include_usage=False,
        )
        try:
            resp = await self._http.post(
                self.endpoint_url(),
                json=payload,
                timeout=min(60.0, self._config.timeout_s),
            )
            if resp.status_code != 200:
                return None
            body = resp.json()
            usage = body.get("usage") if isinstance(body, dict) else None
            if isinstance(usage, dict):
                pt = _safe_int(usage.get("prompt_tokens"))
                return pt if pt is not None and pt > 0 else None
        except (httpx.HTTPError, ValueError):
            return None
        return None

    async def stream_request(
        self,
        *,
        worker_id: int,
        model: str,
        prompt: BuiltPrompt,
        max_tokens: int,
        estimated_prompt_tokens: int | None = None,
        capture_text: bool = False,
    ) -> StreamResult:
        """Execute a single streamed request and record precise wall-clock timing."""
        t_start = time.perf_counter()
        try:
            return await asyncio.wait_for(
                self._stream_once(
                    worker_id=worker_id,
                    model=model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    estimated_prompt_tokens=estimated_prompt_tokens,
                    allow_stream_options_retry=True,
                    capture_text=capture_text,
                    t_start=t_start,
                ),
                timeout=self._config.timeout_s,
            )
        except TimeoutError:
            now = time.perf_counter()
            return StreamResult(
                worker_id=worker_id,
                status="error",
                t_start=t_start,
                t_done=now,
                error_kind=ErrorKind.TIMEOUT,
                error_message=f"Request timed out after {self._config.timeout_s:.1f}s",
            )

    def _process_sse_event(
        self,
        data_str: str,
        now: float,
        result: StreamResult,
        capture_text: bool,
        captured_content: list[str],
        captured_reasoning: list[str],
    ) -> tuple[bool, bool]:
        """Process one assembled SSE event payload.

        Returns (stop_stream, saw_terminal_marker).
        """
        if data_str == "[DONE]":
            return True, True

        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            return False, False
        if not isinstance(chunk, dict):
            return False, False

        # Mid-stream SSE error envelope (e.g. vLLM/OpenRouter `data: {"error": ...}`).
        if "error" in chunk and chunk["error"] is not None:
            err_msg = extract_error_message(data_str, None)
            result.status = "error"
            result.error_kind = classify_error(None, err_msg)
            result.error_message = err_msg
            return True, True

        if isinstance(chunk.get("timings"), dict):
            result.server_timings = chunk["timings"]

        usage_dict = chunk.get("usage")
        choices = chunk.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None

        if usage_dict is None and isinstance(choice, dict):
            usage_dict = choice.get("usage")

        if isinstance(usage_dict, dict):
            parsed_usage = _extract_usage(usage_dict)
            if parsed_usage is not None:
                pt, ct_cached, comp_t, reas_t = parsed_usage
                if pt is not None and pt > 0:
                    result.prompt_tokens = pt
                if ct_cached is not None and ct_cached >= 0:
                    result.cached_tokens = ct_cached
                if comp_t is not None and comp_t > 0:
                    result.completion_tokens = comp_t
                if reas_t is not None and reas_t >= 0:
                    result.reasoning_tokens = reas_t

        if not isinstance(choice, dict):
            return False, False

        saw_terminal = False
        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str) and finish_reason:
            result.finish_reason = finish_reason
            if finish_reason in _ERROR_FINISH_REASONS:
                result.status = "error"
                result.error_kind = ErrorKind.HTTP_ERROR
                result.error_message = f"Stream ended with finish_reason={finish_reason}"
                return True, True
            if finish_reason in _VALID_TERMINAL_FINISH_REASONS:
                saw_terminal = True

        reasoning_delta = ""
        content_delta = ""
        has_tool_delta = False

        if self._config.endpoint is EndpointMode.CHAT:
            delta = choice.get("delta")
            if isinstance(delta, dict):
                for rf in _REASONING_DELTA_FIELDS:
                    val = delta.get(rf)
                    if isinstance(val, str) and val:
                        reasoning_delta = val
                        break
                c_val = delta.get("content")
                if isinstance(c_val, str) and c_val:
                    content_delta = c_val
                tc_val = delta.get("tool_calls")
                if isinstance(tc_val, list) and tc_val:
                    has_tool_delta = True
        else:
            t_val = choice.get("text")
            if isinstance(t_val, str) and t_val:
                content_delta = t_val

        if reasoning_delta or content_delta or has_tool_delta:
            if result.t_first_token is None:
                result.t_first_token = now
            if content_delta and result.t_first_answer is None:
                result.t_first_answer = now
            result.t_last_token = now
            result.sse_token_chunks += 1
            result.reasoning_chars += len(reasoning_delta)
            result.output_chars += len(content_delta)
            if capture_text:
                if reasoning_delta:
                    captured_reasoning.append(reasoning_delta)
                if content_delta:
                    captured_content.append(content_delta)

        return False, saw_terminal

    async def _stream_once(
        self,
        *,
        worker_id: int,
        model: str,
        prompt: BuiltPrompt,
        max_tokens: int,
        estimated_prompt_tokens: int | None,
        allow_stream_options_retry: bool,
        capture_text: bool,
        t_start: float,
    ) -> StreamResult:
        payload = self.build_request_payload(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            stream=True,
            include_usage=True,
        )
        sent_stream_options = "stream_options" in payload
        url = self.endpoint_url()
        result = StreamResult(worker_id=worker_id, status="ok", t_start=t_start)
        captured_content: list[str] = []
        captured_reasoning: list[str] = []

        try:
            async with self._http.stream("POST", url, json=payload) as resp:
                if resp.status_code != 200:
                    body_bytes = await resp.aread()
                    body_text = body_bytes.decode("utf-8", errors="replace")
                    err_msg = extract_error_message(body_text, resp.status_code)

                    # Check what THIS worker sent (avoid concurrent shared-flag race).
                    if (
                        allow_stream_options_retry
                        and sent_stream_options
                        and resp.status_code in (400, 422)
                        and (
                            "stream_options" in body_text.lower()
                            or "include_usage" in body_text.lower()
                        )
                    ):
                        self.supports_stream_options = False
                        return await self._stream_once(
                            worker_id=worker_id,
                            model=model,
                            prompt=prompt,
                            max_tokens=max_tokens,
                            estimated_prompt_tokens=estimated_prompt_tokens,
                            allow_stream_options_retry=False,
                            capture_text=capture_text,
                            t_start=time.perf_counter(),
                        )

                    result.status = "error"
                    result.t_done = time.perf_counter()
                    result.http_status = resp.status_code
                    result.error_kind = classify_error(resp.status_code, err_msg)
                    result.error_message = err_msg
                    return result

                # Assemble SSE events per spec: buffer `data:` lines until blank line.
                event_data_lines: list[str] = []
                event_ts: float | None = None
                stream_completed = False

                async for raw_line in resp.aiter_lines():
                    line = raw_line.rstrip("\r\n")
                    if not line:
                        if event_data_lines:
                            data_str = "\n".join(event_data_lines).strip()
                            ts = event_ts if event_ts is not None else time.perf_counter()
                            event_data_lines.clear()
                            event_ts = None
                            if data_str:
                                stop, terminal = self._process_sse_event(
                                    data_str,
                                    ts,
                                    result,
                                    capture_text,
                                    captured_content,
                                    captured_reasoning,
                                )
                                if terminal:
                                    stream_completed = True
                                if stop:
                                    break
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        if event_ts is None:
                            event_ts = time.perf_counter()
                        val = line[5:]
                        if val.startswith(" "):
                            val = val[1:]
                        event_data_lines.append(val)

                # Flush any final event not terminated by a trailing blank line.
                if event_data_lines and result.status == "ok":
                    data_str = "\n".join(event_data_lines).strip()
                    ts = event_ts if event_ts is not None else time.perf_counter()
                    if data_str:
                        _, terminal = self._process_sse_event(
                            data_str,
                            ts,
                            result,
                            capture_text,
                            captured_content,
                            captured_reasoning,
                        )
                        if terminal:
                            stream_completed = True

                result.t_done = time.perf_counter()
                if capture_text:
                    result.content_text = "".join(captured_content)
                    result.reasoning_text = "".join(captured_reasoning) or None

                if result.status != "ok":
                    return result

                # Fold llama.cpp native `timings` counters before falling back to heuristics.
                if isinstance(result.server_timings, dict):
                    t_cache = _safe_int(result.server_timings.get("cache_n"))
                    t_prompt = _safe_int(result.server_timings.get("prompt_n"))
                    t_pred = _safe_int(result.server_timings.get("predicted_n"))
                    if result.cached_tokens is None and t_cache is not None and t_cache >= 0:
                        result.cached_tokens = t_cache
                    if result.prompt_tokens == 0 and t_prompt is not None and t_prompt > 0:
                        result.prompt_tokens = t_prompt + (t_cache or 0)
                        result.usage_source = "server_timings"
                    if result.completion_tokens == 0 and t_pred is not None and t_pred > 0:
                        result.completion_tokens = t_pred
                        result.usage_source = "server_timings"

                if result.t_first_token is None and result.completion_tokens == 0:
                    result.status = "error"
                    result.error_kind = ErrorKind.EMPTY_RESPONSE
                    result.error_message = "Stream completed without emitting any tokens"
                    return result

                if not stream_completed:
                    result.status = "error"
                    result.error_kind = ErrorKind.CONNECTION_ERROR
                    result.error_message = "Stream closed before completion marker or finish_reason"
                    return result

                # Fallback token estimation if server omitted both usage and timings.
                if result.prompt_tokens == 0:
                    if estimated_prompt_tokens and estimated_prompt_tokens > 0:
                        result.prompt_tokens = estimated_prompt_tokens
                    else:
                        cpt = HEURISTIC_CHARS_PER_TOKEN[prompt.workload]
                        result.prompt_tokens = max(1, round(prompt.char_count / cpt))
                    result.usage_source = "estimated"

                if result.completion_tokens == 0 and (
                    result.sse_token_chunks > 0 or result.output_chars + result.reasoning_chars > 0
                ):
                    total_chars = result.output_chars + result.reasoning_chars
                    char_est = round(total_chars / 3.8) if total_chars > 0 else 0
                    result.completion_tokens = max(result.sse_token_chunks, char_est, 1)
                    result.usage_source = "estimated"

                return result

        except httpx.TimeoutException as exc:
            result.status = "error"
            result.t_done = time.perf_counter()
            result.error_kind = ErrorKind.TIMEOUT
            result.error_message = f"Timeout: {exc}"
            return result
        except httpx.HTTPError as exc:
            result.status = "error"
            result.t_done = time.perf_counter()
            result.error_kind = ErrorKind.CONNECTION_ERROR
            result.error_message = f"Connection error: {exc}"
            return result
