"""Local async mock OpenAI-compatible SSE server for end-to-end tests."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MockServerState:
    """Configurable behaviour and request capture for MockOpenAIServer."""

    model_id: str = "test-model"
    max_model_len: int | None = 131_072
    n_ctx_train: int | None = None
    props_n_ctx: int | None = None
    expose_models: bool = True
    expose_v1_tokenize: bool = True
    expose_root_tokenize: bool = False
    expose_root_chat_tokenize: bool = False
    reject_stream_options: bool = False
    emit_usage: bool = True
    emit_cached_tokens: bool = True
    separate_usage_chunk: bool = True
    emit_reasoning: bool = True
    emit_llamacpp_timings: bool = False
    multiline_sse: bool = False
    mid_stream_error_after: int | None = None
    truncate_after: int | None = None
    malformed_usage: bool = False
    enable_prefix_cache: bool = True
    prefill_delay_s: float = 0.012
    token_delay_s: float = 0.003
    num_tokens: int = 8
    fail_above_prompt_tokens: int | None = None
    max_concurrent_slots: int | None = None
    oom_at_concurrency: int | None = None
    force_http_status: int | None = None
    in_flight: int = 0
    seen_prompts: list[str] = field(default_factory=list)
    requests: list[dict[str, Any]] = field(default_factory=list)


class MockOpenAIServer:
    """Minimal HTTP/1.1 asyncio server speaking OpenAI SSE, /tokenize, and /props."""

    def __init__(self, state: MockServerState | None = None) -> None:
        self.state = state or MockServerState()
        self._server: asyncio.AbstractServer | None = None
        self.host = "127.0.0.1"
        self.port = 0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    @property
    def root_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    @staticmethod
    def _render_text(body: dict[str, Any]) -> str:
        if "messages" in body and isinstance(body["messages"], list):
            parts = []
            for m in body["messages"]:
                role = m.get("role", "")
                rc = m.get("reasoning_content") or ""
                content = m.get("content") or ""
                parts.append(f"<{role}>{rc}|{content}</{role}>")
            return "\n".join(parts)
        if "prompt" in body:
            return str(body["prompt"])
        if "content" in body:
            return str(body["content"])
        return ""

    @staticmethod
    def _longest_common_prefix_len(a: str, b: str) -> int:
        limit = min(len(a), len(b))
        idx = 0
        while idx < limit and a[idx] == b[idx]:
            idx += 1
        return idx

    def _compute_cached_tokens(self, rendered: str, prompt_tokens: int) -> int:
        if not self.state.enable_prefix_cache or not self.state.seen_prompts:
            return 0
        best_chars = max(
            self._longest_common_prefix_len(rendered, prev) for prev in self.state.seen_prompts
        )
        # Only count cached prefixes once they span at least 16 chars (4 mock tokens).
        if best_chars < 16:
            return 0
        return min(prompt_tokens, best_chars // 4)

    async def _send_json(
        self, writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]
    ) -> None:
        raw = json.dumps(payload).encode("utf-8")
        reason = {
            200: "OK",
            400: "Bad Request",
            401: "Unauthorized",
            404: "Not Found",
            422: "Unprocessable Entity",
            503: "Service Unavailable",
        }.get(status, "Error")
        header = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(header + raw)
        await writer.drain()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("ascii", errors="replace").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]

            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if not line or line == b"\r\n":
                    break
                if b":" in line:
                    k, v = line.decode("ascii", errors="replace").split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            raw_body = await reader.readexactly(content_len) if content_len > 0 else b""
            body: dict[str, Any] = json.loads(raw_body.decode("utf-8")) if raw_body else {}

            self.state.requests.append(
                {"method": method, "path": path, "headers": headers, "body": body}
            )

            if method == "GET" and path == "/v1/models":
                if not self.state.expose_models:
                    await self._send_json(writer, 404, {"error": {"message": "Not found"}})
                    return
                entry: dict[str, Any] = {"id": self.state.model_id, "object": "model"}
                if self.state.max_model_len is not None:
                    entry["max_model_len"] = self.state.max_model_len
                if self.state.n_ctx_train is not None:
                    entry["meta"] = {"n_ctx_train": self.state.n_ctx_train}
                await self._send_json(writer, 200, {"object": "list", "data": [entry]})
                return

            if method == "GET" and path == "/props":
                if self.state.props_n_ctx is None:
                    await self._send_json(writer, 404, {"error": {"message": "Not found"}})
                    return
                await self._send_json(
                    writer,
                    200,
                    {"default_generation_settings": {"n_ctx": self.state.props_n_ctx}},
                )
                return

            if method == "POST" and path == "/v1/tokenize":
                if not self.state.expose_v1_tokenize:
                    await self._send_json(writer, 404, {"error": {"message": "Not found"}})
                    return
                count = self._estimate_tokens(self._render_text(body))
                await self._send_json(writer, 200, {"count": count, "tokens": [1] * min(count, 8)})
                return

            if method == "POST" and path == "/tokenize":
                if "messages" in body and self.state.expose_root_chat_tokenize:
                    count = self._estimate_tokens(self._render_text(body))
                    await self._send_json(writer, 200, {"count": count})
                    return
                if "content" in body and self.state.expose_root_tokenize:
                    count = self._estimate_tokens(self._render_text(body))
                    await self._send_json(writer, 200, {"tokens": [1] * count})
                    return
                await self._send_json(writer, 404, {"error": {"message": "Not found"}})
                return

            if method == "POST" and path in ("/v1/chat/completions", "/v1/completions"):
                await self._handle_completion(writer, path, body)
                return

            await self._send_json(writer, 404, {"error": {"message": f"Unknown path {path}"}})
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def _write_sse(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        if self.state.multiline_sse:
            pretty = json.dumps(payload, indent=2)
            lines = "".join(f"data: {ln}\n" for ln in pretty.splitlines())
            writer.write(f"{lines}\n".encode())
        else:
            writer.write(f"data: {json.dumps(payload)}\n\n".encode())
        await writer.drain()

    async def _handle_completion(
        self, writer: asyncio.StreamWriter, path: str, body: dict[str, Any]
    ) -> None:
        st = self.state
        if st.force_http_status is not None:
            await self._send_json(
                writer,
                st.force_http_status,
                {"error": {"message": f"Forced error {st.force_http_status}"}},
            )
            return

        if st.reject_stream_options and "stream_options" in body:
            await self._send_json(
                writer,
                422,
                {"error": {"message": "Unknown field: stream_options is not supported"}},
            )
            return

        rendered = self._render_text(body)
        prompt_tokens = self._estimate_tokens(rendered)

        if st.fail_above_prompt_tokens is not None and prompt_tokens > st.fail_above_prompt_tokens:
            await self._send_json(
                writer,
                400,
                {
                    "error": {
                        "message": (
                            f"Input exceeds the maximum context length "
                            f"({prompt_tokens} > {st.fail_above_prompt_tokens})"
                        )
                    }
                },
            )
            return

        if st.oom_at_concurrency is not None and (st.in_flight + 1) >= st.oom_at_concurrency:
            await self._send_json(
                writer,
                503,
                {"error": {"message": "CUDA OOM: KV cache exhausted at high concurrency"}},
            )
            return

        if st.max_concurrent_slots is not None and st.in_flight >= st.max_concurrent_slots:
            await self._send_json(
                writer,
                503,
                {"error": {"message": "No available slot: server at capacity"}},
            )
            return

        st.in_flight += 1
        try:
            cached_tokens = self._compute_cached_tokens(rendered, prompt_tokens)
            st.seen_prompts.append(rendered)

            max_tokens = int(body.get("max_tokens") or st.num_tokens)
            gen_tokens = min(max_tokens, st.num_tokens)

            ratio = cached_tokens / max(1, prompt_tokens)
            await asyncio.sleep(st.prefill_delay_s * (0.2 if ratio > 0.5 else 1.0))

            if not body.get("stream", False):
                resp_payload: dict[str, Any] = {
                    "id": "cmpl-test",
                    "object": (
                        "chat.completion"
                        if path.endswith("/chat/completions")
                        else "text_completion"
                    ),
                    "model": st.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                        if path.endswith("/chat/completions")
                        else {"index": 0, "text": "ok", "finish_reason": "stop"}
                    ],
                }
                if st.emit_usage:
                    usage: dict[str, Any] = {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": gen_tokens,
                        "total_tokens": prompt_tokens + gen_tokens,
                    }
                    if st.emit_cached_tokens:
                        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
                    resp_payload["usage"] = usage
                await self._send_json(writer, 200, resp_payload)
                return

            header = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(header)
            await writer.drain()

            is_chat = path.endswith("/chat/completions")
            reasoning_count = min(2, gen_tokens // 2) if (is_chat and st.emit_reasoning) else 0
            for idx in range(gen_tokens):
                if st.mid_stream_error_after is not None and idx == st.mid_stream_error_after:
                    await self._write_sse(
                        writer,
                        {"error": {"message": "CUDA out of memory during decode"}},
                    )
                    writer.write(b"data: [DONE]\n\n")
                    await writer.drain()
                    return
                if st.truncate_after is not None and idx == st.truncate_after:
                    return

                if idx > 0:
                    await asyncio.sleep(st.token_delay_s)
                if is_chat:
                    if idx < reasoning_count:
                        delta: dict[str, Any] = {"reasoning_content": f"think{idx} "}
                    else:
                        delta = {"content": f"tok{idx} "}
                    chunk: dict[str, Any] = {
                        "id": "chatcmpl-test",
                        "object": "chat.completion.chunk",
                        "model": st.model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                else:
                    chunk = {
                        "id": "cmpl-test",
                        "object": "text_completion",
                        "model": st.model_id,
                        "choices": [{"index": 0, "text": f"tok{idx} ", "finish_reason": None}],
                    }
                await self._write_sse(writer, chunk)

            finish_chunk: dict[str, Any] = {
                "id": "chatcmpl-test",
                "model": st.model_id,
                "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"}
                    if is_chat
                    else {"index": 0, "text": "", "finish_reason": "stop"}
                ],
            }

            usage_obj: dict[str, Any] | None = None
            if st.malformed_usage:
                usage_obj = {"prompt_tokens": "unknown", "completion_tokens": "nan"}
            elif st.emit_usage:
                usage_obj = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": gen_tokens,
                    "total_tokens": prompt_tokens + gen_tokens,
                    "completion_tokens_details": {"reasoning_tokens": reasoning_count},
                }
                if st.emit_cached_tokens:
                    usage_obj["prompt_tokens_details"] = {"cached_tokens": cached_tokens}

            if st.separate_usage_chunk:
                await self._write_sse(writer, finish_chunk)
                tail: dict[str, Any] = {"id": "chatcmpl-test", "model": st.model_id, "choices": []}
                if usage_obj is not None:
                    tail["usage"] = usage_obj
                if st.emit_llamacpp_timings:
                    tail["timings"] = {
                        "cache_n": cached_tokens,
                        "prompt_n": prompt_tokens - cached_tokens,
                        "predicted_n": gen_tokens,
                    }
                if "usage" in tail or "timings" in tail:
                    await self._write_sse(writer, tail)
            else:
                if usage_obj is not None:
                    finish_chunk["usage"] = usage_obj
                if st.emit_llamacpp_timings:
                    finish_chunk["timings"] = {
                        "cache_n": cached_tokens,
                        "prompt_n": prompt_tokens - cached_tokens,
                        "predicted_n": gen_tokens,
                    }
                await self._write_sse(writer, finish_chunk)

            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        finally:
            st.in_flight -= 1
