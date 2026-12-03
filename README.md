# performance-bench

A lightweight, server-agnostic performance benchmark for OpenAI-compatible LLM
endpoints (`llama.cpp`, `vLLM`, `SGLang`, `Ollama`, hosted OpenAI-compatible
gateways, and custom local servers).

Measures **prefill speed**, **decode speed**, **TTFT / TTFA**, **TPOT
(inter-token latency)**, and **concurrent throughput** across:

- **Context lengths:** `5k`, `20k`, `50k`, `120k`, `200k` tokens (configurable)
- **Workload types:** `prose`, `code`, `structured` JSON (plus optional
  `cached-prefix` multi-turn mode)
- **Concurrency levels:** `1x`, `2x`, `3x`, `4x` (full cross-product by default,
  configurable)

## Features

- **Direct provider benchmarking:** Speaks raw OpenAI `/v1/chat/completions`
  (streaming with `stream_options.include_usage`) or optional `/v1/completions`
  — no agent harness overhead.
- **Exact prompt sizing:** Automatically calibrates corpus length via
  `/v1/tokenize` or `/tokenize` when exposed, falls back to a tiny
  `max_tokens=1` usage probe, and finally falls back to a char-per-token
  heuristic.
- **Cold prefill vs. cached-prefix measurement:**
  - `cold` (default): Places a unique salt at the start of both the system and
    user prompts with a per-worker procedural seed for `≈0%` KV prefix reuse.
  - `cached-prefix`: Primes a shared context turn and extends it as a multi-turn
    conversation across concurrent workers with varied trailing task references,
    reporting `cached_tokens`, cache hit ratio, warm TTFT, and concurrent decode
    (suppressing prefill tok/s so cached tokens are not credited as prefill).
- **Reasoning-model aware:** Captures streamed `reasoning_content` / `reasoning`
  deltas alongside visible `content`, reporting both **TTFT** (first token) and
  **TTFA** (first visible answer token), plus `--reasoning-effort` and arbitrary
  `--extra-body` JSON parameters.
- **Graceful server limit handling:** Auto-skips contexts exceeding runtime
  `max_model_len` (from `/v1/models` or `llama.cpp` `/props`), detects
  mid-stream SSE errors and truncated streams, and classifies context/OOM/timeout
  failures per cell without aborting the sweep.
- **Safe, shareable reports:** Live terminal summary tables, machine-readable
  JSON (`--output-json`), and Markdown tables (`--output-md`). URL credentials
  and all custom header values are redacted automatically; pass
  `--redact-endpoint` and `--label` for public sharing. Partial results are
  saved on `Ctrl+C` (`SIGINT`) or `SIGTERM`.

## Installation

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Quick Start

Run the default full matrix (`5k, 20k, 50k, 120k, 200k` × `prose, code,
structured` × `1x, 2x, 3x, 4x`) against any OpenAI-compatible server:

```bash
uv run llm-perf-bench \
  --base-url http://localhost:8000/v1 \
  --model my-model \
  --output-json results/run.json \
  --output-md results/run.md
```

Quick smoke sweep across contexts at 1x and 4x concurrency:

```bash
uv run llm-perf-bench \
  --base-url http://localhost:8000/v1 \
  --contexts 5k,20k,50k \
  --concurrency 1,4 \
  --types prose,code,structured \
  --max-tokens 256
```

Measure cached-prefix (warm KV) multi-turn performance alongside cold prefill:

```bash
uv run llm-perf-bench \
  --base-url http://localhost:8000/v1 \
  --cache-mode both \
  --contexts 20k,50k \
  --concurrency 1,2,4
```

Pass reasoning effort, `chat_template_kwargs`, or fixed-length decode options
(for servers supporting `ignore_eos`):

```bash
uv run llm-perf-bench \
  --base-url http://localhost:8000/v1 \
  --reasoning-effort low \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": true}, "ignore_eos": true}'
```

Target legacy `/v1/completions` instead of `/v1/chat/completions`:

```bash
uv run llm-perf-bench \
  --base-url http://localhost:8080/v1 \
  --endpoint completions \
  --contexts 5k,20k
```

## Metrics Definitions

| Metric | Definition |
|---|---|
| **TTFT (ms)** | Wall-clock time from request send to first streamed token delta (reasoning or content). |
| **TTFA (ms)** | Wall-clock time from request send to first visible answer (`content`) delta; displays `(answered/ok)` when only a subset of streams emitted visible content. |
| **Prefill (tok/s)** | Effective cold client-side prompt throughput (includes transport and first-token latency): per-user `prompt_tokens / ttft_s`; aggregate `sum(prompt_tokens) / (max(t_first_token) - min(t_start))`. Suppressed (`—`) in `cached-prefix` mode. |
| **Decode (tok/s)** | Per-user `(completion_tokens - 1) / (t_last_token - t_first_token)`; aggregate `sum(completion_tokens - 1) / (max(t_last_token) - min(t_first_token))` across eligible streams. |
| **TPOT (ms/tok)** | Inter-token latency `(t_last_token - t_first_token) * 1000 / (completion_tokens - 1)`. |
| **E2E (tok/s)** | Delivered batch output throughput `sum(completion_tokens) / batch_wall_s`, where `batch_wall_s` spans all streams in the batch (including failed or timed-out peers). |

Aggregate prefill and decode rates are wall-clock window rates rather than pure
single-phase rates: in cold concurrent bursts at long contexts, early streams
can overlap decoding while peers are still prefilling; in `cached-prefix` mode,
inspect per-stream timestamps in JSON to separate parallel batching from queued
serialization.

## Development

```bash
uv sync --all-groups
uv run ruff format --check .
uv run ruff check .
uv run pytest
```

## License

MIT
