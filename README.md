# gpu-gate

Single-lane HTTP priority gatekeeper for Apple Silicon and local OpenAI-compatible LLM servers (`http://127.0.0.1:8010` in front of an inference engine on `:8000`).

Zero npm dependencies. Built on Node.js 20+ stdlib.

## Why this exists

Local inference engines on unified memory (Apple Silicon MLX, `llama.cpp`, vLLM) stall or thrash swap when an overnight cron script, a batch document pipeline, and an interactive chat hit `/v1/chat/completions` concurrently. Meanwhile, local reasoning models silently emit empty `content` if `max_tokens` is left too small for their hidden thinking tokens.

`gpu-gate` sits in front of your local LLM server and enforces strict single-lane scheduling with three priority bands:

```mermaid
flowchart LR
  P0["P0 Interactive / Realtime<br/>(X-GPU-Priority: 0 or /p0/v1)"] --> Q["Strict Priority Queue<br/>(Concurrency = 1)"]
  P1["P1 Batch / Enrichment<br/>(X-GPU-Priority: 1 or /p1/v1)"] --> Q
  P2["P2 Idle Scouts / Overnight<br/>(X-GPU-Priority: 2 or /p2/v1)"] --> YIELD{"X-GPU-Idle-Only: 1<br/>& GPU Busy?"}
  YIELD -- Yes --> R429["429 Yield (Retry-After: 5)"]
  YIELD -- No --> Q
  Q --> UP["Local LLM Upstream (:8000)"]
  META["GET /v1/models*"] -. fast-path .-> UP
```

## Key features

- **Strict single-lane isolation:** `P0` interactive calls always cut ahead of queued `P1` and `P2` jobs, with an optional burst grace window (`GPU_GATE_P0_GRACE_MS=100`) so rapid follow-up turns are not starved by background queues.
- **Metadata fast-path:** `GET /v1/models` bypasses the inference lock so health probes never hang behind an active generation.
- **URL prefix lane routing:** Headerless OpenAI SDKs can target `/p0/v1`, `/p1/v1`, `/p2/v1`, or `/p2-idle/v1` without custom request headers.
- **Reasoning `max_tokens` floor:** Automatically raises low `max_tokens` / `max_completion_tokens` up to `GPU_GATE_MIN_MAX_TOKENS` (default `2048`) on `/v1/chat/completions` so reasoning models do not return empty answers (opt out with `X-GPU-Raw-Max-Tokens: 1`).
- **Clean disconnect handling:** Aborts upstream requests immediately if the HTTP client disconnects, drops cancelled jobs out of the queue, and records client disconnects separately (`499`) from upstream failures (`502`).
- **Live `/health` and `/metrics`:** Exposes queue depth by priority, 1h and 24h GPU busy percentages, per-priority p50/p95 latencies, and recent request telemetry.
- **Optional idle-filler (`extras/gpu_idle_filler.py`):** Companion stdlib Python runner that feeds small micro-batches whenever `/health` reports the GPU is completely idle and host CPU/swap pressure is low.

## Quickstart

```bash
git clone https://github.com/shinnjr/gpu-gate.git
cd gpu-gate
node ./bin/gpu-gate.mjs --port 8010 --upstream http://127.0.0.1:8000
```

Point any OpenAI SDK at `http://127.0.0.1:8010/v1` (or `/p0/v1` for interactive, `/p2-idle/v1` for idle-only scouts).

### Environment configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GPU_GATE_HOST` | `127.0.0.1` | Bind host |
| `GPU_GATE_PORT` | `8010` | Listen port |
| `GPU_GATE_UPSTREAM` | `http://127.0.0.1:8000` | Upstream OpenAI-compatible server |
| `GPU_GATE_MIN_MAX_TOKENS` | `2048` | Floor for chat completion token budget (`0` disables) |
| `GPU_GATE_MAX_QUEUE_DEPTH` | `64` | Max queued inference calls before returning `429` |
| `GPU_GATE_P0_GRACE_MS` | `100` | Grace window after a `P0` call completes |
| `GPU_GATE_P1_CONCURRENCY` | `1` | Parallel `P1` slots (`1` keeps strict single-lane) |

## Verification

Run the Node proxy test suite and Python companion tests:

```bash
npm test
python3 -m unittest discover -s tests -v
```

## License

All Rights Reserved (Source-Available, View-Only). See [LICENSE](LICENSE).
