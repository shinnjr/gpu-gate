#!/usr/bin/env node
import {
  DEFAULT_HOST,
  DEFAULT_MIN_MAX_TOKENS,
  DEFAULT_PORT,
  DEFAULT_UPSTREAM,
  createGpuGateServer,
} from "../src/gpu-gate.mjs";

const args = process.argv.slice(2);
if (args.includes("-h") || args.includes("--help")) {
  console.log(`gpu-gate 1.0.0 - Single-lane local LLM priority gatekeeper

Usage:
  gpu-gate [--host 127.0.0.1] [--port 8010] [--upstream http://127.0.0.1:8000]

Environment variables:
  GPU_GATE_HOST             Bind host (default: 127.0.0.1)
  GPU_GATE_PORT             Listen port (default: 8010)
  GPU_GATE_UPSTREAM         Upstream OpenAI-compatible server (default: http://127.0.0.1:8000)
  GPU_GATE_MIN_MAX_TOKENS   Minimum max_tokens floor for chat completions (default: 2048; 0 disables)
  GPU_GATE_MAX_QUEUE_DEPTH  Max queued requests before 429 (default: 64)
  GPU_GATE_P0_GRACE_MS      Burst grace window after a P0 request (default: 100)
  GPU_GATE_P1_CONCURRENCY   Allowed P1 concurrency slots (default: 1)
`);
  process.exit(0);
}

if (args.includes("-V") || args.includes("--version")) {
  console.log("1.0.0");
  process.exit(0);
}

function readArg(flag, fallback) {
  const idx = args.indexOf(flag);
  if (idx !== -1 && idx + 1 < args.length) return args[idx + 1];
  return fallback;
}

const host = readArg("--host", DEFAULT_HOST);
const port = Number(readArg("--port", DEFAULT_PORT));
const upstream = readArg("--upstream", DEFAULT_UPSTREAM);
const minMaxTokens = Number(readArg("--min-max-tokens", DEFAULT_MIN_MAX_TOKENS));

const srv = createGpuGateServer({ upstream, minMaxTokens });
srv.listen(port, host, () => {
  console.log(
    `[gpu-gate] Listening on http://${host}:${port} -> ${upstream} (single-lane, min_max_tokens=${minMaxTokens})`,
  );
});

const shutdown = () => {
  srv.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 2000).unref();
};
process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
