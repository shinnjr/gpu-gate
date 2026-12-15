/**
 * Single-Lane Local GPU Priority Gatekeeper (`http://127.0.0.1:8010` -> local LLM `http://127.0.0.1:8000`).
 *
 * Enforces strictly 1 active local inference request on unified-memory machines (Apple Silicon, etc.) at a time:
 *   - Priority 0 (`X-GPU-Priority: 0` or `/p0/v1/...`): Interactive UI, IDE assistants, and latency-sensitive calls.
 *   - Priority 1 (`X-GPU-Priority: 1` or `/p1/v1/...`): Deterministic batch, OCR, and enrichment workers.
 *   - Priority 2 (`X-GPU-Priority: 2` or `/p2/v1/...`): Idle-only background scouts and overnight exploration.
 *
 * Protections:
 *   - Non-queued fast-path for `GET /v1/models*` so health probes never block behind inference.
 *   - Automatic `max_tokens >= 2048` floor on `/v1/chat/completions` to prevent silent empty-content
 *     truncation from thinking/reasoning models (opt-out: `X-GPU-Raw-Max-Tokens: 1`).
 *   - Cooperative `X-GPU-Idle-Only: 1` (or `/p2-idle/v1/...`) yielding (`429 Too Many Requests` + `Retry-After: 5`) when busy.
 *   - Hard queue-depth cap (`429`) and disconnect cancellation so dead callers never jam the GPU.
 *   - Live `/health` and `/metrics` telemetry endpoints (including 1h/24h utilization percentages).
 */

import http from "node:http";

export const DEFAULT_HOST = process.env.GPU_GATE_HOST || "127.0.0.1";
export const DEFAULT_PORT = Number(process.env.GPU_GATE_PORT || 8010);
export const DEFAULT_UPSTREAM = (
  process.env.GPU_GATE_UPSTREAM || "http://127.0.0.1:8000"
).replace(/\/+$/, "");
export const DEFAULT_MIN_MAX_TOKENS = Number(
  process.env.GPU_GATE_MIN_MAX_TOKENS || 2048,
);
export const DEFAULT_MAX_QUEUE_DEPTH = Number(
  process.env.GPU_GATE_MAX_QUEUE_DEPTH || 64,
);
export const DEFAULT_MAX_BODY_BYTES = Number(
  process.env.GPU_GATE_MAX_BODY_BYTES || 32 * 1024 * 1024,
);
export const DEFAULT_P0_GRACE_MS = Number(process.env.GPU_GATE_P0_GRACE_MS || 100);
export const DEFAULT_P1_CONCURRENCY = Math.max(
  1,
  Math.min(6, Number(process.env.GPU_GATE_P1_CONCURRENCY || 1)),
);

export const DEFAULT_TIMEOUTS_MS = {
  0: Number(process.env.GPU_GATE_P0_TIMEOUT_MS || 90_000),
  1: Number(process.env.GPU_GATE_P1_TIMEOUT_MS || 180_000),
  2: Number(process.env.GPU_GATE_P2_TIMEOUT_MS || 300_000),
};

function parseCallerPrefixes(raw, fallback) {
  const src = String(raw || "").trim();
  if (!src) return fallback;
  return src
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
}

const DEFAULT_P0_CALLERS = parseCallerPrefixes(
  process.env.GPU_GATE_P0_CALLERS,
  ["interactive", "realtime", "cli", "chat"],
);
const DEFAULT_P2_CALLERS = parseCallerPrefixes(
  process.env.GPU_GATE_P2_CALLERS,
  ["scout", "explore", "background", "idle"],
);

const INFERENCE_PATH_RE =
  /^\/v1\/(?:chat\/completions|completions|embeddings|responses)(?:\?.*)?$/;
const CHAT_PATH_RE = /^\/v1\/chat\/completions(?:\?.*)?$/;
const METADATA_PATH_RE = /^\/(?:v1\/)?models(?:\/status)?(?:\?.*)?$/;
const LANE_PREFIX_RE = /^\/p([012])(-idle)?(\/(?:v1\/)?.*)$/;

function rewriteLanePrefix(rawUrl) {
  const m = LANE_PREFIX_RE.exec(rawUrl || "/");
  if (!m) {
    return { urlPath: rawUrl || "/", pathPriority: null, pathIdleOnly: false };
  }
  return {
    urlPath: m[3],
    pathPriority: Number(m[1]),
    pathIdleOnly: Boolean(m[2]),
  };
}

function parsePriority(headers, p0Callers, p2Callers) {
  const raw = headers["x-gpu-priority"];
  if (raw !== undefined && raw !== null && String(raw).trim() !== "") {
    const n = Number(String(raw).trim());
    if (Number.isFinite(n)) {
      if (n <= 0) return 0;
      if (n >= 2) return 2;
      return 1;
    }
  }
  const caller = String(headers["x-gpu-caller"] || "").toLowerCase();
  if (p0Callers.some((prefix) => caller.startsWith(prefix))) return 0;
  if (p2Callers.some((prefix) => caller.startsWith(prefix))) return 2;
  return 1;
}

function isTruthyHeader(val) {
  const s = String(val || "")
    .trim()
    .toLowerCase();
  return s === "1" || s === "true" || s === "yes";
}

function readBody(req, maxBytes) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    let settled = false;
    req.on("data", (chunk) => {
      if (settled) return;
      total += chunk.length;
      if (total > maxBytes) {
        settled = true;
        reject(
          Object.assign(new Error("Request body too large"), {
            statusCode: 413,
          }),
        );
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      if (settled) return;
      settled = true;
      resolve(Buffer.concat(chunks));
    });
    req.on("error", (err) => {
      if (settled) return;
      settled = true;
      reject(err);
    });
  });
}

function sendJson(res, status, payload, extraHeaders = {}) {
  if (res.writableEnded) return;
  const body = Buffer.from(JSON.stringify(payload));
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": String(body.length),
    ...extraHeaders,
  });
  res.end(body);
}

function percentile(sorted, p) {
  if (!sorted.length) return null;
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
  return Math.round(sorted[idx]);
}

function applyMaxTokensFloor(urlPath, bodyBuf, headers, minMaxTokens) {
  if (!CHAT_PATH_RE.test(urlPath) || !bodyBuf.length) {
    return { bodyBuf, flooredTo: null };
  }
  if (isTruthyHeader(headers["x-gpu-raw-max-tokens"]) || minMaxTokens <= 0) {
    return { bodyBuf, flooredTo: null };
  }
  try {
    const parsed = JSON.parse(bodyBuf.toString("utf8"));
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { bodyBuf, flooredTo: null };
    }
    let flooredTo = null;
    if (
      typeof parsed.max_tokens === "number" &&
      Number.isFinite(parsed.max_tokens) &&
      parsed.max_tokens < minMaxTokens
    ) {
      parsed.max_tokens = minMaxTokens;
      flooredTo = minMaxTokens;
    }
    if (
      typeof parsed.max_completion_tokens === "number" &&
      Number.isFinite(parsed.max_completion_tokens) &&
      parsed.max_completion_tokens < minMaxTokens
    ) {
      parsed.max_completion_tokens = minMaxTokens;
      flooredTo = minMaxTokens;
    }
    if (flooredTo !== null) {
      return {
        bodyBuf: Buffer.from(JSON.stringify(parsed), "utf8"),
        flooredTo,
      };
    }
    return { bodyBuf, flooredTo: null };
  } catch {
    return { bodyBuf, flooredTo: null };
  }
}

export function createGpuGateServer(options = {}) {
  const upstream = (options.upstream || DEFAULT_UPSTREAM).replace(/\/+$/, "");
  const minMaxTokens =
    options.minMaxTokens !== undefined
      ? Number(options.minMaxTokens)
      : DEFAULT_MIN_MAX_TOKENS;
  const maxQueueDepth =
    options.maxQueueDepth !== undefined
      ? Number(options.maxQueueDepth)
      : DEFAULT_MAX_QUEUE_DEPTH;
  const maxBodyBytes =
    options.maxBodyBytes !== undefined
      ? Number(options.maxBodyBytes)
      : DEFAULT_MAX_BODY_BYTES;
  const p0GraceMs =
    options.p0GraceMs !== undefined
      ? Number(options.p0GraceMs)
      : DEFAULT_P0_GRACE_MS;
  const p1Concurrency =
    options.p1Concurrency !== undefined
      ? Math.max(1, Math.min(6, Number(options.p1Concurrency)))
      : DEFAULT_P1_CONCURRENCY;
  const p0Callers = options.p0Callers || DEFAULT_P0_CALLERS;
  const p2Callers = options.p2Callers || DEFAULT_P2_CALLERS;
  const timeoutsMs = { ...DEFAULT_TIMEOUTS_MS, ...(options.timeoutsMs || {}) };

  const startedAt = Date.now();
  let seqCounter = 0;
  /** @type {Set<{seq:number, priority:number, caller:string, startedAt:number}>} */
  const activeJobs = new Set();
  let activeJob = null;
  let activeCount = 0;
  let maxObservedConcurrency = 0;
  let p0GraceUntil = 0;
  let p0GraceTimer = null;

  /** @type {Array<{startMs:number, endMs:number, priority:number}>} */
  const busyIntervals = [];
  const ONE_HOUR_MS = 3_600_000;
  const TWENTY_FOUR_HOURS_MS = 86_400_000;

  /** @type {Array<{seq:number, priority:number, caller:string, enqueuedAt:number, cancelled:boolean, run:()=>Promise<void>}>} */
  const queue = [];

  const metrics = {
    completed_by_priority: { 0: 0, 1: 0, 2: 0 },
    errors_by_status: {},
    max_tokens_floored_count: 0,
    idle_rejected_count: 0,
    queue_full_rejected_count: 0,
    cancelled_in_queue_count: 0,
    client_disconnected_count: 0,
    latencies_ms: { 0: [], 1: [], 2: [] },
    wait_ms: { 0: [], 1: [], 2: [] },
    recent_requests: [],
  };

  function recordRing(arr, val, cap = 200) {
    arr.push(val);
    if (arr.length > cap) arr.shift();
  }

  function incError(status) {
    const key = String(status);
    metrics.errors_by_status[key] = (metrics.errors_by_status[key] || 0) + 1;
  }

  function queueDepthByPriority() {
    const counts = { 0: 0, 1: 0, 2: 0 };
    for (const item of queue) {
      if (!item.cancelled) {
        counts[item.priority] = (counts[item.priority] || 0) + 1;
      }
    }
    return counts;
  }

  function activeQueueLength() {
    let n = 0;
    for (const item of queue) {
      if (!item.cancelled) n += 1;
    }
    return n;
  }

  function enqueue(job) {
    queue.push(job);
    queue.sort((a, b) => a.priority - b.priority || a.seq - b.seq);
    drainQueue();
  }

  function drainQueue() {
    while (queue.length > 0 && queue[0]?.cancelled) {
      queue.shift();
    }
    if (queue.length === 0) return;

    while (queue.length > 0) {
      while (queue.length > 0 && queue[0]?.cancelled) {
        queue.shift();
      }
      if (queue.length === 0) return;

      const head = queue[0];
      const hasP0Active = [...activeJobs].some((j) => j.priority === 0);
      const hasP0Queued = head.priority === 0;

      if (hasP0Active) return;
      if (hasP0Queued && activeCount > 0) return;

      const allowedSlots = head.priority === 1 ? p1Concurrency : 1;
      if (activeCount >= allowedSlots) return;

      const now = Date.now();
      if (head.priority > 0 && p0GraceUntil > now) {
        if (!p0GraceTimer) {
          p0GraceTimer = setTimeout(() => {
            p0GraceTimer = null;
            drainQueue();
          }, p0GraceUntil - now);
          p0GraceTimer.unref();
        }
        return;
      }

      if (p0GraceTimer) {
        clearTimeout(p0GraceTimer);
        p0GraceTimer = null;
      }

      const next = queue.shift();
      if (!next || next.cancelled) continue;

      activeJobs.add(next);
      activeJob = next;
      activeCount = activeJobs.size;
      if (activeCount > maxObservedConcurrency) {
        maxObservedConcurrency = activeCount;
      }
      Promise.resolve()
        .then(() => next.run())
        .catch(() => {})
        .finally(() => {
          activeJobs.delete(next);
          activeCount = activeJobs.size;
          activeJob = activeJobs.size > 0 ? [...activeJobs][0] : null;
          if (next.priority === 0 && p0GraceMs > 0) {
            p0GraceUntil = Date.now() + p0GraceMs;
          }
          drainQueue();
        });
    }
  }

  async function forwardRequest({
    req,
    res,
    targetPath,
    bodyBuf,
    timeoutMs,
    extraResponseHeaders = {},
  }) {
    const targetUrl = `${upstream}${targetPath || req.url}`;
    const ctrl = new AbortController();
    const timer = setTimeout(
      () => ctrl.abort(new Error("upstream_timeout")),
      timeoutMs,
    );

    const onClientClose = () => {
      if (!res.writableEnded) ctrl.abort(new Error("client_disconnected"));
    };
    res.on("close", onClientClose);

    const fwdHeaders = {};
    for (const [k, v] of Object.entries(req.headers)) {
      const low = k.toLowerCase();
      if (
        low === "host" ||
        low === "connection" ||
        low === "content-length" ||
        low === "transfer-encoding" ||
        low.startsWith("x-gpu-")
      ) {
        continue;
      }
      if (v !== undefined) {
        fwdHeaders[k] = Array.isArray(v) ? v.join(", ") : String(v);
      }
    }

    let sawSseDone = false;
    try {
      const upstreamRes = await fetch(targetUrl, {
        method: req.method,
        headers: fwdHeaders,
        body:
          req.method === "GET" || req.method === "HEAD" ? undefined : bodyBuf,
        signal: ctrl.signal,
      });

      const outHeaders = { ...extraResponseHeaders };
      upstreamRes.headers.forEach((value, key) => {
        const low = key.toLowerCase();
        if (
          low === "transfer-encoding" ||
          low === "connection" ||
          low === "content-encoding"
        ) {
          return;
        }
        outHeaders[key] = value;
      });

      const isEventStream = String(
        upstreamRes.headers.get("content-type") || "",
      )
        .toLowerCase()
        .includes("text/event-stream");

      if (!res.headersSent) {
        res.writeHead(upstreamRes.status, outHeaders);
      }

      if (upstreamRes.body) {
        const reader = upstreamRes.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          const buf = Buffer.from(value);
          if (isEventStream && buf.includes("data: [DONE]")) {
            sawSseDone = true;
          }
          if (res.writableEnded || res.destroyed) {
            await reader.cancel().catch(() => {});
            break;
          }
          res.write(buf);
        }
      }
      if (!res.writableEnded) res.end();
      return upstreamRes.status;
    } catch (err) {
      const reasonMsg = String(
        ctrl.signal.reason?.message || err?.message || "",
      );
      const isClientDisconnect =
        reasonMsg === "client_disconnected" ||
        res.destroyed ||
        res.writableEnded;
      if (isClientDisconnect) {
        if (sawSseDone) {
          if (!res.writableEnded) res.end();
          return 200;
        }
        metrics.client_disconnected_count += 1;
        if (!res.writableEnded) res.end();
        return 499;
      }
      const isTimeout =
        reasonMsg === "upstream_timeout" ||
        err?.name === "AbortError" ||
        reasonMsg.includes("timeout");
      const status = isTimeout ? 504 : 502;
      if (!res.headersSent && !res.writableEnded) {
        sendJson(
          res,
          status,
          {
            error: {
              message: isTimeout
                ? `GPU Gate upstream timeout after ${timeoutMs}ms`
                : `GPU Gate upstream error: ${err?.message || "unknown"}`,
              type: "gpu_gate_error",
              code: isTimeout ? "gpu_gate_timeout" : "gpu_gate_upstream_error",
            },
          },
          extraResponseHeaders,
        );
      } else if (!res.writableEnded) {
        res.end();
      }
      return status;
    } finally {
      clearTimeout(timer);
      res.off("close", onClientClose);
    }
  }

  function recordBusyInterval(startMs, endMs, priority) {
    if (endMs <= startMs) return;
    busyIntervals.push({ startMs, endMs, priority });
    const cutoff = endMs - TWENTY_FOUR_HOURS_MS;
    while (busyIntervals.length > 0 && busyIntervals[0].endMs < cutoff) {
      busyIntervals.shift();
    }
    if (busyIntervals.length > 25_000) {
      busyIntervals.splice(0, busyIntervals.length - 25_000);
    }
  }

  function computeWindowBusy(windowMs, now) {
    const windowStart = Math.max(startedAt, now - windowMs);
    const observedMs = Math.max(1, now - windowStart);
    let totalMs = 0;
    const byPriorityMs = { 0: 0, 1: 0, 2: 0 };

    for (const iv of busyIntervals) {
      if (iv.endMs <= windowStart) continue;
      const overlap =
        Math.min(iv.endMs, now) - Math.max(iv.startMs, windowStart);
      if (overlap > 0) {
        totalMs += overlap;
        byPriorityMs[iv.priority] = (byPriorityMs[iv.priority] || 0) + overlap;
      }
    }
    if (activeJob && activeJob.startedAt > 0) {
      const overlap = now - Math.max(activeJob.startedAt, windowStart);
      if (overlap > 0) {
        totalMs += overlap;
        byPriorityMs[activeJob.priority] =
          (byPriorityMs[activeJob.priority] || 0) + overlap;
      }
    }
    const clampedMs = Math.min(totalMs, observedMs);
    return {
      pct: Number(((clampedMs / observedMs) * 100).toFixed(1)),
      busySec: Number((clampedMs / 1000).toFixed(1)),
      observedSec: Math.round(observedMs / 1000),
      byPrioritySec: {
        0: Number((byPriorityMs[0] / 1000).toFixed(1)),
        1: Number((byPriorityMs[1] / 1000).toFixed(1)),
        2: Number((byPriorityMs[2] / 1000).toFixed(1)),
      },
    };
  }

  function snapshotMetrics() {
    const now = Date.now();
    const util1h = computeWindowBusy(ONE_HOUR_MS, now);
    const util24h = computeWindowBusy(TWENTY_FOUR_HOURS_MS, now);
    const latencySummary = {};
    const waitSummary = {};
    for (const p of [0, 1, 2]) {
      const lat = [...metrics.latencies_ms[p]].sort((a, b) => a - b);
      const wt = [...metrics.wait_ms[p]].sort((a, b) => a - b);
      latencySummary[`p${p}`] = {
        count: lat.length,
        p50_ms: percentile(lat, 0.5),
        p95_ms: percentile(lat, 0.95),
        max_ms: lat.length ? Math.round(lat[lat.length - 1]) : null,
      };
      waitSummary[`p${p}`] = {
        p50_ms: percentile(wt, 0.5),
        p95_ms: percentile(wt, 0.95),
        max_ms: wt.length ? Math.round(wt[wt.length - 1]) : null,
      };
    }
    return {
      status: "ok",
      upstream,
      uptime_sec: Math.round((now - startedAt) / 1000),
      strict_single_lane: p1Concurrency === 1,
      min_max_tokens_floor: minMaxTokens,
      max_queue_depth: maxQueueDepth,
      gpu_busy_pct_1h: util1h.pct,
      gpu_busy_pct_24h: util24h.pct,
      busy_sec_1h: util1h.busySec,
      busy_sec_24h: util24h.busySec,
      window_observed_sec_1h: util1h.observedSec,
      window_observed_sec_24h: util24h.observedSec,
      busy_sec_by_priority_24h: util24h.byPrioritySec,
      in_flight: activeJob
        ? {
            priority: activeJob.priority,
            caller: activeJob.caller,
            elapsed_ms: activeJob.startedAt > 0 ? now - activeJob.startedAt : 0,
          }
        : null,
      max_observed_concurrency: maxObservedConcurrency,
      queue_depth_total: activeQueueLength(),
      queue_depth_by_priority: queueDepthByPriority(),
      completed_by_priority: metrics.completed_by_priority,
      errors_by_status: metrics.errors_by_status,
      max_tokens_floored_count: metrics.max_tokens_floored_count,
      idle_rejected_count: metrics.idle_rejected_count,
      queue_full_rejected_count: metrics.queue_full_rejected_count,
      cancelled_in_queue_count: metrics.cancelled_in_queue_count,
      client_disconnected_count: metrics.client_disconnected_count,
      latency_ms: latencySummary,
      queue_wait_ms: waitSummary,
      recent_requests: metrics.recent_requests.slice(-20),
    };
  }

  const server = http.createServer(async (req, res) => {
    const { urlPath, pathPriority, pathIdleOnly } = rewriteLanePrefix(
      req.url || "/",
    );
    const method = (req.method || "GET").toUpperCase();

    if (method === "GET" && (urlPath === "/health" || urlPath === "/healthz")) {
      let upstreamOk = false;
      try {
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 2000);
        const r = await fetch(`${upstream}/v1/models`, { signal: ctrl.signal });
        clearTimeout(t);
        upstreamOk = r.ok;
      } catch {
        upstreamOk = false;
      }
      return sendJson(res, upstreamOk ? 200 : 503, {
        status: upstreamOk ? "ok" : "degraded",
        upstream,
        upstream_ok: upstreamOk,
        in_flight: activeJob
          ? { priority: activeJob.priority, caller: activeJob.caller }
          : null,
        queue_depth_by_priority: queueDepthByPriority(),
        max_observed_concurrency: maxObservedConcurrency,
      });
    }

    if (method === "GET" && urlPath === "/metrics") {
      return sendJson(res, 200, snapshotMetrics());
    }

    // Fast-path read-only metadata endpoints: never block behind active GPU inference.
    if (method === "GET" && METADATA_PATH_RE.test(urlPath)) {
      await forwardRequest({
        req,
        res,
        targetPath: urlPath,
        bodyBuf: Buffer.alloc(0),
        timeoutMs: 5_000,
        extraResponseHeaders: { "x-gpu-gate-lane": "metadata-fastpath" },
      });
      return;
    }

    if (method === "POST" && INFERENCE_PATH_RE.test(urlPath)) {
      let rawBody;
      try {
        rawBody = await readBody(req, maxBodyBytes);
      } catch (err) {
        return sendJson(res, err?.statusCode || 400, {
          error: {
            message: err?.message || "Invalid body",
            code: "invalid_body",
          },
        });
      }

      const priority =
        pathPriority !== null
          ? pathPriority
          : parsePriority(req.headers, p0Callers, p2Callers);
      const caller = String(
        req.headers["x-gpu-caller"] ||
          (pathPriority !== null
            ? `p${priority}-path-client`
            : `p${priority}-client`),
      ).slice(0, 80);
      const idleOnly =
        pathIdleOnly || isTruthyHeader(req.headers["x-gpu-idle-only"]);

      if (idleOnly && (activeJob !== null || activeQueueLength() > 0)) {
        metrics.idle_rejected_count += 1;
        incError(429);
        return sendJson(
          res,
          429,
          {
            error: {
              message: "Local GPU busy; idle-only request yielded cleanly.",
              type: "gpu_gate_yield",
              code: "gpu_busy_yield",
            },
          },
          { "retry-after": "5", "x-gpu-gate-lane": `p${priority}-yielded` },
        );
      }

      if (activeQueueLength() >= maxQueueDepth) {
        metrics.queue_full_rejected_count += 1;
        incError(429);
        return sendJson(
          res,
          429,
          {
            error: {
              message: `GPU Gate queue full (limit=${maxQueueDepth}).`,
              type: "gpu_gate_overloaded",
              code: "gpu_queue_full",
            },
          },
          { "retry-after": "10" },
        );
      }

      const { bodyBuf, flooredTo } = applyMaxTokensFloor(
        urlPath,
        rawBody,
        req.headers,
        minMaxTokens,
      );
      if (flooredTo !== null) metrics.max_tokens_floored_count += 1;

      const enqueuedAt = Date.now();
      const job = {
        seq: ++seqCounter,
        priority,
        caller,
        enqueuedAt,
        startedAt: 0,
        cancelled: false,
        run: async () => {},
      };

      const onQueuedAbort = () => {
        if (!res.writableEnded && activeJob !== job && !job.cancelled) {
          job.cancelled = true;
          metrics.cancelled_in_queue_count += 1;
        }
      };
      res.once("close", onQueuedAbort);

      job.run = async () => {
        res.off("close", onQueuedAbort);
        if (job.cancelled || res.destroyed || res.writableEnded) return;
        job.startedAt = Date.now();
        const waitMs = job.startedAt - enqueuedAt;
        recordRing(metrics.wait_ms[priority], waitMs);

        const extraHeaders = {
          "x-gpu-gate-priority": String(priority),
          "x-gpu-gate-wait-ms": String(waitMs),
        };
        if (flooredTo !== null) {
          extraHeaders["x-gpu-max-tokens-floored"] = String(flooredTo);
        }

        const status = await forwardRequest({
          req,
          res,
          targetPath: urlPath,
          bodyBuf,
          timeoutMs: timeoutsMs[priority] || DEFAULT_TIMEOUTS_MS[1],
          extraResponseHeaders: extraHeaders,
        });
        const finishedAt = Date.now();
        recordBusyInterval(job.startedAt, finishedAt, priority);
        const totalMs = finishedAt - enqueuedAt;
        recordRing(metrics.latencies_ms[priority], totalMs);
        if (status >= 200 && status < 300) {
          metrics.completed_by_priority[priority] =
            (metrics.completed_by_priority[priority] || 0) + 1;
        } else if (status !== 499) {
          incError(status);
        }
        recordRing(
          metrics.recent_requests,
          {
            ts: new Date().toISOString(),
            priority,
            caller,
            status,
            wait_ms: waitMs,
            total_ms: totalMs,
            floored_max_tokens: flooredTo,
          },
          50,
        );
      };

      enqueue(job);
      return;
    }

    // Fallback passthrough for any other path (read-only/health)
    let fallbackBody = Buffer.alloc(0);
    if (method !== "GET" && method !== "HEAD") {
      try {
        fallbackBody = await readBody(req, maxBodyBytes);
      } catch (err) {
        return sendJson(res, err?.statusCode || 400, {
          error: { message: err?.message || "Invalid body" },
        });
      }
    }
    await forwardRequest({
      req,
      res,
      targetPath: urlPath,
      bodyBuf: fallbackBody,
      timeoutMs: 30_000,
    });
  });

  server.getMetricsSnapshot = snapshotMetrics;
  return server;
}
