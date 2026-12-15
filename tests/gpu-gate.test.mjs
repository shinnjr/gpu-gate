import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { after, before, describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { createGpuGateServer } from "../src/gpu-gate.mjs";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function listen(server) {
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve(`http://127.0.0.1:${addr.port}`);
    });
  });
}

function closeServer(server) {
  return new Promise((resolve) => server.close(() => resolve()));
}

function walkRepo(dir, files = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === ".git" || entry.name === "node_modules" || entry.name === "__pycache__") {
      continue;
    }
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walkRepo(full, files);
    else if (entry.isFile()) files.push(full);
  }
  return files;
}

describe("gpu-gate single-lane priority gatekeeper", () => {
  let upstream;
  let gate;
  let gateUrl;
  let activeUpstream = 0;
  let peakUpstream = 0;
  let observedOrder = [];
  const observedPayloads = [];

  before(async () => {
    upstream = http.createServer(async (req, res) => {
      if (req.method === "GET" && req.url?.startsWith("/v1/models")) {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            object: "list",
            echo_url: req.url,
            data: [{ id: "local-reasoner" }],
          }),
        );
        return;
      }

      if (req.method === "POST" && req.url === "/v1/chat/completions") {
        activeUpstream += 1;
        if (activeUpstream > peakUpstream) peakUpstream = activeUpstream;

        const chunks = [];
        for await (const c of req) chunks.push(c);
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        const tag = body.messages?.[0]?.content || "unknown";
        const delayMs = Number(body.delay_ms || 35);
        observedOrder.push(tag);
        observedPayloads.push(body);

        if (body.stream === true) {
          res.writeHead(200, { "content-type": "text/event-stream" });
          res.write(`data: ${JSON.stringify({ id: tag, part: 1 })}\n\n`);
          await new Promise((r) => setTimeout(r, delayMs));
          res.write(`data: ${JSON.stringify({ id: tag, part: 2 })}\n\n`);
          res.write("data: [DONE]\n\n");
          res.end();
        } else {
          await new Promise((r) => setTimeout(r, delayMs));
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              id: tag,
              echo_max_tokens: body.max_tokens ?? null,
              choices: [{ message: { content: `ok:${tag}` } }],
            }),
          );
        }
        activeUpstream -= 1;
        return;
      }

      res.writeHead(404);
      res.end();
    });

    const upstreamUrl = await listen(upstream);
    gate = createGpuGateServer({ upstream: upstreamUrl, minMaxTokens: 2048 });
    gateUrl = await listen(gate);
  });

  after(async () => {
    await closeServer(gate);
    await closeServer(upstream);
  });

  it("enforces strict concurrency=1 and P0 preemption over queued P1/P2", async () => {
    observedOrder = [];
    peakUpstream = 0;

    const post = (tag, priority, delayMs = 45) =>
      fetch(`${gateUrl}/v1/chat/completions`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-gpu-priority": String(priority),
          "x-gpu-caller": tag,
        },
        body: JSON.stringify({
          model: "local-reasoner",
          delay_ms: delayMs,
          messages: [{ role: "user", content: tag }],
        }),
      }).then((r) => r.json());

    const first = post("active-p2", 2, 120);
    await new Promise((r) => setTimeout(r, 20));

    const p2Queued = post("queued-p2", 2, 20);
    const p1Queued = post("queued-p1", 1, 20);
    const p0Queued = post("queued-p0", 0, 20);

    const t0 = Date.now();
    const modelsRes = await fetch(`${gateUrl}/v1/models`);
    const modelsMs = Date.now() - t0;
    assert.equal(modelsRes.status, 200);
    assert.ok(
      modelsMs < 80,
      `Expected metadata fast-path < 80ms, got ${modelsMs}ms`,
    );

    const results = await Promise.all([first, p2Queued, p1Queued, p0Queued]);
    assert.equal(results.length, 4);
    assert.equal(peakUpstream, 1);
    assert.deepEqual(observedOrder, [
      "active-p2",
      "queued-p0",
      "queued-p1",
      "queued-p2",
    ]);
  });

  it("floors low max_tokens to 2048 unless opted out via X-GPU-Raw-Max-Tokens", async () => {
    const rFloored = await fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-gpu-priority": "0" },
      body: JSON.stringify({
        model: "local-reasoner",
        max_tokens: 160,
        delay_ms: 10,
        messages: [{ role: "user", content: "floor-test" }],
      }),
    });
    assert.equal(rFloored.headers.get("x-gpu-max-tokens-floored"), "2048");
    const jFloored = await rFloored.json();
    assert.equal(jFloored.echo_max_tokens, 2048);

    const rRaw = await fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-gpu-priority": "0",
        "x-gpu-raw-max-tokens": "1",
      },
      body: JSON.stringify({
        model: "local-reasoner",
        max_tokens: 160,
        delay_ms: 10,
        messages: [{ role: "user", content: "raw-test" }],
      }),
    });
    assert.equal(rRaw.headers.get("x-gpu-max-tokens-floored"), null);
    const jRaw = await rRaw.json();
    assert.equal(jRaw.echo_max_tokens, 160);
  });

  it("yields 429 cleanly for X-GPU-Idle-Only when busy and succeeds when idle", async () => {
    const blocker = fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-gpu-priority": "1" },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 90,
        messages: [{ role: "user", content: "busy-blocker" }],
      }),
    });
    await new Promise((r) => setTimeout(r, 15));

    const yielded = await fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-gpu-priority": "2",
        "x-gpu-idle-only": "1",
      },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 10,
        messages: [{ role: "user", content: "idle-should-yield" }],
      }),
    });
    assert.equal(yielded.status, 429);
    assert.equal(yielded.headers.get("retry-after"), "5");

    const blockerRes = await blocker;
    await blockerRes.text();
    await new Promise((r) => setTimeout(r, 15));

    const okIdle = await fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-gpu-priority": "2",
        "x-gpu-idle-only": "1",
      },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 10,
        messages: [{ role: "user", content: "idle-should-pass" }],
      }),
    });
    assert.equal(okIdle.status, 200);
  });

  it("holds single-lane lock across full SSE stream and exposes live /metrics", async () => {
    peakUpstream = 0;
    const s1 = fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-gpu-priority": "1" },
      body: JSON.stringify({
        model: "local-reasoner",
        stream: true,
        delay_ms: 80,
        messages: [{ role: "user", content: "sse-1" }],
      }),
    }).then((r) => r.text());
    const s2 = fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-gpu-priority": "1" },
      body: JSON.stringify({
        model: "local-reasoner",
        stream: true,
        delay_ms: 40,
        messages: [{ role: "user", content: "sse-2" }],
      }),
    }).then((r) => r.text());

    const [t1, t2] = await Promise.all([s1, s2]);
    assert.ok(t1.includes("sse-1") && t1.includes("[DONE]"));
    assert.ok(t2.includes("sse-2") && t2.includes("[DONE]"));
    assert.equal(peakUpstream, 1);

    const m = await fetch(`${gateUrl}/metrics`).then((r) => r.json());
    assert.equal(m.max_observed_concurrency, 1);
    assert.ok(m.max_tokens_floored_count >= 1);
    assert.ok(m.idle_rejected_count >= 1);
  });

  it("cancels queued disconnects immediately and classifies active disconnects as 499 (not 502)", async () => {
    const beforeMetrics = await fetch(`${gateUrl}/metrics`).then((r) =>
      r.json(),
    );
    const beforeOrderLen = observedOrder.length;

    const blocker = fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-gpu-priority": "1" },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 140,
        messages: [{ role: "user", content: "abort-blocker" }],
      }),
    });
    await new Promise((r) => setTimeout(r, 20));

    const qCtrl = new AbortController();
    const queuedAborted = fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      signal: qCtrl.signal,
      headers: { "content-type": "application/json", "x-gpu-priority": "2" },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 40,
        messages: [{ role: "user", content: "never-hit-upstream" }],
      }),
    }).catch((err) => err);

    await new Promise((r) => setTimeout(r, 20));
    qCtrl.abort();
    await queuedAborted;
    await new Promise((r) => setTimeout(r, 20));

    const midMetrics = await fetch(`${gateUrl}/metrics`).then((r) => r.json());
    assert.equal(midMetrics.queue_depth_total, 0);
    assert.ok(
      midMetrics.cancelled_in_queue_count >
        beforeMetrics.cancelled_in_queue_count,
    );

    await blocker;
    assert.ok(
      !observedOrder.slice(beforeOrderLen).includes("never-hit-upstream"),
    );

    const aCtrl = new AbortController();
    const activeAborted = fetch(`${gateUrl}/v1/chat/completions`, {
      method: "POST",
      signal: aCtrl.signal,
      headers: { "content-type": "application/json", "x-gpu-priority": "1" },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 180,
        messages: [{ role: "user", content: "abort-in-flight" }],
      }),
    }).catch((err) => err);

    await new Promise((r) => setTimeout(r, 35));
    aCtrl.abort();
    await activeAborted;
    await new Promise((r) => setTimeout(r, 40));

    const afterMetrics = await fetch(`${gateUrl}/metrics`).then((r) =>
      r.json(),
    );
    assert.ok(
      afterMetrics.client_disconnected_count >
        beforeMetrics.client_disconnected_count,
    );
    assert.equal(
      afterMetrics.errors_by_status["502"] || 0,
      beforeMetrics.errors_by_status["502"] || 0,
    );
  });

  it("supports URL-prefix lane routing (/p2/v1 and /p2-idle/v1) for headerless OpenAI clients", async () => {
    const mRes = await fetch(`${gateUrl}/p2/v1/models`);
    assert.equal(mRes.status, 200);
    assert.equal(mRes.headers.get("x-gpu-gate-lane"), "metadata-fastpath");

    const p2Res = await fetch(`${gateUrl}/p2/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 15,
        messages: [{ role: "user", content: "path-p2-test" }],
      }),
    });
    assert.equal(p2Res.status, 200);
    assert.equal(p2Res.headers.get("x-gpu-gate-priority"), "2");

    const hold = fetch(`${gateUrl}/p1/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 90,
        messages: [{ role: "user", content: "hold-p1" }],
      }),
    });
    await new Promise((r) => setTimeout(r, 15));
    const yielded = await fetch(`${gateUrl}/p2-idle/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "local-reasoner",
        delay_ms: 10,
        messages: [{ role: "user", content: "path-p2-idle" }],
      }),
    });
    assert.equal(yielded.status, 429);
    await hold;
  });

  it("classifies SSE client close right after data: [DONE] as 200 (not 499) and preserves /p0/v1 query strings", async () => {
    const before = await fetch(`${gateUrl}/metrics`).then((r) => r.json());
    const p0Res = await fetch(`${gateUrl}/p0/v1/models?test=1`);
    assert.equal(p0Res.status, 200);
    const p0Json = await p0Res.json();
    assert.equal(p0Json.echo_url, "/v1/models?test=1");

    const ctrl = new AbortController();
    const sseRes = await fetch(`${gateUrl}/p2/v1/chat/completions`, {
      method: "POST",
      signal: ctrl.signal,
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "local-reasoner",
        stream: true,
        delay_ms: 20,
        messages: [{ role: "user", content: "sse-done-close" }],
      }),
    });
    const reader = sseRes.body.getReader();
    const dec = new TextDecoder();
    let seen = "";
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        seen += dec.decode(value, { stream: true });
        if (seen.includes("data: [DONE]")) {
          ctrl.abort();
          break;
        }
      }
    } catch {
      // expected AbortError on client side
    }
    await new Promise((r) => setTimeout(r, 40));
    const after = await fetch(`${gateUrl}/metrics`).then((r) => r.json());
    assert.equal(
      after.client_disconnected_count,
      before.client_disconnected_count,
    );
    assert.equal(
      after.completed_by_priority["2"],
      before.completed_by_priority["2"] + 1,
    );
  });

  it("reports live 1h and 24h GPU utilization percentages and per-priority busy seconds", async () => {
    const m = await fetch(`${gateUrl}/metrics`).then((r) => r.json());
    assert.equal(typeof m.gpu_busy_pct_1h, "number");
    assert.equal(typeof m.gpu_busy_pct_24h, "number");
    assert.ok(m.gpu_busy_pct_1h > 0 && m.gpu_busy_pct_1h <= 100);
    assert.ok(m.gpu_busy_pct_24h > 0 && m.gpu_busy_pct_24h <= 100);
    assert.ok(m.busy_sec_24h > 0);
    assert.ok(m.busy_sec_by_priority_24h["1"] > 0);
  });

  it("holds a brief P0 burst grace window so back-to-back P0 calls preempt queued P1 batch jobs", async () => {
    observedOrder = [];
    const post = (tag, priority, delayMs = 30) =>
      fetch(`${gateUrl}/v1/chat/completions`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-gpu-priority": String(priority),
          "x-gpu-caller": tag,
        },
        body: JSON.stringify({
          model: "local-reasoner",
          delay_ms: delayMs,
          messages: [{ role: "user", content: tag }],
        }),
      }).then((r) => r.json());

    const p0First = post("burst-p0-1", 0, 60);
    await new Promise((r) => setTimeout(r, 15));
    const p1Waiting = post("waiting-p1", 1, 20);
    await p0First;
    await new Promise((r) => setTimeout(r, 15));
    const p0Second = post("burst-p0-2", 0, 20);
    await Promise.all([p1Waiting, p0Second]);
    assert.deepEqual(observedOrder, ["burst-p0-1", "burst-p0-2", "waiting-p1"]);
  });

  it("repo hygiene: contains zero em/en-dashes, home paths, or secrets", () => {
    const secretRe =
      /(?:\x2fUsers\x2f[A-Za-z0-9._-]+|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b|\b(?:sk_live|sk_test|gho_|ghp_|xoxb-|AKIA)[A-Za-z0-9_-]{8,}\b)/;
    for (const file of walkRepo(ROOT)) {
      const text = fs.readFileSync(file, "utf8");
      assert.ok(!text.includes("\u2014") && !text.includes("\u2013"), `Banned dash in ${file}`);
      const m = secretRe.exec(text);
      if (m !== null) {
        assert.fail(`Disallowed literal ${m[0]} found in ${file}`);
      }
    }
  });
});
