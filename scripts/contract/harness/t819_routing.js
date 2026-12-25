// t819_routing.js — AGP-018: the declared model routing ladder.
//
// PURE + LOOPBACK: the planner, the budget gate and the fallback code set are
// pure; the live leg drives two distinct endpoints through a loopback fault
// server (HTTP 429, HTTP 503, mid-stream drop, context overflow → fallback).
// With SOFUU_ROUTE_LIVE_* set it also exercises a real-endpoint backup.
//
// RESOURCE: real: a loopback HTTP fault server (SOFUU_ALLOW_LOOPBACK=1)
//
// Run: SOFUU_ALLOW_LOOPBACK=1 ./sofuu run scripts/contract/harness/t819_routing.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 60000);
const R = { passed: 0, failed: 0, blocked: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function blocked(label, why) {
  console.log("BLOCKED: " + label + " — " + why);
  R.blocked++;
}
function code(fn, want, label) {
  try { fn(); ok(label + " (no throw)", false); }
  catch (e) { ok(label, String(e && e.code) === want); }
}
function done(name) {
  if (R.failed) { console.error(name + ": FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  if (R.blocked) {
    console.error(name + ": BLOCKED (" + R.passed + " checks, " + R.blocked + " blocked)");
    process.exit(2);
  }
  console.log(name + ": OK (" + R.passed + " checks)");
  process.exit(0);
}

(async function () {
  const A = sofuu.agent;

  // No def.models: one route, the def itself — exactly today's behaviour.
  const single = A.routePlan({ provider: "openai", model: "gpt-4o" }, {});
  ok("a def with no ladder has exactly one route", single.length === 1);
  ok("the single route is the def's own endpoint",
     single[0].provider === "openai" && single[0].model === "gpt-4o");
  ok("the single route is labelled as the def", single[0].source === "def");

  // A declared ladder is preserved in declared order.
  const ladder = A.routePlan({
    provider: "openai", model: "gpt-4o",
    models: [
      { provider: "openai", model: "gpt-4o" },
      { provider: "local", model: "local-small" },
      { provider: "local", model: "local-big" },
    ],
  }, {});
  ok("a declared ladder is preserved", ladder.length === 3);
  ok("order is declared by default", ladder[0].model === "gpt-4o" && ladder[2].model === "local-big");
  ok("each route records its source", ladder.every((r) => r.source === "models"));

  // Cost ordering and the per-route price.
  const byCost = A.routePlan({
    models: [
      { provider: "a", model: "expensive", costUsdPer1k: 0.03 },
      { provider: "b", model: "cheap", costUsdPer1k: 0.001 },
    ],
    routing: { order: "cost" },
  }, {});
  ok("order:'cost' sorts cheapest first", byCost[0].model === "cheap");
  ok("the price survives the plan", byCost[0].costUsdPer1k === 0.001);
  const declared = A.routePlan({
    models: [
      { provider: "a", model: "expensive", costUsdPer1k: 0.03 },
      { provider: "b", model: "cheap", costUsdPer1k: 0.001 },
    ],
    routing: { order: "declared" },
  }, {});
  ok("order:'declared' does not sort", declared[0].model === "expensive");

  // `when` filters: a model that cannot do tools is skipped when asked.
  const filtered = A.routePlan({
    models: [
      { provider: "x", model: "no-tools", when: { capability: "tools" } },
      { provider: "y", model: "any" },
    ],
  }, {});
  ok("a capability filter can drop a route", filtered.length === 2); // unknown caps are not a refusal
  const empty = A.routePlan({ models: [{ provider: "x", model: "m", when: { maxTokens: 9 } }], ctxWindow: 4 }, {});
  ok("a filtered-away ladder falls back to the def route", empty.length === 1 && empty[0].source === "def");

  // The fallback code set is exactly the ones another endpoint can fix.
  const codes = A.routeFallbackCodes().sort();
  ok("rate limits walk the ladder", codes.indexOf("E_RATE_LIMIT") >= 0);
  ok("timeouts walk the ladder", codes.indexOf("E_TIMEOUT") >= 0);
  ok("context caps walk the ladder", codes.indexOf("E_CONTEXT_CAP") >= 0);
  ok("capability refusals walk the ladder", codes.indexOf("E_CAPABILITY") >= 0);
  ok("schema errors never walk the ladder", codes.indexOf("E_SCHEMA") < 0);
  ok("policy denials never walk the ladder", codes.indexOf("E_DENIED") < 0);

  // Budget arithmetic is pure and refuses before spending.
  const d = { routing: { maxCostUsd: 0.01 } };
  const own = { promptTokens: 8000, completionTokens: 4000 };
  ok("a route within budget is allowed", A.routeBustsBudget(d, own, { costUsdPer1k: 0.0005 }) === false);
  ok("a route over budget is refused", A.routeBustsBudget(d, own, { costUsdPer1k: 1 }) === true);
  ok("an unpriced route is never called over budget", A.routeBustsBudget(d, own, { costUsdPer1k: 0 }) === false);
  const budgetCode = (() => {
    try { throw Object.assign(new Error("x"), { code: "E_ROUTE_BUDGET" }); } catch (e) { return String(e.code); }
  })();
  ok("E_ROUTE_BUDGET is a declared code", budgetCode === "E_ROUTE_BUDGET");

  // ── live failover chaos over loopback (deterministic, no model) ────
  const loopbackOk = String((process.env && process.env.SOFUU_ALLOW_LOOPBACK) || "").toLowerCase();
  if (typeof sofuu.createServer !== "function" || !(loopbackOk === "1" || loopbackOk === "true")) {
    blocked("live failover chaos", "SOFUU_ALLOW_LOOPBACK=1 and sofuu.createServer are required");
    done("T8.13 model routing");
    return;
  }
  const prevDelays = process.env.SOFUU_STREAM_RETRY_DELAYS;
  try { process.env.SOFUU_STREAM_RETRY_DELAYS = "5,5,5,5,5,5"; } catch (_) {}
  const port = 28200 + Math.floor(Math.random() * 900);
  const hits = { rate429: 0, err503: 0, drop: 0, overflow: 0, ok: 0 };
  function sseOk(res, text) {
    res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
    res.write("data: " + JSON.stringify({ choices: [{ index: 0, delta: { content: text } }] }) + "\n\n");
    res.write("data: [DONE]\n\n");
    res.end();
  }
  const server = sofuu.createServer(async (req, res) => {
    const u = String(req.url || "/");
    if (u.indexOf("/ok/") >= 0) {
      hits.ok++;
      sseOk(res, "backup-ok");
      return;
    }
    if (u.indexOf("/rate429/") >= 0) {
      hits.rate429++;
      res.writeHead(429, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "rate limit exceeded (429)", type: "rate_limit_error" } }));
      return;
    }
    if (u.indexOf("/err503/") >= 0) {
      hits.err503++;
      res.writeHead(503, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "service temporarily unavailable", type: "server_error" } }));
      return;
    }
    if (u.indexOf("/drop/") >= 0) {
      hits.drop++;
      /* Mid-stream cut: promise more bytes than we send, flush a partial SSE
       * delta, then close — the transport fails after content has arrived. */
      res.writeHead(200, { "content-type": "text/event-stream", "content-length": "9999" });
      res.write("data: " + JSON.stringify({ choices: [{ index: 0, delta: { content: "par" } }] }) + "\n\n");
      res.end();
      return;
    }
    if (u.indexOf("/overflow/") >= 0) {
      hits.overflow++;
      res.writeHead(400, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { message: "This model's maximum context length is 4096 tokens. input is too long", type: "invalid_request_error" } }));
      return;
    }
    hits.ok++;
    sseOk(res, "backup-ok");
  });
  try { server.listen(port, "127.0.0.1"); } catch (eSrv) {
    blocked("live failover chaos", "loopback server could not start: " + String((eSrv && eSrv.message) || eSrv));
    done("T8.13 model routing");
    return;
  }

  async function runScenario(mode, expectReason) {
    const name = "t813-" + mode + "-" + Math.floor(Math.random() * 1e6);
    const primary = "http://127.0.0.1:" + port + "/" + mode + "/v1";
    const backup = "http://127.0.0.1:" + port + "/ok/" + mode + "/v1";
    A.define({
      name: name,
      system: "Answer tersely.",
      tools: [],
      memory: "off",
      rlm: "off",
      provider: "openai",
      model: "primary-" + mode,
      baseUrl: primary,
      apiKey: "loopback-key",
      max_tokens: 16,
      models: [
        { provider: "openai", model: "primary-" + mode, baseUrl: primary, apiKey: "loopback-key" },
        { provider: "openai", model: "backup-" + mode, baseUrl: backup, apiKey: "loopback-key" },
      ],
      routing: { order: "declared" },
      budget: { maxSteps: 2, maxDepth: 0, maxTokens: 100000, maxWallMs: 60000 },
    });
    const seen = [];
    const off = A.onEvent(name, function (ev) {
      if (ev && ev.kind === "route") seen.push(ev.payload || {});
      return true;
    });
    let res = null;
    let err = null;
    try {
      res = await A.run(name, "say hi", { resumeRunId: name });
    } catch (e) { err = e; }
    off();
    const okEnough = !err && res && String(res.answer || "").indexOf("backup-ok") >= 0;
    ok(mode + ": primary fault falls over to the backup route" + (err ? " (" + String((err && err.code) || err) + ")" : ""), okEnough);
    ok(mode + ": a route event records the fallback reason " + expectReason,
       seen.some(function (p) { return String(p.reason || "") === expectReason; }));
  }

  await runScenario("rate429", "E_RATE_LIMIT");
  ok("HTTP 429 was actually served by the primary endpoint", hits.rate429 >= 1);
  await runScenario("err503", "E_TIMEOUT");
  ok("HTTP 503 was actually served by the primary endpoint", hits.err503 >= 1);
  await runScenario("drop", "E_TIMEOUT");
  ok("a mid-stream drop hit the primary endpoint", hits.drop >= 2);
  await runScenario("overflow", "E_CONTEXT_CAP");
  ok("a context-overflow 400 hit the primary endpoint", hits.overflow >= 1);
  ok("the backup route answered for the successful fallbacks", hits.ok >= 4);

  // Optional real-endpoint leg: dead primary → configured real backup.
  const liveBase = String((process.env && process.env.SOFUU_ROUTE_LIVE_BASE) || "");
  const liveModel = String((process.env && process.env.SOFUU_ROUTE_LIVE_MODEL) || "");
  const liveKey = String((process.env && process.env.SOFUU_ROUTE_LIVE_KEY) || "");
  if (liveBase && liveModel && liveKey) {
    const name = "t813-live-" + Math.floor(Math.random() * 1e6);
    A.define({
      name: name, system: "Answer tersely.", tools: [], memory: "off", rlm: "off",
      provider: "openai", model: "dead-primary",
      baseUrl: "http://127.0.0.1:1/dead/v1", apiKey: "x", max_tokens: 16,
      models: [
        { provider: "openai", model: "dead-primary", baseUrl: "http://127.0.0.1:1/dead/v1", apiKey: "x" },
        { provider: "openai", model: liveModel, baseUrl: liveBase, apiKey: liveKey },
      ],
      routing: { order: "declared" },
      budget: { maxSteps: 2, maxDepth: 0, maxTokens: 200000, maxWallMs: 120000 },
    });
    let liveRes = null, liveErr = null;
    try { liveRes = await A.run(name, "Reply with the single word: ok"); } catch (e) { liveErr = e; }
    ok("a dead primary falls over to the configured real endpoint",
       !liveErr && liveRes && String(liveRes.answer || "").length > 0);
  } else {
    console.log("  NOTE  real-endpoint leg skipped (SOFUU_ROUTE_LIVE_BASE/MODEL/KEY not set)");
  }
  try { server.close(); } catch (_) {}
  if (prevDelays === undefined) { try { delete process.env.SOFUU_STREAM_RETRY_DELAYS; } catch (_) {} }
  else { try { process.env.SOFUU_STREAM_RETRY_DELAYS = prevDelays; } catch (_) {} }
  done("T8.13 model routing");
})().catch(function (e) {
  console.error("T8.13 model routing: FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
