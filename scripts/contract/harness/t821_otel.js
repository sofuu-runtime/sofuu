// t821_otel.js — AGP-034: OpenTelemetry span mapping and OTLP/HTTP export.
//
// The span map is pure. The export leg uses a loopback collector started with
// sofuu.createServer (no network, no model) and asserts the payload shape plus
// the absence of prompt/task/secret text.
//
// RESOURCE: real: a loopback collector; span mapping is in-process
//
// Run: ./sofuu run scripts/contract/harness/t821_otel.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 20000);
const R = { passed: 0, failed: 0, blocked: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function blocked(label, why) {
  console.log("BLOCKED: " + label + " — " + why);
  R.blocked++;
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
  const O = sofuu.agent.otel;
  ok("the otel API is exported", !!(O && O.spans && O.payload && O.export));

  const trace = [
    { t: 0, kind: "start", payload: { agentName: "writer", task: "SECRET-TASK" } },
    { t: 10, kind: "llm", payload: { round: 1, usage: { promptTokens: 100, completionTokens: 20, cacheReadTokens: 5 } } },
    { t: 20, kind: "tool", payload: { name: "read_file", args: "{\"path\":\"a\"}" } },
    { t: 35, kind: "tool_result", payload: { name: "read_file", ok: true, source: "builtin", duration_ms: 15 } },
    { t: 40, kind: "llm", payload: { round: 2, usage: { promptTokens: 120, completionTokens: 8 } } },
    { t: 60, kind: "stop", payload: { reason: "done" } },
  ];
  const meta = { runId: "ar-otel", agent: "writer", model: "local-model", startedAt: 1700000000000 };
  const set = O.spans(trace, meta);
  ok("one trace id for the run", /^[0-9a-f]{32}$/.test(set.traceId));
  ok("the root span is agent.run", set.spans[0].name === "agent.run" && set.spans[0].kind === 1);
  ok("two model turns map to two spans",
     set.spans.filter((s) => s.name === "agent.turn").length === 2);
  ok("the tool call maps to one span", set.spans.filter((s) => s.name === "tool.call").length === 1);
  const tool = set.spans.filter((s) => s.name === "tool.call")[0];
  ok("the tool span is a client span", tool.kind === 3);
  ok("the tool span carries the policy-neutral fields",
     tool.attributes.some((a) => a.key === "tool.name" && a.value.stringValue === "read_file") &&
     tool.attributes.some((a) => a.key === "tool.ok" && a.value.boolValue === true));
  ok("the tool span uses the reported duration",
     BigInt(tool.endTimeUnixNano) - BigInt(tool.startTimeUnixNano) === BigInt(15) * BigInt(1000000));
  ok("turn spans carry token counts",
     set.spans.some((s) => s.name === "agent.turn" &&
       s.attributes.some((a) => a.key === "gen_ai.usage.prompt_tokens" && a.value.intValue === "100")));
  ok("every span starts at or after the run start",
     set.spans.every((s) => BigInt(s.startTimeUnixNano) >= BigInt(1700000000000) * BigInt(1000000)));

  const flat = JSON.stringify(set);
  ok("the span map never carries the task/prompt bytes", flat.indexOf("SECRET-TASK") < 0);
  ok("the span map never carries tool arguments", flat.indexOf("read_file") >= 0 && flat.indexOf('"path"') < 0);

  ok("sampleRate defaults to 1", O.sampleRate() === 1);
  ok("rate 0 never samples", O.sampled("ar-otel", 0) === false);
  ok("rate 1 always samples", O.sampled("ar-otel", 1) === true);
  const mixed = [];
  for (let i = 0; i < 200; i++) mixed.push(O.sampled("run-" + i, 0.5));
  const on = mixed.filter(Boolean).length;
  ok("rate 0.5 samples deterministically, near half", on > 50 && on < 150);

  const payload = O.payload(set.spans, meta);
  ok("the OTLP payload nests resourceSpans/scopeSpans/spans",
     payload.resourceSpans && payload.resourceSpans[0].scopeSpans &&
     Array.isArray(payload.resourceSpans[0].scopeSpans[0].spans));
  ok("the payload keeps every mapped span",
     payload.resourceSpans[0].scopeSpans[0].spans.length === set.spans.length);

  // ── no endpoint ──────────────────────────────────────────────────
  const prev = process.env.SOFUU_OTEL_ENDPOINT || "";
  delete process.env.SOFUU_OTEL_ENDPOINT;
  ok("export without an endpoint is disabled", O.enabled() === false);
  const noEp = await O.export(set, {});
  ok("export without an endpoint is a typed refusal, not a throw",
     noEp.ok === false && noEp.code === "E_CAP_MISSING");
  ok("a disabled export never fails the run", noEp.ok === false && typeof noEp.error === "string");

  // ── loopback collector ───────────────────────────────────────────
  let collector = null;
  let received = null;
  let port = 0;
  try { process.env.SOFUU_ALLOW_LOOPBACK = "1"; } catch (_) { /* blocked below */ }
  try {
    collector = sofuu.createServer(async (req, res) => {
      received = { body: String(req.body || ""), headers: req.headers || {} };
      res.writeHead(200, { "content-type": "application/json" });
      res.end("{}");
    });
    port = 28000 + (Date.now() % 900);
    collector.listen(port, "127.0.0.1");
  } catch (eSrv) {
    collector = null;
  }
  if (!collector) {
    blocked("live OTLP export", "the loopback collector could not start");
  } else {
    const exp = await O.export(set, { endpoint: "http://127.0.0.1:" + port + "/v1/traces", timeoutMs: 3000 });
    ok("the collector received the export", exp.ok === true && exp.status === 200);
    ok("the collector saw one span per mapped span",
       !!received && (JSON.parse(received.body).resourceSpans[0].scopeSpans[0].spans.length === set.spans.length));
    ok("the wire payload has no task/prompt text", !!received && received.body.indexOf("SECRET-TASK") < 0);
    ok("the wire payload has no tool arguments", !!received && received.body.indexOf('"path"') < 0);
    ok("the export result reports the span count", exp.spans === set.spans.length);
    try { collector.close(); } catch (_) {}
  }

  // A dead collector is a diagnostic, never a failure.
  const dead = await O.export(set, { endpoint: "http://127.0.0.1:1/v1/traces", timeoutMs: 800 });
  ok("a dead collector returns ok:false without throwing", dead.ok === false && typeof dead.error === "string");

  if (prev) { try { process.env.SOFUU_OTEL_ENDPOINT = prev; } catch (_) {} }
  done("OTEL EXPORT (T8.21)");
})().catch(function (e) {
  console.error("OTEL EXPORT (T8.21): FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
