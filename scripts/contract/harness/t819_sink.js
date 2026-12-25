// t89_sink.js — AGP-005: the bounded live-event sink.
//
// PURE CHECK: drives the sink directly; no provider (the E_BACKPRESSURE run
// stops at the sink gate before any provider call can leave the process).
//
// RESOURCE: pure: in-process queue
//
// Run: ./sofuu run scripts/contract/harness/t89_sink.js
'use strict';
const R = { passed: 0, failed: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function done(name) {
  if (R.failed) { console.error(name + ": FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log(name + ": OK (" + R.passed + " checks)");
  process.exit(0);
}

(async function () {
  const A = sofuu.agent;
  let got = [];
  let accept = true;
  const off = A.onEvent("t89", (ev) => { got.push(ev.kind); return accept; });
  ok("a sink is capped", A.sinkStats("t89").cap === 256);
  ok("the observer is registered", A.sinkStats("t89").observers === 1);
  accept = false;
  for (let i = 0; i < 600; i++) A._sinkEmit("t89", "tool_call", { i: i });
  ok("a stalled consumer cannot grow the queue past the cap", A.sinkStats("t89").queued <= 257);
  ok("every emit is accounted for", A.sinkStats("t89").emitted >= 600);
  accept = true;
  A.drainEvents("t89", 10000);
  const base = A.sinkStats("t89").coalesced;
  for (let i = 0; i < 40; i++) A._sinkEmit("t89", "token", { text: "x" });
  ok("token deltas coalesce", A.sinkStats("t89").coalesced - base >= 40);
  got = [];
  A._sinkEmit("t89", "run_end", { ok: true });
  A.drainEvents("t89", 10000);
  ok("the terminal event is delivered", got.indexOf("run_end") >= 0);
  off();
  ok("unsubscribe works", A.sinkStats("t89").observers === 0);

  /* AGP-005 explicit backpressure mode: 'fail' flags an overflow and the run
   * halts with a typed E_BACKPRESSURE instead of dropping silently. */
  A.setEventSinkMode("t89b", "fail");
  let stallB = false;
  const offB = A.onEvent("t89b", () => stallB);
  for (let i = 0; i < 300; i++) A._sinkEmit("t89b", "tool_call", { i: i });
  ok("fail mode flags backpressure on overflow", A.sinkBackpressure("t89b") === true);
  A.define({
    name: "bp-fail-agent", system: "x", tools: [], memory: "off", rlm: "off",
    provider: "openai", model: "m", baseUrl: "http://127.0.0.1:1/v1", apiKey: "x",
    budget: { maxSteps: 1, maxDepth: 0, maxTokens: 1000, maxWallMs: 5000 },
  });
  let bpErr = null;
  try { await A.run("bp-fail-agent", "hi", { resumeRunId: "t89b" }); }
  catch (e) { bpErr = e; }
  ok("a run with an overflowed fail-mode sink stops with E_BACKPRESSURE",
     !!(bpErr && bpErr.code === "E_BACKPRESSURE"));
  offB();

  /* AGP-005 pause()/resume(): a paused sink buffers without delivering; the
   * consumer resumes and receives the queue. */
  A.setEventSinkMode("t89c", "pause");
  let gotC = [];
  const offC = A.onEvent("t89c", (ev) => { gotC.push(ev.kind); return true; });
  A.pauseEvents("t89c");
  A._sinkEmit("t89c", "run_start", { probe: true });
  ok("a paused sink queues without delivering",
     gotC.length === 0 && A.sinkStats("t89c").queued >= 1);
  const resumed = A.resumeEvents("t89c");
  ok("resumeEvents drains the queued events",
     gotC.indexOf("run_start") >= 0 && resumed.drained >= 1);
  offC();
  ok("the explicit flow-control surface is exported",
     typeof A.setEventSinkMode === "function" && typeof A.pauseEvents === "function" &&
     typeof A.resumeEvents === "function" && typeof A.sinkBackpressure === "function");
  done("T8.9 event sink");
})().catch(function (e) {
  console.error("T8.9 event sink: FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
