// t89_sink.js — AGP-005: the bounded live-event sink.
//
// PURE CHECK: drives the sink directly; no provider.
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
function code(fn, want, label) {
  try { fn(); ok(label + " (no throw)", false); }
  catch (e) { ok(label, String(e && e.code) === want); }
}
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 20000);
async function acode(fn, want, label) {
  try { await fn(); ok(label + " (no throw)", false); }
  catch (e) { ok(label, String(e && e.code) === want); }
}
function done(name) {
  if (R.failed) { console.error(name + ": FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log(name + ": OK (" + R.passed + " checks)");
  process.exit(0);
}

(function () {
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
  done("T8.9 event sink");
})();
