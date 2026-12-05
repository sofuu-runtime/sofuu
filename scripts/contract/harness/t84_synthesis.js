// t84_synthesis.js — AGP-010: deterministic sub-agent synthesis.
//
// PURE CHECK: no provider. The same input must produce the same bytes.
//
// RESOURCE: pure: result combination
//
// Run: ./sofuu run scripts/contract/harness/t84_synthesis.js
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
  const kids = [
    { name: "alpha", runId: "r-alpha", answer: "same", steps: 2, usage: { toolCalls: 1 } },
    { name: "beta", runId: "r-beta", answer: "same", steps: 4, usage: { toolCalls: 1 } },
    { name: "gamma", runId: "r-gamma", answer: "other", steps: 1, usage: { toolCalls: 0 } },
    { name: "delta", runId: "r-delta", answer: "", stopped: "error", error: "E_TOOL" }
  ];
  const a = A.synthesize(kids, { mode: "auto" });
  ok("two distinct answers survive, the duplicate and the failure do not", a.used === 2);
  ok("both texts are present", a.text.indexOf("same") >= 0 && a.text.indexOf("other") >= 0);
  ok("provenance names the child and its index", a.text.indexOf("[") === 0 && a.text.indexOf("#") > 0);
  ok("drops are explained", a.dropped.length === 2 && a.dropped.every((d) => d.reason));
  ok("deterministic across calls", a.text === A.synthesize(kids, { mode: "auto" }).text);
  ok("rank returns one answer", A.synthesize(kids, { mode: "rank" }).used === 1);
  ok("concat preserves input order", A.synthesize(kids, { mode: "concat" }).text.indexOf("[alpha") >= 0);
  code(function () { A.synthesize([], {}); }, "E_SYNTHESIS_EMPTY", "an empty batch is refused");
  code(function () { A.synthesize([kids[3]], {}); }, "E_SYNTHESIS_EMPTY", "an all-failed batch is refused");
  code(function () { A.synthesize(kids, { maxChars: 4 }); }, "E_SYNTHESIS_OVERFLOW", "overflow is refused");
  ok("truncate is an explicit opt-in", A.synthesize(kids, { maxChars: 4, truncate: true }).text.length === 4);
  code(function () { A.synthesize(kids, { mode: "llm" }); }, "E_SYNTHESIS_LLM_UNAVAILABLE",
       "llm mode never picks a model on its own");
  done("T8.4 synthesis");
})();
