// t816_usage_envelope.js — AGP-014: one usage envelope everywhere.
//
// PURE CHECK: the canonicalizer only; no provider is contacted.
//
// RESOURCE: pure: usage arithmetic
//
// Run: ./sofuu run scripts/contract/harness/t816_usage_envelope.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 20000);
const R = { passed: 0, failed: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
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
  const U = (o) => JSON.parse(sofuu.events.canonicalUsage(JSON.stringify(o)));

  // The three producer shapes normalize to one set of numbers.
  const a = U({ in: 3, out: 4, model: "m", provider: "local" });
  const b = U({ pt: 3, ct: 4, model: "m" });
  const c = U({ promptTokens: 3, completionTokens: 4 });
  ok("the agent shape reports prompt/completion", c.promptTokens === 3 && c.completionTokens === 4);
  ok("all three shapes agree on the prompt count", a.promptTokens === b.promptTokens && b.promptTokens === c.promptTokens);
  ok("all three shapes agree on the completion count", a.completionTokens === b.completionTokens && b.completionTokens === c.completionTokens);
  ok("the total is derived when absent", c.totalTokens === 7);
  ok("the trace aliases are the same numbers", c.in === c.promptTokens && c.out === c.completionTokens);
  ok("cost is 0 for a local provider", c.costUsd === 0 && c.cost_usd === 0);
  ok("a provider cost survives", U({ promptTokens: 1, completionTokens: 1, costUsd: 0.0135 }).costUsd === 0.0135);
  ok("an explicit total wins", U({ promptTokens: 1, completionTokens: 1, totalTokens: 9 }).totalTokens === 9);
  ok("call counters pass through", U({ llmCalls: 2, toolCalls: 5, wallMs: 90 }).toolCalls === 5);
  ok("estimated is false by default", c.estimated === false);
  ok("estimated is carried when declared", U({ promptTokens: 1, estimated: true }).estimated === true);

  // The agent wrapper is the same implementation plus the trace-only counters.
  const r = sofuu.agent.canonicalUsage({
    promptTokens: 10, completionTokens: 5, cacheReadTokens: 2, cacheWriteTokens: 1,
    llmCalls: 2, toolCalls: 3, wallMs: 1200, costUsd: 0.25, finishReason: "stop"
  });
  ok("a run usage object becomes the envelope", r.totalTokens === 15 && r.costUsd === 0.25);
  ok("run call counters survive", r.llmCalls === 2 && r.toolCalls === 3 && r.wallMs === 1200);
  ok("cache counters survive", r.cacheReadTokens === 2 && r.cacheWriteTokens === 1);
  ok("the finish reason survives", r.finishReason === "stop");
  ok("the aliases still match", r.in === 10 && r.out === 5 && r.cost_usd === 0.25);
  ok("a host without the events module still gets an envelope",
     sofuu.agent.canonicalUsage({ promptTokens: 2 }).promptTokens === 2);
  done("T8.16 usage envelope");
})();
