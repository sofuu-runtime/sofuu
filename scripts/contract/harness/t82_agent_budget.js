// t82_agent_budget.js — AGP-002/T8.2: budget ceilings.
//
// PURE CHECK: a scripted stream fixture supplies tool calls and usage; no
// provider or model is contacted. The checks are about budget arithmetic
// (steps, depth 0, wall clock, token ledger), not model behaviour.
//
// RESOURCE: pure: scripted stream fixture
//
// Run: ./sofuu run scripts/contract/harness/t82_agent_budget.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 30000);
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
  const orig = sofuu.ai.stream;
  let wireTools = null;
  let rounds = 0;
  let delayMs = 0;

  /* A tool-using round on every request that carries tools; the salvage
   * request (no tools) answers text, exactly like the provider fixture the
   * agent test uses. */
  sofuu.ai.stream = function (ro) {
    const hasTools = !!(ro.tools && ro.tools.length);
    if (hasTools) wireTools = ro.tools;
    async function* g() {
      if (delayMs) await new Promise(function (r) { setTimeout(r, delayMs); });
      if (!hasTools) yield { text: "budget-salvage-summary" };
    }
    const it = g();
    it.abort = function () {};
    it.usage = { promptTokens: 5, completionTokens: 5 };
    if (hasTools) {
      const n = rounds++;
      it.toolCalls = [{ id: "call_" + n, type: "function",
                        function: { name: "ping", arguments: "{}" } }];
    }
    return it;
  };

  const ping = { name: "ping", description: "ping", parameters: { type: "object", properties: {} },
                 execute: async function () { return "pong"; } };
  const base = { system: "budget", tools: [ping], memory: "off", rlm: "off",
                 provider: "openai", model: "mock", api_key: "x", base_url: "http://127.0.0.1:1" };

  /* Steps: continuations off, so the stop is exact. */
  A.define(Object.assign({}, base, {
    name: "t82-steps",
    budget: { maxSteps: 3, maxContinuations: 0, maxTokens: 1000000, maxWallMs: 60000 },
  }));
  const rs = await A.run("t82-steps", "loop", {});
  ok("a step ceiling stops with budget_steps", rs.stopped === "budget_steps");
  ok("the run stops at exactly maxSteps", rs.steps === 3);
  ok("the salvage answer is present", rs.answer === "budget-salvage-summary");

  /* Depth 0: the delegate tool must not exist on the wire. */
  A.define(Object.assign({}, base, {
    name: "t82-depth0",
    agents: ["t82-steps"],
    budget: { maxDepth: 0, maxSteps: 1, maxContinuations: 0, maxTokens: 1000000 },
  }));
  rounds = 0;
  await A.run("t82-depth0", "hi", {});
  const names = (wireTools || []).map(function (t) { return String(t.name || ""); });
  ok("maxDepth 0 keeps the delegate off the wire", names.indexOf("delegate") < 0);
  ok("the requested inline tool is still advertised", names.indexOf("ping") >= 0);

  /* Token ledger: 10 reported tokens per call against a 10-token cap. */
  A.define(Object.assign({}, base, {
    name: "t82-tokens",
    budget: { maxSteps: 50, maxContinuations: 0, maxTokens: 10, maxWallMs: 60000 },
  }));
  rounds = 0;
  const rt = await A.run("t82-tokens", "loop", {});
  ok("a token ceiling stops with budget_tokens", rt.stopped === "budget_tokens");
  ok("the token stop reports real usage", (rt.usage && rt.usage.promptTokens + rt.usage.completionTokens) > 10);

  /* Wall clock: the provider latency itself must be charged. */
  delayMs = 400;
  A.define(Object.assign({}, base, {
    name: "t82-wall",
    budget: { maxSteps: 5, maxContinuations: 0, maxTokens: 1000000, maxWallMs: 120 },
  }));
  const started = Date.now();
  const rw = await A.run("t82-wall", "hi", {});
  const elapsed = Date.now() - started;
  ok("a wall ceiling stops with budget_wall", rw.stopped === "budget_wall");
  ok("the wall stop saw real elapsed time", elapsed >= 100 && !!rw.usage && rw.usage.wallMs >= 0);

  sofuu.ai.stream = orig;
  done("T8.2 agent budget");
})().catch(function (e) {
  console.error("T8.2 agent budget: FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
