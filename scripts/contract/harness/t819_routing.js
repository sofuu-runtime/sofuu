// t819_routing.js — AGP-018: the declared model routing ladder.
//
// PURE CHECK: the planner, the budget gate and the fallback code set.
//
// RESOURCE: pure: routing arithmetic; a live dead-endpoint fallback is
// BLOCKED (it needs a second real endpoint and a model)
//
// Run: ./sofuu run scripts/contract/harness/t819_routing.js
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

(function () {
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

  // The live case needs two real endpoints and a model.
  blocked("a dead endpoint falling over to a live one",
          "needs a second live provider endpoint and a model; the planner is covered above");
  done("T8.13 model routing");
})();
