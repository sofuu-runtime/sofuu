// t823_handoff.js — AGP-031: the handoff state machine.
//
// PURE CHECK: cycle and depth refusal without a provider. The executor is the
// same plan applied to a child run; no model is contacted here.
//
// RESOURCE: pure: in-process planning
//
// Run: ./sofuu run scripts/contract/harness/t823_handoff.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 20000);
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

(function () {
  const H = sofuu.agent.handoffPlan;
  ok("the planner is exported", typeof H === "function");
  const go = H({ from: "parent", to: "child", reason: "specialist", chain: [], maxDepth: 3 });
  ok("a valid handoff names both agents", go.ok === true && go.from === "parent" && go.to === "child");
  ok("the chain grows by one", go.chain.length === 1 && go.chain[0] === "child");
  ok("the depth is reported", go.depth === 1);
  const cyc = H({ from: "a", to: "b", chain: ["b"], maxDepth: 3 });
  ok("a cycle is refused", cyc.ok === false && cyc.code === "E_HANDOFF_CYCLE");
  const deep = H({ from: "a", to: "b", chain: ["x", "y"], maxDepth: 2 });
  ok("a chain at maxDepth is refused", deep.ok === false && deep.code === "E_BUDGET_DEPTH");
  const none = H({ from: "a", to: "", chain: [], maxDepth: 3 });
  ok("a missing target is refused", none.ok === false && none.code === "E_HANDOFF_INVALID");
  const zero = H({ from: "a", to: "b", chain: [], maxDepth: 0 });
  ok("maxDepth 0 refuses the transfer", zero.ok === false && zero.code === "E_BUDGET_DEPTH");
  done("T8.23 handoff");
})();
