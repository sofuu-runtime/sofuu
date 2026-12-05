// t814_eval_score.js — AGP-016: the eval harness scorers.
//
// PURE CHECK: scoring only; no run is started.
//
// RESOURCE: pure: scorer arithmetic
//
// Run: ./sofuu run scripts/contract/harness/t810_eval_score.js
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
  const res = { answer: "the answer is 42", steps: 2, trace: [{ type: "tool", name: "grep" }] };
  ok("exact scores a match", A.scoreCase(res, { exact: "the answer is 42" }) === null);
  ok("exact reports a miss", A.scoreCase(res, { exact: "41" }) !== null);
  ok("contains scores a match", A.scoreCase(res, { contains: "42" }) === null);
  ok("regex scores a match", A.scoreCase(res, { regex: "answer\\s+is" }) === null);
  ok("schema scores valid JSON", A.scoreCase({ answer: '{"n":1}' }, { schema: { required: ["n"], properties: { n: { type: "number" } } } }) === null);
  ok("schema reports invalid JSON", A.scoreCase({ answer: "nope" }, { schema: { required: ["n"] } }) !== null);
  ok("a tool expectation reads the trace", A.scoreCase(res, { tools: ["grep"] }) === null);
  ok("a missing tool is reported", A.scoreCase(res, { tools: ["bash"] }) !== null);
  ok("a case with no expectation is INVALID, never a pass",
     String(A.scoreCase(res, {})).indexOf("INVALID:") === 0);
  code(function () { sofuu.tools.validateArgs({ pattern: "(a+)+$" }, "aaa"); },
       "E_SCHEMA_REGEX", "an unbounded regex is refused by the shared compiler");
  done("T8.14 eval scorers");
})();
