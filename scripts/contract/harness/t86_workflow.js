// t86_workflow.js — T8.6 / AGP-032: the deterministic workflow (DAG) engine.
//
// Validates ordering, references, retries, timeouts, skips, cycle refusal and
// resume from a persisted step cursor. Tools are local closures (no model, no
// network), so every assertion is about the scheduler, not inference.
//
// RESOURCE: pure: in-process tools and an in-memory state store
//
// Run: ./sofuu run scripts/contract/harness/t86_workflow.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 20000);
const R = { passed: 0, failed: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function code(fn, want, label) {
  try { const r = fn(); ok(label + " (no throw)", false); return r; }
  catch (e) { ok(label, String(e && e.code) === want); return null; }
}
function done(name) {
  if (R.failed) { console.error(name + ": FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log(name + ": OK (" + R.passed + " checks)");
  process.exit(0);
}
function memStore() {
  const m = new Map();
  return { get: (k) => (m.has(k) ? m.get(k) : null), set: (k, v) => { m.set(k, v); return true; } };
}

(async function () {
  const W = sofuu.agent.workflow;
  ok("the workflow API is exported", !!(W && typeof W.define === "function" && typeof W.run === "function"));

  // ── validation ────────────────────────────────────────────────────
  const noName = W.validate({ steps: [{ id: "a", tool: "t" }] });
  ok("a spec without a name is refused", noName.ok === false);
  const dup = W.validate({ name: "d", steps: [{ id: "a", tool: "t" }, { id: "a", tool: "t" }] });
  ok("duplicate ids are refused", dup.ok === false && dup.errors.join(" ").indexOf("duplicate") >= 0);
  const both = W.validate({ name: "b", steps: [{ id: "a", tool: "t", agent: "x" }] });
  ok("a step with both tool and agent is refused", both.ok === false);
  const neither = W.validate({ name: "n", steps: [{ id: "a" }] });
  ok("a step with neither tool nor agent is refused", neither.ok === false);
  const unknown = W.validate({ name: "u", steps: [{ id: "a", tool: "t", input: { from: "ghost.x" } }] });
  ok("an unknown reference is refused", unknown.ok === false && unknown.errors.join(" ").indexOf("ghost") >= 0);
  const cycle = W.validate({ name: "c", steps: [
    { id: "a", tool: "t", input: { from: "b.x" } },
    { id: "b", tool: "t", input: { from: "a.x" } },
  ] });
  ok("a cycle is refused", cycle.ok === false && /cycle/i.test(cycle.errors.join(" ")));
  const self = W.validate({ name: "s", steps: [{ id: "a", tool: "t", input: { from: "a.x" } }] });
  ok("a self-reference is refused", self.ok === false);
  code(function () {
    W.define({ name: "bad", steps: [{ id: "a", tool: "t" }, { id: "b", tool: "t", input: { from: "nope.x" } }] });
  }, "E_WORKFLOW_INVALID", "define refuses an invalid graph with E_WORKFLOW_INVALID");

  // ── ordering, parallelism, references ─────────────────────────────
  const seen = [];
  let running = 0, maxRunning = 0;
  async function par(name, ms) {
    running++; maxRunning = Math.max(maxRunning, running);
    await new Promise((r) => setTimeout(r, ms));
    running--;
    seen.push(name);
    return name + "-out";
  }
  const base = W.define({
    name: "diamond",
    steps: [
      { id: "left", tool: "par", input: { name: "left", ms: 20 } },
      { id: "right", tool: "par", input: { name: "right", ms: 20 } },
      { id: "join", tool: "join", input: { a: { from: "left" }, b: { from: "right" } } },
    ],
  });
  ok("define returns the level plan", Array.isArray(base.plan.levels) && base.plan.levels.length === 2);
  ok("the two roots share one level", base.plan.levels[0].length === 2 && base.plan.levels[1][0] === "join");

  const run1 = await W.run(base, {
    runId: "wf-diamond",
    store: memStore(),
    tools: {
      par: (a) => par(a.name, a.ms),
      join: (a) => {
        ok("the join receives both referenced outputs", a.a === "left-out" && a.b === "right-out");
        return "joined";
      },
    },
  });
  ok("the run completes", run1.status === "ok");
  ok("both roots ran before the join", seen.length === 2 && run1.output === "joined");
  ok("the roots ran concurrently", maxRunning === 2);
  ok("step records are keyed by id", run1.steps.left.ok && run1.steps.join.ok);
  ok("the trace carries workflow_step entries",
     run1.trace.filter((t) => t.kind === "workflow_step").length === 3);

  // A path reference selects one field of the output object.
  let picked = null;
  const fieldRun = await W.run(W.define({
    name: "field",
    steps: [
      { id: "a", tool: "obj" },
      { id: "b", tool: "take", input: { t: { from: "a.text" }, n: { from: "a.n" } } },
    ],
  }), {
    runId: "wf-field", store: memStore(),
    tools: {
      obj: () => ({ text: "hello", n: 7 }),
      take: (a) => { picked = a; return a.t + ":" + a.n; },
    },
  });
  ok("a field reference resolves both the value and its sibling",
     fieldRun.ok !== false && picked && picked.t === "hello" && picked.n === 7);
  ok("the last declared step supplies the run output", fieldRun.output === "hello:7");

  // ── retries ──────────────────────────────────────────────────────
  let attempts = 0;
  const retryRun = await W.run(W.define({
    name: "retry",
    steps: [{ id: "flaky", tool: "flaky", retry: { max: 2 } }],
  }), {
    runId: "wf-retry", store: memStore(),
    tools: { flaky: () => { attempts++; if (attempts < 3) throw new Error("not yet"); return "third"; } },
  });
  ok("a retrying step succeeds on its third attempt", retryRun.status === "ok" && attempts === 3);
  ok("the attempts are recorded", retryRun.steps.flaky.attempts === 3);

  let never = 0;
  const failRun = await W.run(W.define({
    name: "fail",
    steps: [{ id: "x", tool: "boom" }, { id: "y", tool: "after", input: { from: "x" } }],
  }), { runId: "wf-fail", store: memStore(), tools: { boom: () => { never++; throw new Error("nope"); }, after: () => "no" } });
  ok("a failed step fails the run", failRun.status === "failed" && failRun.steps.x.ok === false);
  ok("the dependent step is blocked, not run", failRun.steps.y.blocked === true && never === 1);

  // ── timeout ──────────────────────────────────────────────────────
  const toRun = await W.run(W.define({
    name: "to", steps: [{ id: "slow", tool: "slow", timeoutMs: 40 }],
  }), { runId: "wf-timeout", store: memStore(), tools: { slow: () => new Promise(() => {}) } });
  ok("a step timeout is a typed failure",
     toRun.status === "failed" && toRun.steps.slow.code === "E_WORKFLOW_TIMEOUT");

  // ── when/skip ────────────────────────────────────────────────────
  let skippedRan = false, ranOk = false;
  const skipRun = await W.run(W.define({
    name: "skip",
    steps: [
      { id: "a", tool: "ok" },
      { id: "b", tool: "yes", when: { step: "a", ok: false } },
      { id: "c", tool: "yes", when: { step: "a", ok: true } },
    ],
  }), { runId: "wf-skip", store: memStore(), tools: {
    ok: () => "fine",
    yes: () => { skippedRan = true; ranOk = true; return "ran"; },
  } });
  ok("a when predicate that does not match skips the step", skipRun.steps.b.skipped === true);
  ok("a matching when predicate runs the step", skipRun.steps.c.ok === true && ranOk);
  ok("the skipped step never executed", skipRun.steps.b.attempts === 0);

  // ── resume ───────────────────────────────────────────────────────
  const store = memStore();
  let aRuns = 0, bRuns = 0;
  const resumeSpec = {
    name: "resume",
    steps: [{ id: "a", tool: "a" }, { id: "b", tool: "b" }, { id: "c", tool: "c" }],
  };
  const first = await W.run(W.define(resumeSpec), {
    runId: "wf-resume", store,
    tools: {
      a: () => { aRuns++; return "A"; },
      b: () => { bRuns++; return "B"; },
      c: () => { throw new Error("interrupted"); },
    },
  });
  ok("the first attempt fails at the last step", first.status === "failed");
  const second = await W.run(W.define(resumeSpec), {
    runId: "wf-resume", store, resume: true,
    tools: {
      a: () => { aRuns++; return "A"; },
      b: () => { bRuns++; return "B"; },
      c: () => "C",
    },
  });
  ok("resume completes the graph", second.status === "ok" && second.output === "C");
  ok("completed steps are not re-executed", aRuns === 1 && bRuns === 1);
  ok("the resumed run keeps the prior step outputs", second.steps.a.output === "A");

  done("WORKFLOW (T8.6)");
})().catch(function (e) {
  console.error("WORKFLOW (T8.6): FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
