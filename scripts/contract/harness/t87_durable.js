// t87_durable.js — T8.7 / AGP-033: the append-only effect journal.
//
// Proves: intent → committed / aborted records, a crash-shaped intent from a
// REAL second process (it exits before committing), fail-closed reconciliation
// of an unverifiable effect, replay from the journal, and durable timers.
//
// The child process is real; it is not an inference test (no model involved).
//
// RESOURCE: real: a child process and local files; timers BLOCKED without state
//
// Run: ./sofuu run scripts/contract/harness/t87_durable.js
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
async function acode(fn, want, label) {
  try { await fn(); ok(label + " (no throw)", false); }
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

(async function () {
  const A = sofuu.agent;
  const E = A.effects;
  ok("the effects API is exported", !!(E && E.intent && E.commit && E.read && E.reconcile && E.replay));

  const OTHER = "ar-contract-t87-" + (Date.now() % 100000);
  const base = ".sofuu/contract-t87-" + OTHER;
  try { await sofuu.fs.mkdir(base, { recursive: true }); } catch (_) {}
  let redirected = false;
  try {
    const prev = process.env.SOFUU_PROJECT;
    process.env.SOFUU_PROJECT = base;
    redirected = String(process.env.SOFUU_PROJECT) === base;
    if (!redirected && prev !== undefined) process.env.SOFUU_PROJECT = prev;
  } catch (_) { redirected = false; }
  ok("the harness can redirect the project root for the journal", redirected);

  ok("hash is stable for identical arguments", E.hash("t", { a: 1, b: [2] }) === E.hash("t", { a: 1, b: [2] }));
  ok("hash changes with the tool", E.hash("t", { a: 1 }) !== E.hash("u", { a: 1 }));
  ok("hash changes with the arguments", E.hash("t", { a: 1 }) !== E.hash("t", { a: 2 }));

  // ── basic journal ────────────────────────────────────────────────
  const runId = "t87-basic";
  ok("a fresh run has an empty journal", (await E.read(runId)).records.length === 0);
  await E.intent(runId, { effectId: "e1", tool: "write_file", argsHash: "h1", stepId: "1" });
  await E.commit(runId, { effectId: "e1", tool: "write_file", resultRef: "r1" });
  await E.intent(runId, { effectId: "e2", tool: "bash", argsHash: "h2", stepId: "2" });
  await E.abort(runId, { effectId: "e2", tool: "bash", error: "E_TIMEOUT" });
  await E.intent(runId, { effectId: "e3", tool: "bash", argsHash: "h3", stepId: "3" });

  const j = await E.read(runId);
  ok("all five records are read back", j.records.length === 5);
  ok("the committed effect is not unknown", j.unknown.length === 1 && j.unknown[0].effectId === "e3");
  ok("the aborted effect is not unknown", !j.unknown.some((u) => u.effectId === "e2"));
  ok("the commit is indexed by effect id", j.byEffect.e1.commit && j.byEffect.e1.commit.resultRef === "r1");
  ok("the journal has a persistent store", j.path.endsWith("/runtime.sqlite3")
    || j.path.indexOf(runId) >= 0);

  // ── reconcile ────────────────────────────────────────────────────
  await acode(() => E.reconcile(runId, {}), "E_EFFECT_UNKNOWN",
    "an unverifiable intent fails closed with E_EFFECT_UNKNOWN");
  const afterFail = await E.read(runId);
  ok("a failed reconcile does not invent a commit", afterFail.unknown.length === 1);
  const rec = await E.reconcile(runId, {
    e3: (intent) => ({ status: "committed", resultRef: "r3", tool: intent.tool }),
  });
  ok("a resolver commits the effect", rec.resolved.length === 1 && rec.resolved[0].effectId === "e3");
  const afterOk = await E.read(runId);
  ok("the reconciled commit is durable", afterOk.unknown.length === 0 && !!afterOk.byEffect.e3.commit);

  const abortRun = "t87-abort";
  await E.intent(abortRun, { effectId: "x1", tool: "bash" });
  await E.reconcile(abortRun, { x1: () => ({ status: "aborted", error: "not applied" }) });
  const ab = await E.read(abortRun);
  ok("each run exposes only its own journal records",
    !ab.byEffect.e1 && !(await E.read(runId)).byEffect.x1);
  ok("a resolver can declare an effect not applied", !!ab.byEffect.x1.abort && ab.unknown.length === 0);

  // ── replay ───────────────────────────────────────────────────────
  const replay = await E.replay(runId, {});
  ok("replay lists every committed effect", replay.steps.length === 2 &&
     replay.steps.some((x) => x.effectId === "e1") && replay.steps.some((x) => x.effectId === "e3"));
  ok("replay reports no unknown effects", replay.unknown.length === 0);
  const calls = [];
  const withExec = await E.replay(runId, { execute: (s) => { calls.push(s.effectId); return "ran:" + s.effectId; } });
  ok("replay executes through the supplied callback", calls.length === 2 && calls[1] === "e3");
  ok("replay returns the callback result", withExec.steps[1].replayed === "ran:e3");
  const fromNone = await E.replay(runId, { fromStep: "3" });
  ok("fromStep skips earlier effects", fromNone.steps.length === 1);

  // ── a REAL crash-shaped record from another process ──────────────
  const markerPath = String(process.cwd()).replace(/\/+$/, "") + "/" + base + "/edited-once.txt";
  const childSrc = [
    "'use strict';",
    "const runId = '" + runId + "';",
    "(async function () {",
    "  await sofuu.agent.effects.intent(runId, { effectId: 'crash1', tool: 'write_file', argsHash: 'ch', stepId: '9' });",
    "  await sofuu.fs.appendFile('" + markerPath + "', 'EFFECT\\n');",
    "  await sofuu.agent.effects.intent(runId, { effectId: 'crash2', tool: 'bash', argsHash: 'cb', stepId: '10' });",
    "  process.exit(9);   /* the crash: both intents, neither committed */",
    "})();",
  ].join("\n");
  const childPath = base + "/child.js";
  await sofuu.fs.writeFile(childPath, childSrc);
  const bin = (function () { try { return process.env.SOFUU_BIN || "./sofuu"; } catch (_) { return "./sofuu"; } })();
  let childCode = null;
  try {
    childCode = await new Promise(function (resolve, reject) {
      try {
        sofuu.spawn({
          command: bin, args: ["run", childPath],
          env: { SOFUU_PROJECT: base, SOFUU_ALLOW_LOOPBACK: "1" },
          onStdout: function () {}, onStderr: function () {},
          onExit: function (c) { resolve(c); },
        });
      } catch (eSp) { reject(eSp); }
    });
  } catch (eSp) { childCode = "spawn-error:" + String((eSp && eSp.message) || eSp); }
  ok("the child process ran and exited with the crash code", childCode === 9);

  const crash = await E.read(runId);
  ok("both child intents reached the journal", !!crash.byEffect.crash1 && !!crash.byEffect.crash2);
  ok("the crashed effects are unknown", crash.unknown.length === 2);
  let marker = "";
  try { marker = String(await sofuu.fs.readFile(markerPath, "utf8")); } catch (_) { marker = ""; }
  ok("the crashed tool did perform its side effect exactly once",
     marker.split("\n").filter((l) => l === "EFFECT").length === 1);

  // The marker is the tool's query: present → committed; absent → refuse.
  await acode(() => E.reconcile(runId, {
    crash1: (i) => (marker.indexOf("EFFECT") >= 0 ? { status: "committed", resultRef: "marker" } : null),
    crash2: () => null,
  }), "E_EFFECT_UNKNOWN", "a half-reconcilable crash still fails closed");
  const partial = await E.read(runId);
  ok("the verified effect was committed", !!partial.byEffect.crash1.commit);
  ok("the unverifiable effect was not", !partial.byEffect.crash2.commit && partial.unknown.length === 1);
  await E.reconcile(runId, { crash2: () => ({ status: "aborted", error: "never applied" }) });
  const settled = await E.read(runId);
  ok("the journal ends with no unknown effects", settled.unknown.length === 0);
  ok("exactly one side effect is on disk", String(await sofuu.fs.readFile(markerPath, "utf8"))
     .split("\n").filter((l) => l === "EFFECT").length === 1);

  // ── durable timers ───────────────────────────────────────────────
  if (!sofuu.agent.timers || !sofuu.state || typeof sofuu.state.open !== "function") {
    blocked("durable timers", "sofuu.state is unavailable in this build");
  } else {
    const T = sofuu.agent.timers;
    const name = "t87-" + OTHER;
    T.set(name, Date.now() - 1000, { kind: "noop" });
    ok("a due timer is listed", T.list().some((t) => t.name === name));
    ok("a due timer fires", (T.fire(name) || {}).name === name);
    ok("a fired timer is removed", !T.list().some((t) => t.name === name));
    T.set(name + "-future", Date.now() + 60000, null);
    ok("a future timer does not fire", T.fire(name + "-future") === null);
    ok("a cancelled timer is removed", T.cancel(name + "-future") === true);
  }

  done("DURABLE EXECUTION (T8.7)");
})().catch(function (e) {
  console.error("DURABLE EXECUTION (T8.7): FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
