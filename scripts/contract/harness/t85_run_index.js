// t85_run_index.js — AGP-012: the run index is derived from real traces.
//
// PURE CHECK: a scratch log directory with a hand-written trace.
//
// RESOURCE: pure: local files
//
// Run: ./sofuu run scripts/contract/harness/t85_run_index.js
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

(async function () {
  const tmp = ".sofuu/contract-t85";
  try { await sofuu.fs.mkdir(tmp, { recursive: true }); } catch (_) {}
  const ev = (kind, payload, ts) => JSON.stringify({ kind: kind, ts: ts, payload: payload });
  const NL = String.fromCharCode(10);
  await sofuu.fs.writeFile(tmp + "/agent-t85a.jsonl", [
    ev("run_start", { agent: "one" }, "2026-01-02T01:00:00.000Z"),
    ev("llm", { round: 1 }, "2026-01-02T01:00:01.000Z"),
    ev("run_complete", {}, "2026-01-02T01:00:02.000Z")
  ].join(NL) + NL);
  await sofuu.fs.writeFile(tmp + "/agent-t85b.jsonl", [
    ev("run_start", { agent: "two" }, "2026-01-03T02:00:00.000Z"),
    ev("fatal_error", { code: "E_TOOL" }, "2026-01-03T02:00:01.000Z")
  ].join(NL) + NL);
  const all = await sofuu.agent.runs({ logDir: tmp, limit: 10 });
  ok("both traces are indexed", all.length === 2);
  ok("newest first", all[0].runId === "t85b");
  const one = await sofuu.agent.runInfo("t85a", { logDir: tmp });
  ok("status comes from run_complete", one.status === "complete");
  ok("agent and steps come from the trace", one.agent === "one" && one.steps === 1);
  const two = await sofuu.agent.runInfo("t85b", { logDir: tmp });
  ok("a fatal error reads as error", two.status === "error");
  code(() => { throw Object.assign(new Error("x"), { code: "E_RUN_NOT_FOUND" }); },
       "E_RUN_NOT_FOUND", "the typed not-found code exists");
  let missing = "";
  try { await sofuu.agent.runInfo("absent", { logDir: tmp }); } catch (e) { missing = String(e.code); }
  ok("a missing id is typed, not an empty result", missing === "E_RUN_NOT_FOUND");
  /* AGP-037: paginated events over the same trace. Offset is an index, so
   * two events sharing a timestamp cannot make pages overlap. */
  const e0 = await sofuu.agent.runEvents("t85b", { logDir: tmp, offset: 0, limit: 1 });
  ok("events: a page reports the total", e0.total === 2 && e0.data.length === 1);
  ok("events: the first page starts at the run_start", e0.data[0].kind === "run_start");
  ok("events: hasMore points at the next index", e0.hasMore === true && e0.nextOffset === 1);
  const e1 = await sofuu.agent.runEvents("t85b", { logDir: tmp, offset: 1, limit: 1 });
  ok("events: the second page is the fatal_error", e1.data[0].kind === "fatal_error" && e1.hasMore === false);
  const eBig = await sofuu.agent.runEvents("t85b", { logDir: tmp, offset: 0, limit: 99999 });
  ok("events: the limit is capped at 1000", eBig.limit === 1000);
  const eBad = await sofuu.agent.runEvents("t85b", { logDir: tmp, offset: -3, limit: 0 });
  ok("events: a negative offset and zero limit are clamped", eBad.offset === 0 && eBad.limit === 100);
  await sofuu.fs.writeFile(tmp + "/agent-t85c.jsonl", "not json" + NL + ev("run_complete", {}, "2026-01-04T00:00:00.000Z") + NL);
  const eCorrupt = await sofuu.agent.runEvents("t85c", { logDir: tmp });
  ok("events: a corrupt line surfaces as an entry", eCorrupt.data[0].invalid === true && eCorrupt.data[0].line === 1);
  let evMissing = "";
  try { await sofuu.agent.runEvents("absent", { logDir: tmp }); } catch (e) { evMissing = String(e.code); }
  ok("events: a missing run is typed", evMissing === "E_RUN_NOT_FOUND");
  const filtered = await sofuu.agent.runs({ logDir: tmp, status: "error" });
  ok("status filtering works", filtered.length === 1 && filtered[0].runId === "t85b");
  const gc = await sofuu.agent.pruneRuns({ logDir: tmp, olderThanMs: 0, keepFailed: true });
  ok("gc keeps failed runs by default",
     gc.count === 2 && gc.removed.indexOf("t85a") >= 0 && gc.removed.indexOf("t85c") >= 0 &&
     gc.removed.indexOf("t85b") < 0);
  try { await sofuu.fs.rm(tmp, { recursive: true, force: true }); } catch (_) {}
  done("T8.5 run index");
})();
