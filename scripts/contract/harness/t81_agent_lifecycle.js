// t81_agent_lifecycle.js — AGP-011: agent lifecycle (register/update/remove/describe).
//
// PURE CHECK: the registry and a scratch directory; no provider, no network.
//
// RESOURCE: pure: in-process registry plus a scratch agents directory
//
// Run: ./sofuu run scripts/contract/harness/t81_agent_lifecycle.js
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
  const dir = ".sofuu/contract-t81";
  try { await sofuu.fs.rm(dir, { recursive: true, force: true }); } catch (_) {}
  const d = { name: "life", system: "v1", tools: [], memory: "off" };
  const r1 = await sofuu.agent.register(d, { dir: dir });
  ok("register reports a version", r1.name === "life" && typeof r1.version === "string" && r1.version.length > 0);
  ok("register without source persists a declarative document",
     r1.persisted === true && r1.declarative === true);
  ok("the agent is listed", sofuu.agent.list().some((a) => a.name === "life"));
  await acode(function () { return sofuu.agent.register(d, { dir: dir }); }, "E_DUPLICATE_NAME", "a duplicate register is refused");
  const desc1 = sofuu.agent.describe("life");
  ok("describe carries no system text, only a hash and a size",
     desc1.systemBytes === 2 && typeof desc1.systemHash === "string" && desc1.system === undefined);
  const u = await sofuu.agent.update("life", { system: "v2 longer", guard: "mask" }, { dir: dir });
  ok("update bumps the version", u.version !== r1.version);
  ok("update applies the patch", sofuu.agent.describe("life").guard === "mask");
  ok("update keeps the name", sofuu.agent.describe("life").name === "life");
  ok("update persists declaratively when no source is supplied",
     u.persisted === true && u.declarative === true);
  /* AGP-011: the declarative document is on disk and loadDir restores one. */
  let docText = "";
  try { docText = String(await sofuu.fs.readFile(dir + "/life.agent.json")); } catch (_) {}
  ok("the declarative document persisted on disk",
     docText.indexOf('"life"') >= 0 && docText.indexOf('"mask"') >= 0);
  const docObj = JSON.parse(docText);
  docObj.name = "life_reloaded";
  try { await sofuu.fs.writeFile(dir + "/life_reloaded.agent.json", JSON.stringify(docObj)); } catch (_) {}
  const loaded = await sofuu.agent.loadDir(dir);
  ok("loadDir restores a declarative agent", loaded.loaded.indexOf("life_reloaded") >= 0);
  ok("the reloaded agent keeps its updated definition",
     sofuu.agent.describe("life_reloaded").guard === "mask" &&
     sofuu.agent.describe("life_reloaded").systemBytes === 9);
  await sofuu.agent.remove("life_reloaded", { dir: dir });
  code(function () { sofuu.agent.describe("nope"); }, "E_AGENT_NOT_FOUND", "describe refuses an unknown name");
  await acode(function () { return sofuu.agent.update("nope", {}); }, "E_AGENT_NOT_FOUND", "update refuses an unknown name");
  const rm = await sofuu.agent.remove("life", { dir: dir });
  ok("remove reports the removal", rm.removed === true);
  ok("the agent is gone from the list", !sofuu.agent.list().some((a) => a.name === "life"));
  await acode(function () { return sofuu.agent.remove("life"); }, "E_AGENT_NOT_FOUND", "a second remove is refused");
  try { await sofuu.fs.rm(dir, { recursive: true, force: true }); } catch (_) {}
  done("T8.1 agent lifecycle");
})();
