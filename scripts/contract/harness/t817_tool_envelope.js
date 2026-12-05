// t817_tool_envelope.js — AGP-015: one tool result envelope for every dispatcher.
//
// PURE CHECK: the normalizer plus one local read; no network.
//
// RESOURCE: pure: local files and in-process values
//
// Run: ./sofuu run scripts/contract/harness/t817_tool_envelope.js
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

(async function () {
  const E = sofuu.tools.envelope;

  const s = E("hello");
  ok("a legacy string becomes ok + text", s.ok === true && s.text === "hello");
  ok("the envelope always has meta", s.meta && typeof s.meta === "object");
  ok("a null result is a clean empty text", E(null).ok === true && E(null).text === "");

  const f = E({ ok: false, text: "bad input", error: { code: "E_INVALID_ARGS", message: "bad input" } });
  ok("a typed failure keeps ok:false", f.ok === false);
  ok("a typed failure keeps its code", f.error && f.error.code === "E_INVALID_ARGS");
  ok("a typed failure keeps its text", f.text === "bad input");
  const bare = E({ ok: false, text: "boom" });
  ok("a failure without an error object gets one", bare.error && bare.error.code === "E_TOOL");

  const d = E({ ok: true, text: "ran", data: { n: 1 } });
  ok("data survives", d.data && d.data.n === 1);
  ok("meta from the result survives", d.meta && typeof d.meta === "object");
  const withMeta = E({ ok: true, text: "x" }, { tool: "bash", durationMs: 12 });
  ok("caller meta is merged in", withMeta.meta.tool === "bash" && withMeta.meta.durationMs === 12);

  const m = E({ content: [{ type: "text", text: "from mcp" }], isError: false });
  ok("a raw MCP payload becomes text", m.ok === true && m.text === "from mcp");
  ok("the MCP block count rides in meta", m.meta.contentBlocks === 1);
  const me = E({ content: [{ type: "text", text: "nope" }], isError: true });
  ok("an MCP isError is a typed failure", me.ok === false && me.error && me.error.code === "E_TOOL");

  const o = E({ a: 1, b: [2] });
  ok("a bare object is JSON text, never [object Object]", o.text === '{"a":1,"b":[2]}');
  ok("a bare object is also data", o.data && o.data.a === 1);

  // The public entry: a real local read and a real missing file.
  const p = ".sofuu/contract-t812.txt";
  try { await sofuu.fs.mkdir(".sofuu", { recursive: true }); } catch (_) {}
  await sofuu.fs.writeFile(p, "envelope body\n");
  const real = await sofuu.tools.executeEnvelope("read_file", { path: p });
  ok("executeEnvelope wraps a real tool", real.ok === true && real.text.indexOf("envelope body") >= 0);
  ok("executeEnvelope names the tool in meta", real.meta && String(real.meta.tool) === "read_file");
  const missing = await sofuu.tools.executeEnvelope("read_file", { path: p + ".does-not-exist" });
  ok("a failed tool is ok:false, not a throw", missing.ok === false);
  ok("a failed tool carries a typed code", !!missing.error && String(missing.error.code).length > 0);
  try { await sofuu.fs.rm(p); } catch (_) {}
  done("T8.17 tool envelope");
})();
