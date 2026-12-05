// t810_parity.js — AGP-013/T8.10: the agent run surface answers the same
// question on JS, CLI, HTTP and the C ABI.
//
// REAL CHECK: the built binary answers on three surfaces and the shipped C ABI
// library answers through python3's ctlfds (the same dlopen+dlsym path a host
// takes). All four read the SAME hand-written trace in a throwaway project and
// the SAME `{"tools":{"deny":["bash"]}}` policy object. No model is involved;
// this is surface parity, not inference.
//
// RESOURCE: real: the built binary on JS/CLI/HTTP plus libsofuu through dlopen; a hand-written trace
//
// Run: ./sofuu run scripts/contract/harness/t810_parity.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG: t810 overran 120 s"); process.exit(1); }, 120000);

const R = { passed: 0, failed: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function blocked(message) {
  console.log("BLOCKED: " + message);
  process.exit(2);
}
function done() {
  if (R.failed) { console.error("T8.10 surface parity: FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log("T8.10 surface parity: OK (" + R.passed + " checks)");
  process.exit(0);
}
const P = (s) => JSON.parse(s);

function sh(cmd) {
  return new Promise(function (resolve) {
    let out = "", err = "", code = -1;
    sofuu.spawn({
      command: "/bin/sh", args: ["-c", cmd],
      onStdout: function (c) { out += String(c); },
      onStderr: function (c) { err += String(c); },
      onExit: function (c) { code = c; resolve({ code: code, out: out, err: err }); },
    });
  });
}
function run(cmd, args, opts) {
  opts = opts || {};
  return new Promise(function (resolve) {
    let out = "", err = "", code = -1;
    sofuu.spawn({
      command: cmd, args: args, cwd: opts.cwd, env: opts.env,
      onStdout: function (c) { out += String(c); },
      onStderr: function (c) { err += String(c); },
      onExit: function (c) { code = c; resolve({ code: code, out: out, err: err }); },
    });
  });
}

(async function () {
  let BIN = String((process.argv && process.argv[0]) || process.env.SOFUU_BIN || "./sofuu");
  /* argv[0] is `./sofuu`, relative to the repo root; every child below runs
   * with cwd=<throwaway project>, so the binary must be absolute. */
  if (BIN.charAt(0) !== "/") BIN = String(process.cwd()).replace(/\/+$/, "") + "/" + BIN.replace(/^\.\//, "");
  const root = "/tmp/sofuu-t810-" + Date.now().toString(36);
  const home = root + "/home";
  const proj = root + "/proj";
  const policy = { tools: { deny: ["bash"] } };
  const policyJson = JSON.stringify(policy);

  sofuu.fs.mkdir(home + "/.sofuu/agents", { recursive: true });
  sofuu.fs.mkdir(proj + "/.sofuu/logs", { recursive: true });
  sofuu.fs.mkdir(proj + "/.sofuu/brain", { recursive: true });
  sofuu.fs.writeFile(proj + "/.sofuu/logs/agent-arpar1.jsonl",
    '{"kind":"run_start","ts":"2026-01-02T01:00:00.000Z","payload":{"agent":"parity-one"}}\n' +
    '{"kind":"llm","ts":"2026-01-02T01:00:01.000Z","payload":{"round":1}}\n' +
    '{"kind":"run_complete","ts":"2026-01-02T01:00:02.000Z","payload":{}}\n');
  /* serve loads the PROJECT policy from its cwd; the CLI takes --policy; the
   * JS harness sets it in-process; the C ABI receives it in the config. */
  sofuu.fs.writeFile(proj + "/.sofuu/policy.json", policyJson);
  sofuu.fs.writeFile(home + "/policy.json", policyJson);

  /* ── 1. JS surface ───────────────────────────────────────────────────── */
  sofuu.fs.writeFile(root + "/js_surface.js",
    "(async function () {\n" +
    "  try { sofuu.policy.set(" + JSON.stringify(policyJson) + "); } catch (e) {}\n" +
    "  var runs = await sofuu.agent.runs({ limit: 10 });\n" +
    "  var d = JSON.parse(sofuu.policy.evaluate({ op: 'tool.run', tool: 'bash' }));\n" +
    "  process.stdout.write('T810 ' + JSON.stringify({ runId: runs[0] && runs[0].runId,\n" +
    "    decision: d.decision, rule: d.rule }) + '\\n');\n" +
    "  process.exit(0);\n" +
    "})().catch(function (e) { console.error(String((e && e.stack) || e)); process.exit(1); });\n");
  const js = await run(BIN, ["run", root + "/js_surface.js"],
    { cwd: proj, env: { HOME: home, SOFUU_PROJECT: proj } });
  let jsRes = null;
  try { jsRes = P(String(js.out).split("\n").filter(function (l) { return l.indexOf("T810 ") === 0; })[0].slice(5)); } catch (e) {}
  ok("JS: the run index lists the hand-written trace", js.code === 0 && jsRes && jsRes.runId === "arpar1");
  ok("JS: the tool-run decision is deny with the same rule",
    jsRes && jsRes.decision === "deny" && jsRes.rule === "R7.6/tools.deny");

  /* ── 2. CLI surface ──────────────────────────────────────────────────── */
  const cliRuns = await run(BIN, ["runs", "list", "--json"],
    { cwd: proj, env: { HOME: home, SOFUU_PROJECT: proj } });
  let cliList = null;
  try { cliList = P(String(cliRuns.out).trim()); } catch (e) {}
  ok("CLI: `runs list --json` lists the same trace",
    cliRuns.code === 0 && Array.isArray(cliList) && cliList[0] && cliList[0].runId === "arpar1");
  const cliWhy = await run(BIN, ["policy", "why", "tool.run", "tool=bash",
    "--policy", home + "/policy.json", "--json"],
    { cwd: proj, env: { HOME: home, SOFUU_PROJECT: proj } });
  let cliDec = null;
  try {
    const lines = String(cliWhy.out).trim().split("\n");
    cliDec = P(lines[lines.length - 1]);
  } catch (e) {}
  ok("CLI: the tool-run decision is the same deny and rule",
    cliWhy.code === 0 && cliDec && cliDec.decision === "deny" && cliDec.rule === "R7.6/tools.deny");

  /* ── 3. HTTP surface ─────────────────────────────────────────────────── */
  const port = 27000 + Math.floor(Math.random() * 9000);
  const token = "t810-token-" + Date.now().toString(36);
  const srv = sofuu.spawn({
    command: BIN,
    args: ["serve", "--port", String(port), "--host", "127.0.0.1", "--token", token,
           "--brain", home + "/.sofuu/brain/parity.qtsq"],
    cwd: proj, env: { HOME: home, SOFUU_PROJECT: proj },
    onStdout: function () {}, onStderr: function () {}, onExit: function () {},
  });
  const base = "http://127.0.0.1:" + port;
  let up = false;
  for (let i = 0; i < 50 && !up; i++) {
    await new Promise(function (r) { setTimeout(r, 200); });
    const probe = await sh("/usr/bin/curl -s -S -m 2 " + base + "/healthz");
    up = probe.code === 0 && String(probe.out).indexOf('"status":"ok"') >= 0;
  }
  ok("HTTP: serve came up on the throwaway project", up);
  if (up) {
    const idx = await sh("/usr/bin/curl -s -S -m 10 -H " + JSON.stringify("Authorization: Bearer " + token) + " " + base + "/v1/agent/runs");
    let httpIdx = null;
    try { httpIdx = P(String(idx.out).trim()); } catch (e) {}
    ok("HTTP: GET /v1/agent/runs lists the same trace",
      idx.code === 0 && httpIdx && Array.isArray(httpIdx.data) &&
      httpIdx.data[0] && httpIdx.data[0].runId === "arpar1");
    const tools = await sh("/usr/bin/curl -s -S -m 10 -H " + JSON.stringify("Authorization: Bearer " + token) + " " + base + "/v1/tools");
    let inv = null;
    try { inv = P(String(tools.out).trim()); } catch (e) {}
    const bash = inv && Array.isArray(inv.data) ? inv.data.filter(function (t) { return t.name === "bash"; })[0] : null;
    ok("HTTP: GET /v1/tools reports the same deny and rule for bash",
      !!bash && bash.policy && bash.policy.allowed === false && bash.policy.rule === "R7.6/tools.deny");
  }
  try { srv.kill && srv.kill(); } catch (e) {}
  await new Promise(function (r) { setTimeout(r, 300); });

  /* ── 4. C ABI surface ────────────────────────────────────────────────── */
  const candidates = ["target/release/libsofuu_capi.dylib", "target/release/libsofuu_capi.so",
                      "dist/libsofuu.dylib", "dist/libsofuu.so"];
  let lib = "";
  for (let i = 0; i < candidates.length; i++) {
    if (sofuu.fs.existsSync(candidates[i])) { lib = candidates[i]; break; }
  }
  if (!lib) blocked("no C ABI library (target/release/libsofuu_capi.* or dist/libsofuu.*)");
  if (lib.charAt(0) !== "/") lib = String(process.cwd()).replace(/\/+$/, "") + "/" + lib;
  const py = await sh("command -v python3 2>/dev/null || echo none");
  const pyBin = String(py.out).trim().split("\n").pop();
  if (!pyBin || pyBin === "none") blocked("python3 is required for the C ABI leg");

  const pySrc = [
    "import ctypes, json, os, sys",
    "lib = ctypes.CDLL(os.path.abspath(sys.argv[1]))",
    "lib.sofuu_rt_new.restype = ctypes.c_void_p",
    "lib.sofuu_rt_new.argtypes = [ctypes.c_char_p]",
    "lib.sofuu_rt_call.restype = ctypes.c_int",
    "lib.sofuu_rt_call.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]",
    "lib.sofuu_free.argtypes = [ctypes.c_void_p]",
    "lib.sofuu_rt_free.argtypes = [ctypes.c_void_p]",
    "def call(rt, method, args):",
    "    out = ctypes.c_void_p()",
    "    rc = lib.sofuu_rt_call(rt, method.encode(), json.dumps(args).encode(), ctypes.byref(out))",
    "    raw = ctypes.string_at(out).decode() if out else ''",
    "    if out: lib.sofuu_free(out)",
    "    return rc, json.loads(raw) if raw else None",
    "rt = lib.sofuu_rt_new(json.dumps({'policy': json.loads(sys.argv[3])}).encode())",
    "if not rt:",
    "    print(json.dumps({'error': 'sofuu_rt_new returned NULL'})); raise SystemExit(0)",
    "rc1, env1 = call(rt, 'policy.evaluate', {'op': 'tool.run', 'tool': 'bash'})",
    "decision = json.loads(env1['result']) if env1 and isinstance(env1.get('result'), str) else (env1 or {}).get('result')",
    "rc2, env2 = call(rt, 'agent.runs', {'limit': 10})",
    "rc3, env3 = call(rt, 'agent.resolveApproval', {'id': 't810-bogus', 'allow': True})",
    "runs = env2.get('result') if env2 and env2.get('ok') else None",
    "print(json.dumps({'runId': runs[0]['runId'] if runs else None,",
    "  'decision': decision.get('decision') if isinstance(decision, dict) else None,",
    "  'rule': decision.get('rule') if isinstance(decision, dict) else None,",
    "  'approvalOk': env3.get('result', {}).get('ok') if env3 and env3.get('ok') else None,",
    "  'approvalError': env3.get('result', {}).get('error') if env3 and env3.get('ok') else None}))",
    "lib.sofuu_rt_free(rt)",
  ].join("\n");
  sofuu.fs.writeFile(root + "/cabi_probe.py", pySrc + "\n");
  const cabi = await run(pyBin, [root + "/cabi_probe.py", lib, proj, policyJson],
    { cwd: proj, env: { HOME: home, SOFUU_PROJECT: proj } });
  let cRes = null;
  try { cRes = P(String(cabi.out).trim()); } catch (e) {
    console.error("  C ABI probe output: " + String(cabi.out).slice(0, 400));
    console.error("  C ABI probe stderr: " + String(cabi.err).slice(0, 400));
  }
  ok("C ABI: agent.runs lists the same trace", cabi.code === 0 && cRes && cRes.runId === "arpar1");
  ok("C ABI: the tool-run decision is the same deny and rule",
    cRes && cRes.decision === "deny" && cRes.rule === "R7.6/tools.deny");
  ok("C ABI: agent.resolveApproval refuses an unknown id without throwing",
    cRes && cRes.approvalOk === false && String(cRes.approvalError || "").length > 0);

  try { sofuu.fs.rm(root, { recursive: true, force: true }); } catch (e) {}
  done();
})().catch(function (e) {
  console.error("T8.10 surface parity: FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
