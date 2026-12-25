// t83_approval_receipt.js — AGP-004: approval receipts are single-use capabilities.
//
// PURE CHECK: the in-process receipt table. No provider, no filesystem.
//
// RESOURCE: pure: receipt minting and consumption
//
// Run: ./sofuu run scripts/contract/harness/t83_approval_receipt.js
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
  const A = sofuu.agent;
  const args = { cmd: "echo hi", cwd: "/tmp" };
  const rec = A.mintApproval("bash", args, "t83");
  ok("a receipt names its tool and binds an args hash",
     rec.tool === "bash" && typeof rec.argsHash === "string" && rec.argsHash.length === 64);
  ok("a receipt has a bounded lifetime", rec.expiresAt - rec.issuedAt === 60000);
  ok("key order does not change the hash",
     A._approvalAllows("bash", { cwd: "/tmp", cmd: "echo hi" }) === true);
  ok("a consumed receipt cannot be replayed", A._approvalAllows("bash", args) === false);
  A.mintApproval("bash", args, "t83");
  ok("different args are refused", A._approvalAllows("bash", { cmd: "echo bye" }) === false);
  ok("a different tool is refused", A._approvalAllows("write_file", args) === false);
  ok("the untouched receipt still spends", A._approvalAllows("bash", args) === true);
  A.mintApproval("mcp_tool", { q: 1 }, "t83");
  ok("an MCP-shaped receipt spends the same way", A._approvalAllows("mcp_tool", { q: 1 }) === true);
  const st = A.approvalStats();
  ok("stats count minted, consumed, mismatched and refused",
     st.minted >= 3 && st.consumed >= 2 && st.mismatched >= 1 && st.refused >= 2);

  /* AGP-004 dev #7: a clashed MCP tool is exposed as `server__tool` and its
   * receipt is minted under that exposed name, while the MCP wire call
   * evaluates the raw tool name. The canonical identity must bridge them. */
  const setRes = JSON.parse(sofuu.policy.set(JSON.stringify({ approval: { mode: "always" } })));
  ok("approval.mode always installs", setRes.ok === true);
  const srv = sofuu.mcp.serve({ name: "srv" });
  srv.tool("bash", { description: "clash fixture" }, function (a) { return "ran:" + JSON.stringify(a); });
  const client = await sofuu.mcp.connect(srv, { transport: "direct" });
  const callArgs = { cmd: "echo hi" };
  let refusedBare = false;
  try { await client.call("tools/call", { name: "bash", arguments: callArgs }); }
  catch (e) { refusedBare = String(e && e.code) === "E_POLICY_APPROVAL_REQUIRED"; }
  ok("an ask verdict without a receipt is refused", refusedBare);

  A.mintApproval("srv__bash", callArgs, "t83-ns");
  const identity = { exposedName: "srv__bash", serverName: "srv", rawToolName: "bash" };
  let okRes = null;
  try {
    okRes = await client.call("tools/call", { name: "bash", arguments: callArgs }, { approvalIdentity: identity });
  } catch (e) { okRes = null; }
  ok("a server__tool receipt authorizes the raw MCP dispatch",
     !!(okRes && Array.isArray(okRes.content)));

  let refusedReplay = false;
  try { await client.call("tools/call", { name: "bash", arguments: callArgs }, { approvalIdentity: identity }); }
  catch (e) { refusedReplay = String(e && e.code) === "E_POLICY_APPROVAL_REQUIRED"; }
  ok("the namespaced receipt is single-use", refusedReplay);

  try { client.disconnect(); } catch (e) { /* direct transport teardown */ }
  sofuu.policy.set(JSON.stringify({}));
  done("T8.3 approval receipts");
})().catch(function (e) {
  console.error("T8.3 approval receipts: FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
