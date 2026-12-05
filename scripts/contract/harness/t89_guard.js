// t89_guard.js — AGP-036: guardrail detectors, masking and deny.
//
// PURE CHECK: text only.
//
// RESOURCE: pure: detector evaluation
//
// Run: ./sofuu run scripts/contract/harness/t87_guard.js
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
  const G = sofuu.agent.guard;
  const scan = G.scan("ada@example.com 4242 4242 4242 4242");
  ok("an email is found", scan.found.some((h) => h.id === "email"));
  ok("a Luhn-valid card is found", scan.found.some((h) => h.id === "payment-card"));
  ok("a Luhn-invalid number is not a card",
     G.scan("4242 4242 4242 4241").found.every((h) => h.id !== "payment-card"));
  ok("a private key is found",
     G.scan("-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----").found.some((h) => h.id === "private-key"));
  ok("an API key shape is found", G.scan("token sk-abcdefghijklmnopqrstuvwx").found.some((h) => h.id === "api-key"));
  ok("a home path is found", G.scan("open /Users/someone/notes.txt").found.some((h) => h.id === "home-path"));
  const m = G.apply("mail ada@example.com", { mode: "mask" });
  ok("mask removes the address", m.text.indexOf("ada@example.com") < 0);
  ok("mask leaves a named marker", m.text.indexOf("EMAIL_REDACTED") >= 0);
  code(function () { G.apply("mail ada@example.com", { mode: "deny" }); }, "E_GUARD_DENIED",
       "deny refuses dirty content");
  ok("deny passes clean content", G.apply("nothing here", { mode: "deny" }).text === "nothing here");
  const o = { a: { b: "Bearer abcdefghijklmnopqrstuvwxyz" } };
  ok("nested arg objects are walked", G.redactObject(o, { mode: "mask" }) === 1 && o.a.b.indexOf("abcdefghijklmnopqrstuvwxyz") < 0);
  const before = G.getMode();
  G.setMode("deny");
  ok("the mode is settable", G.getMode() === "deny");
  G.setMode(before);
  code(function () { G.setMode("sometimes"); }, "E_INVALID_ARGS", "an unknown mode is refused");
  ok("the detector list is published", G.detectors().indexOf("email") >= 0);

  // AGP-036 hooks: same table, four boundaries.
  ok("beforeModel masks the prompt", G.beforeModel("mail ada@example.com", { mode: "mask" }).indexOf("ada@example.com") < 0);
  ok("afterModel masks the answer", G.afterModel("call 4242 4242 4242 4242", { mode: "mask" }).indexOf("4242 4242") < 0);
  const argsIn = { to: "ada@example.com", n: 3 };
  const ht = G.beforeTool(argsIn, { mode: "mask" });
  ok("beforeTool returns a masked copy", ht.args.to.indexOf("ada@example.com") < 0 && ht.masked === 1);
  ok("beforeTool leaves the caller's object untouched", argsIn.to === "ada@example.com");
  const at = G.afterTool({ nested: { mail: "ada@example.com" }, n: 1 }, { mode: "mask" });
  ok("afterTool walks result objects", at.nested.mail.indexOf("ada@example.com") < 0 && at.n === 1);
  await acode(() => G.moderate("text", {}), "E_CAP_MISSING",
    "moderation without a configured endpoint is E_CAP_MISSING, never a silent pass");
  done("T8.9 guardrails");
})().catch(function (e) {
  console.error("T8.9 guardrails: FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
