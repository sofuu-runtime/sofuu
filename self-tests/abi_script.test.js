// Migrated from tests/abi_script_test.js (regression net for
// scripts/check_abi.sh).
//
// The ABI gate was red for three separate reasons, each of which made it
// useless rather than strict:
//   1. sofuu_voice_* was baselined but missing from PUBLIC_RE (invisible).
//   2. `comm` compared differently collated inputs and invented removals.
//   3. $SOFUU_ABI_ALLOW_NEW was read unguarded under `set -u`.
// These assertions run against the real script, baseline and library.
//
//   ./sofuu test self-tests/abi_script.test.js

import { test, expect } from "sofuu:test";

test("the ABI check script is sound (allowlist, collation, set -u, baseline)", async () => {
  const results = { passed: 0, failed: 0 };
  function assert(label, cond, detail) {
    if (cond) results.passed++;
    else {
      results.failed++;
      console.log("FAIL " + label + (detail ? "\n     " + detail : ""));
    }
  }

  const ROOT = process.env.SOFUU_REPO || ".";
  const script = await sofuu.fs.readFile(ROOT + "/scripts/check_abi.sh");
  const baseline = await sofuu.fs.readFile(ROOT + "/scripts/abi_symbols.txt");

  // ── 1. allowlist vs baseline coverage ─────────────────────────
  const pubRe = script.match(/PUBLIC_RE='([^']+)'/);
  assert("PUBLIC_RE is defined", !!pubRe);
  const re = new RegExp(pubRe ? pubRe[1] : "$^");

  const symbols = baseline.split("\n").map((s) => s.trim()).filter(Boolean);
  const invisible = symbols.filter((s) => !re.test(s));
  assert("every baselined symbol is visible to PUBLIC_RE", invisible.length === 0,
    invisible.length ? "invisible: " + invisible.join(", ") : "");
  assert("sofuu_voice_ is in the allowlist", re.test("sofuu_voice_speak"));
  assert("the baselined voice symbols exist",
    symbols.indexOf("sofuu_voice_speak") >= 0 && symbols.indexOf("sofuu_voice_transcribe") >= 0);

  // ── 2. comm collation ────────────────────────────────────────
  assert("both comm calls are byte-ordered (LC_ALL=C)",
    /LC_ALL=C comm -13/.test(script) && /LC_ALL=C comm -23/.test(script),
    "comm compares byte order; mismatched collation invents removals");
  assert("the baseline is sorted with the same collation",
    /LC_ALL=C sort -u "\$BASELINE"/.test(script));
  const sorted = symbols.slice().sort();
  assert("baseline is already in byte order", sorted.join("\n") === symbols.join("\n"),
    "baseline not byte-sorted; comm would mis-order the two lists");

  // ── 3. set -u safety ─────────────────────────────────────────
  assert("SOFUU_ABI_ALLOW_NEW is read with a default",
    !script.match(/if \[ "\$SOFUU_ABI_ALLOW_NEW" = /),
    "under `set -u` an unset $SOFUU_ABI_ALLOW_NEW aborts the script");
  assert("the default is used", /\$\{SOFUU_ABI_ALLOW_NEW:-0\}/.test(script));

  // ── 4. the symbol that caused the phantom break ──────────────
  assert("sofuu_run_jobs is baselined", symbols.indexOf("sofuu_run_jobs") >= 0);
  assert("sofuu_run_jobs is in the allowlist", re.test("sofuu_run_jobs"));
  assert("sofuu_loop_shutdown_engine is baselined (it is a real export)",
    symbols.indexOf("sofuu_loop_shutdown_engine") >= 0,
    "rt/loop.rs exports it; an unbaselined export fails the gate every run");

  // ── 5. the library, if built, agrees with the baseline ───────
  for (const p of ["/dist/libsofuu.dylib", "/dist/libsofuu.so"]) {
    if (!(await sofuu.fs.exists(ROOT + p))) continue;
    let code = -1;
    let out = "";
    sofuu.spawn({
      command: "bash",
      args: [ROOT + "/scripts/check_abi.sh", ROOT + p],
      cwd: ROOT,
      onStdout: (d) => { out += String(d); },
      onStderr: (d) => { out += String(d); },
      onExit: (c) => { code = c; },
    });
    const t0 = Date.now();
    while (code === -1 && Date.now() - t0 < 60000) {
      await new Promise((r) => setTimeout(r, 100));
    }
    assert("the real abi gate exits 0 on " + p, code === 0,
      "exit " + code + "\n" + out.split("\n").slice(0, 8).join("\n     "));
    assert("the gate confirms the baseline matches", /match baseline exactly/.test(out),
      out.split("\n").slice(0, 6).join("\n     "));
    break;
  }

  expect(results.failed).toBe(0);
});
