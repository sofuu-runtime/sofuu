// t820_schema_subset.js — AGP-020: the bounded JSON Schema subset.
//
// PURE CHECK: validation only.
//
// RESOURCE: pure: schema evaluation
//
// Run: ./sofuu run scripts/contract/harness/t86_schema_subset.js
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
  const v = (s, x) => sofuu.tools.validateArgs(s, x);
  ok("const accepts the exact value", v({ const: 7 }, 7).ok === true);
  ok("const refuses anything else", v({ const: 7 }, 8).ok === false);
  ok("oneOf accepts exactly one match", v({ oneOf: [{ type: "string" }, { type: "number" }] }, "s").ok === true);
  ok("oneOf refuses two matches", v({ oneOf: [{ type: "string" }, { minLength: 1 }] }, "s").ok === false);
  ok("anyOf accepts one match", v({ anyOf: [{ type: "number" }, { type: "boolean" }] }, 1).ok === true);
  ok("anyOf refuses no match", v({ anyOf: [{ type: "number" }, { type: "boolean" }] }, "s").ok === false);
  ok("pattern accepts", v({ type: "string", pattern: "^ab+$" }, "abb").ok === true);
  ok("pattern refuses", v({ type: "string", pattern: "^ab+$" }, "ac").ok === false);
  ok("format:email accepts", v({ format: "email" }, "a@b.co").ok === true);
  ok("format:email refuses", v({ format: "email" }, "nope").ok === false);
  ok("format:uuid accepts", v({ format: "uuid" }, "123e4567-e89b-12d3-a456-426614174000").ok === true);
  ok("format:date refuses a datetime", v({ format: "date" }, "2026-11-30T00:00:00Z").ok === false);
  ok("nested properties keep working", v({ properties: { a: { type: "number" } }, required: ["a"] }, { a: 1 }).ok === true);
  ok("a missing required field is typed", v({ required: ["a"] }, {}).path === "$.a");
  code(function () { v({ pattern: "(a+)+$" }, "aaa"); }, "E_SCHEMA_REGEX", "a nested quantifier is refused");
  code(function () { v({ pattern: new Array(301).join("a") }, "a"); }, "E_SCHEMA_REGEX", "an over-long pattern is refused");
  done("T8.20 schema subset");
})();
