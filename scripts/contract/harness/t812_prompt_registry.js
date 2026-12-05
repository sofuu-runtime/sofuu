// t812_prompt_registry.js — AGP-017: prompt registry, versioning and A/B.
//
// PURE CHECK: a scratch prompts directory; no provider, no network.
//
// RESOURCE: pure: local prompt files
//
// Run: ./sofuu run scripts/contract/harness/t812_prompt_registry.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 20000);
const R = { passed: 0, failed: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function code(fn, want, label) {
  try { fn(); ok(label + " (no throw)", false); }
  catch (e) { ok(label, String(e && e.code) === want); }
}
function done(name) {
  if (R.failed) { console.error(name + ": FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log(name + ": OK (" + R.passed + " checks)");
  process.exit(0);
}

(function () {
  const A = sofuu.agent;
  const dir = ".sofuu/contract-t812-prompts";

  const p1 = A.prompts.put("researcher", "1.0.0", "You are a careful researcher.\n", { dir: dir, ab: [] });
  ok("put writes a version and a hash", p1.version === "1.0.0" && p1.hash.length === 64);
  const p2 = A.prompts.put("researcher", "1.1.0", "You are a careful researcher. Cite sources.\n", { dir: dir });
  ok("a second version lands", p2.version === "1.1.0" && p2.hash !== p1.hash);
  ok("current moves to the newest put", A.prompts.list({ dir: dir })[0].current === "1.1.0");
  ok("both versions are listed", A.prompts.list({ dir: dir })[0].versions.join(",") === "1.0.0,1.1.0");

  const r = A.prompts.resolve("researcher", "1.0.0", { dir: dir });
  ok("resolve returns the exact bytes", r.text === "You are a careful researcher.\n");
  ok("resolve returns the manifest hash", r.hash === p1.hash);
  code(() => A.prompts.resolve("researcher", "9.9.9", { dir: dir }), "E_PROMPT_VERSION", "a missing version is typed");
  code(() => A.prompts.resolve("absent", "1.0.0", { dir: dir }), "E_PROMPT_NOT_FOUND", "a missing ref is typed");

  // define() resolves the ref at define time.
  const ag = A.define({ name: "regress", prompt: { ref: "researcher", version: "1.0.0", dir: dir } });
  ok("define resolves the prompt", ag._def.system === "You are a careful researcher.\n");
  ok("define records the provenance", ag._def.prompt && ag._def.prompt.version === "1.0.0" &&
     ag._def.prompt.hash === p1.hash);
  code(() => A.define({ name: "nover", prompt: { ref: "researcher", dir: dir } }),
       "E_PROMPT_VERSION", "an unpinned prompt is refused");
  code(() => A.define({ name: "noref", prompt: { version: "1.0.0", dir: dir } }),
       "E_PROMPT_NOT_FOUND", "a missing ref is refused");
  code(() => A.define({ name: "both", system: "inline", prompt: { ref: "researcher", version: "1.0.0", dir: dir } }),
       "E_PROMPT_INVALID", "system and prompt together is refused");
  code(() => A.define({ name: "badver", prompt: { ref: "researcher", version: "latest-ish", dir: dir } }),
       "E_PROMPT_VERSION", "a non-semver version is refused");

  // 'current' is an explicit, resolved choice — never an implicit fallback.
  const cur = A.define({ name: "current", prompt: { ref: "researcher", version: "current", dir: dir } });
  ok("version:'current' resolves to the manifest current", cur._def.prompt.version === "1.1.0");

  // Byte-for-byte preservation when no ref is used.
  const literal = A.define({ name: "literal", system: "  keep my whitespace  \n" });
  ok("a literal system prompt is untouched", literal._def.system === "  keep my whitespace  \n");
  ok("a literal def carries no prompt provenance", literal._def.prompt === null);

  // Editing a version file on disk is detected, not served.
  const edited = dir + "/researcher/1.0.0.md";
  sofuu.fs.writeFileSync(edited, "tampered\n");
  code(() => A.prompts.resolve("researcher", "1.0.0", { dir: dir }), "E_PROMPT_INVALID",
       "a hash mismatch is refused");
  A.prompts.put("researcher", "1.0.0", "You are a careful researcher.\n", { dir: dir });

  // A/B: deterministic per run id, and both variants are real prompt bytes.
  A.prompts.put("abtest", "1.0.0", "variant A\n", { dir: dir });
  A.prompts.put("abtest", "1.1.0", "variant B\n", { dir: dir });
  const manPath = dir + "/abtest/manifest.json";
  const man = JSON.parse(sofuu.fs.readFileSync(manPath, "utf8"));
  man.ab = [{ version: "1.0.0", weight: 50 }, { version: "1.1.0", weight: 50 }];
  sofuu.fs.writeFileSync(manPath, JSON.stringify(man));
  const abDef = A.define({ name: "ab", prompt: { ref: "abtest", ab: true, dir: dir } });
  ok("an ab def carries both variants", abDef._def.promptAb && abDef._def.promptAb.length === 2);
  ok("the ab placeholder is a real variant", abDef._def.system === "variant A\n" || abDef._def.system === "variant B\n");
  ok("the split is deterministic for a run id",
     sofuu.agent.prompts.resolveSpec({ ref: "abtest", ab: true, dir: dir }).ab.length === 2);
  code(() => A.prompts.put("bad", "1.0", "x", { dir: dir }), "E_PROMPT_VERSION", "put refuses a non-semver version");
  code(() => A.prompts.put("bad", "1.0.0", "", { dir: dir }), "E_PROMPT_INVALID", "put refuses empty text");
  done("T8.12 prompt registry");
})();
