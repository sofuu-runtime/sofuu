// t811_content_parts.js — AGP-030: content parts and capability refusal.
//
// PURE CHECK: validation only; no provider is contacted.
//
// RESOURCE: pure: part validation
//
// Run: ./sofuu run scripts/contract/harness/t811_content_parts.js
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
  ok("a string is one text part", A.validateParts("hi").parts.length === 1);
  const p = A.validateParts([
    { type: "text", text: "see" },
    { type: "image", mime: "image/png", data: new Uint8Array([1, 2, 3, 4]) }
  ]);
  ok("text + image validates", p.ok === true && p.parts.length === 2);
  ok("the byte count is recorded", p.parts[1].bytes === 4);
  ok("an unknown type is refused", A.validateParts([{ type: "video", mime: "video/mp4", path: "x" }]).ok === false);
  ok("an invalid mime is refused", A.validateParts([{ type: "image", mime: "png", path: "x" }]).ok === false);
  ok("a part with no payload is refused", A.validateParts([{ type: "audio", mime: "audio/wav" }]).ok === false);
  ok("a text part needs text", A.validateParts([{ type: "text" }]).ok === false);
  ok("a non-object part is refused", A.validateParts([1]).ok === false);
  try {
    A.requireParts([{ type: "image", mime: "image/png", path: "x.png" }], "text-only-model");
    ok("a vision-less model is refused", false);
  } catch (e) { ok("a vision-less model is refused", String(e.code) === "E_CAPABILITY"); }
  ok("text-only content needs no capability", A.requireParts("hi", "text-only-model").length === 1);

  /* The same refusal through a real run(): no provider is contacted, so a
   * text-only model must be refused before any request leaves the process. */
  A.define({ name: "parts-refusal", model: "text-only-model", provider: "custom",
             baseUrl: "http://127.0.0.1:1/v1/chat/completions", apiKey: "x",
             budget: { maxSteps: 1, maxDepth: 0, maxTokens: 1000 } });
  await acode(() => A.run("parts-refusal", [
    { type: "text", text: "look" },
    { type: "image", mime: "image/png", data: new Uint8Array([1, 2, 3]) },
  ]), "E_CAPABILITY", "a run with an image part on a text-only model is refused");
  await acode(() => A.run("parts-refusal", [
    { type: "audio", mime: "audio/wav", data: new Uint8Array([1, 2]) },
  ]), "E_CAPABILITY", "an audio part on a non-audio model is refused by capability");
  A.define({ name: "parts-audio-wire", model: "whatever", provider: "anthropic",
             baseUrl: "http://127.0.0.1:1/v1", apiKey: "x",
             budget: { maxSteps: 1, maxDepth: 0, maxTokens: 1000 } });
  await acode(() => A.run("parts-audio-wire", [
    { type: "audio", mime: "audio/wav", data: new Uint8Array([1, 2]) },
  ]), "E_CAP_MISSING", "an audio part on the Anthropic wire is refused: no audio part encoding");
  /* AGP-030: multimodal history is validated before the provider is called. */
  await acode(() => A.run("parts-refusal", "hi", {
    history: [{ role: "user", content: [
      { type: "text", text: "look" },
      { type: "image", mime: "image/png", data: new Uint8Array([1, 2, 3]) },
    ] }],
  }), "E_CAPABILITY", "an image in history on a text-only model is refused");
  await acode(() => A.run("parts-refusal", "hi", {
    history: [{ role: "user", content: "earlier", images: ["data:image/png;base64,AAAA"] }],
  }), "E_CAPABILITY", "an image already in wire shape is re-validated on resume");
  done("T8.11 content parts");
})().catch(function (e) {
  console.error("T8.11 content parts: FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
