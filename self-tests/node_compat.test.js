// Migrated from tests/node_compat_tests.js (Node compatibility shim
// fidelity through the shipped shims, no mocks: JR-046..055 / JR-073 /
// JR-074 / JR-108).
//
// Every labeled assertion is preserved; the script's process.exit becomes one
// final verdict, and the scratch file lives in the worker temp dir.
//
//   ./sofuu test self-tests/node_compat.test.js

import { test, expect } from "sofuu:test";

test("Node compatibility shims: fs, Buffer, timers, path, exec, sandbox", async () => {
  const fs = require("fs");
  const path = require("path");
  const results = { passed: 0, failed: 0 };
  function assert(label, cond) {
    if (cond) results.passed++;
    else {
      results.failed++;
      console.log("FAIL " + label);
    }
  }

  // ── (a) fs.appendFileSync ───────────────────────────────────────
  const appendPath = (globalThis.__sofuuTestTmpDir || ".") + "/node-compat-append.txt";
  try {
    fs.unlinkSync(appendPath);
  } catch (e) {
    /* no file yet */
  }
  assert("fs.appendFileSync exists", typeof fs.appendFileSync === "function");
  fs.appendFileSync(appendPath, "first\n");
  assert("creates a missing file", fs.readFileSync(appendPath, "utf8") === "first\n");
  fs.appendFileSync(appendPath, "second\n");
  assert("appends instead of overwriting", fs.readFileSync(appendPath, "utf8") === "first\nsecond\n");
  fs.appendFileSync(appendPath, Buffer.from([0xff, 0x41]));
  const appended = fs.readFileSync(appendPath);
  assert("appends raw bytes byte-exactly",
    appended.length === 15 && appended[13] === 0xff && appended[14] === 0x41);
  try {
    fs.unlinkSync(appendPath);
  } catch (e) {
    /* nothing to clean */
  }

  // ── (b) Buffer base64url ────────────────────────────────────────
  assert("decodes unpadded input", Buffer.from("aGVsbG8", "base64url").toString() === "hello");
  assert("decodes padded input", Buffer.from("aGVsbG8=", "base64url").toString() === "hello");
  assert("decodes the URL-safe alphabet", Buffer.from("-_8", "base64url").toString("base64") === "+/8=");
  assert("encodes without padding or +/", Buffer.from("hello").toString("base64url") === "aGVsbG8");
  assert("round-trips non-ascii bytes", Buffer.from([0xfb, 0xff]).toString("base64url") === "-_8");
  assert("plain base64 output is unchanged", Buffer.from("hello").toString("base64") === "aGVsbG8=");

  // ── (c) timer handles ──────────────────────────────────────────
  const iv = setInterval(function () {}, 60000);
  assert("setInterval answers a timer handle", iv !== null && typeof iv === "object");
  assert("unref() exists on setInterval's handle", typeof iv.unref === "function");
  let refThrew = null;
  try {
    iv.unref();
    iv.ref();
  } catch (e) {
    refThrew = e;
  }
  assert("unref()/ref() do not throw", refThrew === null);
  assert("unref() is chainable", iv.unref() === iv);
  clearInterval(iv);
  const once = setTimeout(function () {}, 60000);
  assert("unref() exists on setTimeout's handle", typeof once.unref === "function");
  refThrew = null;
  try {
    once.unref();
  } catch (e) {
    refThrew = e;
  }
  assert("setTimeout unref() does not throw", refThrew === null);
  clearTimeout(once);
  let ticks = 0;
  const counted = setInterval(function () {
    ticks++;
    clearInterval(counted);
  }, 5);
  await new Promise(function (res) { setTimeout(res, 80); });
  assert("clearInterval(handle) still clears", ticks === 1);

  // ── (d) path.join ──────────────────────────────────────────────
  assert("a/b/../c -> a/c", path.join("a/b/../c") === "a/c");
  assert("absolute paths normalize too", path.join("/a/b", "../c") === "/a/c");
  assert("unresolvable leading .. is kept", path.join("a", "..", "..", "b") === "../b");
  assert("./x -> x", path.join("./x") === "x");
  assert("repeated slashes collapse", path.join("a//b") === "a/b");
  assert("an empty join is .", path.join("") === ".");
  assert("nested join matches Node", path.join("x", "y/../z", "w") === "x/z/w");

  // ── (e) sofuu.exec typed failures ──────────────────────────────
  let enoent = null;
  try {
    await sofuu.exec("sofuu_no_such_binary_zzz", []);
  } catch (e) {
    enoent = e;
  }
  assert("a missing binary rejects", enoent !== null);
  assert("the rejection is an Error, not a bare string", enoent instanceof Error);
  assert("it carries code ENOENT", Boolean(enoent) && enoent.code === "ENOENT");
  assert("it names the failing spawn", Boolean(enoent)
    && enoent.syscall === "spawn sofuu_no_such_binary_zzz"
    && enoent.path === "sofuu_no_such_binary_zzz");
  assert("signal is null for a spawn failure", Boolean(enoent) && enoent.signal === null);
  let signalled = null;
  try {
    await sofuu.exec("/bin/sleep", ["30"], { timeout: 150 });
  } catch (e) {
    signalled = e;
  }
  assert("a signalled child rejects with the signal", Boolean(signalled) && signalled.signal === "SIGTERM");
  const ran = await sofuu.exec("/bin/echo", ["hi"]);
  assert("a successful exec still resolves", ran.code === 0 && ran.stdout === "hi\n");

  // ── (f) sandbox memory cap ─────────────────────────────────────
  const hog = "var a = []; for (;;) a.push(new Array(4096).fill(1));";
  const capped = sofuu.sandbox.run(hog, { maxMemoryMB: 1, timeoutMs: 5000 });
  assert("the run fails", capped.success === false);
  assert("errorType is oom", capped.errorType === "oom");
  assert("code is E_OOM", capped.code === "E_OOM");
  assert("the message names the cap, not Unknown sandbox exception",
    String(capped.error).indexOf("E_OOM") === 0);
  let oom = null;
  try {
    sofuu.sandbox.eval(hog, { maxMemoryMB: 1, timeoutMs: 5000 });
  } catch (e) {
    oom = e;
  }
  assert("sofuu.sandbox.eval throws an Error with code E_OOM", Boolean(oom) && oom.code === "E_OOM");
  const sess = sofuu.sandbox.create({ maxMemoryMB: 1 });
  let sessOom = null;
  try {
    sess.run(hog, { throwOnError: true });
  } catch (e) {
    sessOom = e;
  }
  sess.close();
  assert("a stateful session run reports E_OOM too", Boolean(sessOom) && sessOom.code === "E_OOM");

  expect(results.failed).toBe(0);
});
