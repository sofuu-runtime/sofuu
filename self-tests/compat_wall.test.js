// Migrated from tests/test_compat_wall.js (the "Compatibility Wall" suite).
//
// Every legacy assertion is preserved with its label; the script's
// `process.exit` becomes one final hard verdict. The only functional change is
// the scratch file: it lives in the worker temp dir instead of /tmp.
//
//   ./sofuu test self-tests/compat_wall.test.js

import { test, expect } from "sofuu:test";

test("web, Node and filesystem compatibility wall", () => {
  const results = { passed: 0, failed: 0 };
  function assert(label, cond) {
    if (cond) {
      results.passed++;
      console.log("  ok   " + label);
    } else {
      results.failed++;
      console.log("  FAIL " + label);
    }
  }

  // ── 1. Web Standard APIs ───────────────────────────────────────
  assert("TextEncoder exists", typeof TextEncoder === "function");
  assert("TextDecoder exists", typeof TextDecoder === "function");
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const encoded = encoder.encode("Hello World, Sofuu! 素風");
  assert("TextEncoder.encode returns Uint8Array", encoded instanceof Uint8Array);
  assert("TextDecoder.decode round-trips unicode", decoder.decode(encoded) === "Hello World, Sofuu! 素風");

  assert("atob/btoa exist", typeof atob === "function" && typeof btoa === "function");
  const b64 = btoa("sofuu:awesome");
  assert("btoa works", b64 === "c29mdXU6YXdlc29tZQ==");
  assert("atob works", atob(b64) === "sofuu:awesome");

  assert("URL exists", typeof URL === "function");
  assert("URLSearchParams exists", typeof URLSearchParams === "function");
  const url = new URL("https://api.openai.com/v1/chat/completions?model=gpt-4o#stream");
  assert("url.protocol", url.protocol === "https:");
  assert("url.hostname", url.hostname === "api.openai.com");
  assert("url.pathname", url.pathname === "/v1/chat/completions");
  assert("url.search", url.search === "?model=gpt-4o");
  assert("url.hash", url.hash === "#stream");
  assert("url.searchParams.get('model')", url.searchParams.get("model") === "gpt-4o");
  url.searchParams.set("stream", "true");
  assert("url.searchParams mutation reflects in href", url.href.includes("stream=true"));

  assert("Headers, Request, Response exist", typeof Headers === "function" && typeof Response === "function");
  const headers = new Headers({ Authorization: "Bearer sk-test", "Content-Type": "application/json" });
  assert("headers.get case-insensitive", headers.get("authorization") === "Bearer sk-test");
  const resp = Response.json({ success: true, count: 42 }, { status: 201 });
  assert("Response.status", resp.status === 201);
  assert("Response.ok", resp.ok === true);

  // ── 2. Web Crypto ─────────────────────────────────────────────
  assert("crypto exists", typeof crypto === "object");
  assert("crypto.randomUUID exists", typeof crypto.randomUUID === "function");
  const uuid = crypto.randomUUID();
  assert("UUID matches RFC 4122 v4 pattern", /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(uuid));
  assert("crypto.getRandomValues exists", typeof crypto.getRandomValues === "function");
  const randomArr = new Uint8Array(16);
  crypto.getRandomValues(randomArr);
  assert("crypto.getRandomValues fills array", randomArr.some((b) => b !== 0));

  // ── 3. Node.js Globals ────────────────────────────────────────
  assert("Buffer exists", typeof Buffer === "function");
  assert("Buffer.isBuffer", Buffer.isBuffer(Buffer.alloc(8)));
  const buf1 = Buffer.from("Sofuu Runtime", "utf8");
  assert("Buffer.from string utf8", buf1.toString("utf8") === "Sofuu Runtime");
  assert("Buffer.from base64", Buffer.from("c29mdXU=", "base64").toString("utf8") === "sofuu");
  assert("Buffer.from hex", Buffer.from("616263", "hex").toString("utf8") === "abc");
  assert("Buffer.toString('hex')", Buffer.from("abc").toString("hex") === "616263");
  assert("Buffer.concat", Buffer.concat([Buffer.from("Hello "), Buffer.from("World")]).toString("utf8") === "Hello World");

  assert("EventEmitter exists", typeof EventEmitter === "function");
  const ee = new EventEmitter();
  let eeReceived = null;
  ee.on("test", (msg) => { eeReceived = msg; });
  ee.emit("test", "payload-123");
  assert("EventEmitter on/emit", eeReceived === "payload-123");

  assert("process.nextTick exists", typeof process.nextTick === "function");
  assert("process.versions.node exists", process.versions && process.versions.node === "22.0.0");
  assert("process.platform exists", typeof process.platform === "string");

  // ── 4. Node Built-in Modules via CJS require ──────────────────
  const path = require("path");
  assert("require('path') join", path.join("a", "b", "c.txt") === "a/b/c.txt");
  assert("require('path') dirname", path.dirname("/var/log/sys.log") === "/var/log");
  assert("require('path') basename", path.basename("/var/log/sys.log", ".log") === "sys");
  assert("require('path') extname", path.extname("file.ts") === ".ts");

  const events = require("events");
  assert("require('events').EventEmitter", typeof events.EventEmitter === "function");

  const nodeCrypto = require("crypto");
  assert("require('crypto').randomBytes", typeof nodeCrypto.randomBytes === "function");
  assert("randomBytes length", nodeCrypto.randomBytes(8).length === 8);
  const hash = nodeCrypto.createHash("sha256").update("hello").digest("hex");
  assert("createHash sha256 hex", hash === "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824");

  const util = require("util");
  assert("require('util').inspect", typeof util.inspect === "function");
  assert("require('util').format", util.format("Agent: %s, ID: %d", "AgentX", 7) === "Agent: AgentX, ID: 7");

  const os = require("os");
  assert("require('os').platform()", typeof os.platform() === "string");
  assert("require('os').homedir()", typeof os.homedir() === "string");

  // ── 5. Synchronous Filesystem operations ──────────────────────
  const fs = require("fs");
  const testFile = (globalThis.__sofuuTestTmpDir || ".") + "/compat-wall-" + Date.now() + ".txt";
  fs.writeFileSync(testFile, "Compatibility Wall Demolished!", "utf8");
  assert("fs.existsSync created file", fs.existsSync(testFile));
  assert("fs.readFileSync reads correct string", fs.readFileSync(testFile, "utf8") === "Compatibility Wall Demolished!");
  const stat = fs.statSync(testFile);
  assert("fs.statSync isFile", stat.isFile());
  assert("fs.statSync size > 0", stat.size > 0);
  fs.unlinkSync(testFile);
  assert("fs.unlinkSync removed file", !fs.existsSync(testFile));

  expect(results.failed).toBe(0);
});
