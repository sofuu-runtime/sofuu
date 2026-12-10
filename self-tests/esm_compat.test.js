// Migrated from tests/test_compat_esm.js (Node virtual built-in ESM imports).
//
// The one cwd-dependent assertion (existsSync("Cargo.toml")) became a real
// write/read round trip inside the worker's temp dir, so the spec is hermetic
// wherever `sofuu test` is invoked from.
//
//   ./sofuu test self-tests/esm_compat.test.js

import { test, expect } from "sofuu:test";
import path from "path";
import { join, dirname } from "node:path";
import events, { EventEmitter } from "events";
import { Buffer } from "node:buffer";
import crypto, { randomUUID } from "node:crypto";
import fs, { readFileSync, writeFileSync, existsSync } from "node:fs";
import os from "node:os";
import util from "node:util";

test("node built-ins import through the ESM loader", () => {
  expect(path).toBeDefined();
  expect(join("foo", "bar")).toBe("foo/bar");
  expect(dirname("/a/b/c")).toBe("/a/b");

  expect(events).toBeDefined();
  expect(EventEmitter).toBeDefined();
  const ee = new EventEmitter();
  let val = 0;
  ee.on("inc", () => val++);
  ee.emit("inc");
  expect(val).toBe(1);

  expect(Buffer).toBeDefined();
  expect(Buffer.from("esm-test").toString("utf8")).toBe("esm-test");

  expect(crypto).toBeDefined();
  expect(typeof randomUUID).toBe("function");
  expect(randomUUID().includes("-")).toBe(true);

  expect(fs).toBeDefined();
  const dir = globalThis.__sofuuTestTmpDir || os.tmpdir();
  const file = dir + "/esm-compat-" + process.pid + ".txt";
  writeFileSync(file, "round-trip");
  expect(existsSync(file)).toBe(true);
  expect(readFileSync(file, "utf8")).toBe("round-trip");

  expect(os.platform()).toBeTruthy();
  expect(util.inspect).toBeDefined();
});
