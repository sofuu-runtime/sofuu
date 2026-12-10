// Migrated from tests/priority2_test.js (Priority 2 integration tests).
//
// The multi-file import fixtures moved beside this spec (self-tests/fixtures/
// lib/), so the transitive-import assertions are durable instead of depending
// on the gitignored tests/ corpus.
//
//   ./sofuu test self-tests/priority2.test.js

import { test, expect } from "sofuu:test";
import square, { add, multiply, PI } from "./fixtures/lib/math.js";
import { greet, shout } from "./fixtures/lib/strings.js";

test("multi-file ESM imports resolve transitively", () => {
  expect(add(2, 3)).toBe(5);
  expect(multiply(4, 5)).toBe(20);
  expect(PI > 3.14 && PI < 3.15).toBe(true);
  expect(square(7)).toBe(49);
  expect(greet("World").includes("Hello, World!")).toBe(true);
  expect(shout("sofuu")).toBe("SOFUU!");
});

test("the process stream, metadata and stdin surface is complete", () => {
  expect(typeof process.stdout).toBe("object");
  expect(typeof process.stdout.write).toBe("function");
  expect(typeof process.stderr).toBe("object");
  expect(typeof process.stderr.write).toBe("function");
  expect(process.stdout.fd).toBe(1);
  expect(process.stderr.fd).toBe(2);

  expect(typeof process.on).toBe("function");
  expect(typeof process.off).toBe("function");
  expect(process.pid).toBeGreaterThan(0);
  expect(typeof process.platform).toBe("string");
  expect(typeof process.version).toBe("string");
  // Registration is lazy and must not throw; the handlers are no-ops so the
  // test never changes the worker's shutdown behavior.
  process.on("SIGINT", () => {});
  process.on("SIGTERM", () => {});
  process.on("exit", () => {});

  expect(typeof process.stdin).toBe("object");
  expect(typeof process.stdin.on).toBe("function");
  expect(typeof process.stdin.resume).toBe("function");
  expect(typeof process.stdin.pause).toBe("function");
  expect(process.stdin.fd).toBe(0);
  expect(process.stdin.isTTY !== undefined).toBe(true);
  expect(typeof process.stdin.setEncoding).toBe("function");
});
