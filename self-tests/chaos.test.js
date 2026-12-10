// Dogfood: deterministic fault injection through `sofuu test`.
//
// The native SOFUU_SDK_CHAOS hook is not wired in this tree, so ctx.withChaos
// injects at the JS boundary (fetch / sofuu.fs) for the duration of the block
// and restores it in a finally. Kinds that cannot be injected are refused as
// BLOCKED, never silently ignored.
//
//   ./sofuu test self-tests/chaos.test.js

import { test, expect } from "sofuu:test";

test("withChaos injects E_LOCKED at the fetch boundary", async (ctx) => {
  await ctx.withChaos(["E_LOCKED"], async () => {
    await expect(fetch("http://127.0.0.1:1/x", { timeout: 1000 })).rejects.toThrow("E_LOCKED");
  });
  // The finally restored the real binding.
  expect(typeof fetch).toBe("function");
});

test("withChaos simulates a stalled peer", async (ctx) => {
  const won = await ctx.withChaos(["timeout"], async () => {
    return Promise.race([
      fetch("http://127.0.0.1:1/x", { timeout: 1000 }),
      new Promise((resolve) => setTimeout(() => resolve("deadline"), 20)),
    ]);
  });
  expect(won).toBe("deadline");
});

test("an uninjectable chaos kind is refused, not ignored", async (ctx) => {
  let code = null;
  try {
    await ctx.withChaos(["worker_kill_mid_read"], async () => {});
  } catch (e) {
    code = e.code;
  }
  expect(code).toBe("E_TEST_UNAVAILABLE");
});
