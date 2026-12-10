// Migrated from tests/microtask_exhaustion.js (AUDIT-2026-11-08 CLI-054).
//
// 100,000 queued continuations must ALL run. The legacy script relied on the
// process exit hook; the test runner owns the process, so the assertion runs
// after a macrotask boundary, which is only reachable once the microtask
// queue has drained completely.
//
//   ./sofuu test self-tests/microtasks.test.js

import { test, expect } from "sofuu:test";

test("100,000 queued continuations all run", async () => {
  let done = 0;
  const TOTAL = 100000;
  for (let i = 0; i < TOTAL; i++) {
    Promise.resolve().then(() => { done++; });
  }
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(done).toBe(TOTAL);
});
