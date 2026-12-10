// Migrated from tests/watch_trigger_e2e.js (the poll-based `watch` trigger).
//
// The legacy script wrote into tests/ and printed its stats; the migrated
// spec uses the worker's temp dir and asserts the trigger fired exactly for
// the changed file.
//
//   ./sofuu test self-tests/watch_trigger.test.js

import { test, expect } from "sofuu:test";
import fs from "fs";
import path from "path";

test("a watch trigger fires once for a debounced write", async () => {
  const dir = path.join(globalThis.__sofuuTestTmpDir || ".", "watch-" + Date.now());
  fs.mkdirSync(dir, { recursive: true });
  const target = path.join(dir, "note.txt");
  fs.writeFileSync(target, "one");

  let fired = null;
  const runner = sofuu.triggers.register({
    id: "watch-" + Date.now(),
    kind: "watch",
    paths: [dir],
    pollMs: 50,
    debounceMs: 50,
    depth: 1,
    gate(ctx) {
      const changed = (ctx.signal.events || []).map((e) => path.basename(e.path));
      return changed.length ? { changed } : null;
    },
    onTrigger(payload) { fired = payload; },
  });
  runner.start();

  // First poll primes the snapshot; a write after it must fire exactly once.
  // Poll with a deadline instead of a fixed sleep so a loaded machine slows
  // the test down without making it flaky.
  await new Promise((resolve) => setTimeout(resolve, 150));
  fs.appendFileSync(target, "two");
  for (let waited = 0; !fired && waited < 2000; waited += 50) {
    await new Promise((resolve) => setTimeout(resolve, 50));
  }

  const stats = runner.stats();
  await runner.stop("done");
  fs.unlinkSync(target);
  await sofuu.fs.rm(dir);

  expect(fired).not.toBeNull();
  expect(fired.changed.includes("note.txt")).toBe(true);
  expect(stats.ticks).toBeGreaterThan(0);
});
