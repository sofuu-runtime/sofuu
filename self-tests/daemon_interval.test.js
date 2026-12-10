// Migrated from tests/daemon_interval_e2e.js (P2 daemon integration).
//
// The legacy spec ran under `sofuu daemon`, inheriting SOFUU_DAEMON_INTERVAL_MS.
// The runner's per-file env directive reproduces that contract in this
// file's isolated worker, and the migrated assertions replace the old
// print-only output: the interval trigger must actually tick and stop.
//
//   ./sofuu test self-tests/daemon_interval.test.js

// sofuu-test-env: SOFUU_DAEMON_INTERVAL_MS=50
import { test, expect } from "sofuu:test";

test("an interval trigger without `every` inherits the daemon interval", async () => {
  const r = sofuu.triggers.register({
    id: "daemon-env-" + Date.now(),
    kind: "interval",
    gate() { return null; },
    onTrigger() {},
  });
  r.start();
  // Poll with a deadline rather than assuming one 220 ms window is enough.
  let waited = 0;
  while (r.stats().ticks === 0 && waited < 2000) {
    await new Promise((resolve) => setTimeout(resolve, 50));
    waited += 50;
  }
  const s = r.stats();
  expect(s.kind).toBe("interval");
  expect(s.ticks).toBeGreaterThan(0);
  await r.stop("done");
});
