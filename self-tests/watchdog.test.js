// Migrated from tests/watchdog_test.js (the in-process half of the gate for
// the defects found by the AWS extreme-stress run).
//
// The SYNCHRONOUS half stays in the legacy corpus: an interrupted synchronous
// call is uncatchable (the vendored QuickJS marks it with
// JS_SetUncatchableError), so only the shell e2e can observe it at the
// process boundary. Executing it here would abort the harness.
//
//   R3  work kept running after E_TIMEOUT         -> async stall below
//   R4  512 in-flight calls was a hard ceiling    -> 600 concurrent below
//   R5  timer-table exhaustion poisoned later calls -> after-burst below
//
//   ./sofuu test self-tests/watchdog.test.js

import { test, expect } from "sofuu:test";

test("the watchdog bounds unawaited work without capping concurrency", async () => {
  const P = sofuu.plugins;
  expect(P).toBeTruthy();
  const codeOf = (r) => (r && r.error && r.error.code) || (r && r.code) || "";
  const now = (typeof performance !== "undefined" && performance && performance.now)
    ? () => performance.now()
    : () => Date.now();

  expect(sofuu.host && typeof sofuu.host.armDeadline).toBe("function");
  expect(sofuu.host && typeof sofuu.host.disarmDeadline).toBe("function");

  // R3: an awaiting tool that ignores the abort signal reports E_TIMEOUT
  // promptly (the shared ticker, not a per-call timer).
  const stall = P.defineTool({
    name: "wd_async_stall",
    description: "awaits far past its deadline",
    timeoutMs: 150,
    schema: (typeof Z !== "undefined" ? Z.object({}) : { type: "object", properties: {} }),
    // 800 ms is still far past the 150 ms deadline; unlike the legacy
    // script we cannot `process.exit`, and the abandoned timer would
    // otherwise hold the worker's event loop for its full duration.
    run: function () {
      return new Promise(function (resolve) { setTimeout(function () { resolve("late"); }, 800); });
    },
  });
  const t0 = now();
  const r3 = await stall.execute({});
  const ms3 = now() - t0;
  expect(codeOf(r3)).toBe("E_TIMEOUT");
  expect(ms3).toBeLessThan(1200);

  // R4: concurrency must not be capped by timer slots (was 512).
  const fast = P.defineTool({
    name: "wd_fast",
    description: "returns immediately",
    timeoutMs: 5000,
    schema: (typeof Z !== "undefined" ? Z.object({ n: Z.number() }) : { type: "object", properties: { n: { type: "number" } } }),
    run: function (args) { return args.n; },
  });
  const batch = [];
  for (let i = 0; i < 600; i++) batch.push(fast.execute({ n: i }));
  const out = await Promise.all(batch);
  expect(out.filter((r) => r && r.ok === true).length).toBe(600);

  // R5: the burst must not poison later calls.
  const after = await fast.execute({ n: 601 });
  expect(after && after.ok).toBe(true);
});
