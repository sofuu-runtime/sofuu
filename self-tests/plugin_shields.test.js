// Migrated from tests/plan_cat1_shields_test.js (PLUGIN_PLAN.md §2 Category 1).
//
// The defineTool() contract guarded by five shields:
//   S1 E_SCHEMA (input AND output, JSON-RPC -32602 + typed data)
//   S2 E_DENIED (policy jail)
//   S3 E_CIRCUIT_OPEN (5 consecutive failures)
//   S4 E_TIMEOUT (hard deadline, then still usable)
//   S5 E_TOOL (a throw cannot take the host down)
//
//   ./sofuu test self-tests/plugin_shields.test.js

import { test, expect } from "sofuu:test";

test("defineTool enforces the five shields", async () => {
  const P = sofuu.plugins;
  expect(P && typeof P.defineTool).toBe("function");
  const codeOf = (r) => (r && r.error && r.error.code) || "(none)";

  // ── the plan's own example, verbatim in shape ────────────────────
  let seenArgs = null;
  let seenCtx = null;
  const weather = P.defineTool({
    name: "plan_weather",
    description: "Get live weather conditions for a city",
    schema: P.z.object({
      city: P.z.string().describe("Target city name"),
      units: P.z.enum(["celsius", "fahrenheit"]).default("celsius"),
    }),
    timeoutMs: 5000,
    requiresApproval: false,
    async run(args, ctx) { seenArgs = args; seenCtx = ctx; return { city: args.city, temp: 21 }; },
  });

  // S1: the microZod schema reaches the published JSON schema.
  const props = (weather.parameters || {}).properties || {};
  expect(props.city && props.units).toBeTruthy();
  expect(props.city.description).toBe("Target city name");
  expect(props.units.enum.join("|")).toBe("celsius|fahrenheit");
  expect(props.units.default).toBe("celsius");

  const okCall = await P.invoke("plan_weather", { city: "Guwahati" });
  expect(okCall && okCall.ok === true && okCall.data.temp === 21).toBe(true);
  expect(seenArgs && seenArgs.units).toBe("celsius");
  expect(seenCtx !== null && typeof seenCtx).toBe("object");

  const badCall = await P.invoke("plan_weather", { city: 42, units: "kelvin" });
  expect(codeOf(badCall)).toBe("E_SCHEMA");
  expect(badCall.error && badCall.error.jsonrpc).toBe(-32602);
  expect(badCall.error && badCall.error.data && badCall.error.data.tool).toBe("plan_weather");

  // ── output schema (the plan says "input/output validation") ──────
  P.defineTool({
    name: "plan_out",
    description: "output schema",
    schema: P.z.object({ n: P.z.number() }),
    output: P.z.object({ doubled: P.z.number() }),
    async run() { return { doubled: "not-a-number" }; },
  });
  expect(codeOf(await P.invoke("plan_out", { n: 2 }))).toBe("E_SCHEMA");

  // ── S5: a throw is contained ─────────────────────────────────────
  P.defineTool({ name: "plan_boom", description: "throws", schema: P.z.object({}), async run() { throw new Error("kaboom"); } });
  const boom = await P.invoke("plan_boom", {});
  expect(codeOf(boom)).toBe("E_TOOL");
  expect(/kaboom/.test(String(boom.error && boom.error.message))).toBe(true);

  P.defineTool({ name: "plan_boom_sync", description: "throws synchronously", schema: P.z.object({}), run() { throw new TypeError("sync-kaboom"); } });
  expect(codeOf(await P.invoke("plan_boom_sync", {}))).toBe("E_TOOL");

  // ── S4: deadline, and the tool still works afterwards ────────────
  P.defineTool({
    name: "plan_slow",
    description: "hangs",
    timeoutMs: 120,
    schema: P.z.object({}),
    // 800 ms is still far past the 120 ms deadline; the runner drains the
    // loop instead of exiting, so an abandoned timer must not hold it.
    async run() { await new Promise((r) => setTimeout(r, 800)); return {}; },
  });
  const t0 = Date.now();
  const slow = await P.invoke("plan_slow", {});
  const slowMs = Date.now() - t0;
  expect(codeOf(slow)).toBe("E_TIMEOUT");
  expect(slowMs).toBeLessThan(1500);
  const afterTimeout = await P.invoke("plan_weather", { city: "X" });
  expect(afterTimeout && afterTimeout.ok).toBe(true);

  // ── S3: circuit breaker after 5 consecutive failures ─────────────
  P.defineTool({ name: "plan_flaky", description: "always fails", schema: P.z.object({}), async run() { throw new Error("flaky"); } });
  const codes = [];
  for (let i = 0; i < 7; i++) codes.push(codeOf(await P.invoke("plan_flaky", {})));
  expect(codes.slice(0, 5).every((c) => c === "E_TOOL")).toBe(true);
  expect(codes[5]).toBe("E_CIRCUIT_OPEN");

  // ── S2: the policy jail blocks a tool ────────────────────────────
  expect(sofuu.policy && typeof sofuu.policy.set).toBe("function");
  sofuu.policy.clear();
  sofuu.policy.set({ tools: { deny: ["plan_weather"] } });
  expect(codeOf(await P.invoke("plan_weather", { city: "X" }))).toBe("E_DENIED");
  sofuu.policy.clear();
  expect((await P.invoke("plan_weather", { city: "X" })).ok).toBe(true);

  // ── requiresApproval is visible to the agent/approval layer ──────
  P.defineTool({ name: "plan_guarded", description: "needs approval", requiresApproval: true, schema: P.z.object({}), async run() { return {}; } });
  const entry = sofuu.tools && sofuu.tools.TOOLS && sofuu.tools.TOOLS.plan_guarded;
  expect(entry && entry.requiresApproval).toBe(true);
});
