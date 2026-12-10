// Dogfood: ctx.renderUi runs the production v2 UI engine through
// `sofuu ui snapshot` in a child process and asserts the audit, snapshot
// determinism, and teardown.
//
//   ./sofuu test self-tests/ui.test.js

import { test, expect } from "sofuu:test";

test("renders a v2 UI app deterministically with a clean audit", async (ctx) => {
  const r = await ctx.renderUi("fixtures/ui_app.js", { platform: "ios", theme: "light" });
  expect(r.ok).toBe(true);
  expect(r.errors).toBe(0);
  expect(r.deterministic).toBe(true);
  expect(r.nodes).toBeGreaterThan(0);
  expect(r.interactive).toBeGreaterThan(0);
});
