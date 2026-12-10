// Dogfood: sandbox determinism and realm isolation through `sofuu test`.
//
//   ./sofuu test self-tests

import { describe, test, expect } from "sofuu:test";

describe("runtime sandbox", () => {
  test("computes a deterministic result", () => {
    const src = "const x = [1, 2, 3].map(n => n * n); x.reduce((s, n) => s + n, 0)";
    const a = sofuu.sandbox.run(src);
    const b = sofuu.sandbox.run(src);
    expect(a.result).toBe(14);
    expect(a.result).toBe(b.result);
    expect(a.fuelUsed).toBeGreaterThan(0);
  });

  test("realms are isolated", () => {
    sofuu.sandbox.run("globalThis.__dogfood = 42;");
    const r = sofuu.sandbox.run("typeof globalThis.__dogfood");
    expect(r.result).toBe("undefined");
  });
});
