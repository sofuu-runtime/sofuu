// Dogfood: the runtime's own memory and embedding guarantees, asserted
// through `sofuu test` (PLAN-SOFUU-LINT-AND-TEST-CLI LT4).
//
//   ./sofuu test self-tests

import { describe, test, expect } from "sofuu:test";

describe("runtime memory", () => {
  test("embedLocal is deterministic and 768-dimensional", () => {
    const a = sofuu.ai.embedLocal("hello");
    const b = sofuu.ai.embedLocal("hello");
    const c = sofuu.ai.embedLocal("world");
    expect(a.length).toBe(768);
    expect(Array.from(a)).toEqual(Array.from(b));
    expect(Array.from(a)).not.toEqual(Array.from(c));
  });

  test("temp brain remembers and recalls", (ctx) => {
    const brain = ctx.tempBrain();
    const v = sofuu.ai.embedLocal("the runtime is small");
    brain.remember(v, "the runtime is small");
    const hits = brain.recall(v, 1);
    expect(hits.length).toBe(1);
    expect(hits[0].text).toBe("the runtime is small");
  });
});
