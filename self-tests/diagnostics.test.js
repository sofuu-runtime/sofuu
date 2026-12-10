// Dogfood: the unified diagnostics classifier through `sofuu test`.
//
//   ./sofuu test self-tests

import { test, expect } from "sofuu:test";

test("classify maps a known code to its subsystem", () => {
  const d = sofuu.diagnostics.classify("E_DIM");
  expect(d.subsystem).toBe("memory");
  expect(d.severity).toBe("error");
  expect(d.hint).toBeDefined();
});
