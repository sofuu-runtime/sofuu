// Migrated from tests/process_test.js (the process/console bindings spec).
//
//   ./sofuu test self-tests/process.test.js

import { describe, test, expect } from "sofuu:test";

describe("process bindings", () => {
  test("the standard process fields have their documented types", () => {
    expect(Array.isArray(process.argv)).toBe(true);
    expect(typeof process.version).toBe("string");
    expect(typeof process.platform).toBe("string");
    expect(typeof process.env).toBe("object");
    expect(typeof process.env.HOME === "string" || process.env.HOME === undefined).toBe(true);
    expect(typeof process.env.PATH).toBe("string");
  });

  test("the console surface is complete", () => {
    expect(typeof console.log).toBe("function");
    expect(typeof console.warn).toBe("function");
    expect(typeof console.error).toBe("function");
    expect(typeof console.info).toBe("function");
  });
});
