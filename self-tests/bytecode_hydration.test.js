// Migrated from tests/test_bytecode_hydration.js (Phase 2 verification).
//
// Every shipped driver is hydrated from its precompiled bytecode snapshot;
// this asserts the public surface each one installs.
//
//   ./sofuu test self-tests/bytecode_hydration.test.js

import { test, expect } from "sofuu:test";

test("all shipped subsystems hydrate from their bytecode snapshots", () => {
  // 1. agent
  expect(typeof sofuu.agent).toBe("object");
  for (const fn of ["run", "define", "runMany", "mapContext"]) {
    expect(typeof sofuu.agent[fn]).toBe("function");
  }
  // 2. web
  expect(typeof sofuu.web).toBe("object");
  expect(typeof sofuu.web.search).toBe("function");
  expect(typeof sofuu.web.open).toBe("function");
  // 3. tools
  expect(typeof sofuu.tools).toBe("object");
  expect(sofuu.tools._loaded).toBe(true);
  expect(typeof sofuu.tools.TOOLS).toBe("object");
  expect(typeof sofuu.tools.GROUP).toBe("object");
  // 4. extractor
  expect(typeof sofuu.extractor).toBe("object");
  expect(typeof sofuu.extractor.extract).toBe("function");
  // 5. storage
  expect(typeof sofuu.storage).toBe("object");
  expect(typeof sofuu.storage.Database).toBe("function");
  expect(typeof sofuu.storage.open).toBe("function");
  // 6. chat
  expect(typeof sofuu.chat).toBe("object");
  expect(typeof sofuu.chat.submit).toBe("function");
  expect(typeof sofuu.chat.init).toBe("function");
  // 7. rlm
  expect(typeof sofuu.rlm).toBe("object");
  expect(typeof sofuu.rlm.query).toBe("function");
  expect(typeof sofuu.rlm.route).toBe("function");
  expect(typeof sofuu.rlm.logRoute).toBe("function");
});
