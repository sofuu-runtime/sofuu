// Migrated from tests/shell_inventory_test.js (S3).
//
// The legacy spec required `SOFUU_NO_SHELL=1 sofuu run ...` on the command
// line. The runner's per-file env directive keeps that faithful: this worker
// process - and only this one - boots with the operator's kill switch on.
//
//   ./sofuu test self-tests/shell_inventory.test.js

// sofuu-test-env: SOFUU_NO_SHELL=1
import { test, expect } from "sofuu:test";

test("the shell disappears from the advertised inventory", () => {
  expect((sofuu.tools.GROUP || []).indexOf("bash")).toBeLessThan(0);
  expect(sofuu.tools.ENABLED && sofuu.tools.ENABLED.bash).toBe(false);
});

test("a direct bash call still refuses (defence in depth)", async () => {
  let refused = false;
  try {
    await sofuu.tools.TOOLS.bash.execute({ command: "echo hi" });
  } catch (e) {
    refused = String((e && e.message) || e).indexOf("disabled") >= 0;
  }
  expect(refused).toBe(true);
});
