// Migrated from tests/spawn_test.js (child process spawn spec).
//
//   ./sofuu test self-tests/spawn.test.js

import { test, expect } from "sofuu:test";

test("spawn captures stdout, stderr and the exit code", async () => {
  expect(typeof sofuu.spawn).toBe("function");
  let stdout = "";
  let stderr = "";
  let exitCode = null;
  const p = sofuu.spawn({
    command: "sh",
    args: ["-c", "echo 'Hello from child'; sleep 0.1; echo 'Goodbye'; >&2 echo 'Error output'; exit 42"],
    onStdout: (data) => { stdout += data; },
    onStderr: (data) => { stderr += data; },
    onExit: (code) => { exitCode = code; },
  });
  expect(typeof p).toBe("object");
  for (let waited = 0; exitCode === null && waited < 3000; waited += 20) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  expect(stdout.includes("Hello from child")).toBe(true);
  expect(stderr.includes("Error output")).toBe(true);
  expect(exitCode).toBe(42);
});
