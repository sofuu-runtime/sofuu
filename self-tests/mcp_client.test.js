// Migrated from tests/mcp_client_test.js (stdio MCP client spec).
//
// The server fixture moved beside this file (self-tests/fixtures/), so the
// spec is durable and cwd-independent: the runtime is process.argv[0] and the
// fixture is resolved from the test file's own directory.
//
//   ./sofuu test self-tests/mcp_client.test.js

import { test, expect } from "sofuu:test";

function dirOf(p) {
  const s = String(p);
  const i = s.lastIndexOf("/");
  return i < 0 ? "" : s.slice(0, i);
}

function quoteArg(p) {
  const s = String(p);
  return s.indexOf("'") >= 0 ? s : "'" + s + "'";
}

test("stdio MCP client lists and calls the in-repo fixture", async () => {
  const exe = String(process.argv[0] || "sofuu");
  const dir = dirOf(String(globalThis.__sofuuTestFile || ""));
  const fixture = (dir ? dir + "/" : "") + "fixtures/mcp_echo_server.js";
  const client = await sofuu.mcp.connect(quoteArg(exe) + " run " + quoteArg(fixture));
  try {
    const tools = await client.listTools();
    const list = Array.isArray(tools) ? tools : (tools.tools || []);
    expect(list.some((t) => t.name === "echo")).toBe(true);
    expect(list.some((t) => t.name === "add")).toBe(true);

    const echo = await client.call("tools/call", {
      name: "echo",
      arguments: { message: "Hello from MCP client!" },
    });
    const echoText = JSON.stringify(echo);
    expect(echoText.indexOf("Hello from MCP client!") >= 0).toBe(true);
    expect(echoText.indexOf("sofuu") >= 0).toBe(true);

    const add = await client.call("tools/call", {
      name: "add",
      arguments: { a: 40, b: 2 },
    });
    expect(JSON.stringify(add).indexOf("42") >= 0).toBe(true);
  } finally {
    client.disconnect();
  }
});
