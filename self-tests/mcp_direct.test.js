// Migrated from the direct-transport section of
// tests/mcp_conformance_task_2_8.js (MC-034, MC-051).
//
// The companion file tests/mcp_conformance_server_2_8.js is a spawned server
// fixture, not a test; the HTTP/batch/session half of the consumer stays in
// the legacy corpus because it binds loopback ports (SOFUU_ALLOW_LOOPBACK)
// and is not hermetic under the parallel worker pool. The direct transport
// is in-process and hermetic, so it migrates cleanly.
//
//   ./sofuu test self-tests/mcp_direct.test.js

import { test, expect } from "sofuu:test";

test("direct transport negotiates 2025-06-18 and routes tool calls", async () => {
  // The direct-transport wrapper is installed by the lazy toolpack driver;
  // touching the namespace loads it (a fresh worker starts minimal).
  sofuu.tools;
  const server = sofuu.mcp.serve({ name: "direct-conformance", version: "3.1" });
  server.tool("double", {
    description: "Doubles n",
    schema: { type: "object", properties: { n: { type: "number" } }, required: ["n"] },
  }, async (args) => ({ doubled: args.n * 2 }));

  const client = await sofuu.mcp.connect(server, { transport: "direct" });
  try {
    expect(client.protocolVersion()).toBe("2025-06-18");
    const init = await client.call("initialize", { protocolVersion: "2025-06-18" });
    expect(init.protocolVersion).toBe("2025-06-18");
    expect(init.serverInfo.name).toBe("direct-conformance");
    expect(init.serverInfo.version).toBe("3.1");

    // MC-034: a bare tool name routes to tools/call.
    const res = await client.call("double", { n: 21 });
    const text = res && res.content && res.content[0] && res.content[0].text;
    expect(String(text).indexOf("42") >= 0).toBe(true);

    // The explicit protocol method keeps working (no double wrapping).
    const listed = await client.call("tools/list", {});
    expect(listed.tools.length).toBe(1);
  } finally {
    client.disconnect();
  }
});
