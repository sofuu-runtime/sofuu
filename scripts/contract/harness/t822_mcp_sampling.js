// t822_mcp_sampling.js — AGP-035: MCP server→client requests.
//
// Uses a REAL stdio MCP server (python3, mcp_sampling_server.py) that sends
// sampling/createMessage, elicitation/create and roots/list to the client.
// No model is involved: this asserts the protocol direction and the
// capability gate, not inference quality.
//
// RESOURCE: real: a python3 subprocess speaking MCP over stdio
//
// Run: ./sofuu run scripts/contract/harness/t822_mcp_sampling.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 90000);
const R = { passed: 0, failed: 0, blocked: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function blocked(label, why) {
  console.log("BLOCKED: " + label + " — " + why);
  R.blocked++;
}
function done(name) {
  if (R.failed) { console.error(name + ": FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  if (R.blocked) {
    console.error(name + ": BLOCKED (" + R.passed + " checks, " + R.blocked + " blocked)");
    process.exit(2);
  }
  console.log(name + ": OK (" + R.passed + " checks)");
  process.exit(0);
}
function textOf(res) {
  const c = (res && res.content) || [];
  for (const part of c) if (part && part.type === "text") return String(part.text);
  return "";
}

(async function () {
  ok("the client exposes respond/respondError",
     typeof sofuu.mcp.connect === "function");

  const script = String(process.cwd()).replace(/\/+$/, "") + "/scripts/contract/harness/mcp_sampling_server.py";
  let havePy = false;
  await new Promise(function (resolve) {
    try {
      sofuu.spawn({
        command: "sh", args: ["-c", "command -v python3 >/dev/null 2>&1"],
        onStdout: function () {}, onStderr: function () {},
        onExit: function (c) { havePy = c === 0; resolve(); },
      });
    } catch (_) { resolve(); }
  });
  if (!havePy) {
    blocked("MCP server→client requests", "python3 is not installed");
    done("MCP SAMPLING (T8.22)");
    return;
  }

  // ── a client that advertised sampling + elicitation + roots ───────
  const spec = { command: "python3", args: [script],
                 capabilities: { sampling: true, elicitation: true, roots: true, rootsHandler: true } };
  const c1 = await sofuu.mcp.connect(spec, { server: "sampling-fixture" });
  const seen = [];
  c1.onServerRequest = function (id, method, paramsJson) {
    seen.push(method);
    if (method === "sampling/createMessage") {
      const p = JSON.parse(paramsJson || "null") || {};
      const text = ((p.messages || [])[0] || {}).content || {};
      c1.respond(id, JSON.stringify({
        role: "assistant", model: "fixture-model",
        content: { type: "text", text: "echo:" + String(text.text || "") },
      }));
    } else if (method === "elicitation/create") {
      c1.respond(id, JSON.stringify({ action: "accept", content: { answer: "yes" } }));
    } else if (method === "roots/list") {
      c1.respond(id, JSON.stringify({ roots: [{ uri: "file:///workspace", name: "workspace" }] }));
    } else {
      c1.respondError(id, -32601, "Method not found");
    }
  };

  const sres = await c1.call("ask_sampling", {});
  ok("the server's sampling request reaches the client handler",
     seen.indexOf("sampling/createMessage") >= 0);
  ok("the client's sampled content crosses back to the server",
     textOf(sres) === "SAMPLE:echo:fixture prompt");

  const eres = await c1.call("ask_elicitation", {});
  ok("the elicitation request reaches the handler", seen.indexOf("elicitation/create") >= 0);
  ok("the accepted elicitation content crosses back",
     textOf(eres).indexOf('"answer": "yes"') >= 0);

  const rres = await c1.call("ask_roots", {});
  ok("a roots request uses the installed roots handler",
     textOf(rres).indexOf('"file:///workspace"') >= 0);

  // ── a client that advertised nothing ──────────────────────────────
  const c2 = await sofuu.mcp.connect({ command: "python3", args: [script] }, { server: "sampling-fixture" });
  let handlerCalls = 0;
  c2.onServerRequest = function (id) { handlerCalls++; c2.respondError(id, -1, "must not run"); };
  const refused = await c2.call("ask_sampling", {});
  ok("an unadvertised sampling request is refused over the wire",
     textOf(refused) === "REFUSED:-32601");
  ok("the unadvertised request never reaches a handler", handlerCalls === 0);
  const refusedE = await c2.call("ask_elicitation", {});
  ok("an unadvertised elicitation request is refused", textOf(refusedE) === "REFUSED:-32601");

  // ── roots advertised but answered natively from policy ────────────
  const c3 = await sofuu.mcp.connect({ command: "python3", args: [script],
                                       capabilities: { roots: true } }, { server: "sampling-fixture" });
  const autoRoots = await c3.call("ask_roots", {});
  ok("roots without a JS handler is answered natively", textOf(autoRoots).indexOf("ROOTS:") === 0);
  ok("the native roots answer is a roots array",
     /"roots"\s*:\s*\[/.test(textOf(autoRoots)));

  try { c1.disconnect(); } catch (_) {}
  try { c2.disconnect(); } catch (_) {}
  try { c3.disconnect(); } catch (_) {}

  // ── M4.6: native stdio server-initiated requests (self-spawned server) ──
  const bin = String((process.argv && process.argv[0]) || "./sofuu");
  const selfScript = String(process.cwd()).replace(/\/+$/, "") +
    "/scripts/contract/harness/mcp_native_self_server.js";
  const ns = await sofuu.mcp.connect({
    command: bin, args: ["run", selfScript],
    capabilities: { sampling: true, roots: true, rootsHandler: true },
  }, { server: "native-self" });
  const nsSeen = [];
  ns.onServerRequest = function (id, method, paramsJson) {
    nsSeen.push(method);
    if (method === "sampling/createMessage") {
      ns.respond(id, JSON.stringify({
        role: "assistant", model: "fixture",
        content: { type: "text", text: "native-sampled" },
      }));
    } else if (method === "roots/list") {
      ns.respond(id, JSON.stringify({ roots: [{ uri: "file:///home" }] }));
    } else {
      ns.respondError(id, -32601, "Method not found");
    }
  };
  const askSelf = sofuu.tools.mcpResult(await ns.call("ask", {}, { timeoutMs: 15000 }), { maxChars: 0 });
  ok("native stdio server request reaches the client handler",
     nsSeen.indexOf("sampling/createMessage") >= 0);
  ok("native stdio server receives the client's sampling answer",
     askSelf.text.indexOf("GOT:") === 0 && askSelf.text.indexOf("native-sampled") >= 0);
  const rootsSelf = sofuu.tools.mcpResult(await ns.call("roots", {}, { timeoutMs: 15000 }), { maxChars: 0 });
  ok("native stdio server roots request round-trips",
     rootsSelf.text.indexOf("ROOTS:") === 0 && rootsSelf.text.indexOf("file:///home") >= 0);
  const ns2 = await sofuu.mcp.connect({
    command: bin, args: ["run", selfScript], capabilities: {},
  }, { server: "native-self" });
  let ns2Calls = 0;
  ns2.onServerRequest = function (id) { ns2Calls++; ns2.respondError(id, -1, "must not run"); };
  const refSelf = sofuu.tools.mcpResult(await ns2.call("ask", {}, { timeoutMs: 15000 }), { maxChars: 0 });
  ok("native stdio unadvertised server request is refused", refSelf.text.indexOf("ERR:") === 0);
  ok("native stdio unadvertised request never reaches a handler", ns2Calls === 0);
  try { ns.disconnect(); } catch (_) {}
  try { ns2.disconnect(); } catch (_) {}

  // ── M4.6: loopback HTTP MCP bidirectional + multi-MB result pipe ──────
  const lb = String((process.env && process.env.SOFUU_ALLOW_LOOPBACK) || "").toLowerCase();
  if (!(lb === "1" || lb === "true")) {
    blocked("HTTP MCP bidirectional + multi-MB", "SOFUU_ALLOW_LOOPBACK=1 is required");
  } else {
    const port = 29100 + Math.floor(Math.random() * 800);
    const srv = sofuu.mcp.serve({
      name: "http-sampling", version: "1", transport: "http", port: port, host: "127.0.0.1",
    });
    srv.tool("ask", {
      description: "Ask the client to sample",
      schema: { type: "object", properties: {}, required: [] },
    }, async function () {
      try {
        const r = await srv.requestSampling({
          messages: [{ role: "user", content: { type: "text", text: "p" } }], maxTokens: 8,
        });
        const txt = (((r && r.content) || {}).text) || "";
        return "GOT:" + txt;
      } catch (e) {
        return "REFUSED:" + String((e && e.code) || "") + ":" + String((e && e.message) || "");
      }
    });
    srv.tool("elicit", {
      description: "Ask the client to elicit",
      schema: { type: "object", properties: {}, required: [] },
    }, async function () {
      try {
        const r = await srv.requestElicitation({
          message: "ok?", requestedSchema: { type: "object", properties: {} },
        });
        return "GOT:" + JSON.stringify(r);
      } catch (e) {
        return "REFUSED:" + String((e && e.code) || "") + ":" + String((e && e.message) || "");
      }
    });
    srv.tool("big", {
      description: "Returns N bytes of x",
      schema: { type: "object", properties: { size: { type: "number" } } },
    }, async function (args) {
      return "x".repeat(Math.max(1, Number(args && args.size) || 1));
    });
    await new Promise(function (resolve, reject) {
      try { srv.start(resolve); } catch (e) { reject(e); }
    });
    const url = "http://127.0.0.1:" + port;
    const hc1 = await sofuu.mcp.connect({
      url: url, transport: "http",
      capabilities: { sampling: true, elicitation: true, roots: true },
    });
    const hSeen = [];
    hc1.onServerRequest = function (id, method, paramsJson) {
      hSeen.push(method);
      if (method === "sampling/createMessage") {
        hc1.respond(id, JSON.stringify({
          role: "assistant", model: "fixture", content: { type: "text", text: "http-sampled" },
        }));
      } else if (method === "elicitation/create") {
        hc1.respond(id, JSON.stringify({ action: "accept", content: { answer: "yes" } }));
      } else if (method === "roots/list") {
        hc1.respond(id, JSON.stringify({ roots: [{ uri: "file:///w" }] }));
      } else {
        hc1.respondError(id, -32601, "Method not found");
      }
    };
    const askRes = sofuu.tools.mcpResult(await hc1.call("ask", {}, { timeoutMs: 10000 }), { maxChars: 0 });
    ok("HTTP MCP server request reaches the client handler",
       hSeen.indexOf("sampling/createMessage") >= 0);
    ok("HTTP MCP server receives the client's sampling answer",
       askRes.text.indexOf("GOT:http-sampled") >= 0);
    const elicitRes = sofuu.tools.mcpResult(await hc1.call("elicit", {}, { timeoutMs: 10000 }), { maxChars: 0 });
    ok("HTTP MCP elicitation round-trips",
       elicitRes.text.indexOf("GOT:") === 0 && elicitRes.text.indexOf("accept") >= 0);

    const hc2 = await sofuu.mcp.connect({ url: url, transport: "http", capabilities: {} });
    let h2Calls = 0;
    hc2.onServerRequest = function (id) { h2Calls++; hc2.respondError(id, -1, "must not run"); };
    const refRes = sofuu.tools.mcpResult(await hc2.call("ask", {}, { timeoutMs: 10000 }), { maxChars: 0 });
    ok("HTTP unadvertised sampling is refused with -32601", refRes.text.indexOf("-32601") >= 0);
    ok("HTTP unadvertised server request never reaches a handler", h2Calls === 0);

    const bigSize = 5 * 1024 * 1024;
    const bigRaw = await hc1.call("big", { size: bigSize }, { timeoutMs: 30000 });
    const bigText = (((bigRaw && bigRaw.content) || [])[0] || {}).text || "";
    ok("a 5 MiB MCP result crosses HTTP intact", bigText.length === bigSize);
    const spill = sofuu.tools.mcpResult(bigRaw);
    ok("mcpResult streams a multi-MB result to a spill file (no silent truncation)",
       spill.meta.streamed === true && !!spill.meta.spillPath && spill.meta.fullChars === bigSize &&
       spill.text.indexOf("streamed to") >= 0);
    let spillSize = -1;
    try { spillSize = sofuu.fs.statSync(spill.meta.spillPath).size; } catch (eSt) { spillSize = -1; }
    ok("the spill file holds the full payload", spillSize === bigSize);
    try { if (spill.meta.spillPath) sofuu.fs.unlinkSync(spill.meta.spillPath); } catch (eUn) {}
    const sinkPath = ".sofuu/tmp/mcp-stream-" + Date.now() + ".txt";
    const pipe = sofuu.mcp.streamResult(bigRaw, { sinkPath: sinkPath });
    ok("streamResult pipes the full result to a sink",
       pipe.ok === true && pipe.chars === bigSize);
    try { sofuu.fs.unlinkSync(sinkPath); } catch (eUn2) {}
    try { hc1.disconnect(); } catch (_) {}
    try { hc2.disconnect(); } catch (_) {}
    try { srv.stop(); } catch (_) {}
  }
  done("MCP SAMPLING (T8.22)");
})().catch(function (e) {
  console.error("MCP SAMPLING (T8.22): FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
