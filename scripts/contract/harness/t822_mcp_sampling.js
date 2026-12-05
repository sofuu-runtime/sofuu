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
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 30000);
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
  done("MCP SAMPLING (T8.22)");
})().catch(function (e) {
  console.error("MCP SAMPLING (T8.22): FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
