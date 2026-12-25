// t826_m4_parity.js — M4.5/M4.6/M4.7 parity checks:
//   multi-tenant serving (sessions, policies, quotas, memory isolation),
//   short-lived scoped EdDSA tokens, fail-closed http.approvals/shape scopes,
//   lossless tool_use/tool_result session export+sync, typed inspection APIs,
//   Rust schema cache (LeaseGuard) wiring, @builtin/collab $PATH lookup.
//
// RESOURCE: real: in-process serve handler + loopback serve for tenant memory;
//           scratch directories under .sofuu/. An EdDSA test token is embedded.
//
// Run: SOFUU_ALLOW_LOOPBACK=1 ./sofuu run scripts/contract/harness/t826_m4_parity.js
'use strict';
setTimeout(function () { console.error("  WATCHDOG"); process.exit(1); }, 60000);
const R = { passed: 0, failed: 0 };
function ok(label, cond) {
  if (cond) { console.log("  PASS " + label); R.passed++; }
  else { console.error("  FAIL " + label); R.failed++; }
}
function done(name) {
  if (R.failed) { console.error(name + ": FAILED " + R.failed + "/" + (R.passed + R.failed)); process.exit(1); }
  console.log(name + ": OK (" + R.passed + " checks)");
  process.exit(0);
}
async function acode(fn, want, label) {
  try { await fn(); ok(label + " (no throw)", false); }
  catch (e) { ok(label, String(e && e.code) === want); }
}

/* EdDSA test material (test-only key; exp 10 years out). */
const JWK = { kty: "OKP", crv: "Ed25519", kid: "test-ed-1",
  x: "wrPVbgwdLISTwVFMONnFQqrJxlbhzywjrs0aMVSszAk", alg: "EdDSA", use: "sig" };
const TOK_ALPHA = "eyJhbGciOiJFZERTQSIsInR5cCI6IkpXVCIsImtpZCI6InRlc3QtZWQtMSJ9.eyJzdWIiOiJzdmMtYWxwaGEiLCJ0ZW5hbnQiOiJhbHBoYSIsInNjb3BlcyI6WyJzZXNzaW9ucyIsIm1lbW9yeSJdLCJpYXQiOjE3OTc4Njg4NjEsImV4cCI6MjExMzIyODg2MX0.mGbn6zYgBcCMClfk1TvYEE23wLKtPikcKS02VAihDJEv_4xNAObGa50E8aTd6CP9eeDvNOqEvkdbxKoL7EWeDA";
const TOK_BETA = "eyJhbGciOiJFZERTQSIsInR5cCI6IkpXVCIsImtpZCI6InRlc3QtZWQtMSJ9.eyJzdWIiOiJzdmMtYmV0YSIsInRlbmFudCI6ImJldGEiLCJzY29wZXMiOlsidG9vbHMiXSwiaWF0IjoxNzk3ODY4ODYxLCJleHAiOjIxMTMyMjg4NjF9.H2AAiX9L3ZdJlCsCX0B-J3qPjbXLr5NSLJ7hrzjgz9XWw0IxNdH_ilRFXxepLyHZYs2AXb7JlLsPgvXOZW8xCg";
const TOK_EXPIRED = "eyJhbGciOiJFZERTQSIsInR5cCI6IkpXVCIsImtpZCI6InRlc3QtZWQtMSJ9.eyJzdWIiOiJzdmMtb2xkIiwidGVuYW50IjoiYWxwaGEiLCJzY29wZXMiOlsic2Vzc2lvbnMiXSwiaWF0IjoxNzk3ODYxNjYxLCJleHAiOjE3OTc4NjUyNjF9.ifTi7Eux7_oIBLrciB4pTUAdOT9Qdm53wv8Kx8c83K_qyTqCAhWcZ_NfWJ-P8lK_bSOnolts56iT6Iu48kMyBA";

function mkRes() {
  var out = { status: 0, headers: {}, chunks: [], ended: false };
  return {
    writeHead: function (s, h) { out.status = s; out.headers = h || {}; },
    write: function (s) { out.chunks.push(String(s)); },
    end: function (s) { if (s !== undefined) out.chunks.push(String(s)); out.ended = true; },
    _out: out,
  };
}
function mkReq(method, url, body, headers) {
  var h = headers || {};
  return { method: method, url: url, body: body === undefined ? '' : (typeof body === 'string' ? body : JSON.stringify(body)), headers: h };
}
function json(res) {
  try { return JSON.parse(res._out.chunks.join('')); } catch (e) { return null; }
}
function auth(token) { return { authorization: 'Bearer ' + token }; }
async function call(handler, method, url, body, headers) {
  var res = mkRes();
  await handler(mkReq(method, url, body, headers), res);
  return res;
}

(async function () {
  const A = sofuu.agent;
  sofuu.policy.set('{}');
  const root = ".sofuu/contract-t826";
  async function rmTree(path) {
    let names = null;
    try { names = sofuu.fs.readdirSync(path); } catch (_) { names = null; }
    if (Array.isArray(names)) {
      for (let i = 0; i < names.length; i++) await rmTree(path + "/" + names[i]);
      try { await sofuu.fs.rm(path); } catch (_) {}
      return;
    }
    try { sofuu.fs.unlinkSync(path); } catch (_) { try { await sofuu.fs.rm(path); } catch (_) {} }
  }
  await rmTree(root);
  try { sofuu.fs.mkdirSync(root, { recursive: true }); } catch (_) {}

  // ── 1. Multi-tenant serve handler ────────────────────────────────
  const handler = sofuu.serve.createHandler({
    token: "master-tok", project: root, brainPath: "",
    tenants: [
      { id: "alpha", token: "tok-alpha", policy: { tools: { deny: ["read_file"] }, http: { deny: ["/v1/models"] } } },
      { id: "beta", token: "tok-beta" },
      { id: "gamma", token: "tok-gamma", quotas: { maxRequestsPerMin: 2 } },
    ],
  });
  const sA = await call(handler, "POST", "/v1/sessions", { title: "alpha-sess" }, auth("tok-alpha"));
  const sAj = json(sA);
  ok("tenant alpha can create a session", sA._out.status === 200 && sAj && !!sAj.id);
  const sidA = sAj && sAj.id;
  const listA = await call(handler, "GET", "/v1/sessions", "", auth("tok-alpha"));
  const listBj = json(await call(handler, "GET", "/v1/sessions", "", auth("tok-beta")));
  ok("tenant listing is isolated to its own sessions",
     (json(listA).data || []).some(function (s) { return s.id === sidA; }) &&
     !(listBj.data || []).some(function (s) { return s.id === sidA; }));
  const turnsB = await call(handler, "GET", "/v1/sessions/" + sidA + "/turns", "", auth("tok-beta"));
  ok("another tenant cannot read turns of a session (404)", turnsB._out.status === 404);
  const delB = await call(handler, "DELETE", "/v1/sessions/" + sidA, "", auth("tok-beta"));
  ok("another tenant cannot delete a session (404)", delB._out.status === 404);
  const delA = await call(handler, "DELETE", "/v1/sessions/" + sidA, "", auth("tok-alpha"));
  ok("the owning tenant deletes its session", delA._out.status === 200);

  const modelsA = await call(handler, "GET", "/v1/models", "", auth("tok-alpha"));
  ok("tenant policy http.deny is enforced for that tenant", modelsA._out.status === 403);
  const modelsM = await call(handler, "GET", "/v1/models", "", auth("master-tok"));
  ok("the master token is not affected by tenant policy", modelsM._out.status === 200);
  const toolA = await call(handler, "POST", "/v1/tools/read_file/call",
    { arguments: { path: "README.md" } }, auth("tok-alpha"));
  ok("tenant tools.deny blocks the tool for that tenant", toolA._out.status === 403);
  const toolB = await call(handler, "POST", "/v1/tools/read_file/call",
    { arguments: { path: "README.md" } }, auth("tok-beta"));
  ok("another tenant's tools policy is independent", toolB._out.status !== 403);

  const q1 = await call(handler, "GET", "/v1/models", "", auth("tok-gamma"));
  const q2 = await call(handler, "GET", "/v1/models", "", auth("tok-gamma"));
  const q3 = await call(handler, "GET", "/v1/models", "", auth("tok-gamma"));
  ok("a tenant request-rate quota is enforced (429 E_TENANT_QUOTA)",
     q1._out.status === 200 && q2._out.status === 200 && q3._out.status === 429 &&
     json(q3).error.code === "E_TENANT_QUOTA");

  // ── 2. Fail-closed management scopes ─────────────────────────────
  const ap0 = await call(handler, "GET", "/v1/approvals", "", auth("master-tok"));
  ok("GET /v1/approvals is fail-closed without http.approvals: allow",
     ap0._out.status === 403 && String(json(ap0).error.code) === "policy_denied");
  sofuu.policy.set(JSON.stringify({ http: { approvals: "allow" } }));
  const ap1 = await call(handler, "GET", "/v1/approvals", "", auth("master-tok"));
  ok("http.approvals: allow opens the approval management surface",
     ap1._out.status === 200 && Array.isArray(json(ap1).data));
  sofuu.policy.set(JSON.stringify({ http: { strictScopes: true } }));
  const st0 = await call(handler, "GET", "/v1/tools", "", auth("master-tok"));
  ok("http.strictScopes makes absent management scopes fail closed", st0._out.status === 403);
  sofuu.policy.set(JSON.stringify({ http: { strictScopes: true, tools: "allow" } }));
  const st1 = await call(handler, "GET", "/v1/tools", "", auth("master-tok"));
  ok("explicit http.tools: allow passes under strictScopes", st1._out.status === 200);
  sofuu.policy.set('{}');

  // ── 3. Scoped EdDSA tokens ───────────────────────────────────────
  const hJwt = sofuu.serve.createHandler({
    token: "master-tok", project: root, brainPath: "",
    tokenKeys: { keys: [JWK], algorithms: ["EdDSA"] },
    scopedTokenMaxTtlSec: 10 * 365 * 24 * 3600,
    tenants: [{ id: "alpha", token: "tok-alpha" }, { id: "beta", token: "tok-beta" }],
  });
  const j1 = await call(hJwt, "GET", "/v1/sessions", "", auth(TOK_ALPHA));
  ok("a scoped EdDSA token authenticates its allowed scope (sessions)", j1._out.status === 200);
  const j2 = await call(hJwt, "GET", "/v1/tools", "", auth(TOK_ALPHA));
  ok("a scoped token is refused outside its scopes (403 E_SCOPE_DENIED)",
     j2._out.status === 403 && json(j2).error.code === "E_SCOPE_DENIED");
  const j3 = await call(hJwt, "GET", "/v1/tools", "", auth(TOK_BETA));
  ok("the tools-scoped token reaches /v1/tools", j3._out.status === 200);
  const j4 = await call(hJwt, "GET", "/v1/sessions", "", auth(TOK_BETA));
  ok("the tools-scoped token cannot reach sessions", j4._out.status === 403);
  const j5 = await call(hJwt, "GET", "/v1/sessions", "", auth(TOK_EXPIRED));
  ok("an expired scoped token is rejected (401)", j5._out.status === 401);
  const tampered = TOK_ALPHA.slice(0, -1) + (TOK_ALPHA.slice(-1) === "A" ? "B" : "A");
  const j6 = await call(hJwt, "GET", "/v1/sessions", "", auth(tampered));
  ok("a tampered scoped token is rejected (401)", j6._out.status === 401);
  const hJwtShort = sofuu.serve.createHandler({
    token: "master-tok", project: root, brainPath: "",
    tokenKeys: { keys: [JWK], algorithms: ["EdDSA"] },
    scopedTokenMaxTtlSec: 60,
  });
  const j7 = await call(hJwtShort, "GET", "/v1/sessions", "", auth(TOK_ALPHA));
  ok("a token whose lifetime exceeds the short-lived maximum is rejected (401)",
     j7._out.status === 401);
  const sJwt = await call(hJwt, "POST", "/v1/sessions", { title: "jwt-alpha" }, auth(TOK_ALPHA));
  const sidJwt = (json(sJwt) || {}).id;
  const listMaster = await call(hJwt, "GET", "/v1/sessions", "", auth("master-tok"));
  const listJwtAlpha = await call(hJwt, "GET", "/v1/sessions", "", auth(TOK_ALPHA));
  ok("a JWT tenant claim scopes its sessions to the tenant",
     !!sidJwt &&
     !(json(listMaster).data || []).some(function (s) { return s.id === sidJwt; }) &&
     (json(listJwtAlpha).data || []).some(function (s) { return s.id === sidJwt; }));

  // ── 4. Per-tenant memory isolation (real loopback server) ────────
  const memProj = root + "/mem";
  try { sofuu.fs.mkdirSync(memProj, { recursive: true }); } catch (_) {}
  const memPort = 29300 + Math.floor(Math.random() * 600);
  sofuu.serve.start({
    token: "master-tok", host: "127.0.0.1", port: memPort, project: memProj,
    brainPath: memProj + "/brain.qtsq",
    tenants: [{ id: "alpha", token: "tok-alpha" }, { id: "beta", token: "tok-beta" }],
  });
  const base = "http://127.0.0.1:" + memPort;
  let up = false;
  for (let tries = 0; tries < 80 && !up; tries++) {
    try {
      const hz = await fetch(base + "/healthz");
      if (hz.status === 200) up = true;
    } catch (_) { /* not listening yet */ }
    if (!up) await new Promise(function (r) { setTimeout(r, 25); });
  }
  ok("loopback serve started for tenant memory checks", up);
  if (up) {
    async function post(path, token, body) {
      const r = await fetch(base + path, {
        method: "POST", headers: { "content-type": "application/json", authorization: "Bearer " + token },
        body: JSON.stringify(body),
      });
      return { status: r.status, body: await r.text() };
    }
    async function get(path, token) {
      const r = await fetch(base + path, { headers: { authorization: "Bearer " + token } });
      return { status: r.status, body: await r.text() };
    }
    const ra = await post("/remember", "tok-alpha", { text: "alpha-only-memory-t826" });
    const rb = await post("/remember", "tok-beta", { text: "beta-only-memory-t826" });
    ok("both tenants can store memories in their own brain",
       ra.status === 200 && rb.status === 200);
    const la = await get("/memories", "tok-alpha");
    const lb = await get("/memories", "tok-beta");
    ok("tenant memory listings are isolated",
       la.body.indexOf("alpha-only-memory-t826") >= 0 && la.body.indexOf("beta-only-memory-t826") < 0 &&
       lb.body.indexOf("beta-only-memory-t826") >= 0 && lb.body.indexOf("alpha-only-memory-t826") < 0);
    const ca = await get("/recall?q=alpha-only-memory-t826", "tok-beta");
    ok("tenant recall cannot see another tenant's memories",
       ca.status === 200 && ca.body.indexOf("alpha-only-memory-t826") < 0);
    try { sofuu.serve.stop(); } catch (_) {}
  }

  // ── 5. Lossless tool_use/tool_result session export/import ───────
  const pairs = [
    { role: "assistant", content: null,
      tool_calls: [{ id: "call_pair_1", type: "function",
                     function: { name: "read_file", arguments: "{\"path\":\"a.txt\"}" } }] },
    { role: "tool", tool_call_id: "call_pair_1", content: "the file body" },
  ];
  const sidPair = "sess-t826-" + Math.floor(Math.random() * 1e6);
  const inDoc = {
    schema_version: 1,
    session: { id: sidPair, title: "pair test", created: "2026-12-21T00:00:00Z",
               updated: "2026-12-21T00:00:00Z", project: ".", model: "m",
               provider: "local", kind: "chat", status: "active" },
    turns: [{ id: "t1", index: 0, prompt: "hi", answer: "done", status: "done",
              usage: { in: 3, out: 4 }, tools: [], served_by: "cloud", error: null,
              tool_pairs: pairs,
              media: { images: ["data:image/png;base64,AAAA"], audio: [] } }],
    events: { format: "ndjson", path: "events.ndjson" },
  };
  const imp = JSON.parse(sofuu.session.import(JSON.stringify(inDoc)));
  ok("session import accepts the tool_pairs document", imp.ok === true && imp.id === sidPair);
  const exp = JSON.parse(sofuu.session.export(JSON.stringify({ project: ".", sid: sidPair })));
  const t0exp = (exp.turns || [])[0] || {};
  ok("export preserves the assistant tool_calls id",
     t0exp.tool_pairs && t0exp.tool_pairs[0] &&
     t0exp.tool_pairs[0].tool_calls[0].id === "call_pair_1");
  ok("export preserves the matching tool result id",
     t0exp.tool_pairs && t0exp.tool_pairs[1] &&
     t0exp.tool_pairs[1].tool_call_id === "call_pair_1" &&
     t0exp.tool_pairs[1].content === "the file body");
  ok("export preserves multimodal media fields",
     t0exp.media && Array.isArray(t0exp.media.images) && t0exp.media.images.length === 1);

  const evProj = root + "/evproj";
  try { sofuu.fs.mkdirSync(evProj, { recursive: true }); } catch (_) {}
  sofuu.events.append(JSON.stringify({
    project: evProj, sid: "sess-ev-fold",
    events: [
      { kind: "prompt", schema_version: 1, sid: "sess-ev-fold", turn_id: "sess-ev-fold-t1",
        seq: 1, ts: "2026-12-21T00:00:01Z", surface: "js", payload: { text: "hi" } },
      { kind: "tool_pairs", schema_version: 1, sid: "sess-ev-fold", turn_id: "sess-ev-fold-t1",
        seq: 2, ts: "2026-12-21T00:00:02Z", surface: "js",
        payload: { name: "tool_pairs", messages: pairs } },
      { kind: "answer", schema_version: 1, sid: "sess-ev-fold", turn_id: "sess-ev-fold-t1",
        seq: 3, ts: "2026-12-21T00:00:03Z", surface: "js", payload: { answer: "done" } },
    ],
  }));
  const syncEv = JSON.parse(sofuu.session.sync(JSON.stringify({
    project: evProj, sid: "sess-ev-fold", meta: { model: "m", provider: "local" },
  })));
  const expEv = JSON.parse(sofuu.session.export(JSON.stringify({ project: evProj, sid: "sess-ev-fold" })));
  ok("the event-log fold preserves tool_pairs through sync+export",
     syncEv.ok === true && expEv.turns && expEv.turns[0] &&
     expEv.turns[0].tool_pairs && expEv.turns[0].tool_pairs.length === 2 &&
     expEv.turns[0].tool_pairs[0].tool_calls[0].id === "call_pair_1");

  // ── 6. Typed inspection APIs (agent.inspect*) ────────────────────
  const ins = A.inspectSession(sidPair, { project: "." });
  ok("inspectSession exposes typed turn + canonical usage shape",
     ins.ok === true && ins.id === sidPair && ins.turns.length === 1 &&
     ins.turns[0].toolPairs === 2 && ins.usage.totalTokens === 7 &&
     ins.usage.promptTokens === 3 && ins.usage.completionTokens === 4);
  const insList = A.inspectSession({ project: "." });
  ok("inspectSession without an id lists sessions",
     insList.ok === true && insList.object === "list" &&
     insList.sessions.some(function (s) { return s.id === sidPair; }));
  const modelIns = A.inspectModel("gpt-4o");
  ok("inspectModel returns the model capability inspection",
     modelIns.ok === true && modelIns.model === "gpt-4o" && modelIns.caps && typeof modelIns.caps === "object");
  const toolIns = A.inspectTool({ name: "read_file" });
  ok("inspectTool returns the tool entry and policy verdict",
     toolIns.ok === true && toolIns.tool && toolIns.policy && typeof toolIns.policy.decision === "string");
  await acode(function () { return Promise.resolve().then(function () { return A.inspectTool("no_such_tool_t826"); }); },
    "E_TOOL_NOT_FOUND", "inspectTool refuses an unknown tool");
  const memIns = A.inspectMemory({ brainPath: root + "/empty-inspect.qtsq" });
  ok("inspectMemory reports a typed memory inspection",
     memIns.ok === true && typeof memIns.count === "number");

  // ── 7. Rust schema cache under LeaseGuard ────────────────────────
  ok("sofuu.schemaCache is registered by the native engine",
     !!sofuu.schemaCache && typeof sofuu.schemaCache.acquire === "function");
  sofuu.schemaCache.clear();
  const probeSpec = { name: "cache_probe_t826", description: "probe",
                      parameters: { type: "object", properties: { a: { type: "string" } } } };
  const probeSpec2 = JSON.parse(JSON.stringify(probeSpec));
  const hitsBefore = A._schemaCacheStats().hits;
  A._minifyToolSchema(probeSpec);
  A._minifyToolSchema(probeSpec2);
  ok("a fresh schema object with identical shape hits the native cache",
     A._schemaCacheStats().hits >= hitsBefore + 1);
  const scStats = JSON.parse(sofuu.schemaCache.stats());
  ok("the native schema cache counts the hit and entry",
     scStats.hits >= 1 && scStats.entries >= 1 && scStats.maxEntries > 0);
  ok("schemaCache put/get round-trip",
     sofuu.schemaCache.put("probe-k", "{\"v\":1}") === true &&
     sofuu.schemaCache.get("probe-k") === "{\"v\":1}");
  const acqRaw = sofuu.schemaCache.acquire("probe-k");
  const acq = (typeof acqRaw === "string") ? JSON.parse(acqRaw) : acqRaw;
  ok("schemaCache acquire returns a value + lease token",
     acq && acq.ok === true && acq.value === "{\"v\":1}" && acq.lease > 0);
  ok("schemaCache release drops the lease",
     sofuu.schemaCache.release("probe-k", acq.lease) === true);

  // ── 8. @builtin/collab $PATH ancestor lookup ─────────────────────
  const pathRoot = root + "/pathlookup";
  try { sofuu.fs.mkdirSync(pathRoot + "/bin", { recursive: true }); } catch (_) {}
  try { sofuu.fs.mkdirSync(pathRoot + "/builtin-plugins/collab", { recursive: true }); } catch (_) {}
  try { sofuu.fs.writeFileSync(pathRoot + "/builtin-plugins/collab/collab.ts", "// fixture\n"); } catch (_) {}
  const savedPath = String((process.env && process.env.PATH) || "");
  try {
    process.env.PATH = pathRoot + "/bin";
    const found = await sofuu.plugins._builtinPluginPath("collab", { pathOnly: true });
    ok("builtin plugin lookup finds builtin-plugins/ beside a $PATH entry ancestor",
       found === pathRoot + "/builtin-plugins/collab/collab.ts");
    const prefixRoot = root + "/prefixlookup";
    try { sofuu.fs.mkdirSync(prefixRoot + "/share/sofuu/builtin-plugins/collab", { recursive: true }); } catch (_) {}
    try { sofuu.fs.writeFileSync(prefixRoot + "/share/sofuu/builtin-plugins/collab/collab.ts", "// fixture\n"); } catch (_) {}
    process.env.PATH = prefixRoot;
    const found2 = await sofuu.plugins._builtinPluginPath("collab", { pathOnly: true });
    ok("builtin plugin lookup finds share/sofuu/builtin-plugins/ in an install prefix",
       found2 === prefixRoot + "/share/sofuu/builtin-plugins/collab/collab.ts");
  } finally {
    try { process.env.PATH = savedPath; } catch (_) {}
  }

  // cleanup scratch + imported session dir
  await rmTree(root);
  await rmTree(".sofuu/sessions/" + sidPair);
  sofuu.policy.set('{}');
  done("M4 PARITY (T8.26)");
})().catch(function (e) {
  console.error("M4 PARITY (T8.26): FAILED — " + String((e && e.stack) || e));
  process.exit(1);
});
