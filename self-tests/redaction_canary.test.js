// Migrated from tests/agent_redaction_canary_test.js (AGP-054).
//
// One redaction table for logs, traces, the run index and tool arguments.
// The canaries are synthetic; a secret that survives redaction is a leak
// regardless of where it lands. Benign operational text is asserted
// UNCHANGED - an over-eager masker corrupts real logs.
//
//   ./sofuu test self-tests/redaction_canary.test.js

import { test, expect } from "sofuu:test";

test("one redaction table covers logs, traces and tool arguments", () => {
  const A = sofuu.agent;
  const RED = A.redact;
  expect(typeof RED).toBe("function");

  const canaries = [
    ["openai key", "sk-proj-ABCDEF0123456789abcdef0123456789", "ABCDEF0123456789"],
    ["github token", "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ012345", "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"],
    ["bearer token", "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345", "abcdefghijklmnopqrstuvwxyz012345"],
    ["private key", "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----", "MIIEowIBAAKCAQEA"],
    ["email", "contact alice.wong+ops@example-corp.com today", "alice.wong+ops@example-corp.com"],
    ["payment card", "card 4111 1111 1111 1111 expires soon", "4111 1111 1111 1111"],
    ["home path", "wrote /Users/alice.secret/project/notes.txt", "/Users/alice.secret"],
  ];
  for (const [label, text, secret] of canaries) {
    const out = String(RED(text));
    expect(out.indexOf(secret)).toBeLessThan(0);
    expect(out.indexOf("REDACTED") >= 0 || out.indexOf("~") >= 0).toBe(true);
  }

  // Benign operational text must survive.
  const benign = [
    "2026-01-02 01:00:00 run finished in 42 ms",
    "order 1234567890123456 was rejected (not a card number)",
    "version 1.2.3 build 20261130",
  ];
  for (const text of benign) {
    expect(String(RED(text))).toBe(text);
  }

  // The guard table is the same table: scan finds what redact removes.
  const emailScan = A.guard.scan("alice@example.com");
  expect(emailScan && emailScan.found.some((h) => h.id === "email")).toBe(true);
  const cardScan = A.guard.scan("4111 1111 1111 1111");
  expect(cardScan && cardScan.found.some((h) => h.id === "payment-card")).toBe(true);

  const obj = { cmd: "curl -H 'Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345'", keep: 7 };
  A.guard.redactObject(obj, { mode: "mask" });
  expect(String(obj.cmd).indexOf("abcdefghijklmnopqrstuvwxyz012345")).toBeLessThan(0);
  expect(obj.keep).toBe(7);

  // OTel attributes are an explicit allowlist: no prompt, task, tool
  // arguments or result text may reach the exported span set.
  const secret = "sk-proj-ABCDEF0123456789abcdef0123456789";
  const trace = [
    { kind: "run_start", t: 1, payload: { task: "use " + secret } },
    { kind: "llm", t: 2, payload: { round: 1, usage: { promptTokens: 9, completionTokens: 2 } } },
    { kind: "tool", t: 3, payload: { name: "noop", args: { key: secret } } },
    { kind: "tool_result", t: 4, payload: { name: "noop", ok: true, result: "echo " + secret } },
  ];
  const attrText = JSON.stringify(A.otel.spans(trace, { runId: "canary-run", agent: "canary", model: "mock" }));
  expect(attrText.indexOf(secret)).toBeLessThan(0);
  expect(attrText.indexOf("abcdef0123456789")).toBeLessThan(0);
  expect(attrText.indexOf('"tool.name"') >= 0).toBe(true);
});
