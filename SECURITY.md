# Security Policy

Sofuu executes agent-driven tools, spawns processes, reads and writes files, and
opens network connections on your behalf. Its security posture is therefore part
of the product, not a footnote. This page explains what is covered, how to report
a problem, and what we promise in return.

* **What R7 protects against, and what it cannot** → the Scope section below
  (guarantees and residual risks are stated there, inline)
* **Normative rules** → `docs/SPEC-RUNTIME-CONTRACT.md` §8 (R7.1–R7.9)
* **Executable evidence** → `contract/CONFORMANCE.md` (T7 cases) and
  `docs/SANDBOX.md`

---

## Supported Versions

| Version | Supported |
| :--- | :--- |
| 0.3.x | :white_check_mark: — security fixes land on `main` and in the next release |
| < 0.3 | :x: — please upgrade; no fixes are backported |

Security fixes are released as soon as they are verified. There is no
long-term-support branch; pre-1.0, `main` is the supported line.

---

## Reporting a Vulnerability

**Do not open a public GitHub issue, discussion, or pull request for a suspected
vulnerability.** Public disclosure before a fix exists puts every Sofuu user at
risk.

Send a private report to:

* **Email:** [security@sofuu.xyz](mailto:security@sofuu.xyz)
  (fallback: [hello@sofuu.xyz](mailto:hello@sofuu.xyz))
* **Subject:** `[SECURITY] <subsystem> — <one-line impact>`

### Encrypted reports

Encrypt sensitive reports to the Sofuu Security PGP key:

* **UID:** `Sofuu Security <security@sofuu.xyz>`
* **Key ID:** `71C15F6EF3326C8B` (`ed25519` sign/certify, `cv25519` encrypt)
* **Fingerprint:** `37A9 BB9C BB48 956B 2A26  AB41 71C1 5F6E F332 6C8B`
* **Expires:** `2028-12-29`

```text
-----BEGIN PGP PUBLIC KEY BLOCK-----

mDMEazTk3BYJKwYBBAHaRw8BAQdAvLqkhWyBuw+C8o22AO4P5EUh0YUxMYfniaa7
qoSJAb20I1NvZnV1IFNlY3VyaXR5IDxzZWN1cml0eUBzb2Z1dS54eXo+iLUEExYK
AF0WIQQ3qbucu0iVayomq0FxwV9u8zJsiwUCazTk3BsUgAAAAAAEAA5tYW51Miwy
LjUrMS4xMiwwLDMCGwMFCQPCZwAFCwkIBwICIgIGFQoJCAsCBBYCAwECHgcCF4AA
CgkQccFfbvMybIvMoAEApwIAjL+MlWhdHtLacNPIFMR81Oxok08SKSBanvVgUGUA
/1z9IfC1vNHDKoO4BXA9bE8mqHiPhw2BJDL7xuwId6YLuDgEazTk3BIKKwYBBAGX
VQEFAQEHQMXMrLne0D98970XQDIkCuDNGXaMpKH7NwxH15W9X8xmAwEIB4iaBBgW
CgBCFiEEN6m7nLtIlWsqJqtBccFfbvMybIsFAms05NwbFIAAAAAABAAObWFudTIs
Mi41KzEuMTIsMCwzAhsMBQkDwmcAAAoJEHHBX27zMmyLqcQBAO2nhcf8NPRQj6L1
qPi1tGL9KKMPO+vz1SqONoURZ4cHAQCnZJlWWDw6sMFV/sx6YKsDSn9Ip8NNn7aO
GoiDZ5opCA==
=U1hh
-----END PGP PUBLIC KEY BLOCK-----
```

### What to include

1. The affected surface — CLI/`sofuu run`, `sofuu chat`, TUI, `sofuu serve`,
   `libsofuu` C ABI, the sandbox, plugins, MCP, or the release/install path.
2. Sofuu version (`sofuu --version`), OS and architecture, and the exact policy
   in effect (`.sofuu/policy.json`, `--policy`, or `sofuu.policy.get()`).
3. A minimal reproduction: script, policy file, and the commands you ran. If the
   issue needs network access, describe the peer instead of pointing at a live
   host.
4. Impact: what an attacker gains (file read/write, code execution, credential
   disclosure, denial of service, policy bypass) and what preconditions they need.
5. Optional: a suggested fix or the rule id you believe is being bypassed.

Please give us a reasonable window to fix the issue before publishing. We will
credit you in the advisory unless you prefer to stay anonymous.

---

## Response commitments

| Stage | Target |
| --- | --- |
| Acknowledgement of the report | within 48 hours |
| Triage verdict (confirmed / not a vulnerability / needs info) with the affected rule id | within 5 business days |
| Fix for critical or high severity | within 7 days of confirmation |
| Fix for medium / low severity | next scheduled release |
| Public advisory | after the fix ships, coordinated with the reporter |

If a report is out of scope per the out-of-scope list below, we will say so
plainly and explain why, rather than silently closing it.

---

## Scope

**In scope** — anything that breaks a guarantee the R7 firewall makes:
policy bypass across any of the four surfaces (JS, CLI, HTTP, C ABI), shell-strip
evasion, filesystem-jail escape (`..`, symlinks, canonicalisation), network/SSRF
guard bypass, secret disclosure through events/traces/exports/errors, sandbox
escape or budget bypass, plugin shield bypass, memory-safety defects in the
TypedArray/SIMD or C-ABI boundary, and release-artifact integrity.

**Out of scope** — host/root compromise, hardware and side-channel attacks,
malicious plugins or MCP servers you chose to install, prompt-injection that
results in *allowed* actions, model behaviour, and denial of service that follows
from budgets you deliberately unset. These are documented residual risks, not
bugs — they follow from the trust model above (plugins, sandbox bridges, and
MCP servers are trusted code; redaction is key-based; symlink TOCTOU remains
on unconfined paths — confined opens use fd-held `openat`+`O_NOFOLLOW` since
2026-12-21).

## Bug bounty

There is no paid bug bounty program. We do not want to imply one exists. We do
offer public credit, a detailed write-up of the fix, and our genuine thanks.

## Hardening you can apply today

* Run high-stakes agents with `approval.mode: "always"` and a narrow
  `tools.allow`.
* Set `fs.roots` to the project directory and `fs.write: "off"` when reads are
  enough.
* Keep `net.allow` narrow and enable the agent `netPolicy.ssrf` guard.
* `fetch` resolves and pins validated IPs per redirect hop (`CURLOPT_RESOLVE`);
  run `sofuu doctor` to see the active TLS backend, and set
  `SOFUU_REQUIRE_PQC_TLS=1` to require HTTPS with `X25519MLKEM768` on every hop.
* For robotic/MAVLink links, set `SOFUU_MAVLINK_SIGNING_KEY` (64 hex chars) and optionally `SOFUU_MAVLINK_LINK_ID` to sign outgoing MAVLink v2 frames; unsigned remains the default when unset.
* For plugin provenance, ship a signed `plugins.trust.json` and require it
  (`plugins.requireSigned` or `SOFUU_REQUIRE_SIGNED_PLUGINS=1`); pin MCP
  servers by canonical path/SHA-256 under `mcp.servers.allow`.
* Verify release artifacts against `SHA256SUMS` before installing. `install.sh`
  is fail-closed: it refuses to download or install unless both release trust
  anchors are pinned and both the Ed25519 `minisign` signature and the hybrid
  `ML-DSA` envelope verify (see "Release signing keys" below).
* Run untrusted logic in `sofuu.sandbox` with explicit `fuel`, `timeoutMs`, and
  `maxMemoryMB` rather than in the host realm.
* Use the out-of-band **Scouter** engine (`/scouter` or `/health` in `sofuu chat`, or `sofuu.scouter` in scripts) to continuously monitor model context integrity and cognitive vector memory health.

---

## Release signing keys (M0.12 status: not yet provisioned)

**Current status (2026-12-19): no release signing keys are provisioned or
published yet.** Rather than silently falling back to SHA-256-only downloads,
`install.sh` now fails closed before any download when a pinned key is missing.
Until the maintainer generates offline root keys and pins their public halves:

1. `SOFUU_MINISIGN_PUBKEY` in `install.sh` remains empty and the installer
   refuses with an explicit "release signing keys are not pinned" diagnostic.
2. `SOFUU_PQC_PUBKEY` in `install.sh` remains empty for the same reason.
3. Security PGP key fingerprint is published in "Encrypted reports" above
   (`37A9 BB9C BB48 956B 2A26  AB41 71C1 5F6E F332 6C8B`, added `2026-12-30`).

**Maintainer provisioning procedure (required before the next public
release):**

1. Generate an offline `minisign` keypair (`minisign -G -p sofuu.pub -s
   sofuu.key`) and a dual root key with the ring and AWS-LC artifact tool
   (`cargo run -p sofuu-pqc --bin pqc-artifact -- keygen --out DIR --params 87`).
   Keep private keys in the release signing vault, never in the repository or CI logs.
2. Pin the public values in `install.sh`:
   `PINNED_MINISIGN_PUBKEY="RW…"` (base64) and `PINNED_PQC_PUBKEY="<hex>"`
   (3968 hex chars for ML-DSA-65 or 5248 hex chars for ML-DSA-87).
3. *(Done `2026-12-30`)* Security PGP key published in "Encrypted reports" above.
4. Sign each release manifest with `scripts/sign_release.sh` so the release
   hosts `SHA256SUMS`, `SHA256SUMS.minisig`, and `SHA256SUMS.sig.pqc.json`.
5. Verify a clean install end-to-end with real keys before publishing; the
   installer rejects missing manifests, missing helpers, malformed keys, and
   bad signatures.

**Compiled binaries:** `sofuu compile` artifacts (`SOFUU_BIN_V1`) may carry an
optional embedded Ed25519 + ML-DSA `SOFUUSIG` block, verified at boot against
pinned `SOFUU_PQC_PUBKEY` (refused outright when `SOFUU_REQUIRE_SIGNED_BIN=1`
and it is missing or mismatched). Ecosystem artifacts are dual-signed with
`scripts/sign_ecosystem_artifacts.sh`. The keys above are still not
provisioned, so no published artifact carries these signatures yet.

---

## Scouter: Tamper-Proof Mathematical Context & Memory Integrity (R7.10)

Sofuu includes **Scouter** (`crates/sofuu-core/src/rt/scouter.rs`), a dedicated, real-time observability engine designed to detect prompt injection, context hacking, and cognitive memory poisoning before they can compromise downstream agent behavior.

### 1. Pure Mathematics & Zero Machine Learning
Scouter operates **strictly via deterministic mathematics and algorithms**—it never invokes neural networks, secondary LLMs, or ML classifiers:
* **Immunity to Jailbreaks:** Because Scouter uses no learned models or neural weights, an attacker cannot jailbreak, deceive, prompt-inject, or induce hallucinations in the monitor itself.
* **Bounded Latency:** Mathematical evaluations complete in under 0.5 ms per turn with zero dynamic memory allocation spikes.

### 2. Tamper-Proof Out-of-Band State
Scouter runs as an isolated subsystem in private Rust host memory:
* **Prototype Pollution Immunity:** The global health tracking state (`AtomicU32`, `Mutex<[ScouterThreat; 32]>`) resides outside the JavaScript heap. Compromised JS scripts cannot alter Scouter's internal history or suppress active threat alerts via `Object.prototype` poisoning.
* **Anti-Terminal Spoofing:** Tool outputs and incoming streams are filtered through an ANSI control-code sanitizer (`sanitize_terminal_stream`) before terminal display. Adversaries cannot clear lines (`\x1b[2K`), jump cursors (`\x1b[H`), or forge fake `[H:100% HEALTHY]` status chips in developer terminals.

### 3. Prompt Sovereignty
Scouter is **strictly observational**:
* It never silently alters, redacts, or rewrites prompts or tool results.
* It never silently truncates, corrupts, or deletes cognitive vector memories.
* The developer and operator retain 100% prompt sovereignty. When anomalies or poisoning attempts occur, Scouter emits real-time visual alerts (interactive HUD, footer health chip `[H:score%]`, or programmatic JSON reports) so human operators and systems supervisors can intervene intentionally.

### 4. Universal Execution Coverage (Not Just TUI)
Scouter is not merely an interactive terminal widget; it is an in-process, universal runtime engine capability integrated across all execution surfaces:
* **Headless Autonomous Agents (`sofuu agent run` & `src/js/agent.js`):** Continuously scores context health after each tool turn and completed step checkpoint. Threats emit structured `scouter` and `warning` events into `.sofuu/logs/agent-<run_id>.jsonl` traces, and the run summary reports live health in both human summary lines and `--json` payloads.
* **Background Supervisor Daemons (`sofuu daemon`):** Inspects the health of unattended background agent processes.
* **HTTP API Server (`sofuu serve`):** Exposes live health metrics on `GET /health` and `GET /v1/scouter`; evaluates inbound message payloads on `POST /v1/chat/completions`.
* **Built-in Tooling (`src/js/tools.js`):** The standard `system_info` tool includes live Scouter health metrics for agents inspecting their own runtime state.
* **Programmatic API (`sofuu.scouter`):** JavaScript and TypeScript scripts have full direct access via `sofuu.scouter.contextHealth()`, `sofuu.scouter.brainHealth()`, `sofuu.scouter.status()`, and `sofuu.scouter.sanitizeAnsi()`.
* **Interactive Terminal TUI (`sofuu chat`):** Provides the `/scouter` and `/health` diagnostic HUD along with the real-time footer status chip `[H:score%]`.
