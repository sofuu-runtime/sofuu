# SOFUU ARCHITECTURAL MAP & DIVISION REGISTRY

> Master blueprint for compartmentalization, ownership, and cross-subsystem isolation across Sofuu (`v0.3.0-beta`).
> This document is the single source of truth (SSOT) for division boundaries, owned files, testing harnesses, and implementation roadmaps.

---

## 1. Global Invariants & Non-Negotiable Rules

Every division operates under strict architectural boundaries to guarantee that changes in one domain never cascade or corrupt others:

1. **Binary Size Ceiling**: The primary release binary (`./sofuu`) must remain $\le 6,291,456\text{ bytes}$ ($6.0\text{ MiB}$, raised from 5.9 MiB on 2026-12-14 for the coordinator lifecycle and memory-budget work, and from 5.65 MiB on 2026-12-08 for the `sofuu lint` / `sofuu test` developer CLI). Earlier adjustments covered real runtime backends (durable atomic storage, alert sinks, unified 1500 ms robotics safety gate, and Scouter context/brain substrate) while strictly eliminating all simulated execution. Every division adding code to `sofuu-core` must pass `make size-check`.
2. **Core Compiler Generalization**: The compiler (`crates/sofuu-core/src/compiler.rs`) must remain 100% domain-agnostic. Never hardcode domain parameters (`entry_price`, `heart_rate`, `leverage`) or external APIs. All configuration enters via 12-factor hierarchy (CLI flags > ENV > Config file > Routine signature).
3. **No Auxiliary Wrappers**: Standalone agent binaries are 100% pure Kaze (`agent.kaze`). Zero auxiliary `.js` sidecars or `.sh` script wrappers.
4. **Local Models Only**: Test and benchmark harnesses must run exclusively against local GGUFs already on disk. Never initiate remote model downloads.
5. **Fail-Closed Security**: Every capability check (network, filesystem, hardware, memory) must fail closed (`E_CAP_DENIED` / reject) on missing, malformed, or empty policies. A granted capability that has no configured backend must fail closed too (`E_CAP_MISSING`); it may never report success.
6. **No Fabricated Results** (`RULES.md` §1.9): No simulated, mocked, stubbed, canned or fabricated AI, tool, MCP, memory, alert or network result may be produced in shipped code, tests, demos or benchmarks. The single exception is an explicitly selected and labelled robotics/drone *physical* simulator. Static fixtures — input strings, byte sequences, known outputs, synthetic tensors, GGUF headers — may test parsing, serialization and deterministic computation, but may never impersonate a running provider or a completed external action. `blocked` and `unverified` are recorded outcomes; a fabricated pass is not.
7. **Division Separation**: Kaze, robotics and AI stay apart. The Kaze runtime host answers only what a configured backend implements; the robotics host answers only the physical families it was explicitly selected for; and AI, tool, memory and alert traffic never falls back to a simulator or to a canned answer. A physical simulator is selected explicitly (`drone=sim` / `rover=sim`), is labelled in every result it produces, and never answers for another capability family.
8. **Beta Positioning**: Sofuu is in active beta (`v0.3.0-beta`). Features must be described accurately as Core or Experimental Preview.
9. **Zero Decorative Emojis**: Documentation, CLI banners, log outputs, and web interfaces must remain strictly professional without decorative emojis.

---

## 2. Division Index & Matrix

> Detailed specifications for every division reside in [`docs/sofuu-map/`](docs/sofuu-map/README.md).

| Division | Name | Focus & Scope | Primary Locations | Maturity | Verification Command | Detailed Specification |
|---|---|---|---|---|---|---|
| **D01** | **Core Substrate & Event Loop** | QuickJS, libuv, process lifecycle, C-API, memory allocator | `crates/sofuu-ffi/`, `crates/sofuu-capi/`, `crates/sofuu-core/src/rt/` | Core | `cargo test -p sofuu-ffi -p sofuu-core --lib rt` | [D01-core-substrate.md](docs/sofuu-map/D01-core-substrate.md) |
| **D02** | **Cognitive Vector Memory** | In-process QTSQ engine, SIMD cosine recall, CMA memory, deterministic embedder | `crates/sofuu-core/src/domains/memory/`, `crates/sofuu-core/src/embedding/` | Core | `cargo test -p sofuu-core --lib domains::memory` | [D02-cognitive-memory.md](docs/sofuu-map/D02-cognitive-memory.md) |
| **D03** | **Autonomous AI Agents** | Turn-block context retention, sub-agent delegation, reflection, agent routines | `src/js/agent.js`, `crates/sofuu-core/src/chat.rs` | Core | `make bc-check` | [D03-autonomous-agents.md](docs/sofuu-map/D03-autonomous-agents.md) |
| **D04** | **Tool Belt & Protocol Gates** | Sandboxed in-process tools, SSRF firewall, native MCP client & host | `crates/sofuu-core/src/mcp/`, `crates/sofuu-core/src/rt/policy.rs` | Core | `cargo test -p sofuu-core --lib mcp` | [D04-tool-belt-mcp.md](docs/sofuu-map/D04-tool-belt-mcp.md) |
| **D05** | **Kaze Language & Compiler** | Declarative `.kaze` AST, linear arena VM, capability gates, supervisor daemon | `kaze/`, `crates/sofuu-core/src/domains/kaze/`, `crates/sofuu-core/src/compiler.rs`, `example-agents/` | Core | Policy-compliant Kaze checks (see D05) | [D05-kaze-compiler.md](docs/sofuu-map/D05-kaze-compiler.md) |
| **D06** | **Hardware Inference Engine** | GGUF/SafeTensors loaders, Metal GPU shaders, NEON/AVX2 kernels, quantization | `crates/sofuu-core/src/domains/infer/`, `crates/sofuu-core/src/ml/` | Experimental Preview | `cargo test -p sofuu-core --lib domains::infer` | [D06-hardware-inference.md](docs/sofuu-map/D06-hardware-inference.md) |
| **D07** | **Robotics, Drones & Edge** | MAVLink 2.0 protocol, GPIO pulse timers, physical safety gates, telemetry | `crates/sofuu-core/src/domains/robotics/`, `kaze/src/hardware.rs` | Preview (live actuation unverified) | `cargo test -p sofuu-core --lib domains::robotics` | [D07-robotics-edge.md](docs/sofuu-map/D07-robotics-edge.md) |
| **D08** | **CLI, Interactive TUI & REPL** | `sofuu` CLI flags, full-screen `chat` TUI, interactive REPL, inspector | `src/js/chat_tui.js`, `crates/sofuu-core/src/main.rs` | Core | `./sofuu doctor` | [D08-cli-interactive-tui.md](docs/sofuu-map/D08-cli-interactive-tui.md) |
| **D09** | **Mobile & Native Embeddings** | Android C-API/APK, `sofuu-android-v-2` GPU rewrite, Swift Package Manager (iOS/macOS), CocoaPods | `sofuu-android/`, `sofuu-android-v-2/`, `sofuu-ios/`, `crates/sofuu-capi/` | Core / Edge | `cargo test -p sofuu-capi` | [D09-mobile-native-embeddings.md](docs/sofuu-map/D09-mobile-native-embeddings.md) |
| **D10** | **Desktop App Presentation** | Tauri GUI shell, isolated GTK/WebKit presentation layer | `sofuu-desktop/` | Experimental Preview | `cd sofuu-desktop && npm run build` | [D10-desktop-app.md](docs/sofuu-map/D10-desktop-app.md) |
| **D11** | **Public Surface & Operations** | Documentation, landing page (`sofuu.xyz`), npm distribution, Cloudflare Pages | `sofuu-landing/`, `npm/`, `docs/`, `README.md`, `CHANGELOG.md`, `sofuu-map.md` | Public Operations | `cd sofuu-landing && npm run build` | [D11-public-surface-operations.md](docs/sofuu-map/D11-public-surface-operations.md) |
| **D12** | **Native GPU UI Engine, Effects & Emulator** | 120 FPS GPU UI compositor, native shaders (MSL, GLSL/SPIR-V), `sofuu-emu` headless emulator & visual audit, external `sofuu-ui` crate | `sofuu-ui/`, `crates/sofuu-gpu/`, `crates/sofuu-emu/`, `sofuu-ui/`, `src/js/ui.js` | Core / Live | `cargo test -p sofuu-ui -p sofuu-gpu -p sofuu-emu` | [D12-native-gpu-ui.md](docs/sofuu-map/D12-native-gpu-ui.md) |

---

## 3. Detailed Division Specifications

### Division 01: Core Substrate & Event Loop (D01)
> Detailed Specification: [`docs/sofuu-map/D01-core-substrate.md`](docs/sofuu-map/D01-core-substrate.md)
* **Mission**: Provide the deterministic, low-latency foundation for all JavaScript, TypeScript, and native execution.
* **Owned Files**:
  * `crates/sofuu-ffi/` (QuickJS C bindings, libuv integration, build scripts)
  * `crates/sofuu-capi/` (Exported C ABI for foreign runtimes)
  * `crates/sofuu-pqc/` (Hybrid X25519 + ML-KEM-768 post-quantum cryptography crate)
  * `crates/sofuu-core/src/rt/` (Engine bootstrap, microtask queues, timer loops, `budget_governor`, `supervisor`, `continuity`, `runtime_control`, `brain_worker`/`brain_binding`, `ui_worker`, `agent_worker`)
* **Architectural Boundaries**:
  * Must never depend on high-level agent routines or domain-specific logic.
  * Subsystem initialization must fail fast on error (`init_subsystems(ctx).expect(...)`).
  * Binary size impact must be monitored on every dependency addition.
* **Active Tasks**:
  - [x] Integrate CMake fallback for vendored libuv builds on clean clones (F-15).
  - [x] Enforce fail-fast runtime panic on subsystem initialization failure (F-06).
  - [x] Optimize QuickJS microtask queue drain latency under saturated event loops.
  - [x] PLAN-UNIFIED-DIAGNOSTICS: Complete unified diagnostics implementation across all 11 divisions: versioned v1 JSON contract, source excerpts with masked literals, multiline caret rendering, cross-domain error classifier (52 codes), postmortem crash cards, and JS surface (`sofuu.diagnostics.{classify,make,event}`).
  - [x] AUDIT-REMEDIATION-2026-11-08: Complete core substrate tasks — microtask queue drainage on 1M chained promises (CLI-054), native `node:crypto` hashing (SHA-1/MD5/SHA-256/SHA-512/HMAC via `rt/digest.rs`) (JR-053), and `sofuu.spawn()` handle contract with ENOENT rejection (JR-073, JR-077).
  - [x] PLAN-SCOUTER: Tamper-proof mathematical context & cognitive brain health monitor substrate (`crates/sofuu-core/src/rt/scouter.rs`, `sofuu.scouter.*`).
  - [x] PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE (L1–L6): Implemented `BudgetGovernor`, governed QuickJS heaps, lease-based `Supervisor`, L1/L2 continuity caches (`UiWarmContext`/`AgentWarmContext`), `W_BRAIN`/`W_UI`/`W_AGENT`, `McpSchemaCache`, `serve.js` adaptive caps/spill, and the full `whole_system_lifecycle_gate.py --strict` pass.
  - [x] PLAN-SOFUU-MEMORY-ALLOCATOR-ARCHITECTURE (A0–A6, `crates/sofuu-alloc`, 2026-12-14): zero-dep OS VM substrate, per-subsystem `MemoryAccount` registry + `purge(tier)`, bump arenas, atomic-bitmap slabs, tiered zero-copy buffer pool, QuickJS `JS_NewRuntime2`/`uv_replace_allocator`/`sofuu_rt_trim_memory` bridges, feature-gated small slab + retention benchmark. Receipts: allocator plan §6–§7, `docs/plans/receipts/allocator-retention-2026-12-14.json`; `make size-check` 6,278,304 B. Verified 2026-12-15: ABI 63/63 (acknowledged `sofuu_rt_trim_memory`), full `rt::` 484/484, `sdk-verify` 6/0, headless C samples green; `ui-gates` green apart from the pre-existing goldens. Deferred: native `.qtsq` reader, GPU explicit arena, A3 events adoption, Linux/mobile execution.
  - [x] PLAN-FIX-AND-COMPLETE-LIFECYCLE-AND-BUDGETS (`LC1–LC7`, Fix Plan A, 2026-12-15 audit, verified on macOS arm64): `W_MCP` admission/registration + `mcp_process_lifecycle` proof gate, real `PidOnly::try_exit()` (non-stealing `waitid`/Windows wait) + identity-guarded RSS cap, explicit `emu-serve` teardown + deterministic error propagation, bounded `win_job` handle registry (`MAX_JOB_HANDLES=1024`, sweep/release), parent-death `orphan_guard` + Linux `PR_SET_PDEATHSIG` (`real_world_gates` `orphan_sweep` PASS 1 ms), per-loop HTTP state + C-ABI loop pin (`config_defaults_do_not_leak_across_runtimes` 0.09 s; full C-ABI 77/0/1), warning cleanup (0 non-frozen; 29 frozen/vendored remain). Evidence: lifecycle gate 22/22 PASS, real-world 3/0/1, `rt::` 488, size 6,276,608 B, receipts `docs/plans/receipts/{lifecycle-fix,real-world-fix}-2026-12-15.json`. **Blocked/unverified:** native `.qtsq` worker codec (no QTSQ checkout/reader+manifest API), Linux/Windows CI/runtime tests (macOS host, CI matrix macOS-only), Windows `win_job` runtime tests. Plan: `docs/plans/PLAN-FIX-AND-COMPLETE-LIFECYCLE-AND-BUDGETS.md`.
  - [x] PLAN-FIX-AND-COMPLETE-CUSTOM-ALLOCATOR (`CA1–CA6`, Fix Plan B, 2026-12-15 audit, verified on macOS arm64): iOS `MADV_FREE_REUSABLE` decommit cfg, `SlabPool::free_raw` lock-first/UAF + double-free guard, `uv_replace_allocator` `Once`/`UV_EBUSY`/`cheap` alignment+magic+slot hardening, 16-byte compact header + slot table + 4 KiB batched quota, `FLUSH_ARENA` `new_shared`, `SlabPool` `PromiseHandle` production owner, pooled `sofuu-emu` capture/PNG + job arena, `sofuu-ui` EDT scratch arena + DrawList spike trim, Kaze hard-capped VM arena (`E_KAZE_MEMORY` test), HNSW visited-bitset arena, MCP `LineBuf` `PageBuf`, non-Metal GL staging arena + `PixelBuf` (Metal zero-copy intact). Evidence: `sofuu-alloc` 57/57 (64/64 features, clippy clean), `allocator_retention.py` 3/3 PASS (+320 KiB/20 jobs, +0 KiB/100 turns, `libuv_metered: true`), receipt `docs/plans/receipts/allocator-retention-2026-12-15.json`. **Blocked/unverified:** `.qtsq` `MappedSegment` (codec slice API/QTSQ checkout absent), ASan/TSan, iOS/Linux/Android/Windows VM/decommit execution, nested `sofuu-ui` tests (corrupt local registry checksum), pre-existing `ui-goldens` 10/20 drift, documented partial CA4 limits. Plan: `docs/plans/PLAN-FIX-AND-COMPLETE-CUSTOM-ALLOCATOR.md`.
  - [x] PLAN-UNIFIED-COORDINATOR-LIFECYCLE-AND-MEMORY-BUDGETS (U0–U5, 2026-12-14): `WorkerClass::Emu`/`Subprocess` + ephemeral `Supervisor` slots, `admit_spawn` fail-closed with `E_MEM_BUDGET`/`E_UI_MEM_BUDGET`, bounded emu waits (`E_UI_EMU_TIMEOUT`), sustained-RSS watchdog, `RLIMIT_AS`/Windows Job Objects on the Windows seams (JS, emu) with parity calls in `W_UI`/`W_BRAIN`, persistent `sofuu-emu serve` with EOF/30 s idle exit and self-guard, macOS memory-pressure observer, `ActivityScheduler` phases, env-clamped emoji atlas, and seven new process-level gates (21 gates total, `--strict`). Residuals: native `.qtsq` worker codec, Windows runtime parity, Linux CI execution.
  - [x] PLAN-UI-CATALOG-EXPANSION-AND-PQC-SECURITY (`PQC1`+`PQC2`+`PQC3` slice): Standalone `crates/sofuu-pqc` crate (ML-KEM-768 + X25519 hybrid; ML-DSA-65 **and** ML-DSA-87 dual envelopes/manifests, 2026-12-10; ChaCha20-Poly1305 AEAD, 2026-12-11); `ui_bridge`/`install.sh` fail-closed verification lands when `SOFUU_PQC_PUBKEY` is pinned; PQC3 LAN tunnel server+client crypto shipped behind opt-in `--features pqc-lan` (default binary unchanged for the size cap; loopback handshake/echo/MITM/replay test passes) — mobile bridge wiring/device runtime, `PQC4` Android-release attestation, and root-key publication remain open. Catalog tiers R3 (`kit-r3-viz-media`, 24) + long-tail (`kit-r4-full`, 16) shipped 2026-12-10 — see D12.

---

### Division 02: Cognitive Vector Memory Subsystem (D02)
> Detailed Specification: [`docs/sofuu-map/D02-cognitive-memory.md`](docs/sofuu-map/D02-cognitive-memory.md)
* **Mission**: Deliver microsecond-level in-process vector storage and associative memory without running external database daemons.
* **Owned Files**:
  * `crates/sofuu-core/src/domains/memory/` (QTSQ memory substrate, CMA allocator, memory index)
  * `crates/sofuu-core/src/embedding/` (Local deterministic 768-dim embedder, embedding cache)
  * `crates/sofuu-core/src/brain_cmd.rs` (Memory CLI operations: export, recall, vacuum)
* **Architectural Boundaries**:
  * Zero external database servers required (no Milvus, Chroma, Pinecone, or Redis).
  * Offline embeddings (`sofuu.ai.embedLocal`) must remain deterministic, zero-model-weights, and microsecond fast.
  * In-process vector recall must execute with SIMD acceleration (ARM NEON / x86_64 AVX2).
* **Active Tasks**:
  - [x] Standardize offline deterministic 768-dimension embedding API.
  - [x] Implement memory compaction and retention decay curve algorithms.
  - [x] AUDIT-REMEDIATION-2026-11-08: Complete memory integrity tasks — path validation rejecting empty/directory paths (MEM-003, MEM-004), corrupt file preservation (MEM-013), post-close access `E_LOCKED` protection (MEM-024), and immediate 65KB record ceiling validation.
  - [x] PLAN-REAL-EXECUTION R3: Cross-process durable memory persistence host (`memory=durable`, `memory=file:<path>`) with atomic commits and store isolation (`bb98aaa65`).
  - [x] Attenuated co-recall damping, exponential memory decay, and structural prompt fencing.
  - [ ] Add zero-copy memory-mapped QTSQ persistence validation for multi-process concurrency.

---

### Division 03: Autonomous AI Agents & Sub-Agents (D03)
> Detailed Specification: [`docs/sofuu-map/D03-autonomous-agents.md`](docs/sofuu-map/D03-autonomous-agents.md)
* **Mission**: Provide lightweight, multi-turn autonomous agent loops with turn-block context retention and hierarchical delegation.
* **Owned Files**:
  * `src/js/agent.js` and snapshots `src/js/agent.bc`, `src/js/agent.bc.gz`
  * `crates/sofuu-core/src/agent_main.rs` (Agent runtime entry point)
  * `crates/sofuu-core/src/chat.rs` (Agent context retention and session state)
* **Architectural Boundaries**:
  * Bytecode snapshots must stay strictly in sync with driver JS (`make bc-check`).
  * Sub-agent execution must remain sandboxed with scoped memory access.
  * Context retention must prioritize semantic turn-blocks over unbounded raw history.
* **Active Tasks**:
  - [x] Purge outdated branding comments in favor of "turn-block context retention" (F-08).
  - [x] Recompile and lock QuickJS bytecode snapshots (12/12 match verified in `make bc-check`).
  - [x] AUDIT-REMEDIATION-2026-11-08: Complete agent loop hardening — turn-block context retention with consolidated parallel tool call emission (AG-025b), `maxDepth=0` preservation (AG-044/049), provider latency accounting against `maxWallMs` (AG-043), and sensitive credential / home directory path redaction in run logs (AG-101/102).
  - [x] Remove the canned agent-loop fallback: the provider registry carries no substitute provider, and a capability that is refused is a typed error rather than a fixed answer.
  - [ ] Expand sub-agent result synthesis protocol for parallel delegation trees.

---

### Division 04: Native Tool Belt & Protocol Gates (D04)
> Detailed Specification: [`docs/sofuu-map/D04-tool-belt-mcp.md`](docs/sofuu-map/D04-tool-belt-mcp.md)
* **Mission**: Host in-process execution tools and native Model Context Protocol (MCP) clients and servers behind strict security firewalls.
* **Owned Files**:
  * `crates/sofuu-core/src/mcp/` (Native MCP protocol implementation, JSON-RPC transport)
  * `crates/sofuu-core/src/rt/policy.rs` (SSRF firewall, jailroot enforcer, capability arbiter)
  * `crates/sofuu-core/src/http/` (Internal HTTP server and client with connection pooling)
* **Architectural Boundaries**:
  * SSRF checks must deny private/loopback subnets unless explicitly permitted by policy.
  * Native tools must never bypass the policy evaluator (`evaluate_policy`).
  * Process execution tools must enforce strict timeout limits and resource quotas.
* **Active Tasks**:
  - [x] Fix SSRF private subnet check ordering when loopback testing mode is active (F-14).
  - [x] Eliminate unchecked binary payload decodes in tool communication (F-05).
  - [x] AUDIT-REMEDIATION-2026-11-08: Complete tool belt and protocol gates — SSRF loopback alignment across URL filters and socket gates with strict private/metadata blocking (JR-090, JR-092), MCP disconnect idempotency and process-group signal isolation (MC-017), and dynamic MCP stdio line buffer up to 32MB (MC-019).
  - [x] Gate dispatch before the backend is reached: a denied tool receives no request at all, and a lost response after a possibly effectful call is reported as an unknown outcome instead of being retried (`scripts/test-real-mcp-file.py`).
  - [ ] Add streaming MCP tool response pipes for large file operations.

---

### Division 05: Kaze Language, VM & Standalone Compiler (D05)
> Detailed Specification: [`docs/sofuu-map/D05-kaze-compiler.md`](docs/sofuu-map/D05-kaze-compiler.md)
* **Mission**: Kaze is intended as a general-purpose language within AI, spanning software applications and AI-powered physical systems. This is not a general-purpose language for all computing. Today's supported routines and integrations are narrower than that vision; see [KAZE-VISION.md](KAZE-VISION.md) and the per-engine evidence below.
* **Implementation direction**: Independently authored Kaze core; explicit, documented external system and security providers are permitted. Kaze is actively architected for self-hosting as a zero-overhead systems language (C/C++ speed, Rust safety, high-level human phrasing, 32-bit & 64-bit cross-target support; see `docs/plans/PLAN-KAZE-SELF-HOSTED-SYSTEMS-LANGUAGE.md`). Review existing core dependencies individually and do not remove them before a suitable replacement is verified.
* **Dual source forms**: One language with human-oriented and machine-oriented syntaxes, sharing identical AST program semantics, resource limits, capability gates and authorization. The machine syntax is a tagged prefix-tree S-expression format `(kaze (format 1) ...)` with transparent detection in `parse()`, bidirectional conversion (`to-machine` and `to-human` CLI commands and JS APIs), and trace parity between human and machine forms. See `docs/plans/PLAN-KAZE-DUAL-SYNTAX.md`.
* **Owned Files**:
  * `kaze/` (Separate standalone Kaze 1.0 repository, CLI, compiler, VM, and documentation)
  * `crates/sofuu-core/src/domains/kaze/` (Shipped parser, checker, bytecode compiler, arena VM, capability gates, and runtime bridge; aliased as `crate::sfs`)
  * `crates/sofuu-core/src/script_cmd.rs` (`sofuu script` CLI, including `.kazebc` compilation and execution)
  * `crates/sofuu-core/src/compiler.rs` (Runtime standalone binary compiler)
  * `example-agents/` (`local_brief/`, `quant_sentinel/`, `med_protocol/`, `agri_sentinel/`)
* **Implementation and Verification**:
  * Standalone Kaze reports language version `1.0` and uses bytecode format `4`; its dated, per-item tagged [implementation inventory](https://github.com/sofuu-runtime/kaze/blob/main/docs/KAZE-1.0-REFERENCE.md) is in the separate Kaze repository. The embedded engine in Sofuu also reports language version `1.0`. Its current source writes format `2` with statement-line metadata and can read formats `1`, `2`, and `4` (including format 4 modules from the standalone prototype). Both engines implement the unified 47-opcode contract (vectors, geodesy math, try/otherwise fault tolerance, link-loss) with 0 verb drift and 0 opcode drift verified by `scripts/kaze-drift-check.sh --strict`.
  * **Version alignment:** Standalone and Sofuu are fully aligned on the shared Kaze 1.0 contract and report version `1.0`. See `kaze/docs/VERSION-ALIGNMENT.md`.
  * The docs site's [`/kaze/`](https://docs.sofuu.xyz/kaze/) page links to a dated [`/kaze/reference/`](https://docs.sofuu.xyz/kaze/reference/) snapshot of the standalone 1.0 inventory. Update `docs-page-2/src/content/kaze.mdx` and `reference.mdx` when the standalone inventory changes. Published Kaze binaries remain separately unverified.
  * The standalone source requires explicit grants and a valid policy, refuses unavailable non-robotics backends, and requires labelled opt-in for drone/rover simulation. Its live drone actuation is disabled because its own heartbeat and per-field freshness checks remain incomplete; see the [standalone roadmap](https://github.com/sofuu-runtime/kaze/blob/main/docs/ROADMAP.md). Separately, Sofuu's embedded robotics `kaze_live.rs` and `mavlink_gate.rs` contain 1500 ms freshness checks. These do not establish standalone safeguards, physical-hardware verification or release compatibility.
  * **Embedded Kaze fail-closed work, 2026-11-11:** At this dated baseline, grants and an R7 policy with explicit `tools.allow` or `tools.deny` were required, a per-run CMA backend was available when selected, and unavailable non-robotics operations refused instead of returning fabricated success. Later async AI/tool, persistent memory and alert work is described below. Drone/rover simulation requires explicit labelled selection; live drone and GPIO dispatch remains disabled. The local debug build passed scoped checks; published artifacts remain unverified. See [embedded capability status](KAZE-EMBEDDED.md).
  * **Embedded Kaze async bridge, 2026-11-13 (source commit `544c680c8`):** `sofuu.kaze.runAsync` and its `sofuu.sfs` alias suspend at authorized AI/tool requests, apply active host policy before dispatch, bound serialized requests, validate `ai.classify` results against requested labels, and report missing-model/unknown-outcome failures with Kaze diagnostics. `sofuu script run` now serves a source or `.kazebc` file that declares `ai`/`tool` through the same bridge; every other script keeps the engine-free synchronous runner and fails closed for unavailable backends. Approval-required requests are denied without a verifiable approval receipt. Debug artifact `cd0a0abef7835aad1393a4d75e82362231d2768c1f18e92e1324b5d1749b0a21` passed 99 focused embedded Kaze tests, 246 broader Kaze/compiler/memory/robotics tests, the fail-closed, per-run-memory and JS-boundary scripts, and a real model-plus-MCP journey through `sofuu.kaze.runAsync`, a compiled agent, and `sofuu script run` (source and `.kazebc`) with a configured remote provider. Local-GGUF weights, cancellation behavior, published binaries and physical hardware remain unverified.
  * **Embedded Kaze real execution remediation, 2026-11-16 (source commit `bb98aaa65`):** Real alert sinks (`alert=stdout`, `alert=stderr`, `alert=file:<path>`) stream raw bytes, enforce length bounds ($\le 1024$ B), and fail closed with `E_CAP_MISSING`. Cross-process durable memory persistence (`memory=durable`, `memory=file:<path>`) uses atomic tempfile commits. Pure-Kaze Local-GGUF execution verified across 3/3 runs on Metal GPU with pre-existing `SmolLM2-360M` weights and real MCP tool read grounding without downloads. Standalone binary size ceiling respected (standalone agent at 4.5 MiB).
  * `sofuu script compile` emits Kaze bytecode, while `sofuu compile` creates a standalone executable. The in-process APIs are exposed as `sofuu.kaze` and `sofuu.sfs`.
  * The embedded Kaze unit suite has been migrated for these changes. The ignored local `kaze_language` integration suite and repository-wide mandatory gates still include non-robotics stand-ins and require migration before they can be run under `RULES.md` §1.9. Run `make kaze-drift-check` to report differences from the prototype.
  * `kaze/`, both local Kaze documents under `docs/`, `crates/sofuu-core/tests/`, and `examples/kaze/` are gitignored local resources and may be absent in a clean checkout.
* **Architectural Boundaries**:
  * Compiler must remain 100% domain-agnostic; zero hardcoding of parameter names or external endpoints.
  * Standalone compiled binaries must support production 12-factor configuration resolution.
  * Agents must run on pure Kaze with zero auxiliary `.js` or `.sh` wrapper scripts.
  * Missing parameters must trigger structured diagnostic guidance, not runtime crashes.
  * A capability with no configured backend must fail closed (`E_CAP_MISSING`): the Kaze runtime host may never answer `ai`, `tool`, `memory` or `alert` itself, and a simulator is reachable only through an explicit, labelled `drone=sim` / `rover=sim` selection.
* **Active Tasks**:
  - [x] Align standalone and Sofuu on the shared Kaze 1.0 contract; define the contract, shared-core integration, compatibility and migration decisions, and cross-surface conformance before changing the embedded version string. See `kaze/docs/VERSION-ALIGNMENT.md`.
  - [ ] Complete standalone Kaze capability-safety verification and release compatibility decision; targeted policy, grant, backend, link-loss, and argument-gate checks are in `kaze/tests/capability_safety.rs`. Close the live-drone heartbeat and telemetry freshness gap before physical use, and migrate non-robotics stand-ins before running full release suites.
  - [ ] K0 inventory remains partial: local Kaze source and binary behavior are documented; published artifacts and any unverified backend, policy and model coverage need separate evidence.
  - [x] Address missing/empty policy handling in the standalone prototype (F-04).
  - [ ] K1 broader conformance remains open: embedded source, bytecode, JS aliases, REPL and compiled one-shot paths have recorded fail-closed progress; `sofuu.kaze.runAsync`, compiled agents and `sofuu script run` dispatch authorized AI/tool requests through bounded continuations. A real model-plus-MCP journey has recorded debug-build evidence for remote and local-GGUF configurations, and real alert and durable-memory checks are documented. Full test migration, other engines and released artifacts require separate verification; see `KAZE-EMBEDDED.md`.
  - [x] AUDIT-REMEDIATION-2026-11-08: Complete Kaze VM and Compiler remediation — recursion depth ceiling $\le 256$ (KZ-095/099), modulo-by-zero trap `error[E_KAZE_DIV0]` (KZ-035), 12-factor configuration resolution for routine parameters (KZ-079/082/084), standalone compiler unresolved import failure scrubbing (CP-075/068), and standalone top-level await (CP-007/008).
  - [x] Build and verify 4 showcase agents in `example-agents/` with automated build harness. The `paper_trader` example was retired on 2026-11-16 and replaced by `example-agents/local_brief/`, a read-only routine that reads one operator-selected local file through an authorized MCP tool and returns a real model's answer about it. The remaining three (`quant_sentinel`, `med_protocol`, `agri_sentinel`) are language examples whose capability calls fail closed; no broker, exchange, patient record, greenhouse or actuator is connected to any of them.
  - [x] PLAN-UNIFIED-DIAGNOSTICS: Kaze parser/checker and statement-level VM locations, version-2 bytecode mapping, source snippet extraction with masked literals and caret rendering, and structured parameter diagnostics (`E_KAZE_PARAM`).
  - [x] PLAN-KAZE-DUAL-SYNTAX: Tagged prefix-tree S-expression syntax `(kaze (format 1) ...)`, parser auto-detection, and bidirectional `to-machine`/`to-human` CLI commands and JS APIs.
  - [ ] Implement incremental AST caching for sub-millisecond Kaze routine compilation.

---

### Division 06: Hardware Inference Engine (D06 - Frozen `2026-12-06`)
> Detailed Specification: [`docs/sofuu-map/D06-hardware-inference.md`](docs/sofuu-map/D06-hardware-inference.md)
* **Mission**: In-process neural network inference on CPU and Apple Silicon Metal shaders for local fallback and edge nodes.
* **Status**: **FROZEN as of 2026-12-06 until explicitly resumed.** Both new development and routine test execution (`infer-tests`, `SOFUU_RUN_FROZEN_INFER=1`) remain paused to avoid unnecessary test overhead.
* **Owned Files**:
  * `crates/sofuu-core/src/domains/infer/` (GGUF parser, SafeTensors loader, tensor operators)
  * `crates/sofuu-core/src/ml/` (Quantization kernels, NEON/AVX2 math, Metal shader bindings)
* **Architectural Boundaries**:
  * Designated strictly as **[Experimental - Preview / Frozen]**. Production workloads route to external model servers or remote APIs.
  * Zero remote model downloads allowed during tests or benchmarks. Use on-disk weights only.
  * Decoupled from the primary release binary size ceiling via conditional compilation flags where necessary.
* **Active Tasks**:
  - [x] Maintain parity sweep receipts comparing in-process engine against llama.cpp.
  - [x] Retain experimental preview positioning across all documentation and landing pages.
  - [ ] Resume & benchmark KV-cache memory pressure once un-frozen by the maintainer.

---

### Division 07: Robotics, Drones & Edge Subsystems (D07)
> Detailed Specification: [`docs/sofuu-map/D07-robotics-edge.md`](docs/sofuu-map/D07-robotics-edge.md)
* **Mission**: Hardware interfacing, GPIO telemetry, and MAVLink 2.0 flight protocol integration for autonomous physical systems.
* **Maturity**: The MAVLink codec, the safety gates and the telemetry freshness path are covered by the domain test suite. Live actuation — a real drone, rover or GPIO line — is unverified and disabled: no physical device has been attached to this machine.
* **Owned Files**:
  * `crates/sofuu-core/src/domains/robotics/` (MAVLink protocol encoder/decoder, flight safety gates)
  * `kaze/src/hardware.rs` & `kaze/src/gpio.rs` (Hardware policy enforcement and pulse timer pins)
  * `crates/sofuu-core/src/drone_cmd.rs` (Robotics CLI dispatch commands)
* **Architectural Boundaries**:
  * Hardware actuations (motor throttle, servo PWM, relay switches) must fail closed on heartbeat timeout.
  * GPIO de-assert failures must log structured errors to prevent stuck actuators (F-09).
  * Geofence policy breaches must trigger immediate automatic return-to-launch (RTL) rejection.
  * An unknown, missing or stale telemetry field is refused (`E_CAP_MISSING`); it is never reported as a default reading.
  * A simulator answers only the physical families it was explicitly selected for. Inside a simulator run, every AI, tool, memory and alert operation still uses its own real configured backend or fails closed, and the result says it was a simulator run.
* **Active Tasks**:
  - [x] Add explicit error logging for pulse timer pin de-assert failures (F-09).
  - [x] Formalize MAVLink hardware policy gates with fail-closed verdicts.
  - [x] Align `TELEMETRY_MAX_AGE` to 1500 ms in `kaze_live.rs`, unifying with `mavlink_gate.rs` 1.5-second safety watchdog (`bb98aaa65`).
  - [x] Extract unified flight and ground vehicle safety rules into `crates/sofuu-core/src/domains/robotics/safety.rs` (11 unit tests, 151 total robotics unit tests passed), signed off R4 in `contract/register/robotics.md`.
  - [ ] Implement an explicit, labelled physical-test harness for SITL (Software In The Loop) regression runs; it may not stand in for hardware validation.
  - [ ] Attach physical hardware and run the release-profile hardware checks; until then the hardware rows of the capability register stay `unverified` and live dispatch stays disabled.

---

### Division 08: CLI, Interactive TUI & Developer Experience (D08)
> Detailed Specification: [`docs/sofuu-map/D08-cli-interactive-tui.md`](docs/sofuu-map/D08-cli-interactive-tui.md)
* **Mission**: Provide intuitive, zero-configuration developer interfaces from one-line scripts to interactive terminal chat.
* **Owned Files**:
  * `src/js/chat_tui.js`, `src/js/test_runner.js` and compressed bytecode snapshots
  * `crates/sofuu-core/src/main.rs` (CLI command dispatcher and flag parsing)
  * `crates/sofuu-core/src/lint_cmd.rs` & `crates/sofuu-core/src/test_cmd.rs` (`sofuu lint` / `sofuu test`)
  * `crates/sofuu-core/src/doctor.rs` (System diagnostic verification command)
* **Architectural Boundaries**:
  * Brand voice must describe Sofuu as a "runtime for AI", avoiding legacy phrases (F-07).
  * Zero decorative emojis in banners, progress bars, or error messages.
  * Fast path execution (`sofuu eval`, `sofuu run`): target sub-25ms for a specified workload and hardware; track measured results and conditions in BENCHMARKS.md.
* **Active Tasks**:
  - [x] Align TUI banner with brand voice ("runtime for AI") (F-07).
  - [x] Verify CLI argument parsing matches 12-factor configuration hierarchy.
  - [x] PLAN-UNIFIED-DIAGNOSTICS: Concise/full error rendering, caret snippet display, and postmortem crash card formatting with structured diagnostic reason and remediation help.
  - [x] AUDIT-REMEDIATION-2026-11-08: Complete CLI polish — read-only `--help` with zero disk side-effects (CLI-008/009), strict ANSI scrubbing under `NO_COLOR=1` / `TERM=dumb` (CLI-023/024), `sofuu run -` / `eval <<EOF` stdin execution (CLI-055–057), and `sofuu bundle` stdout streaming (CP-069).
  - [x] PLAN-SCOUTER-HEALTH-AND-INTEGRITY: Integrated real-time Scouter HUD context saturation and brain health monitor into terminal chat TUI (`94347eaba`).
  - [x] PLAN-SOFUU-LINT-AND-TEST-CLI: Shipped isolated `sofuu test` (`32` self-test files / `39` passed under `--strict`) and `sofuu lint`; ESM relative-import `LINT_PARSE_UNVERIFIED` (`<sofuu-parse:...>`) bug and unified scanner/Rust-side chaos harness remain open.
  - [ ] Add interactive debugging hooks (`--inspect-brk`) for Kaze VM step execution.

---

### Division 09: Mobile & Native Embeddings (D09)
> Detailed Specification: [`docs/sofuu-map/D09-mobile-native-embeddings.md`](docs/sofuu-map/D09-mobile-native-embeddings.md)
* **Mission**: Distribute the embeddable Sofuu core runtime to mobile ecosystems (Android APK/AAR, iOS/macOS frameworks).
* **Owned Files**:
  * `sofuu-android/` (Gradle project, JNI bindings, sample Android application)
  * `sofuu-ios/` (Xcode project, Swift Package Manager manifest, CocoaPods spec)
  * `bindings/android/` & `dist/` (Cross-compiled static archives for mobile targets)
* **Architectural Boundaries**:
  * Mobile runtime must compile through the clean C-ABI (`sofuu-capi`).
  * Android builds must target both `arm64-v8a` and `x86_64`.
  * iOS builds must compile clean for both physical devices (`aarch64-apple-ios`) and simulators (`aarch64-apple-ios-sim`).
* **Active Tasks**:
  - [x] Package Android standalone universal APK and arm64-v8a APK.
  - [x] Maintain Swift Package Manager (`Package.swift`) distribution artifacts.
  - [x] Host-JVM SDK check through the AAR's JNI shim (`scripts/mobile/sdk_jvm_check.sh`): streaming, cancellation, the UTF-8 boundary and the host-tool bridge run against a real temporary file. Host-JVM coverage is not device coverage.
  - [ ] Run the SDK check on an attached Android device and cover the camera path; no device has been attached, so device and camera coverage stays `unverified`.
  - [ ] Add automated Gradle build verification to continuous integration pipeline.

---

### Division 10: Desktop App Presentation (D10 - Experimental Preview)
> Detailed Specification: [`docs/sofuu-map/D10-desktop-app.md`](docs/sofuu-map/D10-desktop-app.md)
* **Mission**: Visual presentation shell and local GUI dashboard built with Tauri.
* **Owned Files**:
  * `sofuu-desktop/` (Tauri configuration, Vite frontend, GTK presentation layer)
* **Architectural Boundaries**:
  * Excluded from default workspace members (`default-members` in root `Cargo.toml`).
  * System LGPL-2.1+ dependencies (GTK, WebKitGTK) are isolated to this presentation shell (F-11).
  * The desktop application communicates exclusively via standard CLI invocation or local socket IPC.
* **Active Tasks**:
  - [x] Formally document Tauri LGPL-2.1+ GTK linkage isolation in RULES.md (F-11).
  - [ ] Complete cross-platform desktop installer packaging (macOS `.dmg`, Linux `.deb`).

---

### Division 11: Public Surface, Documentation & Operations (D11)
> Detailed Specification: [`docs/sofuu-map/D11-public-surface-operations.md`](docs/sofuu-map/D11-public-surface-operations.md)
* **Mission**: Maintain the public website, official documentation, npm package, and release delivery pipeline.
* **Owned Files**:
  * `sofuu-landing/` (Next.js public site at `sofuu.xyz`, Cloudflare Pages deployment)
  * `npm/` (Official `sofuu` CLI distribution package on the npm registry)
  * `docs/` (Architecture blueprints, audit reports, remediation plans)
  * `README.md` (Repository documentation and quickstart guides)
  * `CHANGELOG.md` (Dated release record; historical entries stay dated and labelled)
  * `sofuu-map.md` (Division boundaries and verification ownership)
* **Architectural Boundaries**:
  * Hero section must frankly communicate active beta status (`v0.3.0-beta`) with support email `hello@sofuu.xyz`.
  * Transparently communicate active beta status (`v0.3.0-beta`) without claiming finished status.
  * Zero competitor brand mentions or disparaging comparisons (F-12).
  * Cloudflare Pages deployments must pass static generation builds without uncommitted diffs.
  * A public claim is published only with a receipt: the artifact, the command, the backend and the actual result. An unexercised claim is published as unavailable or unverified, never as a working feature.
  * No public surface may present a simulated, mocked or fabricated result as a successful one. The robotics/drone physical simulator is the only exception and must be labelled wherever it appears.
* **Active Tasks**:
  - [x] Correct the public claims in `README.md`, `CHANGELOG.md` and `sofuu-map.md` against `contract/CAPABILITY-REGISTER.md` (2026-11-16): the Scouter latency and "background daemon" coverage claims, the invented `smart_edit` tool name, the MCP middleware scope and the inbound-payload health evaluation were withdrawn or corrected in place; the retired `paper_trader` example and the three language examples are described as they actually behave.
  - [ ] Audit the landing site (`sofuu-landing/`) and the npm package against the same register; they are separate public surfaces and were not covered by that pass.
  - [x] Deploy the tagged Kaze 1.0 reference page and links from the Kaze and documentation pages to Cloudflare Pages (`83536b13`); verify `/docs/kaze`, `/kaze`, `/docs`, and the existing `/map`. The clean deployment source is landing commit `20d24d3` on the local `codex/kaze-reference-deploy` branch; it has not been pushed.
  - [x] Add non-generic beta status notice and support email to landing page hero section.
  - [x] Update README with `quickstart.js` visual snippet and pure Kaze example agents demo.
  - [x] Release and publish `sofuu@0.3.0-beta.3` to npm registry.
  - [x] Deploy updated release tarballs and static site to Cloudflare Pages (`sofuu.xyz`).
  - [x] Optimize landing and documentation responsive layout for mobile viewports (360px-480px).
  - [x] PLAN-UNIFIED-DIAGNOSTICS: publish `docs/DIAGNOSTICS.md` (contract, mapping, privacy, division gaps) and `sofuu.d.ts` diagnostic types.

---

### Division 12: Native GPU UI Engine, Effects & Platform Emulator (D12)
> Detailed Specification: [`docs/sofuu-map/D12-native-gpu-ui.md`](docs/sofuu-map/D12-native-gpu-ui.md)
* **Mission**: Deliver 120 FPS hardware-accelerated 2D UI layout, typography, spring physics, and visual effects directly to GPU surfaces with zero browser/WebView dependencies. Owns the cross-platform platform emulator (`sofuu-emu`) and coordinates with the standalone [`sofuu-ui`](https://github.com/sofuu-runtime/sofuu-ui) crate.
* **Owned Files**:
  * `sofuu-ui/` (Core UI compiler, Scene IR, flexbox solver, spring bank, SDF glyphs, hit testing, layout audit)
  * `sofuu-ui/src/design/` (Emulator design document/projection/session, overlay, catalog, library, export and GPU panel)
  * `crates/sofuu-gpu/` (OS GPU surface backends: Metal, Vulkan, GLES 3.0, GL 3.3, Win32/GL, Wayland, Android EGL, offscreen rendering)
  * `crates/sofuu-emu/` (Zero-OS platform emulator shell, device profiles, software rasterizer, annotated AI screenshot capture)
  * `sofuu-ui/` (Standalone Rust crate & repo at `https://github.com/sofuu-runtime/sofuu-ui` with modular component/effect feature flags and MIT license)
  * `src/js/ui.js`, `src/js/ui_kit.js`, `src/js/emu.js` (Minimal JS execution layer and runtime drivers)
* **Architectural Boundaries**:
  * **Pure GPU execution with necessary CPU compute only:** GPU executes 100% of rasterization, SDF passes, blurs, and effects; CPU computes layout, springs, hit-testing, and packs flat `#[repr(C)]` `DrawList`.
  * **100% Pure Rust & Native Shaders:** Core logic in pure Rust; GPU layer in native backends (`Metal`, `Vulkan`, `GLES`, `Win32/GL`, `Wayland`, `Android EGL`) and native shading languages (`MSL`, `GLSL/SPIR-V`, `HLSL`). Zero JS in core engine.
  * **0% Idle Power Invariant:** When settled (`needs_next_frame == 0`), GPU rendering halts completely to preserve mobile battery.
  * **Audit Verification:** `audit.rs` validates geometry, contrast, and clipping invariants on every frame.
* **Active Tasks**:
  - [x] **PLAN-CUSTOM-2D-GPU-UI-ENGINE**: Implement zero-browser GPU UI compositor, Metal backend, and 120Hz display link.
  - [x] **PLAN-CROSS-PLATFORM-GPU-WINDOW-BACKENDS**: Build GLES 3.0, OpenGL 3.3, Vulkan, Linux Wayland, Win32, and Android EGL native backends.
  - [x] **PLAN-UI-EFFECTS-LIBRARY**: Native GPU fragment passes for Aurora, Shimmer, BorderBeam, TouchRipple, PulseRing, and particles.
  - [x] **PLAN-GPU-PLATFORM-UI-EMULATOR**: Zero-OS emulator with 19 device presets across 5 platform profiles, offscreen GPU readback, and AI visual audit.
  - [x] **PLAN-SOFUU-ANDROID-V2-GPU-REWRITE**: Project structure for pure GPU Android rewrite (`sofuu-android-v-2`).
  - [x] **PLAN-SPLIT-UI-EFFECTS-EXTERNAL-REPO**: Establish standalone `sofuu-ui` repository ([https://github.com/sofuu-runtime/sofuu-ui](https://github.com/sofuu-runtime/sofuu-ui)) with fine-grained Cargo feature flags and MIT license credited to `haruhito`.
  - [x] **PLAN-EMULATOR-DESIGN-MODE**: Emulator design mode D0–D5 — sidecar document/projection, overlay authoring, catalog + `sofuu-library`, align/distribute/spacing, prune, inspector/layers, autosave, D4 id-addressed export and the D5 GPU panel. Gates: `make ui-gates` / `make ui-design-journeys` (panel 12/12, D4 111/111 frames). The Windows/Linux E6 strip hosts now ship and share the same `design:*` routes; the Pi 5 Wayland strip window passes the windowed `v2_window` journey `19/19`, while Windows parity, pixel-level panel capture and a Linux fullscreen geometry expectation remain open.
  - [x] **PLAN-GPU-UI-AND-EMULATOR-UPGRADES (U1–U6 host infrastructure)**: boundary/size sync, Unicode shaping + fallback atlas, streaming cache/memory hardening, `EmuHostBridge`, dynamic atlas re-upload, native IME/a11y adapters and the Win32/Wayland E6 strip hosts are implemented. Raspberry Pi 5 Wayland/EGL and Vulkan offscreen are now runtime-verified (`58/58` GPU tests, 0 validation errors, renderer `auto→egl`, windowed `19/19`), and `vulkan_offscreen_backdrop` now passes on macOS (`0.87s`) after the `vkCmdEndRenderPass` ordering fix; Windows and X11 remain compile-checked/unverified.
  - [x] **PLAN-SOFUU-ANDROID-V2-GPU-REWRITE (A3–A5)**: bridge service, chat/composer, remote-LAN/models/settings screens and two 22-step headless journeys ship.
  - [ ] **PLAN-SOFUU-ANDROID-V2-GPU-REWRITE (A6)**: debug APK + 16 KB alignment verified; release signing and real-device perf/RSS gates remain blocked.
  - [x] **PLAN-GPU-UI-AND-EMULATOR-UPGRADES (U7 catalog craft)**: per-state goldens, token lint, brand transplant and D0–D5 design mode run inside `make ui-gates`.
  - [x] **PLAN-UI-CATALOG-EXPANSION-AND-PQC-SECURITY (`Wave R2`)**: Added `119` AI/desktop widgets (`sofuu-ui/src/kit/r2.rs`) behind `kit-r2-ai-desktop` (`72` R1 + `119` R2 = `191` components, `115` wired; `488` lib tests with feature vs `249` default); R3–R5 waves, R2 host specimen, and engine-dependent R2 items remain open.
  - [x] **PLAN-GPU-UI-AND-EMULATOR-UPGRADES (U7 shell convergence)**: Android v2, iOS and macOS render the same `sofuu.ui` tree through the GPU host canvas, with the iOS/macOS roots mounting it via `V2UiHost` (`make ui-v2-host-check`); `sofuu-desktop` uses its native `sofuu_ui_*` shell and the Tauri/React app is an optional companion. Native SwiftUI remains for host-owned settings/onboarding overlays; `V2HostBridge` services file pick, mic, notifications, local GGUF listing and memory status, while windowed GPU validation remains hardware/host work.


---

## 4. Development Workflow & Change Discipline

When working on any task:

1. **Identify the Division**: Determine which division (D01 – D11) owns the task.
2. **Consult Invariants**: Check the division's architectural boundaries before writing code.
3. **Verify Locally**: Run that division's independent verification command.
4. **Run Global Gatekeepers**: Before finalizing any cross-cutting change:
   ```bash
   make bc-check      # Asserts bytecode snapshots match JS sources
   make size-check    # Asserts release binary remains <= 6.0 MiB (6,291,456 B)
   ```
5. **Update Division Checklist**: Mark the corresponding task complete in this map.
