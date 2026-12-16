# Sofuu Architecture Map

> High-level subsystem boundaries, directory ownership, and invariants for the `v0.3.0-beta` runtime.

---

## 1. Global Invariants

1. **Release Binary Ceiling:** The primary CLI executable (`sofuu`) must remain at or under `6,291,456` bytes (`6.0 MiB`), enforced via `make size-check`.
2. **Domain-Agnostic Compiler Core:** `sofuu compile` (`crates/sofuu-core/src/compiler.rs`) must never hardcode domain parameter names, defaults, or external API URLs. Standalone agent configuration resolves via CLI flags > environment variables > config file > routine signature.
3. **Pure Kaze Agents:** Standalone `.kaze` agents run without auxiliary `.js` or `.sh` wrapper scripts.
4. **Fail-Closed Security & Capability Gates:** Unconfigured, missing, or policy-denied capabilities (network, filesystem, hardware, memory, tools) reject explicitly rather than falling back to simulated or fabricated results.
5. **Strict Division Separation:** Kaze, robotics, AI providers, memory, and UI surfaces stay decoupled through explicit capability contracts and typed diagnostics.
6. **Pure-Rust GPU UI & Native Shaders:** UI layout, scene compilation, hit-testing, and GPU compositor backends (`crates/sofuu-gpu/`, `crates/sofuu-emu/`) stay 100% pure Rust paired with native OS/GPU APIs and shaders (`MSL`, `GLSL`/`SPIR-V`, `HLSL`).

---

## 2. Division Overview

| Division | Name | Scope | Primary Paths | Maturity |
|---|---|---|---|---|
| **D01** | Core Substrate & Event Loop | QuickJS engine, `libuv` event loop, adaptive coordinator lifecycle, custom memory allocator (`sofuu-alloc`), C ABI, post-quantum crypto | `crates/sofuu-alloc/`, `crates/sofuu-ffi/`, `crates/sofuu-capi/`, `crates/sofuu-pqc/`, `crates/sofuu-core/src/rt/` | Core |
| **D02** | Cognitive Vector Memory | In-process QTSQ storage engine, SIMD cosine/HNSW recall, CMA memory lifecycle, deterministic 768-dim local embedder | `crates/sofuu-core/src/domains/memory/`, `crates/sofuu-core/src/embedding/`, `crates/sofuu-core/src/brain_cmd.rs` | Core |
| **D03** | Autonomous AI Agents | Multi-step agent loops, turn-block context retention, hierarchical sub-agents, cooperative cancellation | `src/js/agent.js`, `crates/sofuu-core/src/agent_main.rs`, `crates/sofuu-core/src/chat.rs` | Core |
| **D04** | Tool Belt & Protocol Gates | Sandboxed built-in tools, SSRF/path firewall, native MCP client/server (`stdio`, HTTP, SSE, in-process) | `crates/sofuu-core/src/mcp/`, `crates/sofuu-core/src/rt/policy.rs`, `crates/sofuu-core/src/rt/mcp.rs` | Core |
| **D05** | Kaze Language & Compiler | Dual human/machine `.kaze` parser, arena bytecode VM, capability gates, standalone AOT executable packaging | `crates/sofuu-core/src/domains/kaze/`, `crates/sofuu-core/src/compiler.rs`, `crates/sofuu-core/src/script_cmd.rs`, `example-agents/` | Core |
| **D06** | Hardware Inference Engine | Local GGUF/SafeTensors execution, Metal GPU and NEON/AVX2 kernels | `crates/sofuu-core/src/domains/infer/`, `crates/sofuu-core/src/ml/` | Experimental Preview (Frozen) |
| **D07** | Robotics & Edge Telemetry | MAVLink 2.0 protocol codec, geofence/freshness safety gates, hardware actuation policy | `crates/sofuu-core/src/domains/robotics/`, `crates/sofuu-core/src/drone_cmd.rs` | Preview (live hardware unverified) |
| **D08** | CLI, Interactive TUI & REPL | Command dispatcher, interactive `chat` TUI, `sofuu lint`, isolated `sofuu test`, `sofuu doctor`, unified diagnostics | `src/js/chat_tui.js`, `src/js/test_runner.js`, `crates/sofuu-core/src/main.rs`, `crates/sofuu-core/src/lint_cmd.rs` | Core |
| **D09** | Mobile & Native Embeddings | Android JNI/AAR bindings, GPU Android app shell, iOS/macOS Swift Package Manager bindings, C headers | `bindings/`, `sofuu-android/`, `sofuu-android-v-2/`, `sofuu-ios/`, `include/sofuu_embed.h` | Core / Edge |
| **D10** | Desktop Presentation | Desktop GUI shell communicating over CLI/IPC; GTK/WebKit dependencies isolated from core workspace | `sofuu-desktop/` | Experimental Preview |
| **D11** | Public Surface & Distribution | Package distribution, versioning, landing assets, public reference documentation | `npm/`, `README.md`, `CHANGELOG.md`, `sofuu.d.ts` | Operations |
| **D12** | Native GPU UI & Emulator | 120 FPS pure-Rust UI engine, native GPU surfaces (Metal, Vulkan, GLES, OpenGL, Wayland, Win32, Android EGL), headless emulator | `crates/sofuu-gpu/`, `crates/sofuu-emu/`, `crates/sofuu-raster/`, `src/js/ui.js`, `src/js/ui_kit.js`, `src/js/emu.js` | Core / Live |

---

## 3. Subsystem Boundaries

### D01 — Core Substrate, Coordinator Lifecycle & Memory Allocator
* Provides deterministic JS/TS execution on QuickJS paired with `libuv` loops, adaptive worker supervision (`W_BRAIN`, `W_UI`, `W_AGENT`, `W_MCP`), parent-death orphan containment, and the pure-Rust `sofuu-alloc` memory layer (OS VM decommit, metered `MemoryAccount` budgets, bump `SofuuArena`, atomic-bitmap `SlabPool`, and tiered page-aligned buffer pools).
* Must never embed domain-specific agent logic or bypass subsystem memory quotas.

### D02 — Cognitive Vector Memory
* Implements local `.qtsq` vector containers, HNSW similarity search, memory decay/consolidation, and offline deterministic embeddings without requiring external vector database services.

### D03 — Autonomous AI Agents
* Drives multi-turn agent execution, sub-agent isolation, and checkpointed continuation on top of `sofuu-core` primitives.
* Shipped JS drivers under `src/js/` compile deterministically to `.bc` / `.bc.gz` snapshots embedded in release builds (`make bc-check`).

### D04 — Tool Belt & Protocol Gates
* Enforces policy evaluation (`rt::policy`) and SSRF/jailroot boundaries ahead of tool execution and MCP transports. Denied calls never reach backend transports.

### D05 — Kaze Language, VM & Standalone Compiler
* Parses human and tagged S-expression `.kaze` routines, executes them inside a bounded-memory bytecode VM, resolves 12-factor configuration, and packages verified JS/TS/Kaze entrypoints into standalone single-file binaries (`sofuu compile`).

### D06 — Hardware Inference Engine (Frozen)
* Contains experimental local GGUF/SafeTensors kernels (`domains/infer/`, `ml/`). Frozen for active development (`2026-12-06`) and excluded from default test/benchmark runs unless explicitly opted in.

### D07 — Robotics & Edge Telemetry
* Provides MAVLink 2.0 encoding/decoding and 1500 ms telemetry freshness gates. Physical hardware actuation stays disabled until validated on attached hardware; simulation requires explicit labelled opt-in.

### D08 — CLI, TUI & Developer Tooling
* Owns the `sofuu` CLI, interactive `chat` session, `sofuu lint`, `sofuu test`, `sofuu inspect-binary`, `sofuu runtime`, and `sofuu doctor`. CLI outputs avoid decorative emojis and respect `NO_COLOR`.

### D09 & D10 — Mobile C-ABI Bindings & Desktop Shell
* Foreign hosts embed `libsofuu` exclusively through the stable v2 C ABI (`include/sofuu_embed.h`, `crates/sofuu-capi/`). `sofuu-desktop` remains outside default workspace builds so system WebView/GTK dependencies stay isolated.

### D12 — Native GPU UI Engine & Emulator
* Compiles UI trees into flat `DrawList` commands rendered on native GPU backends with zero browser/WebView runtime, halting frame work when settled (`needs_next_frame == 0`), alongside headless visual verification via `sofuu-emu`.

---

## 4. Verification Invariants

Standard repository verification checks across divisions:

```bash
make bc-check      # Embedded bytecode snapshots match src/js/*.js sources
make size-check    # Stripped release binary stays within 6.0 MiB ceiling
make abi-check     # Exported C-ABI symbols match scripts/abi_symbols.txt
make docs-lint     # Documentation conforms to active metric rules
```
