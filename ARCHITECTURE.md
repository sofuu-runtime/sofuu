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
| **D01** | Core Substrate & Event Loop | QuickJS engine, `libuv` event loop, adaptive coordinator lifecycle, custom memory allocator (`sofuu-alloc`), hot compute kernels (`sofuu-kernels`), unified diagnostic registry, deterministic fault injection, C ABI, post-quantum crypto, fuzz harnesses | `crates/sofuu-alloc/`, `crates/sofuu-ffi/`, `crates/sofuu-capi/`, `crates/sofuu-pqc/`, `crates/sofuu-kernels/`, `crates/sofuu-core/src/rt/`, `crates/fuzz/` | Core (PQC opt-in) |
| **D02** | Cognitive Vector Memory | SQLite WAL default storage (`sqlite_store.rs`, `W_BRAIN`, `storage_sqlite.rs`), SIMD cosine/HNSW recall, CMA memory lifecycle, deterministic 768-dim local embedder, optional legacy QTSQ compat/migrate (`qtsq_store.rs`) | `crates/sofuu-core/src/domains/memory/`, `crates/sofuu-core/src/rt/{sqlite_store,storage_backend,storage_sqlite,qtsq_store,brain_worker,brain_binding}.rs`, `crates/sofuu-core/src/embedding/`, `crates/sofuu-core/src/brain_cmd.rs` | Core |
| **D03** | Autonomous AI Agents | Multi-step agent loops, turn-block context retention, hierarchical sub-agents, reactive triggers/evaluators, daemon & messaging channels | `src/js/{agent,agent_extras,triggers,evaluators,extractor,channels}.js`, `crates/sofuu-core/src/{agent_main,daemon_cmd,channel_config,chat}.rs` | Core |
| **D04** | Tool Belt & Protocol Gates | Sandboxed built-in tools, OpenAPI bridge, keyless web search, SSRF/path firewall, native MCP client/server, hardened WASM sandbox | `crates/sofuu-core/src/mcp/`, `crates/sofuu-core/src/rt/{policy,mcp,wasm_plugin,http_url}.rs`, `src/js/{tools,plugins,web}.js` | Core (WASM hardened) |
| **D05** | Kaze Language & Compiler | Dual human/machine `.kaze` parser, C99 emitter, arena bytecode VM, capability gates, standalone AOT executable packaging | `crates/sofuu-core/src/domains/kaze/`, `crates/sofuu-core/src/{compiler,micro_main,script_cmd}.rs`, `example-agents/` | Core |
| **D06** | Hardware Inference Engine | Local GGUF/SafeTensors execution, Metal/CUDA kernels, `sofuu swarm` LAN layer pipelining, TinyMLP gates | `crates/sofuu-core/src/domains/infer/` (`--features infer`), `crates/sofuu-core/src/ml/`, `crates/ml-train/` | Frozen (opt-in feature, off by default) |
| **D07** | Robotics & Edge Telemetry | MAVLink 2.0 protocol codec, Linux sysfs & v2 chardev GPIO, geofence/freshness safety gates, hardware actuation policy | `crates/sofuu-core/src/domains/robotics/` (`--features robotics`), `crates/sofuu-core/src/drone_cmd.rs` | Preview (opt-in feature, off by default) |
| **D08** | CLI, Interactive TUI, Web Dev & REPL | Command dispatcher, interactive `chat` TUI, `serve`/`host`/`gateway`, `sofuu dev`/`web` JSX/TSX engine & `crates/sofuu-web/` SSR/router/HMR/AOT, `lint`/`test`/`doctor` | `src/js/{chat_tui,serve,test_runner}.js`, `crates/sofuu-core/src/{main,cli_help,bundler,lint_cmd,test_cmd}.rs`, `crates/sofuu-core/src/frontend/`, `crates/sofuu-web/` | Core (`sofuu-web` parity wave) |
| **D09** | Mobile & Native Embeddings | Android JNI/AAR bindings, GPU Android app shell, iOS/macOS Swift Package Manager bindings, C headers | `bindings/`, `sofuu-android/`, `sofuu-android-v-2/`, `sofuu-ios/`, `include/sofuu_embed.h` | Core / Edge |
| **D10** | Desktop Presentation | Native `sofuu_ui_*` desktop shell and optional isolated GTK/WebKit Tauri companion | `sofuu-desktop/` (`native-shell/`, `src-tauri/`) | Experimental Preview |
| **D11** | Public Surface & Distribution | Package distribution, versioning, landing assets, public reference documentation | `npm/`, `sofuu-landing/`, `README.md`, `CHANGELOG.md`, `sofuu.d.ts` | Operations |
| **D12** | Native GPU UI & Emulator | 120 FPS pure-Rust UI engine, native GPU surfaces (Mode A + Mode B `ui-surface`: Metal, Vulkan, GLES, OpenGL, Wayland, Win32, Android EGL), headless emulator & design library | `crates/sofuu-gpu/`, `crates/sofuu-emu/`, `crates/sofuu-raster/`, `src/js/ui.js`, `src/js/ui_kit.js`, `src/js/emu.js` | Core / Live |

---

## 3. Subsystem Boundaries

### D01 — Core Substrate, Coordinator Lifecycle & Memory Allocator
* Provides deterministic JS/TS execution on QuickJS paired with `libuv` loops, adaptive worker supervision (`W_BRAIN`, `W_UI`, `W_AGENT`, `W_MCP`), parent-death orphan containment, and the pure-Rust `sofuu-alloc` memory layer (OS VM decommit, metered `MemoryAccount` budgets, bump `SofuuArena`, atomic-bitmap `SlabPool`, and tiered page-aligned buffer pools).
* Must never embed domain-specific agent logic or bypass subsystem memory quotas.

### D02 — Cognitive Vector Memory
* Implements local vector and structured storage behind one `StorageBackend` trait defaulting to **SQLite WAL** (`sofuu.memory` via `W_BRAIN`, `sofuu.storage` via `storage.db`), with HNSW similarity search, memory decay/consolidation, and offline deterministic embeddings without requiring external vector database services. Existing `.qtsq` stores delegate lazily to native QTSQ (zero split-brain) with a one-time `sofuu brain migrate --from qtsq --to sqlite` notice; QTSQ writes use adaptive `STORE`/`FAST`/`FULL` compression tiers, and HNSW distances run in the `opt-level = 3` kernels crate over contiguous f32/q12 slabs.

### D03 — Autonomous AI Agents
* Drives multi-turn agent execution, sub-agent isolation, and checkpointed continuation on top of `sofuu-core` primitives.
* Shipped JS drivers under `src/js/` compile deterministically to `.bc` / `.bc.gz` snapshots embedded in release builds (`make bc-check`).

### D04 — Tool Belt & Protocol Gates
* Enforces policy evaluation (`rt::policy`) and SSRF/jailroot boundaries ahead of tool execution and MCP transports. Denied calls never reach backend transports. `fetch` pins policy-validated IPs per redirect hop; confined filesystem opens use fd-held `openat`+`O_NOFOLLOW`; plugin bodies can be gated by signed trust manifests and MCP servers pinned by binary path/hash.

### D05 — Kaze Language, VM & Standalone Compiler
* Parses human and tagged S-expression `.kaze` routines, executes them inside a bounded-memory bytecode VM, resolves 12-factor configuration, and packages verified JS/TS/Kaze entrypoints into standalone single-file binaries (`sofuu compile`).

### D06 — Hardware Inference Engine (Frozen)
* Contains experimental local GGUF/SafeTensors kernels (`domains/infer/`, `ml/`). Frozen for active development (`2026-12-06`) and excluded from default test/benchmark runs unless explicitly opted in.

### D07 — Robotics & Edge Telemetry
* Provides MAVLink 2.0 encoding/decoding and 1500 ms telemetry freshness gates. Physical hardware actuation stays disabled until validated on attached hardware; simulation requires explicit labelled opt-in.

### D08 — CLI, TUI, Servers & Frontend Dev Engine
* Owns the `sofuu` CLI, interactive `chat` session, HTTP/SSE `serve`, mobile pairing `host`, messaging webhook `gateway`, `sofuu dev`/`web`/`build`/`preview` JSX/TSX/SSR engine (`crates/sofuu-core/src/frontend/`, companion `crates/sofuu-web/`), `sofuu lint`, `sofuu test`, `sofuu inspect-binary`, `sofuu runtime`, and `sofuu doctor`. CLI outputs avoid decorative emojis and respect `NO_COLOR`.

### D09 & D10 — Mobile C-ABI Bindings & Desktop Shell
* Foreign hosts embed `libsofuu` exclusively through the stable v2 C ABI (`include/sofuu_embed.h`, `crates/sofuu-capi/`). Mode A DrawList polling is live, `executionMode: "isolated"` is available (worker offload, mobile targets refused with `E_CAPABILITY`), and Mode B direct host surface attachment (`sofuu_ui_surface_*`) is implemented behind opt-in `--features ui-surface` (off in default `libsofuu`; Metal on macOS and iOS, EGL/GLES on Linux/Android). On iOS there is no `Sofuu.Config`: use `SofuuEngine.executionMode` (feeds `cfg["executionMode"]`) plus `StrictConfig.executionMode`. `sofuu-desktop/native-shell/` uses the native `sofuu_ui_*` host while `src-tauri/` stays optional and outside default workspace builds so system WebView/GTK dependencies remain isolated.

### D12 — Native GPU UI Engine & Emulator
* Compiles UI trees into flat `DrawList` commands rendered on native GPU backends with zero browser/WebView runtime, halting frame work when settled (`needs_next_frame == 0`), alongside headless visual verification via `sofuu-emu`.

---

## 4. Verification Invariants

Standard repository verification checks across divisions:

```bash
make gate-fast     # Tier 0 unified gate (scripts/sofuu_gate.py): static, size, ABI, sync, docs
make gate          # + Tier 1 suites + Tier 2 runtime/resource invariants I1–I6
make gate-full     # + Tier 3 heavy suites (lifecycle, stability, sanitizers, cross-OS)
make bc-check      # Embedded bytecode snapshots match src/js/*.js sources
make size-check    # Stripped release binary stays within 6.0 MiB ceiling
make abi-check     # Exported C-ABI symbols match scripts/abi_symbols.txt
make docs-lint     # Documentation conforms to active metric rules
```

---

## 5. Remediation Delta — 2026-12-16 (seven audit plans)

All seven plans from the 2026-12-16 audit landed on macOS arm64 (uncommitted working-tree changes). Subsystem boundary deltas:

- **D01 / lifecycle:** UI worker children are orphan-guarded on macOS (`rt/ui_worker.rs`), `w1_agent_workflow` is now a `real_world_gates.py` gate, and `sofuu doctor`'s backend table reflects real capability (`gpio` for `device`).
- **D04 / tools, WASM & PQC:** `rt/wasm_plugin.rs` is a zero-panic checked interpreter (structured control flow, globals, data, i32/i64/f32/f64, bounded call depth + fuel); `pqc_lan` fails closed without OS entropy (`E_CRYPTO_RNG`), `pqcLan` is a capability, `sofuu-pqc` uses `BCryptGenRandom` on Windows, and `@builtin/collab` is a first-class builtin plugin.
- **D05 / Kaze & compiler:** `.kaze` compile gates audit the Kaze source (`audit_kaze_source`); capability scanning is identifier-boundary-aware; the Kaze VM can run from a caller-owned `SofuuArena` (`kz_vm_create_in_arena`); micro probes boot `init_micro()` and refuse unsupported surfaces.
- **D07 / robotics:** one `build_cap_host` composition wraps memory + alert hosts around live grants; Linux GPIO chardev v2 ioctl backend (sysfs first); `device: gpio --pin name=<line>` is validated end to end.
- **D08 / CLI:** `sofuu.mcp.loadConfig` lazily inflates the tools driver on first access; CLI help matches real verbs (`drone observe|status|send --command|mission|init|why`), adds `windsurf` link support, and documents `web`, `plugin serve`, `script ...` and `runtime`.
- **D09 / D10 / D12 / UI:** Mode B surface C-ABI is implemented behind the `ui-surface` feature (`sofuu-gpu::surface::SurfaceRenderer`: Metal `CAMetalLayer` + EGL/GLES host contexts); the desktop shell host bridge implements `file.pick`, `notify`, `models.listlocal`, `memory.status`, `chat.*`, `host.*`; Android v2 screens use real chat/host calls; SDK `executionMode: "isolated"` is available with explicit mobile refusal.

## 6. Frontend v1 & Nine-Plan Audit Delta — 2026-12-17

- **D08 / `frontend/` & `crates/sofuu-web/` v1:** Core `frontend/` (`dev_server.rs` fail-closed `503 E_DEV_NO_MODEL` + `--mock`, `.jsx`/`.tsx`/`.mts`, `frontend/build.rs`) and companion `crates/sofuu-web/` (App/Pages router, QuickJS SSR, WebSocket `/_sofuu/ws` + SSE, CSS Modules, npm pre-bundling, API routes, `build`, `preview`) landed (`cargo test -p sofuu-web` **25 passed**).
- **Verified invariants (`2026-12-17`, pre-FX baseline — superseded by §7):** Stripped `./sofuu` measures **6,276,512 B** (`<= 6,291,456 B` cap); `make abi-check` **63/63**; `bc-check` **22/22**; `make docs-lint` clean; `sdk_verify.sh` **8/0/3**; `real_world_gates.py` **4/0/1**; `sofuu-desktop-shell` **12 passed**.
- **Follow-up fixing plans (`docs/plans/PLAN-FIX-*.md`):** Remaining audited bugs/regressions—Android v2 JNI UAF & stale `.so`/`.a` archives, desktop `deviceAgent()` `!g.__sofuu_emu_device` gate & missing `host_bridge` actions, `lint_cmd::scan_caps` substring checks, async Kaze C-heap fallback, `11` non-frozen `sofuu-core` warnings, and `sofuu-web` W2–W5 parity items—are tracked in the 4 fixing plans listed in [`REMAINING-MISSING-AND-BUGS.md`](REMAINING-MISSING-AND-BUGS.md).

## 7. FX Remediation Delta — 2026-12-17 (four linked plans)

Four FX follow-up plans were executed on macOS arm64 after the frontend-v1 audit (uncommitted; `domains/infer/` untouched). Receipts: [fx-core](docs/plans/receipts/fx-core-2026-12-17.md), [fx-sdk](docs/plans/receipts/fx-sdk-2026-12-17.md), [fx-ui](docs/plans/receipts/fx-ui-2026-12-17.md), [fx-web-a](docs/plans/receipts/fx-web-a-2026-12-17.md), [fx-web-b](docs/plans/receipts/fx-web-b-2026-12-17.md).

- **D04 / D05 / D07 — FX-CORE:** lazy `sofuu.mcp.{connect,serve}` inflation; identifier-boundary-aware `lint_cmd::scan_caps`; micro unsupported-surface parity; async Kaze on a caller-owned arena (`Vm::new_arena_backed`); direction-aware GPIO read flag; non-frozen `sofuu-core` warnings cleared (29 remain in frozen `domains/infer/`). FX-CORE-5 stays open on `libqtsq` `MappedSegment`, Pi 5 hardware GPIO, Windows, and ASan/TSan.
- **D09 / D10 / D12 — FX-SDK & FX-UI:** Android v2 JNI host-tool UAF and MUTF-8 paths fixed; Kotlin and Swift `executionMode`/`trimMemory` parity; single isolated-runtime guard; rebuilt Android `.so` (arm64 215,104,536 B, x86_64 208,502,328 B; arm64 APK 57,150,004 B) and iOS device/simulator archives (37,548,880 / 37,583,672 B); iOS Metal behind opt-in `ui-surface` (macOS+iOS; EGL Linux/Android); desktop `deviceAgent()`, `host_bridge` (`models.selectprofile`, typed `mic.*`, `chat.*`), and `host.reconnect` SSE on macOS + Android. `sofuu-desktop-shell` **22 passed**; `ui-v2-host-check` and `desktop-native-check` exit 0; Android Kotlin compile and iOS simulator xcodebuild succeeded. Android device/camera coverage and Linux/Windows desktop smoke remain unverified; `ios.sh` still needs `SOFUU_IOS_MAX_A_SIZE=40000000` for the current archive size.
- **D08 — FX-WEB (14/14; FX-WEB-4 complete):** AI config reads `models.json`/`sofuu.web.json`; default-export mount and `sofuu-web` staging fixed; API methods, middleware/proxy, source maps, server-action RPC + CSRF, native HMR + dependency graph/Fast Refresh, pooled `SofuuRuntime` (owner-thread guarded) + async `fetch()`, streaming `Suspense` SSR, `compile --web` with request-time AOT page SSR from manifest bytecode, and schema-validated `useObject` streaming (client + `ai_worker.rs`) added. `cargo test -p sofuu-web --offline` **60 passed** (serial and parallel). Limits: AOT is buffered page SSR only (no AOT API/middleware runtime); `useObject` is JSON-mode schema-subset validation, not grammar-constrained; streaming needs `Suspense` without middleware; non-macOS watcher fallback untested; launcher uses its own `SFUUWEB1` trailer.
- **Final verified invariants (`2026-12-17` post-audit fix pass):** `make size-check` **6,270,096 B ≤ 6,291,456 B** (21,360 B headroom) after adding `--pagesize 16384` to the ad-hoc SHA-1 codesign (CodeDirectory 30,675 → 7,815 B); `make bc-check`; `make abi-check` **63/63**; `check_mobile_sdk_sync.sh` PASS (15 assertions); `sdk_verify.sh` **8/0/3** (`--capi` **9/0/2**, capi suite 85 earlier in round); `real_world_gates.py` **4/0/1** (`sse_disconnect` SKIP on frozen `domains/infer/`); `make desktop-native-check` exit 0 (`sofuu-desktop-shell` **22 passed**); `sofuu-web` **60 passed** + `cargo fmt --check -p sofuu-web` clean; `sofuu-capi` `ui_surface` **5** + lib filtered **7**; `sofuu-core` filtered **308 passed**; Android `assembleDebug --offline` BUILD SUCCESSFUL (`gpio.rs` `musl` `Ioctl`, `preview.rs` `HEAD`, `dev.rs` transform overlay, `ai_worker.rs` JSONC/`NO_MODEL_MSG`, `host_bridge.rs` reconnect, `AndroidBridge.kt`, and UI/voice MUTF-8 JNI guards landed).
- **FX-WEB limits (closed by M5 in §9; historical record):** AOT page SSR was buffered-only with no API/middleware runtime; `useObject` was JSON-mode post-hoc validation; `WebConfig::policy_file` was unwired; Fast Refresh assumed non-layout-wrapped components; the launcher used `SFUUWEB1` without integrity verification and left extraction behind. **Still current:** schema-constrained AI streaming validates JSON Schema (`pattern`/`additionalProperties`) and emits provider `responseFormat` where supported rather than guaranteeing token-level grammar everywhere; non-macOS watcher fallback (inotify/poll) and non-macOS launcher signing are untested; dev-loopback `fetch()` requires `SOFUU_ALLOW_LOOPBACK=1`; desktop `models.selectprofile` persists UI prefs rather than `~/.sofuu/config.json`.

## 8. Master-plan M0–M3 Delta — 2026-12-21 (uncommitted)

Phases M0 (live security/reliability defects), M1 (test/baseline hygiene), M2 (core speed, allocator residuals & unified diagnostics), and M3 (transport security, SSRF, containment & PQC) of `docs/plans/PLAN-MASTER-REMAINING-RELIABILITY-SECURITY-OPTIMIZATION.md` landed on macOS arm64. `domains/infer/` stayed frozen; no model weights were downloaded.

- **D01 / core substrate:** per-`JSRuntime` state (Scouter/regex/deadline/`ExecContext`) replaced process globals; diagnostics and `rt::boundary` (`boundary-v1`, 7 outcomes / 5 fail-closed side-effect classes / 35-cell recovery matrix, `sofuu.boundary.*`, `sofuu.policy.evaluateBoundary`, `sofuu.agent.step`) are generated from `scripts/error_registry.json` schema v2 (`diag_classified.rs` bit-packed + `docs/ERROR_CODES.md`, **241 codes**); runtime crypto uses **`ring` + OS entropy** (`num-bigint` removed; `sofuu-pqc` gated behind `experimental-pqc-rust`), transactional metadata runs on private `0o600` SQLite WAL (`rt/operational_store.rs`), WASM plugins sit behind `WasmEngine` (`builtin-mvp` / opt-in `wasm-wasmtime`), `sofuu-alloc` defaults safely to `system` (`SOFUU_ALLOC_MODE`), TS/bundler fail closed with line/col refusals + pinned `external_transpiler.rs`, CLI `--print`/`ask` supports stdin/`stream-json`/`--resume`/`--worktree` alongside live `tools.js` (`E_FILE_STALE`, `readDedup`, `/rewind`, `distillOutput`, `sofuu.parse.outline`), live `agent.js` (`Retry-After`, quirk cache, truncated tool-arg recovery), deferred MCP `activate_tools`, PGID timeout reaping, and `sofuu doctor --json` reports all 6 backend postures; the panic ratchet covers `rt/*`, `domains/memory/*`, and `sofuu-ffi` at 0 production sites; `SOFUU_FAULT_INJECT` covers 34 canonical `BOUNDARY_POINTS` + expanded `ctx.withChaos`; `--js-mem-limit` sits beside `--js-gc-threshold`.
- **D02 / memory:** adaptive QTSQ `STORE`/`FAST`/`FULL` tiers over the in-memory probe and batched `fsync`; HNSW scratch heap backing is recycled per thread. Caveat: flush P99 was not re-measured in this wave.
- **D04 / tools & transports:** per-hop DNS pinning (`CURLOPT_RESOLVE`), confined `openat`+`O_NOFOLLOW` filesystem opens, signed plugin trust manifests, and MCP binary path/hash pinning landed. `sofuu doctor` reports TLS/PQC posture; `SOFUU_REQUIRE_PQC_TLS=1` fails closed without an OpenSSL ≥3.5 backend.
- **D05 / compiler:** `SOFUU_BIN_V1` trailers accept an optional embedded `SOFUUSIG` Ed25519 + ML-DSA block verified against pinned `SOFUU_PQC_PUBKEY`; ecosystem artifacts dual-sign via `scripts/sign_ecosystem_artifacts.sh`.
- **Verified invariants (`2026-12-21`):** stripped `./sofuu` **6,270,320 B ≤ 6,291,456 B**; `bc-check` 22/22; `abi-check` 63 symbols; mobile SDK sync PASS; `sdk_verify.sh` 8/0/3; `real_world_gates.py` 4/0/1; `panic-ratchet`, `clippy-ratchet`, `gen-error-codes --check`, and `docs-lint` clean.
- **Open blockers:** production signing-root publication (`SOFUU_PQC_PUBKEY`/minisign pins — installer fails closed), a verified default `X25519MLKEM768` TLS backend, PQC handshake-latency measurement, `PQC4` Android attestation (production keystore), JS/TS source-map stack remapping, and the frozen-inference items. Detail and caveats: master-plan M2/M3 completion receipts.

## 9. Master-plan M4–M5 Delta — 2026-12-21 (uncommitted)

Master-plan phases M4 (agents, MCP, serving & multi-tenant parity) and M5 (`sofuu-web` parity) landed on macOS arm64 on top of `ef4bd01e8`; `domains/infer/` stayed frozen and no model weights were downloaded. Receipt: [m4-m5-2026-12-21](docs/plans/receipts/m4-m5-2026-12-21.md).

- **D03 / agents:** canonical MCP `server__tool` approval identity (`AGP-004`); failover ladder on both tool and plain paths with deterministic 429/503/mid-stream-drop/context-overflow loopback chaos (`T8.13`); explicit sink backpressure modes (`fail`/`pause`, `E_BACKPRESSURE`); declarative `.agent.json` persistence (`AGP-011`); multimodal image/audio history/resume with capability + wire gates (`AGP-030`); typed `inspect{Session,Memory,Model,Tool}` APIs with canonical usage envelopes; `W_AGENT` mid-batch replay idempotency design (auto-replay disabled).
- **D04 / MCP & tools:** bidirectional MCP server→client requests (`sampling`/`elicitation`/`roots`) over direct, native stdio, Streamable HTTP and SSE with strict capability gating; multi-MB response pipes (`mcpResult` spill + `sofuu.mcp.streamResult`, 5 MiB HTTP test); native bounded `sofuu.schemaCache` LRU under RAII `LeaseGuard`; `@builtin/collab` `$PATH` ancestor lookup. **Blocked:** live cross-node WebSocket MCP federation tests (no core WebSocket transport; `sofuu-web` WS is HMR-only).
- **D08 / serving:** per-tenant `serve.js` sessions, run log dirs/ownership, memory brains, quotas, and policy evaluation (`policy.evaluate(req, overridePolicy)`); fail-closed `http.sessions`/`http.tools`/`http.approvals` (`http.strictScopes`); `/v1/approvals` management routes; short-lived scoped EdDSA/JWKS bearer tokens with algorithm allowlist and `E_SCOPE_DENIED` scope enforcement; aligned `serve`/`chat` project-local brain path; lossless `tool_pairs`/`media` session events preserving original tool-call ids across export/import/resume.
- **D08 / `sofuu-web` (M5 complete):** `WebConfig::policy_file` wired into QuickJS workers; full AOT server runtime (API routes, actions, middleware, streaming, policy, segmented embedded brains); `SFUUWEB2` integrity trailer shared with core `inspect-binary`, tamper fail-closed, SIGINT-safe temp cleanup, cross-platform launcher patching; schema-constrained AI streaming + JSON Schema `pattern`/`additionalProperties`; layout-wrapped Fast Refresh; `--port 0`. `cargo test -p sofuu-web -- --test-threads=1` → **71 passed, 0 failed**.
- **D09 / SDK ergonomics:** lock-free 256-slot cross-thread stream cancel tokens (`rt/ai.rs`); `rt/ai.rs` split into `rt/ai_wire.rs` + `rt/ai_tests.rs`; typed Swift/Kotlin `UsageEnvelope`/session/memory/model/tool inspection wrappers mirrored across canonical/mobile bridges (`check_mobile_sdk_sync.sh` PASS).
- **Optimization:** QuickJS driver bytecode compiled with `JS_EVAL_FLAG_STRIP` (−115 KB); stripped `./sofuu` **6,204,720 B ≤ 6,291,456 B** (86,736 B headroom); error catalogue 187 codes; clippy ratchet 613 at baseline.
- **Verified invariants (`2026-12-21`):** targeted T8 harnesses green (T8.1 17, T8.3 13, T8.11 15, T8.13 34, T8.19 12, T8.22 25, T8.26 45, T8.21 27); full contract table 56 PASS · 0 FAIL · 23 BLOCKED (model-dependent cases need unset `SOFUU_CONTRACT_MODEL`); `sofuu-core` lib 1325 passed (+ one parallel heap-measurement flake that passes isolated); `sofuu-web` 71 passed; `bc-check` 22/22; `abi-check` 63; `sdk_verify.sh` 8/0/3; `check_mobile_sdk_sync.sh` PASS; `panic-ratchet`, `clippy-ratchet`, `gen-error-codes --check`, `docs-lint`, `git diff --check` clean.
- **Open residuals:** M4.1 `AGP-008` golden trace fixtures (`agent.js` and `tools.js` are now split into modular source parts under `src/js/agent/` [9] and `src/js/tools/` [5] bundled verbatim by `scripts/bundle-drivers.py`; `rt/memory.rs` is split via `memory_{qtsq_adapter,kv,tests}.rs` down to `5,664` lines); D04 live cross-node WebSocket MCP federation tests blocked. Pre-existing outside M4/M5: M1.2 UI goldens 10/20, M0.12 installer keys, M3 PQC/TLS backend + Android `PQC4` attestation.

## 9. Master-plan M6/M7/M10 Delta — 2026-12-24 (uncommitted)

- **D01 / D05 core substrate & Kaze compiler:** Kaze modules are structurally verified at `kz_vm_create` before execution; FFI caps bound compiler/VM sizes; `sofuu script run --inspect-brk` steps the resumable C99 VM; `kaze_arena_mark`/`rewind` and hash-indexed map lookup landed in the runtime; `deps/kaze/VERSION.sha256` locks the vendored snapshot. Pure-Kaze `ml_kem`/`ml_dsa` modules and a native `KZV_INT` remain open.
- **D04 / D07 transports & robotics:** `kaze_http.h` fails closed on DNS and blocks internal address ranges including CGNAT, link-local and IPv4-mapped IPv6; outgoing MAVLink v2 frames can be SHA-256 signed (`SOFUU_MAVLINK_SIGNING_KEY`), with a real ArduPilot SITL smoke harness.
- **D09 / D10 / D11 desktop, mobile & distribution:** desktop profile selection also persists to `~/.sofuu/config.json`; `make dist-dmg` builds a macOS `.dmg` (`make dist-deb` needs a dpkg host); public-surface audit script and Cloudflare Pages preview workflow added; iOS static archive default ceiling is 40 MiB.
- **D08 / JS surface:** WinterCG `Headers`/`Request`/`Response`/`Blob`/`File`/`FormData` expanded and `fetch` accepts `Request`; `sofuu compile --target` can select a prebuilt foreign base binary without Mach-O patching/signing.

## 10. Unified Gate & Tier-2 Runtime Delta — 2026-12-25

Track 1 of the master plan landed on macOS arm64 (uncommitted; receipt [unified-gate-2026-12-25](docs/plans/receipts/unified-gate-2026-12-25.md)). `domains/infer/` stayed frozen; no model weights were downloaded.

- **Verification entrypoint:** `scripts/sofuu_gate.py` (`make gate-fast` / `make gate` / `make gate-full`) orchestrates the existing scripts into tiers 0–3, writes one JSON receipt per run (`docs/plans/receipts/gate-<tier>-<UTC>.json`), and reports `PASS`/`FAIL`/`BLOCKED(reason)` only. Tier 0 **15 PASS**, Tier 1 **12 PASS · 0 FAIL · 2 BLOCKED**, Tier 2 **9 PASS**.
- **D01 / D12 / D08 runtime invariants:** `scripts/gate_tier2_runtime.py` exercises `run`, `serve` (incl. host-mode SSE mid-stream disconnects), `chat` pty, `agent run` + stdio MCP, `mcp`, `ui emu --headless`, `daemon run`, `compile`, and `sofuu dev` in an isolated HOME/TMPDIR, enforcing I1–I6 against `scripts/gate-baseline.json` (`cold_start_ms 7.59`, `idle_rss_kb 18,368`, `peak_rss_kb 21,968`, `cpu_ms_per_op 21.58`, `qtsq_flush_p99_ms 36` with a 50 ms cap).
- **Defects fixed while making the invariants hold:** UI idle poll loops removed (`UiChild::wait_event` condvar, `__worker ui` blocking pump → idle CPU ~0 %); `CURLOPT_RESOLVE` pin slist lifetime now owned by `FetchReq` (no use-after-free in `Curl_loadhostpairs`); 45 s MCP idle timer no longer armed with an empty pool and released by one-shot `agent run` (`disconnectMcp`); `web_embedded_payload` skips rodata `SFUUWEB2` literals; `sofuu dev` `exec`s the companion (one visible PID); `__orphan-guard` registered as an ephemeral tracked child; coordinator registry/socket/runtime-dir cleaned by `runtime_control::shutdown()` (engine teardown, `process.exit`, SIGINT/SIGTERM flag dispatch) and dead entries pruned on `install()`; `serve` fails closed when its configured brain cannot open (`E_CORRUPT`/`E_CAPABILITY`); `SOFUU_FAULT_INJECT @0` maps to unlimited.
- **D04 / D08 JS surface fixes:** chunked `TextDecoder.decode` (removes O(n²) on large bodies), `ProviderContext.baseUrl`/`apiKey` typings, `plugin validate` rejects load-time unhandled rejections itself, cookbook discovery asserts every `plugins/*.ts`.
- **CI (G4, wired):** `.github/workflows/gate.yml` runs Tier 0 + Tier 1 + a Tier 2 subset on macOS arm64 and static Tier 0 subsets on Linux x86_64/arm64 and Windows x86_64 (fix-forward). Heavy Tier 3 suites are wired into `sofuu_gate.py` but were not run end-to-end in this pass.

## 11. Storage — SQLite WAL Complete Default — 2026-12-26

Builds on `dbf176d70` (Track 3 of the master plan) so **SQLite WAL** is the complete default across `sofuu.memory`, `W_BRAIN`, `sofuu.storage`, and the `sofuu brain` CLI even on QTSQ-linked builds (receipt: [qtsq-sqlite-fallback-2026-12-25](docs/plans/receipts/qtsq-sqlite-fallback-2026-12-25.md)).

- **D02 / `sofuu.memory` & `W_BRAIN`:** `rt/brain_binding.rs` now defaults to the SQLite WAL `W_BRAIN` worker whenever `has_sqlite` is linked (unless `SOFUU_BRAIN_WORKER=0` or `SOFUU_STORAGE_BACKEND=qtsq`). Existing `.qtsq` stores (`QTSQ`/`QTS\x01` magic or `<path>.d/`) delegate lazily via `__sofuu_native_load('memory')` to native QTSQ with a one-time migration notice (zero split-brain, zero boot-time eager load). Added `forget`, `pin`, `unpin`, `markPositive`, `decayTick`, `consolidate`, `kvHints`, and `list` to `W_BRAIN` and `brain_worker_shim.js` (`.gz` `2,120 B`), fixed `kv_page_id` forwarding on `remember`, and queued mutated/dream-cluster rows so changes persist on flush/reopen.
- **D02 / `sofuu.storage` & `StorageBackend`:** `rt/storage.rs` now routes new directories and `.db`/`.sqlite`/`.sqlite3` paths to `rt/storage_sqlite.rs` (`storage.db`) via `StorageEntry`, leaving existing `storage_*.qtsq` directories on QTSQ. Added `rt/qtsq_store.rs` (`BackendKind::Qtsq` adapter) and `SqliteStoreConfig::require_encrypted` fail-closed guard (`E_CAPABILITY`).
- **D02 / `sofuu brain` CLI:** added SQLite WAL handlers for `backup`, `restore` (checkpoint-truncate → copy → fsync → verify → atomic rename), `repair` (non-destructive verify/report), `rekey` (`sofuu.brain.capability` until audited AEAD is linked), and bare `migrate <db>` (`migrated: false, format: "sqlite-wal"`), plus top-K recall parity on `migrate --from qtsq --to sqlite --verify`.
- **Verified (`2026-12-26`):** `sofuu-core` targeted unit tests **41 passed, 0 failed, 1 ignored** (2k/10k/50k Rust bench); `brain_binding` and `lifecycle_coordinator` integration tests **1/1** each; stripped `./sofuu` (`-p sofuu-core --bin sofuu`, SHA-1 `--pagesize 16384`) **6,288,016 B ≤ 6,291,456 B** (**3,440 B** headroom); `panic-ratchet`, `bc-check` (22/22), and `docs-lint` (732 files) clean. Full `make` stops early in unrelated `sofuu-ui` edits (`sofuu-ui/src/ir.rs`).

## 12. Lean Core Separation & Opt-In Feature Gates — 2026-12-27

Default workspace and `./sofuu` builds now carry only the core runtime — excluding standalone companion binaries (`sofuu-web`, `sofuu-emu`) from `default-members` and gating frozen/preview/legacy in-core modules behind opt-in Cargo features (off by default):

- **Workspace `default-members` (`Cargo.toml`):** `sofuu-alloc`, `sofuu-core`, `sofuu-ffi`, `sofuu-capi` only (`sofuu-web` and `sofuu-emu` stay in `members` for isolated `cargo build/test -p <crate>`). Default core builds are fully decoupled from sibling `sofuu-ui/`.
- **Opt-in `sofuu-core` features (all off by default, fail-closed `[E_CAPABILITY]` stubs):**
  - `infer` (`infer-tests = ["infer"]`): gates frozen `domains/infer/` (**57,665 LOC**), `rt/model_caps.rs` GGUF probe, `rlm/real_model.rs`, `rt/ai.rs` local-engine paths, and `main.rs` `infer`/`swarm` commands via a minimal stub in `domains/mod.rs`.
  - `robotics`: gates preview `domains/robotics/` (**8,614 LOC**), `drone_cmd`, `rt/mod.rs` re-exports, `domains/kaze/caps.rs` manifest, `rt/policy.rs` `hardware.send`, and `main.rs` `drone` command via a fail-closed `hardware` stub in `rt/mod.rs`.
  - `web-legacy`: gates `frontend/{ai_worker,build,dev_server,runtime}` while keeping `frontend::transpile` always compiled for `.jsx`/`.tsx` script support.
  - `pqc-lan`: already opt-in.
- **Capability discovery:** `sofuu capabilities` (`capabilities.rs`) now reports `pqcLan`, `infer`, `robotics`, and `webLegacy` booleans matching the compiled feature set exactly.
- **Verified (`2026-12-27`):** stripped lean `./sofuu` dropped from `6,288,016 B` (`3,440 B` headroom) to **`5,211,360 B` (`4.97 MiB`)** — **`1,080,096 B` (`+1.03 MiB`) headroom** with **0 warnings** in `sofuu-core`. `cargo check --bins`, `cargo check -p sofuu-core --bins --features infer,robotics,web-legacy`, `capabilities::` **6/6**, `panic-ratchet`, `bc-check` (22/22), and `docs-lint` all pass; live smoke test verified SQLite WAL `memory`/`kvHints` and `[E_CAPABILITY]` refusals on `infer`, `swarm`, `drone`, and `build`.

## 13. Universal UI Rendering — Pipeline 9, Native SVG, Fonts & React Target (`UR-0`–`UR-6`) — 2026-12-29

All seven phases of `docs/plans/PLAN-UNIVERSAL-UI-RENDERING-SVG-FONTS-AND-REACT-TARGET.md` landed across `sofuu-ui` and `sofuu` while keeping the lean `./sofuu` binary at **`5.0M`**:

- **GPU Pipeline 9 (`sprite`):** MSL, GLSL 330/ES3/450, and 18 `.spv` modules (`check_ui_shaders.sh` 9×2); supports straight-alpha, premultiplied-alpha, GPU tint, rounded-rect clipping, and `R8` SDF icons across Metal (dirty-rect `replaceRegion`), GL/GLES, Vulkan/MoltenVK, Linux/Windows/Android, headless `offscreen.rs` (`sofuu_gpu_offscreen_update_images`), and `sofuu-raster` (`0-LSB` exact parity).
- **Native pure-Rust SVG (`--features svg`):** `sofuu-ui/src/svg.rs` (`resvg 0.45.1` / `usvg` / `tiny-skia`, `1 MiB` / `4,096` nodes / `1,024 px` caps, SSRF blocking, `currentColor` GPU-tint fast path, 9 Lucide `builtin_svg` icons) + `NodeKind::Svg` / `SetSvg` + `PlatformImageDecoder` WebP/AVIF hook; enabled on `sofuu-gpu` and `sofuu-emu` (`./sofuu-library`: `4.6M`).
- **Typography & Layout:** `FontRegistry` (`ttf-parser` + `rustybuzz`, `48 MiB` cap, CSS fallback stack, OpenType `FontMetrics`, `optical_baseline_y`/`optical_top_y`, shared `usvg` `fontdb`, per-glyph LRU dynamic atlas compaction, `TextDecoration`), plus `Justify`, `flex_wrap`, `Position::Absolute`, `Align::Baseline`, `Transform2D::inverse_point`, and WCAG AA/AAA `Theme` token tests.
- **Native React/JSX target (zero WebView):** `sofuu-ui/bindings/js/react_sofuu.js` (hooks, Context, `ErrorBoundary`, HTML/SVG/Tailwind-subset mapper with `W_UI_COMPAT_UNSUPPORTED`, inline `<svg>` → `NodeKind::Svg`, live `mount()` / `diffNodes()` with atomic `applyPatchesChecked` rollback).
- **EMU Strip & Unified Error Registry:** clickable `Ctrl | Diag | Tree` tabs + live diagnostics/tree/font readout (`crates/sofuu-gpu/src/strip.rs`), `E_UI_TEXT_NO_INK` pixel invariant (`sofuu-emu/src/screenshot.rs`), native `"patches_checked"` handler (`ui_worker.rs`), and subsystem `15 ("ui")` with all **42** `E_UI_*`/`W_UI_*`/`E_GPU_*`/`W_GPU_*`/`E_EMU_*`/`W_EMU_*` codes in `scripts/error_registry.json` (**241 total codes** after schema v2 + `C1`–`C6` + CLI plan).

## 14. Hardening Freeze H1 — 2026-12-30

- **Brain startup.** The worker binding checks an existing brain file's header before selecting a backend or creating a sidecar. An existing SQLite file takes precedence over a sibling worker store. A valid legacy QTSQ store delegates to native QTSQ where linked. Invalid files produce a typed `E_CORRUPT` refusal before `serve` starts listening.
- **CLI and embedded runtimes.** The CLI registers its worker entry point. Other hosts can explicitly set `SOFUU_BRAIN_WORKER_BIN`. A QTSQ-linked embedded host can use native memory in-process without a worker executable. The worker shim loads on first access to `sofuu.memory` or `sofuu.brain` and uses the shared flat memory API.
- **Process and FD lifetime.** The signal handler writes to a nonblocking self-pipe. The watchdog wakes the idle libuv loop for signal dispatch. The coordinator owns its registry, pending file, and socket through a drop guard. `runtime status` prunes dead-PID files after SIGKILL. The Unix orphan guard closes its pipe and is reaped when its last tracked child exits.
- **QuickJS and the C API.** The stream caller owns callback values on the lean disabled-local path, and the C API emits the terminal `E_CAPABILITY`. The evaluator snapshot retains its source filename for dynamic imports. [H1 receipt](docs/plans/receipts/hardening-h1-2026-12-30T095509Z.md)

## 15. Hardening Freeze H2 — 2026-12-30

- Coordinator and brain IPC use a finite budget for connect and framing. The MCP client times out waiting for initialization and terminates the peer's process group after the disconnect grace period. Native fetch and provider transfers have a total ceiling.
- Policy reads validate size, file type, and schema before CLI, serve, agent, or MCP work starts. SQLite rolls back injected writes inside the transaction and refuses an invalid WAL header before recovery can discard it.
- The boundary gate drives the shipped CLI through the fault catalog. Crash tests verify process cleanup and committed SQLite state. The soak samples idle CPU, RSS growth, descriptor count, and runtime files. [Verification commands](TESTING.md#hardening-freeze-verification)
