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
| **D01** | Core Substrate & Event Loop | QuickJS engine, `libuv` event loop, adaptive coordinator lifecycle, custom memory allocator (`sofuu-alloc`), C ABI, post-quantum crypto, fuzz harnesses | `crates/sofuu-alloc/`, `crates/sofuu-ffi/`, `crates/sofuu-capi/`, `crates/sofuu-pqc/`, `crates/sofuu-core/src/rt/`, `crates/fuzz/` | Core (PQC opt-in) |
| **D02** | Cognitive Vector Memory | In-process QTSQ storage engine, SIMD cosine/HNSW recall, CMA memory lifecycle, deterministic 768-dim local embedder | `crates/sofuu-core/src/domains/memory/`, `crates/sofuu-core/src/embedding/`, `crates/sofuu-core/src/brain_cmd.rs` | Core |
| **D03** | Autonomous AI Agents | Multi-step agent loops, turn-block context retention, hierarchical sub-agents, reactive triggers/evaluators, daemon & messaging channels | `src/js/{agent,agent_extras,triggers,evaluators,extractor,channels}.js`, `crates/sofuu-core/src/{agent_main,daemon_cmd,channel_config,chat}.rs` | Core |
| **D04** | Tool Belt & Protocol Gates | Sandboxed built-in tools, OpenAPI bridge, keyless web search, SSRF/path firewall, native MCP client/server, minimal WASM sandbox | `crates/sofuu-core/src/mcp/`, `crates/sofuu-core/src/rt/{policy,mcp,wasm_plugin}.rs`, `src/js/{tools,plugins,web}.js` | Core (WASM MVP partial) |
| **D05** | Kaze Language & Compiler | Dual human/machine `.kaze` parser, C99 emitter, arena bytecode VM, capability gates, standalone AOT executable packaging | `crates/sofuu-core/src/domains/kaze/`, `crates/sofuu-core/src/{compiler,micro_main,script_cmd}.rs`, `example-agents/` | Core |
| **D06** | Hardware Inference Engine | Local GGUF/SafeTensors execution, Metal/CUDA kernels, `sofuu swarm` LAN layer pipelining, TinyMLP gates | `crates/sofuu-core/src/domains/infer/`, `crates/sofuu-core/src/ml/`, `crates/ml-train/` | Experimental Preview (Frozen) |
| **D07** | Robotics & Edge Telemetry | MAVLink 2.0 protocol codec, Linux sysfs & v2 chardev GPIO, geofence/freshness safety gates, hardware actuation policy | `crates/sofuu-core/src/domains/robotics/`, `crates/sofuu-core/src/drone_cmd.rs` | Preview (live hardware unverified) |
| **D08** | CLI, Interactive TUI, Web Dev & REPL | Command dispatcher, interactive `chat` TUI, `serve`/`host`/`gateway`, `sofuu dev`/`web` JSX/TSX engine & `crates/sofuu-web/` SSR/router, `lint`/`test`/`doctor` | `src/js/{chat_tui,serve,test_runner}.js`, `crates/sofuu-core/src/{main,bundler,lint_cmd,test_cmd}.rs`, `crates/sofuu-core/src/frontend/`, `crates/sofuu-web/` | Core (`dev`/`sofuu-web` v1) |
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
- **FX-WEB & remaining non-blocking limits:** AOT page SSR is buffered-only and applies only to manifest page routes; there is no AOT API/middleware runtime, and `--embed-brain` is copied/listed but not loaded. `useObject` is JSON-mode post-hoc JSON Schema-subset validation, not grammar-constrained decoding; microZod/function validators are client-only. Streaming SSR is limited to `Suspense` graphs with no middleware. Non-macOS watcher fallback (inotify/poll) is unexercised. The launcher uses its own `SFUUWEB1` trailer (no `SOFUU_BIN_V1`/`inspect-binary` integrity verification), extraction is left in the temp dir, and non-macOS launcher signing is untested. Dev-loopback `fetch()` requires `SOFUU_ALLOW_LOOPBACK=1`. `WebConfig::policy_file` is parsed but unwired; Fast Refresh hooks assume non-layout-wrapped components; desktop `models.selectprofile` persists UI prefs rather than `~/.sofuu/config.json`.
