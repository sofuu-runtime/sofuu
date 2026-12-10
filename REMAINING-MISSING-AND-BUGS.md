# Remaining Items, Missing Implementations, and Active Bugs

> **Snapshot date:** 2026-12-10  
> **Repositories covered:** `ai-native-js-runtime` and sibling `sofuu-ui`  
> **Frozen subsystem:** Custom in-process inference (`crates/sofuu-core/src/domains/infer/`, `infer-tests`) was frozen on **2026-12-06** until explicitly resumed (`SOFUU_RUN_FROZEN_INFER=1`) and is excluded from active test runs.

This document records every verified compile failure, runtime/tooling bug, compiler warning, partially wired feature, missing hardware environment, and unstarted plan observed in the working tree.

---

## 1. Active Bugs & Broken Checks

### 1.1 `sofuu-core` lib tests fail to compile (`error[E0061]`) — and gate masking
- **Where:** `crates/sofuu-core/src/rt/brain_worker.rs:2592` and `crates/sofuu-core/src/rt/brain_worker.rs:2676`
- **Failure:** `cargo test -p sofuu-core --lib --no-run` aborts with 2 `E0061` errors because `reopened.recall(&[...], ...)` is called with 2 arguments after `BrainStore::recall` (`brain_worker.rs:542`) was extended to 3 arguments (`Option<&str>` query-text filter as `#3`).
- **Masking bug:** `scripts/bench/whole_system_lifecycle_gate.py`'s `unit_suite` check discovers and runs a prebuilt `target/debug/deps/sofuu_core-*` test executable directly instead of invoking `cargo test -p sofuu-core --lib`, so the gate reported `unit_suite` passing against stale compiled artifacts while fresh compilation was broken.

### 1.2 `sofuu lint` ESM relative-import parse failure (`LINT_PARSE_UNVERIFIED`)
- **Where:** `crates/sofuu-core/src/rt/syntax.rs:111` + `crates/sofuu-core/src/lint_cmd.rs`
- **Failure:** Running `./sofuu lint self-tests --strict --json` reports `ok: false`, `warnings: 2` (`LINT_PARSE_UNVERIFIED`) on `self-tests/fixtures/lib/strings.js` and `self-tests/priority2.test.js`, plus `blocked: 1` (`LINT_POLICY_ABSENT`).
- **Root cause:** `syntax.rs:111` passes `format!("<sofuu-parse:{}>", filename)` as the module name to QuickJS compilation; when resolving relative `./math.js`, the module loader resolves against `<sofuu-parse:self-tests/fixtures/lib/math.js` (`package '<sofuu-parse:self-tests' is not installed`).

### 1.3 Active Rust compiler warnings
- **`sofuu-core`:** `55` warnings on `cargo check -p sofuu-core --lib`; `89` warnings alongside the 2 `E0061` errors on `cargo test -p sofuu-core --lib --no-run` (including unused assignments/variables/imports/methods in `rt/tui.rs:1626,1632,1634`, `rt/brain_worker.rs:474`, `rt/mcp.rs:151`, `rt/fs.rs:409`, `rt/brain_lock.rs:316`, `ui_bridge.rs:118`, `ts.rs:814`, `rlm/js_api.rs:95`, `modules/process.rs`).
- **`sofuu-ui`:**
  - Default (`kit-r1`): `sofuu-ui/src/kit/registry.rs:135` emits `warning: unused macro definition: component_r2`.
  - Feature `--features kit-r2-ai-desktop`: `sofuu-ui/src/kit/r2.rs:4682` emits `warning: variable does not need to be mutable` (`let mut head = vec![...]`).
  - Test target (`cargo check --tests`): `sofuu-ui/src/design/panel.rs:927` emits `warning: function pressing_undo_reverts_the_nudge_and_updates_the_panel is never used`.
- **`sofuu-capi`:** `17` warnings (`unused attribute` annotations and unused helpers `install_android_panic_hook` / `envelope_message` in `crates/sofuu-capi/src/lib.rs`).
- **`sofuu-ffi`:** `2` `non_upper_case_globals` warnings (`crates/sofuu-ffi/src/qjs.rs:544-545`).
- **`sofuu-gpu` (test target):** `3` warnings in `crates/sofuu-gpu/src/a11y/atspi.rs` (`unused import FIELD_SIGNATURE`, `dead_code` on `Bus::buffer` and `Bus::read_exact`).

---

## 2. Half-Wired / Incomplete Items Within Implemented Plans

### 2.1 Adaptive Coordinator & On-Demand Lifecycle (`PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE.md`)
- **QTSQ release keeps in-process Brain:** `crates/sofuu-core/src/rt/mod.rs:33` gates `pub mod brain_binding;` behind `#[cfg(all(unix, any(not(has_qtsq), debug_assertions)))]`. Release QTSQ builds (including `./sofuu`) keep `sofuu.memory` in-process (`.qtsq`) because `W_BRAIN` (`rt/brain_worker.rs`) uses a portable JSON/gzip `.worker/` store rather than native `.qtsq` ownership.
- **`ActivityScheduler::set_phase` unwired in runtime loop:** `ActivityScheduler::set_phase` (`crates/sofuu-core/src/rt/supervisor.rs:1582`) and phase-based `StopNow` eviction are covered in unit tests, but have no production coordinator callers yet.
- **`W_AGENT` mid-batch auto-replay disabled:** `AgentWarmContext` checkpoints stream after turns for next-turn `warmKey` + `resume` continuation, but mid-batch child kills report a failed batch rather than auto-replaying without per-tool idempotency contracts.
- **`W_MCP` mid-call fault-injection gap:** `McpSchemaCache` lives in `src/js/agent.js`, not a Rust `LeaseGuard` worker slot; no live test SIGKILLs an in-flight `tools/call` to prove single execution.
- **Metal upload-ring high-water memory not shrunk:** `ensure_upload_buffer` in `crates/sofuu-gpu/native/macos_metal.m` retains its three-slot high-water ring while `W_UI` stays alive rather than shrinking on low pressure.
- **Linux `pidfd` branch unverified:** The `#[cfg(target_os = "linux")]` `pidfd_open` + `poll` supervisor path has not been compiled or executed on a Linux host/CI runner yet.

### 2.2 Project-Native `sofuu lint` & `sofuu test` (`PLAN-SOFUU-LINT-AND-TEST-CLI.md`)
- **Duplicate source scanner:** `lint_cmd.rs` keeps its own policy/source scanner instead of sharing one unified pass with `crates/sofuu-core/src/compiler.rs` (as documented in `lint_cmd.rs:24-28`).
- **Worker chaos & UI memory accounting limits in `sofuu test`:** `ctx.withChaos(k, fn)` in `src/js/test_runner.js` covers JS `fetch`/`fs` faults only and refuses uninjectable Rust/worker faults (such as `worker_kill_mid_read`) as `BLOCKED` (`E_TEST_UNAVAILABLE`); `ctx.renderUi` explicitly leaves residual Metal/font mmap accounting to `W_UI`.

### 2.3 UI Catalog Expansion & PQC Security (`PLAN-UI-CATALOG-EXPANSION-AND-PQC-SECURITY.md`)
- **Wave R2 open items:** `119` R2 widgets are implemented behind `--features kit-r2-ai-desktop` (`72` R1 + `119` R2 = `191` components, `115` wired), while engine-dependent R2 items (focus scopes, virtual grid, rich text editor, data-table freeze, aspect ratio, kanban drag) remain open. The R2 host specimen render stays blocked in offline release builds on missing cached `adler2` `.crate` archives.
- **Wave R3–R5 unstarted (`0%` built):** Overall catalog stands at `132` shipped / `104` partial / `247` planned of `483` components, and `33` shipped / `12` partial / `144` planned of `189` effects.
- **PQC integration incomplete (`PQC2–PQC4`):** Standalone `crates/sofuu-pqc` (`PQC1`, ML-KEM-768 + X25519 hybrid, `53` passing tests) landed, while runtime `PQC2` `ui_bridge` / `install.sh` checks and `PQC3–PQC4` remain open.

### 2.4 UI / GPU / Emulator Hardening (`PLAN-UI-GPU-EMU-REMAINING-HARDENING-AND-GENERALIZATION.md`)
- **`REM5` remaining physical environments:** Raspberry Pi 5 (Wayland/EGL + Vulkan offscreen) and macOS (`vulkan_offscreen_backdrop` after the `vkCmdEndRenderPass` ordering fix) pass, leaving Windows (WGL/Vulkan + UIA), physical Android ARM64 (TalkBack/IME/release keystore signing), full Apple `xcodebuild`/VoiceOver, X11, windowed Vulkan WSI, physical touchscreen, and Linux AT-SPI screen-reader bus traces unverified.
- **Pi 5 remaining failures:** In `sofuu-emu`, `warm_headless_context_captures_a_frame_under_ten_ms` measures `11.198 ms` median against the `10 ms` software-raster budget (`20/21`), and `SOFUU_UI_FULLSCREEN=1` trips the macOS-calibrated `914 px` `window.strip_fits` check at step 16.

### 2.5 Release Binary Headroom
- Stripped release `./sofuu` measures **`6,178,752 B`** against the updated **`6,186,598 B` (`5.9 MiB`)** cap (`7,846 B` headroom remaining).

---

## 3. Unstarted Plans (`0%` Implemented)

The following `docs/plans/` specifications have not started implementation yet:
1. `docs/plans/PLAN-STRICT-COMPILER-RELIABILITY-GATE.md` — strict compiler gating and reliability checks for `sofuu compile` and Kaze compilation pipelines.
2. `docs/plans/PLAN-SDK-AND-BINARY-CONTRACT-RELIABILITY.md` — reliability contract enforcement across C ABI / SDK / binary embedders (`sofuu-capi`, Android/iOS/desktop consumers).
3. `docs/plans/PLAN-REAL-WORLD-RELIABILITY-AND-BENCHMARK-GATES.md` — end-to-end real-world reliability suites and non-synthetic benchmark gates.

Other existing open roadmap/division backlog items in `sofuu-map.md`:
- **D02:** Zero-copy mmap QTSQ validation for multi-process concurrency.
- **D05:** Incremental Kaze AST caching; Kaze capability-safety release compatibility (`K0`/`K1`).
- **D08:** Interactive step debugging hooks (`--inspect-brk`) for Kaze VM execution.
- **D09:** Physical Android device SDK/camera verification and automated Gradle CI verification.

---

## 4. Frozen Until Resumed

- **Custom Local Inference Engine (`D06`, `crates/sofuu-core/src/domains/infer/`, `infer-tests`):** Frozen on **2026-12-06** per maintainer directive. Excluded from default build/test cycles (`SOFUU_RUN_FROZEN_INFER=1` required for manual verification).
