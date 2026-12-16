# Remaining Items, Missing Implementations, and Active Bugs

> **Snapshot date:** 2026-12-10  
> **Repositories covered:** `ai-native-js-runtime` and sibling `sofuu-ui`  
> **Frozen subsystem:** Custom in-process inference (`crates/sofuu-core/src/domains/infer/`, `infer-tests`) was frozen on **2026-12-06** until explicitly resumed (`SOFUU_RUN_FROZEN_INFER=1`) and is excluded from active test runs.

This document records every verified compile failure, runtime/tooling bug, compiler warning, partially wired feature, missing hardware environment, and unstarted plan observed in the working tree.

> **Status update (2026-12-16):** Follow-up verification fixes landed for `MmapBufferPool::get_raw` miss page-rounding (`pool.rs`, fixing `engine_budget`), QuickJS `in_stack_overflow` recursion guard (`deps/quickjs/quickjs.c`) + `console.rs` OOM propagation, `sofuu-ffi/build.rs`/`uv.rs` & non-frozen `sofuu-core` warnings, and `agent.js` `withCancelGuard` `setInterval` removal (`agent.bc{,.gz}` regenerated). Verified on macOS arm64: `whole_system_lifecycle_gate.py --strict` **22/22 PASS**, `allocator_retention.py` **3/3 PASS** (`+464 KiB` emu / `+32 KiB` capi), `real_world_gates.py` **3/0/1**, `sdk_verify.sh` **6/0/3**, `sofuu-alloc` **59/59** (`66/66` with `counting,small-slab`), `./sofuu` **6,276,608 B**, `bc-check` 22/22, `abi-check` 63/63, `docs-lint` clean.
>
> **Status update (2026-12-15):** Fix Plans A (`LC1–LC7`) and B (`CA1–CA6`) landed and were verified on this macOS arm64 host: `§1.4` orphan containment is fixed (`real_world_gates` 3/0/1), the lifecycle gate passes 22/22 (`mcp_process_lifecycle` added), the full C-ABI suite is 77 passed/0 failed/1 ignored (591.70 s with local real models), `rt::` is 488 passed, `sofuu-alloc` is 57/57 (64/64 with `counting,small-slab`), and `./sofuu` is 6,276,608 B (valid ad-hoc SHA-1 signature). Blocked/unverified residuals are recorded in §2.1, §2.6, §2.7 and the two fix plans: native `.qtsq` worker codec + `MappedSegment`, Linux/Windows CI/runtime tests, ASan/TSan and iOS/Android/Windows VM checks, nested `sofuu-ui` tests, and pre-existing `ui-goldens` drift.
>
> **Status update (2026-12-11):** §1.1, §1.2 and the non-frozen/non-vendored part of §1.3 are fixed and verified on this Mac. The `W_MCP` mid-call SIGKILL gate (§2.1) and the Metal upload-ring watermark shrink (§2.1) are implemented and gated. Remaining §1.3 warnings are confined to the frozen `domains/infer` tree and vendored `httparse`; all hardware/OS-bound, PQC-key-publication, and §3 plan items are unchanged. The UI catalog long tail is now complete (see §2.3): 483/483 components registered, 189/189 effect rows mapped.

---

## 1. Active Bugs & Broken Checks

### 1.1 `sofuu-core` lib tests fail to compile (`error[E0061]`) — and gate masking
**Status: ✅ Fixed 2026-12-11.** Both `recall` calls pass the third `None` argument; `cargo test -p sofuu-core --lib rt::brain_worker` is 8/8, and `gate_unit_suite`/`gate_supervisor_suite` now invoke fresh `cargo test` runs instead of stale `target/debug/deps/*` binaries.
- **Where:** `crates/sofuu-core/src/rt/brain_worker.rs:2592` and `crates/sofuu-core/src/rt/brain_worker.rs:2676`
- **Failure:** `cargo test -p sofuu-core --lib --no-run` aborts with 2 `E0061` errors because `reopened.recall(&[...], ...)` is called with 2 arguments after `BrainStore::recall` (`brain_worker.rs:542`) was extended to 3 arguments (`Option<&str>` query-text filter as `#3`).
- **Masking bug:** `scripts/bench/whole_system_lifecycle_gate.py`'s `unit_suite` check discovers and runs a prebuilt `target/debug/deps/sofuu_core-*` test executable directly instead of invoking `cargo test -p sofuu-core --lib`, so the gate reported `unit_suite` passing against stale compiled artifacts while fresh compilation was broken.

### 1.2 `sofuu lint` ESM relative-import parse failure (`LINT_PARSE_UNVERIFIED`)
**Status: ✅ Fixed 2026-12-11.** The parse-probe loader resolves the real dependency file under the synthetic `<sofuu-parse:...>` name without moving the loader base; `./sofuu lint self-tests --json` now reports `warnings: 0` (only the documented `LINT_POLICY_ABSENT` remains), with a regression test in `self-tests/esm_compat.test.js`.
- **Where:** `crates/sofuu-core/src/rt/syntax.rs:111` + `crates/sofuu-core/src/lint_cmd.rs`
- **Failure:** Running `./sofuu lint self-tests --strict --json` reports `ok: false`, `warnings: 2` (`LINT_PARSE_UNVERIFIED`) on `self-tests/fixtures/lib/strings.js` and `self-tests/priority2.test.js`, plus `blocked: 1` (`LINT_POLICY_ABSENT`).
- **Root cause:** `syntax.rs:111` passes `format!("<sofuu-parse:{}>", filename)` as the module name to QuickJS compilation; when resolving relative `./math.js`, the module loader resolves against `<sofuu-parse:self-tests/fixtures/lib/math.js` (`package '<sofuu-parse:self-tests' is not installed`).

### 1.3 Active Rust compiler warnings
**Status: ✅ Closed outside frozen/vendored code (2026-12-11).** `cargo check -p sofuu-core --lib --tests` (debug and release) now has **zero** warnings in non-frozen, non-vendored sources; `sofuu-capi`, `sofuu-ffi`, `sofuu-gpu --tests` and `sofuu-ui --tests` have zero own warnings. Remaining warnings are the frozen `domains/infer` tree and vendored `crates/vendor/httparse` (27). The burn-down removed duplicate `#[no_mangle]` attributes, unused imports/locals, dead test helpers, non-snake-case test fixtures, an unnecessary `drop` on a reference, and the missing `#[test]` on `design::panel`'s undo test (which now passes).
- **At snapshot:** `55` core lib / `89` with tests, `17` capi, `2` ffi, `3` gpu test, `3` ui warnings.

### 1.4 Tool subprocesses survive a parent `SIGKILL` (no parent-death guard)
**Status: ✅ Fixed 2026-12-15 (`LC4`).** Unix `uv_spawn` children run detached as session/process-group leaders (`UV_PROCESS_DETACHED`), are announced over a CLOEXEC pipe to a session-isolated `sofuu __orphan-guard`, and on parent EOF (including `SIGKILL`) the guard sends `SIGKILL` to `-pgid` plus the leader; Rust `Command` children use `setpgid(0,0)` and Linux `PR_SET_PDEATHSIG(SIGTERM)` with a parent-race check. Verified: `real_world_gates.py --binary ./sofuu --json` → `3 passed, 0 failed, 1 skipped`; `orphan_sweep` reports `1 descendants, all gone in 1 ms`, brain verify exit 0 (`docs/plans/receipts/real-world-fix-2026-12-15.json`). Linux `PR_SET_PDEATHSIG` and Windows runtime paths remain code-complete but unverified on this macOS host (see §2.1).
- **Where:** `crates/sofuu-core/src/rt/supervisor.rs` (spawn/reap), `crates/sofuu-core/src/rt/mcp.rs` (stdio children), the `bash`/tool execution path, `src/js/serve.js`.
- **Reproduction:** `sofuu serve --brain b.qtsq --token t`, then `POST /v1/tools/bash/call {"args":{"command":"sleep 300"}}`, then `kill -9` the server. The child is reparented to pid 1 and keeps running; the gate watches it for 2 s and then fails.
- **Root cause:** there is no child-side parent-death primitive anywhere — `grep -rn "getppid\|PDEATHSIG" crates/` is empty. `rt/supervisor.rs`'s `ExitWatcher` (kqueue `EVFILT_PROC/NOTE_EXIT`, Linux `pidfd`) detects child exits *from the parent*, so it cannot act once the parent is gone. `SIGKILL` cannot be caught, and macOS has no `PR_SET_PDEATHSIG`.
- **What a fix needs:** an intermediary that outlives the host (an `EVFILT_PROC` watchdog over the parent pid, or a wrapper that exits on pipe EOF) wrapping every spawn, plus the Linux `PR_SET_PDEATHSIG`/`pidfd` path. `scripts/bench/whole_system_lifecycle_gate.py` asserts children die only while the coordinator is alive, which is why this stayed invisible.

### 1.5 `sofuu.mcp.loadConfig` is absent in a fresh `serve` process, so `doctor` reports an MCP failure
**Status: 🔴 Open — observed 2026-12-14.** The `sdk-verify` `binary-doctor` check surfaced `"MCP config FAILED: not a function"` on a clean `HOME`.
- **Where:** `src/js/tools.js:1811` (`sofuu.mcp.loadConfig = async function …`) vs `crates/sofuu-core/src/rt/mcp.rs:3579` (`sofuu_js_set_property_str(ctx, sofuu, "mcp", mcp_obj)` — replaces the whole namespace object) and the paged wrapper at `src/js/tools.js:3765` (`sofuu.mcp.__paged = true`).
- **Symptom:** depending on process, `Object.keys(sofuu.mcp)` is either `[]` (the native object) or `["loadConfig","__serveWrapped","__paged"]` with `typeof sofuu.mcp.loadConfig === "undefined"` — i.e. an own key whose value is not the function that was assigned. `src/js/chat.js:664` and `src/js/kaze_async.js:307` already tolerate the absence, so chat degrades to "MCP tools off" instead of failing loudly.
- **Not fixed here:** `tools.js` and the namespace paging belong to the in-flight JS/UI work; the two writers need one owner (assign properties onto the existing object rather than replacing it).

### 1.6 Local `~/.sofuu/brain/brain.qtsq` has one CRC-damaged record
**Status: ⚠️ Contained, needs an operator decision (found 2026-12-14).**
- **Where:** `.sofuu/brain/brain.qtsq.d/seg-000024-000001.qtsq`, record id 6.
- **Symptom:** `sofuu doctor --json` prints `RECORD DAMAGE: … record id 6 failed its CRC (stored 02c54764, found 0c38f88b)` and exits 1 (`failures: 1`). The store keeps the other 6 records and repairs on write, so this is a data-integrity event on this machine, not a runtime fault — but it means `doctor` is red locally and any gate that reads the developer's own store must isolate `HOME` (the new `binary-doctor` check does).
- **Action:** re-remember the lost fact, or restore the store from a backup (`sofuu brain restore`), then re-run `sofuu brain verify`.

---

## 2. Half-Wired / Incomplete Items Within Implemented Plans

### 2.1 Adaptive Coordinator & On-Demand Lifecycle (`PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE.md`)
- **QTSQ release keeps in-process Brain by default, and `W_BRAIN` has no native codec:** the `not(has_qtsq)` gate in `rt/mod.rs` and the `rlm/js_api.rs` install gate are lifted to `#[cfg(unix)]`, so `W_BRAIN` compiles and is reachable in QTSQ builds via `SOFUU_BRAIN_WORKER=1`; `install()` still defaults to the in-process `.qtsq` brain. The native `libqtsq.a` backend for `rt/brain_worker.rs` remains a **U2 residual**: it needs an interchangeable manifest/embedding-id contract, the vault/KDF + `plaintext` path, per-record version merge, digest verification after reopen, and reclaim; implementing it without those contracts risks brain corruption. The worker still uses the portable JSON/gzip `<store>.worker/` store.
- **`ActivityScheduler` phases are wired, not yet measured under load:** `set_phase(Recall/Code/ToolCall/Ui/Idle)` + `set_ui_visible` are called from `src/js/chat_tui.js`, `src/js/agent.js` (`execToolWithPolicy`) and `rt/ui_bridge.rs`; phase-based `StopNow` eviction is covered by supervisor unit tests and the sweep. Long-run phase churn on a real interactive session is not yet benchmarked.
- **`W_AGENT` mid-batch auto-replay disabled:** `AgentWarmContext` checkpoints stream after turns for next-turn `warmKey` + `resume` continuation, but mid-batch child kills report a failed batch rather than auto-replaying without per-tool idempotency contracts.
- **`W_MCP` mid-call fault-injection gate & Rust wiring:** ✅ **Fixed (`2026-12-11` gate; `2026-12-15` Rust wiring).** `gate_mcp_midcall_kill` in `scripts/bench/whole_system_lifecycle_gate.py` proves `E_MCP_OUTCOME_UNKNOWN` and single-execution, and `crates/sofuu-core/src/rt/mcp.rs` now calls `admit_spawn`, `track_ephemeral`/`untrack_ephemeral`, `orphan_guard::track`, and `win_job::contain`. The probe wrapper in `agent.js` (`McpSchemaCache`) remains outside a Rust `LeaseGuard` slot.
- **2026-12-15 Lifecycle & Budget Fixes (`LC1–LC5` complete; `LC6` warnings complete):**
  - `rt/mcp.rs`: `W_MCP` spawn now calls `admit_spawn(WorkerClass::Mcp)` (fail-closed `E_MEM_BUDGET`), registers ephemeral supervisor slots via `track_ephemeral`, tracks `orphan_guard` and `win_job::contain`, and untracks on exit/drop; proof gate `mcp_process_lifecycle` passes (real PID visible, refusal 0 spawns) in `whole_system_lifecycle_gate.py --strict` (**22/22**).
  - `rt/supervisor.rs` + `emu_cli.rs`: `PidOnly::try_exit()` observes exits without consuming wait status (`waitid(..., WNOWAIT)` Unix / `OpenProcess`+`WaitForSingleObject` Windows); identity check + `kill(0)` fallback; `enforce_rss_cap` requires `identity_matches()`; ghost `emu-serve` idle slots clear within one sweep; `spawn_emu` propagates deterministic `E_UI_EMU_TIMEOUT`/budget errors instead of spawning a third renderer (tests `ephemeral_emu_slot_clears_on_sweep_after_idle_exit`, `rss_cap_skips_a_mismatched_start_time`, `deterministic_emu_timeout_spawns_only_once`; `rt::supervisor` 25/25).
  - `rt/win_job.rs`: bounded PID-keyed `JOB_HANDLES` (`MAX_JOB_HANDLES = 1024`) with `sweep()`/`release()` closing exited child handles, wired into `untrack_ephemeral` and coordinator sweep; Windows runtime tests remain blocked on this macOS host.
  - `rt/http_client.rs` + `rt/loop.rs` + `sofuu-capi`: `TIMEOUT_TIMERS`, `STREAM_CHECKS` and `ABORT_TIMERS` keyed per `uv_loop_t*` with `close_loop_state` teardown; `sofuu_loop_pin` pins the active runtime loop before C-ABI eval/call. `config_defaults_do_not_leak_across_runtimes` finishes in **0.09 s**; full C-ABI suite **77 passed / 0 failed / 1 ignored** (591.70 s with local real models).
  - `rt/orphan_guard.rs` + `rt/process_spawn.rs`: parent-death CLOEXEC pipe + session-isolated guard reaping descendant `-pgid` trees on server `SIGKILL`; Rust `Command` children get `setpgid(0,0)` and Linux `PR_SET_PDEATHSIG`; `real_world_gates.py` is green `3 passed / 0 failed / 1 skipped`.
  - Warning debt: non-frozen warnings resolved (`compiler.rs`, `brain_binding.rs`, `http_client.rs`, `daemon_cmd.rs`); only frozen `domains/infer/` + vendored `httparse` warnings remain (29).
  - Open residuals tracked in [`docs/plans/PLAN-FIX-AND-COMPLETE-LIFECYCLE-AND-BUDGETS.md`](docs/plans/PLAN-FIX-AND-COMPLETE-LIFECYCLE-AND-BUDGETS.md): `U2` native `.qtsq` codec inside `W_BRAIN` (blocked on QTSQ reader/manifest contract; no checkout here) and `U4` Linux/Windows CI/runtime verification (macOS-only host/CI matrix).
- **Metal upload-ring high-water memory not shrunk:** ✅ **Fixed 2026-12-11.** `ensure_upload_buffer` in `crates/sofuu-gpu/native/macos_metal.m` now ages all nine rings every frame; after 8 quiet frames with `stride > 4 × bytes` (or zero use) it reallocates at `max(4096, ceil_pow2(bytes))`. The native target builds and the size/UI gates pass; the shrink is not measured by a GPU-memory assertion on this host.
- **Linux `pidfd` branch unverified:** The `#[cfg(target_os = "linux")]` `pidfd_open` + `poll` supervisor path, `/proc/meminfo` + cgroup v2 sampling, and the `/proc/self/status` self-guard have not been compiled or executed on a Linux host/CI runner yet.
- **Windows containment is code-complete but runtime-unverified:** `rt/win_job.rs` (per-child `JOB_OBJECT_LIMIT_PROCESS_MEMORY` + `KILL_ON_JOB_CLOSE`) is wired into `rt/process_spawn.rs` and both emu spawn paths and passes a standalone `x86_64-pc-windows-gnu` `--emit=metadata` type-check. The full Windows coordinator/worker parity build and a runtime kill test are blocked on the cross toolchain (the QTSQ header needs `pthread.h`; libuv/curl link paths are missing).
- **macOS self-limits are advisory:** `BudgetGovernor::apply_worker_self_limits()` (called on every `__worker` entry) cannot install `RLIMIT_AS` after exec on macOS — the dyld shared cache puts `VSZ` above any sane limit, so `setrlimit` returns `EINVAL`. The failure is logged and the 250 ms RSS watchdog remains the enforcement there; Linux applies the limit. `preexec` limits (emu, `sofuu.spawn`) still work because they are set before `exec`.
- **Self-guard and one-shot renderer share the same RSS cap:** `SOFUU_EMU_MEM_BUDGET_MB` drives both the host watchdog and the companion's self-guard; there is no separate headroom multiplier today. The measured fallback-glyph peak (`~99 MB` vs `256 MiB` Normal) leaves room, but a future heavier scene should revisit a `max(2 GiB, 6 × rss_budget)`-style `RLIMIT_AS` headroom for the font mmap (the current rlimit is `6 × cap`).

### 2.2 Project-Native `sofuu lint` & `sofuu test` (`PLAN-SOFUU-LINT-AND-TEST-CLI.md`)
- **Duplicate source scanner:** `lint_cmd.rs` keeps its own policy/source scanner instead of sharing one unified pass with `crates/sofuu-core/src/compiler.rs` (as documented in `lint_cmd.rs:24-28`).
- **Worker chaos & UI memory accounting limits in `sofuu test`:** `ctx.withChaos(k, fn)` in `src/js/test_runner.js` covers JS `fetch`/`fs` faults only and refuses uninjectable Rust/worker faults (such as `worker_kill_mid_read`) as `BLOCKED` (`E_TEST_UNAVAILABLE`); `ctx.renderUi` explicitly leaves residual Metal/font mmap accounting to `W_UI`.

### 2.3 UI Catalog Expansion & PQC Security (`PLAN-UI-CATALOG-EXPANSION-AND-PQC-SECURITY.md`)
- **Catalog complete (2026-12-11):** the registry now carries all `483` unique component names (`474` ✅, `9` 🟡) and `179` `FxKind`s covering all `189` effect rows (`173` exact + `16` documented aliases). The completion wave added **252** builders under `kit-r4-full` in `sofuu-ui/src/kit/catalog/` (foundations/actions/forms/selection, navigation/overlays/data/feedback, charts/editors/media, AI-native, domain, platform, and 43 standalone partial rows), each registry-gated, dispatched, JS-bound and covered by the registry/dispatch tests (**492** tiered lib tests pass; default surface unchanged at Release 1).
- **The nine 🟡 rows are host-model partials, not missing builders.** Each has a registered `kit-r4-full` builder, a JS constructor and live callback handles; the app owns the state machine behind it (`docs/UI-COMPONENTS-AND-EFFECTS.md` §1.2):
  - `RichTextInput` — `rich_text_input`: B/I/U/link toolbar, formatted body, `f0..f3` Click handles; host owns the edit buffer, caret/selection and IME.
  - `FileTree` — `file_tree`: indented rows with per-row `p0..pN` Click handles; host owns lazy child loading, expand state, selection path and keyboard tree nav.
  - `Collapsible` — `collapsible`: `open` mounts/unmounts the body, root Click handle; host/engine owns measured height animation and reduced motion.
  - `DataGrid` — `data_grid`: sortable header affordance, zebra rows, `c0..cN` Select handles; host owns filter, pin, resize, multi-sort and virtualization.
  - `Kanban` — `kanban`: columns/cards with `a{col}k{card}` Select handles; host owns cross-column drag/drop, reorder and keyboard move.
  - `ConnectionStatus` — `connection_status`: LED, last-sync detail, `retry` Click handle (R1 `connection_state` stays the LED row); host owns transport, backoff, latency history and sync.
  - `CodeEditor` — `code_editor`: gutter, line rows, static caret, `run` Click handle; host owns the edit buffer, caret/selection, syntax and undo.
  - `ChatStreaming` — `chat_streaming`: live text, caret rule, `stop` Click handle, rate stamp; host owns the token source, cancel and autoscroll.
  - `ChatApproval` — `chat_approval`: ordered queue (up to three) with `ok{i}`/`rej{i}` Click handles (R2 `approval_card` stays the single-request plate); host owns the approval store, side effects, timeout/deny and audit.
- **Handle audit (2026-12-11):** documenting the nine exposed three dead-handle bugs, now fixed — `rich_text_input` handles targeted `a*` instead of the real `f*` toolbar targets, `file_tree` targeted `a*` instead of `p*` row targets, and `collapsible` put its handle on a non-interactive root. All eight R4 partials that emit handles are now in the `catalog_handles_land_on_hit_targets` gate, so a future dead handle is a test failure rather than a silent control.
- **Effect shader expansion (2026-12-11):** the effect pass grew from 7 to **12 GPU modes** — RGB split, grain, scanlines, vignette and pixelate were added to MSL, GLSL 330, GLSL 450 and GLSL ES 3.0, and `crates/sofuu-gpu/src/shaders/spirv/effect.frag.spv` was regenerated and validates. Text-detail effects (gradient fill, stroke outline, 3D, engrave, selection, underline, kinetic type, variable weight) run as a CPU glyph pass in `apply_text_visual`; frosted/glass/liquid-glass/refraction reuse the backdrop-blur marker with per-kind tint/rim/blur parameters; emboss/neumorphism/claymorphism draw solid edge quads.
- **Still open from the R2 list:** engine-level focus scopes, virtual grid, data-table freeze and aspect-ratio constraints remain unimplemented; the R2 host specimen re-render is covered by `make ui-kit-parity` (filmstrip render, 0 errors) after the 2026-12-10 cargo-cache repair.
- **Golden 2x drift (2026-12-11):** `ui-goldens` is `10/20` on this working tree. Every 1x state is exact; the five 2x states per theme differ by 1–2 LSB in 8–12 text pixels (MAE `0.000`). The drift comes from the pre-existing, uncommitted ttf-parser fallback rasterizer rewrite (`sofuu-ui/src/fallback.rs`, `sofuu-ui/src/text.rs`), not from the catalog wave; baselines were deliberately not rebaselined. All other `ui-gates` targets pass, including `ui-journeys` (`v2-chat` 22/22 after the idle `VoiceOrb` fix), `ui-brand-transplant`, design journeys, `ui-catalog-parity`, C ABI/headless and the 10k-frame RSS gate.
- **PQC integration incomplete (`PQC3` mobile half, `PQC4` attestation):** `PQC1`/`PQC2` landed (see above) plus the `PQC3` server+client crypto slice (2026-12-11): ChaCha20-Poly1305 AEAD in `sofuu-pqc` (RFC 8439 vector), feature-gated `pqc-lan` handshake/sealed-frame globals in `rt/pqc_lan.rs`, `/v1/pqc/hello|handshake|echo` routes in `serve.js`, loopback test green (MITM/replay/tamper rejected). Still open: publishing/pinning the root keys, mobile Swift/Kotlin bridge wiring + device runtime, handshake-latency measurement, and the `PQC4` Android-release attestation (needs the production keystore).

### 2.4 UI / GPU / Emulator Hardening (`PLAN-UI-GPU-EMU-REMAINING-HARDENING-AND-GENERALIZATION.md`)
- **`REM5` remaining physical environments:** Raspberry Pi 5 (Wayland/EGL + Vulkan offscreen) and macOS (`vulkan_offscreen_backdrop` after the `vkCmdEndRenderPass` ordering fix) pass, leaving Windows (WGL/Vulkan + UIA), physical Android ARM64 (TalkBack/IME/release keystore signing), full Apple `xcodebuild`/VoiceOver, X11, windowed Vulkan WSI, physical touchscreen, and Linux AT-SPI screen-reader bus traces unverified.
- **Pi 5 remaining failures:** In `sofuu-emu`, `warm_headless_context_captures_a_frame_under_ten_ms` measures `11.198 ms` median against the `10 ms` software-raster budget (`20/21` — Pi/Cortex-A76 measurement, cannot be re-verified on macOS). The fullscreen `window.strip_fits` failure is fixed in code (2026-12-10): `strip_fits` is now containment semantics (fits inside an oversized fullscreen window) instead of exact equality, with a unit test (`oversized_fullscreen_window_still_fits`); Pi re-verification is still pending hardware access.

### 2.5 UI Golden Baselines (Pre-Existing Drift)
- `make ui-goldens` is **10/20** (every 1x state exact; 2x shifts 8–12 text-AA pixels by at most 2 LSB, MAE `0.000`). This is the documented 2026-12-11 `ttf-parser` fallback rasterizer rewrite, **not** the U0–U5 work: the golden scene is ASCII-only, so the emoji-atlas clamp cannot affect it. The baselines were deliberately not regenerated; regenerating them would hide a visual change in the uncommitted `sofuu-ui` font refactor. See `CHANGELOG.md` (UI catalog entry) for the original receipt. Every other `ui-gates` target passes.

### 2.6 Release Binary Headroom
- Stripped release `./sofuu` measures **`6,276,608 B`** against the updated **`6,291,456 B` (`6.0 MiB`)** cap (**`14,848 B` headroom remaining** after `U0–U5`, `crates/sofuu-alloc`, and the `2026-12-15` reliability/orphan/allocator fixes). The cap was raised from 5.9 MiB on 2026-12-14 for `PLAN-UNIFIED-COORDINATOR-LIFECYCLE-AND-MEMORY-BUDGETS` U0-U5. The Makefile ad-hoc signature uses `codesign --force --sign - --digest-algorithm=sha1` to save ~18 KiB signature padding; `codesign --verify --verbose ./sofuu` reports valid on disk and satisfies its Designated Requirement.
- Attribution for the strict-compile work, measured in an isolated copy with identical linker flags (2026-12-14): `PLAN-STRICT-COMPILER-RELIABILITY-GATE` costs **+16,632 B** (`6,926,720` with vs `6,910,088` without). `sofuu sdk-verify` and `make real-world-gates` add no measurable bytes: the verifier is `scripts/sdk_verify.sh`, the gates are `scripts/bench/real_world_gates.py`, and the CLI verb only resolves and execs the script (Mach-O section padding absorbed it).

---

### 2.7 Whole-System Allocator (A0–A6) — Landed (2026-12-14), verified (2026-12-15)
- `crates/sofuu-alloc` A0–A6 landed after the U0–U5 track closed. Every
  production engine runs on `JS_NewRuntime2` under a metered `QuickJs(id)`
  account; libuv is metered before the first `uv_loop_init`;
  `sofuu_rt_trim_memory` is in the C ABI/header; `AlignedBuffer` recycles
  `>= 16 KiB` pages and the brain flush scratch is a retained arena. The
  shipped binary keeps `std::alloc::System` for `< 16 KiB`; `counting` and
  `small-slab` stay feature-gated (the 20-job retention run measured -352 KiB,
  far under the 20% trigger).
- Receipts: `PLAN-SOFUU-MEMORY-ALLOCATOR-ARCHITECTURE.md` §6–§7 and
  `docs/plans/receipts/allocator-retention-2026-12-14.json` (2026-12-15 fix
  wave: `allocator-retention-2026-12-15.json`); `make size-check`
  6,276,608 B <= 6,291,456 B, `make bc-check` 22/22, strict lifecycle 22/22.
- 2026-12-15 close-out: `make abi-check` 63/63 after acknowledging
  `sofuu_rt_trim_memory` in `scripts/abi_symbols.txt`; full `rt::` module
  484/484; `make -k ui-gates` green except the pre-existing goldens;
  `make sdk-verify` 6/0; headless `c_embed`/`c_embed_vec`/`c_host_tool` pass
  and `c_soak` survives 12 runtimes (endpoint samples blocked by config).
- Deferred: native `.qtsq` worker codec / demand-paged segment reader,
  `sofuu-gpu` explicit arena (Metal owns the caller's buffer; GL arm not
  buildable here), A3 events/telemetry adoption, Linux/mobile execution.
- `make clippy-ratchet` is red at 625 vs the 615 `sofuu-core:lib` baseline.
  The delta is inherited from the pre-existing uncommitted tree (baseline
  committed 2026-11-08); the three warnings the allocator track introduced
  were fixed, and the baseline was not raised.
- **2026-12-15 Custom Allocator Fixes & Remaining Gaps (see [`docs/plans/PLAN-FIX-AND-COMPLETE-CUSTOM-ALLOCATOR.md`](docs/plans/PLAN-FIX-AND-COMPLETE-CUSTOM-ALLOCATOR.md)):**
  - **Landed (`CA1–CA4` on macOS, `sofuu-alloc` 57/57, 64/64 with `counting,small-slab`, clippy clean):** Darwin/iOS `MADV_FREE_REUSABLE` cfg (`os_vm.rs`); `SlabPool::free_raw` lock-first validation + slab-range check + slot magic clear (`concurrent_alloc_free_and_purge_is_safe`, double-free/foreign tests); `UV_ALLOC_INIT: std::sync::Once` (`sofuu-ffi/src/uv.rs`); vendored libuv `uv_replace_allocator` `UV_EBUSY` latch (`deps/libuv/src/uv-common.c`, rebuilt `libuv.a`); `cheap::free`/`realloc` alignment/magic/cap/slot validation; 16-byte compact header + `slots.rs` table (`cheap.rs`, `header_is_sixteen_bytes`) + 4 KiB per-thread batched quota slack (`account.rs`); `FLUSH_ARENA` on `SofuuArena::new_shared`; `PromiseHandle` static `SlabPool` production adopter (`rt/promise.rs`); `sofuu-emu` pooled `PixelBuf`/PNG `PoolWriter` + retained job arena (annotation placement) reset per job; `sofuu-ui` fallback `edt_1d`/`edt_2d` retained arena scratch + `DrawList::trim_transient_capacity` spike release; Kaze C VM arena hard cap (initial block includes fixed footprint, growth clamped, fails closed with `E_KAZE_MEMORY`; test `runaway_arena_growth_fails_closed_with_e_kaze_memory`); HNSW visited bitset in retained `Brain(0)` arena with heap fallback; MCP `LineBuf` `PageBuf` >= 16 KiB with idle shrink; GL offscreen staging arena + `PixelBuf` (Metal zero-copy untouched). `allocator_retention.py` **3/3 PASS** (receipt `docs/plans/receipts/allocator-retention-2026-12-15.json`).
  - **Remaining (`CA3`/`CA5` blocked):** read-only `.qtsq` `MappedSegment` (blocked on QTSQ codec section slice API; no QTSQ checkout here, `has_qtsq=false`); ASan/TSan runs; iOS/Linux/Android/Windows VM/decommit execution; nested `cd sofuu-ui && cargo test --lib` blocked by corrupt local `finito-0.1.0` cargo-registry checksum; pre-existing `ui-goldens` 10/20 drift; partial CA4 limits (UI persistent `Vec`s, emu broader transient vectors, Kaze C arena rather than Rust `SofuuArena`, HNSW non-visited scratch, MCP write framing, GL not executed on macOS). `sofuu-ffi` has 0 `unused_unsafe`; non-frozen warnings 0 (29 frozen/vendored remain).

## 3. Plan Status

**Landed (`2026-12-14`, updated `2026-12-15`):**
1. `docs/plans/PLAN-STRICT-COMPILER-RELIABILITY-GATE.md` — `C1`–`C6` shipped: strict-by-default `sofuu compile`, the closed-world policy gate (reusing `sofuu lint` / `rt::policy::evaluate`), deep brain scrub, embedded `CompileManifest` (v2, v1 still readable), `sofuu inspect-binary`, and `SOFUU_AOT_VERIFY=1` boot probe. On `2026-12-15`, fixed Kaze capability-alias async routing (`tools`/`agent`/`model`/`llm`) and updated `a_compiled_agent_reaches_the_async_bridge_for_ai_and_tool` (`40/40` passing with `--test-threads=1`; parallel run still hits shared Kaze VM arena contention). Still open: Kaze `.kaze` `needs:` implicit policy + 12-factor compile-time signature checks, and RSS/native-module checks in C6.
2. **Landed (`2026-12-14`, updated `2026-12-15`; `S3` open)** — `docs/plans/PLAN-SDK-AND-BINARY-CONTRACT-RELIABILITY.md` — `S1` (boot + transactional `embed_config` rollback fix on refused policy/heap + `S1.2` `audit_source` pre-flight on `sofuu_rt_eval` / `sofuu_rt_eval_nb`), `S2` (`SofuuBridge.swift` `SofuuActor` + `Config.strictContract` + `sofuu_rt_new_ex`, `swiftc -typecheck` OK; `SofuuBridge.kt` `AutoCloseable` + `StrictConfig` + `SofuuSingleThreadExecutor` + `jni_bridge.c` `nativeRtNewEx` & envelope preservation, `scripts/mobile/sdk_jvm_check.sh` 51/51), `S4` (`diag.leakReport`, `SOFUU_ERR_THREAD = -11`, `"chaos"` / `SOFUU_SDK_CHAOS`), and `S5.1` (`sofuu sdk-verify` / `scripts/sdk_verify.sh`: 6 passed, 0 failed, 3 opt-in skips). Still open: `S3` (`"executionMode":"isolated"` Coordinator transport; parent-death subprocess containment landed via `rt/orphan_guard.rs`).
3. **Partially landed (`2026-12-14`, updated `2026-12-15`)** — `docs/plans/PLAN-REAL-WORLD-RELIABILITY-AND-BENCHMARK-GATES.md` — RV1 + `R1`/`R3.3`/`R5` gates shipped in `scripts/bench/real_world_gates.py` (`make real-world-gates`, `scripts/test-area.sh real-world`). **Green (`3 passed · 0 failed · 1 skipped`):** `serve_concurrency`, `footprint_slope`, and **`orphan_sweep`** (fixed `2026-12-15` via `rt/orphan_guard.rs`: 1 child reaped in `1 ms` on `SIGKILL`). `sse_disconnect` SKIPs because `/v1/chat/completions` streaming requires `domains/infer/` (frozen). Remaining: `RV2` fault-injection switch (`SOFUU_FAULT_INJECT`) and `R1/W1` full agent + MCP workflow.

Other existing open roadmap/division backlog items in `sofuu-map.md`:
- **D02:** Zero-copy mmap QTSQ validation for multi-process concurrency.
- **D05:** Incremental Kaze AST caching; Kaze capability-safety release compatibility (`K0`/`K1`).
- **D08:** Interactive step debugging hooks (`--inspect-brk`) for Kaze VM execution.
- **D09:** Physical Android device SDK/camera verification and automated Gradle CI verification.

---

## 4. Frozen Until Resumed

- **Custom Local Inference Engine (`D06`, `crates/sofuu-core/src/domains/infer/`, `infer-tests`):** Frozen on **2026-12-06** per maintainer directive. Excluded from default build/test cycles (`SOFUU_RUN_FROZEN_INFER=1` required for manual verification).
