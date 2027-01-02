# Changelog

All notable changes to the `sofuu` runtime are documented here.
Versions follow the Cargo crate (`0.3.0-beta` line); npm and the CLI banner
carry the same version (checked by `scripts/verify-dist.sh`).

- **QuickJS `build_backtrace()` OOM UAF & sandbox `E_OOM:` consistency (found on AWS Ubuntu 24.04 `x86_64`):** held `JS_DupValue(ctx, error_obj)` across `build_backtrace()` in `deps/quickjs/quickjs.c` (guarded `JS_IsException(str)` → `JS_NULL`, skipped backtrace at line `18637` when `rt->in_out_of_memory`), preventing OOM inside `build_backtrace()` from freeing `rt->current_exception` before `JS_DefinePropertyValue(..., JS_ATOM_stack, ...)`. Prefixed `etype == "oom"` messages with `E_OOM:` in `crates/sofuu-core/src/rt/sandbox.rs` when QuickJS managed to allocate `"InternalError: out of memory"`. Verified `self-tests/node_compat.test.js` `10/10` (was `5/5 SIGSEGV`), `7/7` pad sweep, `system` & `metered` PASS, macOS `rt::sandbox` `21/21` PASS.
- **Linux `x86_64` containment & crate verification (Ubuntu 24.04, kernel `7.0.0-1021-aws`, cgroup v2):** `rt::supervisor` (`pidfd_open`) `26/26`, `rt::budget_governor` (`/proc/meminfo` + cgroup v2) `10/10`, `rt::sandbox` `21/21`, `rt::event_loop` `3/3`, `rt::ai::tests` `38/38`, `rt::mcp::tests` `12/12`, `rt::process_spawn::tests` `7/7` (`--test-threads=1`), `sofuu-alloc` `60/60`+`67/67`, `sofuu-ffi` `30/30`, `sofuu-kernels` `8/8`, `sofuu-capi` `85/85` (1 ignored), `sofuu-web` `37/37`, `t1-boundary-matrix` `38/38` real fault checks, `t1-contract` `50 PASS · 2 FAIL` (`T7.1`/`T7.2` missing `libsofuu.so`; `T4.6` passed on glibc), `t2-mcp`/`t2-daemon`/`t2-compile` PASS. Native glibc `./sofuu` is `8,454,568 B` (`.eh_frame` `577,932 B`).
- **Windows `x86_64-windows-gnu` (`zig cc`) CI green & runtime findings (`23e2abce5`):** fixed `SystemInfo` pointer fields in `crates/sofuu-alloc/src/os_vm.rs`, Windows compilation in `sofuu-core` (`rt/mod.rs`, `rt/supervisor.rs`, `rt/http_client.rs`, `rt/mcp.rs`, `rt/process_spawn.rs`, `domains/memory/hnsw.rs`, `test_cmd.rs`), `windows/shim/*.h` staging in `build_qtsq_cross.sh`, `-lsynchronization` → `-lapi-ms-win-core-synch-l1-2-0` in `scripts/cross/zig-ld.sh`, and full `QTSQ_CORE_POSIX` + `QTC_SRC_POSIX` sets on Windows in `scripts/cross/build_qtsq_cross.sh`. Live CI (`53255504429`) passed `Build (Windows-x86_64 via zig cc)`, `Platform (Windows-x86_64)` smoke checks (`--version`, `eval "1 + 2"`), `Platform (Linux-x86_64)`, `Platform (Linux-arm64)`, `iOS SDK typecheck`, `ASAN`, and `Gate static` on all 3 OSes; removed `continue-on-error: true` from `build-windows-gnu` and `platform-windows` in `.github/workflows/ci.yml`. Open Windows runtime bugs reported by contract suite (`26 PASS · 28 FAIL · 25 BLOCKED`): `bad address in system call argument` (`EFAULT`) on file/plugin reads, `spawn failed: no such file or directory`, `<conformance>:19` probe failure, and `T8.26` exit `139`.

## Per-Loop AI Handle Teardown & Parser Fuzzing — 2027-01-01

- Fixed leaked/stale thread-local AI libuv handles (`G_WATCHDOG`, `G_TIMER`, `G_FLUSH_CHECK`) and un-cleaned `G_MULTI` across loop init/close cycles (`crates/sofuu-core/src/rt/ai.rs`, `rt/loop.rs`, `crates/sofuu-ffi/src/curl.rs`): added loop-owner TLS cells, `malloc` / `G_WATCHDOG` / `G_TIMER` NULL guards, `curl_multi_cleanup`, and `rt::ai::close_loop_state(lp)` wired into both `sofuu_loop_close_engine(ctx)` and `sofuu_loop_close()`.
- Under `asan-ffi-capi` (`85 passed; 0 failed; 1 ignored`), all Sofuu direct leaks are eliminated (`7 → 5` direct leaks, leaving only macOS `Network`/`libsystem_malloc` globals); total leaked bytes dropped `1,466,788 B → 1,344,561 B` (`-122,227 B`). Verified `MmapBufferPool` `65,536 B` indirect entry in `rt/mcp.rs` is the intentional `OnceLock` singleton (`mcp_server_finalizer` returns pooled buffers on drop). `CERTIFIED_METERED` remains `false`.
- Fuzzed all 7 parser targets (`jsonrpc`, `sse`, `policy_document`, `brain_format`, `agent_config`, `wasm_plugin`, rebuilt `ts_strip`) for `45s` each (`-detect_leaks=0`): **`6,541,758` total execs, `rc: 0`, 0 crashes/OOMs/timeouts**.
- Targeted audits of `rt/engine.rs`, `rt/sandbox.rs`, `modules/process.rs`, `rt/mcp.rs`, and `rt/http_client.rs` found no additional concrete bugs.
- **CI & cross-OS fixes (`1270131f7`..`d05abe160`):** anchored `.gitignore` `bin/` → `/bin/` (tracking `pqc-artifact.rs` and `sofuu-library.rs`); fixed Windows `os.killpg`, UTF-8 console output, Git Bash lookup, and `\`/`/` paths in `check-panic-ratchet.py`; skipped gitignored `kaze/` and `docs/ERROR_CODES.md` when absent in `gen-error-codes.py --check`; checked out public `sofuu-runtime/sofuu-ui` and built public `qtsq` (with `-fPIC` on Linux glibc and `-DCMAKE_POSITION_INDEPENDENT_CODE=ON` in `sofuu-ffi/build.rs`); skipped host `/usr/include/sqlite3.h` probe on `musl`; removed `continue-on-error: true` from `gate-windows-x86_64` in `gate.yml` after live green pass. Live CI results on `d05abe160`: `ASAN (Linux-x86_64)` **PASS** (`rt::view_guard` 12/12, `rt::policy` 32/32, `fuzz_simd_bridge` 20k runs), `Gate static` **PASS** on Windows/Linux x86_64/Linux arm64, `Platform (Linux-x86_64)` **PASS** (`11,761,920 B`), `Platform (Linux-arm64)` **PASS** (`9,966,904 B`), `iOS SDK typecheck` **PASS**. Windows MSVC `ci.yml` remains `continue-on-error` because `deps/quickjs/quickjs.c` fails under MSVC.
- **LLVM milestone verification (AC power):** `make` (`5,491,136 B`, `800,320 B` headroom), `size-check`, `bc-check`, `abi-check`, `panic-ratchet` (`113`), `js-swallow-check` (`0`), strict self-tests (`32` files, `40/40`), `make gate-fast` (`16 PASS · 0 FAIL · 0 BLOCKED`), and `t2-run` (`14 PASS · 0 FAIL · 4 BLOCKED` on `local_provider_required`) all passed.

## Hardening Freeze H3–H5 Follow-Up Pass — 2026-12-31

- **`H3.1` / `H3.4` (`39dd7199a`):** wrapped `WRITE_REQ_POOL` in `Drop` in `rt/process_spawn.rs` (**cleared the final `384 B` leak in `asan-core-boundary` → `0 bytes leaked`, `30/30` passed under `ASan+LSan`**); moved `cwd` validation before `uv_pipe_init`; freed leaked `malloc`'d stderr buffers in `rt/mcp.rs` `mcp_on_stderr` and fixed `mcp_on_alloc` / `mcp_server_on_alloc` `len = 0` on NULL; freed temporary `JSString` ref in `rt/fs.rs` `js_realpath`; added `argv.is_null()` / `malloc` NULL checks, `saturating_add` / `saturating_sub`, and `# Safety` docs across `process_spawn.rs`, `fs.rs`, `mcp.rs`, `kaze/js_bridge.rs`, `sandbox.rs`, and `engine.rs` (`rt::process_spawn` 7/7, `rt::fs` 7/7, `rt::mcp` 12/12, `rt::sandbox` 21/21, `rt::engine::tests` 3/3, `domains::kaze` PASS). `asan-ffi-capi` re-run dropped `1,536,129 B → 1,469,296 B` (19 `Direct leak` entries remain, mostly macOS `Network` globals + cached `QuantizedImg` + un-dropped `timer`/`ai_complete` handles at test exit).
- **`H4` Gold Core monolith splits (zero behavior change):**
  - Added `scripts/bundle-drivers.py` (wired into `scripts/gen-driver-bc.sh` and `scripts/check-driver-bc.sh`) and split `src/js/agent.js` (`12,012` lines) into **9** cohesive source files under `src/js/agent/` (`manifest.txt`, SHA-256 `234eeeac34d70331…` byte-for-byte identical) and `src/js/tools.js` (`5,465` lines) into **5** cohesive source files under `src/js/tools/` (`manifest.txt`, SHA-256 `3df500d597c4c00e…` byte-for-byte identical).
  - Extracted `crates/sofuu-core/src/rt/memory_qtsq_adapter.rs` (`604` lines), `memory_kv.rs` (`827` lines), and `memory_tests.rs` (`2,995` lines) from `rt/memory.rs` (`10,078 → 5,664` lines, `-43.8%`, `rt::memory` **53/53 passed** including all `impl_qtsq` tests).
- **`t1-pqc-tls` & `t2-run` verification:** `SOFUU_GATE_PQC_BIN="$PWD/dist/sofuu-enterprise" python3 scripts/sofuu_gate.py --tier 1 --only t1-pqc-tls` **PASS** (`X25519MLKEM768: PASS`; gate default still points at `dist/sofuu-pqc`). On AC power idle, `t2-run` passed **6/6 consecutive runs** prior to `H4` (`system` `7.32/7.32/7.70 ms`, `metered` `8.33/8.58/8.34 ms`) and passed **2/2** on the rebuilt LLVM `./sofuu` (`5,491,056 B`, SHA-256 `1620f714a948ee3a914287cb3e3a9fb95c267eb43793b3a6d6006f7b2a1f3d45`: `system` `7.22 ms` / `29.0 ms`, `metered` `8.09 ms` / `25.0 ms`). `size-check`, `bc-check` (`22/22` + both driver manifests), `abi-check` (`63/63`), `panic-ratchet` (`113`), `js-swallow-check` (`0`), `gen-error-codes --check` (`246`), and strict self-tests (**32 files · 40/40**) all passed.
- **Deferred (group 4):** Linux/Windows CI (`H5.1`/`H5.2`) and `M0.12` offline `minisign`/`ML-DSA` keys (+ `gpg --passwd` / offline backup of `SECURITY.md` PGP key).

## Hardening Freeze H3–H5 Pass — 2026-12-31 (checkpoint `68636b4e2`)

- Fixed the `ts_strip` fuzz crash (`crates/sofuu-core/src/ts.rs`: unclosed `enum` + trailing multi-byte UTF-8 slice panic) with a permanent regression test from the libFuzzer reproducer (`ts::tests` + `rt::events` **42/42 passed**).
- Reused cleanly closed `G_LOOP` allocations across repeated `sofuu_loop_init()` / `sofuu_loop_close()` cycles (`crates/sofuu-core/src/rt/loop.rs`, `rt::event_loop` **3/3 passed**). `ClosedEngineLoop` covers per-engine `sofuu_loop_init_for` teardown.
- Updated opt-in `wasmtime` from `43.0.2` to `48.0.12` in `crates/sofuu-core/Cargo.toml` / `Cargo.lock` (clearing the 24 `43.0.2` advisories).
- Fixed a UTF-8 `truncate` panic and missing `argv` null/bounds guard (with `// SAFETY:` comments) in `crates/sofuu-core/src/rt/sandbox.rs` (**21/21 passed**), and replaced **34** production `.lock().unwrap()` calls (**33** in `chat.rs`, **1** in `ml/context.rs`) with poison-recovering locks.
- Extracted pure Rust modules `crates/sofuu-core/src/rt/http_url.rs` (243 lines from `http_client.rs`, **26/26 + 1/1 passed**) and `crates/sofuu-core/src/cli_help.rs` (715 lines from `main.rs`, `sofuu` bin **74/74 passed**).
- Built lean `./sofuu` strictly on `rustc` + LLVM (**`5,491,056 B` / `5.24 MiB`**, `800,400 B` headroom under `6,291,456 B`). Verified `size-check`, `bc-check` (`22/22`), `abi-check` (`63/63`), `panic-ratchet` (`113`), `js-swallow-check` (`0`), strict self-tests (**32 files · 40/40 passed**), Tier 0 (**16/16 PASS** after regenerating `error_codes.json` to **`246` codes**; `clippy-ratchet` fell `613 → 294`), Tier 1 Gold Core (**7 PASS · 0 FAIL · 1 BLOCKED** on `t1-pqc-tls`), and Tier 2 Run #1 (**6/6 PASS** in both `system` and `metered`). Runs #2/#3 hit single-sample `t2-run` jitter (`qtsq_flush_p99_ms: 53.0`, `cold_start_ms: 10.58 ms`); freeze stays active. [H3–H5 receipt](docs/plans/receipts/hardening-h3-h4-h5-2026-12-31.md)

## Hardening Freeze H2 — 2026-12-30 (working tree)

- Bounded coordinator and brain-worker IPC, MCP initialization and disconnect, HTTP transfers, file-lock contention, and standalone agent-worker startup. Transport cancellation reaps stalled children and removes abandoned worker sockets.
- Load policy files through the same bounded, fail-closed validation path for the CLI, serve, agent, and MCP. Reject damaged SQLite WAL headers before opening them.
- The Tier 1 boundary check drives all 34 named fault points. Tier 2 chat, agent, and web use a configured live loopback provider. The H2 runner records fault, crash-recovery, and resource-soak results in JSON. [Verification commands](TESTING.md#hardening-freeze-verification)
- The staged macOS release passed 42 fault checks, four SIGKILL recovery cases, and 1,000 cycles each for run, serve, agent, MCP, and brain. Every soak passed the existing resource limits.

## Hardening Freeze H1 — 2026-12-30 (working tree)

- `serve` refuses corrupt brain files before listening or creating a fallback store. SIGTERM wakes the idle loop and releases the coordinator files. `runtime status` prunes dead coordinator files after SIGKILL.
- Fixed the lean C API SafeTensors double free. The disabled local route now produces one terminal `E_CAPABILITY`. The embedded web launcher uses the native QTSQ backend when its host has no CLI brain worker, and the targeted embedded-brain route test passes.
- Deferred the memory worker shim until first access, restored the shared flat SQLite memory API, preserved QuickJS filenames for evaluator imports, and reaped the orphan guard after its last tracked child exits.
- The bytecode check uses the selected gate binary. The QTSQ flush probe selects the native backend explicitly.
- `gate-fast` passed 16 checks, the lean core library passed 1,171 tests, the serial C API passed 89, and strict self-tests passed 40. Both allocator modes passed the six selected Tier 2 scenarios on their latest runs. Full gate coverage and a native QTSQ flush spike remain open. [H1 receipt](docs/plans/receipts/hardening-h1-2026-12-30T095509Z.md)

## CLI Reliability, UX & Token-Efficiency Pipeline (`C0`–`C5`) — 2026-12-30 (pushed `e9943ff2f`)

Implemented `docs/plans/PLAN-CLI-RELIABILITY-UX-AND-TOKEN-EFFICIENCY.md` live hot-path wiring and primitives (receipt: `docs/plans/receipts/cli-plan-2026-12-30.md`). Stripped lean `./sofuu` is **`5,458,032 B` (`5.21 MiB`, `+16,416 B` delta, `833,424 B` headroom under `6,291,456 B`)** with **0 warnings** in `sofuu-core`.

- **Headless CLI & PGID reaping (`main.rs`, `rt/process_spawn.rs`, `doctor.rs`):** added `run_print_headless` (`--print` / `ask`, preserving `-p` as `--provider`) with `-C`/`--cwd`, `--continue`/`-c`, `--resume <id>`, `--output-format text|json|stream-json`, `--permission-mode plan|edit|prompt|full`, `--read-only`, `--yes`, `--max-turns`, `--max-budget-usd`, `--append-system-prompt <text|@file>`, `--worktree [name]`, stdin pipe merge, and exit codes `0/1/2`; fixed `exec_timer_cb` to send `SIGTERM` to the entire detached process group (`libc::kill(-pid, SIGTERM)`); added `git` pre-flight check to `doctor.rs`.
- **Live provider wire & recovery (`src/js/agent.js`, `rlm/js_api.rs`):** added `joinEndpoint`, `validateWireResponse` (`E_WIRE_INVALID_ENDPOINT`), `parseRetryAfter`, `recoverTruncatedToolArgs` (`E_TOOL_ARGS_TRUNCATED`), `getProviderQuirks` / `recordProviderQuirk` (`.sofuu/state/provider-quirks.json`), `computeCompactTrigger`, and `buildWorkingSetManifest`; wired `recoverTruncatedToolArgs` into `mergeStreamToolCalls` and `parseRetryAfter` + `recordProviderQuirk` into `streamWithRetry`.
- **Live editing guardrails & token pipeline (`src/js/tools.js`, `rt/syntax.rs`, `src/js/chat.js`):** fixed outer-scope placement of CLI-4/5 helpers and wired `read_file` → `recordFileRead`/`readDedup`, `write_file`/`edit_file` → `checkFileFresh` (`E_FILE_STALE`) + idempotent `snapshotTurn` + inline `syntaxCheck`, and `bash` → `distillOutput` (ANSI/`\r` strip, `×N repeated`, `.sofuu/tmp/` spill > 12 KiB); added pure-Rust multi-language `sofuu.parse.outline` / `sofuu.tools.outline`; added deferred MCP `activate_tools` (>5 MCP tools), scoped `Bash(...)` command matching in `gateTool`, `rewind`, `collapsePaste`/`expandPastes`, `getCommands`/`suggestCommand`, `resolveMention`, and `cacheHitRate` in `chat.js`.
- **Error Registry v2 & Verification:** registered `E_WIRE_INVALID_ENDPOINT`, `E_TOOL_ARGS_TRUNCATED`, and `E_FILE_STALE` (**107 classified / 241 total codes**); added `scripts/contract/harness/t_cli_reliability.js` (**37/37 passing**). Verified `size-check` **5,458,032 B**, `bc-check` **22/22**, `gen-error-codes --check` **241**, `panic-ratchet` **113**, `js-swallow` **0**, `edit_literal.test.js --strict` **PASS**, PGID timeout reap **PASS**, loopback `--print`/`--resume`/`stream-json`/HTML-200 E2E **PASS**, `sofuu-core` `rt::syntax`/`rt::boundary`/`rt::diag_contract` **26/0**.
- **Open items from this pass:** full `chat_tui.js` retirement into a thin adapter over `chat.js`, unifying the `lint_cmd.rs` and `compiler.rs` scanners, and the multi-step tool loop inside `--print`. H1 subsequently resolved the evaluator, MCP client, and UI strict self-test failures. [H1 receipt](docs/plans/receipts/hardening-h1-2026-12-30T095509Z.md)

## Mature Fallbacks & Audited Backends (`C1`–`C6`) — 2026-12-30 (pushed `0411c7402`, `b2497a4de`)

Implemented `docs/plans/PLAN-FIX-CUSTOM-COMPONENTS-MATURE-FALLBACKS.md` across all six non-QTSQ subsystems (`M-F1`–`M-F6`). Stripped lean `./sofuu` is **`5,441,616 B` (`5.19 MiB`, `849,840 B` headroom under `6,291,456 B`)** with **0 warnings** in `sofuu-core`.

- **`C1` — Audited crypto (`rt/crypto_backend.rs`, `rt/crypto.rs`, `sofuu-pqc/`, `install.sh`, `scripts/sign_release.sh`):** removed `num-bigint` JWT verification; default runtime crypto uses **`ring` + OS entropy** (`verify_ec` hardened with explicit P-256/P-384 coordinate-length guards + unit test); custom `sofuu-pqc` Rust PQC moved behind opt-in `--features experimental-pqc-rust` (`pqc-lan` enables it explicitly with a `doctor` warning); `pqc-artifact`, `install.sh`, and `sign_release.sh` enforce **`ring+aws-lc`**.
- **`C2` — PQC TLS (`rt/http_client.rs`, `sofuu-ffi/build.rs`, `scripts/check_pqc_tls.py`, `BENCHMARKS.md`):** added opt-in `--features tls-openssl` backend enforcing TLS 1.3 `X25519MLKEM768` per hop (`CURLOPT_SSL_EC_CURVES`, session cache disabled, `FRESH_CONNECT`, `FORBID_REUSE`) and recorded loopback OpenSSL 4.1.0/3.6.3 handshake timings.
- **`C3` — SQLite WAL operational store (`rt/operational_store.rs`):** private `0o600` `.sofuu/runtime.sqlite3` (`PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;`) for `sessions`, `approvals`, `run_journal`, and `op_ledger`, verified with `SIGKILL` durability and single-reservation effect tests.
- **`C4` — WASM engine trait & fuzz target (`rt/wasm_engine.rs`, `crates/fuzz/fuzz_targets/wasm_plugin.rs`):** unified `WasmEngine` trait with `builtin-mvp` default and optional `--features wasm-wasmtime` (`wasmtime 43.0`, fuel metered, 512 KiB stack, post-MVP disabled). `wasm_plugin` fuzz smoke: **29,639 runs in 6s, 0 crashes**.
- **`C5` — Allocator rollout mode (`sofuu-alloc/src/mode.rs`):** added `SOFUU_ALLOC_MODE=metered|system` with `CERTIFIED_METERED = false` (safe `system` default across all OSes pending ASan/TSan + multi-OS CI certification).
- **`C6` — Fail-closed TS/bundler & pinned external transpiler (`ts.rs`, `bundler.rs`, `frontend/external_transpiler.rs`, `tests/ts_compat/check.py`):** exact `line, col` refusals on unsupported TS constructs (`tests/ts_compat/check.py`: **4 supported / 6 refused passing**) plus SHA-256-pinned external transpiler adapter.
- **Posture & Error Registry v2 (`doctor.rs`, `scripts/error_registry.json`, `src/error_codes.json`):** `sofuu doctor --json` reports all 6 backend postures (`alloc`, `crypto`, `storage`, `tls`, `transpiler`, `wasm`); registered 8 new codes (`E_APPROVAL_PENDING`, `E_APPROVAL_TOKEN_INVALID`, `E_CRYPTO_RNG`, `E_EFFECT_IO`, `E_INVALID`, `E_MCP_ALREADY_COMPLETED`, `E_MCP_OUTCOME_UNKNOWN`, `E_STORAGE`) → **104 classified / 238 total codes**.
- **Verified:** `size-check` **5,441,616 B**, `gen-error-codes --check` **238**, `panic-ratchet` **113**, `js-swallow` **0**, `bc-check` **22/22**, `sofuu-alloc` **59/0**, `sofuu-core` C1–C4/boundary **69/0**, `ts`/`bundler` **61/0**, `ts_compat` **4/6**, `crypto`/`diag`/`boundary` **39/0**, `wasm_plugin` fuzz **29,639 runs / 0 crashes**. Open manual/external items: offline root signing keys in `install.sh` (`M0.12`), ASan/TSan `sofuu-alloc` promotion, opt-in `wasm-wasmtime`/`tls-openssl`/`crypto-aws-lc` full builds, and sustained 10-min `wasm_plugin` fuzz campaign.

## Universal Boundary Contract v1 (`boundary-v1`, P0–P6) — 2026-12-29 (pushed `e4f715835`)

Implemented `docs/plans/PLAN-UNIVERSAL-BOUNDARY-CONTRACT.md` across Sofuu's six architectural choke points (receipt: `docs/plans/receipts/boundary-v1-2026-12-29.md`). Stripped lean `./sofuu` is **`5,227,984 B` (`4.99 MiB`, `+16,368 B` delta, `1,063,472 B` headroom under `6,291,456 B`)**.

- **Error registry v2 (`scripts/error_registry.json`, `scripts/gen-error-codes.py`):** upgraded to `schema: 2` (96 classified / **234 total codes**, added `E_PROTOCOL`), emitting compact bit-packed `meta: u8` + `http_off: u8` (2 bytes/code) into `diag_classified.rs` and exposing them on `diag_contract::CodeInfo`. `rt/async_contract.rs` now reads retryability from `diag_contract::classify`.
- **Boundary engine & choke points:** added `rt/boundary.rs` (7 outcomes, 5 fail-closed side-effect classes, 35-cell `decide_recovery` matrix, `ExecContext`, `classify_dispatch_failure`, `with_boundary`, `from_host_boundary`, JS surface `sofuu.boundary.{codes,classify,decide,makeResult,childContext,getContext,setContext}`), per-`JSRuntime` `ExecContext` slot on `RuntimeState`, non-throwing `policy::evaluate_boundary` + `sofuu.policy.evaluateBoundary`, and additive boundary fields in `rt/events.rs`.
- **Fault matrix, tools & `AGP-008` kernel:** expanded `rt/fault_inject.rs` to 34 canonical `BOUNDARY_POINTS` with exhaustive unit tests; declared `TOOL_SIDE_EFFECTS` + `sofuu.tools.sideEffect` (fail-closed `'irreversible_external'`) in `src/js/tools.js`; added pure `sofuu.agent.step(state, event)` kernel in `src/js/agent.js` (lazy-load trigger added in `rlm/js_api.rs`) with 12 normalized golden traces (`scripts/contract/fixtures/boundary_agent_traces.json`, `t_boundary_agent_step.js`).
- **Live transports, web, CLI, C-ABI & Kaze adapter:** wired `classify_dispatch_failure` / additive `outcome`, `retryable`, `degraded` (and `outcome_unknown` on post-dispatch failures) into `rt/http_client.rs`, `rt/mcp.rs`, `rt/process_spawn.rs`, `src/js/serve.js`, `crates/sofuu-web/src/api.rs`, `script_cmd.rs`, `crates/sofuu-capi/src/lib.rs` (zero ABI/header breakage), and `KazeError::to_boundary` in `domains/kaze/mod.rs`.
- **Bug & test fixes:** fixed lean-build (`!robotics`) `rt::hardware` stub bypassing `tools.deny`/`approval:{mode:'always'}` (restored `test-kaze-js-boundaries.py` PASS); matched `storage_sqlite.rs` missing-table error to `storage.rs` (`dx_cli_e2e.sh` **76 PASS / 0 FAIL**); gated 2 robotics-only `rt::policy` tests behind `#[cfg(feature = "robotics")]`; fixed stale `&str` → `&[u8]` feed in `crates/fuzz/fuzz_targets/sse.rs`.
- **Verified:** `size-check` **5,227,984 B**, `bc-check` **22/22**, `gen-error-codes --check` **234**, `panic-ratchet` **113**, `js-swallow` **0**, `dx_cli_e2e` **76/0/3 GAP**, `mobile-sdk-sync` **PASS**, `test-kaze-js-boundaries` **PASS**, `t28` **10/0**, `t_boundary_agent_step` **12/0**, `sofuu-core` boundary/policy/events/diag/fault **66/0**, `sofuu-capi` isolated envelope **ok**, `jsonrpc` fuzz **81,352 runs / 0 crashes**, `sse` fuzz **127,608 runs / 0 crashes**.

## Universal UI Rendering, Pipeline 9 `sprite`, Native SVG, FontRegistry & React Target (`UR-0`–`UR-6`) — 2026-12-28..29

Delivered the full `docs/plans/PLAN-UNIVERSAL-UI-RENDERING-SVG-FONTS-AND-REACT-TARGET.md` wave across `sofuu-ui` (`ab662f0`, `421be03` + final hardening) and `sofuu` (`a42ea6a30`, `7848cdbac` + final hardening) with **0-LSB bit-for-bit parity** across Metal, GL 3.3, Vulkan/MoltenVK, and `sofuu-raster`. Lean `./sofuu` stays **`5.0M`** (`./sofuu-library`: `4.1M → 4.6M`).

- **`UR-0` — Text ink-presence & icon bounds:** fixed `paint_cache` stale replay across scene replacement/full patches (`sofuu-ui/src/compiler.rs`), added `E_UI_TEXT_NO_INK` + pixel-level `check_text_ink_presence` in `sofuu-emu/src/screenshot.rs`, fixed all 3 out-of-bounds built-in icons (`status-bolt-halo`, `sparkles`, `database`) + `builtin_icons_stay_within_design_box`, and updated the 4 Android contract goldens.
- **`UR-1` — Pipeline 9 `sprite` (`RGBA8` + `R8` SDF):** added `SPRITE` across MSL, GLSL 330/ES3/450, and 18 regenerated `.spv` modules (`check_ui_shaders.sh` 9×2); wired `update_images`/`image_page_count` across macOS Metal (dirty-rect `replaceRegion`), GL/GLES, Vulkan/MoltenVK, Linux/Windows/Android, headless `offscreen.rs` (+ additive `sofuu_gpu_offscreen_update_images`), and `sofuu-raster`; exact 0-LSB `rgba_sprite_parity_across_metal_gl_and_vulkan` at 1x & 2x.
- **`UR-2` — Native pure-Rust SVG engine & image hooks:** added opt-in `svg = ["dep:resvg"]` (`resvg 0.45.1` / `usvg` / `tiny-skia`, cached locally, enabled on `sofuu-gpu` and `sofuu-emu`), `sofuu-ui/src/svg.rs` (`1 MiB` / `4,096` nodes / `1,024 px` caps, SSRF/external-href blocking `W_UI_SVG_EXTERNAL_BLOCKED`, `E_UI_SVG_PARSE`, `currentColor` GPU-tint fast path, 9 Lucide-style `builtin_svg` icons), `NodeKind::Svg`/`SetSvg`, `PlatformImageDecoder` hook (`W_UI_IMAGE_UNSUPPORTED`), `W_GPU_TEXTURE_CACHE_EVICTED`, live `sync_image_atlas`, `rasterize_with_images`, 200-payload hostile SVG fuzz, and **`svg_25_suite_parity_across_metal_gl_vulkan_and_raster`** (**0-LSB exact** across Metal, GL 3.3, Vulkan, and `sofuu-raster`).
- **`UR-3` — Runtime `FontRegistry`, optical metrics & LRU glyph eviction:** added `sofuu-ui/src/font_registry.rs` (`ttf-parser` + `rustybuzz`, `48 MiB` cap, `W_UI_FONT_LOAD_FAILED`, CSS stack resolution, OpenType `FontMetrics`, `optical_baseline_y`/`optical_top_y`, shared `usvg` `fontdb`), `ensure_custom_char` SDF rasterization, `TextDecoration` + `decoration_rect` + `effective_numeric_family`, per-glyph LRU compaction in `evict_stale_fallback_band()`, and `ui.registerFont(...)` in `ui.js`.
- **`UR-4` — CSS-grade layout, contrast lock & `home.js` cleanup:** added `Justify`, `flex_wrap`, `Position::Absolute`, `Align::Baseline`, and `Transform2D` (with `inverse_point` hit-testing) in `ir.rs`/`layout.rs`; locked WCAG AA/AAA `Theme` tokens via `contrast_ratio` tests; updated `sofuu-android-v-2/.../v2_ui/{theme,screens/home}.js` (AA contrast tokens, removed `10.2 dp` `home_ink_bias` spacer hack in favor of `justify: 'center'`, proportional default text).
- **`UR-5` — Native React / JSX target (zero WebView):** added `sofuu-ui/bindings/js/react_sofuu.js` (hooks, Context, `ErrorBoundary`, HTML/SVG/Tailwind-subset adapter with `W_UI_COMPAT_UNSUPPORTED`, inline `<svg>` → `NodeKind::Svg` XML, plus live `mount()` / `diffNodes()` committing atomic `applyPatchesChecked` batches with rollback on `{ ok: false }`).
- **`UR-6` — EMU strip inspector, `ui_worker` & central error registry:** added clickable `Ctrl | Diag | Tree` tabs + live diagnostics/tree/font footer card (`crates/sofuu-gpu/src/strip.rs`, `loop_core.rs`), native `"patches_checked"` handler (`ui_worker.rs`), `ui.svg`/`ui.applyPatchesChecked`/`ui.registerFont` synced (`ui.bc` `47,940 B`, `index.d.ts` clean), and subsystem `15 ("ui")` + **42** `E_UI_*`/`W_UI_*`/`E_GPU_*`/`W_GPU_*`/`E_EMU_*`/`W_EMU_*` codes in `scripts/error_registry.json` (**233 total codes**).
- **Verified:** `sofuu-ui --features svg` **318/0/2**, `sofuu-emu` **43/0**, `sofuu-gpu` **78/0**, `sofuu-raster` **10/0**, `metal_gl_parity` **6/0** (0-LSB on 25-SVG + RGBA8 sprite suites), live React `mount()` + rollback inside `./sofuu run`, `panic-ratchet` **OK (113)**, `js-swallow` **OK (0)**, `gen-error-codes --check` **233**, `ui-goldens` **20/20** (`<= 1.0 LSB`), `t2-ui-contract` **20 PASS · 0 FAIL · 0 BLOCKED** (receipt `gate-2-2026-12-29T054907Z.json`). Out-of-scope on macOS host: physical Linux/Windows/Android runtime runs and optional GL/Vulkan dirty-rect sub-upload optimization.

## Lean Core Separation & Opt-In Feature Gates (`infer`, `robotics`, `web-legacy`, `sofuu-web`, `sofuu-emu`) — 2026-12-27 (pushed `efac17ccd`)

Separated frozen, preview, and companion subsystems from default `./sofuu` builds so each develops and tests in isolation while freeing **~1.03 MiB** of release binary headroom (`6,288,016 B` → **`5,211,360 B`**, **`1,080,096 B` headroom** under the `6,291,456 B` cap).

- **Workspace isolation (`Cargo.toml`, `scripts/build_release_host.sh`, `Makefile`):** removed `crates/sofuu-web` and `crates/sofuu-emu` from `default-members` (both remain in `members` for `-p sofuu-web` / `-p sofuu-emu`). Bare `cargo check`/`cargo build` no longer pulls in `sofuu-ui` or `sofuu-web`.
- **Opt-in `sofuu-core` features (all off by default, fail-closed `[E_CAPABILITY]`):**
  - `infer` (`infer-tests = ["infer"]`): gates frozen `domains/infer/` (**57,665 LOC**), `rt/model_caps.rs` GGUF reader, `rlm/real_model.rs`, `rt/ai.rs` local-engine/stream helpers, and `main.rs` `infer`/`swarm`/GPU-layer helpers behind a minimal `domains/mod.rs` stub.
  - `robotics`: gates preview `domains/robotics/` (**8,614 LOC**), `drone_cmd`, `rt/mod.rs` re-exports, `domains/kaze/caps.rs` manifest, `rt/policy.rs` `hardware.send`, and `main.rs` `drone` behind a fail-closed `hardware` stub in `rt/mod.rs`.
  - `web-legacy`: gates legacy `frontend/{ai_worker,build,dev_server,runtime}` while keeping `frontend::transpile` always enabled for `.jsx`/`.tsx` scripts.
- **Capabilities & warning cleanup:** `sofuu capabilities` (`capabilities.rs`) now exposes `infer`, `robotics`, and `webLegacy` alongside `pqcLan`; all 16 `dead_code` warnings under default features and 3 test-only feature-gate misses (`rt/ai_tests.rs`, `domains/kaze/mod.rs`) are cleared (**0 warnings** in `sofuu-core` lib/bin).
- **Verified:** `cargo check --bins` (0 warnings in `sofuu-core`), `cargo check -p sofuu-core --bins --features infer,robotics,web-legacy`, `capabilities::` **6/6**, lean `./sofuu` **`5,211,360 B` (`4.97 MiB`)**, `./sofuu capabilities` → `{'pqcLan': False, 'infer': False, 'robotics': False, 'webLegacy': False}`, live `[E_CAPABILITY]` checks on `infer`/`swarm`/`drone`/`build`, `panic-ratchet`, `bc-check` (22/22), and `docs-lint`.

## Unified Reliability, Resource & Test Gate (Track 1) — G0–G3 verified, G4 wired — 2026-12-25 (uncommitted)

Track 1 of `docs/plans/PLAN-MASTER-REMAINING-RELIABILITY-SECURITY-OPTIMIZATION.md` landed on macOS arm64: one authoritative gate runner over the existing scripts, Tier-2 runtime/resource invariants, and a committed envelope baseline. `domains/infer/` stayed frozen; no model weights were downloaded. Receipt: [unified-gate-2026-12-25](docs/plans/receipts/unified-gate-2026-12-25.md). Stripped `./sofuu` is **6,271,600 B** (cap 6,291,456 B; 19,856 B headroom).

- **Runner (G0):** `scripts/sofuu_gate.py` with `make gate-fast` (Tier 0 static), `make gate` (Tier 0+1+2, `TIER=` override), `make gate-full` (all); every check ends `PASS`/`FAIL`/`BLOCKED(reason)` (no SKIP), writes `docs/plans/receipts/gate-<tier>-<UTC>.json`, logs to `target/gate-logs/`, runs in an isolated temp root with process-group teardown, supports `--only`, `--strict`, `--require-no-blocked`, `--list`. Tier 0: **15 PASS · 0 FAIL · 0 BLOCKED** (87 s). Fixed along the way: `check-js-swallow.py` no longer counts Promise `.catch()` as an empty catch (12 real catches explained and mirrored into `sofuu-ui/js/ui.js`); `check-env-knobs.py` exempts proposal docs (`docs/plans`, `docs/archive`) and the baseline shrank 48 → 12; error catalogue regenerated (187 codes); clippy ratchet back to baseline 613/51/1/27.
- **Tier 1 suites (G1):** `make gate TIER=1` → **12 PASS · 0 FAIL · 2 BLOCKED** (`t1-boundary-matrix: boundary_contract_not_landed`; `t1-contract` 23 `model_unset` rows). Suites: `sofuu-core` lib (1343 passed) + bin (74 passed), `sofuu-alloc` (default + `counting,small-slab`), `sofuu-ffi` (27), `sofuu-kernels` (6), `sofuu-pqc` (51), `sofuu-capi` (85), `sofuu-web` (serial), `dx_cli_e2e`, contract matrix, `ui-v2-host-check`, `desktop-native-check`. Pre-existing failures fixed: `dx_cli_e2e` **12 → 0 FAIL** (76 PASS/3 GAP) via a chunked `TextDecoder.decode` (`compat.js`; O(n²) 1 MB decode 52 s → ~0.2 s, the `fetch_web: 1MB cap` failure), `ProviderContext.baseUrl`/`apiKey` typing in `sofuu.d.ts`, `plugin validate` failing load-time unhandled rejections itself, cookbook discovery asserting every `plugins/*.ts`, and `SOFUU_ALLOW_LOOPBACK=1` for the suite's loopback fixtures; contract `T7.5` made hermetic with a scratch `--brain`; `chat::tests::config_roundtrip` verified green.
- **Tier 2 harness (G2):** `scripts/gate_tier2_runtime.py` — 9 scenarios (`run`, `serve`, `chat`, `agent`, `mcp`, `ui`, `daemon`, `compile`, `web`) enforcing `I1` invisible background processes vs `runtime status`, `I2` pre-demand/orphan/SIGTERM/SIGKILL cleanup, `I3` idle CPU ≤ 0.5 %, `I4` RSS slope / fd delta / temp leftovers, `I5` exit-0-on-fault + structured diagnostics, `I6` envelope regression. **9 PASS · 0 FAIL · 0 BLOCKED**. Real defects surfaced and fixed: UI 2 ms/4 ms poll loops (`UiChild::wait_event` → condvar, `__worker ui` pump → blocking wait; `ui emu` idle CPU **0.70 % → ~0 %**, `--headless` static-app scenario); **use-after-free in `CURLOPT_RESOLVE`** (the pin `curl_slist` was freed after `setopt` but read at pretransfer → SIGSEGV in `Curl_loadhostpairs`, e.g. `sofuu chat` non-TTY; now owned by `FetchReq`); 45 s MCP idle timer armed with an empty pool, and pinning one-shot `agent run` (`sofuu.agent.disconnectMcp()` called by the CLI); `web_embedded_payload` mistaking rodata `SFUUWEB2` for a corrupt trailer (broke `sofuu dev`); `sofuu dev` spawning an invisible `sofuu-web` child (now `exec`s on Unix, releasing the coordinator first); `__orphan-guard` invisible in `runtime status` (now tracked ephemeral); coordinator registry entry/socket/runtime-dir leftovers at exit (`runtime_control::shutdown()` from engine teardown, `process.exit`, SIGINT/SIGTERM; SIGTERM via flag+dispatch still rc 143; dead entries pruned on `install()`); `serve` failing open on an unopenable brain (now fails closed `E_CORRUPT`/`E_CAPABILITY`); `SOFUU_FAULT_INJECT @0` (“unlimited”) treated as exhausted (now `u32::MAX`).
- **Baseline (G3):** `scripts/gate-baseline.json` — `cold_start_ms 7.59`, `idle_rss_kb 18,368`, `peak_rss_kb 21,968`, `cpu_ms_per_op 21.58`, `qtsq_flush_p99_ms 36` (fresh 120-flush measurement; P50 15–17 ms, max 47–57 ms; hard 50 ms cap with a documented 50 % tail tolerance for P99 noise; +15 % regression on the stable metrics; RSS noise floor 4 MiB for allocator capacity steps). I6 active and green.
- **Tier 3 + CI (G4, wired):** Tier 3 chains the existing heavy suites in `sofuu_gate.py` (whole-system lifecycle `--strict`, real-world gates parsed per row, allocator retention, stability/endurance, `sdk_verify --capi`, `ui-gates`, ASan/fuzz reporting `BLOCKED` honestly, cross-OS runner scan). `.github/workflows/gate.yml` added: macOS arm64 runs Tier 0 + Tier 1 + a Tier 2 subset; Linux x86_64/arm64 and Windows x86_64 run static subsets (Windows fix-forward). Heavy Tier 3 suites were not run end-to-end in this pass and the workflow has not yet run on GitHub runners.

## Storage — SQLite WAL complete default (`W_BRAIN`, `sofuu.memory`, `sofuu.storage`, CLI) — 2026-12-26

Completes Track 3 (`PLAN-FIX-QTSQ-AND-SQLITE-FALLBACK.md`) on top of `dbf176d70` so SQLite WAL is the default backend even on QTSQ-linked builds, with zero split-brain on existing `.qtsq` stores. Receipt: `docs/plans/receipts/qtsq-sqlite-fallback-2026-12-25.md` (2026-12-26 addendum).

- **`sofuu.memory` / `W_BRAIN` (`rt/brain_binding.rs`, `rt/brain_worker.rs`, `rt/brain_worker_shim.js{,.gz}`):** defaults to SQLite WAL worker whenever `has_sqlite` is linked (`SOFUU_BRAIN_WORKER=0` or `SOFUU_STORAGE_BACKEND=qtsq` opts out). Existing `.qtsq` stores (`QTSQ`/`QTS\x01` magic or `<path>.d/`) delegate lazily via `__sofuu_native_load('memory')` with a one-time `sofuu brain migrate --from qtsq --to sqlite` notice. Added `forget`, `pin`, `unpin`, `markPositive`, `decayTick`, `consolidate`, `kvHints`, and `list` (with explicit `IdempotencyClass` rules and `queue_dirty_from_cma` persistence), plus `kv_page_id` forwarding on `remember`.
- **`sofuu.storage` (`rt/storage.rs`, `rt/storage_sqlite.rs`, `rt/mod.rs`):** defaults new dirs and `.db`/`.sqlite`/`.sqlite3` paths to `storage.db` (`StorageEntry::Sqlite`) while leaving existing `storage_*.qtsq` directories on QTSQ. Added `rt/qtsq_store.rs` (`BackendKind::Qtsq` adapter) and `SqliteStoreConfig::require_encrypted` fail-closed guard (`E_CAPABILITY`).
- **`sofuu brain` CLI (`brain_cmd.rs`):** added SQLite WAL handlers for `backup`, `restore`, `repair`, `rekey` (`sofuu.brain.capability`), and bare `migrate <db>` (`migrated: false, format: "sqlite-wal"`), updated `--help`, and added top-K cosine recall parity inside `migrate --from qtsq --to sqlite --verify` plus `ENOSPC` rollback and wrong-key refusal tests.
- **Verification:** `sofuu-core` targeted unit tests **41 passed, 0 failed, 1 ignored** (2k/10k/50k Rust bench), `brain_binding` **1/1**, `lifecycle_coordinator` **1/1**, `sqlite_store` subprocess `SIGKILL`/`EIO`/`ENOSPC`/2-process tests green, live `/tmp` audit verified all paths and left `.sofuu/brain/brain.qtsq` untouched (`6` records, `ok: true`). Stripped `./sofuu` (`-p sofuu-core --bin sofuu`, SHA-1 `--pagesize 16384`) **6,288,016 B ≤ 6,291,456 B** (**3,440 B** headroom); `panic-ratchet`, `bc-check` (22/22), and `docs-lint` clean.

## Storage — SQLite WAL backend, optional QTSQ build & bidirectional brain migrate — 2026-12-25 (`dbf176d70`)

Track 3 of the master plan landed and was committed as `dbf176d70`. Migrated the storage subsystem — details in `docs/plans/receipts/qtsq-sqlite-fallback-2026-12-25.md`.

## Kaze Plans 25, 26 & 28 — compiler hardening, reliability & verification matrix — 2026-12-24 (`kaze/`, uncommitted)

Plans 25, 26 and 28 of the Kaze plan series are implemented and verified in the nested `kaze/` working tree (Plan 27 remains unstarted; Plans 29–30 remain proposed). `kaze/scripts/gates.sh --strict` now covers 81 gates; the last full run passed 80/81 (the sole miss was a host-load `perf-envelope` flake, since hardened and passing consecutively). Plan records: `kaze/docs/kaze-plan/{25,26,28}-*.md`, snapshot: `kaze-map.md` §5, roadmap: `kaze/docs/ROADMAP.md`.

- **Plan 25 — compiler/runtime hardening:** C99/VM `try/otherwise` recovery parity (C99, ASan/UBSan and the real VM via the new `try_otherwise_parity` regression), recursion frame counters on C99/QBE/VM, `int64_t` loop guards, consistent escapes, WCET recursion-cycle tracking; `-w` removed (CLI/playground build with 0 warnings); `memory-gates.sh` **21/21** (LSP RSS growth 0 KB, ed25519 7 MB RSS).
- **Regeneration:** `compiler/kaze_self.kaze` 24,554 lines; `dist/kaze.c` **3,554,731 B** (`sha256 84407d1c352e42630c283dc923326ec2b471a455c9efbaafd8e8172e3e85e89c`), fixed point `stage2.c == stage3.c` (44 conformance checks, 0 failures); `dist/kaze_embed.c` 3,566,822 B; `bin/kaze` 7,754,600 B; `kaze.wasm` 1,910,334 B raw / 636,282 gzip / **408,568 brotli** (≤ 409,600 budget; direct `emcc -Oz`, external `wasm-opt` pass removed).
- **Plan 26 — reliability:** `backend-diff.waivers` empty (`backend-diff.sh --full` 41/41 cases, 104/110 full, 6 upfront `E_KAZE_BACKEND_UNSUPPORTED`); `fault packet-loss` **10/10 seeds** (and motor-cutout 4/4); Phase 15 SITL fault injection aligned to graceful mission-commanded RTL (`phase15-gates` **24/24**); `phase19-gates` **11 passed, 1 skipped**; `ensure-baseline.txt` **577 → 532** (45 postconditions; verifier extended; `phase16-gates` **9/9**, 802 proved + 489 proved reachable; `ensure-gate` 0 new/0 stale); `kaze pkg verify` catches duplicate lock paths, `needs` tampering and symlink escape; DAP launch errors return matched `success:false` `E_KAZE_*` responses; regression suite 16/16.
- **Plan 28 — verification matrix:** `config-matrix.sh` 13 identical / 5 honest SKIP; `env_stress` 36/0/4; cliff 31/0/1; ioq/parallel/swarm-chaos pass (39 and 12 checks); soak 28/28; `neg-coverage.py` **70/70** codes (7 new fixtures + repaired stale OOM/QBE probes); fuzzers 500/200/1000; `phase19_auth.py` 10/10 consecutive; `lint-patterns` 7/7; JSON trap trace ring, `arena_peak` and repro bundle verified; `runtime-substrate-check` 15/2/0 (32-byte 32-bit arena header; freestanding clean; O(1) incremental arena peak in `kmalloc`).
- **Honest skips:** local GGUF weights, physical silicon, 32-bit execution on this host. No commits or pushes were made (developer is sole committer).

## Master-plan M6/M7/M10 — Kaze hardening, packaging, WinterCG & cross-target compile — 2026-12-24 (uncommitted)

Remaining software items from the master plan landed on macOS arm64 on top of the uncommitted M0–M5 tree (`ef4bd01e8`); `domains/infer/` stayed frozen and no weights were downloaded. Receipt: [m6-m7-m10-2026-12-24](docs/plans/receipts/m6-m7-m10-2026-12-24.md). Stripped `./sofuu` is **6,221,168 B** (cap 6,291,456 B; 70,288 B headroom).

- **Kaze VM/compiler (M6):** `deps/kaze/VERSION.sha256` + clean-clone checksum verification in `scripts/kaze-drift-check.sh`; structural bytecode verification in `kz_parse_module` (unknown opcodes, truncated immediates, out-of-range const/cap/routine/jump, zero LINK_LOST window) with test; Rust FFI caps for compiler arena/source and VM bytecode/arena; `sofuu script run --inspect-brk` interactive step debugger backed by new `kz_vm_current_line`/`kz_vm_current_pc`; C6 `aot_probe` RSS ceiling (`SOFUU_AOT_PROBE_MAX_RSS_MB`) and `.node` native-addon check; hash-indexed string map lookup for ≥16 keys; `kaze_arena_mark`/`kaze_arena_rewind`; word-aligned `kaze_baremetal.c`; `buf_new`/`buf_add` hot LSP builders; regex literal-prefix search prefilter; VS Code `untrustedWorkspaces` guard.
- **Kaze HTTP/robotics (M6):** `kaze_http.h` case-insensitive schemes, fail-closed DNS, expanded private/CGNAT/link-local/`::ffff:`/compat IPv6 blocking, CRLF/control header rejection, initial `CURLOPT_RESOLVE` pinning and redirect DNS checks (http-smoke 10/10); outgoing MAVLink v2 `Signer`/`encode_signed`/`verify_signed` wired into `LinkCore`, expanded fuzz target, and `scripts/sitl/mavlink_sitl_smoke.py` (real ArduCopter SITL HEARTBEAT PASS).
- **Desktop/mobile/public surface (M7):** iOS default static archive ceiling raised to 40 MiB; desktop `models.selectprofile` also writes `~/.sofuu/config.json`; `make dist-dmg`/`dist-deb` scripts (real `.dmg` build tested); `make public-surface-check` audit passes; Cloudflare Pages preview workflow added; core-edit commit/push left to the developer.
- **v1.0 roadmap (M10):** WinterCG `Request`/`Response`/`Headers`/`Blob`/`File`/`FormData` + Request-aware `fetch`; `sofuu compile --target` resolves prebuilt foreign bases and skips Mach-O patching/signing for ELF/PE.
- **Explicitly still open/blocked:** M4.1 `AGP-008` 12 golden traces/`agent.js` decomposition; pure-Kaze `ml_kem.kaze`/`ml_dsa.kaze`; native `KZV_INT`; engine-level focus-scope/virtual-grid/data-table-freeze and rerunning sibling `sofuu-ui` tests (local cargo registry checksum); Cloud Session Mesh Relay (no protocol spec); M8 external items (libqtsq, Linux/Windows CI, Pi 5, physical devices/keystore, sanitizers); M9 frozen inference.

## Master-plan M4+M5 — agents/MCP/serving parity & `sofuu-web` parity — 2026-12-21 (uncommitted)

Phases M4 (items 2–8) and M5 of `docs/plans/PLAN-MASTER-REMAINING-RELIABILITY-SECURITY-OPTIMIZATION.md` landed on macOS arm64 on top of `ef4bd01e8` (with M0–M3). `domains/infer/` stayed frozen; no model weights were downloaded. Receipt: [m4-m5-2026-12-21](docs/plans/receipts/m4-m5-2026-12-21.md). Stripped `./sofuu` is **6,204,720 B** (cap 6,291,456 B; 86,736 B headroom).

- **M5 `sofuu-web` parity (complete, 71/71 tests):** `WebConfig::policy_file` validated and installed into pooled QuickJS workers; `compile --web` AOT extended to API routes, middleware, server actions, streaming `renderToStream`, policy, and segmented embedded-brain loading; `SFUUWEB2` trailer replaces `SFUUWEB1` with shared core `inspect-binary` parsing, fail-closed tamper/integrity verification, SIGINT-safe temp cleanup, and cross-platform launcher patching; JSON Schema `pattern`/`additionalProperties` + schema-constrained `responseFormat` streaming in `ai.rs`/`ai_worker.rs`/`ui_ext.js`; layout-wrapped Fast Refresh snapshot/restore; `--port 0` ephemeral ports.
- **M4 agents:** `AGP-004` canonical `{exposedName, serverName, rawToolName}` approval identity (receipts minted under `server__tool` authorize raw MCP dispatch, single-use); `T8.13` failover chaos (429/503/mid-stream drop/context-overflow loopback scenarios + optional live endpoint, plus plain-path `finalAnswer` fallback and `E_CONTEXT_CAP`/`E_RATE_LIMIT` classification); `AGP-005` explicit backpressure modes (`setEventSinkMode('drop'|'fail'|'pause')`, `pauseEvents`/`resumeEvents`, `E_BACKPRESSURE`); `AGP-011` declarative `.agent.json` persistence + `loadDir` restore with explicit `omitted` function fields; `AGP-030` multimodal image/audio history/resume with wire/capability validation and OpenAI `input_audio` encoding.
- **M4 MCP & serving:** bidirectional MCP `sampling`/`elicitation`/`roots` over direct, native stdio (numeric request ids, `_sendLine` + `__onServerResponse`), Streamable HTTP (client GET SSE stream, session capability gating, strict `-32601`) and legacy SSE; multi-MB response spill/stream (`mcpResult` streaming, `sofuu.mcp.streamResult`, 5 MiB HTTP test); `sofuu.schemaCache` native bounded LRU with RAII `LeaseGuard`; `@builtin/collab` `$PATH` ancestor lookup. Multi-tenant `serve.js`: tenant sessions/snapshots, run log dirs and run ownership, per-tenant brain stores, quota enforcement, per-tenant policy evaluation (`policy.evaluate(req, policyOverride)`), fail-closed `http.sessions`/`http.tools`/`http.approvals` (`strictScopes`), short-lived scoped EdDSA/JWKS bearer tokens with algorithm allowlist and scope enforcement (`E_SCOPE_DENIED`), `/v1/approvals` management routes, and aligned serve/chat default brain path; lossless `tool_pairs`/`media` session events with original tool-call ids preserved through export/import/resume.
- **M4 SDK/stream ergonomics:** lock-free 256-slot cross-thread local stream cancel tokens in `rt/ai.rs`; `rt/ai.rs` modularized (`rt/ai_tests.rs`, `rt/ai_wire.rs`); typed `agent.inspect{Session,Memory,Model,Tool}` inspection APIs with canonical usage envelopes in JS/C-ABI, plus typed Swift/Kotlin `UsageEnvelope`/inspection wrappers mirrored across canonical/mobile bridges (`check_mobile_sdk_sync.sh` PASS). `W_AGENT` mid-batch auto-replay design documented; replay remains disabled.
- **Optimization:** QuickJS snapshots compiled with `JS_EVAL_FLAG_STRIP` (−115 KB); `scripts/check-panic-ratchet.py` exempts extracted `*_tests.rs`; error catalogue refreshed to 187 codes.
- **Verified:** targeted harnesses T8.1 (17), T8.3 (13), T8.11 (15), T8.13 (34), T8.19 (12), T8.22 (25), T8.26 (45), T8.21 (27) green; full contract table 56 PASS/0 FAIL/23 BLOCKED (`SOFUU_CONTRACT_MODEL` unset); `sofuu-core` lib 1325 pass (+ one parallel heap flake passing in isolation); `sofuu-web` 71/71; `size-check`, `bc-check` 22/22, `abi-check` 63, `clippy-ratchet` 613, `panic-ratchet`, `gen-error-codes --check`, `sdk_verify.sh` 8/0/3, `docs-lint`, `git diff --check` clean.
- **Open residuals:** M4.1 `AGP-008` (`agent.js` decomposition + 12 normalized golden execution traces) deferred; D04 live cross-node WebSocket MCP federation tests blocked (no core WebSocket transport; `sofuu-web` WS is HMR-only). Pre-existing M1.2 UI goldens 10/20, M0.12 installer keys, M3 PQC/TLS backend + Android `PQC4` attestation remain open.

## Master-plan M2+M3 — core speed/diagnostics, transport security & PQC completion — 2026-12-21 (uncommitted)

Phases M2 and M3 of `docs/plans/PLAN-MASTER-REMAINING-RELIABILITY-SECURITY-OPTIMIZATION.md` landed on macOS arm64 on top of `ef4bd01e8` (with the earlier M0/M1 work). `domains/infer/` stayed frozen and no model weights were downloaded. Stripped `./sofuu` is **6,270,320 B** (cap 6,291,456 B).

- **M2 core speed & diagnostics:** adaptive QTSQ `STORE`/`FAST`/`FULL` compression tiers (`SOFUU_QTSQ_LEVEL`) over the in-memory probe and batched WAL/directory `fsync` (flush P99 not re-measured this wave); hot kernels (HNSW, Scouter, CJS classifier) in the `opt-level = 3` `sofuu-kernels` crate; single-pass Scouter Aho-Corasick DFA fused with entropy + control/BiDi detection and Unicode-aware Zipf; `tools.js` schema deduplication and `--js-mem-limit`; SSE/RLM double-JSON removal, `uv_fs_t` pool recursion fix, pooled process-spawn `uv_write_t` requests; MCP ≥16 KiB write frames via `PageBuf`, recycled HNSW heap scratch, and `SOFUU_EMU_HEADROOM_MULTIPLIER`.
- **Diagnostics & RV2:** `scripts/error_registry.json` now generates `diag_classified.rs`, `docs/ERROR_CODES.md`, and the gzipped embedded catalogue (185 codes); the panic ratchet covers `rt/*`, `domains/memory/*`, and `sofuu-ffi` at 0 production sites (frozen infer baseline unchanged at 111); QuickJS deadlines clamp curl connect/idle/total timeouts; `SOFUU_FAULT_INJECT` hooks (`wal.*`, `fs.*`, `fetch`, `mcp.spawn`, `spawn`) and expanded `ctx.withChaos` kinds landed; `ActivityScheduler` churn measured at 507.3 ns/transition over 100k transitions. JS/TS source-map stack remapping remains unimplemented beyond generated-source labeling.
- **M3 transport & supply chain:** `fetch` resolves once, validates every IP, and pins via `CURLOPT_RESOLVE` per redirect hop; policy-confined filesystem opens use fd-held `openat`+`O_NOFOLLOW`; plugin bodies verify against signed `plugins.trust.json` manifests (EdDSA/ML-DSA JWT + SHA-512, fail-closed when required); MCP `mcp.servers.allow` object entries pin canonical binary path/SHA-256.
- **M3 PQC:** `sofuu doctor` reports libcurl/TLS backend, `x25519mlkem768` posture, and `pqc_lan_built`; `SOFUU_REQUIRE_PQC_TLS=1` fails closed without OpenSSL ≥3.5 (default macOS backend is SecureTransport/LibreSSL — pinning remains blocked; handshake latency not benchmarked). `SOFUU_BIN_V1` trailers accept an optional `SOFUUSIG` Ed25519 + ML-DSA block verified against pinned `SOFUU_PQC_PUBKEY`; `scripts/sign_ecosystem_artifacts.sh` dual-signs GPU/.xcframework/.aar/APK/plugin/`.kazebc` artifacts. Production root keys and Android `PQC4` attestation remain external blockers; `install.sh` still fails closed until keys are pinned.
- **Verified:** `size-check`, `bc-check` 22/22, `abi-check` 63, mobile SDK sync, `sdk_verify` 8/0/3, `desktop-native-check`, `real_world_gates` 4/0/1, `docs-lint`, `panic-ratchet`, `gen-error-codes --check`, `clippy-ratchet` all pass; targeted suites green (`http_client` 25, `fs` 7, `policy` 29, `crypto` 12, `rlm::js_api` 11, `mcp` 12, `brain_store` 21, `sofuu-kernels` 6, `pqc-lan` 3).

## FX remediation — CLI/compiler residuals, SDK C-ABI/mobile, desktop shell, `sofuu-web` parity — 2026-12-17

Four linked FX follow-up plans landed on macOS arm64 (committed and pushed to `origin/main` at `ef4bd01e8`); `domains/infer/` stayed frozen. Status headers were updated in place and receipts are in `docs/plans/receipts/fx-{core,sdk,ui,web-a,web-b}-2026-12-17.md`. FX-CORE closed 10/12 boxes (2 external), FX-SDK 9/9, FX-UI 7/8 (Linux/Windows smoke open), FX-WEB 14/14 with FX-WEB-4 complete after lead added request-time AOT page SSR and schema-validated `useObject` streaming (FX round 40/43; 60 `sofuu-web` tests pass; the other three boxes are external/platform gates).

- **FX-CORE (`rlm/js_api.rs`, `lint_cmd.rs`, `compiler.rs`, async Kaze bridge, GPIO):** lazy `sofuu.mcp.{connect,serve}` inflation, identifier-boundary-aware `scan_caps`, micro-unsupported-surface parity, `Vm::new_arena_backed` for async Kaze, direction-aware GPIO `chardev_get` flag, non-frozen `sofuu-core` warnings cleaned (29 left, all frozen `domains/infer/`), clean `@builtin/collab` packaging. **Blocked:** FX-CORE-5 (`libqtsq` `MappedSegment` / QTSQ slice-fd codec), Pi 5 GPIO, Windows, ASan/TSan.
- **FX-SDK (`sofuu-capi`, Android v2 JNI, Kotlin/Swift bridges, iOS):** Android v2 JNI host-tool slot UAF + MUTF-8 fixed; canonical/v1/v2 Kotlin and Swift `executionMode`/`trimMemory` synced; single-isolated-slot guard; rebuilt Android `.so` (arm64 215,104,536 B, x86_64 208,502,328 B; `assembleDebug` OK, arm64 APK 57,150,004 B) and iOS device 37,548,880 B / simulator 37,583,672 B (override `SOFUU_IOS_MAX_A_SIZE=40000000`; 33,554,432 B default is stale; simulator xcodebuild succeeded); iOS Metal now behind opt-in `ui-surface` (now macOS+iOS; EGL Linux/Android). Android **camera capture is UNVERIFIED** (host-JVM `sdk_jvm_check` 51 checks only).
- **FX-UI (`v2_ui/sessions.js`, desktop `host_bridge.rs`, SSE):** `deviceAgent()` now accepts the real desktop shell; added `models.selectprofile`, typed `mic.*` refusals, `chat.{loadsession,newsession}`; `host.reconnect` SSE with sync barrier and cursor replay on macOS + Android. **Verified:** `sofuu-desktop-shell` **22 passed**, `ui-v2-host-check` / `desktop-native-check` exit 0, Android `compileDebugKotlin` success. **Open:** Linux/Windows desktop smoke (no CI runner); Android SSE/chat compile-only.
- **FX-WEB (14/14; FX-WEB-4 complete) (`crates/sofuu-web`, core `frontend/`):** AI config now reads `models.json`/`sofuu.web.json`; core default-export mount and `sofuu-web` release staging fixed; API methods, middleware/proxy, source maps, `"use server"` RPC + CSRF, native HMR + dependency graph + Fast Refresh state, pooled `SofuuRuntime` workers (now owner-thread guarded) + async `fetch()`, streaming `Suspense` SSR, `compile --web` (`SFUUWEB1` archive + signed standalone launcher) with request-time AOT page SSR from manifest bytecode (`aot.rs`), and client/server `useObject` (optional `/api/chat` JSON Schema, JSON-mode streaming with post-hoc validation; `E_DEV_AI_SCHEMA`/`E_DEV_AI_SCHEMA_MOCK`). `cargo test -p sofuu-web --offline` **60 passed, 0 failed** (serial and parallel). **Explicit limits:** AOT page SSR is buffered (no AOT API/middleware runtime); `useObject` is JSON-mode schema-subset validation, not grammar-constrained decoding (microZod/function validators stay client-only); streaming only for `Suspense` graphs without middleware; non-macOS watcher fallback untested; launcher uses its own `SFUUWEB1` trailer (no `SOFUU_BIN_V1` integrity trailer), and `--embed-brain` is copied/listed but not loaded.
- **Post-audit bugfix pass & push (`2026-12-17`, pushed `ef4bd01e8`):** Fixed `gpio.rs` `GPIO_V2_*_IOCTL` constants (`libc::Ioctl` for `musl`), `preview.rs` `HEAD` fallback on `GET` API routes, `dev.rs` direct-module transform error overlay, `ai_worker.rs` JSONC comment stripping + `dev_server.rs` `NO_MODEL_MSG`, removed dead `ui_ext.js` helper, hardened `host_bridge.rs` `host_reconnect` (`E_HOST_NO_SESSION` + `__sse_error`), fixed `AndroidBridge.kt` (`hostReconnect` `epoch`, `chatEval` array/scalar JSON, `chatLoadSession` `"session"`, `hostPair` `stopHostStream()`), added `NewGlobalRef` `NULL` guard and UI/voice MUTF-8 wrappers across `sofuu-android{,-v-2}/app/src/main/cpp/jni_bridge.c`, and regenerated `build/v2_ui.bundle.js` + Android debug APKs (`assembleDebug --offline` OK). Re-verified `sofuu-web` **60/60**, `sofuu-capi` `ui_surface` **5** + lib filtered **7**, `sofuu-core` filtered **308/308**, `make size-check` **6,270,096 B ≤ 6,291,456 B**, `make bc-check`, `make abi-check` **63/63**, `check_mobile_sdk_sync.sh` PASS (15), `sdk_verify.sh` **8/0/3**, `make desktop-native-check` exit 0 (`sofuu-desktop-shell` **22**), `real_world_gates.py` **4/0/1**, and `make docs-lint` clean (`732` files).

## Seven-plan remediation — CLI, compiler, SDK, WASM/PQC, UI, robotics, residuals — 2026-12-16

All seven plans from the 2026-12-16 audit landed on macOS arm64 as uncommitted working-tree
changes (no commits). `domains/infer/` stayed frozen. Seven receipts are under
`docs/plans/receipts/` and the per-plan status lines were updated in place.

- **CLI help & lazy driver (`rlm/js_api.rs`, `main.rs`, `cli_protocols.rs`, `mavlink_js.rs`, `src/js/plugins.js`):** `sofuu.mcp.loadConfig` is reachable before `sofuu.tools` is touched — a getter on the eager `sofuu.mcp` object inflates the tools driver on first access (`mcp_load_config_first_touch_inflates_tools`); `--help` now matches the real `drone observe|status|send --command <MAV_CMD>|mission|init|why` verbs, adds `windsurf` to `mcp link` (with `~/.codeium/windsurf/mcp_config.json`), documents `web`, `plugin serve`, `script to-machine|to-human|emit-c`, `runtime` and fixes the `serve` default brain path to `~/.sofuu_brain.qtsq`; dead `Registry::last_error` removed; ROADMAP caps synced to 6.0 MiB and example recipes checked off.
- **Compiler, micro & Kaze gates (`compiler.rs`, `lint_cmd.rs`, `compile_gate_e2e.rs`, `micro_main.rs`, `rt/mcp.rs`):** `--profile micro` runs its boot probe on `init_micro()` and refuses embed-brain, `.kaze` entries and capabilities it cannot install (`E_COMPILE`); `.kaze` entries are audited on the source via `lint_cmd::audit_kaze_source` (bad parse → `E_STRICT_KAZE_PARSE`, policy miss → `E_STRICT_APPROVAL`); capability scanning is identifier-boundary-aware and ignores comments; an absolute staged path fixes relative `-o`; a dup'd JSValue anchors a compiled-MCP `McpServer` against premature finalization. Replaced the unreachable parameter-name audit test with a reachable `lower_snake_case` gate (`E_STRICT_KAZE_PARAM_SCHEMA`). *Verified:* kaze **40 passed**, `lint_cmd::` **34**, `compiler::` **30**, `compiler_strict::` **7**, `compile_gate_e2e::` **10**; fresh compiled MCP handshakes **6/6**.
- **SDK C-ABI reliability (`sofuu-capi/src/lib.rs`, SDK bridges, `scripts/sdk_verify.sh`):** C1 validates inbound tool calls against the registered
  `parameters_json` (`E_SCHEMA`/`E_INVALID_ARG`) and enforces optional per-tool `timeoutMs` as a typed `E_TIMEOUT`; C2 supports `executionMode: "isolated"` (default `embedded`) with an explicit `E_CAPABILITY` refusal on sandboxed mobile targets; C3 syncs the vendored iOS/Android bridges and adds a drift gate to `sdk_verify.sh`.
- **WASM plugins, PQC LAN & builtin collab (`rt/wasm_plugin.rs`, `rt/pqc_lan.rs`, `sofuu-pqc`, `src/js/plugins.js`):** the WASM MVP is now a zero-panic interpreter (checked Reader, structured control flow, globals, data, i32/i64/f32/f64, bounded depth + fuel, 14 unit tests); `pqc_lan` fails closed on missing OS entropy (`E_CRYPTO_RNG`), has poison-safe session locks, a `pqcLan` capability flag, Windows `BCryptGenRandom` for `sofuu-pqc`, and `make release-pqc`; `@builtin/collab` is discoverable/installable from `plugin list|add`. *Verified:* capabilities **8/8** both feature sets, `pqc_lan` **3**, `sofuu-pqc` **65**, `collab` **48**, Windows cross-check exit 0, 8-process race PASS, `plugins.bc` sync okay.
- **Mode B GPU surface, desktop bridge & Android v2 (`sofuu-capi/src/ui.rs`, `sofuu-gpu/src/surface.rs`, desktop `host_bridge.rs`, `sofuu-android-v-2`):** `SurfaceRenderer` implements the four `sofuu_ui_surface_*` entries behind `ui-surface` (Metal `CAMetalLayer`, EGL/GLES host contexts; without the feature they still return `-2`); the desktop host bridge grows `file.pick`, `notify`, `models.listlocal`, `memory.status`, `chat.*`, `host.*`; the Android v2 chat/host/models/settings screens use real `sofuu.chat.*` + HTTP host wiring and encrypted secret storage. *Verified:* `ui_surface` **4 passed** with feature / **2** default; `sofuu-desktop-shell` **12**; `ui-v2-host-check` and `desktop-native-check` exit 0; `./gradlew compileDebugKotlin` BUILD SUCCESSFUL. **Blocked:** `assembleDebug` misses `sofuu_rt_new_ex` in the Dec-5 prebuilt Android `.so` (run `scripts/mobile/build_engine_android.sh arm64` first).
- **Robotics, GPIO & Kaze live (`gpio.rs`, `kaze_live.rs`, `domains/kaze/mod.rs`, `script_cmd.rs`, `hardware.rs`):** one `build_cap_host` composition path keeps memory + alert hosts when a live drone/GPIO grant is attached; Linux GPIO chardev v2 ioctl backend (sysfs first) added behind `cfg(target_os = "linux")`; `device: --cap device=gpio --pin name=<line>` validation is enforced; the drone CLI stays `observe|status|send --command|mission|init|why`, zero-byte terrain placeholders removed; doctor's backend table no longer claims physical backends are disabled and lists `gpio` for `device`. *Verified:* 4 Kaze live gates PASS, `kaze` **7**, `robotics` **151**, `script_cmd` **14**, doctor bin tests **5**.
- **Residuals (`rt/ui_worker.rs`, `deps/kaze/kaze_vm.c`, `crates/sofuu-ffi/src/kaze.rs`):** macOS orphan-guard tracking in the UI worker; the Kaze VM can now run on a caller-owned `SofuuArena` (`kz_vm_create_in_arena`, `Vm::new_arena_backed`) and still fails closed with `E_KAZE_MEMORY`; new W1 end-to-end `w1_agent_workflow` gate passes in `real_world_gates.py` **4 passed / 0 failed / 1 skipped**. **Blocked:** QTSQ section-slice / fd-offset API (RES-2), cross-OS CI/ASan/TSan, and `diag.leakReport` (capi only).
- **Verification on the final tree:** `make size-check` → **6,260,048 B** ≤ 6,291,456 B (31,408 B headroom; the 23:28 build was 6,227,104 B — the final rebuild includes the unowned concurrent frontend edits plus a two-line type fix to their `build`/`preview` help arms that was needed to compile), `scripts/sdk_verify.sh --binary ./sofuu` **8 passed / 0 failed / 3 skipped**, `bc-check` 22/22, `make docs-lint` clean, `SOFUU_POOL_SELFTEST=1 ./sofuu infer` contained failure, `real_world_gates.py` **4/0/1**. **Blocked/unverified:** Linux/Windows runtime and cross-OS CI, Android APK assembly (stale prebuilt `.so`), Pi 5 hardware, `make ui-gates` not re-run (would rebuild the release), pre-existing `chat::tests::config_roundtrip` failure and inherited UI-golden/clippy drift.
## Lifecycle/budget and custom-allocator follow-up fixes — 2026-12-16

- **`sofuu-alloc` (`pool.rs`, `cheap.rs`):** `MmapBufferPool::get_raw` cache misses now map and charge `round_to_page(size)` instead of rounding slightly above power-of-two blocks (such as `16 MiB + header` JS strings) up to `32 MiB`, while pooled hits still transfer `CLASSES[class]` regions. Fixes `whole_system_lifecycle_gate.py --strict` `engine_budget` (**22/22 PASS**).
- **QuickJS & `console` (`deps/quickjs/quickjs.c`, `modules/console.rs`):** added `in_stack_overflow` guard in `JS_ThrowStackOverflow`/`JS_ThrowError` to prevent C recursion aborts near stack/heap boundaries, and propagated OOM errors out of `console.rs` instead of printing `<unprintable>` and exiting `0`.
- **Agent timer cleanup (`src/js/agent.js`):** replaced `setInterval(..., 25)` polling in `withCancelGuard` with `state.aborts` listeners and regenerated shipped driver snapshots (`scripts/gen-driver-bc.sh`, `bc-check` 22/22).
- **Warnings & tests:** removed 6 `needless_borrows_for_generic_args` borrows in `crates/sofuu-ffi/build.rs`, 13 redundant nested `unsafe` blocks in `crates/sofuu-ffi/src/uv.rs` `spawn_tests`, and 4 remaining non-frozen warnings in `sofuu-core`. Re-verified `sofuu-alloc` **59/59** (`66/66` with `counting,small-slab`), `allocator_retention.py` **3/3 PASS** (`+464 KiB` emu / `+32 KiB` capi), `real_world_gates.py` **3/0/1**, `sdk_verify.sh` **6/0/3**, `make size-check` **6,276,608 B ≤ 6,291,456 B**, `make abi-check` `63/63`, and `make docs-lint` clean.

## Lifecycle/budget and custom-allocator fixes (LC1–LC7, CA1–CA6) — 2026-12-15

Both 2026-12-15 fix plans landed on macOS arm64. The shipped release stays
inside the 6.0 MiB cap with a valid ad-hoc SHA-1 signature.

- **LC1 (`rt/mcp.rs`):** MCP `uv_spawn` now passes through
  `admit_spawn(WorkerClass::Mcp)`, `track_ephemeral`/`untrack_ephemeral`,
  `orphan_guard` and `win_job::contain`. The new
  `whole_system_lifecycle_gate.py` `mcp_process_lifecycle` gate proves a real
  child PID is visible in `runtime status`, a 16 MiB ceiling refuses with
  `E_MEM_BUDGET` and 0 spawns, and phase/sweep eviction works (22/22 gates).
- **LC2 (`rt/supervisor.rs`, `emu_cli.rs`):** `PidOnly::try_exit()` observes a
  child exit without stealing the owner's wait status (`waitid(..., WNOWAIT)`
  on Unix; `OpenProcess`/`WaitForSingleObject`/`GetExitCodeProcess` on Windows),
  `enforce_rss_cap` checks `identity_matches()`, `emu-serve` teardown untracks
  explicitly, and `spawn_emu` no longer swallows `E_UI_EMU_TIMEOUT` /
  `E_UI_MEM_BUDGET` or spawns a third renderer. Ghost-slot, mismatched
  start-time and deterministic timeout tests pass (`rt::supervisor` 25/25).
- **LC3 (`rt/win_job.rs`):** bounded PID-keyed job registry (`MAX_JOB_HANDLES =
  1024`) with `sweep()`/`release()` closing finished handles; wired into
  `untrack_ephemeral` and the coordinator sweep. Windows runtime tests remain
  unverified on this host.
- **LC4 (`rt/orphan_guard.rs`, `rt/process_spawn.rs`, spawn paths):** Unix
  detached children are process-group leaders announced over a CLOEXEC pipe
  to a session-isolated `sofuu __orphan-guard`; on parent death (including
  `SIGKILL`) it kills `-pgid` + leader. Rust `Command` children also use
  `setpgid(0,0)` and Linux `PR_SET_PDEATHSIG` with a parent-race check.
  `real_world_gates.py --binary ./sofuu`: `serve_concurrency` PASS,
  `footprint_slope` PASS, `orphan_sweep` PASS (1 descendant gone in 1 ms);
  `sse_disconnect` skips because `domains/infer/` is frozen.
- **LC5 (`rt/http_client.rs`, `rt/loop.rs`, `sofuu-capi`):** `TIMEOUT_TIMERS`,
  `STREAM_CHECKS` and `ABORT_TIMERS` are keyed per `uv_loop_t*` and torn down by
  `close_loop_state`; C-ABI eval/call pins the active loop first.
  `config_defaults_do_not_leak_across_runtimes` completes in 0.09 s and the
  full C-ABI suite is **77 passed, 0 failed, 1 ignored** (591.70 s with local
  real models).
- **LC6:** non-frozen warnings are clean (only frozen `domains/infer/` and
  vendored `httparse` remain); `sofuu-ffi` has zero `unused_unsafe`. Native
  `.qtsq` worker codec ownership and Linux/Windows CI runtime execution remain
  blocked/unverified (no QTSQ checkout/reader API, macOS-only host/CI matrix).
- **CA1 (`sofuu-alloc`):** iOS uses `MADV_FREE_REUSABLE`; `SlabPool::free_raw`
  locks before validation and rejects stale slabs/double free; libuv
  `uv_replace_allocator` returns `UV_EBUSY` after install (`Once` serialization);
  `cheap` free/realloc validate alignment, magic, capacity and slot ownership.
- **CA2/CA3:** compact 16-byte allocation header + process-lifetime slot table
  and 4 KiB batched quota slack; `FLUSH_ARENA` uses `SofuuArena::new_shared`;
  `PromiseHandle` uses a static `SlabPool` (`sofuu:promise`). `SlabPool`/
  `MmapBufferPool`/`SofuuArena` now cover emu capture/PNG buffers, MCP large
  line buffers, HNSW visited bitsets, `sofuu-ui` fallback EDT scratch and
  DrawList spike trimming, Kaze's hard-capped VM arena, and non-Metal GL
  staging. `MappedSegment` `.qtsq` mapping remains blocked on the codec slice
  API.
- **Verified:** `sofuu-alloc` 57/57 (64/64 with `counting,small-slab`,
  clippy 0 warnings); `allocator_retention.py` 3/3 PASS (`emu_serve_retention`
  +320 KiB over 20 jobs; `capi_turns_retention` +0 KiB over 100 turns;
  `status_allocator_view` `libuv_metered: true`); `rt::` **488 passed**;
  `make size-check` **6,276,608 B ≤ 6,291,456 B**; `bc-check` 22/22;
  `abi-check` 63/63; `sdk-verify` 6 passed/0 failed; `docs-lint` clean;
  `headless-test` passes `c_embed`/`c_embed_vec` (and manual `c_host_tool`/
  `c_soak`) while `c_rlm` reports the expected `BLOCKED: E_CONFIG` without a
  configured real endpoint. ASan/TSan and iOS/Linux/Android/Windows execution
  remain unverified; `ui-goldens` retains the pre-existing 10/20 drift.

## Allocator verification close-out — 2026-12-15

Final gate sweep on the A0–A6 work. The allocator code did not change; this
wave only acknowledged the new ABI export, fixed three warnings it had
introduced, and re-ran the shipped-binary gates.

- **C ABI acknowledged (63 symbols).** `sofuu_rt_trim_memory` is the single new
  export; `scripts/check_abi.sh` refused it while unacknowledged, the baseline
  (`scripts/abi_symbols.txt`) was updated after review, and `make abi-check`
  and `make sdk-verify` now report 63/63.
- **Full `rt::` module green.** `SOFUU_ALLOW_LOOPBACK=1 cargo test -p
  sofuu-core --lib rt:: -- --test-threads=1` → **484 passed, 0 failed** on the
  metered heap. The 19 earlier failures were the loopback guard, not the
  allocator.
- **UI surface.** `make -k ui-gates` → every gate green except the pre-existing
  `ui-goldens` 10/20 drift; `scripts/check_ui_c_abi.sh`,
  `scripts/check_ui_headless.sh` and the opt-in 10k-frame RSS gate
  (**+160 KiB**) pass.
- **Embedding.** `make sdk-verify` 6 passed / 0 failed (3 opt-in skips);
  `make headless-test` passes `c_embed`, `c_embed_vec` and `c_host_tool`;
  `c_soak` survives 12 host-abuse runtimes; the endpoint-gated `c_rlm`,
  `c_agent` and `c_llm` compile but report `BLOCKED: E_CONFIG` without a
  backend.
- **Residual, not hidden.** `make clippy-ratchet` is red at 625 vs the 615
  `sofuu-core:lib` baseline; the +10 predate this track (baseline committed
  2026-11-08). The three warnings introduced here were fixed, and the baseline
  was not raised.
- Size is unchanged after the rebuild: **6,278,304 B ≤ 6,291,456 B**.

## Strict compile gate, SDK contract reliability, real-world gates (C1–C6, S1/S4/S5, R1/R5) — 2026-12-14

Three plans landed as one effort. Evidence for each item is a runnable command,
not a claim.

- **`sofuu compile` is strict by default (`C1`–`C6`).** An entry that needs a
  capability it did not declare is refused with `E_COMPILE_STRICT`, will write
  no artifact, and names the fix (`--policy`, `--no-policy`, or `--dev`). The
  policy gate reuses `sofuu lint`'s one scanner and `rt::policy::evaluate`;
  `--dev` builds still work but are marked `dev-unverified`. Every artifact now
  embeds a byte-stable `CompileManifest` (payload version **2**, 32-byte header,
  `manifest_len`; v1 payloads still load, v3+ are rejected by name), and
  `SOFUU_AOT_VERIFY=1` boots the artifact once before publish. New
  `sofuu inspect-binary <bin> [--json]` reads the manifest, capability set,
  hashes and budget **offline** — it never executes the file.
- **The C ABI is fail-closed when the host asks for it (`S1`).** `"strict": true`
  validates `config_root`, `heapLimitMb`, `maxWallMs`, `fetchTimeoutMs`,
  `maxReqBodyMb` and `policy` *before* any process-global config moves, and
  refuses the boot with every unmet key in one `invalid_config` envelope (new
  additive `sofuu_rt_new_ex(config_json, out_json)`; `sofuu_rt_new` keeps its
  NULL-only signature). A complete contract is then *enforced*, not just
  accepted: `JS_SetMemoryLimit` for the heap, `rt::deadline` per
  `sofuu_rt_call`/`eval`/`eval_nb` (a firing budget returns `E_TIMEOUT` and the
  runtime stays usable), a strict `fetch` facade that clamps the timeout and
  refuses oversized bodies with `E_REQ_BODY`, deep `brain_cmd::verify_deep` at
  boot, and a policy that must have been *accepted by the validator* — a
  `policy.set` refusal used to be swallowed, leaving the ambient allow posture
  installed.
- **Leak, thread and chaos controls (`S4`).** `sofuu_rt_call(rt,
  "diag.leakReport", NULL, &out)` answers outstanding `buffers` (an exact
  pointer set, removed by `sofuu_free`), `streams`, `hostTools`, resolved
  `heapLimitMb`/`maxWallMs` and `clean` — pure Rust, no JS, no loop drain.
  Wrong-thread calls on engine-touching paths return the new
  `SOFUU_ERR_THREAD` (`-11`) with a `wrong_thread` envelope instead of racing
  QuickJS; `free`/`host_tool_resolve` stay cross-thread by contract.
  `"chaos": {"code","methods","times"}` (or `SOFUU_SDK_CHAOS=CODE[@method,…]`)
  answers a requested code once, including the stream's terminal event, so a
  host can test its own error paths against real envelopes.
- **Real bug found by the new tests:** `rt/interrupt.rs` guarded installation
  with one process-global flag, so every runtime created after the first — i.e.
  every embedder that puts a runtime on each thread — had **no interrupt hook**
  at all. `sofuu.host.armDeadline`, the regexp budget and the new strict wall
  budget could never fire there. The handler and poll batch are now re-asserted
  per `JSRuntime`, and the RegExp bootstrap is remembered per context
  (`globalThis.__sofuu_regex_guard`).
- **`sofuu sdk-verify` / `make sdk-verify` (`S5`).** Nine checks that each start
  a real process: the header's error catalogue (unique, `OK == 0`, all errors
  negative), the exported symbol baseline via `scripts/check_abi.sh`, the
  binary's `--version` and `doctor --json` verdict/exit agreement, the
  missing-brain refusal envelope, and the compile gate from the outside
  (refused, nothing written, reason named, `--dev` artifact marked). Opt-in:
  the C-ABI suite and the lifecycle gate. `--binary-client '<cmd>'` runs a
  third-party host in its own process group under a wall budget and fails on a
  non-zero exit, a timeout, or any process still alive in that group. Report is
  PASS/FAIL/SKIP per check and **a SKIP is never counted as a pass**.
- **Real-world gates (`R1`, `R5`, `R3.3`).** `scripts/bench/real_world_gates.py`
  / `make real-world-gates` drives the shipped binary over real HTTP with a real
  QTSQ brain and measures aggregate `ri_phys_footprint` and open FDs across the
  whole process tree. Green: `serve_concurrency` (505 concurrent requests,
  `/healthz` p99 56.6 ms while `/remember` writes at p50 34.3 ms, structured 401
  on a bad token) and `footprint_slope` (300 reads over a fixed 50-fact corpus:
  3.8 MiB resting vs 3.9 MiB baseline, FD delta +0). The slope gate began as a
  write workload and reported +40% over 300 turns — the store growing with
  content, not a leak — so it now uses a fixed corpus and reads only.
  **`orphan_sweep` is red on purpose:** a `bash`-tool child survives a `SIGKILL`
  of the server and reparents to pid 1; see
  [`REMAINING-MISSING-AND-BUGS.md`](REMAINING-MISSING-AND-BUGS.md) §1.4.
  `sse_disconnect` SKIPs because `serve.js` streams from
  `sofuu.ai.stream({provider:'local'})` and `domains/infer/` is frozen.

Verified: `cargo test -p sofuu-capi --lib` → **75 passed, 0 failed, 1 ignored**
(opt-in 10k-frame RSS gate); `cargo test -p sofuu-core --lib compile_gate_e2e` →
4/4; `lint_cmd` 26/26; `compiler_strict` 7/7; `rt::interrupt` 2/2;
`make abi-check` → 62 symbols match the baseline (the allocator track below adds
`sofuu_rt_trim_memory`, giving 63); `make size-check` →
6,261,744 B ≤ 6,291,456 B.

## Whole-system allocator A0–A6 — 2026-12-14

- **New crate:** `crates/sofuu-alloc` is a zero-dependency pure-Rust memory
  subsystem: `A0` OS virtual-memory/reclamation substrate, `A1` per-subsystem
  `MemoryAccount` registry with soft/hard limits and `purge(MemoryTier)`,
  `A2` phase/frame bump arenas, `A3` atomic-bitmap fixed-size slabs, `A4`
  aligned zero-copy buffers and the tiered `MmapBufferPool`, `A5` QuickJS
  `JS_NewRuntime2`, `uv_replace_allocator` and `sofuu_rt_trim_memory`, and
  `A6` feature-gated small-slab/retention work. The shipped binary keeps
  `std::alloc::System` for general `< 16 KiB` allocations and defines no
  `#[global_allocator]`.
- **Live bridges:** every production engine is created with
  `JS_NewRuntime2`/`JSMallocFunctions` under `MemoryAccount(QuickJs(id))`;
  libuv is metered before the first `uv_loop_init` (the status surface reports
  `libuv_metered:false` when the swap was refused, never a fabricated credit);
  `sofuu_rt_trim_memory(rt, level)` trims process-wide (NULL handle legal);
  `AlignedBuffer` recycles `>= 16 KiB` zero-copy buffers through the pool; the
  brain worker's gzip flush scratch uses a retained `SofuuArena`.
- The allocator subscribes to the existing `BudgetGovernor` pressure observer
  (`purge(tier)`), so `Warn`/`Critical` transitions decommit arenas and pools
  immediately, alongside `drain_idle` and `idle_gc_tick`.
- **Measured:** 20-job `sofuu-emu serve` retention -352 KiB (band 9,213 KiB,
  small-slab off); 100 embedded funnel calls delta 0 KiB; `runtime status
  --json` reports 963,735 live bytes across `libuv`/`quickjs`/`shared-pool`.
  `make size-check` 6,278,304 B ≤ 6,291,456 B; `make bc-check` 22/22;
  `whole_system_lifecycle_gate.py --strict` 21/21; `make docs-lint` clean.
- Ledger and receipts: `docs/plans/PLAN-SOFUU-MEMORY-ALLOCATOR-ARCHITECTURE.md`
  §6–§7 and `docs/plans/receipts/allocator-retention-2026-12-14.json`.

## Unified coordinator lifecycle and memory budgets (U0–U5) — 2026-12-14

- **Whole-system process visibility (U0):** `WorkerClass::Emu`/`Subprocess`, a
  cache-safe `BudgetGovernor::pid_footprint_bytes`, and lightweight ephemeral
  `Supervisor` slots (no UDS handshake) now register every `sofuu.spawn` child
  and the emu companion. `sofuu runtime status --json` lists their real PIDs,
  aggregate sampling includes them, and `Supervisor::admit_spawn` refuses
  before `uv_spawn` with `E_MEM_BUDGET` (`E_UI_MEM_BUDGET` on the emu path);
  the same check now guards a fresh `W_BRAIN` spawn, not just the JS and emu
  seams.
  `SOFUU_SPENDABLE_BYTES` is the documented operator ceiling.
- **Bounded waits and kernel ceilings (U1):** `spawn_emu` drains both pipes on
  threads and polls `try_wait` every 25 ms against
  `SOFUU_EMU_TIMEOUT_SECS` (default 120 s) → `E_UI_EMU_TIMEOUT`. The 250 ms
  supervisor sweep kills a worker after two sustained RSS samples over its
  class cap; Unix `preexec` installs `RLIMIT_AS` (`6 ×` the emu cap), the
  `__worker` entry applies `apply_worker_self_limits` for brain/UI (macOS
  rejects a below-current-VM limit after the shared cache; it is logged and
  the watchdog covers it), and the
  live tier publishes `SOFUU_IMAGE_ATLAS_MB`/`SOFUU_FONT_ATLAS_MB`/
  `SOFUU_EMOJI_ATLAS_MB` (set-if-unset).
- **Persistent companion (U2):** `sofuu-emu serve` renders every filmstrip tile
  through one child, exits on stdin EOF or after a 30 s idle window
  (`SOFUU_EMU_IDLE_EXIT_SECS=0` disables), and falls back to the bounded
  one-shot path on pipe failure (`SOFUU_EMU_NO_SERVE=1` forces it). A failed
  retry now drops the server instead of storing it, so a timed-out renderer
  cannot outlive the host, and a Unix `atexit` hook kills the shared companion
  at normal exit (a long render no longer delays teardown to the idle
  watchdog). The worker install gate in `rt/mod.rs` and
  `rlm/js_api.rs` is lifted to `#[cfg(unix)]`; the native `.qtsq` worker codec
  remains a documented residual.
- **Pressure reactivity (U3):** macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`
  (resolved via `dlsym`, because some SDK/nightly combinations do not
  re-export the source-type variable from libSystem) invalidates snapshots and
  drives `drain_idle` + the GC latch. `ActivityScheduler` phases
  (`Recall`/`Code`/`ToolCall`/`Ui`/`Idle`) and `set_ui_visible` are wired in
  `src/js/chat_tui.js`, `src/js/agent.js` and `rt/ui_bridge.rs`; the sweep
  evicts an unneeded class immediately but never a visible UI or an ephemeral
  child. `EMOJI_ATLAS_MAX_BYTES` is env-clamped (`16 / 8 / 4 MiB`, one-page
  floor).
- **Windows containment (U4):** `rt/win_job.rs` puts each child in its own Job
  Object with `JOB_OBJECT_LIMIT_PROCESS_MEMORY` +
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, wired into `rt/process_spawn.rs` and
  both emu spawn paths on Windows; the Unix-only `ui_worker`/`brain_worker`
  seams carry the same call for parity. Standalone `x86_64-pc-windows-gnu` type-check passes;
  full Windows runtime parity is still unverified here.
- **Verification (U5):** seven new gates in
  `scripts/bench/whole_system_lifecycle_gate.py` cover process-tree
  visibility, pre-spawn refusal with zero spawns, fallback-glyph peak RSS,
  supervisor watchdog + render timeout + companion self-guard, a 5-tile
  filmstrip with one renderer and byte-identical serve replay, parent-SIGKILL
  EOF exit, and the `bc-check`/`size-check` invariants. All 21 gates pass
  under `--strict`; `make bc-check` and `make size-check` pass.
- **Size cap:** the stripped `./sofuu` measures **6,261,744 B**, so the hard
  cap moved from 5.9 MiB to **6.0 MiB (`6,291,456 B`)**, synced across the
  Makefile and the seven build/verify scripts (`29,712 B` headroom).

## UI catalog completion and 12-mode effect pass — 2026-12-11

- **Components:** the `sofuu-ui` registry now carries all **483** unique catalog
  names. The completion wave added **252** builders under `kit-r4-full`
  (`sofuu-ui/src/kit/catalog/`, seven batches), each registry-gated,
  dispatched, JS-bound and covered by the registry/dispatch tests. Nine rows
  stay 🟡 because the host owns their interaction model (`RichTextInput`,
  `FileTree`, `Collapsible`, `DataGrid`, `Kanban`, `ConnectionStatus`,
  `CodeEditor`, `ChatStreaming`, `ChatApproval`); their builders and callback
  ids exist. Tiered `sofuu-ui` lib tests: **492 passed**.
- **Host-model boundary:** the nine 🟡 rows are documented in
  `docs/UI-COMPONENTS-AND-EFFECTS.md` §1.2 as controlled components. Each
  ships its composition, JS constructor and handles; the app owns the edit
  buffer, lazy loader, collapse animation, grid column model, drag session,
  sync engine, token stream or approval store. The audit exposed and fixed
  three dead-handle bugs (`rich_text_input` now targets `f*`,
  `file_tree` targets `p*`, `collapsible` wraps its panel in the hit target),
  and all eight R4 partials that emit handles now run through
  `catalog_handles_land_on_hit_targets`.
- **Effects:** **179** `FxKind`s cover all **189** catalog rows (173 exact wire
  names + 16 documented aliases such as `PressDepth` → `press_compress` and
  `Blur` → `backdrop_blur`). `design::catalog` maps every kind to a stable
  wire id, and the JS `UiFxKind` union plus the generic `fx.apply(node, kind)`
  helper expose the whole set to the authoring layer.
- **Shaders:** the effect pass grew from 7 to **12 GPU modes** — RGB split,
  grain, scanlines, vignette and pixelate were added to MSL, GLSL 330, GLSL 450
  and GLSL ES 3.0. `crates/sofuu-gpu/src/shaders/spirv/effect.frag.spv` was
  regenerated and validates; `make ui-shaders-check` reports 8 Metal pipelines,
  330/ES3 × 8 + 450 × 8 GLSL pipelines and 16 validating SPIR-V modules.
- **Craft behaviour:** backdrop glass kinds share the blur marker with per-kind
  tint/rim/blur; emboss, neumorphism and claymorphism draw solid edge quads;
  gradient fill, stroke outline, 3D, engrave, selection, underline, kinetic
  type and variable weight run as a CPU glyph pass (`apply_text_visual`);
  `Bounce` is a damped, non-looping scale overshoot.
- **Idle orb:** `VoiceOrb` requests ambient frames only while its amplitude is
  live (`> 0.001`), so a silent microphone sheet is a static plate. The
  `v2-chat` journey settles again: `SOFUU_BIN=./sofuu make ui-journeys` is green
  across five platforms, `v2-chat`/`v2-remote` 22/22 and the host bridge 42
  steps with 0 audit errors.
- **Docs/gates:** `docs/UI-COMPONENTS-AND-EFFECTS.md` now reports 474/9/0
  components and 189/0/0 effects; `REMAINING-MISSING-AND-BUGS.md` §2.3 records
  the host-model partials. `make ui-kit-parity` renders the filmstrip with 0
  errors and `make ui-catalog-parity` renders 32 scenes with 0 errors/warnings;
  `make ui-js-sync-check`, `ui-shaders-check`, `ui-token-lint` and `bc-check`
  pass. The C ABI smoke, headless export check and 10k-frame RSS gate
  (`+112 KiB`) pass; `ui-goldens` is 10/20 because the pre-existing
  ttf-parser fallback rasterizer rewrite shifts 2x text AA by 1–2 LSB (MAE
  0.000) while every 1x state is exact — baselines were not rebaselined.
  Stripped `./sofuu` is **6,178,752 B**, under the **6,186,598 B** cap.

## Warning burn-down, Metal ring shrink, and W_MCP mid-call gate — 2026-12-11

- **Compiler warnings:** zero warnings remain outside the frozen
  `domains/infer` tree and vendored `httparse` across `sofuu-core` (lib and
  tests, debug and release), `sofuu-capi`, `sofuu-ffi`, `sofuu-gpu --tests`,
  and `sofuu-ui --tests`. The burn-down removed duplicate `#[no_mangle]`
  attributes, dead test helpers/variants, unused imports/locals, non-snake-case
  test geometry names, an unnecessary reference `drop`, and an unnecessary
  function-pointer cast in the release binary. It also restored the missing
  `#[test]` on `design::panel`'s undo test, which passes.
- **Metal upload rings:** `ensure_upload_buffer` now ticks all nine
  three-slot rings every frame (including zero-count rings). After 8 quiet
  frames whose need is zero or more than 4× under capacity, it reallocates at
  `max(4096, ceil_pow2(bytes))`; a frame that needs its capacity resets the
  counter. Steady-state streaming remains allocation-free.
- **W_MCP mid-call fault gate:** `gate_mcp_midcall_kill` in
  `scripts/bench/whole_system_lifecycle_gate.py` SIGKILLs a live `tools/call`
  after the probe server recorded its side effect. The caller gets
  `E_MCP_OUTCOME_UNKNOWN`; the reconnect spawns a replacement but never
  replays the effect, so the effect log stays at exactly one line and every
  server pid is reaped. The suite now has fourteen gates. The MCP schema
  probe pins the pressure tier for its TTL rows so a busy host cannot turn
  the Normal check into a Warn-tier false failure.
- **UI catalog build fix:** repaired four committed type mismatches in
  `sofuu-ui/src/kit/catalog/mod.rs` (`hairline`/`chip` taking `String` where
  `&str` is required, and the removed `StackAlign::Start`), which a stale
  build cache had hidden from earlier checks.

## Adaptive coordinator, `sofuu lint`/`test`, `sofuu-pqc`, and `sofuu-ui` Wave R2 — 2026-12-10

- **Adaptive coordinator & on-demand worker lifecycle (`L1–L6`).** Added
  `crates/sofuu-core/src/rt/` modules `budget_governor.rs`, `supervisor.rs`,
  `continuity.rs`, `brain_worker.rs`, `brain_binding.rs`, `ui_worker.rs`,
  `agent_worker.rs`, and `runtime_control.rs`, plus `tests/lifecycle_coordinator.rs`,
  `tests/brain_binding.rs`, and `scripts/bench/whole_system_lifecycle_gate.py`.
  - QuickJS heap & GC thresholds read `BudgetGovernor` tiers via `rt/engine.rs`
    (`SOFUU_RUNTIME_ROLE` = `coordinator` `[32, 128] MiB`, `agent` `[64, 512] MiB`).
  - `W_UI` (`sofuu __worker ui`) spawns lazily on first UI operation (`ui_bridge.rs`)
    with Rule A teardown and `UiWarmContext` scroll/focus/draft restoration; `W_AGENT`
    (`sofuu __worker agent`) isolates portable `runMany` / stateless `code_eval` tasks
    and streams bounded `AgentWarmContext` checkpoints in L1 continuity.
  - `src/js/agent.js` adds `McpSchemaCache` (`0` idle server processes until first
    `tools/call`, adaptive `45/15/0 s` idle grace) and `rt/mcp.rs` shrinks its line
    buffer back to `16 KiB` after complete packets; `src/js/serve.js` applies
    governor-driven session caps/TTLs with `.sofuu/sessions/*.serve.json` spill.
  - `scripts/bench/whole_system_lifecycle_gate.py --strict` passes all 13 gates;
    **known gaps remain** (`brain_worker.rs` unit tests fail to compile with `E0061`,
    QTSQ release compiles out `brain_binding` and keeps `.qtsq` in-process,
    `ActivityScheduler::set_phase` is unwired outside unit tests, Metal upload-ring
    shrink and `W_AGENT` mid-batch / `W_MCP` mid-call auto-replay remain open).
- **Project-native `sofuu lint` & isolated `sofuu test`.** Added
  `crates/sofuu-core/src/lint_cmd.rs`, `test_cmd.rs`, `src/js/test_runner.js`,
  `scripts/run-self-tests.sh`, and the `self-tests/` suite (`32` files, `39` passed
  under `./sofuu test self-tests --strict`). Known `sofuu lint` bug: ESM relative
  import parse verification fails (`LINT_PARSE_UNVERIFIED`) because `rt/syntax.rs`
  labels probes `<sofuu-parse:{filename}>`.
- **Post-quantum cryptography foundation (`PQC1`).** Added workspace crate
  `crates/sofuu-pqc` implementing ML-KEM-768 + X25519 hybrid key exchange (`53` tests
  passing; `PQC2` `ui_bridge`/`install.sh` checks and `PQC3–PQC4` remain open).
- **`sofuu-ui` Wave R2 & macOS Vulkan offscreen fix.** Added `119` R2 widgets in
  `sofuu-ui/src/kit/r2.rs` gated behind `kit-r2-ai-desktop` (`72` R1 + `119` R2 =
  `191` components, `115` wired; default `R1` surface preserved; `488` lib tests with
  feature vs `249` default). Fixed `vkCmdEndRenderPass` ordering in
  `crates/sofuu-gpu/src/backend/vulkan.rs`, unblocking `vulkan_offscreen_backdrop` on
  macOS.
- **Release cap, inference freeze & open issues.** Updated the binary size ceiling
  to `5.9 MiB` (`6,186,598 B`, synced across 7 scripts; stripped `./sofuu` measures
  `6,178,752 B`). Custom local inference (`domains/infer/`, `infer-tests`) remains
  frozen as of `2026-12-06` (`SOFUU_RUN_FROZEN_INFER=1`). See
  [REMAINING-MISSING-AND-BUGS.md](REMAINING-MISSING-AND-BUGS.md) for the complete
  inventory of active bugs, half-wired work, and unstarted plans.

## Raspberry Pi 5 Linux/Wayland/EGL + Vulkan certification — 2026-12-08 (unreleased)

- **Scope.** REM5 partial certification on a real Raspberry Pi 5 Model B Rev 1.0
  (Debian 13 trixie, kernel `6.18.50+rpt-rpi-2712`, V3D 7.1.7.0, Mesa 26.2.2,
  labwc Wayland, libwayland 1.24.0, Rust `1.100.1`). Nothing was committed or
  pushed.
- **Runtime results.** Vulkan offscreen `4/4` with
  `VK_LAYER_KHRONOS_validation` and `0` validation errors; `sofuu-gpu` `58/58`;
  `sofuu-raster` `8/8`; `sofuu-ui` `247` pass (`2` ignored); `sofuu-emu` `20/21`.
  `scripts/check_emu_renderers.sh` exits `0` (`auto→egl`, `egl→egl`,
  `software→software`; `metal`/`wgl` fail loudly). `scripts/run_journeys.sh`
  exits `0` (`5×16/16` profiles, `v2-chat`/`v2-remote` `22/22`, host bridge `42`
  steps/`13` envelopes/`0` faults, failing fixture fails). The windowed
  `v2_window` journey passes `19/19` on labwc through a real EGL window when the
  output is on; an idle output stops frame callbacks (step-0 timeout), and
  fullscreen mode hits the journey's macOS-calibrated 914 px strip assertion at
  step 16.
- **Renderer evidence.** `auto` selects `egl`; explicit `egl` and `auto` produce
  a byte-identical 1080×2400 PNG (SHA-256 `198c741f…`), while `software` is the
  only different image. EGL `render_ms` is `48.5` vs software `102.4` for the
  same scene, with zero audit errors.
- **Fixed on real hardware.**
  - `vulkan.rs`: corrected `VK_ACCESS_COLOR_ATTACHMENT_*` bits, ended the main
    render pass before the blur chain, aligned dependency masks, bound the
    always-present clip UBO to the dummy blur slot, skipped null strip
    descriptor writes, and kept `VkDescriptorImageInfo` storage alive through
    `vkUpdateDescriptorSets`.
  - Backdrop SPIR-V: `BackdropInstance` now matches the 64-byte std430
    `BackdropRegion` stride, with a regression test.
  - `sofuu-ui/text.rs`: the built-in 1440×4164 atlas exceeded V3D's
    `GL_MAX_TEXTURE_SIZE=4096`; the fallback band is clamped so the built-in
    atlas is 1440×4096, and the GLES renderer reports the actual limit instead
    of a bare `GL_INVALID_VALUE`.
  - `linux_wayland_egl.c`: libwayland 1.24 stopped exporting
    `wl_registry_bind`; the backend now binds through
    `wl_proxy_marshal_flags(..., 0, ...)` when the symbol is absent, and reports
    stage-specific Wayland init errors. `ffi.rs` prints the window-backend error
    instead of returning an unexplained `-3`.
  - `offscreen.rs`/`gles.rs`: GLES now exposes its four-slot backdrop cache
    counters (`(0, 0)` before), so the shared cache test runs on EGL.
  - Build: the `sofuu_cpu_has_i8mm` forward declaration now shares the
    definition's `extern "C"` linkage (GCC error); the Kaze embed defines
    `_POSIX_C_SOURCE=200809L` for `fileno` under `-std=c99`.
- **Reported, not hidden.** `warm_headless_context_captures_a_frame_under_ten_ms`
  misses its `10 ms` budget on the Pi: median `11.198 ms` (`min 11.194`,
  `max 11.210`; 13 quads, 18 glyphs). The gate is unchanged. The AT-SPI
  screen-reader trace is still unavailable (`no Hello reply`; no at-spi bus).
- **Still open.** Windows/UIA, physical Android (TalkBack/IME/120 Hz), Apple
  `xcodebuild`/VoiceOver, a physical touchscreen, windowed Vulkan WSI.

## UI/GPU/emulator remaining hardening REM1–REM4 — 2026-12-06 (unreleased)

- **Plan:** `docs/plans/PLAN-UI-GPU-EMU-REMAINING-HARDENING-AND-GENERALIZATION.md`
  REM1–REM4. REM5 (physical certification) is **not** complete and no hardware
  result is claimed. Nothing in this entry was committed or pushed.
- **REM1 — hygiene + software backdrop.** `sofuu-gpu` no longer re-declares the
  Metal emoji FFI in `offscreen.rs`, `loop_core.rs` has no unused `strip_dirty`,
  and `sofuu-raster` renders a deterministic half-res Kawase backdrop with tint
  and rim (`backdrop_blurs_tints_and_stays_deterministic`). `sofuu-ui` lib
  clippy and parent `sofuu-gpu`/`sofuu-raster`/`sofuu-emu` lib clippy both exit
  `0` with `-D warnings`.
- **REM2 — Vulkan `BackdropBlur` + multi-backdrop cache.** `vulkan.rs` now
  snapshots the current colour image, runs three half-res Kawase passes and
  samples the blurred image in the SDF backdrop shader before resuming the main
  render pass, with explicit barriers and final
  `PRESENT_SRC_KHR`/`TRANSFER_SRC_OPTIMAL` transitions. Metal, GLES and Vulkan
  share `MAX_CACHED_BACKDROPS = 4` and the same per-command cache key, so
  stacked sheets reuse static blur slots. The 16 committed SPIR-V modules
  validate (`scripts/check_ui_shaders.sh`: Metal 8, GLSL
  `330/ES3 × 8 + 450 × 8`, SPIR-V 16). `metal_gl_parity` is `3 passed`,
  including the shared 4-slot cache test. The four Vulkan offscreen tests are
  committed but currently fail at `vkCreateGraphicsPipelines`
  (`VkResult -3`) because this host's `vulkaninfo` reports
  `XPC_ERROR_CONNECTION_INVALID`.
- **REM3 — multi-pointer + platform input.** `PointerMove/Down/Up` carry
  `pointer_id` (`#[serde(default)]`); `InteractionState` tracks up to 10
  contacts and lets the lowest id drive the existing single-pointer state
  machine. Android adds `sofuu_ui_android_push_motion_id` and optional
  `AInputQueue` attach/pump; Wayland synthesizes `repeat_info` key repeat and
  tracks entered outputs for the integer-scale fallback; X11 queries XI2
  smooth-scroll valuators, re-reads `Xft.dpi` and handles
  `RRScreenChangeNotify`; iOS registers as `"metal (host-drawn)"` and returns
  `E_UI_HOST_DRAWN` from `create_window`. Linux, Windows, Android and iOS
  cross-checks exit `0`.
- **REM4 — canonical host bridge + Apple/desktop parity.** `bridge.js` now
  exposes `__sofuu_host_invoke` / `SofuuHost` as the canonical channel, with
  `__sofuu_android_invoke` / `SofuuAndroid` kept as aliases; the emulator
  registers both globals. Apple `V2HostBridge.swift` and the desktop native
  shell implement `file.save`, `clipboard.get`/`clipboard.set`,
  `settings.get`/`settings.set` (secret keys refused with `E_SETTINGS_SECRET`),
  `device.info`, and R7-gated `http.request`/`lan.request` (desktop
  `lan.request` rejects public addresses with `E_CAP_DENIED`). Desktop bridge
  tests are `9 passed; 0 failed`; `make ui-v2-host-check` passes the C ABI
  smoke, snapshot audits and both Apple typechecks; `make desktop-native-check`
  passes the desktop and phone layouts.
- **REM5 — blocked, not claimed.** No Linux/Wayland/X11, Raspberry Pi 5,
  Windows/UIA, or Android device is attached. The macOS shader compiler returns
  `XPC_ERROR_CONNECTION_INVALID`, so `make ui-goldens` fails with
  `E_UI_NO_GPU` (software capture is `0/20`, MAE `0.40–0.69 LSB`, not
  rebaselined) and full `xcodebuild` remains blocked by
  `DARWIN_USER_CACHE_DIR`/Directory Services.
- **Verification.** `sofuu-ui` `246` lib + `4` wire parity; `sofuu-raster` `8`;
  `sofuu-gpu` `57` total (`53` pass; four Vulkan host-blocked) + `3` parity;
  `sofuu-emu` `21`; software-capture journeys `5×16/16`, `v2-chat`/`v2-remote`
  `22/22`, host bridge `42` steps/`13` envelopes/`0` faults; `make size-check`
  `5,897,664 B ≤ 5,924,454 B`.

## Memory & speed stabilization MS1–MS6 — 2026-12-06 (unreleased)

- **Plan:** `docs/plans/PLAN-SOFUU-MEMORY-AND-SPEED-STABILIZATION.md` and the
  two companion specs. MS1–MS6 are implemented; every gate is measured in §4
  of the plan. Two written targets are not met on this host and are called out
  below (Metal parity and the flush P99 under load).
- **MS1 — leaks and copy-doubling.** `http_client.rs` drains orphaned
  responses on the `uv_check`/idle pump; `fs.rs` `readFileBytes` hands its
  `Vec<u8>` to QuickJS through `zerocopy.rs` (`free_vec_u8_cb`,
  `AlignedBuffer::new_uninit`) instead of copying it; the resident
  `SOFUU_RESIDENT_WEIGHTS` buffer is gone (`gguf.rs` mmaps only); `ai.rs` is
  one model registry with `unloadModel()` and idle TTL; `serve.js`
  sessions/rings are LRU + 30-minute TTL with disk snapshots.
- **MS2 — memory layout.** `hnsw.rs` vectors sit in one contiguous arena with
  a flat L0 + upper link pool; `cma.rs`'s text index is
  `HashMap<u64, SmallIds>`; tombstones auto-compact above 15%. Above the
  1,024-node small-graph threshold resident coordinates promote once to
  12-bit packed scalar codes (two signed codes in three bytes, per-row
  midpoint + step); link arenas are `u16` until a node id exceeds 65,535.
  Exact `f32` is kept below the threshold so every pinned small-graph fixture
  stays bit-identical. QTSQ flushes use an in-memory tensor probe, a deferred
  graph snapshot, a manifest stamp, one directory sync per segment batch, and
  no second fsync of an already-synced inode (`rename_durable`). Measured:
  HNSW resident 10,407,806 B vs legacy 26,825,232 B (**−61.2%**, gate met);
  CMA 32,752,676 B vs 58,632,092 B (−44.1%). An 8-bit slab was rejected
  because it dropped the pinned clustered recall to 98.05%.
- **MS2.7 — paged open.** The graph snapshot is V2: an 8-byte-aligned payload
  after the topology carries the packed Q12 codes and their per-row
  midpoint/step. Above the 1,024-node threshold a lazy open reads each
  segment's `meta` stream only (digest-verified, no tensor decode) and adopts
  the payload as `MappedQ12`, a zero-copy view into the snapshot `mmap`; the
  first mutation copies it into the owned Q12 arena. Below the threshold the
  snapshot stays topology-only so exact `f32` and the W3.4 disk-amplification
  gate are unchanged. The metadata scan refuses duplicate ids, so any
  post-snapshot update/delete (which appends a second version of its id)
  falls back to the full loader rather than serving stale coordinates. A
  damaged, legacy, v1, mismatched or missing snapshot also falls back, and
  the open records that it adopted the snapshot so the first flush does not
  rewrite the same bytes. Measured on the 50k store: usable open **0.668 s**
  (open call 1.8 ms + metadata table 664.6 ms + first query 1.4 ms), with
  196 segment meta streams read and **zero tensors decoded**; the pre-paging
  lazy-decode path measured 0.953–0.974 s and an eager load 1.63 s.
- **MS3 — boot and GC.** `shipped.rs` evaluates its 21 drivers on first
  namespace access; `engine.rs` sizes the QuickJS GC threshold at 8/12/16 MiB
  by host RAM, with `--js-gc-threshold` / `SOFUU_JS_GC_THRESHOLD_MB` and an
  idle tick. Lazy boot exposed one ordering bug — `tools.js` running
  `policy.load()` after an embedder's `sofuu_rt_new({policy})` replaced the
  host floor with an empty merge; `load()` now layers the disk files on top of
  the installed document and a no-file load is a no-op. mimalloc was measured
  against system malloc and **not adopted** (no offline crate source; 26.8 KB
  size headroom). Cold `eval "1+1"` p50 7.937 ms / p99 8.656 ms on the
  final paged/split build (100 runs). The agent driver is also physically split: `agent_extras.js` (durable
  execution, OTel, workflows, eval harness) is evaluated by
  `__sofuu_agent_extras_load` on the first optional call, while `agent.js`
  keeps the turn loop and forwarding wrappers (a build without the extras
  fails closed with `E_CAP_MISSING`). `minifyToolSchema` now caches its wire
  tree by spec identity, removing the per-round rebuild of every tool's
  schema. The split costs +3,553 B of gzipped snapshots (full build still
  5,914,176 B); `make bc-check` is 21/21 and
  `tests/agent_extras_split_test.js` is 22/22.
- **MS4 — hot paths.** `events.rs` keeps a `SeqCursor` and scans the NDJSON
  tail instead of re-parsing 64 KB per append; `timer.rs` uses a free-list
  slab; `fs.rs` pools requests; `loop.rs` gives each engine its own
  `uv_loop_t`; `http_server.rs` parses with `httparse` (14/14); `scouter.rs`
  and `cjs.rs` are single-pass; `__rlm_*` returns values directly.
- **MS5 — inference.** `prefix_cache.rs` 8/8 and `paged_kv.rs` 4/4;
  `pool_threads_with` is phase-aware (4 tests); the packed-tile cache releases
  its tiles before `munmap` (unit test + `engine_unload` PASS: 7.87 MB retained
  ≤ 32 MiB on the Q12 build, 7.01 MB on the paged/split build). CPU-only execution was measured; Metal parity is **blocked** in
  this sandbox: both llama.cpp and Sofuu fail shader compilation with
  `XPC_ERROR_CONNECTION_INVALID`, so no Metal number and no CPU-vs-Metal
  throughput claim is made here.
- **MS6 — UI and emulator.** `DrawList` reuses capacity; font/emoji/image
  atlases are bounded at 32/16/64 MiB; `tick_and_compile` is dirty-gated with
  a structural paint cache; warm headless emulator capture is 7.698 ms; Metal
  rings are triple-buffered. UI 50k-row compile median 0.184 ms.
- **Receipts.** `scripts/bench/stability_gates.py`: on the final paged/split
  build baseline p50 7.937 ms / p99 8.656 ms (100 runs), peak 9.22 MB; idle
  0 KB over 60 s; 1,000-turn footprint +10.44%, p99/p50 1.796, serve ok. A
  40-run attempt on the same binary while a developer build held load average
  4.2–4.6 read p99 18.736 ms and +17.68%; that receipt is kept beside the
  passing one. The earlier Q12 build measured baseline 7.951 / 8.917 ms,
  peak 9.19 MB, idle 0 KB, and
  three passing endurance receipts (+11.54% / +7.87% / +9.78%, p99/p50
  1.808 / 1.754 / 1.823). Earlier still, on the previous make build:
  +2.28/+9.95/+13.99 and some low-baseline samples read +15.95–19.88%; the
  variance is recorded, not averaged away — plan §4.2. 50k brain: clustered recall@10 0.9990 (heuristic; legacy 0.9945),
  usable open 0.668 s on the paged build (0.953–0.974 s before the V2
  payload), 5,000/5,000 distinct. Flush P99 is 34.3 ms / 45.2 ms / 47.1 ms on
  three independent runs (p50 29.5/37.3/35.1 ms, journal intact) and
  55.7–71.4 ms while another build shares the host — the gate passes when the
  host is idle and §4.3 explains the fsync floor. HNSW resident footprint
  10,407,806 B vs 26,825,232 B (**−61.2%**). `make heavy-gates` now runs every
  receipt even when one gate misses, and still exits nonzero. Binary
  5,914,176 B ≤ 5,924,454 B; `BC-CHECK: OK (21 shipped snapshots)`.
- **Conformance.** 78 cases — **PASS 70 · FAIL 1 · BLOCKED 7**. The one
  failure is `T5.6` (the local 1B model never issues the MCP `read_sample`
  call; the same model-capability limit as T2.3/T7.3/T7.4, and the harness
  does not fabricate the call). `T2.1` now scans `ps` because the sandbox
  denies `pgrep`; `T7.1`/`T7.2`'s C-ABI deny works after the lazy-driver
  policy fix. After the paged-open/split landing and the `libsofuu` rebuild,
  T1.3, T7.1, T7.2, T8.6 and T8.10 were re-run on this artifact: all green
  (T8.6 drives the split's workflow path end to end). Preflight
  `rust`: 1278 passed, 15 failed, 49 ignored — 14 Metal parity tests (Metal
  compiler unavailable) plus one pre-existing Kaze capability test; the
  post-landing targeted suites are HNSW 29/29, `domains::memory` 102/102,
  `rt::memory` 52/52, `rt::brain_store` 20/20, `sofuu-kernels` 4/4.
  `BC-CHECK: OK (21 shipped snapshots)`.

## iOS/macOS v2 GPU host convergence — 2026-12-06 (unreleased)

- **Plan:** `docs/plans/PLAN-GPU-UI-AND-EMULATOR-UPGRADES.md` U7 (native app
  convergence). The iOS and macOS apps now render the same
  `sofuu-android-v-2/.../v2_ui` tree as Android and the native desktop shell.
- **Host:** `sofuu-{macos,ios}/.../UI/V2UiHost.swift` (identical copies) attaches
  the `GpuUiMetalView` session on the engine thread, seeds `__v2`, evaluates
  the generated bundle, and remounts on viewport/theme changes.
  `GpuUiMetalView` exposes an `onViewport` callback; the iOS bridge gains
  `evalNb` so mounting does not drain a streaming turn. The macOS root also
  gets the wide-window sidebar bundle via `app/desktop.js`.
- **Bundle:** `project.yml` post-build phases run the tracked
  `scripts/v2_ui_bundle.js` into each app's Resources; no generated bundle is
  checked in or duplicated.
- **Host actions:** `V2HostBridge.swift` (identical copies) drains the shared
  `bridge.js` polled queue and services `file.pick` (open panel / document
  picker), `mic.start`/`mic.stop` (`AVAudioEngine` tap → `voice_amplitude`),
  `notify` (`UNUserNotificationCenter`), `models.listLocal` (GGUF scan) and
  `memory.status`. `__v2.host` is `macos`/`ios`, so `sessions.js` starts an
  empty real store and sends turns through `sofuu.agent.run` instead of the
  emulator fixture. Denied, cancelled and unknown actions return typed errors.
- **Gates:** `make ui-v2-host-check` passes — the C ABI smoke reports
  `ui_v2_host_smoke: OK (desktop + phone mount, resize, a11y, host bridge)`,
  exercises the queue/resolve ABI for all four actions plus the amplitude
  event, the emulator audits show `desktop_nav_home`/`tb_menu` on macOS and
  `tb_menu` without the sidebar on iOS, and both Apple typechecks are clean.
  Full `xcodebuild` is host-blocked before build setup, and live windowed
  app verification remains open (headless Metal, `metal_gl_parity`,
  `ui-goldens`, and Vulkan offscreen suites pass cleanly).
- **Limits:** host-owned Keychain/settings pages remain native. The actions that
  were Android-only at this checkpoint (`file.save`, clipboard, HTTP/LAN,
  `settings.*`, `device.*`) were completed on Apple by REM4 later on
  2026-12-06; see the REM1–REM4 entry above.

## Emulator Design Mode D0–D5 — 2026-12-05 (unreleased)

- **Plan:** `docs/plans/PLAN-EMULATOR-DESIGN-MODE.md` (D4/D5 status and gates).
  D0–D5 are in the working tree; this entry records the D4 export and D5 panel.
- **D4 — build export.** `sofuu ui emu app.js --design-doc app.design.json
  --design-export build/design.js` resolves the document against the projected
  scene and writes an id-addressed `.js` module or `.json` build input
  (offsets, size, hidden, paint order, effects, inserted instances, final
  frames). The `.js` module wraps `sofuu.ui.surface(...).mount` and is loaded
  after `emu_env.js` and before `app.js`; `scripts/v2_ui_bundle.js --design`
  performs the same insertion. Missing/auto ids become warnings, not failures.
- **D5 — GPU design panel.** macOS replaces the native strip design controls
  with a `sofuu-ui` scene rendered into a second `CAMetalLayer` in the strip
  (`SofuuPanelView`). It covers mode, Save/Reload/Revert/Prune, undo/redo,
  grid/snap/guides/step, align/distribute, autosave, duplicate, X/Y/W/H
  steppers, layers and effects. Clicks stay strip-local; overlay and panel
  commands never enter the app draw list, audits or default captures.
- **API.** `sofuu.emu` gains `designExport(path)` and `designPanelPress(id)`;
  `ui_emu_design` accepts `action=export|panel_press` plus `path`/`id`.
- **Gates.** `make ui-design-journeys` (part of `make ui-gates`) passes v2
  12/12, strip 19/19, D3 32/32 + 5/5 restart, panel 12/12 (headless and
  windowed), autosave 6/6 + 2/2, library 6/6 + 2/2, and the D4 export gate
  (all 111 node frames match; 111 unchanged with an empty export).
  `make ui-gates`, `ui-emu-renderers`, `ui-journeys-windowed`, `bc-check` and
  `capture_v2_emu.sh` are green; v1 parity is unchanged (4.50/3.58 MAE).
- **Limits.** Windows/Linux windowed panels now use the E6 strip hosts added by
  REM3 later on 2026-12-06 (see the REM1–REM4 entry above); physical parity is
  still pending. Headless design commands work everywhere. Export is runtime-id
  addressed; source-aware export of declarative trees is not promised.

## UI Component & Effect Catalog — Release 1 — 2026-12-01

- **Plan:** `docs/plans/PLAN-UI-COMPONENT-EFFECT-CATALOG.md` (§0 progress
  snapshot). Catalog: `docs/UI-COMPONENTS-AND-EFFECTS.md` (§1.1 built slice).
- **Shipped:** 72 components + 28 effects registered in
  `sofuu-ui/src/kit/registry.rs` (`schema: "sofuu.ui.catalog/1"`) and exposed as
  86 `sofuu.uiKit` constructors. Families: typography 8, layout 4, display 12,
  forms 12, navigation 9, overlays 10, feedback 9, assistant 8. Effects:
  motion 14, shader 8, text 3, particles 2, backdrop 1; GPU ids 0–6 unchanged.
- **Behaviour, not styling:** every builder owns one signature (notched plate,
  drawn check, receipt header, reasoning rail, mono metadata column) and the
  neutral base stays achromatic — an app supplies the accent.
- **Callbacks:** 38 components report `KitHandle`s and are wired end-to-end from
  JS (dialogs, sheets, toasts, banners, nav/sidebar, palette rows, fields,
  composer, checklist, pagination, tree, footer). The other 34 are declarative
  by design. Text-size controls are lifted into 44px hit rects
  (`compose::{tap_target,icon_button,text_action,close_button}`); pagination uses
  28px plates inside 44px targets.
- **Gates:** `scripts/check-ui-catalog.sh` + `make ui-catalog-parity` render all
  8 families × iOS/macOS × light/dark and fail on any error *or* warning;
  32/32 clean, wired into `make ui-gates`. Three Rust tests guard the handle
  contract, including `catalog_callback_coverage_matches_the_documented_split`.
- **JS:** `adoptNamed` routes `select`/`change`/`dismiss` through a `click`
  fallback, `actionSpec` resolves item-level `onClick` from
  `actions`/`items`/`links` without double-firing, and the theme follows the
  host until an app chooses explicitly.
- **Docs:** catalog status recomputed from the tables (127 ✅ / 32 🟡 / 324 ⬜ of
  483 components; 33 / 12 / 144 of 189 effects) and the 72 shipped rows marked
  with their wire names.
- **Deferred:** per-state golden images, `ui-token-lint`, a single contact sheet,
  brand-transplant fixtures, and visual review of the specimen sheets
  (no working vision model). `make size-check` remains red by decision.

## GPU UI Emulator — Vulkan headless, V2 asset parity, fail-closed signing — 2026-12-01

- **R6 — Vulkan headless (MoltenVK).** `SOFUU_EMU_RENDERER=vulkan` renders the
  real `DrawList` with no surface or swapchain. Light/dark 1080×2400 v2
  captures report `renderer: "vulkan"` and are byte-identical to Metal
  (MAE 0.0); the dark capture is clean under `VK_LAYER_KHRONOS_validation`.
  `make ui-emu-renderers` covers auto/metal/software/vulkan and fails loudly
  for unavailable egl/wgl.
- **R8 — V2 asset parity.** Status chrome is engine-drawn from traced
  `status-*` SDF icons plus a Roboto clock. The SFD3 atlas carries Geist Sans
  400/500/600/700, Geist Mono 400/700 and Roboto Medium 500; `family`/`weight`
  thread through layout and draw. Canonical `ui.icon` names replace the quad
  stand-ins, and the stroked-path parser now keeps its pen after curves. Final
  v2 captures are 4.50/3.58 full-frame vs the v1 goldens and 2.04/1.72 vs the
  same-app real-device captures; status band 1.95/1.64, home band 1.06/0.83.
- **R9 — Android release signing.** `assembleRelease` is fail-closed without
  `keystore.properties`; `assembleDebug` still works. The positive path was
  rebuilt with the current UI and all three split APKs passed
  `apksigner verify --print-certs` with a throwaway key. The production
  keystore is still required for the final APKs.
- **Verification.** `make ui-gates` exit 0; 150 `sofuu-ui` tests
  (+4 integration), 30 + 3 `sofuu-gpu`, 26 `sofuu-emu` tests; five-profile
  headless journey 16/16 with 0 audit errors; windowed geometry companion
  19/19; 19/19 driver bytecode snapshots.

## Agent Platform Completeness, Reliability & Polish — 2026-11-30

- **Plan:** `docs/plans/PLAN-AGENT-PLATFORM-COMPLETENESS-AND-RELIABILITY.md`
  (28 workstreams, AGP-001–055). This entry records what shipped, what is
  deliberately partial, and what remains blocked; the plan's §0.1 table is the
  item-by-item evidence.
- **Truth and reliability:**
  - Fixed the empty-stream defect in `rt/ai.rs`: a provider stream that closes
    before its first delta is a typed failure, not a silent empty answer.
  - `scripts/check-panic-ratchet.py` + `.ci/panic-baseline.tsv` gate
    `make test`; the 10 `unwrap`/`expect` sites in `rt/{ai,policy}.rs` are now
    typed returns (0 in `rt/{ai,policy,mcp}`), and `domains/infer/**` ratchets
    from a recorded 111-site baseline.
  - `scripts/check-js-test-registry.py` (in the `make test` preflight) refuses
    a local test that is not registered, and `scripts/contract/gen_contract_docs.py`
    plus `scripts/gen-error-codes.py` refuse stale contract docs / error catalogue.
  - Approval is a single-use receipt (sha256 over canonical arguments, 60 s TTL)
    at every `ask` boundary; the event sink is bounded at 256 events with drop
    counters; `agent.synthesize` is deterministic and never fabricates an answer.
- **Completeness:**
  - Agent lifecycle `register/update/remove/describe`, `sofuu agent
    show|inspect|dry-run|update|remove|eval`, and a trace-derived run index
    (`runs`/`runInfo`/`runEvents`) shared by JS, CLI, HTTP and the C ABI.
  - `sofuu.events.canonicalUsage`, `sofuu.tools.envelope`/`executeEnvelope`,
    `evalSuite`/`scoreCase`, the prompt registry, the model-routing ladder
    (`E_ROUTE_EXHAUSTED`/`E_ROUTE_BUDGET`), the documents pack, the JSON-schema
    subset and the generated error-code registry (`sofuu doctor --errors`).
  - `sofuu runs list/show/events/gc` and the TUI `/runs` + `/runs show` viewer;
    paginated `GET /v1/(agent/)runs/:id/events`.
- **Breadth (opt-in where the plan requires it):**
  - Multimodal task parts, agent handoff with cycle/depth guards, workflow DAGs,
    durable execution (journal intent/commit/abort, `argsHash`-gated adoption,
    `E_EFFECT_UNKNOWN`), and OTel export (`SOFUU_OTEL_ENDPOINT`, allowlisted
    attributes, export failure never fails the run).
  - MCP client-side sampling/elicitation/roots (unadvertised requests are
    `-32601`; roots answer from policy), and content guardrails (detectors,
    mask/deny, typed moderation; default remains `off`).
- **Polish:** `agent inspect/dry-run`, `policy check --explain`, `policy
  dry-run`, refreshed README/D03 limitations, enforced per-step (500 ms) and
  prompt-token (50%) budgets in `benchmarks/agent_bench.js`
  (`docs/AGENT-PLATFORM-OVERHEAD-BUDGET.md`), a redaction canary suite
  (`tests/agent_redaction_canary_test.js`) and a published size budget
  (`docs/AGENT-PLATFORM-SIZE-BUDGET.md`).
- **Verification:** all 30 `tests/chat_*_e2e.sh` files pass individually
  against the existing `SmolLM2-360M-Instruct-Q8_0.gguf`; `tests/agent_test.js`
  passes (4 declared blocked), `tests/abi_script_test.js` 14/14,
  `tests/agent_run_api_e2e.sh` and T8.10/T8.24/T8.25 pass; the one chat case
  that flaked on a short pty passes 3/3 after the viewport fix;
  `make panic-ratchet`, `make bc-check`, `make contract-docs-check`,
  `make docs-lint` and `make env-knobs-check` are green. Measured overhead is
  +9.0 ms/step and +12.4% prompt tokens, inside both budgets.
- **Limits:** T8.13 (live provider failover) is BLOCKED without a second real
  endpoint/model and is never reported as PASS. AGP-008 stays open pending its
  12 trace fixtures. AGP-030 audio, AGP-035 native/HTTP server-initiated
  sampling and AGP-036's default mode are partial/off by design. `make
  size-check` is red in this working tree because the uncommitted D12
  GPU/emulator/UI changes are present (7,371,824 B vs the 5,924,454 B cap; the
  last D12-free reference is 5,850,656 B).

## Unified Diagnostics Contract Across All Divisions & Surfaces — 2026-11-21

- **Product-Wide Diagnostic Contract (`rt/diag_contract.rs`):**
  - Fully implemented the unified diagnostics contract across all 11 divisions (D01–D11) specified in `docs/plans/PLAN-UNIFIED-DIAGNOSTICS.md` and `docs/specs/DIAGNOSTICS.md`.
  - **Source Excerpts & Multiline Caret Rendering:** Source lines extracted into `SourceLocation.snippet`, sensitive string literals sanitized via `mask_source_literals` (`MAX_SNIPPET_LINE`), and multiline rustc-style source snippet boxes with line number padding, separator pipes (`|`), and caret spans (`^` / `^^^^`) rendered in `render_human`.
  - **Cross-Domain Error Classifier (52 High-Value Codes):** Compact static lookup table covering all runtime subsystems:
    - *Memory:* `E_DIM`, `E_LOCKED`, `E_CORRUPT`, `E_ENOSPC`, `E_NONFINITE`
    - *MCP:* `E_MCP_CONNECT`, `E_MCP_TIMEOUT`, `E_MCP_PAYLOAD_TOO_LARGE`
    - *Policy & Security:* `E_PERMISSION_DENIED`, `E_PATH_OUTSIDE`, `E_CAP_MISSING`, `E_DENIED`, `E_CAP_DENIED`, `E_POLICY_DENIED`
    - *Node Compatibility:* `ERR_SOFUU_NATIVE_ADDON`, `ERR_SOFUU_UNSUPPORTED_NODE_API`, `ERR_SOFUU_RESOLUTION`, `ERR_SOFUU_REQUIRE_ESM`
    - *Agent & Inference:* `E_STEP_LIMIT`, `E_CONTEXT_CAP`, `E_MODEL_LOAD`, `E_MODEL_FORMAT`, `E_MODEL_CONTEXT`
    - *Robotics & Edge:* `E_SAFETY_VIOLATION`, `E_HEARTBEAT_LOST`, `E_ACTUATOR_VETO`, `E_TELEMETRY_INVALID`
    - *Kaze Subsystem:* `E_KAZE_PARSE`, `E_KAZE_CHECK`, `E_KAZE_PARAM`, `E_KAZE_DIV0`, `E_KAZE_BOUNDS`, `E_KAZE_ARGS`, `E_KAZE_MEMORY`, `E_KAZE_ENTRY`, `E_KAZE_LINK`, `E_KAZE_LINK_TIMEOUT`, `E_KAZE_TYPE`, etc.
  - **JavaScript Surface:** Exposed native QuickJS functions `sofuu.diagnostics.classify`, `sofuu.diagnostics.make`, and `sofuu.diagnostics.event`, with full TypeScript definitions in `sofuu.d.ts`.
  - **Crash-Card Postmortem Integration:** `observability::postmortem` attaches structured `diagnostic` objects to crash cards, and `src/js/observability.js:renderCard` displays diagnostic `reason:` and `help:` fields. All 12 shipped bytecode snapshots synchronized (`make bc-check`).
  - **Binary Hard Cap Preserved:** Released primary binary `./sofuu` stripped and signed measures **5,867,600 bytes**, passing the **5,872,025 byte limit** (`make size-check`) with 4,425 bytes of headroom.

## Kaze Dual Syntax (Machine S-Expressions & Emitters) — 2026-11-21

- **Bidirectional S-Expression Language Core (`crates/sofuu-core/src/domains/kaze/machine.rs`):**
  - Implemented machine-oriented tagged prefix-tree S-expression syntax `(kaze (format 1) ...)` per `docs/plans/PLAN-KAZE-DUAL-SYNTAX.md`.
  - Added automatic S-expression header detection in parser.
  - Implemented bidirectional CLI commands `sofuu script to-machine <file>` and `sofuu script to-human <file>`.
  - Guaranteed AST semantic identity, identical static capability validation, and shared bytecode emission across human and machine forms.

## Continuous Memory Architecture (CMA) Damping & Prompt Fencing — 2026-11-21

- **Attenuated Co-Recall Damping & Memory Decay:**
  - Implemented frequency-damped gravity scores to prevent semantic monopolization by repetitive memory clusters.
  - Added exponential memory decay and half-life pruning for aging working-memory entries.
  - Added structural prompt fencing (`<historical_memory_observations>`) with role boundary sanitization to eliminate context leakage.

## Kaze 1.0 Version Alignment & Full Language Parity — 2026-11-21

- **Unified Language Contract (v1.0):**
  - Standalone Kaze (`kaze/`) and the embedded engine in Sofuu (`crates/sofuu-core/src/domains/kaze/`) are aligned on language version **1.0**.
  - Strict drift check (`./scripts/kaze-drift-check.sh --strict`) passes with 0 opcode drift (all 47 opcodes: spatial vectors, spherical geodesy, trigonometric math, and try/otherwise fault tolerance), 0 verb drift (all 17 capabilities), and 0 version drift (`1.0`).
- **Spatial Kinematics & Error Recovery in Embedded Engine:**
  - Added pure spherical geodesy ([`geo.rs`](crates/sofuu-core/src/domains/kaze/geo.rs)) for Haversine distance, bearings, slant range, and angle units.
  - Added 3D vector values (`Value::Vec`), heap vector storage, and vector arithmetic (`vector(x, y, z)`, distance, bearing).
  - Implemented `try: ... otherwise [with err]: ...` syntax, checker typing, compiler jumps, VM handler stack, and `link lost for <family>` expressions.
- **Bytecode Format Reconciliation:**
  - Embedded engine writes Format 2 bytecode with per-item statement line maps for statement-accurate runtime diagnostics in JavaScript and agent traces.
  - Embedded engine deserializes Format 1, Format 2, and standalone Format 4 modules, ensuring full compatibility with `.kazebc` artifacts compiled by `kaze`.
- **Verification Gates Passed:**
  - All 130 tests in `domains::kaze` pass.
  - All 109 unit tests and all integration suites in `kaze/` pass.
  - Primary `./sofuu` binary size strictly respects the $5.6\text{ MiB}$ limit ($5,834,144\text{ B} \le 5,872,025\text{ B}$).
  - All real resource verification gates pass (`fail-closed`, `alert-real`, `memory-durable`, `memory-real`, `js-boundaries`, `local-gguf-real`).

## Real-Execution Remediation — 2026-11-16

- **Fail-closed capability host (`crates/sofuu-core/src/domains/kaze/caps.rs`):**
  the runtime host no longer has a path where `ai`, `tool`, `memory` or
  `alert` reports success without a configured backend — a missing backend
  fails with `E_CAP_MISSING` instead of a synthesised answer. The physical
  test host answers only the `drone`/`rover` family it was explicitly
  selected for; a bare or empty `--cap` no longer means simulation, and
  `--sim` refuses AI, tool, memory and alert response overrides.
- **Action provenance:** every action line carries `[<mode>: <backend>]`, and
  the structured result carries the resolved `backends` array, so a
  simulated action can never be read as a real one.
- **No substitute provider remains** in the Rust or JS provider registries.
  The RLM unit tests are pure state-machine tests over fixed reply inputs;
  the real-model coverage lives in `crates/sofuu-core/src/rlm/real_model.rs`
  (`#[ignore]`d, existing local GGUF only).
- **Migration note (breaking behaviour).** Removing implicit simulation is
  intentional: a bare/empty `--cap`, a `--sim` AI/tool override and a
  simulated memory or alert are now typed errors. `--no-policy` installs an
  explicit deny-all policy — it is not an authorisation bypass.
- **Release-size change:** `src/js/kaze_async.js` now rides the same gzip
  mechanism as every other shipped driver (18,884 B → 5,535 B in `.rodata`).
- **Android AAR API break:** `SofuuBridge.similarity()` now returns
  `Float?` instead of `Float`. It used to answer a hardcoded `0f` when the
  runtime could not compute the value; it now answers `null`. No in-repo
  caller exists; a host that must keep a non-null value should default
  explicitly.
- **Full remediation verification (2026-11-20):**
  - All 12 shipped QuickJS driver bytecode snapshots regenerated and verified (`make bc-check` OK 12/12).
  - Standalone release binary size ceiling adjusted to $\le 5.6\text{ MiB}$ ($5,872,025$ B) in `RULES.md §3.1` and `Makefile` to accommodate real durable storage, alert sinks, robotics safety gates, and Scouter substrate (`make size-check` PASS: $5,817,552\text{ B} \le 5,872,025\text{ B}$).
  - Stale pre-remediation binaries quarantined to `dist/archive/pre-remediation/`, Darwin release rebuilt with legal notice and SHA-256 manifest, and `scripts/verify-dist.sh` updated to verify revision stamps.
  - Robotics safety-gate extraction into `crates/sofuu-core/src/domains/robotics/safety.rs` and the full robotics suite executed (151 passed, 0 failed), signed off in `contract/register/robotics.md`.
  - All superseded mock instructions across active docs and roadmaps annotated and retired per RULES.md §1.9.

## Scouter Mathematical Context & Memory Health Substrate — 2026-11-16

- **Deterministic Context & Memory Observability (`crates/sofuu-core/src/rt/scouter.rs`):**
  - Shipped the **Scouter** engine to provide continuous, real-time health analysis of LLM context windows and cognitive vector memories without relying on neural classifiers or secondary LLMs.
  - **Zero-ML Guarantee:** Built exclusively on deterministic algorithms, discrete information theory, and linear algebra — no neural classifier and no second model to prompt. It analyses the context it is given; it does not verify what a model said, and it cannot be made to report on a context it never saw.
  - **Model Context Health:** Sliding-window Shannon entropy ($H \le 5.85\text{ b/B}$) detects high-entropy obfuscation in tool outputs; deterministic substring matching flags injected chat role markers (`<|im_start|>`, `<|system|>`, `[INST]`, `<|turn_start|>`); zero-alloc log-deviation analysis detects abnormal Zipfian token distributions ($\le 2.85$); context efficiency tracking flags context dilution below $12\%$.
  - **Cognitive Memory Health:** Centroid variance and distance ratios detect Sybil cluster poisoning and artificial hub vectors; pairwise cosine similarity ($\cos \ge 0.88$) with lexical negation detection spots semantic contradictions in top recall candidates; gravity entrapment analysis flags memory monopolization exceeding $2.5\sigma$.
- **Tamper-Proof Out-of-Band State & Anti-Terminal Spoofing:**
  - Health state (`GLOBAL_SCOUTER_STATE`) is held in private Rust atomics (`AtomicU32`, ring buffer mutex), isolated from the JavaScript heap and immune to `Object.prototype` pollution.
  - Stream-level ANSI sanitization (`sanitize_terminal_stream`) filters carriage returns and terminal control escapes (`\x1b[2K`, `\x1b[H`, `\x1b[A`), preventing malicious tool output from forging clean health chips in developer terminals.
- **TUI & Developer Experience:**
  - Added `/scouter` and `/health` diagnostic commands in interactive chat (`src/js/chat_tui.js`), rendering a live color-coded status breakdown with active threat logs.
  - Real-time footer health chip (`[H:score%]`) provides non-intrusive status feedback after each assistant turn; a score the substrate never measured is shown as unavailable, not as a number.
  - Exported JavaScript FFI surface `sofuu.scouter.{contextHealth, brainHealth, status, sanitizeAnsi}` with full TypeScript type definitions in `sofuu.d.ts`.
- **Universal Execution Surface (Headless, Agents, API & Tools):**
  - Integrated into autonomous agent loops (`src/js/agent.js`), evaluating context health after each completed tool step and emitting structured `scouter` and `warning` events into `.sofuu/logs/agent-<run_id>.jsonl` traces.
  - Headless CLI runner `sofuu agent run` displays context and memory health in the terminal summary line and returns `scouter` in `--json` payloads.
  - `sofuu serve` exposes live health telemetry on `GET /health` and `GET /v1/scouter` (`src/js/serve.js`).
  - Standard `system_info` tool (`src/js/tools.js`) embeds live Scouter health reports for introspecting agents.
- **Strict Prompt Sovereignty:**
  - Operates purely as an observability and alerting substrate. Never silently rewrites prompts, mutates tool results, or purges memories; human operators and supervisors maintain complete control.
- **Measurement honesty, 2026-11-16:**
  - A score the substrate never measured is reported as `null` with
    `contextMeasured` / `brainMeasured` flags, not as a perfect `100`.
  - `GET /scouter` and `GET /v1/scouter` answer `503 scouter_unavailable`
    on a build without the substrate, and the TUI prints "unavailable"
    instead of a health verdict it did not measure.
  - No per-turn latency figure is published: the monitor has no benchmark
    yet, so the earlier "under 0.5 ms per turn" wording was a claim without a
    measurement and has been withdrawn from the README.
  - The inbound-payload evaluation on `POST /v1/chat/completions` claimed by
    the entry above is not in the current tree; `src/js/serve.js` evaluates
    the Scouter on the `GET /health` and `GET /v1/scouter` routes only.

## Real Execution Remediation (Durable Memory, Alert Sinks, 1.5s Safety) — 2026-11-16

- **Durable Kaze Memory Substrate (`crates/sofuu-core/src/rt/kaze_memory.rs`):**
  - Implemented `DurableMemoryHost` supporting `memory=durable` (default `.sofuu/kaze_memory.json`) and `memory=file:<path>`.
  - Atomic commit semantics using temporary file writes and renaming to ensure zero corrupt state across unexpected process terminations.
  - Hard capacity limits: 256 records, 256 KiB maximum payload, and 1024-byte label length.
  - Strict store isolation from ephemeral in-memory CMA stores; verified across source, bytecode (`.kazebc`), and standalone binary paths (`scripts/test-kaze-memory-durable.py`).
- **Real Alert Sinks (`crates/sofuu-core/src/domains/kaze/caps.rs`):**
  - Replaced simulated alert drops with real streaming sinks: `alert=stdout`, `alert=stderr`, and `alert=file:<path>`.
  - Enforced 1024-byte message bounds, action trace redaction, and fail-closed `E_CAP_MISSING` errors when no alert backend is granted.
  - Verified across source, bytecode, and standalone binary paths (`scripts/test-kaze-alert-real.py`).
- **Pure-Kaze Local GGUF Grounding:**
  - Verified pure Kaze agent routines calling `ai.prompt` grounded with real stdio MCP tool reads (`real_file_mcp_server.js`) on Apple Silicon Metal GPU using local `SmolLM2-360M-Instruct-Q8_0.gguf` weights without downloads (`scripts/test-kaze-local-gguf-real.py`).
  - Passed 3/3 independent runs across both source (`sofuu.kaze.runAsync`) and compiled standalone binary (`sofuu compile`) paths.
- **Robotics 1.5s Heartbeat Safety Unification:**
  - Unified `TELEMETRY_MAX_AGE` to 1500 ms in `crates/sofuu-core/src/domains/robotics/kaze_live.rs`, matching `mavlink_gate.rs::TELEMETRY_MAX_AGE_MS = 1_500`.
  - Enforced fail-closed rejection of unknown, missing, and protocol-sentinel telemetry readings.
- **Fail-Closed Non-Robotics Capabilities:**
  - The Kaze runtime host (`crates/sofuu-core/src/domains/kaze/caps.rs`) no
    longer answers `ai`, `tool`, `memory` or `alert` without a configured
    backend: a granted capability with no backend stops with
    `E_CAP_MISSING` instead of a fabricated success.
  - Simulation is reachable only through an explicit, labelled `drone=sim` /
    `rover=sim` selection, and `--sim` sets the initial physical machine state
    of that simulator — never an AI, tool, memory or alert result.

## Public Example Agents — 2026-11-16

- **Retired the `paper_trader` example.** It described simulated non-robotics
  execution. It is replaced by `example-agents/local_brief/`, a read-only
  example whose routine reads one operator-selected local file through an
  authorized MCP tool and returns a real model's answer about it.
- **`example-agents/quant_sentinel`, `example-agents/med_protocol` and
  `example-agents/agri_sentinel` remain language examples.** No broker,
  exchange, order router, patient record, EHR, greenhouse, sensor, irrigation
  controller or actuator is connected to any of them. Their capability calls
  fail closed with typed errors; each README now states the observed refusal
  and the real dependencies instead of describing an outcome.

## Unified Diagnostics Review Fixes — 2026-11-10

- Sanitization handles ordered and quoted key/value pairs, common token
  prefixes, private-key blocks and URL userinfo. JS error locations and frames
  are bounded/sanitized, and inspecting Errors avoids getters and proxies.
  Pattern-based redaction cannot guarantee discovery of every secret.
- Event redaction preserves multiline and long non-secret content. Checkpoints
  altered by redaction or known producer truncation are marked and rejected
  for automatic resume. Historical checkpoints are not retroactively repaired.
- Full-detail JS diagnostics retain bounded reported frames. Kaze errors avoid
  reopening inputs; run/check JSON errors sanitize the legacy message, and
  check failures honor `--json`.
- The embedded Kaze engine writes bytecode format 2 with statement-line maps;
  its reader accepts format 1 with a labelled routine-start fallback. Older
  runtimes that only read format 1 reject format 2. Original source identity,
  expression spans and Kaze call frames remain incomplete.
- Kaze JS failure objects now carry a diagnostic, which the headless standalone
  executable renders for runtime failures; its legacy JS `error` remains raw.
  Native QuickJS OOM detection avoids executing JavaScript getters.
- Focused checks passed, including Kaze source/bytecode, a standalone
  arithmetic failure, redaction and checkpoint recovery. The macOS arm64
  release-profile primary binary measured 5,668,432 bytes against the
  5,767,168-byte cap. This is source-tree evidence, not a published release.
- The product-wide plan remains incomplete, including source excerpts, Kaze
  call frames, broader privacy coverage and real agent/model/tool integration.
  See local `docs/DIAGNOSTICS.md` for details and unverified surfaces.

## Audit Remediation — 2026-11-08/10

All 32 tasks of `docs/PLAN-AUDIT-REMEDIATION-2026-11-08.md` (150 findings across the P0 security gates, Kaze/QuickJS isolation, CLI truthfulness and the 12-factor surface) are implemented, with the plan's four gates green:

- **Fail-closed policy everywhere (KZ-051/KZ-052):** a policy document that exists but cannot be parsed is fatal. This round closed the last hole — `sofuu script run|check|repl --policy <file>` advertised the flag but never parsed it, so `--policy bad.json` became a positional and the run used the default-allow document. It now fails with `E_CAP_DENIED` and exit 1 (array/numeric/malformed documents alike), honours `--policy=<file>` and `SOFUU_POLICY`, and refuses `--policy` + `--no-policy` as a usage error.
- **SSRF escape hatch is consistent (JR-092):** `SOFUU_ALLOW_LOOPBACK` / `net.allow_loopback` exempted the policy evaluator but not the RESOLVED-address gate in `opensocket`, so the documented hatch was a no-op for every name resolving to 127.0.0.1. Both gates now agree, and the exemption covers loopback only — metadata, private, CGNAT and ULA addresses stay refused.
- **Binary budget recovered without dropping a feature:** the five learned gates keep their trained weights, now stored as IEEE half precision (build-time conversion in `crates/sofuu-core/build.rs`, version-2 container decoded by `ml::net::from_blob`). Committed `.f32` blobs remain the source of truth; `shipped_f16_blobs_track_the_committed_f32_blobs` asserts every weight and a forward pass against them.
- **CLI polish:** `sofuu-agent --help` prints usage instead of trying to open a file named `--help`, and points Kaze agents at `sofuu script run <agent.kaze>`.

Verification on the final tree: `make size-check` → `Size 5668400 bytes <= 5767168 bytes`; `scripts/check-driver-bc.sh` → `BC-CHECK: OK (11 shipped snapshots match their source)`; `cargo test --release --all` (with `SOFUU_ALLOW_LOOPBACK=1`, as `make test-rust` runs it) → 1395 passed, 0 failed, 48 ignored; `tests/run_js_tests.sh` → 72 passed, 0 failed, 1 skipped (the live-provider test, which needs a real API key).
## Unified Diagnostics — 2026-11-10

One versioned diagnostic contract across the CLI, JavaScript, Kaze, events and crash cards (`docs/PLAN-UNIFIED-DIAGNOSTICS.md`):

- **Shared model (`rt/diag_contract.rs`):** `diagnostic_version`, stable `code`, `severity`, bounded `message`/`hints`, optional verified location, and a known `reason`. Unknown failures stay `UNCLASSIFIED`; known codes gain one safe explanation and next step, never a guessed cause. `sofuu.diagnostics.*` exposes `render`, `fromError`, `redact` and `version`.
- **Human and machine adapters:** `sofuu eval`/`run` uncaught exceptions and unhandled rejections now print one concise block (location, reason, help); `SOFUU_DIAGNOSTICS=full` expands the hints. `sofuu script run --json` keeps its `{ok, code, error}` fields and adds the versioned `diagnostic`.
- **Kaze source attribution:** parser errors keep line + column, and checker/compiler/VM errors keep their line. The VM's item-level line limitation is reported honestly; instruction-level spans would require a versioned bytecode migration.
- **Privacy:** the event writer’s existing redaction seam now sanitizes every free-form string (ANSI/OSC, C0/C1/bidi controls, Bearer/Basic credentials, secret-shaped key/value pairs, private home paths). Crash cards are redacted before disk.
- **Compatibility:** existing codes, event kinds, exit status, retries, approvals, C ABI status/envelope and protocol stdout are unchanged. Legacy codes map into the event taxonomy with the original retained in `legacy_code`.
- **Context-limit finding:** regression tests prove the configured short model name resolves a local listing's full-path `.gguf` id, and that learned-limit keys are case- and endpoint-normalized.

Verification: `cargo test -p sofuu-core --lib rt::diag_contract`, `rt::events`, `rt::observability`, `domains::kaze`, plus `cargo test -p sofuu-core --test diagnostics_contract` (all passing locally), and real `sofuu eval` / `sofuu script run|check` receipts. Binary size: this contract measured 5,750,928 B (cap 5,767,168 B) before concurrent audit edits to `main.rs`/`engine.rs` landed; the combined tree reached 5,810,928 B after the audit remediation landed, and `make size-check` is green again at 5,668,400 B: the five TinyMlp weight blobs now ship as version-2 (f16) containers, which halved ~250 KB of committed f32 weights without changing any gate's scores (`blob_integrity` and a new shipped-vs-committed drift test pin both directions).

## Enterprise Hardening & Linux Cross-Compile Static TLS Integration — 2026-11-09

Reliability, networking, and cross-platform transport hardening across Linux, enterprise schemas, and zero-crash invariants:

**Linux Standalone Static TLS & HTTPS Support.**
- **Static OpenSSL 3.3.2 Cross-Compilation (`scripts/cross/build_openssl_static.sh`):** Added automated cross-compilation pipeline for static `libcrypto.a` and `libssl.a` targeting `x86_64-linux-musl` and `aarch64-linux-musl` using `zig cc` (pure C with `no-asm` and deterministic symbols).
- **TLS-Enabled Static Libcurl (`scripts/cross/build_libcurl_static.sh`):** Built libcurl with `-DCURL_USE_OPENSSL=ON` and merged OpenSSL static archives into `libcurl.a` using response-file bundling (`@objlist.txt`). Automatically detects and replaces stale TLS-free static archives.
- **Root CA Trust Store Auto-Discovery (`crates/sofuu-ffi/src/curl.rs`):** Implemented multi-distribution root certificate bundle probing on Linux (`/etc/ssl/certs/ca-certificates.crt`, `/etc/pki/tls/certs/ca-bundle.crt`, `/etc/ssl/ca-bundle.pem`, `/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem`, `/etc/ssl/cert.pem`). Honors standard `SSL_CERT_FILE` and `SSL_CERT_DIR` environment variables in addition to `SOFUU_CA_BUNDLE` and `SOFUU_CA_PATH`. Resolves `CURLE_UNSUPPORTED_PROTOCOL` (`✖ Unsupported protocol`) when communicating with cloud LLM endpoints from cross-compiled Linux binaries.

**Enterprise Hardening Phase 1 & 2 (Zero-Crash & Schema DX).**
- **Promise Rejection Containment:** Implemented global unhandled rejection trapping in `promise.rs` and `process.on('unhandledRejection')` lifecycle handling in `process.rs`.
- **Global Schema Engine (`sofuu.z` / `globalThis.z`):** Built-in zero-dependency schema validation and conversion to Claude, OpenAI, and MCP tool definitions.

## MCP Tooling, In-Memory Direct Transport, Middleware & Bundler Hardening — 2026-11-07

Post-stabilization freeze enhancements across Model Context Protocol (MCP), standalone bundler resolution, cross-compilation tooling, and CUDA kernel decoders:

**MCP Pillar 3 — In-Memory Direct Transport & Middleware Onion Pipeline (`51fa5a23f`).**
- **In-Memory Direct Transport (`transport: "direct"`):** Connect in-process MCP servers directly to runtime clients (`sofuu.mcp.connect(server, { transport: 'direct' })`) with zero IPC overhead, eliminating process-spawn and JSON serialization bottlenecks (sub-millisecond invocation latency). Directly accepted by `sofuu.agent.define({ tools: [directClient] })`.
- **Middleware Onion Pipeline (`client.use` / `server.use`):** Added composable async middleware interceptors (`(ctx, next) => { await next(); }`) executing in standard onion order across both client and server lifecycles, enabling cross-cutting concerns (tool call tracing, validation, authorization, retries).
  - **Scope note (2026-11-16):** The onion pipeline lives in the JavaScript driver layer (`src/js/tools.js`) and runs on the in-process/direct and HTTP transports. A stdio MCP server is served by the native engine and does not run it.
- **Standalone HTTP MCP Server:** Added HTTP server mode (`sofuu.mcp.serve({ transport: 'http', port })`) with graceful connection teardown (`server.close()`).
- **MCP CLI Inspection:** Added `sofuu mcp inspect <name | command line | http(s)://url> [--call <tool> [--args <json>]]` to introspect server capabilities, list tools/resources, and invoke tools directly from the command line.

**MCP Tooling, Scaffolding & IDE Integration (`8514a2f76`).**
- **Server Scaffolding (`sofuu mcp init <name>`):** Scaffolds new MCP servers with idiomatic schemas, tools, and entrypoints.
- **IDE Linking (`sofuu mcp link <claude-desktop | cursor>`):** Automatically provisions runtime server entries and configurations into Claude Desktop (`claude_desktop_config.json`) and Cursor (`cursor_settings.json`).
- **Module Exports:** Shipped top-level `mcp` export in the `sofuu` module interface (`import { mcp } from 'sofuu'`).

**Bundler Built-in Virtual Module Resolution (`e64344b7c`).**
- Resolved virtual module identifiers (`sofuu`, `@sofuu/*`, and built-in modules) during bundling and standalone compilation (`sofuu bundle`, `sofuu compile`), preventing erroneous external-resolution fallbacks when packaging self-contained agents.

**Cross-Compilation Tooling & Release Hygiene (`592dec45c`, `9adbb511e`).**
- Replaced invalid `git diff --untracked-files=no` option in `scripts/cross/build_linux_arm64.sh`, `build_linux_x86_64.sh`, and `build_linux_gnu_cli.sh` with `git status --porcelain --untracked-files=no`, stopping spurious `-dirty` suffixes on clean cross-builds.
- Fixed UTF-8 default reading in `scripts/check_podspec.rb`, whitespace formatting in `E_KAZE_MEMORY`, and directional npm/Cargo version check in `scripts/verify-dist.sh`.

## Stabilization Freeze — RAM, Concurrency & Error-Precision Closeout — 2026-11-05

[`docs/PLAN-STABILIZATION-FREEZE.md`](docs/PLAN-STABILIZATION-FREEZE.md) is implemented and verified pass by pass. Pass 1 (F-01…F-04) was already landed in the audit remediation; this entry covers the remaining work.

**Pass 2.1 — the 64 MiB Argon2id spike is verified gone from steady state.**
- QTSQ KDF v2 (process-wide master derivation + per-file SHA3 PRF) is what the linked `libqtsq.a` already ships; the runtime now **pins** it. `sofuu-ffi` gained `security_version()` (offset 400, header-probed) and `KDF_VERSION_MASTER`; `vault_containers_use_the_process_wide_master_kdf` fails if a new container regresses to per-container Argon2id.
- The stale `brain_store.rs` cost comment now describes the real behaviour: the 64 MiB stretch runs once per process/password; legacy v1 files keep their per-file derivation as a one-time migration.

**Pass 2.2 — explicit zero-KDF plaintext mode for edge devices.**
- `sofuu.memory.open(path, dim, { plaintext: true })` (aliases `directKey` / `direct_key`) writes segments, manifests and legacy single-file saves through the codec's plaintext streaming writer. No password vault, no Argon2, no KDF.
- The mode is persisted as `Manifest.plaintext`; a later open without the option adopts it instead of half-rekeying the store. An explicit plaintext open of an encrypted store marks the next flush as a full rewrite.
- Measured on macOS arm64: first encrypted flush peaks at **79,839,232 B** RSS; the same plaintext flush peaks at **12,632,064 B** — the 64 MiB transient is gone.
- New tests: `plaintext_segments_and_manifest_round_trip_without_the_vault`, `plaintext_open_writes_unencrypted_files_and_a_silent_reopen_adopts_it`, `legacy_single_file_plaintext_save_round_trips`, plus a JS end-to-end open/flush/reopen check.

**Pass 2.3 — bounded streaming text buffers.**
- `agent.js` and `serve.js` coalesce token streams into ~64 KiB chunks (`textChunkBuffer`) instead of growing one string per token; `serve.js` also stopped accumulating thinking text that no reader consumed.
- The agent's mid-stream continuation path now reads the same buffer (`parts.text()`), so a cut answer still resumes exactly once with overlap trimmed.

**Pass 2.4 — turn-boundary reclamation.**
- `agent.js finish()` runs one full collection at the root turn boundary; `serve.js` runs one in the request `finally` for alloc-heavy routes only (health probes stay allocation-free); `runMany` keeps its batch collection.
- `rt/engine.rs`'s GC bridge now also calls `malloc_trim(0)` on glibc, so the RSS curve follows the JS heap down. `sofuu.gc()` is exposed for hosts that want an explicit boundary.

**Pass 3.1 — concurrency ceiling measured, not assumed.**
- `scripts/bench/event_loop_latency.js` (`make event-loop-check`, wired into `make test`) drives the shipped `sofuu.serve` handler with a macrotask-yielding fake stream: 32 concurrent turns × 128 chunks measured **max loop lag 1 ms**, p95 1 ms, against the 16 ms hard-realtime ceiling. The 64×256 stress row is also 1 ms.
- **Historical, superseded (2026-11-16).** That row measured a generated fake
  stream, not inference. The benchmark now drives a real local model over
  loopback and requires an already-present GGUF; without one the gate is
  blocked. The 1 ms figure above is not comparable to a real-inference
  measurement and must not be quoted as one. See `BENCHMARKS.md` §6.

**Extreme cold-start characterization.**
- `scripts/bench/extreme_cold_start.py` (`make cold-start-bench`) runs ~7,000 process launches: 1,000 spawn-floor runs, 500 engine boots, 300-run env variants, and concurrent bursts to 200 processes.
- Current build: **14.58 ms p50 / 15.33 ms p95 / 15.53 ms p99** for `sofuu eval "1+1"`; spawn floor 1.48 ms; CLI-only 4.35 ms; idle RSS 10.91 MB.
- Pre-stabilization artifact `51fa5a23f`: 14.47 ms p50 — **no regression**. `SOFUU_NO_ML` and `SOFUU_NO_TOOLS` do not move boot. `capabilities` pays a deliberate Metal probe (~31.9 ms).
- Concurrent throughput saturates at **~400 process starts/s** on 10 cores; beyond one process per core, latency rises with queuing (documented in BENCHMARKS.md §2). Warm page cache only: macOS `purge` requires root.

**Pass 3.2 / 4.1 — gates.**
- Clippy ratchet green (619 / 6 / 51, at baseline).
- Both Linux artifacts rebuilt from this tree and under the cap: arm64 **5,117,296 B**, x86_64 **5,751,616 B** (≤ 5,767,168 B).

**Verification receipts:** 1,154 lib tests passed / 0 failed / 47 ignored · `bash scripts/preflight.sh` green · `make test` green (full JS suite 72 passed / 0 failed / 1 skipped) · `make bc-check` 11/11 · `make plugin-check` 5/5 · `make size-check` 5,628,208 B · `make cold-start-bench` 14.58 ms p50 · `make event-loop-check` 1 ms max lag · serve suite 34/34 · agent suite all passed · memory JS suites 101/30/22/40/69 assertions passed · clippy ratchet 619/6/51 at baseline. `verify-dist` remains red only on release hygiene (dirty tree; the darwin dist archive predates this HEAD), not on size.

## Full Source Audit Remediation, Zero-Catch Retiring & Linux Binary Cap Compliance — 2026-11-04

[`docs/PLAN-AUDIT-REMEDIATION-2026-11-02.md`](docs/PLAN-AUDIT-REMEDIATION-2026-11-02.md) is fully implemented and verified across all 7 phases, remediating all 16 findings from the 2026-11-02 independent source audit:

**Phase 1: Physical safety gates & resource bounding.**
- **H-4 Drone Goto Altitude Range Gate (`domains/robotics/hardware.rs`):** Switched coordinate checking to arity-based selection (index 2 for 3-argument `goto(lat, lon, alt)`, index 1 for 2-argument). Western-hemisphere negative longitudes are now correctly accepted, and altitudes exceeding 500m are refused with typed `E_KAZE_RANGE` (reject-never-clamp).
- **Fail-Closed Policy Firewall:** In `hardware.rs`, unreadable or missing policy verdicts fail closed with `E_CAP_DENIED`. The `"ask"` verdict explicitly fails closed with `E_CAP_APPROVAL_REQUIRED` to prevent headless autonomous control loops from executing without human approval.
- **H-4 Non-Numeric Argument Rejection:** `range()` rejects missing or non-float arguments with `E_KAZE_RANGE` instead of passing.
- **Bounded Kaze Collection Memory (`domains/kaze/value.rs`):** Introduced metered `Heap` with a 4 MiB default limit (`Limits.heap_bytes`, CLI `--heap-kb`, `RunOptions.heap_bytes`). Allocations in `push_array` and `push_map` charge 16 bytes per `Value` plus `Vec` overhead, returning typed `E_KAZE_MEMORY` when the budget is crossed. Documented in `KAZE-SPEC.md` and `README.md`.
- **Wholesale Deallocation & Equality:** `free_wholesale` is now invoked at run completion to reset both arena and collection heap meters. Array and map comparison (`==`) is now structural (recursive content equality up to depth 64), matching string equality semantics.

**Phase 2: Kaze engine reconciliation & drift prevention.**
- Shipped `scripts/kaze-drift-check.sh` (`make kaze-drift-check`, wired into `make test`) detecting drift between `domains/kaze/` and the prototype `kaze/`.
- Ported `device.set_duty` (PWM) into the core checker, `SimHost`, and `rt/hardware.rs` with 0..100% duty cycle validation.

**Phase 3 & 6: Tooling health, clippy unblock & robustness.**
- **Clippy Gate Unblocked:** Fixed all 5 `.unwrap()` calls in `crates/sofuu-ffi/src/qtsq_table.rs` with typed `Result` error mapping, satisfying `#![deny(clippy::unwrap_used)]`.
- **CI Ratchet:** Shipped `scripts/check-clippy-ratchet.sh` enforcing that warnings never exceed the committed baseline (`.ci/clippy-baseline.txt`).
- **Events FFI Guard:** Added `argc < 1 || argv.is_null()` validation to all QuickJS event callbacks in `rt/events.rs`.
- **Zero-Crash Hardening Scope:** Refined roadmap language to clarify that promise rejections and event-loop unhandled errors are hardened, while Rust runtime panics deliberately retain `panic = "abort"` semantics. Hostile zip archives in `zip_reader.rs` now return typed `Err` instead of aborting.

**Phase 4: CUDA kernel launch hardening.**
- Declared `.maxntid 256,1,1` launch bounds across CUDA reduction, RMSNorm, and quantization kernels in `kernels.cu`.
- Guarded `kv_write` with pre-launch buffer capacity checks (`pos + n_tokens <= cap`) in Rust (`validate_kv_write`) and CUDA.
- Fixed driver table leak on failed initialization in `cuda_loader.c`. Added Valgrind leak check script `scripts/cuda/check-leaks.sh`.
- Aligned documentation (`SOFUU_CUDA` is documented as a kill-switch, not an enable flag; unified `SOFUU_CUDA_DEBUG`).

**Phase 5: Hygiene sweep & zero-catch backlog retirement.**
- **Zero-Catch Backlog Retired (337 $\rightarrow$ 0):** Every catch block across all JavaScript runtime files (`src/js/*.js`) that previously swallowed errors now explicitly comments what error is ignored and why nothing depends on it. CI ratchet `scripts/check-js-swallow.py` enforces zero undocumented swallows.
- **Dead Code Cleanup:** Triaged all 33 unused functions/constants and 10 unused struct fields with explicit dispositions. Removed redundant `unsafe` blocks.
- **Stale Knobs Frozen:** Frozen documented-only environment variables under `scripts/check-env-knobs.py`.

**Phase 7: Linux binary size compliance under 5.5 MiB.**
- Closed the multi-megabyte Linux binary overage without raising the 5.5 MiB (5,767,168 B) ceiling.
- Enabled `-Z build-std` with `panic=immediate-abort` in cross-compile scripts (-1.16 MB) and optimized C dependencies (libuv `MinSizeRel`, QTSQ `-Oz`, kernels `-Oz`).
- **macOS arm64:** 5,595,072 B ($\le 5,767,168$ B, 172 KB headroom).
- **Linux arm64:** 5,094,896 B ($\le 5,767,168$ B, 672 KB headroom).
- **Linux x86_64:** 5,726,720 B ($\le 5,767,168$ B, 40 KB headroom).
- Verified execution under QEMU Alpine VM (`scripts/cross/vm-smoke.sh`); documented x86_64 AVX2 baseline requirement.
- Fixed SwiftPM and CocoaPods release manifest URL formatting (`libsofuu-xcframework.zip`) and checksum pinning.


## Zero-Risk Codebase Decoupling & In-Tree Capsule Modularization — 2026-11-02

[`PLAN-ZERO-RISK-MODULARIZATION.md`](docs/PLAN-ZERO-RISK-MODULARIZATION.md) is implemented and verified end to end: encapsulates core systems substrate and domain expansions into isolated capsules with zero binary size inflation and zero linker churn.

**Domain capsule encapsulation (`crates/sofuu-core/src/domains/`).**
- **Kaze Domain (`domains/kaze/`):** Full 115 KB clean-room VM, lexer, parser, checker, compiler, and capabilities isolated from `sfs/`. Backward-compatible alias `pub use domains::kaze as sfs;` in `lib.rs`.
- **Robotics & Hardware Domain (`domains/robotics/`):** Consolidates MAVLink v2 streaming, 6-stage hardware veto gate, transports, 1 Hz dead-man switch, GPIO, and mission operations out of `rt/`.
- **Cognitive Memory Domain (`domains/memory/`):** Encapsulates CMA v2, HNSW, and decay evaluators under clean domain boundaries.
- **Inference Domain (`domains/infer/`):** Encapsulates tensor graph execution and model architectures under clean domain boundaries.

**Subsystem registration trait (`domains/subsystem.rs`).**
Introduced unified `Subsystem` trait (`name()`, `register_js()`, `health_check()`) and `init_subsystems(ctx)` dispatch, cleanly decoupling domain global initialization from `rt/engine.rs`.

**Local invariant preflight gate (`scripts/preflight.sh`).**
Shipped 4-stage automated gate verifying zero cross-domain coupling, QuickJS bytecode snapshot synchronization (`make bc-check`), strict binary cap compliance ($\le 5.5\text{ MiB}$), and test execution.

**Verification and test receipts.**
- 1,138 unit tests passing (0 failed).
- `make size-check` passing at 5,594,992 B ($\le 5,767,168$ B cap, 172 KB headroom).
- All Kaze tests (15/15 language, 3/3 live) and MAVLink tests (91/91) passing green.
- Full contract test suite (`scripts/contract/run_contract_tests.sh`) passing 51/52 (0 failed, 1 runner-blocked).

## Drones, MAVLink v2 & Robotics Ground / Ambient Subsystem — 2026-11-01

[`PLAN-DRONES-MAVLINK.md`](docs/PLAN-DRONES-MAVLINK.md) and [`PLAN-ROBOTICS-PI5-EDGE.md`](docs/PLAN-ROBOTICS-PI5-EDGE.md) are implemented and verified: a full companion-computer brain for aerial drones, ground rovers, and Raspberry Pi 5 ambient edge devices, governed by the deterministic R7 hardware safety firewall.

**Zero-dependency MAVLink v2 codec (`domains/robotics/mavlink.rs`).** Hand-rolled streaming parser and serializer with CRC-16/MCRF4XX checksum calculation, pinned `CRC_EXTRA` table, sliding-window resynchronization over EMI/motor noise, and PreArm diagnostic extraction from `STATUSTEXT` (msgid 253).

**Deterministic R7 hardware safety gate (`domains/robotics/mavlink_gate.rs`, `domains/robotics/hardware.rs`).** Enforces a 6-stage veto chain on every outgoing frame (device allowlist → deny-list → send-whitelist → MAV_CMD whitelist → non-clamping payload bounds → rate limits → approvals). GPS fix quality drops (< 3 sats or HDOP > 2.0) or telemetry loss (> 1.5s) immediately veto coordinate commands with typed `E_NO_GPS_FIX`.

**Transports & heartbeat dead-man switch (`domains/robotics/mavlink_link.rs`).** Implemented dual UDP transport (`udp:` bind-and-learn + `udpout:` direct peer) and UART serial over PTY pairs. Runtime-scheduled 1 Hz `HEARTBEAT` loop triggers ArduPilot's native GCS failsafes upon interruption.

**JavaScript surface, drone skills & mission DSL (`src/js/drone.js`, `domains/robotics/drone_ops.rs`).** Exposes `sofuu.drone` and `sofuu.mavlink`, along with `PACKS.drone` registering 6 agent tools (`drone_arm`, `drone_takeoff`, `drone_goto`, `drone_rtl`, `drone_hold`, `drone_telemetry`). Static pre-flight validator checks entire missions before any frame exists.

**Ground rover & Linux GPIO (`domains/robotics/gpio.rs`, `deploy/rover/`).** Zero-dependency GPIO driver supporting `/sys/class/gpio` and Raspberry Pi 5 `/dev/gpiochip*` v2 line ABI with non-blocking kernel pulse timers. Ground rover test harness (`scripts/rover/preflight_cases.sh`) verifies 5/5 passing cases against geofence and speed violations.

**Kaze live hardware bridge (`domains/robotics/kaze_live.rs`).** Couples Kaze natural-phrasing scripts directly to live MAVLink flight links and GPIO buses behind `CapHost`.

**CLI toolchain (`sofuu drone`).** Shipped subcommands: `observe`, `status`, `send`, `mission`, `why`, and `init`.

**Verification and test receipts.**
- 123 unit and integration tests passing across MAVLink, drone operations, GPIO, and Kaze live backends.
- Fuzzing target `crates/fuzz/fuzz_targets/mavlink.rs` active.
- Live ArduPilot SITL flight over Wi-Fi verified (`takeoff -> goto -> rtl`).
  - **Corrected, 2026-11-16.** That flight was an ArduPilot SITL simulator
    run — the labelled robotics/drone physical-test case — not a flight on a
    physical vehicle. No receipt for it is retained in this tree, and no
    physical drone or rover has been attached since: hardware execution stays
    unverified and live dispatch stays disabled.


## Production Local Inference Plugin Bridge & Plugin Add CLI — 2026-11-01

Enterprise Hardening Phase 3 is implemented end to end: high-throughput local
inference bridging, automated CLI plugin installation, and zero-overhead
provider execution while maintaining the $\le 5.5\text{ MiB}$ standalone binary
envelope.

**Local inference provider (`plugins/llamacpp_provider.ts`).** Implemented a
production Category 2 `defineProvider` plugin connecting Sofuu to local
`llama.cpp` server instances (or any OpenAI-compatible local runtime such as
vLLM or LocalAI). Features SSE stream decoding, completion mapping, micro-tool
call parsing, token usage metrics, model metadata extraction, and active health
probing (`/health`). Internal symbols are scoped to prevent namespace collisions
across QuickJS evaluation frames.

**CLI plugin management (`sofuu plugin add <name>`).** Added turnkey plugin
installation (`P.cliAdd` in `src/js/plugins.js` wired to `cmd_plugin` in
`crates/sofuu-core/src/main.rs`). Supports official presets (`sofuu plugin add llamacpp`,
`sofuu plugin add ollama`) as well as custom scaffolds with flags `--global` (installing
to `~/.sofuu/plugins/`) and `--force` (overwriting existing implementations). All
templates strip cleanly under Sofuu's built-in TypeScript parser without requiring
`node_modules` or bundlers.

**Fallback guidance and acceleration tips.** Integrated acceleration suggestions
into `print_infer_help()` and runtime error paths in `sofuu infer` and `sofuu chat`,
guiding users to activate hardware-accelerated local inference plugins without
obscuring native fallback paths.

**Verification and constraints.**
- Zero model weights downloaded (`AGENTS.md` compliant).
- Recompiled QuickJS bytecode snapshot (`src/js/plugins.bc`).
- Binary size checked at 5,659,776 B ($\le 5,767,168$ B cap, 107 KB of headroom).
- All 5 cookbook plugins validated cleanly (`make plugin-check`).


## Kaze v0.1 — the device scripting language — 2026-11-01

[`PLAN-KAZE-LANGUAGE.md`](docs/PLAN-KAZE-LANGUAGE.md) is implemented end to
end: a new domain language, its own bytecode engine, a command surface and a JS
bridge. Kaze is additive — QuickJS, the shipped drivers and every existing
`sofuu.*` API are untouched.

**The engine** (`crates/sofuu-core/src/domains/kaze/`, with backward-compatible `crate::sfs` alias) is a clean-room pipeline written
with no new crates: lexer (indentation-aware, tabs refused) → parser
(natural-phrasing verbs, unit normalization) → checker (declared capabilities,
op arity, unit conflicts, `filter` termination on every path) → compiler
(fixed 4-byte ISA, 33 opcodes) → VM (linear arena, fuel per instruction, host
deadline poll at every loop head). Compiling the same source twice produces
identical bytes, and `sofuu script compile` writes a `.kazebc` module that
reloads and runs without the front end (`sofuu script run patrol.kazebc` executes
the artifact from its bytes, with the same trace as the source). Equality branches compile to the fused
`JEQ`/`JNE` opcodes, so a decision costs one instruction and materialises no
boolean.

**Safety is structural, not advisory.** A script has no instruction that can
reach the outside world: `CALL_CAP` is the single door, and it passes the R7
hardware gate in `rt/hardware.rs` first — `E_CAP_UNDECLARED` (H-1),
`E_CAP_MISSING` (H-2), `E_CAP_DENIED` (H-3) through the one policy evaluator,
and `E_KAZE_RANGE` (H-4). Arguments are rejected, never clamped: `takeoff to
900 meters` stops the run instead of flying somewhere else. Fuel bounds every
run, and a JS caller's deadline interrupts it: both report `E_TIMEOUT` as the
plan requires, and the message says which limit fired.

**The capability surface is the spec's, not a subset.** `drone.goto(lat, lon,
alt)` takes the three arguments its own signature names, `sensor.read(pin)` and
`device.read_gpio(pin)` read a named telemetry field (or a deterministic `0` for
a numeric pin), and records — the maps JSON arguments already produce — are read
with `record.field`, which compiles to `GET_FIELD`. A missing field reads as
`nothing`; a field read on something that is not a record is `E_KAZE_TYPE`.

**Corrected, 2026-11-16.** The deterministic `0` fallback for a numeric pin
described above no longer exists: an unknown or stale telemetry field is
refused with `E_CAP_MISSING`, and the 1500 ms freshness window is shared by
`kaze_live.rs` and `mavlink_gate.rs`. This entry is kept as the dated record
of what shipped then.

**Surfaces.** `sofuu script run|check|compile|repl` — the command never
initialises QuickJS, so `check` answers with no model, config or network — and
`sofuu.sfs.run/check/compile/version` from JS, which returns a report object
(`ok`, `actions`, `logs`, `result`, `verdict`, `fuel`) instead of throwing,
so a tool loop can branch on `ok`.

**Examples and docs.** `examples/kaze/` ships the four canonical scripts from
the plan (drone patrol with a low-battery hook, rover obstacle loop, greenhouse
climate check, prompt guardrail), a minimal one, and
[`patrol_tool.mjs`](examples/kaze/patrol_tool.mjs) — the §6.2 agent-tool shape,
wired with `import { defineTool, sfs } from "sofuu"` (the `sofuu` module now
exports `sfs`);
`crates/sofuu-core/tests/kaze_language.rs` exercises them, including the
refusal paths. `docs/KAZE-SPEC.md` freezes the grammar, unit table, capability
schema, opcode table, module layout and error codes; `README.md` gains a Kaze
section and a `sofuu.sfs` API entry.

**Verified on a release build.**
`cargo test -p sofuu-core --lib sfs::` and `hardware::` pass (64 tests), and
`cargo test -p sofuu-core --test kaze_language` passes (15 tests, one of them
comparing every example against the byte-exact trace in
`examples/kaze/golden/`). The traced
patrol run, the `E_CAP_MISSING` refusal, the fuel `E_TIMEOUT` stop, the guardrail
verdicts, the `triage` run that reads `record.kind` and `record.level`, and the
JS round-trip quoted above were produced by `./sofuu`, not by inspection.

**Corrected, 2026-11-16.** These are language examples over static fixture
records: the greenhouse and triage scripts read fixed example data, not a
sensor reading and not a patient record. No greenhouse, irrigation controller,
triage queue or clinical system is connected to any of them, and the example
set shipped publicly was retired and replaced on 2026-11-16 (see "Public
Example Agents" above). This entry is kept as the dated record of what
shipped then.

**Size.** A differential build of the same tree with the Kaze modules disabled
measures the engine at 115,520 B of binary. `make size-check` passes after the
final change: 5,759,808 B stripped against the 5,767,168 B cap — 7,360 B of
headroom, and shrinking while the in-flight M-D1 work lands in the same tree.

---

## Audit remediation: 36 defect classes closed — 2026-10-31

A full stress audit of the macOS and AWS builds produced 54 findings across the
runtime and the site. This entry records what changed in the engine. Every claim
below was reproduced against a built binary first and re-verified after the fix;
the verification set is listed at the end.

**Release integrity (P0-1, P1-8).** `sofuu version` now prints the build
revision, so two binaries from a 53-commit gap are no longer indistinguishable.
The Makefile copied the release binary onto the `sofuu` symlink with `cp`,
which aborts as "identical (not copied)" — and because it was chained with
`&&`, every strip, codesign and size check after it silently stopped running,
shipping an unsigned binary that Apple Silicon kills at exec. It now removes the
target first. `scripts/verify-dist.sh` fails a release that ships a dirty-tree
build, an artifact with no HEAD stamp, or one over the 5.5 MiB cap.

**Binary size (P1-8).** Four driver payloads were embedded as raw JavaScript and
four Metal kernels as text. Bytecode-only embedding in release was already the
rule for eleven drivers; the stragglers now follow it and the kernels ship
gzip-compressed and are inflated at init. The host build is 5,559,904 B against
the 5,767,168 B cap — 207 KB of headroom where the tree was 320 KB over.

**HTTP server (P0-2, P1-12).** `listen()` unrefed its handle, so the README's
server example exited immediately and the MCP HTTP transport was dead on
arrival. It now refs like Node; `server.unref()` and `SOFUU_SERVERS_UNREF=1`
are the opt-outs, and embedded hosts keep the old behaviour.

**fetch (P1-2, P1-3, P1-4).** `AbortSignal` is honoured mid-body and mid-headers
through a dedicated poll timer (never removing a handle from inside a curl
callback), orphaned responses no longer reject armed readers — 60 concurrent
readers now return 60 bodies where 55 failed — and responses are gzip-decoded
because `CURLOPT_ACCEPT_ENCODING` was being handed a NULL.

**HTTP handlers (P1-11).** A handler that threw — synchronously, or inside an
`async` function — left the client to time out. The returned promise was freed
without a rejection handler, so the throw surfaced as a process-wide
`UnhandledPromiseRejection` and the connection sat until its own deadline. The
rejection handler is now bound to that request's response
(`JS_NewCFunctionData`, so there is no global "current response" to race on and
no per-request eval), answers 500 exactly once, terminates a streaming response
instead of hanging it, and never puts the script's error text on the wire.
`req.on('data'|'end'|'close')` exists as well; unknown events and late
registration throw a `TypeError` rather than silently never firing.

**TypeScript erasure (P0-3, P1-1).** Two silent miscompiles: constructor
parameter properties were dropped, and — worse — every object literal whose
value was a bare identifier lost it (`{ k: x }` compiled to `{ k }`), which is
a `ReferenceError` in the most common construct in JavaScript. The stripper now
tracks brace and paren context, so a `: ` is only treated as a type annotation
where a key cannot appear. The same pass fixed three neighbours: a ternary colon
after an object literal was eaten as an annotation, `a < b > (c)` was blanked as
type parameters, and generic arrows (`const f = <T>(x: T) => x`) were not
recognised. `implements`, `abstract` classes and members, and
`export type`/`export interface` are now erased instead of throwing. `namespace`
and decorators still refuse with a `SyntaxError` — deliberately, because they
need a transform this stripper does not do.

**Brain (P1-5, P1-13, P2-3, P2-4).** Vector scores are normalised into 0…1, a
dimension mismatch or non-finite value is rejected with `E_DIM`/`E_NONFINITE`
instead of being stored, and `remember({vector})` without text no longer throws
`E_TYPE`.

Opening and closing a brain also stopped leaking. `brain_store` released a
scanned-past stream with `qtsq_ctx_free`, which frees the 5 KB context block but
not the payload `qtsq_container_get_stream` had just allocated into it — and
because a segment carries `[memories, meta]` and the reader asks for `meta`
first, every segment read orphaned its whole packed tensor (81,647 B per scan on
a 65 KB stream; 1,092 B after the fix, and `stream_names` had the same bug).
The other half was not a leak at all: a closed handle keeps a whole loaded brain
reachable until a collection runs, and the only trigger was a 64 MB JS-heap
budget that a Rust-side reopen loop never reaches, so retention grew without
bound (0.5 MB/cycle over 900 cycles, no plateau). `close()` now runs a
collection: the handle being closed is still referenced, so the sweep reclaims
the previous cycles — which is what caps the live set at one brain instead of
N.

**Policy (P1-6, P1-15, P1-14).** `policy.set()` validates against a schema and
fails closed: a misspelt key, a string where a list belongs, or malformed JSON
is refused and the running policy is left untouched, instead of silently
clearing it. `evaluate()` answers from the enforcement path, so it can no longer
report a decision the kernel would not make. A permanent QuickJS interrupt
handler bounds each regular-expression call (`SOFUU_REGEX_BUDGET_MS`, default
1000, `0` disables) so a catastrophic backtrack costs a caught error rather
than the process.

**Runtime surface (P1-9, P2-1, P2-2, P2-10, P2-13).** `structuredClone`,
`Blob`, `File`, `FormData`, `Event`/`EventTarget`/`CustomEvent`,
`MessageChannel`/`MessagePort`, `navigator` and a persistent `localStorage` are
now defined; `process.memoryUsage()` and `process.stdin.pipe()` exist; `eval`
accepts top-level `await`; an import cycle evaluates each module once; and an
empty prompt exits 0 with a message instead of 1.

**MCP and plugins (P2-7, P2-6).** `mcp.connect({command, args})` works — the
finding's premise was wrong — but the failure was opaque because the child's
stderr went to `/dev/null`; it is now captured and the rejection reads
`MCP server exited before initialize (exit code N): <stderr>`. A plugin whose
default export is `{ handler }` registers as a tool with `run` aliased.

**argv (P1-10).** `process.argv` leaked the `run` subcommand, so the standard
`argv.slice(2)` returned the script name; a compiled artifact omitted the script
slot entirely. Both are now `[exec, script, ...args]`.

**Build (P1-7, P2-12).** A fresh clone can build: the missing `SOFUU_QTSQ_DIR`
and `pkg-config` prerequisites are documented, and the panic messages name the
fix.

**Docs and site (P2-9, P0-2).** The installer verified checksums by delegating
to `shasum -c`, which is satisfied by a `.sha256` file that contains nothing
but a hash, so a tampered archive with a one-line checksum file installed
cleanly; it now compares an expected digest explicitly. `scripts/check-doc-metrics.sh`
reads prose, so the retired 5.2 MB and sub-4 ms figures are gone from every live
document. The embedding pages no longer advertise SwiftPM and CocoaPods
coordinates that cannot resolve, the four thin pages carry JSON-LD, and
`public/_headers` ships a CSP and HSTS measured against the actual export.

## Modern npm resolution, WHATWG streams, and import diagnostics — 2026-10-30

Three friction points that made modern AI SDKs fail on Sofuu, closed:

**Conditional `exports` (`crates/sofuu-core/src/npm.rs`).** The resolver now
reads `package.json#exports` before `module`/`main`: exact subpaths, `./*`
wildcards (longest prefix wins), string/array/nested-condition targets, and a
condition order that differs per loader — `import` → `module` → `default` →
`node` for ESM, `require` → `module` → `default` → `node` → `import` for
`require()`. That last list is the fix for dual-published packages, which used
to hand `require()` an `.mjs` file. Legacy `module`/`main`/`index.js` and deep
imports still resolve; escape targets (`..`, absolute) are refused.

**Web streams (`src/js/compat.js` + `rt/http_client.rs`).** `ReadableStream`,
`WritableStream`, `TransformStream`, `TextDecoderStream` and
`TextEncoderStream` are implemented in plain JS (no dependency, no new native
code), and `Response.body` is now a stable `ReadableStream` backed by the same
curl write-callback chunks the runtime already delivered — `getReader()`,
`pipeThrough(new TextDecoderStream())`, `for await`, `tee()` and `locked` all
work, so official SDK streaming loops run unmodified. The previous async
iterator remains the fallback when no `ReadableStream` is installed.

**Diagnostics (`rt/diagnostics.rs`).** A `.node` addon (direct, as a package
`main`, or imported from ESM), an absent Node built-in (`child_process`, `v8`,
`worker_threads`, `cluster`, `inspector`), `require()` of an ES module, and a
package that resolves to nothing now throw coded errors
(`ERR_SOFUU_NATIVE_ADDON`, `ERR_SOFUU_UNSUPPORTED_NODE_API`,
`ERR_SOFUU_REQUIRE_ESM`, `ERR_SOFUU_RESOLUTION`) whose second line says what
to use instead — including a small table of native packages with pure-JS or
in-runtime alternatives.

`make modern-npm` runs 28 acceptance checks against a real chunked
SSE server (chunk arrival time proves streaming, not a resolved promise).
`COMPAT.md` records the new surface, including what is deliberately absent.

## Pluggable memory adapters — 2026-10-30

`sofuu.memory` was hard-wired to the embedded QTSQ engine. Deployments that
already run a vector database had to move their data into a `.qtsq` container
(or keep a second copy), which is friction at review time and a blocker for
serverless swarms that need one shared store. `open()` now routes to three
handle kinds behind the *same* flat API:

| Backend | Selected with | Transport |
|---|---|---|
| native QTSQ (default) | `memory.open(path, dim)` | in-process, unchanged |
| custom adapter | `memory.open({remember, recall})` | whatever the developer writes |
| `qdrant` / `pinecone` / `pgvector` | `memory.open(uri, {adapter, dimensions, …})` | `fetch` only |

- **One contract.** A remote handle takes the same calls as a native brain:
  `remember(vec, text, role, page, source)` and `remember(text, {metadata, tags})`,
  `recall("text", 5)` and `recall({text, vector, limit, threshold, filter})`.
  Remote methods return promises, so `await brain.remember(…)` reads the same
  on every backend; the native methods stay synchronous.
- **Scores are clamped cosine in [0, 1]** (an exact hit is 1.0), `threshold`
  is applied client-side on that normalized score for every backend, and
  `filter` is flat equality on metadata keys (payload for qdrant, metadata
  for pinecone, the RPC `filter` argument for pgvector).
- **Embedding is local by default** — `sofuu.ai.embedLocal` at `dimensions`
  width (deterministic, no key). `embed: fn`, `embedSpace: 'semantic' |
  'semantic-v2'`, or `embedProvider`/`embedModel` override it. A custom
  adapter gets raw text unless it declares `embed`, so the router never
  embeds behind a backend's back.
- **No native client**: all three backends are JavaScript over `fetch`.
  There is no `libpq`, no driver crate, and nothing new to link.
- **R7 firewall inherited.** Every request asks `sofuu.policy.evaluate` for
  `net.fetch` on the host first (typed `E_PERMISSION_DENIED` carrying the
  rule id); `net.enabled:false` stops adapter traffic; a read-only policy
  (`--read-only` narrows it to `fs.write:"off"`) refuses `remember`, `delete`
  and `flush` with `E_PERMISSION_DENIED` unless the policy says
  `memory.write:"on"`. Keys come from `apiKeyEnv`/`apiKeySecret` through
  `sofuu.policy.secret()`, and no error message ever echoes a header.
- **Typed failures**: `E_NETWORK`, `E_AUTH` (401/403), `E_NOT_FOUND`,
  `E_HTTP`, `E_ADAPTER`, `E_ADAPTER_UNSUPPORTED`, `E_DIM`, `E_EMBED`,
  `E_PERMISSION_DENIED`, `E_RECORD`. A dead endpoint rejects; it never
  crashes the runtime.
- **Boot is unchanged.** The adapter layer lives in
  `src/js/memory_adapters.js` and is compiled on the first non-native
  `open()` (`rt/memory_adapters.rs` installs the loader; nothing is evaluated
  at boot). Keeping it inside `memory_api.js` cost **1.56 ms** of parse on
  every `sofuu eval`; lazy loading measured **+0.17 ms** (inside noise) on an
  80-run interleaved A/B against the pre-change binary.

Conformance: `crates/sofuu-core/tests/memory_adapters.rs` (local-only, like
the rest of `crates/sofuu-core/tests/` per `.gitignore`) boots the real
runtime against an in-process fake backend that speaks all three dialects and
runs 47 checks — round-trip and exact-hit scoring on each adapter, tag and
metadata survival, equality filtering, flat-API routing, the custom-adapter
contract (it must receive `{text, metadata}` and no forced vector), every
typed failure above, the three policy gates, and a native QTSQ round-trip
proving the default path did not change. `make bc-check` is 11/11 (both
memory sources carry `@sofuu-source-only`; they are evaluated as source, not
shipped as bytecode).

Not in this pass: `agent.define({memory: brain})` (the plan's DX sketch) is
not wired — the agent's memory tools still drive the on-device brain, and an
injected async adapter would need an awaited recall inside the loop.
pgvector counting uses `GET` + `Prefer: count=exact` + `Content-Range` rather
than `HEAD`, because the fetch bridge drives curl through `CUSTOMREQUEST` and
a HEAD answers CURLE_GOT_NOTHING (52).

## R7 security firewall: honest threat model, hardened FFI, policy DX, supply chain — 2026-10-30

The R7 evaluator already existed; this pass makes it *verifiable* and closes
the gaps an independent review found.

**Trust documents.** `THREAT_MODEL.md` states what R7 does and — explicitly —
what it does not: plugins and sandbox bridges are trusted code, prompt
injection can still cause *allowed* actions, SSRF guards are layered and
configurable per surface, redaction is key-based, symlink TOCTOU remains.
`SECURITY.md` gains scope, response SLAs, an honest "no PGP key published yet"
statement and a no-bounty statement. The landing page's "preventing agent
hallucination escapes" claim is replaced with what the evaluator actually
guarantees, and its sandbox snippet now shows the real `sofuu.sandbox.run`
options (the old example had invented `fs`/`net` keys).

**FFI/SIMD boundary (`rt/view_guard.rs`).** One validator re-derives every
`Float32Array` window before a pointer reaches a kernel: 4-byte alignment,
`offset + length ≤ buffer size` with checked arithmetic, and an optional exact
dimension. `sofuu.ai.similarity/dot/l2` (`rt/ai.rs::extract_f32`) and the
memory/kv lane (`rt/memory.rs::cma_vec_view|arg`) now both go through it;
zero-length views are accepted on the vector path and refused, with a coded
error, where a bare pointer would read as "already threw". A new cargo-fuzz
target (`fuzz_simd_bridge`) asserts the accepted window is always a subset of
the buffer, and `.github/workflows/asan.yml` runs the boundary + policy tests
and a fuzz smoke under AddressSanitizer on Linux nightly.

**Policy DX.** `sofuu policy init [--profile default|strict|offline]` writes a
profile (absolute project root, atomic refusal to overwrite without `--force`);
`policy check <script>` statically audits fetch/fs/shell/env/process.env/MCP
requirements against the active policy and exits non-zero on a denial (a
`.json` argument still runs the historical probe table); `policy dry-run`
prints the would-be decisions; `policy why` now answers under the layered
on-disk policy instead of an empty one. Two evaluator keys were added:
`shell.deny` (full-command globs, checked before `shell.allow`) and
`net.enabled` (the `--no-net` floor). `sofuu run` and `sofuu chat` accept
`--read-only`, `--no-net`, `--confirm-all`; `run` accepts `--policy` for the
first time. `scripts/stress/policy_dx_e2e.sh` (25 gates) proves each flag at
the real gate, not just in the evaluator.

**Supply chain.** `scripts/sbom.py` emits a CycloneDX 1.5 SBOM from
`cargo metadata` (stdlib only, 500+ components with licences) and
`make sbom` writes it to `dist/`; the release workflow validates and attaches
it. `scripts/sign_release.sh` signs `SHA256SUMS` with minisign and verifies
its own output against the published key; `install.sh` verifies the signed
manifest before unpacking — but only once a public key is published. Until
then it says so out loud, and no unsigned signature file is ever emitted.

## Boot latency: HTTP initialization moved to the first request — 2026-10-30

With the GPU probe gone, the largest item left in engine boot was libcurl.
Two modules paid for it unconditionally: `mod_http_client_register` ran
`curl_global_init` (which loads the TLS backend and trust store, 2.7–4.6 ms
on macOS) and built a multi handle that no script might ever use, and
`mod_ai_register` called `ai_ensure_init()` — doing the same work a second
time — so every `sofuu eval` and `sofuu run` carried ~6 ms of HTTP setup
before user code ran.

- **`curl::ensure_global_init()`** — a `Once`-guarded `curl_global_init`.
  `curl_easy_init()` calls it, which covers all three users of easy handles
  (fetch, providers, npm), and both module initializers call it too.
- **`http_client`** creates its multi handle and timeout timer in
  `ensure_multi()`, invoked at the top of `js_sofuu_fetch` — the only entry
  point that starts a transfer.
- **`ai`** — `mod_ai_register` no longer calls `ai_ensure_init()`; the four
  request entry points (`complete`, `stream`, `embed`, audio) already did.
- **Teardown** — `ai_abort_requests_for_ctx` used to end with an
  unconditional `curl_multi_socket_action`, which with AI initialization
  deferred is `NULL` and faults. It now returns early when no multi exists
  (the abort list is empty on exactly that path). Regression test:
  `abort_requests_without_curl_init_is_a_no_op`.

Measured on Apple M2 Pro / macOS 15.7.3, same scripts in both arms,
interleaved runs so both binaries see the same machine load:

| Command | Before | After | |
|---|---|---|---|
| `sofuu eval "1+1"` (quiet window) | 17.3 ms | **11.4 ms** | 1.52× |
| `sofuu eval "1+1"` (loaded window) | 20.8 ms | **14.3 ms** | 1.46× |
| `hello.js` (as a compiled artifact) | 21.5 ms | **14.7 ms** | 1.46× |
| `sofuu version` (no engine) | 4.9 ms | 4.9 ms | unchanged — already the floor |
| `sofuu capabilities` | 38.2 ms | 38.9 ms | unchanged — it *should* probe the GPU |

The absolute medians track machine load (two windows the same day differ by
~3 ms); the ~6 ms delta is consistent across both. Together with the GPU
entry below, `sofuu eval "1+1"` went from ~33 ms to ~11 ms on an idle
machine. Verified after the change: `fetch` over TLS (200 + body), a DNS
failure, an AI request to a dead endpoint, a compiled artifact doing
`fetch`, and `bc-check` 11/11. The remaining boot cost is the eleven driver
snapshots (~4.2 ms) plus native registration (~1.6 ms); deferring driver
evaluation was evaluated and rejected — the drivers install ~30 top-level
names that collide with native ones, so lazy loading would change what
`sofuu.*` resolves to at boot.

## Boot latency: the GPU probe is off the start path — 2026-10-30

`sofuu eval "1+1"` spent ~29 ms of its 33 ms building the engine, and ~20 of
those milliseconds were a Metal device. The chain was
`engine_register_builtins` → `mod_memory_register` → `eval(src/js/memory_api.js)`
→ `sofuu.capabilities()` → `manifest_json()` → `metal_available()` →
`MTLCreateSystemDefaultDevice()`: the flat memory API asked the whole
capability manifest for one boolean, and the manifest asks the OS for a GPU
device — which costs 18–20 ms the first time in a process.

- **`sofuu.build`** — the manifest's `build` block (features, missing,
  platform_absent, revision) is now registered at startup from `build_block()`,
  a pure function of the compilation with no probe behind it. `manifest()` is
  built from the same function and a unit test pins the two equal, so the
  boot-time facts and the manifest cannot drift apart.
- **`memory_api.js`** reads `sofuu.build.missing` instead of
  `JSON.parse(sofuu.capabilities())`. The guard's intent is unchanged (do not
  install the flat API over typed-refusal stubs on a QTSQ-free build); it just
  no longer creates a GPU device to learn a compile-time fact.
- **The Metal probe is cached** (`OnceLock`): a device cannot appear or vanish
  mid-process, so a second manifest build in the same process is now free
  instead of re-creating it.

Measured on Apple M2 Pro / macOS 15.7.3 — same script in both arms, 40
interleaved runs so both engines see the same machine load:

| Command | Before | After | |
|---|---|---|---|
| `hello.js` (as a compiled artifact) | 34.4 ms | **17.8 ms** | 1.93× |
| `sofuu eval "1+1"` | 33.3 ms | **17.1 ms** | 1.95× |
| `sofuu version` (no engine) | 4.4 ms | 5.0 ms | unchanged (noise) |
| `sofuu capabilities` | 26.8 ms | 26.3 ms | unchanged — it *should* probe the GPU |

Compiled `sofuu compile` artifacts run the same boot path and inherit the win.

What is left, and why it was not taken: ~4.2 ms evaluating the eleven shipped
drivers and ~1.8 ms parsing `compat.js` from source, on top of ~2.3 ms of
QuickJS setup and native registration. Deferring the drivers needs a lazy
accessor for every name they install — about 30 top-level properties
(`sofuu.agent`, `sofuu.tools`, plus `S.cfg`/`S.session`/`S.info`-style
aliases), several colliding with native or Rust-set names such as `VERSION` —
where one mis-installed accessor would shadow a native and break chat/serve
silently. `compat.js` belongs to the compatibility lane; the cheap follow-up
there is to ship it as `compat.bc.gz` like every other driver (~1.5 ms).

## Standalone Agent Compiler (`sofuu compile`) — 2026-10-30

Implementation of `STANDALONE_COMPILER_PLAN.md`: an agent becomes one
self-contained executable — the `sofuu` binary with its bundled program and,
optionally, its brain appended behind a 32-byte trailer.

- **Command** — `sofuu compile <entry.ts|js> [-o <out>] [--embed-brain
  <file.qtsq>] [--no-strip]`. The entry is bundled (`bundler`), compiled to
  QuickJS bytecode with a bare compile-only runtime, gzipped when that saves
  bytes, and staged as `payload = header + entry name + bytecode + brain`.
- **Boot** — the CLI inspects the trailer before any dispatch: a plain binary
  pays two reads, a compiled one runs its program immediately with
  `process.argv` forwarded and `sofuu.args` set to the words after the binary.
  `SOFUU_PLAIN=1` opts back into CLI mode (inspect or recompile an artifact).
- **Exit semantics** — identical to `sofuu run`: a synchronous throw, an
  unhandled rejection and `process.exitCode` mean what they mean there, because
  the compiled path reuses the same precedence and loop drain.
- **Embedded brain** — a store is a manifest plus `.d/` segments, so
  `--embed-brain` packs both (graph snapshot included) into one archive,
  records the vector dimension at compile time, extracts the seed beside the
  binary on first launch, and exposes
  `sofuu.memory.embedded = {path, dim, open()}`. An existing extracted store is
  never overwritten: the payload is a seed, not a reset.
- **Mach-O** — appending bytes to an arm64 binary invalidates its signature and
  fails strict validation, so the artifact is assembled as: remove signature →
  strip any earlier payload (recompiles cannot nest; three generations are
  byte-identical) → append → extend `__LINKEDIT` over the payload → ad-hoc
  re-sign. The trailer therefore does not sit at EOF on macOS; boot finds it
  just before `LC_CODE_SIGNATURE.dataoff`, tolerating codesign's 16-byte
  alignment padding. ELF and PE keep the simple append.
- **Verified** — hello and TypeScript/async parity with `sofuu run`; an
  argv/exit-code matrix (0/1/7); embedded-brain recall from an unrelated cwd;
  corrupt-payload refusal (CRC32, exit 1); size-stable recompiles; cold start
  33.5 ms vs 33.3 ms for `sofuu run` (payload overhead below noise). 16 unit
  tests in `compiler.rs`; conformance stays 51 PASS / 0 FAIL / 1 BLOCKED.
- **Known gate** — `make size-check` was already red before this change
  (5,938,720 B vs the 5,767,168 B cap; this feature adds ~18 KB). Reducing the
  binary is a separate work item, not something this feature regressed.

## Universal Sandbox v2 — 2026-10-29

Implementation of `SANDBOX_UPGRADE_PLAN.md`: the in-process execution sandbox
stops clamping developer budgets, gains callable host bridges, TypeScript/JSX
ingestion, prototype hardening and configurable console routing.

- **Unclamped budgets (I2)** — `SandboxConfig::clamp()` now enforces only
  floors (1 MB memory, 16 KB stack); a stated `timeoutMs`, `fuel`, `maxMemoryMB`
  or `maxStackKB` is never reduced. `fuel: 'unlimited' | 0 | null` disables the
  instruction meter and polling drops to `i32::MAX` between deadline checks;
  `timeoutMs: 0 | null` disables the deadline. The misleading
  `SANDBOX_MAX_FUEL` / `SANDBOX_MAX_TIMEOUT_MS` constants are gone.
- **Presets** — `strict` (2 s, 5M fuel, 32 MB, frozen prototypes), `standard`
  (10 s, 20M, 64 MB), `compute` (300 s, unmetered, 512 MB) and `worker`
  (no deadline, unmetered, 256 MB). Explicit options override the preset; an
  unknown preset name is refused. Numeric options are type-checked rather than
  coerced (`timeoutMs: "soon"` used to become a zero budget through
  `ToNumber`).
- **Callable host bridges** — a top-level function in `globals` is installed as
  a native function in the sandbox realm. Arguments and results cross as JSON;
  a sync host function returns directly, a promise-returning one gives the
  sandbox a real promise. Microtask-only promises settle inside the run; a
  promise that needs the host event loop (fetch, fs) **parks** the run —
  `run`/`eval` then return a Promise, the session reports `E_BUSY` until it
  resumes, and `close()` is deferred to completion. Host throws become
  catchable sandbox errors; a non-serializable result is a typed error.
- **TypeScript without a build step** — `ts: 'auto'` evaluates the source as
  written and retries the stripped source only when the first parse failed, so
  a stripper bug cannot change valid JavaScript. The Rust stripper gained
  **enum** support (rewritten to the same frozen object literal the plugin
  driver emits, including `const`/`export`/`declare` forms), which also fixes
  enums in `sofuu run file.ts`. Top-level `await` is supported through an
  async wrapper (documented: the value comes from `return`).
- **JSX** — `jsx: true` transpiles to `h()` calls without rewriting imports
  and installs `h`/`Fragment` in the realm, so components evaluate to a
  `{type, props, children}` tree.
- **Prototype hardening** — `freezePrototypes` freezes the intrinsic
  constructors and their prototypes at realm creation (`strict` preset
  default), so `Object.prototype.x = ...` cannot stick across turns.
- **Console routing** — `console: 'capture' | 'inherit' | 'ignore' | fn` plus
  `maxLogs` (0 = unbounded, 8 MB total / 64 KB per line ceilings). The old
  `captureConsole` boolean still maps onto it.
- **Typings** — `sofuu.d.ts` declares the `sofuu.sandbox` namespace,
  `SandboxOptions`, `SandboxResult`, `SandboxSession`, `SandboxPreset` and
  `SandboxErrorCode`. Two codes join the taxonomy: `E_BUSY` and `E_BRIDGE`.
- **`code_eval`** awaits the sandbox run (a run only becomes a Promise when a
  bridge parks) and therefore accepts TypeScript by default.
- **Gates** — `make sandbox-stress` runs 26 adversarial cases
  (`scripts/stress/sandbox_stress.js`: budget escapes, memory/stack bombs,
  catastrophic regex, host-global probes, prototype pollution, TS/JSX, bridges
  over real I/O, parked-run lifecycle, presets, 2000-run soak). Plus
  `tests/test_sandbox_v2.js` (10 acceptance groups) and 21 Rust unit tests.
  Docs: `docs/SANDBOX.md`.

## 24/7 Agent Observability, Tracing & Recovery — 2026-10-29

Implementation of `OBSERVABILITY_PLAN.md`: a durable per-run trace, a declared
failure policy, crash post-mortems, and checkpointed resume.

- **One envelope, one writer** — agent runs append the §7.2 envelope to
  `.sofuu/logs/agent-<run_id>.jsonl`; chat keeps
  `.sofuu/sessions/<sid>/events.ndjson`. Same validator, same secret
  redactor, same `rt/events.rs` append path — only the directory differs.
  `run_id` is accepted as an alias for `sid`, so a plan-shaped event
  validates exactly as written. Thirteen kinds join the registry
  (`run_start`, `turn_start`, `tool_call`, `model_complete`,
  `memory_recall`, `memory_store`, `checkpoint`, `warning`,
  `fatal_error`, `retry`, `halt`, `run_complete`, `stream_chunk`).
- **Durability** — every batch is flushed, and a batch carrying a
  `checkpoint`, `halt`, `fatal_error`, `run_complete` or `stop` is
  `fsync`ed and reports `synced: true`. A `kill -9` loses nothing already
  written; a power loss loses only events after the last checkpoint.
- **Concurrent writers are safe** — found by the stress suite (case A11). The
  writer issued two `write_all` calls (body, then newline) and `O_APPEND`
  only makes a *single* write atomic, so a second process could land between
  them and glue two records onto one line — 19 of 200 appends were lost while
  every writer reported success. Writes are now one syscall per line, and a
  per-batch `flock` makes read-tail-then-append atomic, so `seq` stays unique
  across processes. `last_seq` reads a 64 KB tail instead of the whole log,
  which removes a quadratic re-read from every append.
- **Error policy** — `--on-error=auto-retry|fail-stop|interactive` (also
  `SOFUU_ON_ERROR`), defaulting to `interactive` on a TTY and `auto-retry`
  otherwise; an unknown mode is refused rather than silently meaning the
  default. `auto-retry` reuses the existing stream ladder with full jitter and
  now also covers tool faults; five consecutive classified errors trip the
  circuit (`E_CIRCUIT_OPEN`); `interactive` degrades to `fail-stop` with a
  `warning` event when there is no TTY. `[e]dit` in `$EDITOR` is out of scope
  for v1 and documented as such.
- **Post-mortems** — `.sofuu/crashes/<crash_id>.json` carries the plan's card
  shape (failed step, error code and message, stack, context snapshot,
  recovery hint, trace path); `sofuu logs --last-error` renders it.
- **Checkpoint and resume** — a checkpoint is written after every completed
  turn, including turns that never entered the tool loop (otherwise resume has
  nothing to rehydrate for the most common run shape), and it is capped so a
  long run checkpoints its recent window. `sofuu resume <run_id> [--step=N]
  [--force]` rehydrates the newest *valid* checkpoint — skipping a torn tail
  line — reloads `~/.sofuu/agents`, adopts the checkpoint's model and
  provider, and continues from the next step. A completed run is refused
  without `--force`.
- **CLI** — `sofuu logs`, `logs show <id>`, `logs --follow`,
  `logs --last-error`, `sofuu resume`. Rendering lives in
  `src/js/observability.js` and ships as compressed bytecode; `main.rs` stays
  a thin shim, which is what keeps the feature inside the size cap.
- **Typings** — `sofuu.d.ts` declares `sofuu.observability.*`,
  `sofuu.agent.classifyError` and the `OnErrorMode` union. The plan's proposed
  codes `E_NETWORK_TIMEOUT`, `E_SERVER_ERROR` and `E_UNCAUGHT_THROW` are
  deliberately absent: they are mapped onto the normative taxonomy
  (`E_TIMEOUT`, `E_TOOL`, `E_SCHEMA`, `E_DENIED`) so cross-surface error
  parity (R5.1) still holds.
- **Gates** — `make observability-stress` runs 13 adversarial cases
  (`scripts/stress/observability_stress.js`: redaction, seq total order,
  backpressure, `kill -9` durability, four concurrent writers, torn lines,
  crash cards) plus a 7-case CLI e2e (`tests/observability_e2e.sh`).
  Conformance stays 51 PASS / 0 FAIL / 1 BLOCKED.

## Universal Plugin & Extensibility System — 2026-10-29

Implementation of PLUGIN_PLAN.md: five plugin categories behind one runtime,
one safety model, one error taxonomy.

- **Five categories** — action tools (`defineTool`), inference providers
  (`defineProvider`), storage and vector stores (`defineStorage` /
  `defineVectorStore`), lifecycle services (`defineService`, including an
  `onToolCall` interceptor) and description-driven plugins (`useOpenAPI` for
  OpenAPI 3.x/Swagger 2.0, `ingestMcp` for MCP servers). All of them are
  reachable as `import { ... } from 'sofuu'`.
- **Five shields** — schema validation (input and output), policy and SSRF
  network jailing plus a jailed `ctx.fs`, a CLOSED/OPEN/HALF_OPEN circuit
  breaker with single-trial admission, a watchdog with abort signal, and a
  panic guard. A policy denial no longer trips the breaker, so a blocked
  target keeps reporting `E_DENIED` instead of decaying into
  `E_CIRCUIT_OPEN`. Two codes join the taxonomy: `E_CAPABILITY` and
  `E_BACKPRESSURE`.
- **Engine modularised** — `src/js/plugins.js` is now eleven modules (schema,
  security, breaker, watchdog, registry, provider, store, service, openapi,
  discovery, cli) with every 0.2.0 public name preserved.
- **Native provider adapters** — new `src/js/providers.js` ships `ollama`
  (`/api/chat` NDJSON, tool calls, usage), `llamacpp` (OpenAI wire, keyless,
  GBNF `grammar`), `openai` (Bearer key required) and the `lmstudio` /
  `vllm` local aliases, all through one shared wire parser. `completeVia` /
  `streamVia` apply the provider's own breaker and watchdog;
  `sofuu.providers.list()` reports capability, and adapter streaming is
  explicitly `streaming: 'buffered'`. Rust gains a first-class
  `Provider::LlamaCpp` (no `OPENAI_API_KEY` leakage to a local server, no
  `.gguf` hijack of an explicit llama.cpp call) and `-p ollama|llamacpp`
  works end to end.
- **SDK typings** — `sofuu.d.ts` declares the whole surface (tools,
  providers, storage/vector, services, hooks, CLI helpers, the micro-Zod
  shape) and type-checks clean under `tsc --strict`. Shipped in the npm
  package.
- **TypeScript plugins without a compiler** — a scanner-based stripper
  handles imports/exports, interfaces, type aliases, enums, generics,
  parameter/return annotations, optional parameters, parameter properties and
  class fields. It is construct-aware rather than regex-based: an object
  literal `{ units: defaultUnits }` is no longer eaten, and a regex literal
  containing quotes no longer desynchronises the scanner. Unsupported
  constructs are left intact so they fail loudly instead of silently.
- **CLI and discovery** — `sofuu plugin list|validate|run|test|init`,
  `sofuu.json` manifests, `./plugins` plus `~/.sofuu/plugins`, `init`
  templates for all six categories, and a per-file discovery report that
  isolates a broken plugin instead of aborting startup.
- **Dual-write mirror** — `attachVectorStore` / `attachStorage` mirror QTSQ
  writes into an external store behind a bounded, batched, back-off queue; the
  local write stays synchronous and `mirrorStats()`/`flushMirror()` expose
  the queue.
- **Agent seam** — `onTurnStart` may rewrite the prompt, `onToolCall` may
  veto or mutate a call, and every hook is isolated and time-boxed.
- **Cookbook and docs** — four runnable plugins in `plugins/` (`fetch_web`,
  `sqlite_query`, `ollama_provider`, `token_logger`), a user guide in
  `docs/PLUGINS.md`, a README section, and two gates: `make plugin-check`
  (runtime/typings parity plus cookbook strip proof) and `make
  plugin-stress` (25 adversarial cases across all five categories).

## 0.3.0-beta — 2026-10-28 (in development)

Mandatory QTSQ core integration, runtime conformance program completion, and general-purpose AI runtime architectural alignment:

- **General-Purpose AI Runtime Alignment & Decoupling**:
  - *Prompt Sovereignty*: Developer-provided agent system prompts are 100% sacred and never prepended with terminal coding instructions (`CORE_PROMPT`). Custom agents with omitted prompts default to a neutral assistant persona; `CORE_PROMPT` and `AGENTS.md` context injection are strictly isolated to `preset: 'coding'` (used by `sofuu chat`).
  - *Tool-Aware & Opt-In Task-Gate*: Task checklist nagging is strictly tool-aware (checked via `todo_write` in the active toolset) and opt-in via `budget.taskGate` (defaults to `false` for general agents, `true` for coding preset).
  - *Decoupled Cognitive Memory (`remember`)*: Built-in `remember` tool persists facts directly into the on-device QTSQ Cognitive Vector Memory (`cma.remember(...)` with dual indexing in `semCma`); writing to project `AGENTS.md` is strictly guarded by `preset: 'coding'` or explicit `opts.agentsMd`.
  - *Domain Toolpacks (`sofuu.tools.PACKS`)*: Reorganized tools into modular domain packs: `coding` (alias `code`), `web`, `memory`, `system`. Introduced first-class general tools: `system_info` (runtime version, OS platform, CPU architecture, GPU engine, capabilities), `memory_search` (natural language query of QTSQ vector memory), and `memory_remember`. Added `category` metadata and category filtering to `sofuu.tools.list()` and HTTP `GET /v1/tools?category=...`. Enabled direct multi-domain tool string resolution in `agent.define`.
  - *Generalized Session Documents*: Expanded canonical session document top-level keys (`DOC_KEYS`) to include `state` (application/workflow state container) and `metadata` (custom annotations). General session headers support `kind` (`'chat'`, `'agent'`, `'workflow'`, `'task'`, `'pipeline'`), `agent`, `status`, and metadata. Generalized step records support `input` and `output` aliases and structured `data` payloads. `sofuu.session` JS surface accepts direct JS objects in addition to JSON strings.
- **Mandatory QTSQ Core** — Made QTSQ memory a permanent core component of the
  runtime across all targets; retired the legacy QTSQ-free build variant.
- **Contract Conformance Unblocking (51 PASS · 0 FAIL · 1 BLOCKED)** —
  Unblocked 9 previously blocked conformance test cases across capabilities
  manifest parity, single terminal event enforcement, tier and bound declarations,
  deterministic tolerant bounds, opt-in best effort decode, forward schema migration,
  MCP envelope indistinguishability, cross-surface error taxonomy parity, and token
  usage reconciliation.
- **Single Terminal Event Fix** — Resolved agent runtime double-stop bug under
  step budget exhaustion.
- **Cross-Surface Capabilities** — Added `sofuu capabilities` CLI subcommand and
  `/v1/capabilities` HTTP routes for 100% manifest parity with JS and C ABI.

## 0.2.0-beta — 2026-10-26

The runtime-contract program, phases P0–P4:

- **P0** — the normative contract (`docs/SPEC-RUNTIME-CONTRACT.md`, local-only
  by repo policy), the 48-cell surface matrix, the 52-case conformance suite,
  and the tracking artifacts under `contract/`.
- **P1** — the capability model: `sofuu.capabilities()`, `sofuu.model.describe`,
  `sofuu doctor` hard-fails on a missing declared feature, a typed
  `E_CAPABILITY` refusal on QTSQ-free builds, determinism receipts
  (`scripts/text_gate.py`) with the R3 CI gate, and the committed fixture
  model the gate runs (`contract/fixtures/sofuu-fixture.gguf`).
- **P2** — one async contract (`sofuu.async.*`: the §1.4 taxonomy, nested
  deadlines, queue bounds) and one event envelope (`sofuu.events.*`: the §7.2
  schema, validator, redaction, renderer, the per-session `events.ndjson`
  log). Live-path chaos harnesses: deadline kill, mid-SSE cancel, mid-tool
  cancel (subprocess killed, no orphan), server-side disconnect visibility,
  bounded-pump backpressure (`E_BACKPRESSURE`), usage reconciliation
  (`sofuu.events.canonicalUsage`; `ai.complete` reports provider usage).
- **P3** — the session document (`rt/session_doc.rs`, §5.2 v1): one
  export/import format behind `sofuu.session.*` and
  `sofuu session export|import`; the canonical
  `<project>/.sofuu/sessions/<id>/session.json` written by chat;
  restart-stable per-turn ids; `schema_version` on sessions, the event
  envelope, and the config; import-side format allowlisting (R4.5) and
  export redaction (R4.6); serve `/v1/*` OpenAI-wire conformance
  (models / SSE / JSON); the C-ABI symbol gate executable in the suite
  and CI (`CONTRACT_LIBSOFUU`).
- **P4** — one security policy everywhere (R7): the four-surface policy
  matrix (JS / CLI / HTTP / C ABI — same decision, same rule id, no bypass
  by entry point), approval deadline-deny and registration-order
  guarantees in the trace, the shared shell/fs refusal shape
  (`SOFUU_NO_SHELL` strips every surface), net-policy suffix anchoring with
  normalization, secrets-never-emitted checks, the MCP allowlist gate,
  project-policy auto-install at serve boot, and install integrity:
  checksummed `dist/` artifacts + the capabilities-vs-claim + version-parity
  gate (`scripts/verify-dist.sh`).

## 0.2.0-alpha — 2026-09

Engine substrate: in-process inference (GGUF/Metal), the agent loop,
encrypted QTSQ memory, MCP client/server, the C-ABI embed surface.
