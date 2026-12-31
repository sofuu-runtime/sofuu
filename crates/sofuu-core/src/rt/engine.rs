// rt/engine.rs — QuickJS engine lifecycle + file evaluation (M10).
//
// Port of the retired `src/engine/engine.c` + `src/sofuu.c` +
// `src/repl/repl.c` (the REPL loop itself has lived in Rust main.rs since
// M0 — only `engine_eval_repl` + `repl_inspect` moved here, verbatim).
// The C ABI is preserved exactly: `sofuu_init` / `sofuu_eval_file` /
// `sofuu_eval_string` / `sofuu_run_jobs` / `sofuu_destroy` /
// `sofuu_get_engine` (sofuu.h), `engine_eval_repl` + `sofuu_engine_ctx`
// (engine.h, consumed by sofuu-ffi's SofuuRuntime), and the ESM module
// loader symbol registered with QuickJS (`sofuu_module_loader`).
//
// Boot order (byte-identical to engine.c):
//   JS_NewRuntime → memory limit (512MB) → GC threshold (64MB) →
//   JS_NewContext → js_init_module_std/os → JS_SetModuleLoaderFunc →
//   rejection tracker (sofuu_rt_install_rejection_tracker) → sofuu_loop_init.
// `engine_register_builtins` calls every mod_*_register in the C order
// (property insertion order is JS-visible), then builds the capital-S
// `Sofuu` convenience aliases with the same dup/ownership semantics.
//
// The ESM loader is the one piece with real logic: resolve_module_path's
// canonicalize/fallback ladder (realpath semantics), the TS strip hook
// (sofuu_ts_strip_rs), the CJS wrapper (is_cjs/cjs_to_esm), and the
// loader-base handoff for transitive imports — all behavior-for-behavior
// with the C original, including its "return a best guess so the error
// message names a useful file" fallbacks.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use crate::ffi_exports::sofuu_ts_strip_rs;
use crate::modules::{
    console::mod_console_register,
    process::{mod_process_cleanup, mod_process_register, process_dispatch_uncaught},
};
use crate::rlm::js_api::sofuu_rust_register_engine_js;
use crate::ml::mod_ml_register;
use crate::rt::{
    ai::mod_ai_register,
    budget_governor::{BudgetGovernor, WorkerClass},
    cjs::{cjs_to_esm, is_cjs, mod_cjs_register},
    event_loop::{
        sofuu_loop_alive, sofuu_loop_run, sofuu_loop_tick_nb,
    },
    fs::mod_fs_register,
    http_client::mod_http_client_register,
    http_sse::mod_http_sse_register,
    http_server::mod_http_server_register,
    mcp::mod_mcp_register,
    npm::npm_resolve,
    process_spawn::mod_subprocess_register,
    promise::{sofuu_rt_install_rejection_tracker, sofuu_rt_report_pending_rejections},
    timer::mod_timer_register,
};
use sofuu_ffi::qjs;

/// Optional wall-clock budget for the event-loop drain performed by
/// [`engine_eval_file`] and [`eval_source`]. Zero (the default) means "run
/// until idle" — the normal CLI/agent semantics. `sofuu ui snapshot` sets a
/// small budget so an app with a live `setInterval` (dashboards, market
/// tickers) captures its first frames instead of blocking on the interval
/// forever.
static EVAL_DRAIN_BUDGET_MS: AtomicUsize = AtomicUsize::new(0);

/// Bound event-loop drains performed by the eval entry points to `ms`
/// milliseconds. Call with `0` to restore the normal run-until-idle contract.
pub fn set_eval_drain_budget(ms: usize) {
    EVAL_DRAIN_BUDGET_MS.store(ms, Ordering::SeqCst);
}

fn eval_drain_budget() -> Option<std::time::Duration> {
    match EVAL_DRAIN_BUDGET_MS.load(Ordering::SeqCst) {
        0 => None,
        ms => Some(std::time::Duration::from_millis(ms as u64)),
    }
}

/// Drain the event loop the way `sofuu run` does, or — when a budget is set —
/// tick it for at most that long. The bounded mode uses non-blocking UV turns
/// so a 5-second refresh timer cannot stretch a one-shot capture to 5 seconds;
/// a 3 ms pause keeps the wall clock near-real-time for 16 ms animations.
unsafe fn drain_event_loop(ctx: *mut qjs::JSContext) {
    let Some(budget) = eval_drain_budget() else {
        unsafe { sofuu_loop_run(ctx) };
        return;
    };
    let started = Instant::now();
    loop {
        unsafe { sofuu_loop_tick_nb(ctx) };
        if run_status(ctx).fatal || !sofuu_loop_alive() {
            break;
        }
        let elapsed = started.elapsed();
        if elapsed >= budget {
            break;
        }
        std::thread::sleep((budget - elapsed).min(std::time::Duration::from_millis(3)));
    }
}

/// The public runtime handle — mirrors `struct SofuuRuntime { SofuuEngine
/// *engine; }` (src/sofuu.c). sofuu-ffi's `CSofuuRuntime` has the same
/// layout; only the final binary links the two sides together.
#[repr(C)]
pub struct SofuuRuntime {
    engine: *mut c_void,
}

/// `struct SofuuEngine { JSRuntime *rt; JSContext *ctx; }` (engine.h).
///
/// A5 adds a third, Rust-only tail field: the `QjsHeap` Arc handed to
/// `JS_NewRuntime2` as the malloc opaque. The C ABI only ever reads `rt` and
/// `ctx` (via `sofuu_engine_ctx`), so their offsets are unchanged.
#[repr(C)]
pub struct SofuuEngine {
    rt: *mut qjs::JSRuntime,
    ctx: *mut qjs::JSContext,
    heap: *mut std::ffi::c_void,
}

// Two real QuickJS exports the ffi bindings do not mirror yet. Declared here
// (rather than guessed at call sites) so the ABI stays quickjs.h's:
//   JS_DefinePropertyGetSet — process.exitCode is an accessor, not a plain
//   data property, so a script cannot desynchronise it from the runtime.
//   JS_NewBigInt64 — process.hrtime.bigint() (R-16).
unsafe extern "C" {
    fn JS_DefinePropertyGetSet(
        ctx: *mut qjs::JSContext,
        this_obj: qjs::JSValueConst,
        prop: qjs::JSAtom,
        getter: qjs::JSValue,
        setter: qjs::JSValue,
        flags: c_int,
    ) -> c_int;
    fn JS_NewBigInt64(ctx: *mut qjs::JSContext, v: i64) -> qjs::JSValue;
}

// ── C-01: truthful process exit status ────────────────────────────
//
// QuickJS reports a failing MODULE evaluation by rejecting the module's own
// promise (`js_evaluate_module` → resolving_funcs[1]) and handing that
// promise back from JS_Eval — JS_Eval does not return JS_EXCEPTION. The
// host rejection tracker therefore saw a top-level throw as an "unhandled
// promise rejection" (twice: the module promise plus the async module
// function's internal promise) and the CLI, seeing rc == 0, exited 0.
//
// The status below is what the CLI turns into a process status:
//   * has_uncaught_error — a fatal error escaped the script (sync throw,
//     unhandled rejection, microtask-queue overflow). Read once the event
//     loop is idle: the process then exits 1 unless the script chose a code.
//   * exit_code — `process.exitCode` (Node semantics): a script can pick the
//     status without calling process.exit(); it wins over the default.
//   * fatal — the substrate itself failed (heap ceiling hit while draining
//     the microtask queue). The loop must stop instead of spinning on a
//     queue QuickJS can no longer grow.
//
// Per-context, because several engines can share one process (the C API
// does) and a fresh engine must not inherit a dead engine's status. The
// engine is single-threaded, so a thread-local map keyed by JSContext is
// exact.

#[derive(Default, Clone, Copy, Debug)]
pub struct RunStatus {
    pub has_uncaught_error: bool,
    pub exit_code: Option<i32>,
    pub fatal: bool,
}

thread_local! {
    static RUN_STATUS: RefCell<HashMap<usize, RunStatus>> = RefCell::new(HashMap::new());
}

fn status_key(ctx: *mut qjs::JSContext) -> usize {
    ctx as usize
}

fn with_status<R>(ctx: *mut qjs::JSContext, f: impl FnOnce(&mut RunStatus) -> R) -> R {
    RUN_STATUS.with(|m| f(m.borrow_mut().entry(status_key(ctx)).or_default()))
}

/// Record that a fatal error escaped the script.
pub fn note_uncaught_error(ctx: *mut qjs::JSContext) {
    if !ctx.is_null() {
        with_status(ctx, |s| s.has_uncaught_error = true);
    }
}

/// Record a substrate failure that must stop the event loop.
pub fn note_fatal(ctx: *mut qjs::JSContext) {
    if !ctx.is_null() {
        with_status(ctx, |s| {
            s.has_uncaught_error = true;
            s.fatal = true;
        });
    }
}

/// `process.exitCode` setter — `None` clears it (`= undefined`, Node).
pub fn note_exit_code(ctx: *mut qjs::JSContext, code: Option<i32>) {
    if !ctx.is_null() {
        with_status(ctx, |s| s.exit_code = code);
    }
}

/// Snapshot of one engine's exit state.
pub fn run_status(ctx: *mut qjs::JSContext) -> RunStatus {
    if ctx.is_null() {
        return RunStatus::default();
    }
    RUN_STATUS.with(|m| m.borrow().get(&status_key(ctx)).copied().unwrap_or_default())
}

/// C-pointer flavour for the CLI, which holds only the opaque engine handle.
pub fn run_status_raw(ctx: *mut c_void) -> RunStatus {
    run_status(ctx as *mut qjs::JSContext)
}

// ── C-03 / PLAN-ADAPTIVE-COORDINATOR L1: the JavaScript heap ceiling ──
//
// 512 MiB (the old hard limit) was low enough that a ~1M-continuation
// microtask fan-out ran out of heap INSIDE QuickJS's promise machinery.
// There, a failed job allocation is dropped silently (`JS_EnqueueJob`'s
// return value is ignored in `fulfill_or_reject_promise`) and the OOM
// itself is thrown as JS_NULL because the error object cannot be allocated
// (`JS_ThrowError2`: "out of memory: throw JS_NULL to avoid recursing") —
// which is exactly the bare `null` on stderr with no name/message/stack and
// exit 0 that the audit found.
//
// The ceiling is now governed, in this precedence order:
//   1. `SOFUU_JS_HEAP_MB` — operator/test override (unchanged, >= 16 MiB).
//   2. A process role we can prove — `SOFUU_RUNTIME_ROLE` (set by main.rs
//      before engine_create) or a `sofuu-agent` / `sofuu-micro` argv0 — is
//      sized by `BudgetGovernor`: coordinator-shaped processes stay in
//      `[32, 128] MiB`, agent-shaped tasks scale with spendable RAM in
//      `[64, 512] MiB` (PLAN-ADAPTIVE-COORDINATOR §3.1).
//   3. Otherwise the legacy quarter-of-RAM rule, clamped to `[512 MiB, 4 GiB]`,
//      so an FFI embedder or a `cargo test` harness is never silently shrunk.
// Kept in u64 so the 4 GiB ceiling does not overflow usize on 32-bit
// targets (Android armeabi-v7a) — the cast back is clamped.
const MIN_JS_HEAP: u64 = 32 * 1024 * 1024;
const LEGACY_MIN_JS_HEAP: u64 = 512 * 1024 * 1024;
const MAX_JS_HEAP: u64 = 4 * 1024 * 1024 * 1024;

static JS_HEAP_LIMIT: AtomicUsize = AtomicUsize::new(MIN_JS_HEAP as usize);

/// The live QuickJS heap ceiling in bytes (reported in overflow messages).
pub fn js_heap_limit() -> usize {
    JS_HEAP_LIMIT.load(Ordering::Relaxed)
}

// ── MS3.2: the garbage-collection threshold ──────────────────────
//
// QuickJS only runs a collection when the heap crosses
// `JS_SetGCThreshold`. The old build pinned that at 64 MiB, so streaming
// JSON/string garbage accumulated in 64 MiB waves before anything was
// collected — the RSS sawtooth this plan exists to remove. The threshold is
// now a function of the host profile (8 MiB on a 4 GiB SBC, 16 MiB on a dev
// box), overridable with `SOFUU_JS_GC_THRESHOLD_MB` / `--js-gc-threshold`.
const MIN_JS_GC_THRESHOLD: u64 = 1 * 1024 * 1024;
const MAX_JS_GC_THRESHOLD: u64 = 256 * 1024 * 1024;
const DEFAULT_JS_GC_THRESHOLD: u64 = 16 * 1024 * 1024;

static JS_GC_THRESHOLD: AtomicUsize = AtomicUsize::new(DEFAULT_JS_GC_THRESHOLD as usize);
static LAST_IDLE_GC_MS: AtomicU64 = AtomicU64::new(0);

/// The live QuickJS GC threshold in bytes.
pub fn js_gc_threshold() -> usize {
    JS_GC_THRESHOLD.load(Ordering::Relaxed)
}

/// Resolve the GC threshold: explicit env override, then the governed
/// per-role value, else the legacy 8/12/16 MiB by RAM profile.
fn resolve_js_gc_threshold() -> usize {
    if let Some(mb) = std::env::var_os("SOFUU_JS_GC_THRESHOLD_MB")
        .and_then(|v| v.to_string_lossy().parse::<u64>().ok())
        .filter(|mb| *mb > 0)
    {
        return mb
            .saturating_mul(1024 * 1024)
            .clamp(MIN_JS_GC_THRESHOLD, MAX_JS_GC_THRESHOLD) as usize;
    }
    if let Some(class) = governed_worker_class() {
        return governed_js_gc_threshold(class);
    }
    let mb = match physical_memory_bytes() {
        Some(bytes) if bytes <= 4 * 1024 * 1024 * 1024 => 8,
        Some(bytes) if bytes <= 8 * 1024 * 1024 * 1024 => 12,
        _ => 16,
    };
    (mb * 1024 * 1024) as usize
}

/// The worker class this engine should size for, but only when the process
/// proves it: an explicit role from `main.rs` (or an operator), or the
/// `sofuu-agent` / `sofuu-micro` argv0. A bare test binary or an FFI embedder
/// returns `None` and keeps the legacy sizing.
fn governed_worker_class() -> Option<WorkerClass> {
    if std::env::var_os("SOFUU_RUNTIME_ROLE").is_some() {
        return Some(WorkerClass::current());
    }
    let prog = std::env::args_os().next()?;
    let name = Path::new(&prog).file_name()?.to_string_lossy().into_owned();
    if name.starts_with("sofuu-micro") || name.starts_with("sofuu-agent") {
        Some(WorkerClass::current())
    } else {
        None
    }
}

fn governed_js_heap_limit(class: WorkerClass) -> usize {
    BudgetGovernor::global().js_heap_limit(class)
}

fn governed_js_gc_threshold(class: WorkerClass) -> usize {
    BudgetGovernor::global().js_gc_threshold(class)
}

/// PLAN-ADAPTIVE-COORDINATOR L1: the engine really is sized by the governor
/// for a declared role — not merely able to be. The bounds are the plan's
/// table, so a future governor edit that returns 4 GiB fails here.
#[test]
fn governed_engine_budgets_stay_inside_the_plan_bands() {
    if std::env::var_os("SOFUU_JS_HEAP_MB").is_some()
        || std::env::var_os("SOFUU_JS_GC_THRESHOLD_MB").is_some()
    {
        // An explicit operator/test override bypasses the governor by design.
        return;
    }
    const MIB: usize = 1024 * 1024;
    let coordinator = governed_js_heap_limit(WorkerClass::Coordinator) / MIB;
    assert!(
        (32..=128).contains(&coordinator),
        "coordinator heap {coordinator} MiB escaped [32, 128]"
    );
    let agent = governed_js_heap_limit(WorkerClass::Agent) / MIB;
    assert!(
        (64..=512).contains(&agent),
        "agent heap {agent} MiB escaped [64, 512]"
    );
    for class in [WorkerClass::Coordinator, WorkerClass::Agent] {
        let gc = governed_js_gc_threshold(class) / MIB;
        assert!(
            (1..=8).contains(&gc),
            "{class:?} GC threshold {gc} MiB escaped [1, 8]"
        );
    }
}

fn monotonic_ms() -> u64 {
    use std::sync::OnceLock;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// MS3.2: lightweight idle reclamation. Called from the event-loop idle
/// pump; at most once per second, so a settled loop costs one atomic load
/// per tick. A full `JS_RunGC` is cheap when there is nothing to collect and
/// returns streamed garbage continuously instead of waiting for the next
/// threshold wave.
///
/// # Safety
/// `ctx` must be the live runtime context.
pub unsafe fn idle_gc_tick(ctx: *mut qjs::JSContext) {
    if ctx.is_null() {
        return;
    }
    let now = monotonic_ms();
    let last = LAST_IDLE_GC_MS.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 1000 {
        return;
    }
    if LAST_IDLE_GC_MS
        .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let rt = qjs::JS_GetRuntime(ctx);
    if !rt.is_null() {
        // SAFETY: rt is the runtime that owns ctx (loop thread).
        unsafe { qjs::JS_RunGC(rt) };
    }
}

/// `idle_gc_tick` with a pressure bypass: when a live OS pressure event asked
/// for a GC, the 1 s rate limit is skipped exactly once. Called from the loop
/// thread only.
///
/// # Safety
/// `ctx` must be the live runtime context.
pub unsafe fn idle_gc_tick_pressure(ctx: *mut qjs::JSContext) {
    if crate::rt::budget_governor::take_pressure_gc_request() && !ctx.is_null() {
        LAST_IDLE_GC_MS.store(monotonic_ms(), Ordering::Relaxed);
        let rt = qjs::JS_GetRuntime(ctx);
        if !rt.is_null() {
            // SAFETY: rt is the runtime that owns ctx (loop thread).
            unsafe { qjs::JS_RunGC(rt) };
        }
        return;
    }
    // SAFETY: forwarded unchanged from the caller's contract.
    unsafe { idle_gc_tick(ctx) }
}

/// Physical memory in bytes, when the platform can report it.
fn physical_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let mut size: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: sysctlbyname writes at most `len` bytes into `size`.
        let rc = unsafe {
            libc::sysctlbyname(
                c"hw.memsize".as_ptr(),
                &mut size as *mut u64 as *mut c_void,
                &mut len,
                ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && size > 0 {
            return Some(size);
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: sysinfo fills the whole zeroed struct on success.
        let mut info: libc::sysinfo = unsafe { std::mem::zeroed() };
        // SAFETY: &mut info is a valid out-pointer.
        if unsafe { libc::sysinfo(&mut info) } == 0 && info.totalram > 0 {
            return Some(info.totalram as u64 * info.mem_unit as u64);
        }
        None
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Resolve the heap ceiling: SOFUU_JS_HEAP_MB, else the governed role budget,
/// else a quarter of RAM (legacy hosts that never declared a role).
fn resolve_js_heap_limit() -> usize {
    if let Some(mb) = std::env::var_os("SOFUU_JS_HEAP_MB")
        .and_then(|v| v.to_string_lossy().parse::<u64>().ok())
        .filter(|mb| *mb >= 16)
    {
        // saturating: a hostile value must not wrap the ceiling to 0.
        return mb.saturating_mul(1024 * 1024).min(usize::MAX as u64) as usize;
    }
    if let Some(class) = governed_worker_class() {
        return governed_js_heap_limit(class);
    }
    match physical_memory_bytes() {
        Some(bytes) => (bytes / 4)
            .clamp(LEGACY_MIN_JS_HEAP, MAX_JS_HEAP)
            .min(usize::MAX as u64) as usize,
        None => LEGACY_MIN_JS_HEAP as usize,
    }
}

// The ESM loader's base path (a stable heap string; QuickJS stores an
// opaque pointer to it — C kept a `static char *g_loader_base`; the same
// lifetime contract holds, per-thread for the same reason).
thread_local! {
    static G_LOADER_BASE: RefCell<Option<CString>> = const { RefCell::new(None) };
}

// ── sofuu.h ABI ───────────────────────────────────────────────────

/// Create a runtime: engine_create + engine_register_builtins. NULL on
/// failure (sofuu_init's caller sees the same failure mode as C).
#[no_mangle]
pub unsafe extern "C" fn sofuu_init() -> *mut SofuuRuntime {
    let boot_trace = std::env::var_os("SOFUU_BOOT_TRACE").is_some();
    let t0 = std::time::Instant::now();
    let eng = unsafe { engine_create() };
    if boot_trace {
        eprintln!("[boot] {:<24} {:>7.3} ms", "engine_create", t0.elapsed().as_secs_f64() * 1e3);
    }
    if eng.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: engine_create returned a live engine; builtins registered
    // before the runtime escapes (C order: register after create).
    let t1 = std::time::Instant::now();
    if let Err(err) = unsafe { engine_register_builtins(eng) } {
        /* The documented C contract is NULL on failure, and a release build
         * aborts the process on a panic (panic = "abort"). Tear the partial
         * engine down and return NULL so the host fails closed on a broken
         * runtime instead of being killed by it. */
        eprintln!("[sofuu] E_CONFIG: runtime initialization failed: {err}");
        // SAFETY: eng is a live engine owned by this frame.
        unsafe { engine_destroy(eng) };
        return ptr::null_mut();
    }
    if boot_trace {
        eprintln!("[boot] {:<24} {:>7.3} ms", "register_builtins", t1.elapsed().as_secs_f64() * 1e3);
    }
    let rt = Box::new(SofuuRuntime { engine: eng as *mut c_void });
    Box::into_raw(rt) as *mut SofuuRuntime
}

#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn sofuu_init_micro() -> *mut SofuuRuntime {
    let eng = unsafe { engine_create() };
    if eng.is_null() {
        return ptr::null_mut();
    }
    unsafe { engine_register_micro_builtins(eng) };
    let rt = Box::new(SofuuRuntime { engine: eng as *mut c_void });
    Box::into_raw(rt)
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_eval_file(rt: *mut SofuuRuntime, path: *const c_char) -> c_int {
    if rt.is_null() || path.is_null() {
        return 1;
    }
    // SAFETY: rt is a live runtime from sofuu_init; path a C string.
    unsafe { engine_eval_file((*rt).engine as *mut SofuuEngine, path) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_eval_string(
    rt: *mut SofuuRuntime,
    source: *const c_char,
    filename: *const c_char,
) -> c_int {
    if rt.is_null() || source.is_null() {
        return 1;
    }
    // SAFETY: rt is live; source/filename are NUL-terminated C strings.
    unsafe { engine_eval_string((*rt).engine as *mut SofuuEngine, source, filename) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_run_jobs(rt: *mut SofuuRuntime) {
    if rt.is_null() {
        return;
    }
    // SAFETY: rt is live.
    unsafe { engine_run_jobs((*rt).engine as *mut SofuuEngine) };
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_destroy(rt: *mut SofuuRuntime) {
    if rt.is_null() {
        return;
    }
    // SAFETY: rt is live; the engine is torn down in the C order
    // (rejections → loop close → process cleanup → GC → contexts).
    unsafe { engine_destroy((*rt).engine as *mut SofuuEngine) };
    drop(unsafe { Box::from_raw(rt) });
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_get_engine(rt: *mut SofuuRuntime) -> *mut c_void {
    if rt.is_null() {
        return ptr::null_mut();
    }
    (*rt).engine
}

/// ffi_shim.sofuu_engine_ctx — read JSContext from a SofuuEngine* (no
/// layout guessing anywhere else).
#[no_mangle]
pub unsafe extern "C" fn sofuu_engine_ctx(eng: *mut c_void) -> *mut c_void {
    if eng.is_null() {
        return ptr::null_mut();
    }
    let e = eng as *mut SofuuEngine;
    // SAFETY: eng is a live SofuuEngine*.
    unsafe { (*e).ctx as *mut c_void }
}

// ── engine.h ABI ──────────────────────────────────────────────────

/// REPL eval: returns a malloc'd pretty-printed string (free with
/// libc::free); `is_error` is set to 1 on exception. The C contract.
#[no_mangle]
pub unsafe extern "C" fn engine_eval_repl(
    eng: *mut c_void,
    source: *const c_char,
    is_error: *mut c_int,
) -> *mut c_char {
    if eng.is_null() || source.is_null() {
        return ptr::null_mut();
    }
    let e = eng as *mut SofuuEngine;
    // SAFETY: eng is a live SofuuEngine*; source a C string; is_error a
    // valid out-ptr (caller's, may be NULL out of caution).
    unsafe { engine_eval_repl_inner(e, source, is_error) }
}

// ── Engine construction / teardown ───────────────────────────────

unsafe fn engine_create() -> *mut SofuuEngine {
    let (rt, heap_ptr) = if sofuu_alloc::mode() == sofuu_alloc::AllocMode::Metered {
        let heap = sofuu_alloc::qjs::QjsHeap::new(sofuu_alloc::qjs::next_runtime_id());
        let heap_ptr = heap.into_opaque();
        let rt = unsafe { qjs::JS_NewRuntime2(&sofuu_alloc::qjs::MALLOC_FUNCTIONS, heap_ptr) };
        (rt, heap_ptr)
    } else {
        (unsafe { qjs::JS_NewRuntime() }, ptr::null_mut())
    };
    if rt.is_null() {
        // SAFETY: heap_ptr came from `into_opaque` and no runtime owns it.
        if !heap_ptr.is_null() {
            drop(unsafe { sofuu_alloc::qjs::QjsHeap::from_opaque(heap_ptr) });
        }
        return ptr::null_mut();
    }
    // Memory limit (C-03: a quarter of RAM clamped to [512MB, 4GB], not the
    // old flat 512MB — see the JS_HEAP_LIMIT docs) + the profile-scaled GC
    // threshold (MS3.2; `--js-gc-threshold` / SOFUU_JS_GC_THRESHOLD_MB).
    let heap_limit = resolve_js_heap_limit();
    JS_HEAP_LIMIT.store(heap_limit, Ordering::Relaxed);
    let gc_threshold = resolve_js_gc_threshold();
    JS_GC_THRESHOLD.store(gc_threshold, Ordering::Relaxed);
    unsafe { qjs::JS_SetMemoryLimit(rt, heap_limit) };
    unsafe { qjs::JS_SetGCThreshold(rt, gc_threshold) };
    let ctx = unsafe { qjs::JS_NewContext(rt) };
    if ctx.is_null() {
        // SAFETY: rt is orphaned and must be released; the runtime's free
        // callback returns every block before the heap opaque is reclaimed.
        unsafe { qjs::JS_FreeRuntime(rt) };
        if !heap_ptr.is_null() {
            drop(unsafe { sofuu_alloc::qjs::QjsHeap::from_opaque(heap_ptr) });
        }
        return ptr::null_mut();
    }
    // Standard helpers (eval, parseInt, …).
    unsafe { qjs::js_init_module_std(ctx, c"std".as_ptr()) };
    unsafe { qjs::js_init_module_os(ctx, c"os".as_ptr()) };
    // ESM module loader.
    unsafe { qjs::JS_SetModuleLoaderFunc(rt, None, Some(sofuu_module_loader), ptr::null_mut()) };
    // Unhandled-rejection tracker (M1 — Rust port; C's tracker is gone).
    unsafe { sofuu_rt_install_rejection_tracker(rt) };
    // MS4.5: a dedicated libuv loop per engine (the legacy global loop is
    // only the fallback for hand-built contexts).
    unsafe { crate::rt::event_loop::sofuu_loop_init_for(ctx) };
    let eng = Box::into_raw(Box::new(SofuuEngine {
        rt,
        ctx,
        heap: heap_ptr,
    }));
    eng
}

/// Register every built-in native module, then build the `Sofuu` global.
/// The order is the C registration order — property order is JS-visible.
///
/// Returns the reason the runtime cannot be used (a subsystem capsule that
/// refused to register). The caller fails closed on it: a runtime missing a
/// capsule must not be handed out as if it were complete.
unsafe fn engine_register_builtins(eng: *mut SofuuEngine) -> Result<(), &'static str> {
    let boot_trace = std::env::var_os("SOFUU_BOOT_TRACE").is_some();
    let t0 = std::time::Instant::now();
    // SAFETY: eng is live.
    let ctx = unsafe { (*eng).ctx };
    unsafe {
        mod_console_register(ctx);
        mod_process_register(ctx);
        // C-01: process.exitCode (accessor) — must exist before any script
        // runs, and before anything can throw.
        register_process_exit_code(ctx);
        mod_timer_register(ctx);
        mod_fs_register(ctx);
        mod_subprocess_register(ctx);
        mod_http_client_register(ctx);
        mod_http_server_register(ctx);
        mod_http_sse_register(ctx);
        mod_ai_register(ctx);
        mod_ml_register(ctx); /* PLAN-ML-GATES: sofuu.ml.* (after ai — reuses its patterns) */
        mod_mcp_register(ctx);
        mod_cjs_register(ctx);
        // PLAN-DESKTOP A: the cross-thread poke handle (unref'd — inert for
        // hosts that never send one; the desktop uses it for cancel +
        // approvals while a turn's blocking eval is running).
        crate::rt::host_poke::sofuu_host_poke_init(ctx);
        // PLAN-DESKTOP C: sync session-mesh primitives for the shipped
        // chat.js turn engine (qtsq codec + sync registry file I/O).
        crate::rt::session_js::mod_session_js_register(ctx);
        // R1 (SPEC §2): the capability manifest, after every module so the
        // `sofuu` object exists and its surface matrix is complete.
        crate::capabilities::mod_capabilities_register(ctx);
        // P2 (SPEC §7/§3): the event envelope + the async contract, so every
        // driver and host can validate events and speak one error shape.
        crate::rt::events::mod_events_register(ctx);
        // OBSERVABILITY (contract §2): runs/lastCheckpoint/postmortem/crashCard
        // over the same envelope, for `sofuu logs` and `sofuu resume`.
        crate::rt::observability::mod_observability_register(ctx);
        // PLAN-ADAPTIVE-COORDINATOR §5.2: the host-side AgentWarmContext
        // cache. Sensitive envelopes stay in L1 without an audited sealer.
        crate::rt::continuity::mod_continuity_register(ctx);
        crate::rt::async_contract::mod_async_contract_register(ctx);
        crate::rt::boundary::mod_boundary_register(ctx);
        // PLAN-UNIFIED-DIAGNOSTICS: the versioned view over existing codes.
        crate::rt::diag_contract::mod_diag_contract_register(ctx);
        // Hosted-auth primitive: RS256 JWT verification against a JWKS
        // (OIDC/JWT providers). Registered after `sofuu` exists, before the
        // shipped drivers so application code sees it at startup.
        crate::rt::crypto::mod_crypto_register(ctx);
        // P3 (SPEC §5/§6): the session document — one export/import format
        // behind `sofuu.session` (T4.5) and the CLI's export/import arms.
        crate::rt::session_doc::mod_session_doc_register(ctx);
        // sofuu.host.armDeadline(ms)/disarmDeadline(): a JS-callable interrupt
        // deadline on THIS context, so a runaway synchronous plugin (run, chat,
        // serve, eval) is abortable — the sandbox meter never covered it.
        crate::rt::deadline::mod_deadline_register(ctx);
        // P1-14: the runtime's single interrupt slot — deadline arms plus the
        // regexp backtracking budget — installed once, before any user code.
        crate::rt::interrupt::ensure_installed(ctx);
    }
    /* M2 (PLAN-MEMORY-TOKENS): a global GC bridge so JS drivers can bound
     * garbage after heavy fan-outs (agent.js runMany/mapContext) — the
     * chat driver has its own __chat_gc alias; this one serves every host
     * (sofuu run, headless, chat).
     *
     * Stabilization Freeze Pass 2.4: this is also the turn-boundary
     * reclamation entry (agent.js finish() and serve.js's request finally
     * call it). `JS_RunGC` collects the JS heap; on glibc the allocator's
     * free pages are returned with `malloc_trim` so the RSS curve actually
     * comes down instead of only the QuickJS object graph shrinking. (musl
     * has no trimming entry point — the JSGC still runs there.) */
    unsafe extern "C" fn js_sofuu_gc(
        ctx: *mut qjs::JSContext,
        _this: qjs::JSValueConst,
        _argc: c_int,
        _argv: *const qjs::JSValueConst,
    ) -> qjs::JSValue {
        let rt = qjs::JS_GetRuntime(ctx);
        if !rt.is_null() {
            qjs::JS_RunGC(rt);
        }
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        unsafe {
            libc::malloc_trim(0);
        }
        #[cfg(target_os = "macos")]
        unsafe {
            extern "C" {
                fn malloc_zone_pressure_relief(zone: *mut libc::c_void, goal: usize);
            }
            malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
        qjs::sofuu_js_undefined()
    }
    unsafe { sofuu_ffi::bridge::register_global_fn(ctx, "__sofuu_gc", js_sofuu_gc) };

    /* §4 Rule B / L5: the JS hosts need the governor's memory tier to choose
     * 0 s MCP idle TTL under Warn/Critical instead of a fixed grace. This is
     * a read-only string ("normal"/"warn"/"critical"); the governor itself
     * still owns every sizing decision. */
    unsafe extern "C" fn js_sofuu_pressure_tier(
        ctx: *mut qjs::JSContext,
        _this: qjs::JSValueConst,
        _argc: c_int,
        _argv: *const qjs::JSValueConst,
    ) -> qjs::JSValue {
        let tier = crate::rt::budget_governor::BudgetGovernor::global()
            .tier()
            .as_str();
        let lit: &std::ffi::CStr = match tier {
            "warn" => c"warn",
            "critical" => c"critical",
            _ => c"normal",
        };
        qjs::sofuu_js_new_string(ctx, lit.as_ptr())
    }
    unsafe {
        sofuu_ffi::bridge::register_global_fn(
            ctx,
            "__sofuu_pressure_tier",
            js_sofuu_pressure_tier,
        )
    };

    /* L5: the JS hosts read the governor's own serve/MCP tables instead of
     * copying 45/15/0 and 128/64/32 into a second language. Unknown names
     * return undefined so a stale host never invents a limit. */
    unsafe extern "C" fn js_sofuu_budget_rule(
        ctx: *mut qjs::JSContext,
        _this: qjs::JSValueConst,
        argc: c_int,
        argv: *const qjs::JSValueConst,
    ) -> qjs::JSValue {
        if argc < 1 || argv.is_null() {
            return qjs::sofuu_js_undefined();
        }
        let raw = unsafe { qjs::sofuu_js_to_cstring(ctx, *argv) };
        if raw.is_null() {
            return qjs::sofuu_js_undefined();
        }
        let name = unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned();
        unsafe { qjs::sofuu_js_free_cstring(ctx, raw) };
        let tier = BudgetGovernor::global().tier();
        let value: i64 = match name.as_str() {
            "serve_session_cap" => BudgetGovernor::serve_session_cap(tier) as i64,
            "serve_idle_ttl_secs" => BudgetGovernor::serve_idle_ttl_secs(tier) as i64,
            "serve_fetch_cap_bytes" => BudgetGovernor::serve_fetch_cap_bytes(tier) as i64,
            "mcp_idle_ttl_secs" => BudgetGovernor::mcp_idle_ttl_secs(tier) as i64,
            "brain_idle_ttl_secs" => BudgetGovernor::brain_idle_ttl_secs(tier) as i64,
            _ => return qjs::sofuu_js_undefined(),
        };
        qjs::sofuu_js_new_int64(ctx, value)
    }
    unsafe {
        sofuu_ffi::bridge::register_global_fn(
            ctx,
            "__sofuu_budget_rule",
            js_sofuu_budget_rule,
        )
    };

    /* U3: the chat/agent drivers publish their activity phase so unused
     * workers are torn down during a turn instead of after it. Unknown names
     * and a missing coordinator are both silent no-ops: telemetry must never
     * break a turn. */
    unsafe extern "C" fn js_sofuu_activity(
        ctx: *mut qjs::JSContext,
        _this: qjs::JSValueConst,
        argc: c_int,
        argv: *const qjs::JSValueConst,
    ) -> qjs::JSValue {
        if argc < 1 || argv.is_null() {
            return qjs::sofuu_js_undefined();
        }
        let raw = unsafe { qjs::sofuu_js_to_cstring(ctx, *argv) };
        if raw.is_null() {
            return qjs::sofuu_js_undefined();
        }
        let name = unsafe { CStr::from_ptr(raw) }.to_string_lossy().into_owned();
        unsafe { qjs::sofuu_js_free_cstring(ctx, raw) };
        let Some(rt) = crate::rt::runtime_control::installed() else {
            return qjs::sofuu_js_undefined();
        };
        let phase = match name.as_str() {
            "recall" => Some(crate::rt::supervisor::ActivePhase::Recall),
            "code" => Some(crate::rt::supervisor::ActivePhase::Code),
            "tool" | "toolcall" | "tool_call" => Some(crate::rt::supervisor::ActivePhase::ToolCall),
            "ui" => Some(crate::rt::supervisor::ActivePhase::Ui),
            "idle" => Some(crate::rt::supervisor::ActivePhase::Idle),
            _ => None,
        };
        if let Some(phase) = phase {
            rt.supervisor
                .set_phase(phase, crate::rt::runtime_control::now_ms());
        }
        qjs::sofuu_js_undefined()
    }
    unsafe {
        sofuu_ffi::bridge::register_global_fn(ctx, "__sofuu_activity", js_sofuu_activity)
    };

    /* U3: `set_ui_visible` for a host that owns the window itself. */
    unsafe extern "C" fn js_sofuu_ui_visible(
        ctx: *mut qjs::JSContext,
        _this: qjs::JSValueConst,
        argc: c_int,
        argv: *const qjs::JSValueConst,
    ) -> qjs::JSValue {
        if argc < 1 || argv.is_null() {
            return qjs::sofuu_js_undefined();
        }
        let Some(rt) = crate::rt::runtime_control::installed() else {
            return qjs::sofuu_js_undefined();
        };
        // SAFETY: argv[0] is a live JSValueConst owned by the caller.
        let visible = unsafe { qjs::JS_ToBool(ctx, *argv) } != 0;
        rt.supervisor
            .set_ui_visible(visible, crate::rt::runtime_control::now_ms());
        qjs::sofuu_js_undefined()
    }
    unsafe {
        sofuu_ffi::bridge::register_global_fn(ctx, "__sofuu_ui_visible", js_sofuu_ui_visible)
    };

    // Phase 3: Zero-Copy TypedArray & Native Memory Bridge (sofuu.memory.* / sofuu.buffer.*)
    unsafe {
        crate::rt::zerocopy::mod_zerocopy_register(ctx);
    }

    // Phase 4: Native AsyncLocalStorage & Context Propagation (sofuu.context.*)
    unsafe {
        crate::rt::async_context::mod_async_context_register(ctx);
    }

    // Phase 5: Deterministic Agent Sandboxing & Fuel Meters (sofuu.sandbox.*)
    unsafe {
        crate::rt::sandbox::mod_sandbox_register(ctx);
    }

    // S4 (R7): one policy evaluator (sofuu.policy.*) — registered before the
    // shipped drivers load so tools.js/agent.js can consult it.
    unsafe {
        crate::rt::policy::mod_policy_register(ctx);
    }

    // PLAN-AUTONOMOUS-REACTIVE-RUNTIME P1: operational state
    // (sofuu.state.*) — atomic cooldowns, cursors and rate windows, kept
    // distinct from QTSQ/CMA semantic memory. Registered before the shipped
    // drivers because triggers.js opens a namespace at registration time.
    unsafe {
        crate::rt::state::mod_state_register(ctx);
    }

    // PLAN-CUSTOM-2D-GPU-UI-ENGINE: optional dlopen bridge globals (__sofuu_ui_*).
    unsafe {
        crate::ui_bridge::mod_ui_register(ctx);
    }

    // Phase 5 (agent loop): parse-only syntax gate (sofuu.parse) for the
    // edit tool's dry run - compiles the candidate, never executes it.
    unsafe {
        crate::rt::syntax::mod_syntax_register(ctx);
    }

    // Phase 6 (agent loop): AOT bytecode snapshots for ~/.sofuu/agents.
    unsafe {
        crate::rt::bytecode::mod_bytecode_register(ctx);
    }

    // PLAN-PLUGIN-MCP Pillar 5: Zero-trust WebAssembly sandbox (sofuu.wasm.*)
    unsafe {
        crate::rt::wasm_plugin::mod_wasm_register(ctx);
    }

    // PLAN-SCOUTER: Tamper-proof mathematical context & brain health monitor (sofuu.scouter.*)
    unsafe {
        crate::rt::scouter::mod_scouter_register(ctx);
    }

    // M4.6 (D04): bounded native schema cache with lease guards (sofuu.schemaCache.*)
    unsafe {
        crate::rt::schema_cache::mod_schema_cache_register(ctx);
    }

    if boot_trace {
        eprintln!("[boot] {:<24} {:>7.3} ms", "native_modules", t0.elapsed().as_secs_f64() * 1e3);
    }
    // Subsystem capsule declarative dispatch (PLAN-ZERO-RISK-MODULARIZATION §3.2)
    let t1 = std::time::Instant::now();
    crate::domains::init_subsystems(ctx)?;
    if boot_trace {
        eprintln!("[boot] {:<24} {:>7.3} ms", "init_subsystems", t1.elapsed().as_secs_f64() * 1e3);
    }

    let t2 = std::time::Instant::now();
    unsafe { build_sofuu_global(ctx) };
    if boot_trace {
        eprintln!("[boot] {:<24} {:>7.3} ms", "build_sofuu_global", t2.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

/// Ultra-lean registration for micro MCP servers and tools:
/// Omits heavy inference engines, QTSQ vector persistence, and domain capsules.
unsafe fn engine_register_micro_builtins(eng: *mut SofuuEngine) {
    let ctx = unsafe { (*eng).ctx };
    unsafe {
        mod_console_register(ctx);
        mod_process_register(ctx);
        register_process_exit_code(ctx);
        mod_timer_register(ctx);
        mod_fs_register(ctx);
        mod_subprocess_register(ctx);
        mod_http_client_register(ctx);
        mod_http_server_register(ctx);
        mod_http_sse_register(ctx);
        mod_mcp_register(ctx);
        mod_cjs_register(ctx);
        crate::rt::crypto::mod_crypto_register(ctx);
        crate::rt::deadline::mod_deadline_register(ctx);
        crate::rt::interrupt::ensure_installed(ctx);
        crate::capabilities::mod_capabilities_register(ctx);
        crate::rt::events::mod_events_register(ctx);
        crate::rt::async_contract::mod_async_contract_register(ctx);
        crate::rt::boundary::mod_boundary_register(ctx);
        crate::rt::diag_contract::mod_diag_contract_register(ctx);
        crate::rt::async_context::mod_async_context_register(ctx);
        crate::rt::sandbox::mod_sandbox_register(ctx);
        crate::rt::policy::mod_policy_register(ctx);
        crate::rt::state::mod_state_register(ctx);
    }
    unsafe { build_sofuu_global(ctx) };
}

unsafe fn build_sofuu_global(ctx: *mut qjs::JSContext) {
    // ── Build capital-S 'Sofuu' convenience global ────────────────
    let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
    let sofuu_obj = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr()) };

    // COPY_FN(ctx, target, src_obj, key): copy a property onto the Sofuu
    // object (ownership moves; macro hygiene — every live value is passed
    // in explicitly).
    macro_rules! copy_fn {
        ($c:expr, $t:expr, $src:expr, $key:literal) => {{
            let key_c = CString::new($key).unwrap_or_default();
            let v = unsafe { qjs::sofuu_js_get_property_str($c, $src, key_c.as_ptr()) };
            if unsafe { qjs::JS_IsFunction($c, v) } != 0 {
                unsafe { qjs::sofuu_js_set_property_str($c, $t, key_c.as_ptr(), v) };
            } else {
                unsafe { qjs::sofuu_js_free_value($c, v) };
            }
        }};
    }

    let sofuu = unsafe { qjs::sofuu_js_new_object(ctx) };

    // sofuu.fs.* → Sofuu.*
    let fs_obj = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"fs".as_ptr()) };
    copy_fn!(ctx, sofuu, fs_obj, "readFile");
    copy_fn!(ctx, sofuu, fs_obj, "writeFile");
    copy_fn!(ctx, sofuu, fs_obj, "appendFile");
    copy_fn!(ctx, sofuu, fs_obj, "exists");
    copy_fn!(ctx, sofuu, fs_obj, "readdir");
    unsafe { qjs::sofuu_js_free_value(ctx, fs_obj) };

    copy_fn!(ctx, sofuu, sofuu_obj, "sleep");
    copy_fn!(ctx, sofuu, sofuu_obj, "yield");
    copy_fn!(ctx, sofuu, sofuu_obj, "exec");

    // Sofuu.createMCPServer → sofuu.mcp.serve (the real implementation)
    let mcp_obj = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"mcp".as_ptr()) };
    let srv = unsafe { qjs::sofuu_js_get_property_str(ctx, mcp_obj, c"serve".as_ptr()) };
    if unsafe { qjs::JS_IsFunction(ctx, srv) } != 0 {
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                sofuu,
                c"createMCPServer".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, srv),
            )
        };
    }
    unsafe { qjs::sofuu_js_free_value(ctx, srv) };
    unsafe { qjs::sofuu_js_free_value(ctx, mcp_obj) };

    // sofuu.http namespace (sofuu.http.createServer / fetch)
    let http_obj = unsafe { qjs::sofuu_js_new_object(ctx) };
    let cs = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"createServer".as_ptr()) };
    if unsafe { qjs::JS_IsFunction(ctx, cs) } != 0 {
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                http_obj,
                c"createServer".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, cs),
            )
        };
    }
    unsafe { qjs::sofuu_js_free_value(ctx, cs) };
    let ft = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"fetch".as_ptr()) };
    if unsafe { qjs::JS_IsFunction(ctx, ft) } != 0 {
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                http_obj,
                c"fetch".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, ft),
            )
        };
    }
    unsafe { qjs::sofuu_js_free_value(ctx, ft) };
    unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"http".as_ptr(), http_obj) };

    // global.sleep alias
    let sl = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"sleep".as_ptr()) };
    if unsafe { qjs::JS_IsFunction(ctx, sl) } != 0 {
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                global,
                c"sleep".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, sl),
            )
        };
    }
    unsafe { qjs::sofuu_js_free_value(ctx, sl) };

    let ai = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"ai".as_ptr()) };
    if !unsafe { qjs::is_undefined(ai) } && !unsafe { qjs::is_null(ai) } {
        unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu, c"ai".as_ptr(), ai) };
    } else {
        unsafe { qjs::sofuu_js_free_value(ctx, ai) };
    }

    let mem = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"memory".as_ptr()) };
    if !unsafe { qjs::is_undefined(mem) } && !unsafe { qjs::is_null(mem) } {
        unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu, c"memory".as_ptr(), qjs::sofuu_js_dup_value(ctx, mem)) };
        unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu, c"brain".as_ptr(), mem) };
    } else {
        unsafe { qjs::sofuu_js_free_value(ctx, mem) };
    }

    let kv = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"kv".as_ptr()) };
    if !unsafe { qjs::is_undefined(kv) } && !unsafe { qjs::is_null(kv) } {
        unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu, c"kv".as_ptr(), kv) };
    } else {
        unsafe { qjs::sofuu_js_free_value(ctx, kv) };
    }

    let agent_mod = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"agent".as_ptr()) };
    if !unsafe { qjs::is_undefined(agent_mod) } && !unsafe { qjs::is_null(agent_mod) } {
        unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu, c"agent".as_ptr(), agent_mod) };
    } else {
        unsafe { qjs::sofuu_js_free_value(ctx, agent_mod) };
    }

    let context_mod = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"context".as_ptr()) };
    if !unsafe { qjs::is_undefined(context_mod) } && !unsafe { qjs::is_null(context_mod) } {
        unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu, c"context".as_ptr(), context_mod) };
    } else {
        unsafe { qjs::sofuu_js_free_value(ctx, context_mod) };
    }

    let sandbox_mod = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"sandbox".as_ptr()) };
    if !unsafe { qjs::is_undefined(sandbox_mod) } && !unsafe { qjs::is_null(sandbox_mod) } {
        unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu, c"sandbox".as_ptr(), sandbox_mod) };
    } else {
        unsafe { qjs::sofuu_js_free_value(ctx, sandbox_mod) };
    }

    unsafe { qjs::sofuu_js_free_value(ctx, sofuu_obj) };
    copy_fn!(ctx, sofuu, global, "createServer");
    unsafe { qjs::sofuu_js_set_property_str(ctx, global, c"Sofuu".as_ptr(), sofuu) };
    unsafe { qjs::sofuu_js_free_value(ctx, global) };

    // Rust-side JS surface: sofuu.rlm host functions + shipped driver.
    unsafe { sofuu_rust_register_engine_js(ctx as *mut c_void) };

    // R-16 / R-38: precision clocks (performance.now, process.hrtime[.bigint])
    // and the runtime version on the root `sofuu` object. Last, so every
    // module has finished building `sofuu` and nothing overwrites these.
    unsafe { register_timing_globals(ctx) };
    unsafe { register_version_property(ctx) };

    // Problem B: Web Standard APIs & Node.js built-ins compatibility layer.
    // MS3.3: this shim runs on EVERY boot, so it ships as a bytecode snapshot
    // (src/js/compat.bc.gz) instead of 85 KB of source: parse+compile was
    // measured at ~4.4 ms of the cold-start budget, the snapshot at < 1 ms.
    let t_compat = std::time::Instant::now();
    let compat_ok = unsafe {
        crate::shipped::eval_bytecode(ctx as *mut c_void, COMPAT_BC_GZ, "<compat>")
    };
    if !compat_ok {
        eprintln!(
            "[sofuu] compat.js unavailable: embedded bytecode load failed (run `make bc-check`)"
        );
    }
    if std::env::var_os("SOFUU_BOOT_TRACE").is_some() {
        eprintln!("[boot] {:<24} {:>7.3} ms", "<compat>", t_compat.elapsed().as_secs_f64() * 1e3);
    }
}

/// src/js/compat.bc.gz — the QuickJS bytecode snapshot of the compatibility
/// shim, committed next to its source (scripts/gen-driver-bc.sh).
const COMPAT_BC_GZ: &[u8] = include_bytes!("../../../../src/js/compat.bc.gz");

// ── C-01 / C-03 error surfaces shared with promise.rs ─────────────

/// Build a real RangeError (name + message) — the loud counterpart to
/// QuickJS's bare-null OOM sentinel. Returned value is owned by the caller.
pub(crate) unsafe fn new_range_error(ctx: *mut qjs::JSContext, msg: &str) -> qjs::JSValue {
    let cmsg = CString::new(msg).unwrap_or_default();
    // Prefer the real constructor, so a process.on('uncaughtException')
    // handler sees `e instanceof RangeError` (the C-03 contract). At the heap
    // ceiling that allocation can itself fail, so every step is checked and
    // the plain-object fallback below builds an Error with the same name.
    let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
    let ctor = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"RangeError".as_ptr()) };
    unsafe { qjs::sofuu_js_free_value(ctx, global) };
    if unsafe { qjs::JS_IsFunction(ctx, ctor) } != 0 {
        // SAFETY: cmsg is NUL-terminated and lives for the whole call.
        let m = unsafe { qjs::sofuu_js_new_string(ctx, cmsg.as_ptr()) };
        if unsafe { qjs::is_exception(m) } {
            // Even the message string failed (out of memory): clear the
            // pending throw, then use the fallback.
            unsafe { qjs::sofuu_js_free_value(ctx, m) };
            let pending = unsafe { qjs::sofuu_js_get_exception(ctx) };
            unsafe { qjs::sofuu_js_free_value(ctx, pending) };
        } else {
            // SAFETY: ctor is callable; m is the single live argument and is
            // borrowed for the duration of the call.
            let e = unsafe {
                qjs::JS_Call(
                    ctx,
                    ctor,
                    qjs::sofuu_js_undefined(),
                    1,
                    &m as *const qjs::JSValueConst,
                )
            };
            unsafe { qjs::sofuu_js_free_value(ctx, m) };
            if !unsafe { qjs::is_exception(e) } {
                unsafe { qjs::sofuu_js_free_value(ctx, ctor) };
                return e;
            }
            // The constructor threw (out of memory): clear it — a pending
            // exception would otherwise surface as the next JS result.
            let pending = unsafe { qjs::sofuu_js_get_exception(ctx) };
            unsafe { qjs::sofuu_js_free_value(ctx, pending) };
        }
    }
    // SAFETY: ctor is owned here on every path that did not return early.
    unsafe { qjs::sofuu_js_free_value(ctx, ctor) };
    // Fallback: plain Error carrying name + message.
    // SAFETY: ctx live; each value is moved into exactly one property.
    let err = unsafe { qjs::JS_NewError(ctx) };
    unsafe {
        qjs::sofuu_js_set_property_str(
            ctx,
            err,
            c"name".as_ptr(),
            qjs::sofuu_js_new_string(ctx, c"RangeError".as_ptr()),
        );
    }
    // SAFETY: cmsg is NUL-terminated and outlives the call.
    unsafe {
        qjs::sofuu_js_set_property_str(
            ctx,
            err,
            c"message".as_ptr(),
            qjs::sofuu_js_new_string(ctx, cmsg.as_ptr()),
        );
    }
    err
}

/// Throw a RangeError into `ctx` (used by the process.exitCode setter).
unsafe fn throw_range_error(ctx: *mut qjs::JSContext, msg: &str) -> qjs::JSValue {
    // SAFETY: err is a fresh owned value; JS_Throw takes ownership of it.
    unsafe { qjs::JS_Throw(ctx, new_range_error(ctx, msg)) }
}

unsafe extern "C" fn js_get_exit_code(
    ctx: *mut qjs::JSContext,
    _this: qjs::JSValueConst,
    _argc: c_int,
    _argv: *const qjs::JSValueConst,
) -> qjs::JSValue {
    match run_status(ctx).exit_code {
        Some(code) => qjs::sofuu_js_new_int32(ctx, code),
        None => qjs::sofuu_js_undefined(),
    }
}

/// `process.exitCode = <int>` — Node semantics: an integer in 0..=255,
/// `undefined` clears it, anything else is a RangeError (a typo'd exit code
/// must never leave the default silently in place).
///
/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_set_exit_code(
    ctx: *mut qjs::JSContext,
    _this: qjs::JSValueConst,
    argc: c_int,
    argv: *const qjs::JSValueConst,
) -> qjs::JSValue {
    // SAFETY: argv is non-null and valid for argc entries (checked).
    if argc < 1 || argv.is_null() || unsafe { qjs::is_undefined(*argv) } || unsafe { qjs::is_null(*argv) } {
        note_exit_code(ctx, None);
        return qjs::sofuu_js_undefined();
    }
    let mut code: f64 = 0.0;
    // SAFETY: *argv is a live value; JS_ToFloat64 writes code on success.
    if unsafe { qjs::JS_ToFloat64(ctx, &mut code, *argv) } != 0 {
        return qjs::sofuu_js_exception(); /* TypeError pending */
    }
    if !code.is_finite() || code.fract() != 0.0 || code < 0.0 || code > 255.0 {
        return unsafe {
            throw_range_error(
                ctx,
                &format!("process.exitCode must be an integer in 0..=255 (got {code})"),
            )
        };
    }
    note_exit_code(ctx, Some(code as i32));
    qjs::sofuu_js_undefined()
}

/// Install `process.exitCode` as an accessor backed by this engine's status.
unsafe fn register_process_exit_code(ctx: *mut qjs::JSContext) {
    // SAFETY: global/process are live values owned by this frame.
    let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
    let process = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"process".as_ptr()) };
    if unsafe { qjs::is_object(process) } {
        let getter = unsafe {
            qjs::sofuu_js_new_cfunction(ctx, js_get_exit_code, c"get exitCode".as_ptr(), 0)
        };
        let setter = unsafe {
            qjs::sofuu_js_new_cfunction(ctx, js_set_exit_code, c"set exitCode".as_ptr(), 1)
        };
        // SAFETY: atom is created + freed here; the define call takes
        // ownership of getter/setter (JS_DefineProperty frees on both paths).
        unsafe {
            let atom = qjs::JS_NewAtom(ctx, c"exitCode".as_ptr());
            JS_DefinePropertyGetSet(
                ctx,
                process,
                atom,
                getter,
                setter,
                (qjs::JS_PROP_CONFIGURABLE | qjs::JS_PROP_ENUMERABLE) as c_int,
            );
            qjs::JS_FreeAtom(ctx, atom);
        }
    }
    // SAFETY: both values are owned here.
    unsafe {
        qjs::sofuu_js_free_value(ctx, process);
        qjs::sofuu_js_free_value(ctx, global);
    }
}

// ── R-16: precision clocks ────────────────────────────────────────

/// Monotonic origin for performance.now() / process.hrtime(): one Instant
/// per process, taken on first use. Instant is monotonic and
/// nanosecond-resolution on every target we ship.
fn monotonic_origin() -> Instant {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    *ORIGIN.get_or_init(Instant::now)
}

/// `performance.now()` — milliseconds since the runtime started, fractional
/// (sub-millisecond), monotonic (immune to wall-clock jumps).
unsafe extern "C" fn js_performance_now(
    ctx: *mut qjs::JSContext,
    _this: qjs::JSValueConst,
    _argc: c_int,
    _argv: *const qjs::JSValueConst,
) -> qjs::JSValue {
    let nanos = monotonic_origin().elapsed().as_nanos() as f64;
    qjs::sofuu_js_new_float64(ctx, nanos / 1_000_000.0)
}

unsafe extern "C" fn js_hrtime(
    ctx: *mut qjs::JSContext,
    _this: qjs::JSValueConst,
    _argc: c_int,
    _argv: *const qjs::JSValueConst,
) -> qjs::JSValue {
    // Node: [seconds, nanoseconds] integers, monotonic, arbitrary origin.
    let d = monotonic_origin().elapsed();
    // SAFETY: arr owned here until returned; property sets transfer values.
    let arr = unsafe { qjs::JS_NewArray(ctx) };
    if unsafe { qjs::is_exception(arr) } {
        return arr;
    }
    let secs = qjs::sofuu_js_new_float64(ctx, d.as_secs() as f64);
    let nanos = qjs::sofuu_js_new_float64(ctx, d.subsec_nanos() as f64);
    let rc0 = unsafe { qjs::JS_SetPropertyUint32(ctx, arr, 0, secs) };
    if rc0 < 0 {
        // JS_SetPropertyUint32 already freed `secs`.
        unsafe { qjs::sofuu_js_free_value(ctx, nanos) };
        unsafe { qjs::sofuu_js_free_value(ctx, arr) };
        return qjs::sofuu_js_exception();
    }
    let rc1 = unsafe { qjs::JS_SetPropertyUint32(ctx, arr, 1, nanos) };
    if rc1 < 0 {
        unsafe { qjs::sofuu_js_free_value(ctx, arr) };
        return qjs::sofuu_js_exception();
    }
    arr
}

/// `process.hrtime.bigint()` — nanoseconds as a BigInt (Node).
unsafe extern "C" fn js_hrtime_bigint(
    ctx: *mut qjs::JSContext,
    _this: qjs::JSValueConst,
    _argc: c_int,
    _argv: *const qjs::JSValueConst,
) -> qjs::JSValue {
    // SAFETY: real quickjs export; no allocation beyond the BigInt itself.
    unsafe { JS_NewBigInt64(ctx, monotonic_origin().elapsed().as_nanos() as i64) }
}

/// Install globalThis.performance and process.hrtime.
unsafe fn register_timing_globals(ctx: *mut qjs::JSContext) {
    // SAFETY: every value is either moved into a property or freed here.
    let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
    let perf = unsafe { qjs::sofuu_js_new_object(ctx) };
    unsafe {
        qjs::sofuu_js_set_property_str(
            ctx,
            perf,
            c"now".as_ptr(),
            qjs::sofuu_js_new_cfunction(ctx, js_performance_now, c"now".as_ptr(), 0),
        );
        qjs::sofuu_js_set_property_str(ctx, global, c"performance".as_ptr(), perf);
    }
    let process = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"process".as_ptr()) };
    if unsafe { qjs::is_object(process) } {
        let hrtime =
            unsafe { qjs::sofuu_js_new_cfunction(ctx, js_hrtime, c"hrtime".as_ptr(), 0) };
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                hrtime,
                c"bigint".as_ptr(),
                qjs::sofuu_js_new_cfunction(ctx, js_hrtime_bigint, c"bigint".as_ptr(), 0),
            );
            qjs::sofuu_js_set_property_str(ctx, process, c"hrtime".as_ptr(), hrtime);
        }
    }
    unsafe {
        qjs::sofuu_js_free_value(ctx, process);
        qjs::sofuu_js_free_value(ctx, global);
    }
}

// ── R-38: sofuu.version ───────────────────────────────────────────

unsafe fn register_version_property(ctx: *mut qjs::JSContext) {
    // SAFETY: global/sofuu_obj owned by this frame; the string is moved in.
    let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
    let mut sofuu_obj = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr()) };
    if !unsafe { qjs::is_object(sofuu_obj) } {
        // No module claimed the namespace (a stripped-down build): create it,
        // so `sofuu.version` is always readable (R-38).
        unsafe { qjs::sofuu_js_free_value(ctx, sofuu_obj) };
        sofuu_obj = unsafe { qjs::sofuu_js_new_object(ctx) };
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                global,
                c"sofuu".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, sofuu_obj),
            );
        }
    }
    let ver = CString::new(env!("CARGO_PKG_VERSION")).unwrap_or_default();
    unsafe {
        qjs::sofuu_js_set_property_str(
            ctx,
            sofuu_obj,
            c"version".as_ptr(),
            qjs::sofuu_js_new_string(ctx, ver.as_ptr()),
        );
    }
    unsafe {
        qjs::sofuu_js_free_value(ctx, sofuu_obj);
        qjs::sofuu_js_free_value(ctx, global);
    }
}

/// C `dirname()` — strips the final component; "." for a bare name,
/// "/" for the root. Rust's Path::parent differs on root/empty, so this
/// normalizes back to C semantics for the loader's join ladder.
fn c_dirname(p: &str) -> String {
    match Path::new(p).parent() {
        Some(par) => {
            let s = par.to_string_lossy();
            if s.is_empty() {
                if p.starts_with('/') {
                    "/".to_string()
                } else {
                    ".".to_string()
                }
            } else {
                s.into_owned()
            }
        }
        None => {
            if p.starts_with('/') {
                "/".to_string()
            } else {
                ".".to_string()
            }
        }
    }
}

/// engine_read_file — reads a whole file into a heap buffer with a
/// trailing NUL (JS_Eval reads past input_len), like the C helper.
/// The I/O error is returned rather than dropped: "cannot open" without the
/// reason is not actionable (a missing file, a permission failure and a
/// directory are three different problems).
fn engine_read_file(path: &str) -> Result<(Vec<u8>, usize), std::io::Error> {
    let mut buf = std::fs::read(path)?;
    let n = buf.len();
    buf.push(0); // NUL sentinel — QuickJS reads past input_len
    Ok((buf, n))
}

/// resolve_module_path — the loader's resolution ladder (engine.c):
/// relative/absolute → realpath (canonicalize) → +.js → /index.js →
/// best-guess; bare specifiers → npm walk-up from the importer's dir,
/// then cwd, then pass-through. Returns the path as a Rust String (the
/// C returned strdup'd buffers and callers freed them).
fn resolve_module_path(base_name: &str, module_name: &str) -> String {
    if module_name.starts_with('.') || module_name.starts_with('/') {
        let full = if module_name.starts_with('.') {
            format!("{}/{}", c_dirname(base_name), module_name)
        } else {
            module_name.to_string()
        };

        if let Ok(r) = std::fs::canonicalize(&full) {
            return r.to_string_lossy().into_owned();
        }
        let with_ext = format!("{}.js", full);
        if let Ok(r) = std::fs::canonicalize(&with_ext) {
            return r.to_string_lossy().into_owned();
        }
        let as_index = format!("{}/index.js", full);
        if let Ok(r) = std::fs::canonicalize(&as_index) {
            return r.to_string_lossy().into_owned();
        }
        // Could not resolve — return the best guess anyway so the error
        // message includes a useful filename.
        if module_name.contains(".js") || module_name.contains(".mjs") {
            full
        } else {
            with_ext
        }
    } else {
        // Non-relative, non-absolute: npm walk-up from the importer's dir.
        let dir = c_dirname(base_name);
        let dir_c = CString::new(dir.as_str()).unwrap_or_default();
        let name_c = CString::new(module_name).unwrap_or_default();
        // SAFETY: dir_c/name_c are NUL-terminated; npm_resolve returns a
        // malloc'd string or NULL; copy out then free.
        let p = unsafe { npm_resolve(dir_c.as_ptr(), name_c.as_ptr()) };
        if !p.is_null() {
            let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
            unsafe { libc::free(p as *mut c_void) };
            return s;
        }
        // Also try from cwd in case base is not set correctly.
        if let Ok(cwd) = std::env::current_dir() {
            let cwd_c = CString::new(cwd.to_string_lossy().as_bytes()).unwrap_or_default();
            let p = unsafe { npm_resolve(cwd_c.as_ptr(), name_c.as_ptr()) };
            if !p.is_null() {
                let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
                unsafe { libc::free(p as *mut c_void) };
                return s;
            }
        }
        // Fallback: pass through unchanged (produces a useful error).
        module_name.to_string()
    }
}

/// update_loader_base — repoint the loader's opaque base at `new_base`
/// (strdup semantics; the thread_local owns the previous buffer until the
/// next update, mirroring C's g_loader_base lifetime).
unsafe fn update_loader_base(rt: *mut qjs::JSRuntime, new_base: &str) {
    let c = CString::new(new_base).unwrap_or_default();
    let ptr = c.as_ptr() as *mut c_void;
    // SAFETY: rt live; sofuu_module_loader 'static; ptr stays alive (it is
    // moved into G_LOADER_BASE below — CString moves do not reallocate).
    unsafe { qjs::JS_SetModuleLoaderFunc(rt, None, Some(sofuu_module_loader), ptr) };
    G_LOADER_BASE.with(|g| {
        *g.borrow_mut() = Some(c);
    });
}

/// sofuu_module_loader — the ESM loader registered with QuickJS. Resolves
/// the specifier, reads + strips/wraps the source, compiles the module.
#[no_mangle]
pub unsafe extern "C" fn sofuu_module_loader(
    ctx: *mut qjs::JSContext,
    module_name: *const c_char,
    opaque: *mut c_void,
) -> *mut c_void {
    if module_name.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: module_name is a NUL-terminated C string.
    let name = unsafe { CStr::from_ptr(module_name) }.to_string_lossy().into_owned();

    // Built-in node & virtual compatibility modules
    let norm_name = if let Some(stripped) = name.strip_prefix("node:") {
        stripped
    } else {
        &name
    };

    /* Parse probes (rt/syntax.rs) compile a module under a synthetic
     * "<sofuu-parse:path>" name so a probe never registers itself, or a
     * dependency, under a real specifier that the app will later import.
     * QuickJS resolves relative imports against that base, so the loader is
     * handed "<sofuu-parse:...>" names: recover the real path for the read,
     * but compile the child under its synthetic name too, keeping both the
     * isolation and the missing-dependency verdict. */
    let parse_probe = name
        .strip_prefix("<sofuu-parse:")
        .map(|rest| rest.strip_suffix('>').unwrap_or(rest));

    /* CP-076..078 (AUDIT-2026-11-08): `@sofuu/<ns>` is a virtual module that
     * re-exports the runtime's own namespace, so a program can import its
     * bindings instead of reaching for a global (and `@sofuu/runtime` answers
     * the whole object). Only a plain identifier is accepted; anything else
     * falls through to the normal resolver, so a real installed package with
     * that name keeps working. */
    if let Some(ns) = norm_name.strip_prefix("@sofuu/") {
        let ident = if ns == "runtime" || ns.is_empty() { "sofuu" } else { ns };
        let ok = !ident.is_empty()
            && ident.len() <= 40
            && ident
                .chars()
                .next()
                .map(|c| c.is_ascii_alphabetic() || c == '_')
                .unwrap_or(false)
            && ident.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if ok {
            let src = format!(
                "const m=(globalThis.sofuu&&(globalThis.sofuu.{ident}||globalThis.sofuu));export const {ident}=m;export default m;\0"
            );
            let func = unsafe {
                qjs::JS_Eval(
                    ctx,
                    src.as_ptr() as *const c_char,
                    src.len() - 1,
                    module_name,
                    qjs::JS_EVAL_TYPE_MODULE | qjs::JS_EVAL_FLAG_COMPILE_ONLY,
                )
            };
            if unsafe { qjs::is_exception(func) } {
                unsafe { qjs::js_std_dump_error(ctx) };
                return ptr::null_mut();
            }
            return unsafe { qjs::sofuu_js_value_get_ptr(func) };
        }
    }

    let builtin_code: Option<&'static [u8]> = match norm_name {
        "async_hooks" => Some(b"export const AsyncLocalStorage = (globalThis.sofuu && globalThis.sofuu.context && globalThis.sofuu.context.AsyncLocalStorage) || globalThis.AsyncLocalStorage; export default { AsyncLocalStorage };\0"),
        "sofuu" => Some(b"const p=globalThis.sofuu?.plugins||{};export const defineTool=p.defineTool,defineProvider=p.defineProvider,defineService=p.defineService,defineVectorStore=p.defineVectorStore,defineStorage=p.defineStorage,z=p.z,mcp=globalThis.sofuu?.mcp,agent=globalThis.sofuu?.agent,ai=globalThis.sofuu?.ai,sofuu=globalThis.sofuu,sfs=globalThis.sofuu?.sfs,kaze=globalThis.sofuu?.kaze;export default globalThis.sofuu;\0"),
        "sofuu/ui" | "sofuu/ai" | "sofuu/router" | "sofuu/store" => Some(b"const u=(globalThis.sofuu&&globalThis.sofuu.ui)||{};const h=u.h||globalThis.h||function(t,p){var c=[];for(var i=2;i<arguments.length;i++)c.push(arguments[i]);return{type:t,props:p||{},children:c};};const Fragment=u.Fragment||globalThis.Fragment||'Fragment';const noop=()=>{};const useState=(v)=>u.useState?u.useState(v):[v,noop];const useEffect=u.useEffect||noop;const useMemo=(f)=>f();const useRef=(v)=>({current:v});const useContext=u.useContext||(()=>null);export {h,Fragment,useState,useEffect,useMemo,useRef,useContext};export default Object.assign({h,Fragment},u);\0"),
        "zod" => Some(b"export const z=globalThis.sofuu?.plugins?.z;export default{z};\0"),
        "path" => Some(b"const m=globalThis.__sofuu_node_modules.path;export const join=m.join,resolve=m.resolve,normalize=m.normalize,isAbsolute=m.isAbsolute,relative=m.relative,dirname=m.dirname,basename=m.basename,extname=m.extname,parse=m.parse,format=m.format,sep=m.sep,delimiter=m.delimiter,posix=m.posix,win32=m.win32;export default m;\0"),
        "events" => Some(b"const m=globalThis.__sofuu_node_modules.events;export const EventEmitter=m.EventEmitter,defaultMaxListeners=m.defaultMaxListeners,getEventListeners=m.getEventListeners,once=m.once;export default m;\0"),
        "crypto" => Some(b"const m=globalThis.__sofuu_node_modules.crypto;export const randomUUID=m.randomUUID,getRandomValues=m.getRandomValues,subtle=m.subtle,randomBytes=m.randomBytes,createHash=m.createHash,createHmac=m.createHmac;export default m;\0"),
        "buffer" => Some(b"const m=globalThis.__sofuu_node_modules.buffer;export const Buffer=m.Buffer,SlowBuffer=m.SlowBuffer,kMaxLength=m.kMaxLength;export default m;\0"),
        "fs" => Some(b"const m=globalThis.__sofuu_node_modules.fs;export const readFileSync=m.readFileSync,writeFileSync=m.writeFileSync,existsSync=m.existsSync,readdirSync=m.readdirSync,mkdirSync=m.mkdirSync,unlinkSync=m.unlinkSync,statSync=m.statSync,promises=m.promises;export default m;\0"),
        "os" => Some(b"const m=globalThis.__sofuu_node_modules.os;export const platform=m.platform,arch=m.arch,homedir=m.homedir,tmpdir=m.tmpdir,hostname=m.hostname,release=m.release,type=m.type,cpus=m.cpus,totalmem=m.totalmem,freemem=m.freemem,EOL=m.EOL;export default m;\0"),
        "util" => Some(b"const m=globalThis.__sofuu_node_modules.util;export const promisify=m.promisify,inspect=m.inspect,format=m.format,types=m.types,inherits=m.inherits,TextEncoder=m.TextEncoder,TextDecoder=m.TextDecoder;export default m;\0"),
        "stream" => Some(b"const m=globalThis.__sofuu_node_modules.stream;export const Readable=m.Readable,Writable=m.Writable,Transform=m.Transform,PassThrough=m.PassThrough,pipeline=m.pipeline,finished=m.finished;export default m;\0"),
        "assert" => Some(b"const m=globalThis.__sofuu_node_modules.assert;export const equal=m.equal,strictEqual=m.strictEqual,deepEqual=m.deepEqual,notEqual=m.notEqual,notStrictEqual=m.notStrictEqual,ok=m.ok;export default m;\0"),
        "url" => Some(b"export const URL=globalThis.URL,URLSearchParams=globalThis.URLSearchParams;export default{URL,URLSearchParams};\0"),
        "http" | "https" => Some(b"const m=globalThis.__sofuu_node_modules.http;export const request=m.request,get=m.get,createServer=m.createServer,Agent=m.Agent;export default m;\0"),
        "process" => Some(b"export default globalThis.process;\0"),
        /* PLAN-SOFUU-LINT-AND-TEST-CLI LT2: the test harness is evaluated by
         * the test worker before the file; importing it outside `sofuu test`
         * fails loudly instead of yielding an undefined API. */
        "sofuu:test" => Some(b"const t=globalThis.__sofuuTest;if(!t)throw new Error('E_TEST_UNAVAILABLE: sofuu:test is only available inside `sofuu test`');export const describe=t.describe,test=t.test,it=t.it,expect=t.expect,beforeAll=t.beforeAll,afterAll=t.afterAll,beforeEach=t.beforeEach,afterEach=t.afterEach;export default t;\0"),
        _ => None,
    };

    if let Some(code) = builtin_code {
        let func = unsafe {
            qjs::JS_Eval(
                ctx,
                code.as_ptr() as *const c_char,
                code.len() - 1,
                module_name,
                qjs::JS_EVAL_TYPE_MODULE | qjs::JS_EVAL_FLAG_COMPILE_ONLY,
            )
        };
        if unsafe { qjs::is_exception(func) } {
            unsafe { qjs::js_std_dump_error(ctx) };
            return ptr::null_mut();
        }
        return unsafe { qjs::sofuu_js_value_get_ptr(func) };
    }

    /* PLAN-MODERN-NPM pillar C: a Node built-in this runtime deliberately
     * does not provide. Checked after the builtin table, so a provided
     * module is never shadowed by the diagnostic. */
    if let Some(hint) = crate::rt::diagnostics::unsupported_node_api(norm_name) {
        let msg = crate::rt::diagnostics::unsupported_api_message(norm_name, hint);
        /* The loader signals failure by leaving an exception pending and
         * returning a null module pointer — the JSValue from JS_Throw is not
         * the return channel here. */
        unsafe {
            crate::rt::diagnostics::throw_with_code(
                ctx,
                c"ReferenceError",
                &msg,
                crate::rt::diagnostics::E_NODE_API,
            );
        }
        return ptr::null_mut();
    }

    // SAFETY: opaque is our g_loader_base CString or NULL.
    let base: String = if opaque.is_null() {
        "./".to_string()
    } else {
        unsafe { CStr::from_ptr(opaque as *const c_char) }
            .to_string_lossy()
            .into_owned()
    };

    let (path, compile_name) = match parse_probe {
        Some(real) => {
            // The probe's synthetic base carries the caller's filename; use
            // it to resolve the import on disk, but compile as the probe.
            let target = if real.starts_with('/') {
                real.to_string()
            } else {
                format!("./{real}")
            };
            (resolve_module_path("./", &target), Some(name.clone()))
        }
        None => (resolve_module_path(&base, &name), None),
    };

    /* A resolved .node entry point is a compiled addon, not JavaScript —
     * refuse it before compiling a Mach-O/ELF file as a module. */
    if path.ends_with(".node") {
        let pkg = crate::rt::diagnostics::package_of_path(&path).unwrap_or_else(|| name.clone());
        let msg = crate::rt::diagnostics::native_addon_message(&pkg, &path);
        unsafe {
            crate::rt::diagnostics::throw_with_code(
                ctx,
                c"ReferenceError",
                &msg,
                crate::rt::diagnostics::E_NATIVE_ADDON,
            );
        }
        return ptr::null_mut();
    }

    let (source, mut len) = match engine_read_file(&path) {
        Ok(v) => v,
        Err(e) => {
            let mut msg = format!(
                "Cannot find module '{}' (resolved: '{}'): {}",
                name, path, e
            );
            let from = Path::new(&base).parent().unwrap_or_else(|| Path::new("."));
            if parse_probe.is_none() {
                if let Some(why) = crate::npm::explain_module_not_found(from, &name) {
                    msg = crate::rt::diagnostics::resolution_message(&name, &why);
                }
            }
            if let Some(hint) = crate::rt::diagnostics::native_package_hint(norm_name) {
                msg.push_str(&format!("\n  → Recommendation: {hint}."));
            }
            // SAFETY: ctx live; the message is a Rust &str.
            unsafe {
                crate::rt::diagnostics::throw_with_code(
                    ctx,
                    c"ReferenceError",
                    &msg,
                    crate::rt::diagnostics::E_RESOLVE,
                );
            }
            return ptr::null_mut();
        }
    };

    let mut need_free: *mut c_char = ptr::null_mut();

    /* JSX/TSX modules: lower JSX to h() calls and strip TypeScript before the
     * ESM compiler sees them. The helper import resolves through the virtual
     * sofuu/ui builtin below, so `sofuu run app.tsx` works with no bundler. */
    let mut jsx_owned: Option<String> = None;
    if path.ends_with(".jsx") || path.ends_with(".tsx") {
        let source_str = String::from_utf8_lossy(&source);
        let input = crate::frontend::transpile::ensure_jsx_helpers(&source_str, "sofuu/ui");
        match crate::frontend::transpile::transpile_code(&input, path.ends_with(".tsx")) {
            Ok(code) => {
                len = code.len();
                jsx_owned = Some(code);
            }
            Err(e) => {
                let msg = format!("{}: {}", path, e);
                unsafe {
                    crate::rt::diagnostics::throw_with_code(
                        ctx,
                        c"SyntaxError",
                        &msg,
                        "ERR_SOFUU_SYNTAX",
                    );
                }
                return ptr::null_mut();
            }
        }
    }
    let mut src_ptr: *const c_char = jsx_owned
        .as_ref()
        .map(|s| s.as_ptr() as *const c_char)
        .unwrap_or(source.as_ptr() as *const c_char);

    // P3 (AUDIT-2026-09-07): ends_with, matching the loader below —
    // contains(".ts") also fired on names like "foo.types.js" and ran the
    // TS stripper over plain JavaScript.
    if path.ends_with(".ts") || path.ends_with(".mts") {
        // Rust stripper (sofuu_core::ts); on failure keep the original text.
        let stripped = unsafe { sofuu_ts_strip_rs(src_ptr, len, &mut len) };
        if !stripped.is_null() {
            need_free = stripped;
            src_ptr = stripped;
        }
    } else if unsafe { is_cjs(src_ptr) } != 0 {
        let wrapped = unsafe { cjs_to_esm(src_ptr, len, &mut len) };
        if !wrapped.is_null() {
            need_free = wrapped;
            src_ptr = wrapped;
        }
    }

    // Compile module — pass the resolved path as filename for stack traces.
    // A parse probe keeps its synthetic name: its imports must never enter
    // the registry under the real specifier the app will later import.
    let filename = compile_name.as_deref().unwrap_or(path.as_str());
    let path_c = CString::new(filename).unwrap_or_default();
    // SAFETY: src_ptr is NUL-terminated (read_file/strip/cjs_to_esm all
    // guarantee the sentinel), len is the payload length; path_c valid.
    let func = unsafe {
        qjs::JS_Eval(
            ctx,
            src_ptr,
            len,
            path_c.as_ptr(),
            qjs::JS_EVAL_TYPE_MODULE | qjs::JS_EVAL_FLAG_COMPILE_ONLY,
        )
    };
    // The JSX buffer only has to outlive JS_Eval's source copy.
    drop(jsx_owned);
    if !need_free.is_null() {
        // SAFETY: need_free was malloc'd by the stripper/cjs wrapper.
        unsafe { libc::free(need_free as *mut c_void) };
    }

    if unsafe { qjs::is_exception(func) } {
        // SAFETY: ctx is live; the exception is in flight.
        unsafe { qjs::js_std_dump_error(ctx) };
        return ptr::null_mut();
    }

    let mod_def = unsafe { qjs::sofuu_js_value_get_ptr(func) };

    // Update the opaque base to THIS module's resolved path so transitive
    // imports resolve relative to its directory (update_loader_base owns
    // the storage; path is still owned by this frame's String). A parse
    // probe carries its directory in its synthetic name and must not move
    // the engine's real loader base.
    if compile_name.is_none() {
        let rt = unsafe { qjs::JS_GetRuntime(ctx) };
        unsafe { update_loader_base(rt, path.as_str()) };
    }

    // SAFETY: func is a live module value; the module def outlives it.
    unsafe { qjs::sofuu_js_free_value(ctx, func) };
    mod_def
}

/// Print ONE uncaught error and remember it for the process exit code.
///
/// Every fatal path funnels through here so a throw is never reported twice
/// or under the wrong name. `reason` is borrowed (the caller keeps ownership).
pub(crate) unsafe fn report_uncaught(ctx: *mut qjs::JSContext, reason: qjs::JSValueConst) {
    // QuickJS's out-of-memory sentinel is a bare `null` — no name, no
    // message, no stack (JS_ThrowError2 cannot allocate the Error object and
    // throws JS_NULL "to avoid recursing"). QuickJS uses the same JS_NULL for
    // "no exception pending", so a literal `throw null` is indistinguishable
    // here; the substrate limit is the overwhelmingly likely cause.
    if unsafe { crate::rt::promise::is_oom_reason(ctx, reason) } {
        // SAFETY: ctx live; the helper reports + flags + builds the error.
        unsafe { crate::rt::promise::report_microtask_overflow(ctx, 0) };
        return;
    }
    // Never coerce an arbitrary thrown object: toString/getters may run code.
    let msg_s = unsafe { crate::rt::diag_contract::safe_exception_fallback(ctx, reason) };
    /* An interrupt is UNCATCHABLE (the vendored QuickJS marks it so), which
     * makes it the one error a plugin cannot handle itself — so the host is
     * the only place it can be explained. classify_interrupted rewrites it
     * into the deadline it was, and only when our handler actually fired:
     * an unrelated InternalError that happens to contain "interrupted" is
     * left alone. */
    /* P1-14: the same uncatchable interrupt is how the regexp budget ends a
     * catastrophic match, so it is classified first (its own one-shot flag
     * decides whether THIS abort was the regexp guard's). */
    let diag = unsafe {
        crate::rt::diag_contract::from_js_exception_message(ctx, reason, &msg_s)
    };
    let classified = unsafe {
        crate::rt::interrupt::classify_interrupted(ctx, &diag.message)
            .or_else(|| crate::rt::deadline::classify_interrupted(ctx, &diag.message))
    };
    match classified {
        Some(named) => eprintln!("{}", paint("31", &format!("[sofuu] {}", named))),
        None => {
            /* PLAN-UNIFIED-DIAGNOSTICS: one concise block — code, message,
             * verified location, known reason, one safe next step, and only
             * the frames QuickJS actually printed. The stack is no longer
             * printed twice. SOFUU_DIAGNOSTICS=full expands causes/evidence
             * and every observed frame. */
            let full = crate::rt::diag_contract::full_detail_requested();
            eprint!("{}", diag.render_human(full, stderr_wants_color()));
        }
    }
    note_uncaught_error(ctx);
}

/// Whether stderr may carry ANSI colour.
///
/// The audit diffed `sofuu run` output against `node` and could not: every
/// diagnostic was wrapped in `\x1b[31m`, including when stderr is a pipe, a
/// log file or a CI capture. Colour now follows the same convention as the
/// rest of the CLI: only on a real terminal, and never when `NO_COLOR` is set
/// (https://no-color.org) or `SOFUU_NO_COLOR` asks for it.
pub(crate) fn stderr_wants_color() -> bool {
    use std::sync::OnceLock;
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        if std::env::var_os("NO_COLOR").is_some() || std::env::var_os("SOFUU_NO_COLOR").is_some() {
            return false;
        }
        // SAFETY: isatty(2) has no preconditions and no side effects.
        unsafe { libc::isatty(2) == 1 }
    })
}

/// `\x1b[<code>m<text>\x1b[0m` when colour is allowed, `text` otherwise.
#[inline]
pub(crate) fn paint<'a>(code: &str, text: &'a str) -> std::borrow::Cow<'a, str> {
    if stderr_wants_color() {
        std::borrow::Cow::Owned(format!("\x1b[{}m{}\x1b[0m", code, text))
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

/// The name an entry module is registered under: the canonical path when the
/// file resolves, otherwise the path as given (a missing file still has to
/// produce a useful error message).
///
/// AUDIT-2026-10-31 P2-10: see the call site in engine_eval_file.
fn canonical_module_name(path: &str) -> String {
    std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string())
}

/// engine_eval_file — load + (TS-strip) + eval a file as a module, then
/// drain the event loop. Returns 0 on success (1 on any error).
unsafe fn engine_eval_file(eng: *mut SofuuEngine, path_c: *const c_char) -> c_int {
    crate::rt::event_loop::set_current_for(unsafe { (*eng).ctx });
    // SAFETY: path_c is a NUL-terminated C string.
    let path = unsafe { CStr::from_ptr(path_c) }.to_string_lossy().into_owned();
    let (source, len) = match engine_read_file(&path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!(
                "{}",
                paint("31", &format!("Error: Cannot open file '{}': {}", path, e))
            );
            return 1;
        }
    };

    // TypeScript / JSX: JSX lowers to h() calls (with the helper import
    // supplied by the sofuu/ui builtin), .ts/.mts strip types. The direct
    // entry path mirrors the module loader so `sofuu run app.tsx` works.
    let mut eval_src: *const c_char = source.as_ptr() as *const c_char;
    let mut eval_len = len;
    let mut stripped: *mut c_char = ptr::null_mut();
    let mut jsx_owned: Option<String> = None;
    if path.ends_with(".jsx") || path.ends_with(".tsx") {
        let source_str = String::from_utf8_lossy(&source[..len]);
        let input = crate::frontend::transpile::ensure_jsx_helpers(&source_str, "sofuu/ui");
        match crate::frontend::transpile::transpile_code(&input, path.ends_with(".tsx")) {
            Ok(code) => {
                eval_len = code.len();
                eval_src = code.as_ptr() as *const c_char;
                jsx_owned = Some(code);
            }
            Err(e) => {
                eprintln!("Error: {}: {}", path, e);
                return 1;
            }
        }
    } else if path.ends_with(".ts") || path.ends_with(".mts") {
        stripped = unsafe { sofuu_ts_strip_rs(eval_src, eval_len, &mut eval_len) };
        if !stripped.is_null() {
            eval_src = stripped;
        }
    }

    /* AUDIT-2026-10-31 P2-10: the entry is registered under the CANONICAL
     * path, not the spelling the user typed. QuickJS keys its loaded_modules
     * list by the filename handed to JS_Eval, while an import is resolved
     * through its own path normaliser, which never canonicalises: a cycle's
     * `import './a.js'` therefore missed an entry opened as `./a.js` (or as
     * /tmp/... while canonicalisation says /private/tmp/...) and the entry
     * module was compiled a second time and ran twice (A, B, A). Canonical
     * on both sides, the cycle resolves back to the in-flight module and
     * evaluates once, as ESM requires. */
    let module_name = canonical_module_name(&path);
    let module_name_c = CString::new(module_name.as_str()).unwrap_or_default();

    // Update the module loader opaque: this file is the base for its
    // relative imports (update_loader_base owns the storage).
    let rt = unsafe { (*eng).rt };
    unsafe { update_loader_base(rt, module_name.as_str()) };

    // SAFETY: eval_src is NUL-terminated (read_file/strip guarantee it);
    // eval_len is the payload length; module_name_c outlives the call.
    let result = unsafe {
        qjs::JS_Eval(
            (*eng).ctx,
            eval_src,
            eval_len,
            module_name_c.as_ptr(),
            qjs::JS_EVAL_TYPE_MODULE,
        )
    };
    drop(jsx_owned);
    drop(source);
    if !stripped.is_null() {
        // SAFETY: stripped was malloc'd by the stripper.
        unsafe { libc::free(stripped as *mut c_void) };
    }

    if unsafe { qjs::is_exception(result) } {
        // Compile/link failure, or a throw out of the module loader.
        let exc = unsafe { qjs::JS_GetException((*eng).ctx) };
        unsafe { report_uncaught((*eng).ctx, exc) };
        // SAFETY: exc/result are live values.
        unsafe { qjs::sofuu_js_free_value((*eng).ctx, exc) };
        unsafe { qjs::sofuu_js_free_value((*eng).ctx, result) };
        return 1;
    }

    // A module body that throws does NOT surface as JS_EXCEPTION: QuickJS's
    // js_evaluate_module() rejects the module's own promise and returns that
    // promise (quickjs.c: resolving_funcs[1]). The rejection also notified the
    // host tracker, so the old code printed the throw as an "unhandled promise
    // rejection" — twice (the module promise plus the async module function's
    // internal promise) — and then reported success. A promise already
    // REJECTED at this point is a synchronous throw: report it once, retract
    // the tracker's deferred copies of the same reason, and stop — unless a
    // process.on('uncaughtException') handler absorbed it, in which case Node
    // lets the process continue to the (empty) event loop.
    if unsafe { qjs::JS_PromiseState((*eng).ctx, result) } == qjs::JSPromiseStateEnum::Rejected {
        let reason = unsafe { qjs::JS_PromiseResult((*eng).ctx, result) };
        // SAFETY: reason lives in this ctx; the tracker holds dups of it.
        unsafe { crate::rt::promise::sofuu_rt_suppress_rejections((*eng).ctx, reason) };
        // Node gives a registered process.on('uncaughtException') handler the
        // first shot; when it handles the throw the process continues (and
        // exits 0), so the loop still drains.
        let handled = unsafe { process_dispatch_uncaught((*eng).ctx, reason) } != 0;
        if !handled {
            unsafe { report_uncaught((*eng).ctx, reason) };
        }
        // SAFETY: reason/result are live values.
        unsafe { qjs::sofuu_js_free_value((*eng).ctx, reason) };
        unsafe { qjs::sofuu_js_free_value((*eng).ctx, result) };
        if !handled {
            return 1;
        }
        unsafe { drain_event_loop((*eng).ctx) };
        return if run_status((*eng).ctx).has_uncaught_error { 1 } else { 0 };
    }

    // SAFETY: result is a live value.
    unsafe { qjs::sofuu_js_free_value((*eng).ctx, result) };
    // Run the libuv event loop — drains timers, I/O, and Promise chains.
    // A bounded budget keeps headless UI capture (which sets one) from
    // waiting on an app's forever-repeating `setInterval`; the CLI leaves it
    // unset and keeps run-until-idle semantics.
    unsafe { drain_event_loop((*eng).ctx) };
    unsafe { crate::modules::process::emit_exit_hooks_once((*eng).ctx) };
    // An unhandled rejection (or a microtask overflow) surfaced during the
    // drain: the status flag is the CLI's exit-1 signal. process.exitCode, if
    // the script set one, overrides it in main.rs.
    if run_status((*eng).ctx).has_uncaught_error {
        return 1;
    }
    0
}

/// Report a thrown value exactly once, in Node's order: a registered
/// `process.on('uncaughtException')` handler gets the first shot and keeps the
/// runtime alive; otherwise the throw is dumped to stderr (which also flags
/// the run status the CLI turns into exit 1).
///
/// One helper so the two global-eval entry points below cannot drift on the
/// error path — the difference between them is only whether the completion
/// value comes back to the caller.
unsafe fn dispatch_or_report_uncaught(ctx: *mut qjs::JSContext, exc: qjs::JSValueConst) {
    if unsafe { process_dispatch_uncaught(ctx, exc) } == 0 {
        unsafe { report_uncaught(ctx, exc) };
    }
}

/// engine_eval_string — global eval; exceptions go through
/// process_dispatch_uncaught (uncaughtException handler) first, then the
/// stderr dump + non-zero exit (the C order).
unsafe fn engine_eval_string(
    eng: *mut SofuuEngine,
    source: *const c_char,
    filename: *const c_char,
) -> c_int {
    let ctx = unsafe { (*eng).ctx };
    crate::rt::event_loop::set_current_for(ctx);
    let name = if filename.is_null() { c"<eval>".as_ptr() } else { filename };
    // SAFETY: source is a NUL-terminated C string; strlen from CStr.
    let src_len = unsafe { CStr::from_ptr(source) }.to_bytes().len();
    // SAFETY: eval_source's contract is this one: a live ctx on this thread.
    let (rc, result) = unsafe { eval_source(ctx, source, src_len, name) };
    // SAFETY: result is a live value, owned here.
    unsafe { qjs::sofuu_js_free_value(ctx, result) };
    rc
}

/// Is this source a module in disguise? — the P2-2 probe.
///
/// `await` at the top level is legal in a module and a SyntaxError in a
/// global script, which is why a line copied out of a .js file failed under
/// `sofuu eval` but not under `sofuu run`. The probe parses the source with
/// COMPILE_ONLY, so it executes nothing and raises no user-visible error; only
/// when the SCRIPT parser refuses is the source re-parsed as a module.
///
/// A runtime throw is never a module candidate: the script parser accepted the
/// text, so retrying as a module could only run the program twice.
///
/// Returns Ok(false) for "a plain script", Ok(true) when only the module
/// parser accepted it, and Err(()) with the SCRIPT's parse error re-raised as
/// the pending exception when both refused — the pre-P2-2 message, unchanged.
unsafe fn module_only_source(
    ctx: *mut qjs::JSContext,
    source: *const c_char,
    len: usize,
    name: *const c_char,
) -> Result<bool, ()> {
    let probe = unsafe {
        qjs::JS_Eval(
            ctx,
            source,
            len,
            name,
            qjs::JS_EVAL_TYPE_GLOBAL | qjs::JS_EVAL_FLAG_COMPILE_ONLY,
        )
    };
    if !unsafe { qjs::is_exception(probe) } {
        // SAFETY: the compiled script is not needed; the caller re-parses.
        unsafe { qjs::sofuu_js_free_value(ctx, probe) };
        return Ok(false);
    }
    // SAFETY: the parse error is pending; keep the value while the module
    // parser runs, then put it back if the module parser refuses too.
    let script_err = unsafe { qjs::JS_GetException(ctx) };
    let module = unsafe {
        qjs::JS_Eval(
            ctx,
            source,
            len,
            name,
            qjs::JS_EVAL_TYPE_MODULE | qjs::JS_EVAL_FLAG_COMPILE_ONLY,
        )
    };
    if unsafe { qjs::is_exception(module) } {
        // SAFETY: both parsers refused: drop the module's error and re-raise
        // the script's (JS_Throw moves the reference back into ctx).
        let module_err = unsafe { qjs::JS_GetException(ctx) };
        unsafe { qjs::sofuu_js_free_value(ctx, module_err) };
        unsafe { qjs::JS_Throw(ctx, script_err) };
        return Err(());
    }
    // SAFETY: only the parse result was needed, and script_err is spent.
    unsafe { qjs::sofuu_js_free_value(ctx, module) };
    unsafe { qjs::sofuu_js_free_value(ctx, script_err) };
    Ok(true)
}

/// The shared body of the two eval entry points (engine_eval_string and
/// eval_completion_display): evaluate, report a throw exactly once, drain the
/// event loop, and hand the completion value back to the caller.
///
/// AUDIT-2026-10-31 P2-2: when the source only parses as a module it is
/// evaluated as one (top-level await), and a module body that throws rejects
/// its own promise instead of raising — reported here once, the way
/// engine_eval_file does it for `sofuu run`.
unsafe fn eval_source(
    ctx: *mut qjs::JSContext,
    source: *const c_char,
    len: usize,
    name: *const c_char,
) -> (c_int, qjs::JSValue) {
    crate::rt::event_loop::set_current_for(ctx);
    let is_module = match unsafe { module_only_source(ctx, source, len, name) } {
        Ok(is_module) => is_module,
        // Both parsers refused: the script's error is pending.
        Err(()) => {
            let exc = unsafe { qjs::JS_GetException(ctx) };
            unsafe { dispatch_or_report_uncaught(ctx, exc) };
            unsafe { qjs::sofuu_js_free_value(ctx, exc) };
            return (1, unsafe { qjs::sofuu_js_undefined() });
        }
    };
    let eval_type = if is_module {
        qjs::JS_EVAL_TYPE_MODULE
    } else {
        qjs::JS_EVAL_TYPE_GLOBAL
    };
    let result = unsafe { qjs::JS_Eval(ctx, source, len, name, eval_type) };

    if unsafe { qjs::is_exception(result) } {
        // SAFETY: exception value is live; uncaught dispatch borrows it.
        let exc = unsafe { qjs::JS_GetException(ctx) };
        unsafe { dispatch_or_report_uncaught(ctx, exc) };
        // SAFETY: exc/result are live values.
        unsafe { qjs::sofuu_js_free_value(ctx, exc) };
        unsafe { qjs::sofuu_js_free_value(ctx, result) };
        return (1, unsafe { qjs::sofuu_js_undefined() });
    }

    if is_module
        && unsafe { qjs::JS_PromiseState(ctx, result) } == qjs::JSPromiseStateEnum::Rejected
    {
        let reason = unsafe { qjs::JS_PromiseResult(ctx, result) };
        // SAFETY: reason lives in this ctx; the tracker holds dups of it.
        unsafe { crate::rt::promise::sofuu_rt_suppress_rejections(ctx, reason) };
        let handled = unsafe { process_dispatch_uncaught(ctx, reason) } != 0;
        if !handled {
            unsafe { report_uncaught(ctx, reason) };
        }
        unsafe { qjs::sofuu_js_free_value(ctx, reason) };
        unsafe { qjs::sofuu_js_free_value(ctx, result) };
        return (if handled { 0 } else { 1 }, unsafe { qjs::sofuu_js_undefined() });
    }

    unsafe { drain_event_loop(ctx) };
    /* AUDIT-2026-11-08: exit handlers run once, after the loop drains — the
     * natural-exit half of Node's contract (process.exit() dispatches them
     * itself, and the once-flag keeps the two from doubling). */
    unsafe { crate::modules::process::emit_exit_hooks_once(ctx) };
    // An unhandled rejection surfaced during the drain (C-01): exit 1 unless
    // the script picked a code via process.exitCode (main.rs decides).
    let rc = if run_status(ctx).has_uncaught_error { 1 } else { 0 };
    (rc, result)
}

/// Run a compiled program the way `sofuu run` runs an entry file: read the
/// QuickJS bytecode, build the global function, execute it, then drain the
/// event loop. gzip-wrapped bytecode is accepted (the `.bc.gz` convention the
/// shipped drivers already use), and the reader deliberately does NOT set
/// `JS_READ_OBJ_ROM_DATA`: it copies, so the caller's buffer may be freed as
/// soon as this returns even if the program left closures behind.
///
/// Exit-code precedence is `engine_eval_string`'s, so a compiled agent and
/// `sofuu run agent.ts` agree on what a throw, a rejection and
/// C6: prove a payload's bytecode loads without running it.
///
/// This is the first half of `eval_compiled_and_run` (gzip sniff +
/// `JS_ReadObject`) and deliberately stops there: the compile-time boot probe
/// validates the ARTIFACT, and `JS_EvalFunction` would execute the agent. A
/// probe that ran the program would be measuring the program instead.
///
/// # Safety
/// `ctx` must be a live QuickJS context on the engine thread.
pub unsafe fn compiled_bytecode_loads(
    ctx: *mut qjs::JSContext,
    bytecode: &[u8],
    name: &str,
) -> Result<u64, String> {
    if ctx.is_null() {
        return Err(format!("{name}: no engine context"));
    }
    if bytecode.is_empty() {
        return Err(format!("{name}: no compiled program to load"));
    }
    let mut inflated = Vec::new();
    let bc: &[u8] = if bytecode.len() >= 2 && bytecode[0] == 0x1f && bytecode[1] == 0x8b {
        std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(bytecode), &mut inflated)
            .map_err(|e| format!("{name}: the compiled program is a corrupt gzip stream: {e}"))?;
        &inflated
    } else {
        bytecode
    };
    let loaded = bc.len() as u64;
    let fun = unsafe { qjs::JS_ReadObject(ctx, bc.as_ptr(), bc.len(), qjs::JS_READ_OBJ_BYTECODE) };
    if unsafe { qjs::is_exception(fun) } {
        let exc = unsafe { qjs::JS_GetException(ctx) };
        let raw = unsafe { qjs::sofuu_js_to_cstring(ctx, exc) };
        let detail = if raw.is_null() {
            "unknown load error".to_string()
        } else {
            let s = unsafe { std::ffi::CStr::from_ptr(raw) }
                .to_string_lossy()
                .into_owned();
            unsafe { qjs::sofuu_js_free_cstring(ctx, raw) };
            s
        };
        unsafe {
            qjs::sofuu_js_free_value(ctx, exc);
            qjs::sofuu_js_free_value(ctx, fun);
        }
        return Err(format!("{name}: the compiled program does not load: {detail}"));
    }
    unsafe { qjs::sofuu_js_free_value(ctx, fun) };
    Ok(loaded)
}

/// `process.exitCode` mean.
///
/// # Safety
/// `ctx` must be a live QuickJS context on the engine thread.
pub unsafe fn eval_compiled_and_run(
    ctx: *mut qjs::JSContext,
    bytecode: &[u8],
    name: &str,
) -> c_int {
    if ctx.is_null() || bytecode.is_empty() {
        eprintln!("[sofuu] {name}: no compiled program to run");
        return 1;
    }
    crate::rt::event_loop::set_current_for(ctx);
    let mut inflated = Vec::new();
    let bc: &[u8] = if bytecode.len() >= 2 && bytecode[0] == 0x1f && bytecode[1] == 0x8b {
        if std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(bytecode), &mut inflated)
            .is_err()
        {
            eprintln!("[sofuu] {name}: the compiled program is a corrupt gzip stream");
            return 1;
        }
        &inflated
    } else {
        bytecode
    };

    let fun = unsafe { qjs::JS_ReadObject(ctx, bc.as_ptr(), bc.len(), qjs::JS_READ_OBJ_BYTECODE) };
    if unsafe { qjs::is_exception(fun) } {
        let exc = unsafe { qjs::JS_GetException(ctx) };
        unsafe { dispatch_or_report_uncaught(ctx, exc) };
        unsafe {
            qjs::sofuu_js_free_value(ctx, exc);
            qjs::sofuu_js_free_value(ctx, fun);
        }
        return 1;
    }
    // JS_EvalFunction takes ownership of the function object.
    let result = unsafe { qjs::JS_EvalFunction(ctx, fun) };
    if unsafe { qjs::is_exception(result) } {
        let exc = unsafe { qjs::JS_GetException(ctx) };
        unsafe { dispatch_or_report_uncaught(ctx, exc) };
        unsafe {
            qjs::sofuu_js_free_value(ctx, exc);
            qjs::sofuu_js_free_value(ctx, result);
        }
        return 1;
    }
    /* A program whose completion value is an ALREADY-rejected promise threw
     * synchronously (the module case engine_eval_file documents): report it
     * once and stop, unless process.on('uncaughtException') absorbed it. */
    if unsafe { qjs::JS_PromiseState(ctx, result) } == qjs::JSPromiseStateEnum::Rejected {
        let reason = unsafe { qjs::JS_PromiseResult(ctx, result) };
        unsafe { crate::rt::promise::sofuu_rt_suppress_rejections(ctx, reason) };
        let handled = unsafe { process_dispatch_uncaught(ctx, reason) } != 0;
        if !handled {
            unsafe { report_uncaught(ctx, reason) };
        }
        unsafe {
            qjs::sofuu_js_free_value(ctx, reason);
            qjs::sofuu_js_free_value(ctx, result);
        }
        if !handled {
            return 1;
        }
        unsafe { sofuu_loop_run(ctx) };
        return if run_status(ctx).has_uncaught_error { 1 } else { 0 };
    }
    unsafe { qjs::sofuu_js_free_value(ctx, result) };
    unsafe { sofuu_loop_run(ctx) };
    if run_status(ctx).has_uncaught_error {
        return 1;
    }
    0
}

// ── PC-09: `sofuu eval` echoes its completion value ───────────────

/// `engine_eval_string`, plus the REPL rendering of the completion value.
///
/// `sofuu eval "<code>"` is the one-shot form of `sofuu repl`, so it shows
/// what its program completed with: `sofuu eval "1+1"` prints `2`. The value
/// is rendered by `repl_inspect` — the SAME renderer the interactive REPL
/// uses, not a second formatter — so a string prints as `'hi'`, an object as
/// JSON, and a number the way `%g`/`%lld` rules dictate, on both surfaces.
///
/// The evaluation is `engine_eval_string`'s, step for step (they share
/// `eval_source`): same parse — a global script, or an ES module when the
/// source only parses that way so top-level await works (P2-2) — same
/// filename, the same uncaughtException dispatch, ONE stderr report, the same
/// event-loop drain, the same status. (The completed value is held until
/// after the drain instead of being freed before it, because it is about to
/// be rendered; nothing else about the ordering changes, and no GC-sensitive
/// behaviour depends on the reference being dropped early.) A program that
/// throws therefore produces whatever it produced before — on stderr, with
/// exit 1 — and nothing here writes to stdout, which is what keeps a throwing
/// `eval`'s stdout byte-identical to `sofuu run`'s.
///
/// `None` is "no completion to echo", and it covers three cases:
///   * the completion is `undefined` (a program of statements, or an
///     expression like `console.log(...)` whose value is undefined) — the
///     old silent output, unchanged;
///   * the completion is a Promise. No value exists at completion time, and
///     the renderer can only JSON-encode the pending handle as `{}`, which
///     would put a stray line on stdout AFTER whatever the promise logged.
///     `sofuu eval '<expr>.then(log)' | tail -1` is a real pipeline in the
///     contract harness, so printing the handle would corrupt it. Log from
///     the `.then` when that value matters;
///   * the program did not complete cleanly (see the status check below).
pub unsafe fn eval_completion_display(
    ctx: *mut c_void,
    source: &str,
    filename: &str,
) -> (c_int, Option<String>) {
    let ctx = ctx as *mut qjs::JSContext;
    if ctx.is_null() {
        return (1, None);
    }
    // JS_Eval reads one byte past input_len (see engine_read_file's note), so
    // it gets NUL-terminated storage — the same contract the C-string FFI
    // boundary hands `engine_eval_string`.
    let src = CString::new(source).unwrap_or_default();
    let name = CString::new(filename).unwrap_or_default();

    /* P2-2: eval_source is engine_eval_string's body — same parse (with the
     * module fallback for top-level await), same uncaughtException dispatch,
     * same single report, same drain and status. The completed value is held
     * until after the drain instead of being freed before it, because it is
     * about to be rendered. */
    let (rc, result) =
        unsafe { eval_source(ctx, src.as_ptr(), src.as_bytes().len(), name.as_ptr()) };

    // A rejection or microtask overflow that surfaced during the drain means
    // the program did not complete cleanly, so no value is echoed and the
    // exit-1 signal is the one `engine_eval_string` already gives.
    let display = if rc == 0 {
        unsafe { completion_display(ctx, result) }
    } else {
        None
    };
    // SAFETY: result is a live value, owned here.
    unsafe { qjs::sofuu_js_free_value(ctx, result) };
    (rc, display)
}

/// The echo half of `repl_inspect`: `None` for the two completions that must
/// not be printed, rendering for everything else.
unsafe fn completion_display(
    ctx: *mut qjs::JSContext,
    val: qjs::JSValueConst,
) -> Option<String> {
    if unsafe { qjs::is_undefined(val) } {
        return None;
    }
    // JS_PromiseState reports Invalid for every non-promise, so this asks "is
    // this a promise?" without invoking a user `.then` getter (a completion
    // may be any object; a getter here would run code and could throw).
    if unsafe { qjs::is_object(val) }
        && unsafe { qjs::JS_PromiseState(ctx, val) } != qjs::JSPromiseStateEnum::Invalid
    {
        return None;
    }
    Some(unsafe { repl_inspect(ctx, val) })
}

/// engine_run_jobs — pump the microtask/job queue until empty.
unsafe fn engine_run_jobs(eng: *mut SofuuEngine) {
    loop {
        let mut ctx1: *mut qjs::JSContext = ptr::null_mut();
        let err = unsafe { qjs::JS_ExecutePendingJob((*eng).rt, &mut ctx1) };
        if err <= 0 {
            if err < 0 {
                // A job that threw: same classification as the loop drain.
                let exc = unsafe { qjs::JS_GetException(ctx1) };
                unsafe { report_uncaught(ctx1, exc) };
                unsafe { qjs::sofuu_js_free_value(ctx1, exc) };
            }
            break;
        }
    }
    unsafe { crate::rt::promise::report_dropped_continuations((*eng).ctx) };
}

/// engine_destroy — the C teardown order: surface pending rejections, close
/// this engine's handles (F-2), close the loop, process cleanup, GC, free
/// context + runtime.
unsafe fn engine_destroy(eng: *mut SofuuEngine) {
    if eng.is_null() {
        return;
    }
    // SAFETY: eng is live for the whole teardown sequence.
    unsafe { sofuu_rt_report_pending_rejections((*eng).ctx) };
    // Drop suspended owned Kaze continuations before their QuickJS context
    // disappears; no continuation retains a JSValue or crosses worker threads.
    crate::domains::kaze::cancel_async_runs_for_context(unsafe { (*eng).ctx });
    // PLAN-DESKTOP A: close the poke handle before the loop walk so the
    // close callback frees its storage (the walk skips closing handles).
    // F-2: only if THIS engine owns it — a surviving engine still needs it.
    unsafe { crate::rt::host_poke::sofuu_host_poke_shutdown_for((*eng).ctx) };
    // F-2 (AUDIT-2026-09-01-CLI): with several engines sharing the
    // process-global loop, a teardown must kill THIS engine's in-flight AI
    // requests and close THIS engine's armed handles — a surviving engine's
    // uv_run would otherwise fire them into the memory freed below. Both run
    // while ctx is still live (close callbacks free JSValues with it).
    unsafe { crate::rt::ai::ai_abort_requests_for_ctx((*eng).ctx) };
    unsafe { crate::rt::event_loop::sofuu_loop_shutdown_engine((*eng).ctx) };
    // SAFETY: shutdown drained the registered handles while the context
    // was live. Retain the closed loop through the process handle cleanup.
    let closed_loop = unsafe { crate::rt::event_loop::sofuu_loop_close_engine((*eng).ctx) };
    unsafe { mod_process_cleanup((*eng).ctx) };
    drop(closed_loop);
    // Managed CLI commands hold the process-wide coordinator in a static
    // Arc; release it here so its registry entry + control socket are
    // removed at normal exit instead of lingering as temp leftovers.
    crate::rt::runtime_control::shutdown();
    unsafe { qjs::JS_RunGC((*eng).rt) };
    unsafe { qjs::JS_FreeContext((*eng).ctx) };
    // M0.3/M0.4: detach and free this runtime's isolated state after the
    // context is gone and before the JSRuntime disappears.
    let runtime_state = unsafe { crate::rt::runtime_state::take((*eng).rt) };
    unsafe { qjs::JS_FreeRuntime((*eng).rt) };
    drop(runtime_state);
    // A5: the runtime returned every block through `js_free`; reclaim the
    // heap opaque last so a late callback can never see a freed Arc.
    if !(*eng).heap.is_null() {
        drop(unsafe { sofuu_alloc::qjs::QjsHeap::from_opaque((*eng).heap) });
        (*eng).heap = ptr::null_mut();
    }
    // C-01: the status is per-context — drop this engine's entry so a later
    // engine in the same process starts with a clean exit state.
    RUN_STATUS.with(|m| {
        m.borrow_mut().remove(&status_key((*eng).ctx));
    });
    drop(unsafe { Box::from_raw(eng) });
}

// ── REPL display (engine.c's repl_inspect + engine_eval_repl) ─────

/// `printf("%g")` — 6 significant digits, trailing zeros trimmed,
/// scientific when the rounded exponent is < -4 or >= 6 (C's rule).
/// The integer path in repl_inspect handles the common cases; this
/// preserves the C display for everything else.
fn g_format(d: f64) -> String {
    if d.is_nan() {
        return "nan".to_string();
    }
    if d.is_infinite() {
        return if d.is_sign_negative() { "-inf" } else { "inf" }.to_string();
    }
    if d == 0.0 {
        return if d.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let neg = d.is_sign_negative();
    let ad = d.abs();
    // 6 significant digits, rounded — "d.ddddde±n".
    let sci = format!("{:.5e}", ad);
    let Some(epos) = sci.find('e') else { return sci };
    let Ok(exp) = sci[epos + 1..].parse::<i32>() else { return sci };
    let out = if !(-4..6).contains(&exp) {
        // Scientific: trim trailing zeros from the mantissa.
        let mut mant = sci[..epos].to_string();
        if mant.contains('.') {
            while mant.ends_with('0') {
                mant.pop();
            }
            if mant.ends_with('.') {
                mant.pop();
            }
        }
        let sign = if exp < 0 { "-" } else { "+" };
        format!("{}e{}{:02}", mant, sign, exp.abs())
    } else {
        // Fixed notation, rounded to (5 - exp) decimals, trailing zeros
        // trimmed (%.6g semantics).
        let decimals = (5 - exp).max(0) as usize;
        let mut fs = format!("{:.*}", decimals, ad);
        if fs.contains('.') {
            while fs.ends_with('0') {
                fs.pop();
            }
            if fs.ends_with('.') {
                fs.pop();
            }
        }
        fs
    };
    if neg {
        format!("-{}", out)
    } else {
        out
    }
}

/// repl_inspect — the REPL value renderer (engine.c: colors, %lld for
/// integral doubles in ±1e15, %g otherwise, JSON.stringify for objects).
unsafe fn repl_inspect(ctx: *mut qjs::JSContext, val: qjs::JSValueConst) -> String {
    if unsafe { qjs::is_undefined(val) } {
        return "\x1b[90mundefined\x1b[0m".to_string();
    }
    if unsafe { qjs::is_null(val) } {
        return "\x1b[1mnull\x1b[0m".to_string();
    }

    if (val.tag as i32) == qjs::JS_TAG_BOOL {
        return if unsafe { qjs::JS_ToBool(ctx, val) } != 0 {
            "\x1b[33mtrue\x1b[0m".to_string()
        } else {
            "\x1b[33mfalse\x1b[0m".to_string()
        };
    }

    if unsafe { qjs::is_number(val) } {
        let mut d: f64 = 0.0;
        // SAFETY: val is a number; JS_ToFloat64 writes d on success.
        unsafe { qjs::JS_ToFloat64(ctx, &mut d, val) };
        let ll = d as i64;
        if d == ll as f64 && d >= -1e15 && d <= 1e15 {
            // C: snprintf(buf, "%lld", (long long)d) — the integral path.
            return format!("\x1b[33m{}\x1b[0m", ll);
        }
        return format!("\x1b[33m{}\x1b[0m", g_format(d));
    }

    if unsafe { qjs::sofuu_js_is_string(val) } != 0 {
        // SAFETY: to_cstring returns a ptr we free.
        let s = unsafe { qjs::sofuu_js_to_cstring(ctx, val) };
        let body = if s.is_null() {
            String::new()
        } else {
            let out = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
            unsafe { qjs::sofuu_js_free_cstring(ctx, s) };
            out
        };
        return format!("\x1b[32m'{}'\x1b[0m", body);
    }

    if unsafe { qjs::JS_IsFunction(ctx, val) } != 0 {
        let name = unsafe { qjs::sofuu_js_get_property_str(ctx, val, c"name".as_ptr()) };
        let n = unsafe { qjs::sofuu_js_to_cstring(ctx, name) };
        let name_s = if n.is_null() || unsafe { *n } == 0 {
            "(anonymous)".to_string()
        } else {
            unsafe { CStr::from_ptr(n) }.to_string_lossy().into_owned()
        };
        if !n.is_null() {
            // SAFETY: n from to_cstring on this ctx.
            unsafe { qjs::sofuu_js_free_cstring(ctx, n) };
        }
        unsafe { qjs::sofuu_js_free_value(ctx, name) };
        return format!("\x1b[36m[Function: {}]\x1b[0m", name_s);
    }

    // Array / Object — JSON.stringify.
    if unsafe { qjs::is_object(val) } {
        let undef = unsafe { qjs::sofuu_js_undefined() };
        let json = unsafe { qjs::JS_JSONStringify(ctx, val, undef, undef) };
        if !unsafe { qjs::is_exception(json) } {
            // SAFETY: to_cstring returns a ptr we free.
            let s = unsafe { qjs::sofuu_js_to_cstring(ctx, json) };
            let body = if s.is_null() {
                "{}".to_string()
            } else {
                let out = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
                unsafe { qjs::sofuu_js_free_cstring(ctx, s) };
                out
            };
            unsafe { qjs::sofuu_js_free_value(ctx, json) };
            return format!("\x1b[0m{}\x1b[0m", body);
        }
        unsafe { qjs::sofuu_js_free_value(ctx, json) };
        return "\x1b[0m[Object]\x1b[0m".to_string();
    }

    let str_v = unsafe { qjs::JS_ToString(ctx, val) };
    let s = unsafe { qjs::sofuu_js_to_cstring(ctx, str_v) };
    let body = if s.is_null() {
        String::new()
    } else {
        let out = unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned();
        unsafe { qjs::sofuu_js_free_cstring(ctx, s) };
        out
    };
    unsafe { qjs::sofuu_js_free_value(ctx, str_v) };
    body
}

/// engine_eval_repl_inner — evaluate one REPL line, drain microtasks,
/// and return the display string (malloc'd, C contract).
unsafe fn engine_eval_repl_inner(
    eng: *mut SofuuEngine,
    source: *const c_char,
    is_error: *mut c_int,
) -> *mut c_char {
    let ctx = unsafe { (*eng).ctx };
    let rt = unsafe { (*eng).rt };
    crate::rt::event_loop::set_current_for(ctx);
    let src_len = unsafe { CStr::from_ptr(source) }.to_bytes().len();

    let result = unsafe {
        qjs::JS_Eval(ctx, source, src_len, c"<repl>".as_ptr(), qjs::JS_EVAL_TYPE_GLOBAL)
    };

    // Drain microtasks (engine.c: the for(;;) job loop).
    let mut ctx1: *mut qjs::JSContext = ptr::null_mut();
    loop {
        let e = unsafe { qjs::JS_ExecutePendingJob(rt, &mut ctx1) };
        if e <= 0 {
            break;
        }
    }

    if unsafe { qjs::is_exception(result) } {
        if !is_error.is_null() {
            // SAFETY: is_error is a valid out-ptr.
            unsafe { *is_error = 1 };
        }
        // SAFETY: exc/estr are live values.
        let exc = unsafe { qjs::JS_GetException(ctx) };
        let estr = unsafe { qjs::JS_ToString(ctx, exc) };
        let msg = unsafe { qjs::sofuu_js_to_cstring(ctx, estr) };
        let msg_s = if msg.is_null() {
            "Unknown error".to_string()
        } else {
            let out = unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned();
            unsafe { qjs::sofuu_js_free_cstring(ctx, msg) };
            out
        };
        let mut buf = paint("31", &msg_s).into_owned();
        let stack = unsafe { qjs::sofuu_js_get_property_str(ctx, exc, c"stack".as_ptr()) };
        if !unsafe { qjs::is_undefined(stack) } {
            let st = unsafe { qjs::sofuu_js_to_cstring(ctx, stack) };
            if !st.is_null() {
                let st_s = unsafe { CStr::from_ptr(st) }.to_string_lossy();
                buf.push_str(&format!("\n{}", paint("90", &st_s)));
                // SAFETY: st from to_cstring on this ctx.
                unsafe { qjs::sofuu_js_free_cstring(ctx, st) };
            }
        }
        unsafe { qjs::sofuu_js_free_value(ctx, stack) };
        unsafe { qjs::sofuu_js_free_value(ctx, estr) };
        unsafe { qjs::sofuu_js_free_value(ctx, exc) };
        unsafe { qjs::sofuu_js_free_value(ctx, result) };
        let out = buf.into_bytes();
        return c_bytes_dup(&out);
    }

    /* A REPL line whose value is an ALREADY-REJECTED promise is a failed
     * operation, not a value: JS_Eval does not raise for it, so the REPL
     * rendered the promise as `{}` and the rejection only surfaced at
     * teardown — a swallowed error on a surface that must report it
     * (RULES 3.5.3). Report it once, here, the way Node does. */
    if unsafe { qjs::is_object(result) }
        && unsafe { qjs::JS_PromiseState(ctx, result) } == qjs::JSPromiseStateEnum::Rejected
    {
        let reason = unsafe { qjs::JS_PromiseResult(ctx, result) };
        // Retract the rejection tracker's copy of the same reason so the
        // failure is reported once, not twice.
        unsafe { crate::rt::promise::sofuu_rt_suppress_rejections(ctx, reason) };
        if !is_error.is_null() {
            // SAFETY: is_error is a valid out-ptr.
            unsafe { *is_error = 1 };
        }
        let estr = unsafe { qjs::JS_ToString(ctx, reason) };
        let msg = unsafe { qjs::sofuu_js_to_cstring(ctx, estr) };
        let msg_s = if msg.is_null() {
            "Uncaught (in promise)".to_string()
        } else {
            let out = unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned();
            unsafe { qjs::sofuu_js_free_cstring(ctx, msg) };
            out
        };
        let head = format!("Uncaught (in promise) {msg_s}");
        let mut buf = paint("31", &head).into_owned();
        let stack = unsafe { qjs::sofuu_js_get_property_str(ctx, reason, c"stack".as_ptr()) };
        if !unsafe { qjs::is_undefined(stack) } {
            let st = unsafe { qjs::sofuu_js_to_cstring(ctx, stack) };
            if !st.is_null() {
                let st_s = unsafe { CStr::from_ptr(st) }.to_string_lossy();
                buf.push_str(&format!("\n{}", paint("90", &st_s)));
                // SAFETY: st from to_cstring on this ctx.
                unsafe { qjs::sofuu_js_free_cstring(ctx, st) };
            }
        }
        unsafe { qjs::sofuu_js_free_value(ctx, stack) };
        unsafe { qjs::sofuu_js_free_value(ctx, estr) };
        unsafe { qjs::sofuu_js_free_value(ctx, reason) };
        unsafe { qjs::sofuu_js_free_value(ctx, result) };
        let out = buf.into_bytes();
        return c_bytes_dup(&out);
    }

    let display = unsafe { repl_inspect(ctx, result) };
    unsafe { qjs::sofuu_js_free_value(ctx, result) };
    let out = display.into_bytes();
    c_bytes_dup(&out)
}

/// libc::malloc + copy + NUL — the C "strdup" contract for strings that
/// cross back into sofuu-ffi (which frees them with libc::free).
fn c_bytes_dup(s: &[u8]) -> *mut c_char {
    // SAFETY: malloc'd block is exactly the right size + NUL.
    let p = unsafe { libc::malloc(s.len() + 1) } as *mut u8;
    if p.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(s.as_ptr(), p, s.len());
        *p.add(s.len()) = 0;
    }
    p as *mut c_char
}

// ── Tests ───────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// A bare engine: runtime + context, no native modules. The REPL path
    /// needs nothing else, and registering every module would make a unit
    /// test depend on all of them.
    fn bare_engine() -> *mut SofuuEngine {
        unsafe {
            let rt = qjs::JS_NewRuntime();
            assert!(!rt.is_null(), "no QuickJS runtime");
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null(), "no QuickJS context");
            Box::into_raw(Box::new(SofuuEngine {
                rt,
                ctx,
                heap: ptr::null_mut(),
            }))
        }
    }

    unsafe fn free_bare_engine(eng: *mut SofuuEngine) {
        unsafe {
            qjs::JS_FreeContext((*eng).ctx);
            qjs::JS_FreeRuntime((*eng).rt);
            drop(Box::from_raw(eng));
        }
    }

    /// Evaluate one REPL line; returns (is_error flag, rendered output).
    fn repl_line(eng: *mut SofuuEngine, src: &str) -> (c_int, String) {
        let c_src = CString::new(src).unwrap();
        let mut is_error: c_int = 0;
        // SAFETY: eng is a live bare engine; c_src is NUL-terminated.
        let out = unsafe { engine_eval_repl_inner(eng, c_src.as_ptr(), &mut is_error) };
        assert!(!out.is_null(), "the REPL produced no output for {src:?}");
        // SAFETY: out is a malloc'd C string.
        let s = unsafe { CStr::from_ptr(out) }.to_string_lossy().into_owned();
        unsafe { libc::free(out as *mut c_void) };
        (is_error, s)
    }

    /// A value still renders as a value.
    #[test]
    fn repl_renders_a_value() {
        let eng = bare_engine();
        let (is_error, out) = repl_line(eng, "1+1");
        assert_eq!(is_error, 0, "a plain value is not an error: {out}");
        assert!(out.contains('2'), "{out}");
        unsafe { free_bare_engine(eng) };
    }

    /// A throw is an error: the flag is set and the message names the cause.
    #[test]
    fn repl_reports_a_thrown_error() {
        let eng = bare_engine();
        let (is_error, out) = repl_line(eng, "throw new Error('boom')");
        assert_eq!(is_error, 1, "a throw must be flagged: {out}");
        assert!(out.contains("boom"), "{out}");
        unsafe { free_bare_engine(eng) };
    }

    /// A rejected promise is a failed operation, not a value. JS_Eval does
    /// not raise for it, so without the rejection check the REPL rendered
    /// `{}` and the failure only surfaced at teardown.
    #[test]
    fn repl_reports_a_rejected_promise() {
        let eng = bare_engine();
        let (is_error, out) = repl_line(eng, "Promise.reject(new Error('nope'))");
        assert_eq!(is_error, 1, "a rejected promise must be flagged: {out}");
        assert!(
            out.contains("Uncaught (in promise)"),
            "the rejection must be named as such: {out}"
        );
        assert!(out.contains("nope"), "the cause must survive: {out}");
        assert!(
            !out.trim().starts_with('{'),
            "the promise must not be rendered as a value: {out}"
        );
        unsafe { free_bare_engine(eng) };
    }
}
