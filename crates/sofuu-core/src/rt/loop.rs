// rt/loop.rs — global libuv event loop + QuickJS microtask interleaving (M1).
//
// Port of the retired `src/io/loop.c`, semantics verbatim: after every libuv
// I/O callback we pump QuickJS pending jobs (Promise .then chains,
// async/await continuations), by running the loop in UV_RUN_ONCE mode in a
// tight loop until BOTH the libuv loop and the JS job queue are drained.
//
// C symbols replaced: sofuu_loop_init / sofuu_loop_get / sofuu_loop_run /
// sofuu_loop_close (declared in src/io/loop.h — still included by the C
// callers; only the implementation moved here).
//
// Storage note: the loop is allocated ONCE per process and never freed.
// engine_destroy() runs sofuu_loop_close() BEFORE mod_process_cleanup(),
// which still touches uv handles (uv_timer_stop / uv_close / uv_read_stop)
// that hold a pointer to the loop — so the storage must outlive the close,
// exactly like the old C `static uv_loop_t g_loop`.

use std::cell::Cell;
use std::ffi::c_void;
use std::ptr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};

use sofuu_ffi::qjs::JSContext;
use sofuu_ffi::uv::{self, UvHandle, UvLoop, UV_RUN_NOWAIT, UV_RUN_ONCE};

use crate::rt::promise::{sofuu_flush_jobs, sofuu_flush_jobs_bounded, sofuu_flush_jobs_ceiling, sofuu_flush_jobs_until};

/// The global libuv loop (`static uv_loop_t g_loop` in the retired loop.c).
/// Sized via a C shim — uv_loop_t is opaque to Rust.
static G_LOOP: AtomicPtr<UvLoop> = AtomicPtr::new(ptr::null_mut());
static G_LOOP_CLEAN_CLOSE: AtomicBool = AtomicBool::new(false);
/// How many engines currently hold the live loop (H1 multi-instance). The
/// loop is process-global by design, so `sofuu_loop_init` is idempotent —
/// a second engine in the same process reuses the existing loop and just
/// takes a reference — and `sofuu_loop_close` only tears down when the LAST
/// holder releases it. `refs == 0` means "not live"; the storage is still
/// retained (never freed) per the module docs, and the next init allocates
/// a fresh loop exactly like the original single-instance behavior.
static G_LOOP_REFS: AtomicUsize = AtomicUsize::new(0);

// ── MS4.5: per-engine loops ──────────────────────────────────────────
//
// The loop used to be one process-global `uv_loop_t`, so every engine in a
// process shared one poller: a timer armed by engine A was walked and woken
// by engine B's `uv_run`, and the `G_LOOP` atomic was read on every handle
// arm. Engines now get their own loop (allocated by `sofuu_loop_init_for`
// at engine_create). `sofuu_loop_get` resolves the current engine's loop
// through a thread-local, falling back to the legacy global loop for the
// C-ABI/test paths that create contexts by hand.
//
// The `G_LOOP` path stays fully supported: `sofuu_loop_init()` still
// allocates it, and an unmapped ctx runs/drains on it. Engine-created
// contexts map to their own loop; the map is keyed by ctx pointer (never
// dereferenced), so a stale entry can only be looked up, never followed.
thread_local! {
    static CURRENT_LOOP: Cell<*mut UvLoop> = const { Cell::new(ptr::null_mut()) };
}

/// ctx → loop ownership. Values are `uv_loop_t*` as usize so the registry
/// is `Send`; only the owning engine thread dereferences them.
static ENGINE_LOOPS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

fn engine_loop_for(ctx: *mut JSContext) -> *mut UvLoop {
    if ctx.is_null() {
        return ptr::null_mut();
    }
    let key = ctx as usize;
    match ENGINE_LOOPS.lock() {
        Ok(map) => map
            .iter()
            .find(|(c, _)| *c == key)
            .map(|(_, lp)| *lp as *mut UvLoop)
            .unwrap_or(ptr::null_mut()),
        Err(_) => ptr::null_mut(),
    }
}

/// Make `ctx`'s loop the one `sofuu_loop_get()` returns until the next
/// switch. Called at every eval/run/tick boundary; the fallback (unmapped
/// ctx) intentionally leaves the previous loop in place so host code that
/// runs just after an engine call still sees a live loop.
pub(crate) fn set_current_for(ctx: *mut JSContext) {
    let lp = engine_loop_for(ctx);
    if !lp.is_null() {
        CURRENT_LOOP.with(|c| c.set(lp));
    }
}

fn current_loop() -> *mut UvLoop {
    let tls = CURRENT_LOOP.with(|c| c.get());
    if !tls.is_null() {
        return tls;
    }
    G_LOOP.load(Ordering::Relaxed)
}

extern "C" {
    /// `sizeof(uv_loop_t)` (src/ffi_shim.c).
    fn sofuu_uv_loop_size() -> usize;
    /// mod_process.c — dispatch any SIGINT/SIGTERM that fired since the last
    /// check (process.on handlers or the exit(130/143) fallback). Stays C
    /// until M3; the retired loop.c called it after every UV_RUN_ONCE.
    fn process_dispatch_pending_signals();
}

// ── F-2 (AUDIT-2026-09-01-CLI): per-ctx armed-handle registry ──────────
//
// The loop is process-global; `sofuu_loop_close` deliberately tears it down
// only when the LAST engine releases it. That leaves a gap: destroying one
// of several live engines does NOT close that engine's handles, and its
// still-armed timers/pipes/polls carry `data` pointers into the Rust boxes
// and JSContext that engine_destroy is about to free. The next engine's
// uv_run would fire them into freed memory (use-after-free).
//
// Every module that arms a uv handle for a specific engine registers it
// here (track_handle); the handle's close callback unregisters it
// (untrack_handle). At engine teardown, sofuu_loop_shutdown_engine closes
// exactly the handles that belong to the dying ctx and drains the close
// callbacks out of the shared loop — while every other engine's handles
// stay live. Attribution is by JSContext, so two engines on ONE thread are
// attributed correctly too (capi multi-instance runs them that way).

/// `uv_close_cb` shape — the same signature the uv modules already use.
pub type UvCloseCb = unsafe extern "C" fn(*mut UvHandle);

struct ArmedHandle {
    /// The engine context the handle belongs to (attribution key).
    ctx: *mut JSContext,
    /// The armed uv handle (uv_timer_t / uv_pipe_t / uv_poll_t / …).
    handle: *mut UvHandle,
    /// The close callback the owning module wants (frees its storage/box).
    close: Option<UvCloseCb>,
}

// SAFETY: the raw pointers are only ever dereferenced on the loop thread
// (track at arm time, untrack in close callbacks, shutdown in the teardown
// path — all loop-thread), and every mutation of the registry is behind the
// ARMED mutex. The registry never "sends" a handle anywhere; it is a
// bookkeeping list for loop-thread consumers.
unsafe impl Send for ArmedHandle {}

static ARMED: Mutex<Vec<ArmedHandle>> = Mutex::new(Vec::new());

/// Register an armed uv handle against `ctx` so a later per-engine teardown
/// can close it without touching other engines' handles. Re-registering the
/// same handle pointer is a no-op (dedupe by pointer). Call right after the
/// handle is armed (init/start); the handle's close callback must call
/// untrack_handle.
///
/// # Safety
/// `handle` must be a live uv handle armed on the global loop; `ctx` must be
/// the engine context that owns it. Loop thread.
pub unsafe fn track_handle(ctx: *mut JSContext, handle: *mut UvHandle, close: Option<UvCloseCb>) {
    if handle.is_null() {
        return;
    }
    if let Ok(mut armed) = ARMED.lock() {
        if armed.iter().any(|e| e.handle == handle) {
            return;
        }
        armed.push(ArmedHandle { ctx, handle, close });
    }
}

/// Drop the registration for `handle` (called from its close callback — the
/// handle is fully closed by then). Unknown pointers are ignored.
pub fn untrack_handle(handle: *mut UvHandle) {
    if let Ok(mut armed) = ARMED.lock() {
        armed.retain(|e| e.handle != handle);
    }
}

/// Close and drain every armed handle that belongs to `ctx`, leaving all
/// other engines' handles live. Single-engine teardown is unaffected: the
/// last-engine `sofuu_loop_close` walk closes whatever is left (and
/// untracks it).
///
/// Ordering matters: close callbacks fire during the drain while `ctx` is
/// still live, so cbs that free JSValues with ctx stay valid. The ARMED lock
/// is released before uv_run (close cbs may call track/untrack).
///
/// # Safety
/// `ctx` must be the dying engine's context; must run on the loop thread
/// before JS_FreeContext/JS_FreeRuntime. No new handles for `ctx` may be
/// armed afterwards.
#[no_mangle]
pub unsafe extern "C" fn sofuu_loop_shutdown_engine(ctx: *mut JSContext) {
    let lp = ctx_loop(ctx);
    if lp.is_null() {
        return;
    }
    set_current_for(ctx);
    /* Extract this engine's entries; drop the lock before uv_run — close
     * callbacks may re-enter track/untrack. */
    let mine: Vec<ArmedHandle> = match ARMED.lock() {
        Ok(mut armed) => {
            let (mine, rest): (Vec<_>, Vec<_>) = armed.drain(..).partition(|e| e.ctx == ctx);
            *armed = rest;
            mine
        }
        Err(_) => return, /* poisoned registry — last-engine walk still cleans up */
    };
    if mine.is_empty() {
        return;
    }
    for e in &mine {
        if uv::uv_is_closing(e.handle) == 0 {
            uv::uv_close(e.handle, e.close);
        }
    }
    /* Drain the shared loop so the close callbacks fire NOW (while ctx is
     * still live) instead of during another engine's later uv_run. NOWAIT
     * never blocks on the surviving engines' long timers; a handful of
     * iterations is plenty — libuv delivers pending close callbacks on the
     * very next closing phase, and none of our close cbs re-arm handles. */
    for _ in 0..8 {
        if uv::uv_loop_alive(lp) == 0 {
            break;
        }
        uv::uv_run(lp, UV_RUN_NOWAIT);
    }
}

fn loop_ptr() -> *mut UvLoop {
    G_LOOP.load(Ordering::Relaxed)
}

/// Resolve the loop an operation on `ctx` must use: its engine loop when
/// one was allocated, otherwise the legacy process-global loop.
fn ctx_loop(ctx: *mut JSContext) -> *mut UvLoop {
    let lp = engine_loop_for(ctx);
    if lp.is_null() {
        G_LOOP.load(Ordering::Relaxed)
    } else {
        lp
    }
}

/// Test isolation: many standalone-context tests lazily create the shared
/// loop (`sofuu_loop_get`) and never call `sofuu_loop_close`, so its refcount
/// is not 1 when the teardown test runs in the same process. That test is the
/// only one that must observe the LAST-holder path (walk + close), so it
/// forces the count under `test_loop_lock` instead of inheriting refs from
/// tests that finished long ago.
#[cfg(test)]
pub(crate) fn test_loop_make_last_holder() {
    G_LOOP_REFS.store(1, Ordering::Relaxed);
}

/// # Safety
/// Called once at runtime boot (engine_create). Must run on the loop thread.
/// Idempotent: a second engine in the same process reuses the existing loop
/// (H1 multi-instance — each engine just takes a reference). After a full
/// close (refs dropped to 0) the next init allocates a fresh loop, exactly
/// like the original single-instance behavior.
#[no_mangle]
pub unsafe extern "C" fn sofuu_loop_init() {
    if G_LOOP_REFS.load(Ordering::Relaxed) > 0 {
        // Already live — another engine holds it; just take a reference.
        G_LOOP_REFS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // A5: the metered libuv heap must be installed before the first
    // uv_loop_init. A late install latches `replace_failed`, and the status
    // surface reports libuv as unmetered instead of pretending.
    unsafe { uv::install_metered_allocator() };
    let prev = G_LOOP.swap(ptr::null_mut(), Ordering::Relaxed);
    let lp = if !prev.is_null() && G_LOOP_CLEAN_CLOSE.swap(false, Ordering::Relaxed) {
        prev
    } else {
        G_LOOP_CLEAN_CLOSE.store(false, Ordering::Relaxed);
        libc::malloc(sofuu_uv_loop_size()) as *mut UvLoop
    };
    if lp.is_null() {
        eprintln!("[sofuu] sofuu_loop_init: out of memory allocating uv loop");
        return;
    }
    // SAFETY: lp is a fresh, correctly-sized allocation for a uv_loop_t.
    let rc = uv::uv_loop_init(lp);
    if rc != 0 {
        eprintln!("[sofuu] sofuu_loop_init: uv_loop_init failed (rc={})", rc);
        libc::free(lp as *mut c_void);
        return;
    }
    G_LOOP.store(lp, Ordering::Relaxed);
    G_LOOP_REFS.store(1, Ordering::Relaxed);
}

/// Allocate a dedicated loop for `ctx` and map it. Engine create calls
/// this after the JS context exists; the loop is never shared with another
/// engine, so each engine's timers/I/O are pumped only by its own run.
///
/// # Safety
/// `ctx` must be the engine's live QuickJS context; loop thread.
pub unsafe fn sofuu_loop_init_for(ctx: *mut JSContext) {
    unsafe { uv::install_metered_allocator() };
    let lp = libc::malloc(sofuu_uv_loop_size()) as *mut UvLoop;
    if lp.is_null() {
        eprintln!("[sofuu] sofuu_loop_init_for: out of memory allocating uv loop");
        /* Fail closed on the shared loop rather than handing out a null
         * loop to every module. */
        sofuu_loop_init();
        return;
    }
    let rc = uv::uv_loop_init(lp);
    if rc != 0 {
        eprintln!("[sofuu] sofuu_loop_init_for: uv_loop_init failed (rc={})", rc);
        libc::free(lp as *mut c_void);
        sofuu_loop_init();
        return;
    }
    if let Ok(mut map) = ENGINE_LOOPS.lock() {
        map.push((ctx as usize, lp as usize));
    }
    CURRENT_LOOP.with(|c| c.set(lp));
}

/// # Safety
/// The loop must have been initialized (engine boot).
#[no_mangle]
pub unsafe extern "C" fn sofuu_loop_get() -> *mut UvLoop {
    let lp = current_loop();
    if !lp.is_null() {
        return lp;
    }
    /* C-ABI callers can arm a handle before any loop was initialized (the
     * old contract required engine boot first, but a null loop crashed at
     * the first uv_*_init). Lazily create the legacy loop instead. */
    sofuu_loop_init();
    loop_ptr()
}

/// Run until both are true:
///   1. No pending libuv handles/requests (UV_RUN_ONCE returns 0)
///   2. No pending QuickJS jobs
///
/// # Safety
/// `ctx` must be the live runtime context (loop thread).
#[no_mangle]
pub unsafe extern "C" fn sofuu_loop_run(ctx: *mut JSContext) {
    sofuu_loop_run_bounded(ctx, None)
}

/// R-14: continuations executed per round before libuv gets a turn.
///
/// The old flat 1024 — combined with `on_sleep_timer` draining the WHOLE
/// queue from inside every 0 ms timer callback — let 5,000
/// `scheduler.yield()` chains starve a 1 ms `setInterval` down to a few
/// ticks per 1.5 s (audit: 7/1.5 s). A 256-job round polls timers/I/O four
/// times as often while still amortising the poll; ordering is unchanged
/// (jobs run FIFO and every continuation still runs before the loop may
/// exit — the bound only decides WHEN libuv is polled, never whether a job
/// runs).
pub(crate) const MICROTASK_BATCH: usize = 256;
pub(crate) const MICROTASK_BATCH_MAX: usize = 1024;
pub(crate) const MICROTASK_BATCH_MIN: usize = 64;

/// Continuations one drain may run before the queue counts as runaway
/// (PLAN-AUDIT-REMEDIATION Task 1.3: 10,000,000 jobs or a wall timeout).
/// Reaching it is a script bug — a continuation that re-queues itself — and is
/// reported as RangeError + exit 1 rather than silently starving I/O.
pub(crate) const MICROTASK_CEILING: usize = 10_000_000;

/// Calculate adaptive microtask batch size based on libuv event loop latency pressure.
///
/// Under saturated event loops:
/// - If `uv_backend_timeout == 0`: An expired timer or pending I/O event is immediately ready.
///   Clamp batch size to `MICROTASK_BATCH_MIN` (64) so high-priority I/O or timer events are never delayed.
/// - If `uv_backend_timeout < 0` or `timeout > 5`: No immediate I/O or timer is pending.
///   Expand batch size up to `MICROTASK_BATCH_MAX` (1024) to drain saturated microtask floods
///   with 4x fewer roundtrips and zero useless non-blocking syscalls.
/// - Otherwise: Use standard baseline `MICROTASK_BATCH` (256).
#[inline]
pub(crate) fn adaptive_microtask_batch(lp: *mut UvLoop) -> usize {
    if lp.is_null() {
        return MICROTASK_BATCH;
    }
    let timeout = unsafe { uv::uv_backend_timeout(lp) };
    if timeout == 0 {
        MICROTASK_BATCH_MIN
    } else if timeout < 0 || timeout > 5 {
        MICROTASK_BATCH_MAX
    } else {
        MICROTASK_BATCH
    }
}

/// R-14 (second half): how much microtask work ONE libuv round may spend
/// inside native macrotask callbacks (timer / immediate / sleep).
///
/// `MICROTASK_BATCH` bounds each individual flush, but a round can fire
/// thousands of callbacks: 5,000 concurrent `scheduler.yield()` chains made
/// every 1 ms timer callback flush its own 256-job batch, i.e. 1.28 M
/// microtask steps before libuv was polled again — measured 20 interval
/// ticks / 1.5 s. The budget makes the per-round cost O(budget) instead of
/// O(callbacks x batch), so timers keep firing while every continuation
/// still runs (ordering per callback is unchanged for the first callbacks of
/// the round; the remainder drain in the loop immediately after `uv_run`).
pub(crate) const ROUND_MICROTASK_BUDGET: usize = 4096;

static ROUND_BUDGET_LEFT: ::core::sync::atomic::AtomicUsize =
    ::core::sync::atomic::AtomicUsize::new(ROUND_MICROTASK_BUDGET);

/// Re-arm the per-round microtask budget. Called once per libuv round.
#[inline]
pub(crate) fn begin_round() {
    ROUND_BUDGET_LEFT.store(ROUND_MICROTASK_BUDGET, ::core::sync::atomic::Ordering::Relaxed);
}

/// Claim up to `max` jobs of this round's budget. Returns 0 once the round is
/// spent — the caller then skips its flush entirely and libuv is polled.
#[inline]
pub(crate) fn take_round_allowance(max: usize) -> usize {
    let mut cur = ROUND_BUDGET_LEFT.load(::core::sync::atomic::Ordering::Relaxed);
    loop {
        if cur == 0 {
            return 0;
        }
        let take = if cur < max { cur } else { max };
        match ROUND_BUDGET_LEFT.compare_exchange_weak(
            cur,
            cur - take,
            ::core::sync::atomic::Ordering::Relaxed,
            ::core::sync::atomic::Ordering::Relaxed,
        ) {
            Ok(_) => return take,
            Err(actual) => cur = actual,
        }
    }
}

/// [`sofuu_loop_run`] with an optional wall-clock bound.
///
/// The unbounded loop can never give up on its own: it exits only when libuv
/// reports no pending work AND no handle is still alive. A test that leaves a
/// single handle open — or a transfer that never completes — therefore spins
/// forever. That is exactly what happened on the Linux CI runners, where
/// `cargo test` sat in one http_client test until the 35-minute job timeout
/// killed it, while the same test passes in 2.8s locally.
///
/// `max` bounds the whole run. It is intentionally None for the product path
/// (`sofuu_loop_run`): a long-lived server SHOULD keep serving, and the
/// network layer has its own request deadlines. The bound exists for the
/// test helper, where "hang forever" must be "fail with a message".
///
/// # Safety
/// `ctx` must be the live runtime context (loop thread).
pub(crate) unsafe fn sofuu_loop_run_bounded(
    ctx: *mut JSContext,
    max: Option<std::time::Duration>,
) {
    let started = max.map(|_| std::time::Instant::now());
    let bounded = started.is_some();
    let deadline = started.zip(max).map(|(t0, limit)| t0 + limit);
    let lp = ctx_loop(ctx);
    if lp.is_null() {
        return;
    }
    /* MS4.5: pin this engine's loop for the whole drain, including the
     * callbacks uv_run dispatches (a timer callback that arms another
     * handle must land on the same loop). */
    set_current_for(ctx);
    let mut timed_out = false;
    loop {
        /* C-03: a heap-ceiling failure while draining means the job queue can
         * no longer grow (QuickJS silently drops what it cannot enqueue), so
         * the substrate must stop instead of pretending the turn completed.
         * The error itself was already reported once by promise.rs. */
        if crate::rt::engine::run_status(ctx).fatal {
            break;
        }
        /* The bound is checked at the TOP as well as the bottom: the
         * starvation branch below `continue`s straight back here, and a
         * single ceiling-sized drain can run for minutes. A test that
         * overran its deadline therefore used to hold TEST_LOOP_LOCK and
         * wedge every other loop test behind it. */
        if let Some(deadline) = deadline {
            if std::time::Instant::now() > deadline {
                eprintln!(
                    "[sofuu] sofuu_loop_run_bounded: giving up after {:?} \
                     (handles still alive — a test is leaking one, or a \
                     transfer never completed)",
                    max.unwrap_or_default()
                );
                timed_out = true;
                break;
            }
        }
        /* Node ordering: a continuation queued before a timer must run before
         * that timer's callback. The old per-round batch (R-14) let a 400 ms
         * timer fire while 199,936 of 200,000 continuations were still queued
         * (AUDIT-2026-11-08 CLI-054), so the callback observed a half-empty
         * world. The drain is now exhaustive, with a 10M-continuation ceiling
         * that reports a RangeError instead of starving the loop forever
         * (only a continuation that re-queues itself can reach it). */
        /* A bounded run must stay interruptible WITHOUT changing microtask
         * semantics: the drain still runs the whole queue, but checks its
         * deadline every 1,024 jobs and returns early when the budget is
         * spent. Draining only a 256-job batch here made QuickJS report a
         * queue-depth overflow at 257 and knocked the 1,000-continuation
         * ordering test down to 257. */
        let drained = if bounded {
            sofuu_flush_jobs_until(ctx, MICROTASK_CEILING, deadline)
        } else {
            sofuu_flush_jobs_ceiling(ctx, MICROTASK_CEILING)
        };
        if !drained {
            /* Starvation escape: poll libuv without blocking so timers/I/O run */
            begin_round();
            uv::uv_run(lp, UV_RUN_NOWAIT);
            process_dispatch_pending_signals();
            /* Continue draining pending microtasks without blocking in UV_RUN_ONCE */
            continue;
        }

        /* All microtasks drained. Run one round of libuv I/O.
         *
         * A bounded wait must never enter UV_RUN_ONCE: it sleeps until the
         * next event, and a live-but-idle handle (a child that already
         * exited, a handle left by an earlier test on the shared legacy
         * loop) produces no event at all — the deadline check below then
         * never runs, which is how a "60 s bound" hung the suite for
         * minutes. Poll instead so the bound is real; unbounded product
         * loops keep the blocking round. */
        begin_round();
        let has_pending = if bounded {
            let rc = uv::uv_run(lp, UV_RUN_NOWAIT);
            if rc == 0 && uv::uv_loop_alive(lp) != 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            rc
        } else {
            uv::uv_run(lp, UV_RUN_ONCE)
        };

        /* Dispatch any SIGINT/SIGTERM that fired (process.on handlers or
         * the exit(130/143) fallback) — previously dead code. */
        process_dispatch_pending_signals();

        /* After libuv fires callbacks, flush JS microtasks again (bounded adaptively) */
        let batch_after = adaptive_microtask_batch(lp);
        let drained_after = sofuu_flush_jobs_bounded(ctx, batch_after);
        if !drained_after {
            begin_round();
            uv::uv_run(lp, UV_RUN_NOWAIT);
            process_dispatch_pending_signals();
        }

        /* MS1.1 / MS1.4 idle pump: reader continuations have run, so parked
         * fetch bodies are freeable, and an idle local-model cache can be
         * dropped once its TTL expires. Both are cheap no-ops when empty. */
        crate::rt::http_client::reclaim_orphans_idle();
        crate::rt::ai::evict_idle_models_if_due();
        crate::rt::engine::idle_gc_tick_pressure(ctx);

        if has_pending == 0 && uv::uv_loop_alive(lp) == 0 {
            /* Only exit if the microtask queue is genuinely empty too */
            if sofuu_flush_jobs_bounded(ctx, MICROTASK_BATCH) {
                break;
            }
        }

        /* Test-only escape hatch: a bound means a hang is reported as a
         * failure instead of stalling the runner forever. */
        if let (Some(t0), Some(limit)) = (started, max) {
            if t0.elapsed() > limit {
                eprintln!(
                    "[sofuu] sofuu_loop_run_bounded: giving up after {:?} \
                     (handles still alive — a test is leaking one, or a \
                     transfer never completed)",
                    limit
                );
                timed_out = true;
                break;
            }
        }
    }

    /* Final flush after the loop fully drains — skipped when the substrate
     * failed (the queue QuickJS could not grow is what we would be pumping;
     * the overflow was already reported once) and when the deadline fired
     * (an unbounded drain here would re-introduce the very hang the bound
     * exists to escape). */
    if !timed_out && !crate::rt::engine::run_status(ctx).fatal {
        sofuu_flush_jobs(ctx);
    }
}

/// One non-blocking turn of the engine loop: flush JS microtasks, poll
/// libuv ONCE without waiting (UV_RUN_NOWAIT — never blocks on handles
/// or timers), then flush microtasks again so an I/O callback's
/// continuations land in the same call.
///
/// This is the incremental pump embedded hosts need to drive an async
/// feature (a chat turn) to completion across repeated calls while the
/// runtime thread stays schedulable — a cancel poke or a host query must
/// never wait behind an until-idle drain. The full-drain variants
/// (`sofuu_loop_run` / `_bounded`) keep their block-until-idle semantics
/// for hosts that evaluate complete one-shot features.
///
/// # Safety
/// `ctx` must be the live runtime context (loop thread).
pub unsafe extern "C" fn sofuu_loop_tick_nb(ctx: *mut JSContext) {
    let lp = ctx_loop(ctx);
    if lp.is_null() {
        return;
    }
    set_current_for(ctx);
    let batch = adaptive_microtask_batch(lp);
    sofuu_flush_jobs_bounded(ctx, batch);
    uv::uv_run(lp, UV_RUN_NOWAIT);
    process_dispatch_pending_signals();
    sofuu_flush_jobs_bounded(ctx, batch);
    crate::rt::http_client::reclaim_orphans_idle();
    crate::rt::ai::evict_idle_models_if_due();
    crate::rt::engine::idle_gc_tick_pressure(ctx);
}

/// One blocking engine-loop round for a host waiting on a specific JS
/// result (the C-ABI funnel's `__capi_r` envelope) while a long-lived
/// timer keeps the loop alive — the embedded UI `setInterval` event pump.
///
/// `sofuu_loop_run`'s "drain until libuv is idle" contract can never be
/// satisfied once `src/js/ui.js` mounts a view, so the blocking call path
/// uses this primitive between envelope probes instead.
///
/// # Safety
/// `ctx` must be the live runtime context (loop thread).
pub unsafe fn sofuu_loop_round_blocking(ctx: *mut JSContext) {
    let lp = ctx_loop(ctx);
    if lp.is_null() {
        return;
    }
    set_current_for(ctx);
    let batch = adaptive_microtask_batch(lp);
    sofuu_flush_jobs_bounded(ctx, batch);
    uv::uv_run(lp, UV_RUN_ONCE);
    process_dispatch_pending_signals();
    sofuu_flush_jobs_bounded(ctx, batch);
    crate::rt::http_client::reclaim_orphans_idle();
    crate::rt::ai::evict_idle_models_if_due();
    crate::rt::engine::idle_gc_tick_pressure(ctx);
}

/// Pin `ctx`'s engine loop as the active TLS loop before evaluating JS that
/// may arm handles (fetch/poll/timer) outside the event-loop drain. LC5:
/// multi-runtime C-ABI hosts on one thread must target the runtime they are
/// about to call, not whichever engine was created last.
///
/// # Safety
/// `ctx` must be the live runtime context (loop thread).
pub unsafe fn sofuu_loop_pin(ctx: *mut JSContext) {
    set_current_for(ctx);
}

/// True while the process event loop still has active handles. A caller
/// waiting on a JS promise uses this to tell "not settled yet" from
/// "settled or abandoned" instead of spinning on an empty loop.
pub fn sofuu_loop_alive() -> bool {
    unsafe {
        let lp = current_loop();
        !lp.is_null() && uv::uv_loop_alive(lp) != 0
    }
}

/// Walk callback: closes any handle that is still active.
unsafe extern "C" fn walk_close_cb(handle: *mut UvHandle, _arg: *mut c_void) {
    // SAFETY: handle is a live handle visited by uv_walk.
    if uv::uv_is_closing(handle) == 0 {
        uv::uv_close(handle, None);
    }
    /* Last-engine walk: whatever it closes is gone — drop its registration
     * so the registry never holds stale pointers across a full close. */
    untrack_handle(handle);
}

/// An already closed loop whose address must survive process handle cleanup.
#[must_use = "the loop memory must outlive process handle cleanup"]
pub(crate) struct ClosedEngineLoop(*mut UvLoop);

impl Drop for ClosedEngineLoop {
    fn drop(&mut self) {
        CURRENT_LOOP.with(|current| {
            if current.get() == self.0 {
                current.set(ptr::null_mut());
            }
        });
        // SAFETY: uv_loop_close succeeded and this owner is the only owner
        // remaining after the context-to-loop mapping was removed.
        unsafe { libc::free(self.0.cast()) };
    }
}

/// Close the dedicated loop and remove its mapping. Keep the result alive
/// while process cleanup may still visit its already closed handles.
///
/// # Safety
/// `ctx` must be the dying engine's context; loop thread, after
/// sofuu_loop_shutdown_engine.
pub(crate) unsafe fn sofuu_loop_close_engine(ctx: *mut JSContext) -> Option<ClosedEngineLoop> {
    let lp = engine_loop_for(ctx);
    if lp.is_null() {
        /* No dedicated loop (manual ctx / legacy C path): preserve the old
         * behavior and release one reference from the global loop. */
        sofuu_loop_close();
        return None;
    };
    // LC5: close curl/ai timers and checks bound to this loop before the walk.
    crate::rt::http_client::close_loop_state(lp);
    crate::rt::ai::close_loop_state(lp);
    uv::uv_walk(lp, Some(walk_close_cb), ptr::null_mut());
    uv::uv_run(lp, UV_RUN_NOWAIT);
    let rc = uv::uv_loop_close(lp);
    if rc != 0 {
        eprintln!(
            "[sofuu] sofuu_loop_close_engine: uv_loop_close returned {rc} \
             (UV_EBUSY) — a handle was still active at teardown"
        );
    }
    if let Ok(mut map) = ENGINE_LOOPS.lock() {
        map.retain(|(c, _)| *c != ctx as usize);
    }
    if rc == 0 {
        Some(ClosedEngineLoop(lp))
    } else {
        // An unfinished request can still access libuv's loop allocation.
        // No subsequent operation on the thread should select this loop.
        CURRENT_LOOP.with(|current| {
            if current.get() == lp {
                current.set(ptr::null_mut());
            }
        });
        None
    }
}

/// Drain all remaining handles before closing the loop — prevents the GC
/// assertion by ensuring no I/O callbacks fire after JS_FreeContext().
///
/// # Safety
/// Must run on the loop thread; no uv work may be started afterwards on the
/// returned loop (the storage intentionally stays allocated — see module
/// docs: mod_process_cleanup still touches handles that reference it).
///
/// H1 multi-instance: the loop is shared by every engine in the process, so
/// a teardown only walks+closes it when the LAST engine releases its
/// reference. Destroying one of several live engines leaves the loop (and
/// the other engines' handles) intact.
#[no_mangle]
pub unsafe extern "C" fn sofuu_loop_close() {
    let lp = loop_ptr();
    if lp.is_null() || G_LOOP_REFS.load(Ordering::Relaxed) == 0 {
        return;
    }
    // Release one reference; bail unless this was the last holder.
    let prev = G_LOOP_REFS.fetch_sub(1, Ordering::Relaxed);
    if prev > 1 {
        return;
    }
    /* LC5: close curl/ai timers and checks bound to this loop first */
    crate::rt::http_client::close_loop_state(lp);
    crate::rt::ai::close_loop_state(lp);
    /* Walk all active handles and close them */
    uv::uv_walk(lp, Some(walk_close_cb), ptr::null_mut());

    /* Let the queued close callbacks fire — NOWAIT, never ONCE/DEFAULT.
     *
     * uv_close finalizes a handle on a later loop turn, so the loop has to
     * run once more after the walk. But the walk runs while a curl socket may
     * still be mid-transfer, and uv_run in ONCE/DEFAULT mode BLOCKS waiting
     * for I/O on it. That is the stall: on the Linux CI runners
     * sofuu-core --lib wedged forever in engine teardown inside an
     * http_client test, with the assertion output never even flushed.
     * UV_RUN_NOWAIT drains the close callbacks that are already queued and
     * returns immediately, so teardown cannot be held hostage by an in-flight
     * transfer. This is a product path: a host destroying a SofuuRuntime
     * while a request is in flight previously hung on shutdown. */
    uv::uv_run(lp, UV_RUN_NOWAIT);

    /* UV_EBUSY here means a handle is still registered, i.e. something was
     * never closed. Historically this return code was discarded (the retired
     * C loop.c did the same), which is how a leaked handle stayed invisible
     * until a later teardown wedged. Log it so a leak is diagnosable instead
     * of silent; the loop storage is intentionally left allocated either way
     * (see this function's docs). */
    let rc = uv::uv_loop_close(lp);
    if rc == 0 {
        G_LOOP_CLEAN_CLOSE.store(true, Ordering::Relaxed);
    } else {
        G_LOOP_CLEAN_CLOSE.store(false, Ordering::Relaxed);
        eprintln!(
            "[sofuu] sofuu_loop_close: uv_loop_close returned {rc} \
             (UV_EBUSY) — a handle was still active at teardown"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::timer::mod_timer_register;
    use sofuu_ffi::qjs::{self, CtxPtr};

    /// F-2 (AUDIT-2026-09-01-CLI): destroying ONE of several engines must
    /// close only ITS armed handles. Engine A arms a 50ms timer, then is
    /// torn down exactly like engine_destroy's handle phase
    /// (shutdown_engine → JS_FreeContext/JS_FreeRuntime); engine B's 200ms
    /// timer then runs on the shared loop. Before the per-ctx registry,
    /// A's timer stayed armed and fired into the freed context during B's
    /// run (UAF — deterministic under sanitizers, and locked here by the
    /// white-box registry asserts regardless).
    #[test]
    fn shutdown_engine_closes_only_that_ctx_armed_handles() {
        // The process-global uv loop is shared — serialize loop-driving
        // tests (see rt/mod.rs TEST_LOOP_LOCK).
        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            sofuu_loop_init();

            /* Engine A: fresh runtime/context + timer module + 50ms timer. */
            let rt_a = qjs::JS_NewRuntime();
            let ctx_a = qjs::JS_NewContext(rt_a);
            mod_timer_register(ctx_a);
            let src_a = c"globalThis.__a_fired = 0; \
setTimeout(function () { globalThis.__a_fired = 1; }, 50);";
            let r = qjs::JS_Eval(
                ctx_a,
                src_a.as_ptr(),
                src_a.to_bytes().len(),
                c"<f2-engine-a>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            assert!(!qjs::is_exception(r), "engine A script must not throw");
            qjs::sofuu_js_free_value(ctx_a, r);

            /* Engine B: same setup, 200ms timer. */
            let rt_b = qjs::JS_NewRuntime();
            let ctx_b = qjs::JS_NewContext(rt_b);
            let ctp = CtxPtr::new(ctx_b);
            mod_timer_register(ctx_b);
            let src_b = c"globalThis.__b_fired = 0; \
setTimeout(function () { globalThis.__b_fired = 1; }, 200);";
            let r = qjs::JS_Eval(
                ctx_b,
                src_b.as_ptr(),
                src_b.to_bytes().len(),
                c"<f2-engine-b>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            assert!(!qjs::is_exception(r), "engine B script must not throw");
            qjs::sofuu_js_free_value(ctx_b, r);

            /* Both timers are tracked against their own context. */
            assert_eq!(
                ARMED.lock().unwrap().len(),
                2,
                "A's + B's timers must be tracked"
            );

            /* Teardown A exactly like engine_destroy's handle phase. */
            sofuu_loop_shutdown_engine(ctx_a);
            {
                let armed = ARMED.lock().unwrap();
                assert_eq!(armed.len(), 1, "shutdown must drain only A's entry");
                assert_eq!(armed[0].ctx, ctx_b, "the surviving entry must be B's");
            }
            /* The shared loop must still be alive: B's timer survived. */
            assert!(
                uv::uv_loop_alive(loop_ptr()) != 0,
                "engine B's timer must survive engine A's teardown"
            );

            /* A's JS heap is gone. Before the fix, A's still-armed 50ms
             * timer fired into this freed context during B's run below. */
            qjs::JS_FreeContext(ctx_a);
            qjs::JS_FreeRuntime(rt_a);

            /* Drive the loop like engine B would: B's 200ms timer fires,
             * then the loop drains and run() returns. */
            sofuu_loop_run(ctx_b);

            let rd = qjs::JS_Eval(
                ctx_b,
                c"__b_fired".as_ptr(),
                c"__b_fired".to_bytes().len(),
                c"<f2-read>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            assert!(!qjs::is_exception(rd), "reading __b_fired must not throw");
            let mut b_i: i32 = 0;
            assert!(qjs::to_int32(ctp, rd, &mut b_i), "__b_fired must be an int");
            qjs::sofuu_js_free_value(ctx_b, rd);
            assert_eq!(b_i, 1, "engine B's timer must fire on the shared loop");
            assert!(
                ARMED.lock().unwrap().is_empty(),
                "B's timer must be untracked once closed"
            );

            /* M0/M1 discipline: loop teardown BEFORE context teardown. */
            sofuu_loop_close();
            qjs::JS_FreeContext(ctx_b);
            qjs::JS_FreeRuntime(rt_b);
        }
    }

    /// No-op timer callback: the test never lets the loop reach the deadline.
    unsafe extern "C" fn noop_timer_cb(_t: *mut uv::UvTimer) {}

    /// Teardown closes a live handle and leaves the loop empty.
    ///
    /// MS4.5: two contexts with dedicated loops must not pump each other's
    /// timers. Before the split, engine A's `sofuu_loop_run` drained the
    /// shared loop and fired B's 200 ms timer early; the handle registries
    /// were also walked cross-engine. Each run must now observe only its
    /// own loop, and closing A must leave B's loop alive.
    #[test]
    fn per_engine_loops_isolate_timers_and_teardown() {
        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            let rt_a = qjs::JS_NewRuntime();
            let ctx_a = qjs::JS_NewContext(rt_a);
            sofuu_loop_init_for(ctx_a);
            mod_timer_register(ctx_a);
            let src = c"globalThis.__fired = 0; \
setTimeout(function () { globalThis.__fired = 1; }, 30);";
            let r = qjs::JS_Eval(
                ctx_a,
                src.as_ptr(),
                src.to_bytes().len(),
                c"<ms4-loop-a>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            assert!(!qjs::is_exception(r));
            qjs::sofuu_js_free_value(ctx_a, r);

            let rt_b = qjs::JS_NewRuntime();
            let ctx_b = qjs::JS_NewContext(rt_b);
            sofuu_loop_init_for(ctx_b);
            mod_timer_register(ctx_b);
            let src = c"globalThis.__fired = 0; \
setTimeout(function () { globalThis.__fired = 1; }, 30);";
            let r = qjs::JS_Eval(
                ctx_b,
                src.as_ptr(),
                src.to_bytes().len(),
                c"<ms4-loop-b>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            assert!(!qjs::is_exception(r));
            qjs::sofuu_js_free_value(ctx_b, r);

            assert_ne!(
                engine_loop_for(ctx_a),
                engine_loop_for(ctx_b),
                "each engine must own a distinct loop"
            );

            /* A's run polls only A's loop. */
            sofuu_loop_run(ctx_a);
            let mut fired = 0;
            let v = qjs::JS_Eval(
                ctx_a,
                c"globalThis.__fired".as_ptr(),
                c"globalThis.__fired".to_bytes().len(),
                c"<ms4-loop-probe>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            qjs::JS_ToInt32(ctx_a, &mut fired, v);
            qjs::sofuu_js_free_value(ctx_a, v);
            assert_eq!(fired, 1, "the owning engine's timer must fire");

            /* B's loop has its own timer, still armed until B runs. */
            assert!(uv::uv_loop_alive(engine_loop_for(ctx_b)) != 0);
            sofuu_loop_run(ctx_b);
            let mut fired_b = 0;
            let v = qjs::JS_Eval(
                ctx_b,
                c"globalThis.__fired".as_ptr(),
                c"globalThis.__fired".to_bytes().len(),
                c"<ms4-loop-probe>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            qjs::JS_ToInt32(ctx_b, &mut fired_b, v);
            qjs::sofuu_js_free_value(ctx_b, v);
            assert_eq!(fired_b, 1, "the second engine's timer must fire on its run");

            let b_loop = engine_loop_for(ctx_b);
            let _ = sofuu_loop_close_engine(ctx_a);
            assert!(
                engine_loop_for(ctx_a).is_null(),
                "A's loop mapping must be dropped"
            );
            assert_eq!(
                engine_loop_for(ctx_b),
                b_loop,
                "closing A must leave B's loop mapped and untouched"
            );
            let _ = sofuu_loop_close_engine(ctx_b);
            qjs::JS_FreeContext(ctx_a);
            qjs::JS_FreeRuntime(rt_a);
            qjs::JS_FreeContext(ctx_b);
            qjs::JS_FreeRuntime(rt_b);
        }
    }

    /// Covers the HANDLE half of `sofuu_loop_close`: an armed uv_timer keeps
    /// the loop non-idle, the walk closes it, and the loop must come back
    /// empty. That invariant is worth pinning on its own.
    ///
    /// What this deliberately does NOT claim: it is not the regression test
    /// for the Linux CI hang. That hang is a pending REQUEST, not a handle —
    /// `uv_walk` visits handles only, so it cannot cancel a request, and
    /// `uv_run(UV_RUN_DEFAULT)` then waits for a completion that never comes.
    /// A timer is closed by the walk, so this test passes in 0.00s even with
    /// `UV_RUN_DEFAULT` restored (verified). Reproducing the real condition
    /// needs a request that stays pending forever; a FIFO `uv_fs_open` does
    /// that, but it also blocks a libuv threadpool thread and prevents the
    /// test process from exiting, so it is not usable as a gate. The
    /// UV_RUN_NOWAIT change is therefore justified by libuv's documented
    /// semantics — NOWAIT never blocks on I/O — not by a test that fails
    /// without it.
    #[test]
    fn loop_close_closes_a_live_handle_without_blocking() {
        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            sofuu_loop_init();
            /* This process may hold refs from tests that only needed a loop
             * for one call. The close under test must be the last holder. */
            test_loop_make_last_holder();

            /* Arm a genuinely live libuv handle: a 60s one-shot timer keeps
             * the loop non-idle for its whole duration, so a close that waits
             * for idleness would block for a minute. */
            /* A uv_timer_t must be heap-allocated at its real size — a bare
             * `*mut UvTimer` local is only 8 bytes and uv_timer_init writes
             * past it (that segfaulted the first draft of this test). */
            let timer = libc::malloc(uv::sofuu_uv_timer_size()) as *mut uv::UvTimer;
            assert!(!timer.is_null(), "timer allocation must succeed");
            uv::uv_timer_init(loop_ptr(), timer);
            uv::uv_timer_start(timer, Some(noop_timer_cb), 60_000, 0);
            assert!(
                uv::uv_loop_alive(loop_ptr()) != 0,
                "an armed timer must make the loop live, else this proves nothing"
            );

            /* Must return promptly and drain the handle. */
            sofuu_loop_close();

            assert_eq!(
                uv::uv_loop_alive(loop_ptr()),
                0,
                "teardown must leave no live handles behind"
            );

            /* Re-open the shared loop for the next test on this thread. */
            sofuu_loop_init();
            sofuu_loop_close();
        }
    }
}
