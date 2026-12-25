// rt/deadline.rs — a JS-callable interrupt deadline for synchronous code.
//
//   sofuu.host.armDeadline(ms)   absolute deadline = now + ms, per-runtime
//   sofuu.host.disarmDeadline()  drop this arm; the last one clears it
//
// Why: a plugin/program evaluated by 'sofuu run' / chat / serve / eval runs on
// the engine context, where nothing armed a QuickJS interrupt handler — a
// pure-CPU plugin could never be stopped. sandbox.rs has its own meter, but
// only for sandbox runs (private JSRuntime); this module arms the ENGINE
// context, which is the one every user program shares.
//
// Contract:
//   * The deadline book lives in the per-JSRuntime `RuntimeState` (M0.4), read
//     by the interrupt handler on every poll — no allocation and no lock on
//     the handler's read path.
//   * Nested arms keep the EARLIEST deadline of all active arms plus a count.
//     disarmDeadline() drops the newest arm and only at zero clears the
//     deadline, so one call's disarm can never cancel another call's earlier
//     one.
//   * When the deadline fires the poll returns 1 (QuickJS raises the
//     uncatchable InternalError 'interrupted') and the deadline STAYS armed:
//     a caller that swallows the error cannot make progress.
//   * AUDIT-2026-10-31 P1-14: the runtime has ONE interrupt slot and the
//     regexp guard needs it too, so the slot is owned by rt/interrupt.rs,
//     installed once at boot; arm/disarm only publish state here and
//     poll_expired() is what that handler calls.

use std::ffi::c_int;
use std::sync::Mutex;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};

use crate::rt::runtime_state;

/// Nested arms tracked explicitly; deeper nesting folds into the nearest.
const MAX_ARMS: usize = 16;
/// The 'no deadline' sentinel: no arm is 0 us since the epoch.
const DISARMED: u64 = 0;
/// A day is longer than any plausible synchronous plugin call.
const MAX_ARM_MS: f64 = 86_400_000.0;

struct Book {
    deadlines: [u64; MAX_ARMS],
    /// The budget (ms) each arm asked for — reported back as "after <ms> ms".
    budget_ms: [u64; MAX_ARMS],
    n: usize,
}

const EMPTY_BOOK: Book = Book {
    deadlines: [0; MAX_ARMS],
    budget_ms: [0; MAX_ARMS],
    n: 0,
};

/// Per-JSRuntime deadline state. Kept lock-free for the handler's read path
/// (`earliest_us` / `fired_us` atomics); `book` is only touched by arm/disarm.
pub struct DeadlineState {
    /// Earliest active deadline in us since the Unix epoch; DISARMED = none.
    /// Written under the book lock by arm/disarm only; read (relaxed) by poll.
    earliest_us: AtomicU64,
    /// Number of active arms (a count only — the handler slot is permanent).
    arms: AtomicI32,
    book: Mutex<Book>,
    /// Budget (ms) of the arm that owns `earliest_us`, published by publish().
    earliest_ms: AtomicU64,
    /// Epoch-us of the last time the handler actually aborted (0 = never).
    /// QuickJS turns the abort into an UNCATCHEABLE InternalError, so this is
    /// the only record that the error a host is holding came from OUR deadline.
    fired_us: AtomicU64,
    /// The budget (ms) of the arm that fired — copied from earliest_ms.
    fired_ms: AtomicU64,
}

impl Default for DeadlineState {
    fn default() -> Self {
        Self::new()
    }
}

impl DeadlineState {
    pub const fn new() -> Self {
        Self {
            earliest_us: AtomicU64::new(DISARMED),
            arms: AtomicI32::new(0),
            book: Mutex::new(EMPTY_BOOK),
            earliest_ms: AtomicU64::new(0),
            fired_us: AtomicU64::new(0),
            fired_ms: AtomicU64::new(0),
        }
    }

    /// Recompute and publish the earliest active deadline. Caller holds `book`.
    fn publish(&self, book: &Book) {
        let mut min = DISARMED;
        let mut ms = 0;
        let mut i = 0;
        while i < book.n {
            let d = book.deadlines[i];
            if d != DISARMED && (min == DISARMED || d < min) {
                min = d;
                ms = book.budget_ms[i];
            }
            i += 1;
        }
        self.earliest_us.store(min, Ordering::SeqCst);
        self.earliest_ms.store(ms, Ordering::SeqCst);
    }

    /// The deadline half of the engine's interrupt poll (see rt/interrupt.rs,
    /// which owns the QuickJS handler slot). 1 aborts the running script with
    /// the uncatchable 'InternalError: interrupted'.
    pub(crate) fn poll_expired(&self) -> c_int {
        let deadline = self.earliest_us.load(Ordering::Relaxed);
        if deadline == DISARMED {
            return 0;
        }
        let now = now_us();
        if now >= deadline {
            /* Record the firing BEFORE returning: the exception QuickJS raises
             * is uncatchable, so nothing else can tell the host this was a
             * deadline. */
            self.fired_us.store(now, Ordering::SeqCst);
            self.fired_ms
                .store(self.earliest_ms.load(Ordering::Relaxed), Ordering::SeqCst);
            /* One-shot: disarm before returning. Left in place, the expired
             * deadline would keep matching on every later poll, so every
             * subsequent evaluation in this runtime died with "interrupted".
             * fired_us keeps the classification. */
            self.earliest_us.store(DISARMED, Ordering::SeqCst);
            return 1;
        }
        0
    }

    /// Rewrite a top-level error message when OUR deadline aborted the call.
    fn classify(&self, msg: &str) -> Option<String> {
        if self.fired_us.load(Ordering::Relaxed) == 0
            || !msg.to_ascii_lowercase().contains("interrupted")
        {
            return None;
        }
        Some(format!(
            "E_TIMEOUT: plugin deadline exceeded — the call was interrupted after {} ms \
             (a synchronous call cannot be cancelled; it was aborted)",
            self.fired_ms.load(Ordering::Relaxed)
        ))
    }

    /// Arm a wall-clock deadline; same book-keeping as arm_ms_for_ctx.
    pub(crate) fn arm(&self, ms: u64) -> u64 {
        let budget = ms.min(MAX_ARM_MS as u64).max(1);
        let deadline = now_us().saturating_add(budget.saturating_mul(1000));

        let mut book = self.book.lock().unwrap_or_else(|e| e.into_inner());
        /* A fired arm can never be disarmed: QuickJS marks the interrupt error
         * UNCATCHEABLE (deps/quickjs/quickjs.c __js_poll_interrupts), so no
         * try/finally runs after it. Recovery for the NEXT turn is therefore
         * the host's job — a new arm supersedes a stale fired one instead of
         * inheriting its expired minimum forever (a bricked chat/serve). */
        {
            let d = self.earliest_us.load(Ordering::Relaxed);
            if d != DISARMED && now_us() >= d {
                book.n = 0;
                self.arms.store(0, Ordering::SeqCst);
                self.fired_us.store(0, Ordering::SeqCst);
            }
        }
        if book.n < MAX_ARMS {
            let n = book.n;
            book.deadlines[n] = deadline;
            book.budget_ms[n] = budget;
            book.n = n + 1;
        } else {
            /* Full: keep the earliest by overwriting the loosest arm, so a
             * deep nest cannot drop the deadline that matters most. */
            let mut loosest = 0;
            let mut i = 1;
            while i < MAX_ARMS {
                if book.deadlines[i] > book.deadlines[loosest] {
                    loosest = i;
                }
                i += 1;
            }
            if deadline < book.deadlines[loosest] {
                book.deadlines[loosest] = deadline;
                book.budget_ms[loosest] = budget;
            }
        }
        self.arms.fetch_add(1, Ordering::SeqCst);
        self.publish(&book);
        budget
    }

    /// Drop the newest arm (the Rust twin of JS disarmDeadline). At zero arms
    /// the published deadline is cleared and the fired marker resets.
    pub(crate) fn disarm(&self) {
        let mut book = self.book.lock().unwrap_or_else(|e| e.into_inner());
        if book.n > 0 {
            let n = book.n - 1;
            book.n = n;
            book.deadlines[n] = DISARMED;
            book.budget_ms[n] = 0;
        }
        self.publish(&book);
        if self.arms.fetch_sub(1, Ordering::SeqCst) <= 1 {
            /* Last arm gone: nothing may interrupt this runtime any more. The
             * handler itself stays installed (rt/interrupt.rs owns the slot
             * for the regexp guard); with no deadline published it answers 0. */
            self.fired_us.store(0, Ordering::SeqCst);
        }
    }

    /// Milliseconds left before the earliest active QuickJS deadline.
    /// None when no deadline is armed; Some(1) once it has expired.
    /// Used by async transports (fetch/curl) to clamp connect/TTFB/idle
    /// timeouts to the same wall-clock budget the JS interrupt enforces.
    pub(crate) fn remaining_ms(&self) -> Option<u64> {
        let d = self.earliest_us.load(Ordering::Relaxed);
        if d == DISARMED {
            return None;
        }
        let now = now_us();
        if now >= d {
            return Some(1);
        }
        Some(((d - now).saturating_add(999) / 1000).max(1))
    }

    /// Budget (ms) of the arm that actually aborted a script, if any. Only
    /// meaningful until the last arm is dropped (disarming resets it).
    pub(crate) fn fired_ms(&self) -> Option<u64> {
        if self.fired_us.load(Ordering::Relaxed) == 0 {
            None
        } else {
            Some(self.fired_ms.load(Ordering::Relaxed))
        }
    }
}

pub(crate) fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0)
}

/// Rewrite a top-level error message when THIS context's deadline aborted it.
///
/// QuickJS raises the interrupt as an InternalError marked UNCATCHEABLE
/// (deps/quickjs/quickjs.c __js_poll_interrupts -> JS_SetUncatchableError), so
/// no JS — not even a finally — can turn it into E_TIMEOUT. The host does it
/// here instead, and ONLY for a message carrying "interrupted" while the
/// handler has actually fired: unrelated InternalErrors are left alone.
/// # Safety
/// `ctx` must be null or a live `JSContext` on this thread.
pub unsafe fn classify_interrupted(ctx: *mut JSContext, msg: &str) -> Option<String> {
    let state = unsafe { runtime_state::for_ctx(ctx) }?;
    state.deadline.classify(msg)
}

/// Remaining milliseconds on this context's earliest active deadline, if any.
/// # Safety
/// ctx must be null or a live JSContext on this thread.
pub unsafe fn remaining_ms_for_ctx(ctx: *mut JSContext) -> Option<u64> {
    let state = unsafe { runtime_state::for_ctx(ctx) }?;
    state.deadline.remaining_ms()
}

/// Arm a wall-clock deadline from Rust on this context's runtime. The C ABI's
/// strict `maxWallMs` budget uses this to bound one funnel call; the interrupt
/// handler itself is installed once at engine boot.
///
/// Returns the budget actually armed (clamped to `MAX_ARM_MS`).
/// # Safety
/// `ctx` must be null or a live `JSContext` on this thread.
pub unsafe fn arm_ms_for_ctx(ctx: *mut JSContext, ms: u64) -> u64 {
    let budget = ms.min(MAX_ARM_MS as u64).max(1);
    match unsafe { runtime_state::ensure_ctx(ctx) } {
        Some(state) => state.deadline.arm(budget),
        None => budget,
    }
}

/// Drop the newest arm on this context's runtime.
/// # Safety
/// `ctx` must be null or a live `JSContext` on this thread.
pub unsafe fn disarm_for_ctx(ctx: *mut JSContext) {
    if let Some(state) = unsafe { runtime_state::for_ctx(ctx) } {
        state.deadline.disarm();
    }
}

/// Budget (ms) of the arm that actually aborted a script on this runtime.
/// # Safety
/// `ctx` must be null or a live `JSContext` on this thread.
pub unsafe fn fired_ms_for_ctx(ctx: *mut JSContext) -> Option<u64> {
    let state = unsafe { runtime_state::for_ctx(ctx) }?;
    state.deadline.fired_ms()
}

/// Poll this context's deadline (used by the Kaze host deadline callback).
/// # Safety
/// `ctx` must be null or a live `JSContext` on this thread.
pub(crate) unsafe fn poll_expired_for_ctx(ctx: *mut JSContext) -> c_int {
    match unsafe { runtime_state::for_ctx(ctx) } {
        Some(state) => state.deadline.poll_expired(),
        None => 0,
    }
}

/// armDeadline(ms) -> undefined. Throws a TypeError for a non-positive ms.
unsafe extern "C" fn js_arm_deadline(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let mut ms: f64 = 0.0;
    if argc < 1 || unsafe { qjs::JS_ToFloat64(ctx, &mut ms, *argv) } != 0 || ms.is_nan() || ms <= 0.0 {
        return unsafe {
            qjs::JS_ThrowTypeError(ctx, c"armDeadline(ms): a positive number is required".as_ptr())
        };
    }
    unsafe { arm_ms_for_ctx(ctx, ms.min(MAX_ARM_MS) as u64) };
    /* P1-14: the handler slot belongs to rt/interrupt.rs and is installed
     * once at boot, so arming only publishes the deadline. (It is installed
     * as a safety net too: a host that armed a deadline before builtins
     * finished still gets its hook.) */
    unsafe { crate::rt::interrupt::ensure_installed(ctx) };
    unsafe { qjs::sofuu_js_undefined() }
}

/// disarmDeadline() -> undefined. Drops the newest arm; at zero it clears the
/// published deadline (the handler slot stays with rt/interrupt.rs).
unsafe extern "C" fn js_disarm_deadline(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    unsafe { disarm_for_ctx(ctx) };
    unsafe { qjs::sofuu_js_undefined() }
}

/// Register sofuu.host.armDeadline / sofuu.host.disarmDeadline, creating the
/// sofuu.host namespace when it does not exist yet.
///
/// # Safety
/// ctx must be the live engine context (called once at boot).
pub unsafe fn mod_deadline_register(ctx: *mut JSContext) {
    let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
    let mut sofuu_obj = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr()) };
    if unsafe { qjs::is_undefined(sofuu_obj) } {
        sofuu_obj = unsafe { qjs::sofuu_js_new_object(ctx) };
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                global,
                c"sofuu".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, sofuu_obj),
            )
        };
    }

    let mut host = unsafe { qjs::sofuu_js_get_property_str(ctx, sofuu_obj, c"host".as_ptr()) };
    if !unsafe { qjs::is_object(host) } {
        unsafe { qjs::sofuu_js_free_value(ctx, host) };
        host = unsafe { qjs::sofuu_js_new_object(ctx) };
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                sofuu_obj,
                c"host".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, host),
            )
        };
    }

    let arm = unsafe { qjs::sofuu_js_new_cfunction(ctx, js_arm_deadline, c"armDeadline".as_ptr(), 1) };
    unsafe { qjs::sofuu_js_set_property_str(ctx, host, c"armDeadline".as_ptr(), arm) };
    let dis = unsafe { qjs::sofuu_js_new_cfunction(ctx, js_disarm_deadline, c"disarmDeadline".as_ptr(), 0) };
    unsafe { qjs::sofuu_js_set_property_str(ctx, host, c"disarmDeadline".as_ptr(), dis) };

    unsafe { qjs::sofuu_js_free_value(ctx, host) };
    unsafe { qjs::sofuu_js_free_value(ctx, sofuu_obj) };
    unsafe { qjs::sofuu_js_free_value(ctx, global) };
}
