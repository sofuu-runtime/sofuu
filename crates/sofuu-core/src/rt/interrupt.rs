// rt/interrupt.rs — the engine runtime's ONE interrupt handler, and the
// regexp backtracking budget it enforces (AUDIT-2026-10-31 P1-14).
//
// Two things need to interrupt a running program on the engine context:
//
//   * sofuu.host.armDeadline(ms) — a wall clock on the whole call. The state
//     machine is rt/deadline.rs; this module only calls its poll.
//   * regexp backtracking. /(a+)+$/.test('a'.repeat(28)+'b') took 22.4 s with
//     the thread blocked: QuickJS's libregexp has no budget of its own. The
//     vendored engine already polls the interrupt handler from the
//     backtracking loop (deps/quickjs/libregexp.c, S2/C-02), but nothing ever
//     installed a handler outside the sandbox, so the poll was a no-op.
//
// QuickJS has a single interrupt slot per runtime, so this module owns it for
// the engine context (installed once, at boot) and dispatches in order:
// deadline arms first, then the regexp window.
//
// The regexp window is a per-runtime wall clock armed by C `libregexp` entry
// hooks around `lre_exec` (JS_SetRegexHooks), so direct native entries and
// nested exec/DCS paths are covered without JS prototype wrappers. Every
// runtime keeps its own RegexState in the JSRuntime opaque; concurrent
// runtimes cannot overwrite each other's deadline.
//
// Budget: SOFUU_REGEX_BUDGET_MS, default 1000 ms per call, 0 disables the
// guard (no window opened). On expiry the poll returns 1 and QuickJS raises
// its UNCATCHABLE InternalError("interrupted"); the host rewrites that
// message into E_REGEX_BUDGET in report_uncaught, because a catastrophic
// match must be loud rather than a spinner. The guard is one-shot per call:
// firing clears the window so the next regexp is judged on its own work.
//
// The budget is a product-level policy (a legitimate 200 MB scan can take
// longer than a second), which is why it is generous, overridable and
// disableable rather than tied to the sandbox's per-run meter.

use std::ffi::c_int;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

use sofuu_ffi::qjs::{self, JSContext, JSRuntime};

use crate::rt::{deadline, runtime_state};

// `c_char` is still used by the test helper below; keep the import only in
// that cfg(test) module.

/// Default per-call regexp budget: 1 s. The measured catastrophic cases are
/// 1.4 s (n=24), 5.6 s (n=26) and 22.4 s (n=28); a legitimate match over a
/// large document still fits comfortably, and SOFUU_REGEX_BUDGET_MS moves it.
const DEFAULT_BUDGET_MS: u64 = 1_000;
/// The bytecode poll interval. QuickJS's own default
/// (JS_INTERRUPT_COUNTER_INIT) is the same 10 000, so installing the handler
/// adds no extra polling.
const POLL_BATCH: c_int = 10_000;

/// Per-JSRuntime regexp guard state (M0.4). Stored inside `RuntimeState`,
/// which lives in QuickJS's runtime opaque slot; no process-global budget or
/// deadline can be overwritten by another concurrent runtime.
pub struct RegexState {
    /// Per-call budget in microseconds; 0 = guard disabled.
    budget_us: AtomicU64,
    /// Absolute end (us since the epoch) of the regexp call in flight; 0 = none.
    window_end_us: AtomicU64,
    /// Native regexp nesting depth (outer exec -> nested exec/DCS).
    depth: AtomicI32,
    /// Set when the window fired, so the host can name the abort E_REGEX_BUDGET.
    fired_us: AtomicU64,
    /// The budget that fired (ms).
    fired_ms: AtomicU64,
}

impl Default for RegexState {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexState {
    pub const fn new() -> Self {
        Self {
            budget_us: AtomicU64::new(0),
            window_end_us: AtomicU64::new(0),
            depth: AtomicI32::new(0),
            fired_us: AtomicU64::new(0),
            fired_ms: AtomicU64::new(0),
        }
    }

    /// Configure the per-call budget from milliseconds (0 disables the guard).
    pub(crate) fn set_budget_ms(&self, ms: u64) {
        self.budget_us
            .store(ms.saturating_mul(1_000), Ordering::SeqCst);
    }

    /// Open the budget window on the outermost native regexp entry.
    pub(crate) fn enter(&self) {
        let budget = self.budget_us.load(Ordering::Relaxed);
        if budget == 0 {
            return;
        }
        let depth = self.depth.load(Ordering::SeqCst);
        if depth == 0 {
            self.fired_us.store(0, Ordering::SeqCst);
            self.window_end_us.store(
                deadline::now_us().saturating_add(budget),
                Ordering::SeqCst,
            );
        }
        self.depth.store(depth.saturating_add(1), Ordering::SeqCst);
    }

    /// Close the budget window when the outermost native regexp returns.
    pub(crate) fn leave(&self) {
        let depth = self.depth.load(Ordering::SeqCst);
        if depth <= 1 {
            self.depth.store(0, Ordering::SeqCst);
            self.window_end_us.store(0, Ordering::SeqCst);
        } else {
            self.depth.store(depth - 1, Ordering::SeqCst);
        }
    }

    /// Has the regexp call in flight overrun its budget? Records the firing
    /// and clears the window (one-shot) so the next call starts clean —
    /// nothing can run a JS finally after an uncatchable interrupt.
    pub(crate) fn expired(&self) -> bool {
        let end = self.window_end_us.load(Ordering::Relaxed);
        if end == 0 {
            return false;
        }
        let now = deadline::now_us();
        if now < end {
            return false;
        }
        self.fired_us.store(now, Ordering::SeqCst);
        self.fired_ms
            .store(self.budget_us.load(Ordering::Relaxed) / 1000, Ordering::SeqCst);
        self.window_end_us.store(0, Ordering::SeqCst);
        self.depth.store(0, Ordering::SeqCst);
        true
    }

    /// Format E_REGEX_BUDGET when THIS guard fired for an interrupt.
    pub(crate) fn classify(&self, msg: &str) -> Option<String> {
        if self.fired_us.load(Ordering::Relaxed) == 0
            || !msg.to_ascii_lowercase().contains("interrupted")
        {
            return None;
        }
        Some(format!(
            "E_REGEX_BUDGET: regexp abandoned — backtracking exceeded the {} ms per-call budget. \
             The pattern is catastrophic on this input (nested quantifiers such as /(a+)+$/ \
             backtrack exponentially). A regexp cannot be cancelled, so the call was aborted; \
             raise or disable the budget with SOFUU_REGEX_BUDGET_MS (0 disables it)",
            self.fired_ms.load(Ordering::Relaxed)
        ))
    }
}

/// The QuickJS poll hook for the engine runtime: 1 aborts the running script
/// with the uncatchable 'InternalError: interrupted'.
unsafe extern "C" fn engine_interrupt_cb(
    rt: *mut JSRuntime,
    _opaque: *mut std::ffi::c_void,
) -> c_int {
    /* CLI-062: the REPL's SIGINT handler only parks a flag in sofuu-ffi
     * (async-signal-safe); this poll is the one place it can abort the
     * script. Checked first so a user Ctrl-C is never reported as E_TIMEOUT. */
    if sofuu_ffi::poll_user_interrupt() {
        return 1;
    }
    let Some(state) = (unsafe { runtime_state::for_runtime(rt) }) else {
        return 0;
    };
    if state.deadline.poll_expired() != 0 {
        return 1;
    }
    if state.regex.expired() {
        return 1;
    }
    0
}

/// C `libregexp` entry hook: arm the per-runtime regexp window at `lre_exec`,
/// not only around JS prototype wrappers.
unsafe extern "C" fn regex_enter_hook(rt: *mut JSRuntime) {
    if let Some(state) = unsafe { runtime_state::for_runtime(rt) } {
        state.regex.enter();
    }
}

/// C `libregexp` exit hook: close the per-runtime regexp window.
unsafe extern "C" fn regex_leave_hook(rt: *mut JSRuntime) {
    if let Some(state) = unsafe { runtime_state::for_runtime(rt) } {
        state.regex.leave();
    }
}

/// Rewrite a top-level error message when the regexp budget aborted the call.
///
/// Same contract as deadline::classify_interrupted: only a message carrying
/// "interrupted" while THIS context's guard actually fired is rewritten, so
/// an unrelated InternalError is left alone.
/// # Safety
/// `ctx` must be null or a live `JSContext` on this thread.
pub unsafe fn classify_interrupted(ctx: *mut JSContext, msg: &str) -> Option<String> {
    let state = unsafe { runtime_state::for_ctx(ctx) }?;
    state.regex.classify(msg)
}

/// The configured budget in ms: SOFUU_REGEX_BUDGET_MS, else the default. A
/// value that does not parse keeps the default — a typo must not silently
/// disable a security guard.
fn budget_ms_from_env() -> u64 {
    match std::env::var("SOFUU_REGEX_BUDGET_MS") {
        Ok(v) => {
            let t = v.trim();
            if t.is_empty() {
                return DEFAULT_BUDGET_MS;
            }
            t.parse::<u64>().unwrap_or(DEFAULT_BUDGET_MS)
        }
        Err(_) => DEFAULT_BUDGET_MS,
    }
}

/// Install the interrupt handler and C regexp entry hooks on this runtime.
/// Idempotent; safe to call from both engine boot and armDeadline.
///
/// # Safety
/// CONTEXT must be a live engine context on this thread.
pub unsafe fn ensure_installed(ctx: *mut JSContext) {
    if ctx.is_null() {
        return;
    }
    let rt = unsafe { qjs::JS_GetRuntime(ctx) };
    if rt.is_null() {
        return;
    }
    let Some(state) = (unsafe { runtime_state::ensure_runtime(rt) }) else {
        return;
    };
    /* The handler slot, hooks, and poll batch are per-JSRuntime and
     * idempotent, so they are re-asserted on EVERY call. A process-global
     * "installed" flag used to skip every runtime created after the first —
     * harmless for the single-runtime CLI, fatal for concurrent embedders. */
    unsafe { qjs::JS_SetInterruptHandler(rt, Some(engine_interrupt_cb), std::ptr::null_mut()) };
    unsafe { qjs::JS_SetRegexHooks(rt, Some(regex_enter_hook), Some(regex_leave_hook)) };
    unsafe { qjs::JS_SetInterruptCounter(ctx, POLL_BATCH) };

    /* SOFUU_REGEX_BUDGET_MS=0: deadline arms still work, and the hooks are
     * no-ops because no regexp window is ever opened. */
    state.regex.set_budget_ms(budget_ms_from_env());
}

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ffi::qjs::CtxPtr;
    use std::ffi::{CStr, CString};
    use std::time::Instant;

    /// A bare runtime + context with the per-runtime guard armed at a small
    /// budget and the C regexp entry hooks installed.
    unsafe fn guarded_engine(ms: u64) -> (*mut JSRuntime, *mut JSContext) {
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        unsafe { ensure_installed(ctx) };
        let state = unsafe { runtime_state::for_ctx(ctx) }.expect("state attached");
        state.regex.set_budget_ms(ms);
        (rt, ctx)
    }

    unsafe fn eval(ctx: *mut JSContext, src: &str) -> (bool, String) {
        let code = CString::new(src).unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                code.as_ptr(),
                code.to_bytes().len(),
                c"<regex-test>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            let exc = unsafe { qjs::JS_GetException(ctx) };
            let s = unsafe { qjs::JS_ToString(ctx, exc) };
            let p = unsafe { qjs::sofuu_js_to_cstring(ctx, s) };
            let msg = if p.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            };
            unsafe {
                qjs::sofuu_js_free_cstring(ctx, p);
                qjs::sofuu_js_free_value(ctx, s);
                qjs::sofuu_js_free_value(ctx, exc);
                qjs::sofuu_js_free_value(ctx, r);
            }
            return (false, msg);
        }
        let s = unsafe { qjs::JS_ToString(ctx, r) };
        let p = unsafe { qjs::sofuu_js_to_cstring(ctx, s) };
        let out = if p.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        };
        unsafe {
            qjs::sofuu_js_free_cstring(ctx, p);
            qjs::sofuu_js_free_value(ctx, s);
            qjs::sofuu_js_free_value(ctx, r);
        }
        (true, out)
    }

    /// P1-14: the measured 22.4 s case (n=28) must abort near the budget
    /// instead of pinning the thread. n=30 is the same shape, bigger.
    #[test]
    fn catastrophic_backtracking_is_bounded() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context; torn down below.
        let (rt, ctx) = unsafe { guarded_engine(50) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        let start = Instant::now();
        let (ok, out) = unsafe { eval(ctx, r#"/(a+)+$/.test("a".repeat(30) + "b")"#) };
        let took = start.elapsed();
        assert!(!ok, "a catastrophic pattern must not complete: {out}");
        assert!(
            out.to_lowercase().contains("interrupted"),
            "the engine's interrupt is what must stop it, got: {out}"
        );
        assert!(
            took < std::time::Duration::from_millis(2000),
            "bounded match took {took:?} with a 50 ms budget"
        );
        /* The host can name the abort: the classification only fires for a
         * message carrying "interrupted" after THIS guard fired. */
        let named = unsafe { classify_interrupted(ctx, &out) }.expect("the abort must be classified");
        assert!(named.starts_with("E_REGEX_BUDGET"), "{named}");
        assert!(named.contains("50 ms"), "{named}");

        // SAFETY: teardown in M0 order.
        unsafe { qjs::JS_FreeContext(ctx) };
        let state = unsafe { runtime_state::take(rt) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        drop(state);
    }

    /// The guard must not touch ordinary matching, and must not stay fired:
    /// a benign pattern after an abort still works.
    #[test]
    fn benign_regexps_are_unaffected() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context; torn down below.
        let (rt, ctx) = unsafe { guarded_engine(200) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        let (ok, out) = unsafe { eval(ctx, r#"/a+/.test("xaay")"#) };
        assert!(ok, "a benign pattern must run: {out}");
        assert_eq!(out, "true");
        // String methods that take a RegExp go through the same window.
        let (ok2, out2) = unsafe { eval(ctx, r#""x a.y z".split(/[ .]/).length"#) };
        assert!(ok2, "split(RegExp) must run: {out2}");
        assert_eq!(out2, "4");
        let (ok3, out3) = unsafe { eval(ctx, r##""a1b2".replace(/\d/g, "#")"##) };
        assert!(ok3, "replace(RegExp) must run: {out3}");
        assert_eq!(out3, "a#b#");
        // A non-RegExp argument must not even open a window.
        let (ok4, out4) = unsafe { eval(ctx, r#""a.b".split(".").length"#) };
        assert!(ok4, "split(string) must run: {out4}");
        assert_eq!(out4, "2");
        // Abort, then a benign match: the one-shot reset must leave it usable.
        let (aborted, _) = unsafe { eval(ctx, r#"/(a+)+$/.test("a".repeat(30) + "b")"#) };
        assert!(!aborted, "the catastrophic pattern must abort");
        let (ok5, out5) = unsafe { eval(ctx, r#"/b/.test("abc")"#) };
        assert!(ok5, "a regexp after an abort must still run: {out5}");
        assert_eq!(out5, "true");

        // SAFETY: teardown in M0 order.
        unsafe { qjs::JS_FreeContext(ctx) };
        let state = unsafe { runtime_state::take(rt) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        drop(state);
    }

    /// M0.4: concurrent runtimes have independent budgets and one runtime's
    /// abort/state never aborts or classifies another's regexp run.
    #[test]
    fn concurrent_runtimes_keep_independent_regex_budgets() {
        let _loop_guard = crate::rt::test_loop_lock();
        let a = std::thread::spawn(|| {
            let (rt, ctx) = unsafe { guarded_engine(40) };
            let _ctp = unsafe { CtxPtr::new(ctx) };
            let start = Instant::now();
            let (ok, msg) = unsafe { eval(ctx, r#"/(a+)+$/.test("a".repeat(30) + "b")"#) };
            assert!(!ok && msg.to_lowercase().contains("interrupted"), "{msg}");
            let named = unsafe { classify_interrupted(ctx, &msg) }.expect("runtime A fired");
            assert!(named.contains("E_REGEX_BUDGET"), "{named}");
            let elapsed = start.elapsed();
            let (ok2, out2) = unsafe { eval(ctx, r#"/b/.test("abc")"#) };
            assert!(ok2 && out2 == "true", "runtime A recovers: {out2}");
            unsafe { qjs::JS_FreeContext(ctx) };
            let state = unsafe { runtime_state::take(rt) };
            unsafe { qjs::JS_FreeRuntime(rt) };
            drop(state);
            elapsed
        });
        let b = std::thread::spawn(|| {
            let (rt, ctx) = unsafe { guarded_engine(500) };
            let _ctp = unsafe { CtxPtr::new(ctx) };
            // Sleep past A's 40 ms budget while running benign work; B must
            // stay unclassified even though A fired in the same process.
            let (ok, out) = unsafe { eval(ctx, r#"let s=0; for (let i=0;i<2e6;i++) s+=i; /x/.test("axb")"#) };
            assert!(ok && out == "true", "runtime B: {out}");
            assert!(unsafe { classify_interrupted(ctx, "InternalError: interrupted") }.is_none(),
                "B must not inherit A's fired marker");
            unsafe { qjs::JS_FreeContext(ctx) };
            let state = unsafe { runtime_state::take(rt) };
            unsafe { qjs::JS_FreeRuntime(rt) };
            drop(state);
        });
        let elapsed = a.join().expect("runtime A thread");
        b.join().expect("runtime B thread");
        assert!(elapsed < std::time::Duration::from_millis(2000), "{elapsed:?}");
    }
}
