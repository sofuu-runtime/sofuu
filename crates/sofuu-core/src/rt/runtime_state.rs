//! Per-`JSRuntime` / per-`JSContext` runtime state (M0.3 + M0.4).
//!
//! QuickJS exposes one opaque `void *` on each `JSRuntime` and one on each
//! `JSContext`. The engine has several pieces of process-independent state
//! that used to live in Rust statics and therefore leaked between concurrent
//! runtimes:
//!
//!   * `interrupt::RegexState` — the per-runtime regexp backtracking budget
//!     and window/deadline bookkeeping (M0.4).
//!   * `deadline::DeadlineState` — the `armDeadline` wall-clock arms (also
//!     per-runtime; a C-ABI strict budget on runtime A must not abort B).
//!   * `scouter::ScouterState` — context-health scores and recent threats
//!     (M0.3), kept per `JSContext` inside the runtime's map.
//!
//! The runtime opaque is owned by this module from the moment
//! `ensure_runtime`/`ensure_ctx` allocates it until `take` removes it during
//! engine teardown. `take` returns the `Box` so the caller can drop it after
//! QuickJS has finished with the runtime (or immediately before freeing it).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use sofuu_ffi::qjs::{self, JSContext, JSRuntime};

use crate::rt::boundary::ExecContext;
use crate::rt::deadline::DeadlineState;
use crate::rt::interrupt::RegexState;
use crate::rt::scouter::ScouterState;

pub struct RuntimeState {
    pub regex: RegexState,
    pub deadline: DeadlineState,
    exec_ctx: Mutex<ExecContext>,
    scouter: Mutex<HashMap<usize, Box<ScouterState>>>,
}

impl RuntimeState {
    fn new() -> Self {
        Self {
            regex: RegexState::new(),
            deadline: DeadlineState::new(),
            exec_ctx: Mutex::new(ExecContext::default()),
            scouter: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn exec_context(&self) -> ExecContext {
        self.exec_ctx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn set_exec_context(&self, next: ExecContext) {
        *self.exec_ctx.lock().unwrap_or_else(|e| e.into_inner()) = next;
    }

    /// Return (creating on first use) this context's scouter state. The boxed
    /// state is never removed while the runtime is alive, so the returned
    /// reference stays valid until `take` drops the runtime state.
    pub(crate) fn scouter_for_ctx(&self, ctx: *mut JSContext) -> &ScouterState {
        let mut map = self.scouter.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map
            .entry(ctx as usize)
            .or_insert_with(|| Box::new(ScouterState::new()));
        // SAFETY: the Box allocation is stable across HashMap rehashes and is
        // only dropped by RuntimeState::drop during runtime teardown.
        unsafe { &*(entry.as_ref() as *const ScouterState) }
    }

    pub(crate) fn scouter_opt(&self, ctx: *mut JSContext) -> Option<&ScouterState> {
        let map = self.scouter.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&(ctx as usize)).map(|entry| {
            // SAFETY: see scouter_for_ctx — value is boxed and lives with the
            // runtime state; the guard is dropped before the caller uses it.
            unsafe { &*(entry.as_ref() as *const ScouterState) }
        })
    }
}

/// The runtime's attached state, if any. Null runtimes / unattached runtimes
/// return `None` (standalone QuickJS tests and the RLM sandbox do not install
/// engine state).
///
/// # Safety
/// `rt` must be null or a live `JSRuntime` on this thread.
pub(crate) unsafe fn for_runtime(rt: *mut JSRuntime) -> Option<&'static RuntimeState> {
    if rt.is_null() {
        return None;
    }
    let p = unsafe { qjs::JS_GetRuntimeOpaque(rt) } as *const RuntimeState;
    if p.is_null() {
        None
    } else {
        // SAFETY: opaque is owned by this module and lives until take().
        Some(unsafe { &*p })
    }
}

/// Attach state to `rt` if it does not have any yet.
///
/// # Safety
/// `rt` must be null or a live `JSRuntime` on this thread.
pub(crate) unsafe fn ensure_runtime(rt: *mut JSRuntime) -> Option<&'static RuntimeState> {
    if rt.is_null() {
        return None;
    }
    if let Some(state) = unsafe { for_runtime(rt) } {
        return Some(state);
    }
    let ptr = Box::into_raw(Box::new(RuntimeState::new()));
    unsafe { qjs::JS_SetRuntimeOpaque(rt, ptr as *mut c_void) };
    // SAFETY: Box::into_raw just allocated a live state.
    Some(unsafe { &*ptr })
}

/// Runtime state for a context, if attached.
///
/// # Safety
/// `ctx` must be null or a live `JSContext` on this thread.
pub(crate) unsafe fn for_ctx(ctx: *mut JSContext) -> Option<&'static RuntimeState> {
    if ctx.is_null() {
        return None;
    }
    let rt = unsafe { qjs::JS_GetRuntime(ctx) };
    unsafe { for_runtime(rt) }
}

/// Runtime state for a context, attaching it on first use.
///
/// # Safety
/// `ctx` must be null or a live `JSContext` on this thread.
pub(crate) unsafe fn ensure_ctx(ctx: *mut JSContext) -> Option<&'static RuntimeState> {
    if ctx.is_null() {
        return None;
    }
    let rt = unsafe { qjs::JS_GetRuntime(ctx) };
    unsafe { ensure_runtime(rt) }
}

/// Detach and return the runtime state so the caller can drop it at teardown.
/// After this returns the runtime opaque is NULL and late callbacks see no
/// state instead of a dangling pointer.
///
/// # Safety
/// `rt` must be null or a live `JSRuntime` whose opaque was set by this
/// module (never a runtime owned by quickjs-libc's js_std_init_handlers).
pub(crate) unsafe fn take(rt: *mut JSRuntime) -> Option<Box<RuntimeState>> {
    if rt.is_null() {
        return None;
    }
    let p = unsafe { qjs::JS_GetRuntimeOpaque(rt) } as *mut RuntimeState;
    if p.is_null() {
        return None;
    }
    unsafe { qjs::JS_SetRuntimeOpaque(rt, std::ptr::null_mut()) };
    Some(unsafe { Box::from_raw(p) })
}
