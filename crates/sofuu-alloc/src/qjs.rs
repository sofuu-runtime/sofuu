// A5 — QuickJS heap bridge (`JS_NewRuntime2` + `JSMallocFunctions`).
//
// Each metered runtime gets a `QjsHeap` opaque:
//   - `MemoryAccount(QuickJs(rt_id))` for per-runtime quota accounting,
//   - the shared `MmapBufferPool` for allocations >= 16 KiB.
//
// The callbacks mirror QuickJS's own `js_def_malloc` accounting: they update
// `JSMallocState::malloc_count` / `malloc_size` with the usable size and
// return null at `malloc_limit`, so `JS_SetMemoryLimit` keeps working.
//
// MALLOC_OVERHEAD matches deps/quickjs/quickjs.c (0 on Apple, 8 elsewhere).

use crate::account::{AccountId, MemoryAccount};
use crate::cheap;
use crate::pool::MmapBufferPool;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

#[cfg(any(target_os = "macos", target_os = "ios"))]
const QJS_OVERHEAD: usize = 0;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
const QJS_OVERHEAD: usize = 8;

/// C layout from deps/quickjs/quickjs.h (`JSMallocState`).
#[repr(C)]
pub struct JSMallocState {
    pub malloc_count: usize,
    pub malloc_size: usize,
    pub malloc_limit: usize,
    pub opaque: *mut c_void,
}

/// C layout from deps/quickjs/quickjs.h (`JSMallocFunctions`).
#[repr(C)]
pub struct JSMallocFunctions {
    pub js_malloc: Option<unsafe extern "C" fn(*mut JSMallocState, usize) -> *mut c_void>,
    pub js_free: Option<unsafe extern "C" fn(*mut JSMallocState, *mut c_void)>,
    pub js_realloc:
        Option<unsafe extern "C" fn(*mut JSMallocState, *mut c_void, usize) -> *mut c_void>,
    pub js_malloc_usable_size: Option<unsafe extern "C" fn(*const c_void) -> usize>,
}

pub struct QjsHeap {
    pub account: Arc<MemoryAccount>,
    pub pool: Arc<MmapBufferPool>,
}

impl QjsHeap {
    pub fn new(rt_id: u64) -> Arc<Self> {
        Arc::new(Self {
            account: MemoryAccount::global(AccountId::QuickJs(rt_id)),
            pool: MmapBufferPool::global(),
        })
    }

    /// Turn the heap into the opaque pointer passed to `JS_NewRuntime2`.
    pub fn into_opaque(self: Arc<Self>) -> *mut c_void {
        Arc::into_raw(self) as *mut c_void
    }

    /// # Safety
    /// `ptr` must come from `QjsHeap::into_opaque` and be freed once.
    pub unsafe fn from_opaque(ptr: *mut c_void) -> Arc<Self> {
        unsafe { Arc::from_raw(ptr as *const Self) }
    }
}

fn heap<'a>(s: *mut JSMallocState) -> Option<&'a QjsHeap> {
    if s.is_null() {
        return None;
    }
    let opaque = unsafe { (*s).opaque };
    if opaque.is_null() {
        return None;
    }
    Some(unsafe { &*(opaque as *const QjsHeap) })
}

unsafe extern "C" fn js_malloc(s: *mut JSMallocState, size: usize) -> *mut c_void {
    let Some(heap) = heap(s) else {
        return std::ptr::null_mut();
    };
    let (count, current, limit) = unsafe {
        (
            (*s).malloc_count,
            (*s).malloc_size,
            (*s).malloc_limit,
        )
    };
    // QuickJS's own limit check: `malloc_size + size > malloc_limit`.
    let extra = match size.checked_add(QJS_OVERHEAD) {
        Some(extra) => extra,
        None => return std::ptr::null_mut(),
    };
    if current > limit || extra > limit - current {
        return std::ptr::null_mut();
    }
    let ptr = unsafe { cheap::alloc(size, &heap.account, &heap.pool) };
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    let usable = unsafe { cheap::usable(ptr) };
    unsafe {
        (*s).malloc_count = count + 1;
        (*s).malloc_size = current + usable + QJS_OVERHEAD;
    }
    ptr as *mut c_void
}

unsafe extern "C" fn js_free(s: *mut JSMallocState, ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let usable = unsafe { cheap::usable(ptr as *mut u8) };
    unsafe { cheap::free(ptr as *mut u8) };
    if s.is_null() {
        return;
    }
    unsafe {
        (*s).malloc_count = (*s).malloc_count.saturating_sub(1);
        (*s).malloc_size = (*s)
            .malloc_size
            .saturating_sub(usable + QJS_OVERHEAD);
    }
}

unsafe extern "C" fn js_realloc(
    s: *mut JSMallocState,
    ptr: *mut c_void,
    size: usize,
) -> *mut c_void {
    if ptr.is_null() {
        return unsafe { js_malloc(s, size) };
    }
    if size == 0 {
        unsafe { js_free(s, ptr) };
        return std::ptr::null_mut();
    }
    let Some(heap) = heap(s) else {
        return std::ptr::null_mut();
    };
    let old_usable = unsafe { cheap::usable(ptr as *mut u8) };
    let (count, current, limit) = unsafe {
        (
            (*s).malloc_count,
            (*s).malloc_size,
            (*s).malloc_limit,
        )
    };
    if size <= old_usable {
        unsafe { cheap::set_usable(ptr as *mut u8, size) };
        unsafe {
            (*s).malloc_size = current.saturating_sub(old_usable - size);
        }
        return ptr;
    }
    let extra = match size.checked_add(QJS_OVERHEAD) {
        Some(extra) => extra,
        None => return std::ptr::null_mut(),
    };
    // The old block's charge is released by `realloc`; the new block must fit
    // the runtime limit on its own.
    if current.saturating_sub(old_usable) > limit || extra > limit - current.saturating_sub(old_usable) {
        return std::ptr::null_mut();
    }
    let new_ptr = unsafe { cheap::realloc(ptr as *mut u8, size, &heap.account, &heap.pool) };
    if new_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let new_usable = unsafe { cheap::usable(new_ptr) };
    unsafe {
        (*s).malloc_count = count;
        (*s).malloc_size = current - old_usable + new_usable;
    }
    new_ptr as *mut c_void
}

unsafe extern "C" fn js_malloc_usable_size(ptr: *const c_void) -> usize {
    unsafe { cheap::usable(ptr as *mut u8) }
}

/// The function table handed to `JS_NewRuntime2`.
pub static MALLOC_FUNCTIONS: JSMallocFunctions = JSMallocFunctions {
    js_malloc: Some(js_malloc),
    js_free: Some(js_free),
    js_realloc: Some(js_realloc),
    js_malloc_usable_size: Some(js_malloc_usable_size),
};

/// Stable per-process QuickJS runtime counter for `AccountId::QuickJs(id)`.
pub fn next_runtime_id() -> u64 {
    static NEXT: OnceLock<()> = OnceLock::new();
    let _ = NEXT.get_or_init(|| ());
    use std::sync::atomic::{AtomicU64, Ordering};
    static ID: AtomicU64 = AtomicU64::new(1);
    ID.fetch_add(1, Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn functions_are_all_present() {
        assert!(MALLOC_FUNCTIONS.js_malloc.is_some());
        assert!(MALLOC_FUNCTIONS.js_free.is_some());
        assert!(MALLOC_FUNCTIONS.js_realloc.is_some());
        assert!(MALLOC_FUNCTIONS.js_malloc_usable_size.is_some());
    }

    #[test]
    fn callbacks_track_state_and_quota() {
        let heap = QjsHeap::new(999_001);
        let mut state = JSMallocState {
            malloc_count: 0,
            malloc_size: 0,
            malloc_limit: 4096,
            opaque: Arc::into_raw(heap.clone()) as *mut c_void,
        };
        let a = unsafe { js_malloc(&mut state, 64) };
        assert!(!a.is_null());
        assert_eq!(state.malloc_count, 1);
        assert!(state.malloc_size >= 64);
        let b = unsafe { js_malloc(&mut state, 100_000) };
        assert!(b.is_null()); // over malloc_limit
        let grown = unsafe { js_realloc(&mut state, a, 256) };
        assert!(!grown.is_null());
        assert_eq!(state.malloc_count, 1);
        let shrunk = unsafe { js_realloc(&mut state, grown, 32) };
        assert_eq!(shrunk, grown);
        assert_eq!(unsafe { js_malloc_usable_size(shrunk) }, 32);
        unsafe { js_free(&mut state, shrunk) };
        assert_eq!(state.malloc_count, 0);
        assert_eq!(state.malloc_size, 0);
        unsafe { drop(Arc::from_raw(state.opaque as *const QjsHeap)) };
        assert_eq!(heap.account.live_bytes(), 0);
    }

    #[test]
    fn runtime_ids_are_unique() {
        assert_ne!(next_runtime_id(), next_runtime_id());
    }
}
