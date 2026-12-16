// A5 — libuv allocator bridge.
//
// `uv_replace_allocator` must run before the first libuv allocation. The
// callbacks meter every libuv malloc/realloc/calloc/free under
// `MemoryAccount(Libuv)` and route >= 16 KiB blocks through the mmap pool.
//
// The actual `uv_replace_allocator` call lives in `sofuu-ffi` (which already
// links libuv); this module only owns the four C callbacks and the install
// latch.

use crate::account::{AccountId, MemoryAccount};
use crate::cheap;
use crate::pool::MmapBufferPool;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

pub type MallocFn = unsafe extern "C" fn(usize) -> *mut c_void;
pub type ReallocFn = unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void;
pub type CallocFn = unsafe extern "C" fn(usize, usize) -> *mut c_void;
pub type FreeFn = unsafe extern "C" fn(*mut c_void);

static INSTALLED: AtomicBool = AtomicBool::new(false);
static REPLACE_FAILED: AtomicBool = AtomicBool::new(false);

fn account() -> &'static Arc<MemoryAccount> {
    static ACCOUNT: OnceLock<Arc<MemoryAccount>> = OnceLock::new();
    ACCOUNT.get_or_init(|| MemoryAccount::global(AccountId::Libuv))
}

fn pool() -> &'static Arc<MmapBufferPool> {
    static POOL: OnceLock<Arc<MmapBufferPool>> = OnceLock::new();
    POOL.get_or_init(MmapBufferPool::global)
}

/// Record the outcome of `uv_replace_allocator`. `false` means libuv had
/// already allocated and keeps the system allocator; the status surface
/// reports the distinction instead of pretending libuv is metered.
pub fn mark_installed(replaced: bool) {
    INSTALLED.store(replaced, Ordering::Release);
    REPLACE_FAILED.store(!replaced, Ordering::Release);
}

pub fn installed() -> bool {
    INSTALLED.load(Ordering::Acquire)
}

pub fn replace_failed() -> bool {
    REPLACE_FAILED.load(Ordering::Acquire)
}

pub fn functions() -> (Option<MallocFn>, Option<ReallocFn>, Option<CallocFn>, Option<FreeFn>) {
    (
        Some(uv_malloc),
        Some(uv_realloc),
        Some(uv_calloc),
        Some(uv_free),
    )
}

unsafe extern "C" fn uv_malloc(size: usize) -> *mut c_void {
    unsafe { cheap::alloc(size, account(), pool()) as *mut c_void }
}

unsafe extern "C" fn uv_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    unsafe { cheap::realloc(ptr as *mut u8, size, account(), pool()) as *mut c_void }
}

unsafe extern "C" fn uv_calloc(count: usize, size: usize) -> *mut c_void {
    let Some(total) = count.checked_mul(size) else {
        return std::ptr::null_mut();
    };
    let ptr = unsafe { cheap::alloc(total, account(), pool()) };
    if !ptr.is_null() && total > 0 {
        unsafe { std::ptr::write_bytes(ptr, 0, total) };
    }
    ptr as *mut c_void
}

unsafe extern "C" fn uv_free(ptr: *mut c_void) {
    unsafe { cheap::free(ptr as *mut u8) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calloc_zeroes_and_free_releases() {
        let account = account();
        account.set_limits(usize::MAX, usize::MAX);
        let before = account.live_bytes();
        let p = unsafe { uv_calloc(16, 8) };
        assert!(!p.is_null());
        assert_eq!(
            unsafe { std::slice::from_raw_parts(p as *const u8, 128) },
            &[0u8; 128]
        );
        assert!(account.live_bytes() >= before + 128);
        unsafe { uv_free(p) };
        assert_eq!(account.live_bytes(), before);
    }

    #[test]
    fn calloc_overflow_returns_null() {
        assert!(unsafe { uv_calloc(usize::MAX, 2) }.is_null());
    }

    #[test]
    fn realloc_null_and_zero_match_c() {
        let p = unsafe { uv_realloc(std::ptr::null_mut(), 32) };
        assert!(!p.is_null());
        let q = unsafe { uv_realloc(p, 0) };
        assert!(q.is_null());
    }

    #[test]
    fn install_latch_is_observable() {
        mark_installed(true);
        assert!(installed());
        assert!(!replace_failed());
        mark_installed(false);
        assert!(!installed());
        assert!(replace_failed());
        // Restore a neutral state for other tests.
        INSTALLED.store(false, Ordering::Release);
        REPLACE_FAILED.store(false, Ordering::Release);
    }
}
