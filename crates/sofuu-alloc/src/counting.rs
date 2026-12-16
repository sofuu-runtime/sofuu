// A6 phase 1 — pass-through counting allocator (feature `counting`).
//
// This is NOT installed by the library. A binary that wants per-process Rust
// heap telemetry opts in with:
//
//   #[global_allocator]
//   static GLOBAL: sofuu_alloc::counting::CountingAllocator =
//       sofuu_alloc::counting::CountingAllocator;
//
// The shipped `./sofuu` never enables the feature, so the size cap is
// unaffected. ASan/MSan builds must not install it (the plan's explicit
// exclusion).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static DEALLOCS: AtomicUsize = AtomicUsize::new(0);

pub struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        record_dealloc(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= layout.size() {
                record_alloc(new_size - layout.size());
            } else {
                record_dealloc(layout.size() - new_size);
            }
        }
        new_ptr
    }
}

#[inline]
fn record_alloc(bytes: usize) {
    if bytes == 0 {
        return;
    }
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    let live = ALLOCATED.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

#[inline]
fn record_dealloc(bytes: usize) {
    if bytes == 0 {
        return;
    }
    DEALLOCS.fetch_add(1, Ordering::Relaxed);
    let mut live = ALLOCATED.load(Ordering::Relaxed);
    loop {
        let next = live.saturating_sub(bytes);
        match ALLOCATED.compare_exchange_weak(live, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(current) => live = current,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CountingStats {
    pub live_bytes: usize,
    pub peak_bytes: usize,
    pub allocations: usize,
    pub deallocations: usize,
}

pub fn stats() -> CountingStats {
    CountingStats {
        live_bytes: ALLOCATED.load(Ordering::Relaxed),
        peak_bytes: PEAK.load(Ordering::Relaxed),
        allocations: ALLOCS.load(Ordering::Relaxed),
        deallocations: DEALLOCS.load(Ordering::Relaxed),
    }
}

/// Reset the counters (tests / a new measurement window).
pub fn reset() {
    ALLOCATED.store(0, Ordering::Relaxed);
    PEAK.store(0, Ordering::Relaxed);
    ALLOCS.store(0, Ordering::Relaxed);
    DEALLOCS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard};

    fn test_lock() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn pass_through_counts_and_round_trips() {
        let _guard = test_lock();
        reset();
        let allocator = CountingAllocator;
        let layout = Layout::from_size_align(256, 8).unwrap();
        unsafe {
            let ptr = allocator.alloc(layout);
            assert!(!ptr.is_null());
            assert_eq!(stats().live_bytes, 256);
            assert_eq!(stats().allocations, 1);
            let bigger = allocator.realloc(ptr, layout, 512);
            assert!(!bigger.is_null());
            assert_eq!(stats().live_bytes, 512);
            allocator.dealloc(bigger, Layout::from_size_align(512, 8).unwrap());
        }
        assert_eq!(stats().live_bytes, 0);
        assert_eq!(stats().deallocations, 1);
        assert!(stats().peak_bytes >= 512);
    }

    #[test]
    fn zeroed_allocation_is_zero() {
        let _guard = test_lock();
        reset();
        let allocator = CountingAllocator;
        let layout = Layout::from_size_align(64, 8).unwrap();
        unsafe {
            let ptr = allocator.alloc_zeroed(layout);
            assert_eq!(std::slice::from_raw_parts(ptr, 64), &[0u8; 64]);
            allocator.dealloc(ptr, layout);
        }
    }
}
