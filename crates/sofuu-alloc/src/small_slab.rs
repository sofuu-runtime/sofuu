// A6 phase 2 — segregated small-object allocator (feature `small-slab`).
//
// Never installed by the library. The plan's trigger is evidence-based:
// install only if the 20-job / 100-turn retention benchmark shows >20%
// small-object RSS retained after `purge()`. The default shipped binary keeps
// `std::alloc::System` for < 16 KiB (see the plan §5).
//
// Design constraints for a `GlobalAlloc`:
//   - no Rust heap allocation on the alloc/free path (slabs come straight
//     from `System`, which is the OS allocator, not this type),
//   - cross-thread free works (a per-class std `Mutex` guards the intrusive
//     free list; std mutexes do not allocate),
//   - no panics, no unwinding across the allocator.
//
// Size classes are 16 B .. 8 KiB; anything larger, or any alignment above 16,
// falls through to `System`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::{Mutex, MutexGuard, OnceLock};

const CLASSES: [usize; 10] = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
const SLOTS_PER_SLAB: usize = 128;
const HEADER: usize = 32;
const MAX_SMALL: usize = 8192;

#[repr(C)]
struct SlabHeader {
    next: *mut SlabHeader,
    total: usize,
    used: usize,
    slot_size: usize,
}

#[repr(C)]
struct FreeNode {
    next: *mut FreeNode,
    slab: *mut SlabHeader,
}

struct Inner {
    free: *mut FreeNode,
    slabs: *mut SlabHeader,
    slab_count: usize,
    live: usize,
}

struct ClassState {
    inner: Mutex<Inner>,
}

// The mutex guards every pointer transition; the pointers own System
// allocations.
unsafe impl Send for ClassState {}
unsafe impl Sync for ClassState {}

impl ClassState {
    const fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                free: std::ptr::null_mut(),
                slabs: std::ptr::null_mut(),
                slab_count: 0,
                live: 0,
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    unsafe fn alloc(&self, slot_size: usize) -> *mut u8 {
        let mut inner = self.lock();
        let ptr = if inner.free.is_null() {
            unsafe { grow(&mut inner, slot_size) }
        } else {
            let node = inner.free;
            let slab = unsafe { (*node).slab };
            inner.free = unsafe { (*node).next };
            unsafe { (*slab).used += 1 };
            node as *mut u8
        };
        if !ptr.is_null() {
            inner.live += 1;
        }
        ptr
    }

    unsafe fn free(&self, ptr: *mut u8) {
        let mut inner = self.lock();
        let Some(slab) = slab_of(&inner, ptr) else {
            return;
        };
        let node = ptr as *mut FreeNode;
        unsafe {
            (*node).next = inner.free;
            (*node).slab = slab;
            inner.free = node;
            (*slab).used = (*slab).used.saturating_sub(1);
        }
        inner.live = inner.live.saturating_sub(1);
    }

    /// Release fully-free slabs beyond `keep`. Rebuilds the free list so no
    /// dangling node points into a released slab. Returns the count released.
    unsafe fn purge(&self, keep: usize) -> usize {
        let mut inner = self.lock();
        let mut released = 0;
        loop {
            let mut kept_empty = 0;
            let mut target: *mut SlabHeader = std::ptr::null_mut();
            let mut prev: *mut SlabHeader = std::ptr::null_mut();
            let mut cur = inner.slabs;
            while !cur.is_null() {
                let empty = unsafe { (*cur).used == 0 };
                if empty && kept_empty >= keep {
                    target = cur;
                    break;
                }
                if empty {
                    kept_empty += 1;
                }
                prev = cur;
                cur = unsafe { (*cur).next };
            }
            if target.is_null() {
                break;
            }
            let next = unsafe { (*target).next };
            if prev.is_null() {
                inner.slabs = next;
            } else {
                unsafe { (*prev).next = next };
            }
            // Filter the free list.
            let mut new_head: *mut FreeNode = std::ptr::null_mut();
            let mut node = inner.free;
            while !node.is_null() {
                let next_node = unsafe { (*node).next };
                if unsafe { (*node).slab } != target {
                    unsafe { (*node).next = new_head };
                    new_head = node;
                }
                node = next_node;
            }
            inner.free = new_head;
            inner.slab_count = inner.slab_count.saturating_sub(1);
            let slot_size = unsafe { (*target).slot_size };
            let total = HEADER + slot_size * SLOTS_PER_SLAB;
            if let Ok(layout) = Layout::from_size_align(total, 16) {
                unsafe { System.dealloc(target as *mut u8, layout) };
                released += 1;
            }
        }
        released
    }

    fn stats(&self) -> (usize, usize, usize) {
        let inner = self.lock();
        let mut bytes = 0;
        let mut cur = inner.slabs;
        while !cur.is_null() {
            bytes += unsafe { (*cur).total * (*cur).slot_size };
            cur = unsafe { (*cur).next };
        }
        (inner.slab_count, inner.live, bytes)
    }
}

unsafe fn grow(inner: &mut Inner, slot_size: usize) -> *mut u8 {
    let data_len = match slot_size.checked_mul(SLOTS_PER_SLAB) {
        Some(v) => v,
        None => return std::ptr::null_mut(),
    };
    let total = match HEADER.checked_add(data_len) {
        Some(v) => v,
        None => return std::ptr::null_mut(),
    };
    let Ok(layout) = Layout::from_size_align(total, 16) else {
        return std::ptr::null_mut();
    };
    // `System` is the OS allocator, not this GlobalAlloc: no recursion.
    let base = unsafe { System.alloc(layout) };
    if base.is_null() {
        return std::ptr::null_mut();
    }
    let header = base as *mut SlabHeader;
    unsafe {
        header.write(SlabHeader {
            next: inner.slabs,
            total: SLOTS_PER_SLAB,
            used: 0,
            slot_size,
        });
    }
    inner.slabs = header;
    inner.slab_count += 1;
    let data = unsafe { base.add(HEADER) };
    // Build the free list for this slab, then pop the first slot.
    let mut head = inner.free;
    for i in 0..SLOTS_PER_SLAB {
        let node = unsafe { data.add(i * slot_size) } as *mut FreeNode;
        unsafe {
            (*node).next = head;
            (*node).slab = header;
        }
        head = node;
    }
    inner.free = head;
    let node = inner.free;
    inner.free = unsafe { (*node).next };
    unsafe { (*header).used = 1 };
    node as *mut u8
}

fn slab_of(inner: &Inner, ptr: *mut u8) -> Option<*mut SlabHeader> {
    let mut slab = inner.slabs;
    while !slab.is_null() {
        let data = unsafe { (slab as *mut u8).add(HEADER) };
        let len = unsafe { (*slab).total * (*slab).slot_size };
        let start = data as usize;
        let p = ptr as usize;
        if p >= start && p < start + len {
            return Some(slab);
        }
        slab = unsafe { (*slab).next };
    }
    None
}

fn classes() -> &'static [ClassState; 10] {
    static STATE: OnceLock<[ClassState; 10]> = OnceLock::new();
    STATE.get_or_init(|| std::array::from_fn(|_| ClassState::new()))
}

fn class_for(layout: Layout) -> Option<usize> {
    if layout.size() > MAX_SMALL || layout.align() > 16 {
        return None;
    }
    CLASSES.iter().position(|c| layout.size() <= *c)
}

#[derive(Clone, Copy)]
pub struct SmallSlabAllocator;

unsafe impl GlobalAlloc for SmallSlabAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        match class_for(layout) {
            Some(idx) => unsafe { classes()[idx].alloc(CLASSES[idx]) },
            None => unsafe { System.alloc(layout) },
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        match class_for(layout) {
            Some(idx) => {
                let slot = CLASSES[idx];
                let ptr = unsafe { classes()[idx].alloc(slot) };
                if !ptr.is_null() {
                    unsafe { std::ptr::write_bytes(ptr, 0, slot) };
                }
                ptr
            }
            None => unsafe { System.alloc_zeroed(layout) },
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        match class_for(layout) {
            Some(idx) => unsafe { classes()[idx].free(ptr) },
            None => unsafe { System.dealloc(ptr, layout) },
        }
    }
}

/// Release fully-free slabs. `Normal` keeps every warm slab, `Warn` keeps one
/// empty slab per class, `Critical` releases all empty slabs.
pub fn purge(tier: crate::account::MemoryTier) -> usize {
    if tier == crate::account::MemoryTier::Normal {
        return 0;
    }
    let keep = if tier == crate::account::MemoryTier::Warn {
        1
    } else {
        0
    };
    classes().iter().map(|state| unsafe { state.purge(keep) }).sum()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SmallSlabStats {
    pub slabs: usize,
    pub live_slots: usize,
    pub capacity_bytes: usize,
}

pub fn stats() -> SmallSlabStats {
    let mut slabs = 0;
    let mut live = 0;
    let mut bytes = 0;
    for state in classes().iter() {
        let (s, l, b) = state.stats();
        slabs += s;
        live += l;
        bytes += b;
    }
    SmallSlabStats {
        slabs,
        live_slots: live,
        capacity_bytes: bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_lock() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn class_routing() {
        assert_eq!(class_for(Layout::from_size_align(1, 1).unwrap()), Some(0));
        assert_eq!(class_for(Layout::from_size_align(64, 8).unwrap()), Some(2));
        assert_eq!(class_for(Layout::from_size_align(8192, 16).unwrap()), Some(9));
        assert_eq!(class_for(Layout::from_size_align(8193, 1).unwrap()), None);
        assert_eq!(class_for(Layout::from_size_align(64, 32).unwrap()), None);
    }

    #[test]
    fn alloc_free_round_trip() {
        let _guard = test_lock();
        let a = SmallSlabAllocator;
        let layout = Layout::from_size_align(100, 8).unwrap();
        let before = stats().live_slots;
        unsafe {
            let p = a.alloc(layout);
            assert!(!p.is_null());
            std::ptr::write_bytes(p, 0x5A, 100);
            assert_eq!(std::slice::from_raw_parts(p, 100), &[0x5Au8; 100]);
            assert_eq!(stats().live_slots, before + 1);
            a.dealloc(p, layout);
        }
        assert_eq!(stats().live_slots, before);
    }

    #[test]
    fn cross_thread_alloc_free() {
        let _guard = test_lock();
        let a = SmallSlabAllocator;
        let layout = Layout::from_size_align(48, 8).unwrap();
        let (tx, rx) = std::sync::mpsc::channel::<usize>();
        let mut handles = Vec::new();
        for _ in 0..4 {
            let tx = tx.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..1000 {
                    let p = unsafe { a.alloc(layout) };
                    tx.send(p as usize).unwrap();
                }
            }));
        }
        drop(tx);
        let ptrs: Vec<usize> = rx.iter().collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(ptrs.len(), 4000);
        for p in ptrs {
            unsafe { a.dealloc(p as *mut u8, layout) };
        }
        let released = purge(crate::account::MemoryTier::Critical);
        assert!(released > 0);
        assert_eq!(stats().live_slots, 0);
    }

    #[test]
    fn zeroed_allocation_is_zeroed() {
        let _guard = test_lock();
        let a = SmallSlabAllocator;
        let layout = Layout::from_size_align(512, 8).unwrap();
        unsafe {
            let p = a.alloc(layout);
            std::ptr::write_bytes(p, 0xFF, 512);
            a.dealloc(p, layout);
            let q = a.alloc_zeroed(layout);
            assert_eq!(std::slice::from_raw_parts(q, 512), &[0u8; 512]);
            a.dealloc(q, layout);
        }
    }

    #[test]
    fn large_and_overaligned_use_system() {
        let _guard = test_lock();
        let a = SmallSlabAllocator;
        let big = Layout::from_size_align(100_000, 16).unwrap();
        let aligned = Layout::from_size_align(64, 64).unwrap();
        unsafe {
            let p = a.alloc(big);
            let q = a.alloc(aligned);
            assert_eq!(q as usize % 64, 0);
            a.dealloc(p, big);
            a.dealloc(q, aligned);
        }
    }
}
