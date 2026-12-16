// A3 — fixed-size segregated slabs.
//
// Each slab is one `Region` carved into equal slots. Slot occupancy lives in
// an atomic bitmap, so a worker that allocated on thread A can free on thread
// B with one `fetch_and`. The pool mutex only guards slab creation, lookup and
// empty-slab release; the hot bit transitions are atomic.
//
// A 16-byte header in front of every slot stores the pool magic and the slab
// pointer, so `free` does not need to scan the slab list.

use crate::account::{AccountId, MemoryAccount, MemoryTier};
use crate::error::AllocError;
use crate::os_vm::Region;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const HEADER: usize = 16;
const BASE_MAGIC: u64 = 0x534C_4142_0000_0000; // "SLAB"

fn next_pool_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

struct Slab {
    region: Region,
    _charge: crate::account::Reservation,
    bitmap: Vec<AtomicU64>,
    free: AtomicUsize,
    slots: usize,
    stride: usize,
    _slot_size: usize,
}

impl Slab {
    fn new(
        slot_size: usize,
        stride: usize,
        slots: usize,
        account: &Arc<MemoryAccount>,
        tag: &'static str,
    ) -> Result<Arc<Self>, AllocError> {
        let len = stride
            .checked_mul(slots)
            .ok_or(AllocError::InvalidLayout {
                size: slot_size,
                align: 16,
            })?;
        let charge = account.try_reserve(len)?;
        let region = Region::reserve_committed(len, 16, tag)?;
        let words = slots.div_ceil(64);
        Ok(Arc::new(Self {
            region,
            _charge: charge,
            bitmap: (0..words).map(|_| AtomicU64::new(0)).collect(),
            free: AtomicUsize::new(slots),
            slots,
            stride,
            _slot_size: slot_size,
        }))
    }

    fn take_slot(&self) -> Option<usize> {
        for (word_idx, word) in self.bitmap.iter().enumerate() {
            loop {
                let current = word.load(Ordering::Acquire);
                if current == u64::MAX {
                    break;
                }
                let bit = current.trailing_ones() as usize;
                let mask = 1u64 << bit;
                match word.compare_exchange_weak(
                    current,
                    current | mask,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        let slot = word_idx * 64 + bit;
                        if slot >= self.slots {
                            // The last word can have padding bits; undo and
                            // report no slot.
                            word.fetch_and(!mask, Ordering::AcqRel);
                            return None;
                        }
                        self.free.fetch_sub(1, Ordering::AcqRel);
                        return Some(slot);
                    }
                    Err(_) => continue,
                }
            }
        }
        None
    }

    fn give_slot(&self, slot: usize) -> bool {
        let word = &self.bitmap[slot / 64];
        let mask = 1u64 << (slot % 64);
        let previous = word.fetch_and(!mask, Ordering::AcqRel);
        if previous & mask == 0 {
            return false; // double free / never allocated
        }
        self.free.fetch_add(1, Ordering::AcqRel);
        true
    }
}

struct PoolState {
    slabs: Vec<Arc<Slab>>,
    live_slots: usize,
}

pub struct SlabPool {
    slot_size: usize,
    stride: usize,
    slots_per_slab: usize,
    account: Arc<MemoryAccount>,
    magic: u64,
    tag: &'static str,
    state: Mutex<PoolState>,
}

unsafe impl Send for SlabPool {}
unsafe impl Sync for SlabPool {}

impl SlabPool {
    pub fn new(
        slot_size: usize,
        slots_per_slab: usize,
        account: Arc<MemoryAccount>,
    ) -> Self {
        Self::with_tag(slot_size, slots_per_slab, account, "sofuu:slab")
    }

    pub fn with_tag(
        slot_size: usize,
        slots_per_slab: usize,
        account: Arc<MemoryAccount>,
        tag: &'static str,
    ) -> Self {
        let slot_size = slot_size.max(1);
        let stride = (slot_size + HEADER + 15) & !15;
        Self {
            slot_size,
            stride,
            slots_per_slab: slots_per_slab.max(1),
            account,
            magic: BASE_MAGIC | next_pool_id(),
            tag,
            state: Mutex::new(PoolState {
                slabs: Vec::new(),
                live_slots: 0,
            }),
        }
    }

    /// Convenience pool for one of the standard handle sizes.
    pub fn standard(slot_size: usize, id: AccountId) -> Self {
        Self::new(slot_size, 64, MemoryAccount::global(id))
    }

    pub fn slot_size(&self) -> usize {
        self.slot_size
    }

    /// Allocate a slot and return an RAII handle. The handle may be moved to
    /// another thread; `Drop` frees into the same pool.
    pub fn alloc(&self) -> Result<SlabSlot<'_>, AllocError> {
        let ptr = self.alloc_raw()?;
        Ok(SlabSlot {
            pool: self,
            ptr,
            len: self.slot_size,
        })
    }

    /// Allocate a raw slot. Free with `free_raw` (unsafe: the pointer must
    /// come from this pool and be freed exactly once).
    pub fn alloc_raw(&self) -> Result<NonNull<u8>, AllocError> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for idx in 0..state.slabs.len() {
            if state.slabs[idx].free.load(Ordering::Acquire) == 0 {
                continue;
            }
            if let Some(slot) = state.slabs[idx].take_slot() {
                let slab = state.slabs[idx].clone();
                state.live_slots += 1;
                write_header(&slab, slot, self.magic);
                return Ok(slot_ptr(&slab, slot));
            }
        }
        let slab = Slab::new(
            self.slot_size,
            self.stride,
            self.slots_per_slab,
            &self.account,
            self.tag,
        )?;
        let slot = slab.take_slot().ok_or(AllocError::InvalidLayout {
            size: self.slot_size,
            align: self.stride,
        })?;
        state.slabs.push(slab.clone());
        state.live_slots += 1;
        write_header(&slab, slot, self.magic);
        Ok(slot_ptr(&slab, slot))
    }

    /// # Safety
    /// `ptr` must be a live slot from this pool, freed exactly once.
    pub unsafe fn free_raw(&self, ptr: NonNull<u8>) -> Result<(), AllocError> {
        // Take the pool lock before touching any slab memory: a concurrent
        // `purge()` or last-slot free may unmap a slab, so the owned-slab
        // lookup and the bit clear must happen under the same lock.
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let ptr_addr = ptr.as_ptr() as usize;
        let base_addr = ptr_addr
            .checked_sub(HEADER)
            .ok_or(AllocError::ForeignPointer)?;
        let index = state
            .slabs
            .iter()
            .position(|s| {
                let start = s.region.ptr() as usize;
                base_addr >= start && base_addr < start.saturating_add(s.region.len())
            })
            .ok_or(AllocError::ForeignPointer)?;
        let slab = state.slabs[index].clone();
        let region_base = slab.region.ptr() as usize;
        let offset = base_addr - region_base;
        if !offset.is_multiple_of(slab.stride) {
            return Err(AllocError::ForeignPointer);
        }
        let slot = offset / slab.stride;
        if slot >= slab.slots {
            return Err(AllocError::ForeignPointer);
        }
        let base = base_addr as *mut u8;
        // SAFETY: `base` lies inside a slab owned by this pool while the lock
        // is held, so the region cannot be unmapped underneath us.
        let header = unsafe { (base as *const u64).read() };
        if header != self.magic {
            return Err(AllocError::ForeignPointer);
        }
        let recorded = unsafe { (base.add(8) as *const *const Slab).read() };
        if !std::ptr::eq(recorded, Arc::as_ptr(&slab)) {
            return Err(AllocError::ForeignPointer);
        }
        // Poison the slot header before releasing the slot to the allocator
        // so a double-free of the same pointer is rejected instead of
        // freeing a slot that may already hold a new object.
        unsafe {
            (base as *mut u64).write(0);
            (base.add(8) as *mut *const Slab).write(std::ptr::null());
        }
        if !slab.give_slot(slot) {
            return Err(AllocError::ForeignPointer);
        }
        state.live_slots = state.live_slots.saturating_sub(1);
        if slab.free.load(Ordering::Acquire) == slab.slots && state.slabs.len() > 1 {
            state.slabs.remove(index);
        }
        Ok(())
    }

    /// Release empty slabs. `Normal` keeps one warm slab; `Warn` keeps one
    /// only when it has capacity; `Critical` releases every empty slab.
    pub fn purge(&self, tier: MemoryTier) {
        if tier == MemoryTier::Normal {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let keep_empty = if tier == MemoryTier::Warn { 1 } else { 0 };
        let mut empties = 0usize;
        for slab in &state.slabs {
            if slab.free.load(Ordering::Acquire) == slab.slots {
                empties += 1;
            }
        }
        if empties <= keep_empty {
            return;
        }
        let mut seen = 0usize;
        let mut idx = 0;
        while idx < state.slabs.len() {
            let empty = state.slabs[idx].free.load(Ordering::Acquire)
                == state.slabs[idx].slots;
            if empty {
                seen += 1;
            }
            if empty && seen > keep_empty {
                state.slabs.remove(idx);
            } else {
                idx += 1;
            }
        }
    }

    pub fn slab_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slabs
            .len()
    }

    pub fn live_slots(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .live_slots
    }

    pub fn capacity_bytes(&self) -> usize {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.slabs.iter().map(|s| s.region.len()).sum()
    }

    pub fn used_bytes(&self) -> usize {
        self.live_slots() * self.slot_size
    }
}

impl std::fmt::Debug for SlabPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SlabPool(slot={}, slabs={}, live={}, capacity={})",
            self.slot_size,
            self.slab_count(),
            self.live_slots(),
            self.capacity_bytes()
        )
    }
}

fn write_header(slab: &Slab, slot: usize, magic: u64) {
    let base = unsafe { slab.region.ptr().add(slot * slab.stride) };
    unsafe {
        (base as *mut u64).write(magic);
        (base.add(8) as *mut *const Slab).write(slab as *const Slab);
    }
}

fn slot_ptr(slab: &Slab, slot: usize) -> NonNull<u8> {
    unsafe {
        NonNull::new_unchecked(
            slab.region
                .ptr()
                .add(slot * slab.stride)
                .add(HEADER),
        )
    }
}

/// RAII slot. Borrows the pool for its lifetime; may be sent across threads
/// (the free path is atomic).
pub struct SlabSlot<'a> {
    pool: &'a SlabPool,
    ptr: NonNull<u8>,
    len: usize,
}

unsafe impl Send for SlabSlot<'_> {}
unsafe impl Sync for SlabSlot<'_> {}

impl SlabSlot<'_> {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl std::ops::Deref for SlabSlot<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for SlabSlot<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for SlabSlot<'_> {
    fn drop(&mut self) {
        if let Err(err) = unsafe { self.pool.free_raw(self.ptr) } {
            debug_assert!(false, "slab slot freed twice: {err}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn account() -> Arc<MemoryAccount> {
        MemoryAccount::new(AccountId::Libuv)
    }

    #[test]
    fn slots_are_aligned_distinct_and_zeroable() {
        let pool = SlabPool::new(64, 8, account());
        let mut a = pool.alloc().unwrap();
        let mut b = pool.alloc().unwrap();
        assert_eq!(a.ptr() as usize % 16, 0);
        assert_ne!(a.ptr(), b.ptr());
        a.as_mut_slice().fill(1);
        b.as_mut_slice().fill(2);
        assert_eq!(a.as_slice(), &[1u8; 64]);
        assert_eq!(b.as_slice(), &[2u8; 64]);
        assert_eq!(pool.live_slots(), 2);
        drop(a);
        assert_eq!(pool.live_slots(), 1);
        drop(b);
        assert_eq!(pool.live_slots(), 0);
    }

    #[test]
    fn cross_thread_alloc_free() {
        let pool = Arc::new(SlabPool::new(64, 32, account()));
        let (tx, rx) = mpsc::channel::<usize>();
        let mut handles = Vec::new();
        for _ in 0..4 {
            let pool = pool.clone();
            let tx = tx.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..500 {
                    let slot = pool.alloc().unwrap();
                    tx.send(slot.ptr() as usize).unwrap();
                    std::mem::forget(slot); // freed by the consumer thread
                }
            }));
        }
        drop(tx);
        let ptrs: Vec<usize> = rx.iter().collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(ptrs.len(), 2000);
        assert_eq!(pool.live_slots(), 2000);
        let mut free_handles = Vec::new();
        for chunk in ptrs.chunks(500) {
            let pool = pool.clone();
            let chunk = chunk.to_vec();
            free_handles.push(std::thread::spawn(move || {
                for ptr in chunk {
                    let nn = NonNull::new(ptr as *mut u8).unwrap();
                    unsafe { pool.free_raw(nn).unwrap() };
                }
            }));
        }
        for h in free_handles {
            h.join().unwrap();
        }
        assert_eq!(pool.live_slots(), 0);
        // All non-warm empty slabs were released on the last free.
        assert!(pool.slab_count() <= 1);
    }

    #[test]
    fn double_free_is_detected() {
        let pool = SlabPool::new(32, 4, account());
        let slot = pool.alloc().unwrap();
        let ptr = NonNull::new(slot.ptr()).unwrap();
        std::mem::forget(slot);
        unsafe { pool.free_raw(ptr).unwrap() };
        assert_eq!(
            unsafe { pool.free_raw(ptr) }.unwrap_err(),
            AllocError::ForeignPointer
        );
    }

    #[test]
    fn foreign_pointer_is_rejected() {
        let pool = SlabPool::new(32, 4, account());
        let mut other = [0u8; 64];
        let ptr = NonNull::new(other.as_mut_ptr()).unwrap();
        assert_eq!(
            unsafe { pool.free_raw(ptr) }.unwrap_err(),
            AllocError::ForeignPointer
        );
    }

    #[test]
    fn budget_refusal_before_mapping() {
        let account = account();
        account.set_limits(4096, 4096);
        let pool = SlabPool::new(1024, 64, account.clone());
        let err = match pool.alloc() {
            Ok(_) => panic!("expected a budget refusal"),
            Err(err) => err,
        };
        assert_eq!(err.code(), "E_MEM_BUDGET");
        assert_eq!(pool.slab_count(), 0);
        assert_eq!(account.live_bytes(), 0);
    }

    #[test]
    fn purge_releases_empty_slabs() {
        let pool = SlabPool::new(64, 4, account());
        let a = pool.alloc().unwrap();
        let b = pool.alloc().unwrap();
        drop(a);
        drop(b);
        assert_eq!(pool.slab_count(), 1);
        pool.purge(MemoryTier::Critical);
        assert_eq!(pool.slab_count(), 0);
        assert_eq!(pool.capacity_bytes(), 0);
    }

    #[test]
    fn warm_slab_survives_warn() {
        let pool = SlabPool::new(64, 4, account());
        let a = pool.alloc().unwrap();
        drop(a);
        pool.purge(MemoryTier::Warn);
        assert_eq!(pool.slab_count(), 1);
    }

    #[test]
    fn concurrent_alloc_free_and_purge_is_safe() {
        let pool = Arc::new(SlabPool::new(64, 8, account()));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let pool = pool.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..300 {
                    let slot = pool.alloc().unwrap();
                    drop(slot);
                    if i % 25 == 0 {
                        pool.purge(MemoryTier::Critical);
                    }
                }
            }));
        }
        for _ in 0..2 {
            let pool = pool.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..600 {
                    pool.purge(MemoryTier::Critical);
                    std::thread::yield_now();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(pool.live_slots(), 0);
        assert!(pool.slab_count() <= 1);
    }
}
