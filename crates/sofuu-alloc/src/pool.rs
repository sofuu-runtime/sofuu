// A4 — tiered mmap buffer pool (16 KiB .. 32 MiB).
//
// Buffers are page-aligned `Region`s carved from size classes. Warm slack is
// capped by the current pressure tier (Normal 8 MiB, Warn 2 MiB, Critical 0):
// `purge(tier)` releases free buffers down to that cap, so a pressure event
// returns pages immediately instead of leaving them trapped in libmalloc.
//
// Every retained buffer keeps its account charge, so the process-wide stats
// stay honest whether the memory is live or merely pooled.

use crate::account::{register_purge_sink, AccountId, MemoryAccount, MemoryTier, Reservation};
use crate::error::AllocError;
use crate::os_vm::{page_size, Region};
use crate::slots::SlotTable;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Size classes, all powers of two.
pub const CLASSES: [usize; 12] = [
    16 * 1024,
    32 * 1024,
    64 * 1024,
    128 * 1024,
    256 * 1024,
    512 * 1024,
    1024 * 1024,
    2 * 1024 * 1024,
    4 * 1024 * 1024,
    8 * 1024 * 1024,
    16 * 1024 * 1024,
    32 * 1024 * 1024,
];

pub fn class_index(size: usize) -> Option<usize> {
    CLASSES.iter().position(|c| size <= *c)
}

fn slack_cap(tier: u8) -> usize {
    match tier {
        0 => 8 * 1024 * 1024,
        1 => 2 * 1024 * 1024,
        _ => 0,
    }
}

fn round_to_page(size: usize) -> usize {
    let page = page_size();
    size.checked_add(page - 1)
        .map(|v| v & !(page - 1))
        .unwrap_or(size)
}

struct Raw {
    region: Region,
    charge: Reservation,
}

struct PoolState {
    free: Vec<Vec<Raw>>,
    retained: usize,
    live_buffers: usize,
    live_bytes: usize,
    hits: usize,
    misses: usize,
    releases: usize,
}

static POOL_SLOTS: SlotTable = SlotTable::new();

/// Resolve a C-heap header's pool slot. The slot table owns a strong
/// reference for the process lifetime.
pub(crate) fn pool_at(slot: u16) -> Option<&'static MmapBufferPool> {
    POOL_SLOTS
        .get(slot)
        .map(|ptr| unsafe { &*(ptr as *const MmapBufferPool) })
}

pub struct MmapBufferPool {
    account: Arc<MemoryAccount>,
    slot: OnceLock<u16>,
    state: Mutex<PoolState>,
    tier: AtomicU8,
}

impl MmapBufferPool {
    pub fn new(account: Arc<MemoryAccount>) -> Self {
        Self {
            account,
            slot: OnceLock::new(),
            state: Mutex::new(PoolState {
                free: CLASSES.iter().map(|_| Vec::new()).collect(),
                retained: 0,
                live_buffers: 0,
                live_bytes: 0,
                hits: 0,
                misses: 0,
                releases: 0,
            }),
            tier: AtomicU8::new(0),
        }
    }

    /// Create a pool and subscribe it to the global purge dispatch.
    pub fn new_shared(account: Arc<MemoryAccount>) -> Arc<Self> {
        let pool = Arc::new(Self::new(account));
        let weak = Arc::downgrade(&pool);
        register_purge_sink(Arc::new(move |tier| {
            if let Some(pool) = weak.upgrade() {
                pool.purge(tier);
            }
        }));
        pool
    }

    /// The process-wide shared pool (account `SharedPool`).
    pub fn global() -> Arc<Self> {
        static GLOBAL: OnceLock<Arc<MmapBufferPool>> = OnceLock::new();
        GLOBAL
            .get_or_init(|| Self::new_shared(MemoryAccount::global(AccountId::SharedPool)))
            .clone()
    }

    pub fn account(&self) -> &Arc<MemoryAccount> {
        &self.account
    }

    /// Slot index stored in large C-heap block headers (CA2). The slot table
    /// keeps the pool alive for any block that was routed through it.
    pub(crate) fn cheap_slot(self: &Arc<Self>) -> u16 {
        *self.slot.get_or_init(|| POOL_SLOTS.insert(self))
    }

    pub fn tier(&self) -> MemoryTier {
        match self.tier.load(Ordering::Acquire) {
            0 => MemoryTier::Normal,
            1 => MemoryTier::Warn,
            _ => MemoryTier::Critical,
        }
    }

    /// Take a buffer of at least `size` bytes. Class-limited buffers are
    /// recycled on drop; larger requests get a dedicated mapping.
    pub fn get(self: &Arc<Self>, size: usize) -> Result<PageBuf, AllocError> {
        if size == 0 {
            return Err(AllocError::ZeroSize);
        }
        match class_index(size) {
            Some(class) => {
                let (region, charge) = self.take_class(class, &self.account)?;
                self.note_live(CLASSES[class]);
                Ok(PageBuf {
                    pool: Some(self.clone()),
                    region: Some(region),
                    charge: Some(charge),
                    len: size,
                    cap: CLASSES[class],
                    class: Some(class),
                })
            }
            None => {
                let cap = round_to_page(size);
                let charge = self.account.try_reserve(cap)?;
                let region = Region::reserve_runtime(cap, page_size(), "sofuu:pool")?;
                self.note_live(cap);
                Ok(PageBuf {
                    pool: None,
                    region: Some(region),
                    charge: Some(charge),
                    len: size,
                    cap,
                    class: None,
                })
            }
        }
    }

    /// Large-buffer path for the C-heap bridges: the charge lands on
    /// `account` (per-runtime QuickJS or libuv), while a pooled hit transfers
    /// the retained charge off the pool account. On free the caller releases
    /// the charge and unmaps the region (no recycle), so a mobile trim really
    /// returns the pages.
    pub fn get_raw(
        self: &Arc<Self>,
        size: usize,
        account: &Arc<MemoryAccount>,
    ) -> Result<RawAlloc, AllocError> {
        if size == 0 {
            return Err(AllocError::ZeroSize);
        }
        let pooled = match class_index(size) {
            Some(c) => self.pop_pooled_class(c, account)?.map(|hit| (c, hit)),
            None => None,
        };
        let (class, cap, region, charge) = match pooled {
            Some((c, (region, charge))) => (Some(c), CLASSES[c], region, Some(charge)),
            None => {
                // `release_raw` unmaps immediately rather than recycling into
                // `free[c]`, so page-rounding misses avoids doubling
                // allocations slightly above a power-of-two boundary (e.g.
                // 16 MiB + header -> 32 MiB).
                let cap = round_to_page(size);
                account.try_charge(cap)?;
                let region = match Region::reserve_runtime(cap, page_size(), "sofuu:pool") {
                    Ok(region) => region,
                    Err(err) => {
                        account.uncharge(cap);
                        return Err(err);
                    }
                };
                (None, cap, region, None)
            }
        };
        // The caller's account now owns the charge; the RAII object is
        // disarmed and `RawAlloc::drop` releases it explicitly.
        if let Some(charge) = charge {
            charge.forget();
        }
        self.note_live(cap);
        Ok(RawAlloc {
            region: Some(region),
            cap,
            class,
            account: account.clone(),
            pool: self.clone(),
        })
    }

    fn note_live(&self, cap: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.live_buffers += 1;
        state.live_bytes += cap;
    }

    fn note_dead(&self, cap: usize) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.live_buffers = state.live_buffers.saturating_sub(1);
        state.live_bytes = state.live_bytes.saturating_sub(cap);
    }

    fn pop_pooled_class(
        &self,
        class: usize,
        account: &Arc<MemoryAccount>,
    ) -> Result<Option<(Region, Reservation)>, AllocError> {
        let popped = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match state.free[class].pop() {
                Some(raw) => {
                    state.retained = state.retained.saturating_sub(CLASSES[class]);
                    state.hits += 1;
                    Some(raw)
                }
                None => {
                    state.misses += 1;
                    None
                }
            }
        };
        let Some(raw) = popped else {
            return Ok(None);
        };
        // Transfer the retained charge from the pool account to the
        // caller. If the caller cannot pay, re-charge the pool and put
        // the buffer back (or release it when even that fails).
        drop(raw.charge);
        match account.try_reserve(CLASSES[class]) {
            Ok(charge) => Ok(Some((raw.region, charge))),
            Err(err) => {
                if let Ok(charge) = self.account.try_reserve(CLASSES[class]) {
                    let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.retained += CLASSES[class];
                    state.free[class].push(Raw {
                        region: raw.region,
                        charge,
                    });
                    state.hits = state.hits.saturating_sub(1);
                }
                Err(err)
            }
        }
    }

    fn take_class(
        &self,
        class: usize,
        account: &Arc<MemoryAccount>,
    ) -> Result<(Region, Reservation), AllocError> {
        if let Some(hit) = self.pop_pooled_class(class, account)? {
            return Ok(hit);
        }
        let charge = account.try_reserve(CLASSES[class])?;
        let region = Region::reserve_runtime(CLASSES[class], page_size(), "sofuu:pool")?;
        Ok((region, charge))
    }

    fn recycle(&self, region: Region, charge: Reservation, class: usize) {
        let tier = self.tier.load(Ordering::Acquire);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.live_buffers = state.live_buffers.saturating_sub(1);
        state.live_bytes = state.live_bytes.saturating_sub(CLASSES[class]);
        if state.retained + CLASSES[class] <= slack_cap(tier) {
            state.retained += CLASSES[class];
            state.free[class].push(Raw { region, charge });
        } else {
            state.releases += 1;
            drop(state);
            drop(charge);
            drop(region);
        }
    }

    /// Internal hook for the C-heap bridge: release a raw region and the
    /// account charge that was transferred to it.
    ///
    /// # Safety
    /// `ptr` must come from `get_raw`/`RawAlloc::into_raw_parts` with this
    /// exact `cap`, and must not have been released already.
    pub unsafe fn release_raw(&self, ptr: *mut u8, cap: usize, account: &MemoryAccount) {
        self.note_dead(cap);
        account.uncharge(cap);
        // SAFETY: the pointer came from `RawAlloc::into_raw_parts` with this
        // exact cap and has not been released yet.
        unsafe {
            drop(Region::from_runtime_pool_raw(ptr, cap));
        }
    }

    pub fn purge(&self, tier: MemoryTier) {
        let level = match tier {
            MemoryTier::Normal => 0,
            MemoryTier::Warn => 1,
            MemoryTier::Critical => 2,
        };
        self.tier.store(level, Ordering::Release);
        let cap = slack_cap(level);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while state.retained > cap {
            let Some(class) = (0..CLASSES.len()).rev().find(|c| !state.free[*c].is_empty()) else {
                break;
            };
            if let Some(raw) = state.free[class].pop() {
                state.retained = state.retained.saturating_sub(CLASSES[class]);
                state.releases += 1;
                drop(raw.charge);
                drop(raw.region);
            }
        }
    }

    pub fn stats(&self) -> PoolStats {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        PoolStats {
            retained_bytes: state.retained,
            live_buffers: state.live_buffers,
            live_bytes: state.live_bytes,
            hits: state.hits,
            misses: state.misses,
            releases: state.releases,
            tier: self.tier(),
        }
    }
}

impl std::fmt::Debug for MmapBufferPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        write!(
            f,
            "MmapBufferPool(retained={}, live_buffers={}, live_bytes={}, hits={}, misses={}, tier={})",
            stats.retained_bytes,
            stats.live_buffers,
            stats.live_bytes,
            stats.hits,
            stats.misses,
            stats.tier.as_str()
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PoolStats {
    pub retained_bytes: usize,
    pub live_buffers: usize,
    pub live_bytes: usize,
    pub hits: usize,
    pub misses: usize,
    pub releases: usize,
    pub tier: MemoryTier,
}

/// A buffer from `MmapBufferPool::get`. Dropping returns it to the pool when
/// the tier's slack cap allows, otherwise releases the mapping.
pub struct PageBuf {
    pool: Option<Arc<MmapBufferPool>>,
    region: Option<Region>,
    charge: Option<Reservation>,
    len: usize,
    cap: usize,
    class: Option<usize>,
}

impl PageBuf {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn ptr(&self) -> *mut u8 {
        self.region
            .as_ref()
            .map(|r| r.ptr())
            .unwrap_or(std::ptr::null_mut())
    }

    pub fn as_slice(&self) -> &[u8] {
        match &self.region {
            Some(region) => &region.as_slice()[..self.len],
            None => &[],
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match &mut self.region {
            Some(region) => &mut region.as_mut_slice()[..self.len],
            None => &mut [],
        }
    }

    /// Adjust the logical length within the allocated capacity. Used by
    /// growable pooled writers (CA4 PNG encode) whose final length is known
    /// only after encoding.
    pub fn set_len(&mut self, len: usize) {
        assert!(len <= self.cap, "PageBuf::set_len({len}) > cap {}", self.cap);
        self.len = len;
    }
}

impl std::ops::Deref for PageBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for PageBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for PageBuf {
    fn drop(&mut self) {
        match (
            self.pool.take(),
            self.region.take(),
            self.charge.take(),
            self.class,
        ) {
            (Some(pool), Some(region), Some(charge), Some(class)) => {
                pool.recycle(region, charge, class)
            }
            (Some(pool), Some(region), Some(charge), None) => {
                // Dedicated buffer: no class to recycle into.
                pool.note_dead(self.cap);
                drop(region);
                drop(charge);
            }
            // Already disarmed.
            _ => {}
        }
    }
}

impl std::fmt::Debug for PageBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PageBuf(len={}, cap={})", self.len, self.cap)
    }
}

/// A large block handed to the C-heap bridges. On free the bridge calls
/// `MmapBufferPool::release_raw`, which uncharges the account and unmaps the
/// region (never retained: a mobile trim must return pages).
pub struct RawAlloc {
    region: Option<Region>,
    cap: usize,
    class: Option<usize>,
    account: Arc<MemoryAccount>,
    pool: Arc<MmapBufferPool>,
}

impl RawAlloc {
    pub fn ptr(&self) -> *mut u8 {
        self.region
            .as_ref()
            .map(|r| r.ptr())
            .unwrap_or(std::ptr::null_mut())
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn class(&self) -> Option<usize> {
        self.class
    }

    /// Disarm Drop and hand ownership to a C-heap header. The header stores
    /// account/pool slot indices (registered in `slots.rs`), not raw `Arc`
    /// pointers; the pool/account refs held here are released now because
    /// their slot tables keep them alive for the block's lifetime.
    pub fn into_region_parts(self) -> (*mut u8, usize, Option<usize>) {
        let mut this = std::mem::ManuallyDrop::new(self);
        let cap = this.cap;
        let class = this.class;
        let region = this.region.take().expect("raw allocation region");
        // SAFETY: `this` is inside ManuallyDrop, so these two fields are
        // dropped exactly once here and skipped by RawAlloc::drop.
        unsafe {
            std::ptr::drop_in_place(&mut this.account);
            std::ptr::drop_in_place(&mut this.pool);
        }
        let (ptr, _len) = region.into_raw();
        (ptr, cap, class)
    }
}

impl Drop for RawAlloc {
    fn drop(&mut self) {
        self.pool.note_dead(self.cap);
        self.account.uncharge(self.cap);
        // `region` drops here and releases the mapping.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn account() -> Arc<MemoryAccount> {
        MemoryAccount::new(AccountId::GpuStaging)
    }

    #[test]
    fn class_rounding_is_monotonic() {
        assert_eq!(class_index(1), Some(0));
        assert_eq!(class_index(16 * 1024), Some(0));
        assert_eq!(class_index(16 * 1024 + 1), Some(1));
        assert_eq!(class_index(32 * 1024 * 1024), Some(11));
        assert_eq!(class_index(32 * 1024 * 1024 + 1), None);
    }

    #[test]
    fn get_write_and_recycle() {
        let pool = MmapBufferPool::new_shared(account());
        let mut buf = pool.get(20 * 1024).unwrap();
        assert_eq!(buf.len(), 20 * 1024);
        assert_eq!(buf.capacity(), 32 * 1024);
        buf.as_mut_slice().fill(9);
        assert_eq!(buf.as_slice()[0], 9);
        drop(buf);
        let stats = pool.stats();
        assert_eq!(stats.retained_bytes, 32 * 1024);
        let buf2 = pool.get(20 * 1024).unwrap();
        assert_eq!(pool.stats().hits, 1);
        drop(buf2);
        pool.purge(MemoryTier::Critical);
        assert_eq!(pool.stats().retained_bytes, 0);
        assert_eq!(pool.stats().live_buffers, 0);
    }

    #[test]
    fn warn_caps_slack_at_two_mib() {
        let pool = MmapBufferPool::new_shared(account());
        drop(pool.get(4 * 1024 * 1024).unwrap());
        assert_eq!(pool.stats().retained_bytes, 4 * 1024 * 1024);
        pool.purge(MemoryTier::Warn);
        assert_eq!(pool.stats().retained_bytes, 0);
    }

    #[test]
    fn budget_refusal_is_typed() {
        let account = account();
        account.set_limits(16 * 1024, 16 * 1024);
        let pool = MmapBufferPool::new_shared(account);
        let err = pool.get(32 * 1024).unwrap_err();
        assert_eq!(err.code(), "E_MEM_BUDGET");
        assert_eq!(pool.stats().live_buffers, 0);
    }

    #[test]
    fn dedicated_buffer_above_the_largest_class() {
        let pool = MmapBufferPool::new_shared(account());
        let cap = 33 * 1024 * 1024;
        let mut buf = pool.get(cap).unwrap();
        assert_eq!(buf.capacity(), cap);
        buf.as_mut_slice()[cap - 1] = 1;
        drop(buf);
        assert_eq!(pool.stats().retained_bytes, 0);
    }

    #[test]
    fn raw_path_charges_the_caller_account() {
        let pool_account = account();
        pool_account.set_limits(usize::MAX, 1024 * 1024);
        let pool = MmapBufferPool::new_shared(pool_account.clone());
        let caller = MemoryAccount::new(AccountId::QuickJs(1));
        let raw = pool.get_raw(32 * 1024, &caller).unwrap();
        assert_eq!(caller.live_bytes(), 32 * 1024);
        assert_eq!(raw.cap(), 32 * 1024);
        drop(raw);
        assert_eq!(caller.live_bytes(), 0);
        assert_eq!(pool.stats().retained_bytes, 0);
    }

    #[test]
    fn raw_hit_transfers_the_pool_charge() {
        let pool = MmapBufferPool::new_shared(account());
        drop(pool.get(32 * 1024).unwrap());
        assert_eq!(pool.stats().retained_bytes, 32 * 1024);
        let caller = MemoryAccount::new(AccountId::QuickJs(2));
        let raw = pool.get_raw(32 * 1024, &caller).unwrap();
        assert_eq!(caller.live_bytes(), 32 * 1024);
        assert_eq!(pool.stats().retained_bytes, 0);
        drop(raw);
        assert_eq!(caller.live_bytes(), 0);
    }

    #[test]
    fn raw_parts_release_unmaps_and_uncharges() {
        let pool = MmapBufferPool::new_shared(account());
        let caller = MemoryAccount::new(AccountId::QuickJs(3));
        let raw = pool.get_raw(64 * 1024, &caller).unwrap();
        let (ptr, cap, _class) = raw.into_region_parts();
        assert_eq!(caller.live_bytes(), cap);
        unsafe {
            pool.release_raw(ptr, cap, &caller);
        }
        assert_eq!(caller.live_bytes(), 0);
        assert_eq!(pool.stats().live_buffers, 0);
    }

    #[test]
    fn raw_miss_rounds_to_page_instead_of_next_power_of_two() {
        let pool = MmapBufferPool::new_shared(account());
        let caller = MemoryAccount::new(AccountId::QuickJs(4));
        let req = 16 * 1024 * 1024 + 64;
        let raw = pool.get_raw(req, &caller).unwrap();
        assert_eq!(raw.cap(), round_to_page(req));
        assert!(raw.cap() < 17 * 1024 * 1024);
        assert_eq!(caller.live_bytes(), raw.cap());
        drop(raw);
        assert_eq!(caller.live_bytes(), 0);
    }

    #[test]
    fn global_pool_is_singleton() {
        let a = MmapBufferPool::global();
        let b = MmapBufferPool::global();
        assert!(Arc::ptr_eq(&a, &b));
    }
}
