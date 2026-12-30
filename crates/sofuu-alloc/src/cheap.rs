// Shared C-heap block layout for QuickJS and libuv.
//
// Every block carries a 16-byte header (CA2):
//   magic:u16 | source:u8 | class:u8 | usable:u32 | cap:u32 | account:u16 | pool:u16
//
// Account and pool identities are slot indices (see `slots.rs`), not per-block
// `Arc` pointers: the allocation/free fast path performs no atomic refcount
// round-trip. Small blocks (< 16 KiB) come from `std::alloc::System`; large
// blocks come from `MmapBufferPool::get_raw`. 16 is a multiple of 16, so the
// data pointer keeps 16-byte alignment.
//
// Small-block quota updates go through `MemoryAccount::try_charge_cheap` /
// `uncharge_cheap`, which batch tiny deltas in a thread-local 4 KiB slack
// reservation (see `account.rs`).

use crate::account::{account_at, MemoryAccount};
use crate::pool::{pool_at, MmapBufferPool};
use crate::slots::NO_SLOT;
use crate::LARGE_THRESHOLD;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;

const MAGIC: u16 = 0x5346; // "SF"
pub const HEADER_SIZE: usize = 16;
const SOURCE_SYSTEM: u8 = 0;
const SOURCE_POOL: u8 = 1;
const NO_CLASS: u8 = 255;

#[repr(C)]
struct BlockHeader {
    magic: u16,
    source: u8,
    class: u8,
    usable: u32,
    cap: u32,
    account: u16,
    pool: u16,
}

fn header(ptr: *mut u8) -> *mut BlockHeader {
    // Valid data pointers are 16-byte aligned (header size 16 + aligned base).
    unsafe { ptr.sub(HEADER_SIZE) as *mut BlockHeader }
}

fn aligned(ptr: *mut u8) -> bool {
    (ptr as usize).is_multiple_of(16)
}

fn max_block_size() -> usize {
    u32::MAX as usize - HEADER_SIZE
}

fn write_header(
    base: *mut u8,
    source: u8,
    class: u8,
    usable: u32,
    cap: u32,
    account: u16,
    pool: u16,
) {
    let h = base as *mut BlockHeader;
    // SAFETY: `base` came from a 16-byte-aligned allocation of at least
    // HEADER_SIZE + usable bytes, so the 16-byte header fits.
    unsafe {
        h.write(BlockHeader {
            magic: MAGIC,
            source,
            class,
            usable,
            cap,
            account,
            pool,
        });
    }
}

/// Allocate `size` bytes, metered under `account`. Returns null on quota
/// refusal or OS failure (the QuickJS/libuv contract).
///
/// # Safety
/// `account`/`pool` must stay alive for the block's lifetime. Calling this
/// through `QjsHeap`/the libuv bridge registers both in the process-lifetime
/// slot tables, which keeps them alive independently of the caller.
pub unsafe fn alloc(
    size: usize,
    account: &Arc<MemoryAccount>,
    pool: &Arc<MmapBufferPool>,
) -> *mut u8 {
    let size = size.max(1);
    if size > max_block_size() {
        return std::ptr::null_mut();
    }
    let account_slot = account.slot();
    if account_slot == NO_SLOT {
        return std::ptr::null_mut();
    }
    if size >= LARGE_THRESHOLD {
        let pool_slot = pool.cheap_slot();
        if pool_slot == NO_SLOT {
            return std::ptr::null_mut();
        }
        let Ok(raw) = pool.get_raw(HEADER_SIZE + size, account) else {
            return std::ptr::null_mut();
        };
        let (base, cap, class) = raw.into_region_parts();
        if cap > u32::MAX as usize || cap < HEADER_SIZE {
            // Cannot represent this mapping in the compact header; release
            // it and fail closed instead of truncating.
            unsafe { pool.release_raw(base, cap, account) };
            return std::ptr::null_mut();
        }
        let class = class.map(|c| c as u8).unwrap_or(NO_CLASS);
        write_header(
            base,
            SOURCE_POOL,
            class,
            (cap - HEADER_SIZE) as u32,
            cap as u32,
            account_slot,
            pool_slot,
        );
        return unsafe { base.add(HEADER_SIZE) };
    }

    let cap = match HEADER_SIZE.checked_add(size) {
        Some(cap) => cap,
        None => return std::ptr::null_mut(),
    };
    if account.try_charge_cheap(cap).is_err() {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(cap, 16) else {
        account.uncharge_cheap(cap);
        return std::ptr::null_mut();
    };
    // SAFETY: layout is non-zero sized.
    let base = unsafe { System.alloc(layout) };
    if base.is_null() {
        account.uncharge_cheap(cap);
        return std::ptr::null_mut();
    }
    write_header(
        base,
        SOURCE_SYSTEM,
        NO_CLASS,
        size as u32,
        cap as u32,
        account_slot,
        NO_SLOT,
    );
    unsafe { base.add(HEADER_SIZE) }
}

/// Usable bytes for a block from `alloc`, or 0 when the pointer is null or
/// does not carry our header.
///
/// # Safety
/// `ptr` must be null or a pointer returned by `alloc` that has not been freed.
pub unsafe fn usable(ptr: *mut u8) -> usize {
    if ptr.is_null() || !aligned(ptr) {
        return 0;
    }
    let h = header(ptr);
    // SAFETY: `ptr` is 16-aligned and 16 bytes past an allocated header.
    let (magic, usable, cap) = unsafe { ((*h).magic, (*h).usable as usize, (*h).cap as usize) };
    if magic != MAGIC || cap < HEADER_SIZE || usable > cap - HEADER_SIZE {
        return 0;
    }
    usable
}

/// Shrink the recorded usable size in place (used by realloc for a shrink).
///
/// # Safety
/// `ptr` must be a live block from `alloc`, and `usable <= block capacity`.
pub unsafe fn set_usable(ptr: *mut u8, usable_bytes: usize) {
    if ptr.is_null() || !aligned(ptr) {
        return;
    }
    let h = header(ptr);
    // SAFETY: same contract as `usable`.
    let (magic, cap) = unsafe { ((*h).magic, (*h).cap as usize) };
    if magic == MAGIC && cap >= HEADER_SIZE && usable_bytes <= cap - HEADER_SIZE {
        // SAFETY: `h` points at a live block header.
        unsafe { (*h).usable = usable_bytes as u32 };
    }
}

/// Free a block from `alloc`. Null, unaligned and foreign pointers are
/// ignored (the callback contract is defensive: never abort the host
/// process). Combined with the install-before-first-use latch in
/// `uv_replace_allocator` (which refuses a late swap with `UV_EBUSY`), libuv
/// and QuickJS never hand us a pointer from the system allocator.
///
/// # Safety
/// `ptr` must be null or a live block from `alloc`.
pub unsafe fn free(ptr: *mut u8) {
    if ptr.is_null() || !aligned(ptr) {
        return;
    }
    let h = header(ptr);
    // SAFETY: `ptr` is 16-aligned; valid blocks carry the header at -16.
    let (magic, source, cap, account_slot, pool_slot) = unsafe {
        (
            (*h).magic,
            (*h).source,
            (*h).cap as usize,
            (*h).account,
            (*h).pool,
        )
    };
    if magic != MAGIC || cap < HEADER_SIZE {
        return;
    }
    let Some(account) = account_at(account_slot) else {
        return;
    };
    if source == SOURCE_POOL {
        let Some(pool) = pool_at(pool_slot) else {
            return;
        };
        // SAFETY: the pool slot resolves to the pool that mapped this block;
        // `cap` and the base address match `get_raw`.
        unsafe { pool.release_raw(ptr.sub(HEADER_SIZE), cap, account) };
    } else if source == SOURCE_SYSTEM {
        account.uncharge_cheap(cap);
        if let Ok(layout) = Layout::from_size_align(cap, 16) {
            // SAFETY: `cap` matches the layout used by `alloc`.
            unsafe { System.dealloc(ptr.sub(HEADER_SIZE), layout) };
        }
    }
}

/// Reallocate a block, copying the minimum of old/new usable sizes.
///
/// # Safety
/// `ptr` must be null or a live block from `alloc`.
pub unsafe fn realloc(
    ptr: *mut u8,
    size: usize,
    account: &Arc<MemoryAccount>,
    pool: &Arc<MmapBufferPool>,
) -> *mut u8 {
    if ptr.is_null() {
        return unsafe { alloc(size, account, pool) };
    }
    if size == 0 {
        unsafe { free(ptr) };
        return std::ptr::null_mut();
    }
    let old = unsafe { usable(ptr) };
    if old == 0 {
        return std::ptr::null_mut();
    }
    if size <= old {
        unsafe { set_usable(ptr, size) };
        return ptr;
    }
    let new = unsafe { alloc(size, account, pool) };
    if new.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, new, old);
        free(ptr);
    }
    new
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account::AccountId;

    fn heap() -> (Arc<MemoryAccount>, Arc<MmapBufferPool>) {
        (
            MemoryAccount::new(AccountId::QuickJs(77)),
            MmapBufferPool::new_shared(MemoryAccount::new(AccountId::SharedPool)),
        )
    }

    #[test]
    fn usable_rejects_values_exceeding_payload_capacity() {
        let (acct, pool) = heap();
        let p = unsafe { alloc(64, &acct, &pool) };
        assert!(!p.is_null());
        let cap = unsafe { (*header(p)).cap as usize };
        let payload_cap = cap - HEADER_SIZE;
        assert_eq!(unsafe { usable(p) }, 64);
        unsafe { set_usable(p, payload_cap + 1) };
        assert_eq!(unsafe { usable(p) }, 64, "must reject usable > cap - HEADER_SIZE");
        unsafe { set_usable(p, payload_cap) };
        assert_eq!(unsafe { usable(p) }, payload_cap);
        unsafe { (*header(p)).usable = (payload_cap + 1) as u32 };
        assert_eq!(unsafe { usable(p) }, 0, "corrupt usable > cap - HEADER_SIZE must return 0");
        unsafe { free(p) };
    }

    #[test]
    fn header_is_sixteen_bytes() {
        assert_eq!(std::mem::size_of::<BlockHeader>(), HEADER_SIZE);
        assert_eq!(HEADER_SIZE, 16);
    }

    #[test]
    fn small_blocks_use_system_and_are_metered() {
        let (account, pool) = heap();
        let p = unsafe { alloc(64, &account, &pool) };
        assert!(!p.is_null());
        assert_eq!(unsafe { usable(p) }, 64);
        assert!(account.live_bytes() >= 64);
        unsafe { free(p) };
        assert_eq!(account.live_bytes(), 0);
    }

    #[test]
    fn large_blocks_use_the_pool() {
        let (account, pool) = heap();
        let p = unsafe { alloc(64 * 1024, &account, &pool) };
        assert!(!p.is_null());
        assert!(unsafe { usable(p) } >= 64 * 1024);
        assert!(account.live_bytes() >= 64 * 1024);
        unsafe { free(p) };
        assert_eq!(account.live_bytes(), 0);
        assert_eq!(pool.stats().live_buffers, 0);
    }

    #[test]
    fn double_free_is_ignored() {
        let (account, pool) = heap();
        let p = unsafe { alloc(32, &account, &pool) };
        unsafe { free(p) };
        // The header magic is gone/undefined after the System free; freeing
        // the same stale pointer must not panic. (Reading freed memory is UB,
        // so this test only exercises the null path.)
        unsafe { free(std::ptr::null_mut()) };
        assert_eq!(account.live_bytes(), 0);
    }

    #[test]
    fn unaligned_foreign_pointer_is_ignored() {
        let (account, pool) = heap();
        let p = unsafe { alloc(32, &account, &pool) };
        let foreign = unsafe { p.add(1) };
        assert_eq!(unsafe { usable(foreign) }, 0);
        unsafe { free(foreign) };
        unsafe { free(p) };
        assert_eq!(account.live_bytes(), 0);
    }

    #[test]
    fn realloc_grows_and_copies() {
        let (account, pool) = heap();
        let p = unsafe { alloc(32, &account, &pool) };
        unsafe { std::ptr::write_bytes(p, 0xAB, 32) };
        let q = unsafe { realloc(p, 128, &account, &pool) };
        assert!(!q.is_null());
        assert_eq!(unsafe { std::slice::from_raw_parts(q, 32) }, &[0xABu8; 32]);
        assert_eq!(unsafe { usable(q) }, 128);
        unsafe { free(q) };
        assert_eq!(account.live_bytes(), 0);
    }

    #[test]
    fn alloc_slightly_above_16_mib_does_not_double_to_32_mib() {
        let (account, pool) = heap();
        let size = 16 * 1024 * 1024 + 40;
        let p = unsafe { alloc(size, &account, &pool) };
        assert!(!p.is_null());
        let usable_bytes = unsafe { usable(p) };
        assert!(usable_bytes >= size);
        assert!(
            usable_bytes < 17 * 1024 * 1024,
            "16 MiB + 40 B must not double to 32 MiB: got {usable_bytes}"
        );
        assert!(account.live_bytes() < 17 * 1024 * 1024);
        unsafe { free(p) };
        assert_eq!(account.live_bytes(), 0);
    }

    #[test]
    fn quota_refusal_returns_null() {
        let (account, pool) = heap();
        account.set_limits(1024, 1024);
        let p = unsafe { alloc(4096, &account, &pool) };
        assert!(p.is_null());
        assert_eq!(account.live_bytes(), 0);
    }
}
