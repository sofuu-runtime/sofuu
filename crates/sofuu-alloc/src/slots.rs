// Lock-free lookup slot table for the C-heap header bridge (CA2).
//
// The 16-byte header carries a `u16` account slot and a `u16` pool slot
// instead of per-block `Arc` pointers, so a small block no longer pays an
// `Arc::clone`/`from_raw` round-trip on alloc/free. Registration happens once
// (at account/pool creation or first large allocation under a mutex); lookups
// read a fixed table of stable chunk pointers with no lock and no refcount.
//
// Slots are never reclaimed: the tables hold one strong `Arc` per entry for
// the process lifetime. Accounts and pools are process-lifetime objects in
// production (global account registry / `MmapBufferPool::global`), so the
// bounded table matches their real lifetime instead of adding an atomic on
// every C-heap block.

use std::any::Any;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex};

const CHUNK_BITS: usize = 10;
const CHUNK: usize = 1 << CHUNK_BITS;
const CHUNK_COUNT: usize = 64; // 65,536 slots; u16::MAX is the invalid sentinel
const MAX_SLOTS: usize = u16::MAX as usize;

pub(crate) const NO_SLOT: u16 = u16::MAX;

type Chunk = [AtomicPtr<u8>; CHUNK];

pub struct SlotTable {
    chunks: [AtomicPtr<Chunk>; CHUNK_COUNT],
    refs: Mutex<Vec<Arc<dyn Any + Send + Sync>>>,
}

impl SlotTable {
    pub const fn new() -> Self {
        Self {
            chunks: [const { AtomicPtr::new(ptr::null_mut()) }; CHUNK_COUNT],
            refs: Mutex::new(Vec::new()),
        }
    }

    /// Register `value` and return its slot, or `u16::MAX` when the table is
    /// full (callers fail closed instead of truncating the identity).
    pub fn insert<T: Any + Send + Sync>(&self, value: &Arc<T>) -> u16 {
        let mut refs = self.refs.lock().unwrap_or_else(|e| e.into_inner());
        let index = refs.len();
        if index >= MAX_SLOTS {
            return NO_SLOT;
        }
        let chunk_index = index >> CHUNK_BITS;
        let mut chunk = self.chunks[chunk_index].load(Ordering::Acquire);
        if chunk.is_null() {
            let boxed: Box<Chunk> =
                Box::new([const { AtomicPtr::new(ptr::null_mut()) }; CHUNK]);
            chunk = Box::into_raw(boxed);
            self.chunks[chunk_index].store(chunk, Ordering::Release);
        }
        let raw = Arc::as_ptr(value) as *mut u8;
        // SAFETY: the chunk pointer came from `Box::into_raw` above (or an
        // earlier insert) and is never freed.
        unsafe {
            (*chunk)[index & (CHUNK - 1)].store(raw, Ordering::Release);
        }
        refs.push(value.clone() as Arc<dyn Any + Send + Sync>);
        index as u16
    }

    /// Look up a slot without locking. The returned pointer stays valid for
    /// the process lifetime because the table owns a strong reference.
    pub fn get(&self, slot: u16) -> Option<*mut u8> {
        if slot == NO_SLOT {
            return None;
        }
        let index = slot as usize;
        let chunk = self.chunks[index >> CHUNK_BITS].load(Ordering::Acquire);
        if chunk.is_null() {
            return None;
        }
        // SAFETY: `chunk` is a leaked `Box<Chunk>` created by `insert`.
        let raw = unsafe { (*chunk)[index & (CHUNK - 1)].load(Ordering::Acquire) };
        if raw.is_null() {
            None
        } else {
            Some(raw)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_and_get_round_trip() {
        static TABLE: SlotTable = SlotTable::new();
        let a = Arc::new(7u64);
        let b = Arc::new(9u64);
        let sa = TABLE.insert(&a);
        let sb = TABLE.insert(&b);
        assert_ne!(sa, NO_SLOT);
        assert_ne!(sb, NO_SLOT);
        assert_ne!(sa, sb);
        assert_eq!(unsafe { *(TABLE.get(sa).unwrap() as *const u64) }, 7);
        assert_eq!(unsafe { *(TABLE.get(sb).unwrap() as *const u64) }, 9);
        assert!(TABLE.get(NO_SLOT).is_none());
    }
}
