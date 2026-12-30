// A2 — phase/frame bump arenas.
//
// A `SofuuArena` owns one or more `Region` chunks and bumps an offset inside
// the current chunk. `reset` is O(1) for the warm chunk; overflow chunks are
// unmapped. `purge` (called from the pressure path) only ever touches unused
// memory, so live `ArenaBuf` slices stay valid.

use crate::account::{register_purge_sink, MemoryAccount, MemoryTier};
use crate::error::AllocError;
use crate::os_vm::{page_size, Region};
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaMode {
    /// Keep the first (warm) chunk across `reset`, unmap the rest.
    RetainOneChunk,
    /// Release every chunk on `reset` / `Drop` / pressure.
    DropAll,
}

/// A bump-allocated slice. It borrows the arena for its lifetime, so the
/// arena cannot be reset or dropped while the slice is alive. Multiple
/// buffers may be alive at once.
pub struct ArenaBuf<'a> {
    ptr: NonNull<u8>,
    len: usize,
    _borrow: PhantomData<&'a mut [u8]>,
}

impl ArenaBuf<'_> {
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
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

impl std::ops::Deref for ArenaBuf<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for ArenaBuf<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl std::fmt::Debug for ArenaBuf<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ArenaBuf({} bytes)", self.len)
    }
}

struct Chunk {
    region: Region,
    /// Account charge for the whole chunk; released when the chunk drops.
    _charge: crate::account::Reservation,
    used: usize,
    /// Bytes currently committed (Windows needs an explicit recommit after a
    /// tail decommit; Unix `madvise` keeps the mapping accessible).
    committed: usize,
}

impl Chunk {
    fn ensure_committed(&mut self, end: usize) -> Result<(), AllocError> {
        if end <= self.committed {
            return Ok(());
        }
        let page = page_size();
        let to = end
            .checked_add(page - 1)
            .map(|v| v & !(page - 1))
            .ok_or(AllocError::InvalidLayout {
                size: end,
                align: page,
            })?
            .min(self.region.len());
        if to > self.committed {
            self.region
                .commit_range(self.committed, to - self.committed)?;
            self.committed = to;
        }
        Ok(())
    }
}

struct ArenaState {
    chunks: Vec<Chunk>,
    current: Option<usize>,
    used_bytes: usize,
}

pub struct SofuuArena {
    chunk_size: usize,
    align: usize,
    mode: ArenaMode,
    account: Arc<MemoryAccount>,
    state: Mutex<ArenaState>,
}

impl SofuuArena {
    pub fn new(chunk_size: usize, mode: ArenaMode, account: Arc<MemoryAccount>) -> Self {
        let chunk_size = chunk_size.max(page_size());
        let align = page_size();
        Self {
            chunk_size,
            align,
            mode,
            account,
            state: Mutex::new(ArenaState {
                chunks: Vec::new(),
                current: None,
                used_bytes: 0,
            }),
        }
    }

    /// Create an arena and register it with the global purge dispatch.
    pub fn new_shared(
        chunk_size: usize,
        mode: ArenaMode,
        account: Arc<MemoryAccount>,
    ) -> Arc<Self> {
        let arena = Arc::new(Self::new(chunk_size, mode, account));
        let weak = Arc::downgrade(&arena);
        register_purge_sink(Arc::new(move |tier| {
            if let Some(arena) = weak.upgrade() {
                arena.purge(tier);
            }
        }));
        arena
    }

    pub fn account(&self) -> &Arc<MemoryAccount> {
        &self.account
    }

    pub fn mode(&self) -> ArenaMode {
        self.mode
    }

    pub fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Allocate `size` bytes aligned to `align`. The returned buffer is valid
    /// until the arena is reset or dropped.
    pub fn alloc(&self, size: usize, align: usize) -> Result<ArenaBuf<'_>, AllocError> {
        self.alloc_inner(size, align, false)
    }

    /// Same as `alloc`, but zero-fills before returning. Reused chunks are
    /// not guaranteed zero, so this is the only way to get fresh zeroes.
    pub fn alloc_zeroed(&self, size: usize, align: usize) -> Result<ArenaBuf<'_>, AllocError> {
        self.alloc_inner(size, align, true)
    }

    fn alloc_inner(
        &self,
        size: usize,
        align: usize,
        zeroed: bool,
    ) -> Result<ArenaBuf<'_>, AllocError> {
        if size == 0 {
            return Ok(ArenaBuf {
                ptr: NonNull::dangling(),
                len: 0,
                _borrow: PhantomData,
            });
        }
        if !align.is_power_of_two() {
            return Err(AllocError::InvalidLayout { size, align });
        }
        let align = align.max(16);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(idx) = state.current {
            if let Some(off) = fit(&state.chunks[idx], size, align) {
                state.chunks[idx].ensure_committed(off + size)?;
                state.chunks[idx].used = off + size;
                let buf = self.buf(&state.chunks[idx], off, size, zeroed);
                state.used_bytes += size;
                return Ok(buf);
            }
        }
        // New chunk. A request larger than the default chunk gets a
        // dedicated chunk sized to the request.
        let page = page_size();
        let want = self.chunk_size.max(
            size.checked_add(align)
                .ok_or(AllocError::InvalidLayout { size, align })?,
        );
        let len = want
            .checked_add(page - 1)
            .map(|v| v & !(page - 1))
            .ok_or(AllocError::InvalidLayout { size, align })?;
        let charge = self.account.try_reserve(len)?;
        let region = Region::reserve_runtime(len, align.max(self.align), "sofuu:arena")?;
        let committed = region.len();
        let chunk = Chunk {
            region,
            _charge: charge,
            used: 0,
            committed,
        };
        let off = fit(&chunk, size, align)
            .ok_or(AllocError::InvalidLayout { size, align })?;
        state.chunks.push(chunk);
        let idx = state.chunks.len() - 1;
        state.current = Some(idx);
        state.chunks[idx].used = off + size;
        let buf = self.buf(&state.chunks[idx], off, size, zeroed);
        state.used_bytes += size;
        Ok(buf)
    }

    fn buf<'a>(&'a self, chunk: &Chunk, off: usize, size: usize, zeroed: bool) -> ArenaBuf<'a> {
        let ptr = unsafe { chunk.region.ptr().add(off) };
        if zeroed {
            unsafe {
                std::ptr::write_bytes(ptr, 0, size);
            }
        }
        // SAFETY: `off + size <= region.len()` by construction.
        ArenaBuf {
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            len: size,
            _borrow: PhantomData,
        }
    }

    /// Reset the bump pointer. `RetainOneChunk` keeps the first chunk mapped
    /// (warm, pages stay resident); `DropAll` releases every chunk.
    pub fn reset(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        match self.mode {
            ArenaMode::RetainOneChunk => {
                state.chunks.truncate(1);
            }
            ArenaMode::DropAll => state.chunks.clear(),
        }
        for chunk in &mut state.chunks {
            chunk.used = 0;
        }
        state.current = if state.chunks.is_empty() {
            None
        } else {
            Some(0)
        };
        state.used_bytes = 0;
    }

    /// Reset through a shared reference for `Arc<SofuuArena>` owners that
    /// register the arena with the global purge dispatch (`new_shared`).
    ///
    /// # Safety
    /// No `ArenaBuf` from this arena may still be live; resetting moves the
    /// bump pointer back over any live buffer.
    pub unsafe fn reset_shared(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match self.mode {
            ArenaMode::RetainOneChunk => {
                state.chunks.truncate(1);
            }
            ArenaMode::DropAll => state.chunks.clear(),
        }
        for chunk in &mut state.chunks {
            chunk.used = 0;
        }
        state.current = if state.chunks.is_empty() {
            None
        } else {
            Some(0)
        };
        state.used_bytes = 0;
    }

    /// Reset and return pages to the OS. `RetainOneChunk` keeps the mapping
    /// but decommits its pages; `DropAll` releases everything.
    pub fn reset_decommit(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        for chunk in &mut state.chunks {
            let _ = chunk.region.decommit_all();
            chunk.used = 0;
            chunk.committed = 0;
        }
        if self.mode == ArenaMode::DropAll || !crate::mode().vm_decommit() {
            state.chunks.clear();
            state.current = None;
        } else {
            state.current = if state.chunks.is_empty() {
                None
            } else {
                Some(0)
            };
        }
        state.used_bytes = 0;
    }

    /// Pressure purge. Only unused memory is touched:
    /// - `Warn`: release entirely-unused overflow chunks.
    /// - `Critical`: also decommit the unused tail of the current chunk.
    ///
    /// Never decommits `used` bytes, so live `ArenaBuf`s stay valid.
    pub fn purge(&self, tier: MemoryTier) {
        if tier == MemoryTier::Normal {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let current = state.current;
        if tier == MemoryTier::Critical {
            if let Some(idx) = current {
                let page = page_size();
                let used = state.chunks[idx].used;
                let used_pages = used.div_ceil(page) * page;
                let len = state.chunks[idx].region.len();
                if used_pages < len {
                    if state.chunks[idx].region.decommit_range(used_pages, len - used_pages).is_ok() {
                        state.chunks[idx].committed = used_pages;
                    }
                }
                state.used_bytes = used;
            }
        }
        // Drop empty overflow chunks (all modes; DropAll also drops the warm
        // chunk under Critical).
        let mut idx = 0;
        while idx < state.chunks.len() {
            let empty = state.chunks[idx].used == 0;
            let is_current = current == Some(idx);
            let drop = empty
                && (!is_current || self.mode == ArenaMode::DropAll || tier == MemoryTier::Critical);
            if drop {
                state.chunks.remove(idx);
                if let Some(cur) = state.current {
                    if idx < cur {
                        state.current = Some(cur - 1);
                    } else if idx == cur {
                        state.current = None;
                    }
                }
            } else {
                idx += 1;
            }
        }
        if state.current.is_none() && !state.chunks.is_empty() {
            state.current = Some(state.chunks.len() - 1);
        }
        state.used_bytes = state.chunks.iter().map(|c| c.used).sum();
    }

    /// Committed bytes across all chunks.
    pub fn committed_bytes(&self) -> usize {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.chunks.iter().map(|c| c.region.len()).sum()
    }

    pub fn used_bytes(&self) -> usize {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.used_bytes
    }

    pub fn chunk_count(&self) -> usize {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.chunks.len()
    }
}

fn fit(chunk: &Chunk, size: usize, align: usize) -> Option<usize> {
    let base = chunk.region.ptr() as usize;
    let start = base.checked_add(chunk.used)?;
    let aligned = start.checked_add(align - 1)? & !(align - 1);
    let end = aligned.checked_add(size)?;
    if end <= base + chunk.region.len() {
        Some(aligned - base)
    } else {
        None
    }
}

impl std::fmt::Debug for SofuuArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "SofuuArena(mode={:?}, chunks={}, committed={}, used={})",
            self.mode,
            self.chunk_count(),
            self.committed_bytes(),
            self.used_bytes()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::account::AccountId;

    fn account() -> Arc<MemoryAccount> {
        MemoryAccount::new(AccountId::Emu)
    }

    #[test]
    fn bump_allocates_aligned_non_overlapping_buffers() {
        let arena = SofuuArena::new(64 * 1024, ArenaMode::RetainOneChunk, account());
        let mut a = arena.alloc(64, 64).unwrap();
        let mut b = arena.alloc(64, 64).unwrap();
        assert_eq!(a.ptr() as usize % 64, 0);
        assert_eq!(b.ptr() as usize % 64, 0);
        assert_ne!(a.ptr(), b.ptr());
        a.as_mut_slice().fill(0xAA);
        b.as_mut_slice().fill(0xBB);
        assert_eq!(a.as_slice(), &[0xAA; 64]);
        assert_eq!(b.as_slice(), &[0xBB; 64]);
        assert_eq!(arena.used_bytes(), 128);
        assert_eq!(arena.chunk_count(), 1);
    }

    #[test]
    fn large_request_gets_its_own_chunk() {
        let arena = SofuuArena::new(16 * 1024, ArenaMode::DropAll, account());
        let _a = arena.alloc(64, 8).unwrap();
        let _b = arena.alloc(200 * 1024, 8).unwrap();
        assert_eq!(arena.chunk_count(), 2);
        assert!(arena.committed_bytes() >= 200 * 1024);
    }

    #[test]
    fn retain_one_chunk_reset_keeps_warm_chunk() {
        let mut arena = SofuuArena::new(16 * 1024, ArenaMode::RetainOneChunk, account());
        {
            let _a = arena.alloc(64, 8).unwrap();
            let _b = arena.alloc(200 * 1024, 8).unwrap();
            assert_eq!(arena.chunk_count(), 2);
        }
        arena.reset();
        assert_eq!(arena.chunk_count(), 1);
        assert_eq!(arena.used_bytes(), 0);
        let _c = arena.alloc(32, 8).unwrap();
        assert_eq!(arena.used_bytes(), 32);
    }

    #[test]
    fn drop_all_reset_releases_everything() {
        let mut arena = SofuuArena::new(16 * 1024, ArenaMode::DropAll, account());
        {
            let _a = arena.alloc(64, 8).unwrap();
        }
        assert_eq!(arena.chunk_count(), 1);
        arena.reset();
        assert_eq!(arena.chunk_count(), 0);
        assert_eq!(arena.used_bytes(), 0);
    }

    #[test]
    fn reset_decommit_follows_allocator_mode_and_zeroes_on_reuse() {
        let mut arena = SofuuArena::new(16 * 1024, ArenaMode::RetainOneChunk, account());
        {
            let mut a = arena.alloc(64, 8).unwrap();
            a.as_mut_slice().fill(0x7F);
        }
        arena.reset_decommit();
        assert_eq!(arena.chunk_count(), usize::from(crate::mode().vm_decommit()));
        let a = arena.alloc_zeroed(64, 8).unwrap();
        assert_eq!(a.as_slice(), &[0u8; 64]);
    }

    #[test]
    fn hard_limit_refuses_the_chunk_before_mapping() {
        let account = account();
        account.set_limits(4096, 8192);
        let arena = SofuuArena::new(64 * 1024, ArenaMode::RetainOneChunk, account.clone());
        let err = arena.alloc(64, 8).unwrap_err();
        assert_eq!(err.code(), "E_MEM_BUDGET");
        assert_eq!(arena.chunk_count(), 0);
        assert_eq!(account.live_bytes(), 0);
    }

    #[test]
    fn zero_size_is_an_empty_buffer() {
        let arena = SofuuArena::new(4096, ArenaMode::DropAll, account());
        let a = arena.alloc(0, 1).unwrap();
        assert!(a.is_empty());
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.chunk_count(), 0);
    }

    #[test]
    fn bad_alignment_is_rejected() {
        let arena = SofuuArena::new(4096, ArenaMode::DropAll, account());
        assert!(matches!(
            arena.alloc(8, 3),
            Err(AllocError::InvalidLayout { .. })
        ));
    }

    #[test]
    fn purge_critical_never_touches_live_buffers() {
        let arena = SofuuArena::new_shared(16 * 1024, ArenaMode::RetainOneChunk, account());
        let mut live = arena.alloc(128, 16).unwrap();
        live.as_mut_slice().fill(3);
        {
            let _spare = arena.alloc(200 * 1024, 16).unwrap();
        }
        arena.purge(MemoryTier::Critical);
        assert_eq!(live.as_slice(), &[3u8; 128]);
    }

    #[test]
    fn registering_reaches_global_purge() {
        let arena = SofuuArena::new_shared(16 * 1024, ArenaMode::DropAll, account());
        {
            let _a = arena.alloc(64, 8).unwrap();
        }
        // Return the bump pointer without releasing the chunk, then let the
        // global purge sink drop the now-empty chunk. A Weak sink reference
        // prevents Arc::get_mut, so adjust the test-visible state directly.
        {
            let mut state = arena.state.lock().unwrap();
            state.chunks[0].used = 0;
            state.used_bytes = 0;
        }
        assert_eq!(arena.chunk_count(), 1);
        crate::account::purge(MemoryTier::Critical);
        assert_eq!(arena.chunk_count(), 0);
    }
}
