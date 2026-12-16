// Aligned buffer helpers built on the A4 pool.
//
// `PageBuf` is page-aligned, so it satisfies the 64-byte SIMD alignment that
// `rt/zerocopy.rs` needs without a separate allocator. Small buffers (< 16
// KiB) intentionally keep `std::alloc::System`; the pool is for large
// transient buffers and zero-copy transfers.

use crate::account::AccountId;
use crate::error::AllocError;
use crate::pool::{MmapBufferPool, PageBuf};
use std::sync::Arc;

/// Process-wide pool used by the zero-copy bridge.
pub fn shared_pool() -> Arc<MmapBufferPool> {
    MmapBufferPool::global()
}

/// Allocate a page-aligned buffer of at least `size` bytes from the shared
/// pool. The returned `PageBuf` recycles into the pool on drop, subject to the
/// current pressure tier's slack cap.
pub fn page_aligned(size: usize) -> Result<PageBuf, AllocError> {
    shared_pool().get(size)
}

/// Confirm the allocator the pool uses for its own accounting. Kept public so
/// diagnostics can distinguish the shared pool from a subsystem pool.
pub fn shared_account() -> Arc<crate::account::MemoryAccount> {
    crate::account::MemoryAccount::global(AccountId::SharedPool)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_buffer_is_at_least_64_byte_aligned() {
        let buf = page_aligned(20 * 1024).unwrap();
        assert_eq!(buf.ptr() as usize % 64, 0);
        assert_eq!(buf.len(), 20 * 1024);
    }
}
