// sofuu-alloc — whole-system memory subsystem (PLAN-SOFUU-MEMORY-ALLOCATOR-
// ARCHITECTURE.md, layers A0–A6).
//
// Design rules:
//   - Zero third-party dependencies (libc on Unix is the syscall shim, Win32
//     FFI on Windows).
//   - Fail closed: quota refusals return `AllocError::BudgetExceeded`; callers
//     turn that into a typed runtime error, never an abort.
//   - No `#[global_allocator]` in the shipped binary. `CountingAllocator`
//     (feature `counting`) and `SmallSlabAllocator` (feature `small-slab`)
//     exist for evidence gathering and are never installed here.
//   - Every decommit path returns pages to the OS with the platform's exact
//     semantics (Darwin `MADV_FREE_REUSABLE`, Linux `MADV_DONTNEED`, Windows
//     `MEM_DECOMMIT`).

#![deny(unsafe_op_in_unsafe_fn)]

mod cheap;
mod mode;
mod slots;

pub mod account;
pub mod arena;
pub mod buffer;
pub mod error;
pub mod os_vm;
pub mod pool;
pub mod scratch;
pub mod qjs;
pub mod slab;
pub mod uv;

#[cfg(feature = "counting")]
pub mod counting;
#[cfg(feature = "small-slab")]
pub mod small_slab;

pub use account::{
    global_live_bytes, global_stats, purge, register_purge_sink, AccountId, AccountPressure,
    AccountStats, MemoryAccount, MemoryTier, Reservation,
};
pub use arena::{ArenaBuf, ArenaMode, SofuuArena};
pub use error::AllocError;
pub use mode::{mode, AllocMode};
pub use os_vm::{MappedSegment, Region};
pub use pool::{MmapBufferPool, PageBuf, PoolStats};
pub use slab::SlabPool;

/// Bytes the allocator charges QuickJS/libuv per block on top of the usable
/// size. QuickJS's own `js_def_malloc` charges the same amount, so metering
/// stays comparable with `JS_ComputeMemoryUsage`.
pub const MALLOC_OVERHEAD: usize = 8;

/// Smallest allocation routed through the mmap pool. Below this, Rust uses
/// `std::alloc::System` (A6 phase 1).
pub const LARGE_THRESHOLD: usize = 16 * 1024;
