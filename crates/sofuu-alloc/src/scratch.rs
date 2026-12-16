// CA4 — retained per-thread scratch arenas for subsystem transients.
//
// One arena per (account) thread-local slot. The arena is created with
// `new_shared` so `sofuu_alloc::purge(Warn|Critical)` decommits its unused
// chunks, and it is reset at the start of the next use (O(1) for the warm
// chunk). `with_scratch` scopes for the same account on one thread must not
// nest.

use crate::account::{AccountId, MemoryAccount};
use crate::arena::{ArenaMode, SofuuArena};
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    static ARENAS: RefCell<Vec<(AccountId, Arc<SofuuArena>)>> =
        const { RefCell::new(Vec::new()) };
}

/// Run `f` with a reset retained scratch arena for `account`.
pub fn with_scratch<R>(account: AccountId, chunk_size: usize, f: impl FnOnce(&SofuuArena) -> R) -> R {
    let arena = ARENAS.with(|cell| {
        let mut v = cell.borrow_mut();
        if let Some(pos) = v.iter().position(|(a, _)| *a == account) {
            return v[pos].1.clone();
        }
        let arena = SofuuArena::new_shared(
            chunk_size.max(4096),
            ArenaMode::RetainOneChunk,
            MemoryAccount::global(account),
        );
        v.push((account, arena.clone()));
        arena
    });
    // SAFETY: the previous non-nested scope for this account returned, so no
    // ArenaBuf from this arena is live.
    unsafe { arena.reset_shared() };
    f(&arena)
}
