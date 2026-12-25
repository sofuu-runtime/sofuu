// sofuu-core — memory subsystem (CMA cognitive memory).
pub mod cma;
pub mod hnsw;
pub mod hnsw_dist;
/// B5.4: the recall evaluation harness (tests only — it exists to measure
/// ranking changes, not to ship).
#[cfg(test)]
pub mod recall_eval;
/// Brain Core II M0: the model-based invariant fuzz suite (the precision
/// floor every brain change is gated on).
#[cfg(test)]
pub mod invariant_test;
/// Brain Core II M2: the decay survival harness (weekly-use twins,
/// reinforcement growth caps, the DeathLedger).
#[cfg(test)]
pub mod decay_eval;

use sofuu_ffi::qjs::JSContext;
use crate::domains::Subsystem;

pub struct MemorySubsystem;

impl Subsystem for MemorySubsystem {
    fn name(&self) -> &'static str {
        "memory"
    }

    fn register_js(&self, ctx: *mut JSContext) -> Result<(), &'static str> {
        #[cfg(has_qtsq)]
        unsafe {
            /* MS3.3 (cold start): the flat memory surface is 24 KB of JS over
             * a class registration plus the adapter loader — 1.6-2.8 ms of a
             * boot whose total budget is 12 ms, paid by every `sofuu eval`
             * that never touches memory. It now loads on first read of
             * `sofuu.memory`/`.brain` (see install_lazy_drivers); the cheap
             * kv/agent/storage seams stay eager because boot-time drivers and
             * the agent namespace depend on them. */
            crate::rt::memory::mod_kv_register(ctx);
            crate::rt::memory::mod_agent_register(ctx);
            crate::rt::storage::mod_storage_register(ctx);
        }
        #[cfg(not(has_qtsq))]
        unsafe {
            #[cfg(has_sqlite)]
            crate::rt::storage_sqlite::mod_storage_register(ctx);
            crate::capabilities::mod_memory_unavailable_register(ctx);
        }
        Ok(())
    }
}
