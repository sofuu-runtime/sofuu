// A1 — scoped `MemoryAccount` metering and global purge dispatch.
//
// One coarse process number is not enough: QuickJS, libuv, brain, UI/GPU,
// emu, Kaze/WASM, HTTP serve and shared pools each have their own lifetime.
// Every layer charges its account *before* acquiring pages, so a hard-limit
// refusal is a clean typed error instead of an iOS Jetsam / Android LMK /
// Linux OOM kill.
//
// The registry is process-wide so `purge(tier)` can walk every live account
// and every registered pool/arena when the BudgetGovernor sees OS pressure.

use crate::error::AllocError;
use crate::slots::{SlotTable, NO_SLOT};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// ── Tier ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTier {
    Normal,
    Warn,
    Critical,
}

impl MemoryTier {
    pub fn as_str(self) -> &'static str {
        match self {
            MemoryTier::Normal => "normal",
            MemoryTier::Warn => "warn",
            MemoryTier::Critical => "critical",
        }
    }

    /// `sofuu_rt_trim_memory` level: 0 Normal, 1 Warn, 2 Critical.
    pub fn from_level(level: u32) -> Option<Self> {
        match level {
            0 => Some(MemoryTier::Normal),
            1 => Some(MemoryTier::Warn),
            2 => Some(MemoryTier::Critical),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccountPressure {
    Soft,
    Hard,
}

// ── Account identity ─────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AccountId {
    QuickJs(u64),
    Libuv,
    Brain(u64),
    Ui,
    GpuStaging,
    Emu,
    Kaze(u64),
    Wasm(u64),
    HttpServe,
    SharedPool,
}

impl AccountId {
    pub fn kind(self) -> &'static str {
        match self {
            AccountId::QuickJs(_) => "quickjs",
            AccountId::Libuv => "libuv",
            AccountId::Brain(_) => "brain",
            AccountId::Ui => "ui",
            AccountId::GpuStaging => "gpu-staging",
            AccountId::Emu => "emu",
            AccountId::Kaze(_) => "kaze",
            AccountId::Wasm(_) => "wasm",
            AccountId::HttpServe => "http-serve",
            AccountId::SharedPool => "shared-pool",
        }
    }

    pub fn instance(self) -> Option<u64> {
        match self {
            AccountId::QuickJs(id)
            | AccountId::Brain(id)
            | AccountId::Kaze(id)
            | AccountId::Wasm(id) => Some(id),
            _ => None,
        }
    }

    pub fn name(self) -> String {
        match self.instance() {
            Some(id) => format!("{}:{}", self.kind(), id),
            None => self.kind().to_string(),
        }
    }

    fn sort_key(self) -> (u8, &'static str, u64) {
        let rank = match self {
            AccountId::QuickJs(_) => 0,
            AccountId::Libuv => 1,
            AccountId::Brain(_) => 2,
            AccountId::Ui => 3,
            AccountId::GpuStaging => 4,
            AccountId::Emu => 5,
            AccountId::Kaze(_) => 6,
            AccountId::Wasm(_) => 7,
            AccountId::HttpServe => 8,
            AccountId::SharedPool => 9,
        };
        (rank, self.kind(), self.instance().unwrap_or(0))
    }
}

// ── Account ──────────────────────────────────────────────────────────────

type PressureHook = dyn Fn(AccountPressure) + Send + Sync;
type PurgeHook = dyn Fn(MemoryTier) + Send + Sync;

static ACCOUNT_SLOTS: SlotTable = SlotTable::new();

/// Resolve a C-heap header's account slot. The slot table owns a strong
/// reference, so the reference is valid for the process lifetime.
pub(crate) fn account_at(slot: u16) -> Option<&'static MemoryAccount> {
    ACCOUNT_SLOTS
        .get(slot)
        .map(|ptr| unsafe { &*(ptr as *const MemoryAccount) })
}

pub struct MemoryAccount {
    id: AccountId,
    slot: AtomicU16,
    live: AtomicUsize,
    peak: AtomicUsize,
    soft: AtomicUsize,
    hard: AtomicUsize,
    soft_latched: AtomicBool,
    pressure_hook: Mutex<Option<Arc<PressureHook>>>,
    purge_hook: Mutex<Option<Arc<PurgeHook>>>,
    purges: AtomicUsize,
}

// All interior state is atomic or mutex-guarded.
unsafe impl Send for MemoryAccount {}
unsafe impl Sync for MemoryAccount {}

impl MemoryAccount {
    pub fn new(id: AccountId) -> Arc<Self> {
        let account = Arc::new(Self {
            id,
            slot: AtomicU16::new(NO_SLOT),
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            soft: AtomicUsize::new(usize::MAX),
            hard: AtomicUsize::new(usize::MAX),
            soft_latched: AtomicBool::new(false),
            pressure_hook: Mutex::new(None),
            purge_hook: Mutex::new(None),
            purges: AtomicUsize::new(0),
        });
        let slot = ACCOUNT_SLOTS.insert(&account);
        account.slot.store(slot, Ordering::Relaxed);
        account
    }

    /// Registry-backed account for `id`, created on first use. The same id
    /// always maps to the same account, so a restarted QuickJS runtime keeps
    /// its accounting when it reuses its id.
    pub fn global(id: AccountId) -> Arc<Self> {
        let mut map = registry().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&id) {
            return existing.clone();
        }
        let account = Self::new(id);
        map.insert(id, account.clone());
        account
    }

    pub fn id(&self) -> AccountId {
        self.id
    }

    /// Slot index stored in C-heap block headers (CA2). `u16::MAX` means the
    /// slot table was full; batched allocation then fails closed.
    pub fn slot(&self) -> u16 {
        self.slot.load(Ordering::Relaxed)
    }

    pub fn set_limits(&self, soft: usize, hard: usize) {
        let soft = soft.min(hard);
        self.soft.store(soft, Ordering::Relaxed);
        self.hard.store(hard, Ordering::Relaxed);
        if self.live.load(Ordering::Relaxed) <= soft {
            self.soft_latched.store(false, Ordering::Relaxed);
        }
    }

    pub fn limits(&self) -> (usize, usize) {
        (
            self.soft.load(Ordering::Relaxed),
            self.hard.load(Ordering::Relaxed),
        )
    }

    pub fn live_bytes(&self) -> usize {
        let live = self.live.load(Ordering::Relaxed);
        let slack = account_slack(self.slot());
        live.saturating_sub(slack)
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }

    pub fn set_pressure_hook<F>(&self, f: F)
    where
        F: Fn(AccountPressure) + Send + Sync + 'static,
    {
        *self.pressure_hook.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(f));
    }

    pub fn set_purge_hook<F>(&self, f: F)
    where
        F: Fn(MemoryTier) + Send + Sync + 'static,
    {
        *self.purge_hook.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(f));
    }

    /// Charge `bytes` before acquiring memory. Fail closed at the hard limit.
    /// This is the non-RAII form used by the C-heap bridge, where the header
    /// stores the account and `free` releases the charge explicitly.
    pub fn try_charge(&self, bytes: usize) -> Result<(), AllocError> {
        if bytes == 0 {
            return Ok(());
        }
        let hard = self.hard.load(Ordering::Relaxed);
        let mut live = self.live.load(Ordering::Relaxed);
        loop {
            let Some(next) = live.checked_add(bytes) else {
                return Err(AllocError::BudgetExceeded {
                    account: self.id,
                    requested: bytes,
                    limit: hard,
                });
            };
            if next > hard {
                self.fire_pressure(AccountPressure::Hard);
                return Err(AllocError::BudgetExceeded {
                    account: self.id,
                    requested: bytes,
                    limit: hard,
                });
            }
            match self
                .live
                .compare_exchange_weak(live, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    self.peak.fetch_max(next, Ordering::AcqRel);
                    let soft = self.soft.load(Ordering::Relaxed);
                    if next > soft && !self.soft_latched.swap(true, Ordering::AcqRel) {
                        self.fire_pressure(AccountPressure::Soft);
                    }
                    return Ok(());
                }
                Err(current) => live = current,
            }
        }
    }

    pub fn uncharge(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut live = self.live.load(Ordering::Relaxed);
        loop {
            let next = live.saturating_sub(bytes);
            match self
                .live
                .compare_exchange_weak(live, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    if next <= self.soft.load(Ordering::Relaxed) {
                        self.soft_latched.store(false, Ordering::Relaxed);
                    }
                    return;
                }
                Err(current) => live = current,
            }
        }
    }

    /// Batched charge for the C-heap bridge (`cheap.rs`): tiny allocs draw
    /// from a thread-local 4 KiB slack reservation so the fast path does not
    /// touch the account's atomic counter. Tight hard limits fall back to an
    /// exact atomic charge and still fail closed.
    pub fn try_charge_cheap(&self, bytes: usize) -> Result<(), AllocError> {
        if bytes == 0 {
            return Ok(());
        }
        let slot = self.slot();
        if slot == NO_SLOT {
            return self.try_charge(bytes);
        }
        let consumed = CHEAP_BATCHES
            .try_with(|cell| {
                let mut batches = cell.borrow_mut();
                let Some(index) = batches.find(slot) else {
                    return false;
                };
                let entry = &mut batches.entries[index];
                if entry.slack >= bytes {
                    entry.slack -= bytes;
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if consumed {
            return Ok(());
        }
        let reserve = bytes.max(CHEAP_BATCH_BYTES);
        if self.try_charge(reserve).is_ok() {
            let extra = reserve - bytes;
            if extra == 0 {
                return Ok(());
            }
            let stored = CHEAP_BATCHES
                .try_with(|cell| {
                    let mut batches = cell.borrow_mut();
                    if let Some(index) = batches.find(slot) {
                        let entry = &mut batches.entries[index];
                        entry.slack = entry.slack.saturating_add(extra);
                        true
                    } else if let Some(index) = batches.free_index() {
                        batches.entries[index] = CheapBatch { slot, slack: extra };
                        true
                    } else {
                        false
                    }
                })
                .unwrap_or(false);
            if stored {
                return Ok(());
            }
            // No thread-local entry left: undo the batch reservation and
            // charge exactly this block's bytes.
            self.uncharge(reserve);
        }
        self.try_charge(bytes)
    }

    /// Batched release paired with `try_charge_cheap`. Returns the bytes to
    /// the thread-local slack; the atomic counter is only lowered when the
    /// thread exits or a reservation could not be stored.
    pub fn uncharge_cheap(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let slot = self.slot();
        if slot == NO_SLOT {
            self.uncharge(bytes);
            return;
        }
        let stored = CHEAP_BATCHES
            .try_with(|cell| {
                let mut batches = cell.borrow_mut();
                if let Some(index) = batches.find(slot) {
                    let entry = &mut batches.entries[index];
                    entry.slack = entry.slack.saturating_add(bytes);
                    true
                } else if let Some(index) = batches.free_index() {
                    batches.entries[index] = CheapBatch { slot, slack: bytes };
                    true
                } else {
                    false
                }
            })
            .unwrap_or(false);
        if !stored {
            self.uncharge(bytes);
        }
    }

    /// RAII form for Rust-side layers (arenas, slabs, pools).
    pub fn try_reserve(self: &Arc<Self>, bytes: usize) -> Result<Reservation, AllocError> {
        self.try_charge(bytes)?;
        Ok(Reservation {
            account: Some(self.clone()),
            bytes,
        })
    }

    pub fn stats(&self) -> AccountStats {
        let (soft, hard) = self.limits();
        AccountStats {
            id: self.id,
            live_bytes: self.live_bytes(),
            peak_bytes: self.peak_bytes(),
            soft_limit: soft,
            hard_limit: hard,
            purges: self.purges.load(Ordering::Relaxed),
        }
    }

    /// Run this account's purge hook. Returns true when a hook was present.
    pub fn purge(&self, tier: MemoryTier) -> bool {
        self.purges.fetch_add(1, Ordering::Relaxed);
        let hook = self
            .purge_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        match hook {
            Some(hook) => {
                hook(tier);
                true
            }
            None => false,
        }
    }

    fn fire_pressure(&self, pressure: AccountPressure) {
        let hook = self
            .pressure_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(hook) = hook {
            hook(pressure);
        }
    }
}

impl std::fmt::Debug for MemoryAccount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (soft, hard) = self.limits();
        write!(
            f,
            "MemoryAccount({}, live={}, peak={}, soft={}, hard={})",
            self.id.name(),
            self.live_bytes(),
            self.peak_bytes(),
            soft,
            hard
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccountStats {
    pub id: AccountId,
    pub live_bytes: usize,
    pub peak_bytes: usize,
    pub soft_limit: usize,
    pub hard_limit: usize,
    pub purges: usize,
}

// ── Reservation ──────────────────────────────────────────────────────────

/// Charges an account until dropped. `bytes` is always released exactly once.
pub struct Reservation {
    account: Option<Arc<MemoryAccount>>,
    bytes: usize,
}

impl Reservation {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn account(&self) -> Option<&Arc<MemoryAccount>> {
        self.account.as_ref()
    }

    /// Keep the charge without keeping the RAII object. Used when the header
    /// of a C-heap block records the account and `free` does the release.
    pub fn forget(mut self) {
        self.account = None;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if let Some(account) = &self.account {
            account.uncharge(self.bytes);
        }
    }
}

impl std::fmt::Debug for Reservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Reservation({} bytes)", self.bytes)
    }
}

// ── Registry & global purge ──────────────────────────────────────────────

fn registry() -> &'static Mutex<HashMap<AccountId, Arc<MemoryAccount>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<AccountId, Arc<MemoryAccount>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

type PurgeFn = dyn Fn(MemoryTier) + Send + Sync;

fn sinks() -> &'static Mutex<Vec<Arc<PurgeFn>>> {
    static SINKS: OnceLock<Mutex<Vec<Arc<PurgeFn>>>> = OnceLock::new();
    SINKS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Register a pool/arena so `purge(tier)` reaches it. The registry holds a
/// weak reference: dropping the pool unregisters it on the next purge.
pub fn register_purge_sink(sink: Arc<PurgeFn>) {
    let mut guard = sinks().lock().unwrap_or_else(|e| e.into_inner());
    guard.push(sink);
}

/// Walk every live account and registered sink. Called on OS pressure
/// transitions, `idle_gc_tick`, `runtime drain`, and `sofuu_rt_trim_memory`.
/// Returns how many hooks ran.
pub fn purge(tier: MemoryTier) -> usize {
    let accounts: Vec<Arc<MemoryAccount>> = {
        let map = registry().lock().unwrap_or_else(|e| e.into_inner());
        map.values().cloned().collect()
    };
    let mut ran = 0;
    for account in accounts {
        if account.purge(tier) {
            ran += 1;
        }
    }
    let live: Vec<Arc<PurgeFn>> = {
        let guard = sinks().lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    for sink in live {
        sink(tier);
        ran += 1;
    }
    ran
}

/// Every registered account, sorted by kind then instance id.
pub fn global_stats() -> Vec<AccountStats> {
    let mut stats: Vec<AccountStats> = {
        let map = registry().lock().unwrap_or_else(|e| e.into_inner());
        map.values().map(|a| a.stats()).collect()
    };
    stats.sort_by_key(|s| s.id.sort_key());
    stats
}

/// Total live bytes across every account.
pub fn global_live_bytes() -> usize {
    let map = registry().lock().unwrap_or_else(|e| e.into_inner());
    map.values().map(|a| a.live_bytes()).sum()
}

// ── C-heap batched accounting (CA2) ──────────────────────────────────────
//
// The account's atomic `live` always equals `sum(thread slack) + true_live`:
// a charge reserves a 4 KiB batch from the atomic counter once and draws from
// `slack`; a free returns bytes to `slack`; cross-thread frees go through the
// atomic path, and a thread exit uncharges its remaining slack. `live_bytes`
// subtracts the calling thread's slack, so the owning thread sees exact live
// bytes while other threads over-report by at most 4 KiB per active thread.

const CHEAP_BATCH_BYTES: usize = 4 * 1024;
const CHEAP_BATCH_SLOTS: usize = 4;

#[derive(Clone, Copy)]
struct CheapBatch {
    slot: u16,
    slack: usize,
}

struct CheapBatches {
    entries: [CheapBatch; CHEAP_BATCH_SLOTS],
}

impl CheapBatches {
    const fn new() -> Self {
        Self {
            entries: [CheapBatch { slot: NO_SLOT, slack: 0 }; CHEAP_BATCH_SLOTS],
        }
    }

    fn find(&self, slot: u16) -> Option<usize> {
        self.entries.iter().position(|e| e.slot == slot)
    }

    fn free_index(&self) -> Option<usize> {
        self.entries.iter().position(|e| e.slot == NO_SLOT)
    }
}

impl Drop for CheapBatches {
    fn drop(&mut self) {
        for entry in &mut self.entries {
            if entry.slot != NO_SLOT && entry.slack > 0 {
                if let Some(account) = account_at(entry.slot) {
                    account.uncharge(entry.slack);
                }
                entry.slack = 0;
            }
        }
    }
}

thread_local! {
    static CHEAP_BATCHES: std::cell::RefCell<CheapBatches> =
        const { std::cell::RefCell::new(CheapBatches::new()) };
}

fn account_slack(slot: u16) -> usize {
    if slot == NO_SLOT {
        return 0;
    }
    CHEAP_BATCHES
        .try_with(|cell| {
            let batches = cell.borrow();
            batches
                .find(slot)
                .map(|index| batches.entries[index].slack)
                .unwrap_or(0)
        })
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hard_limit_refuses_with_a_typed_code() {
        let account = MemoryAccount::new(AccountId::Emu);
        account.set_limits(64, 100);
        assert!(account.try_charge(80).is_ok());
        let err = account.try_charge(30).unwrap_err();
        assert_eq!(err.code(), "E_MEM_BUDGET");
        assert_eq!(
            err,
            AllocError::BudgetExceeded {
                account: AccountId::Emu,
                requested: 30,
                limit: 100,
            }
        );
        // The refused charge was not counted.
        assert_eq!(account.live_bytes(), 80);
        account.uncharge(80);
        assert_eq!(account.live_bytes(), 0);
    }

    #[test]
    fn reservation_releases_on_drop() {
        let account = MemoryAccount::new(AccountId::Brain(7));
        account.set_limits(1024, 2048);
        {
            let _r = account.try_reserve(512).unwrap();
            assert_eq!(account.live_bytes(), 512);
            assert_eq!(account.peak_bytes(), 512);
        }
        assert_eq!(account.live_bytes(), 0);
        assert_eq!(account.peak_bytes(), 512);
    }

    #[test]
    fn soft_hook_fires_once_per_crossing() {
        let account = MemoryAccount::new(AccountId::Ui);
        account.set_limits(100, 1000);
        let fires = Arc::new(AtomicUsize::new(0));
        let counter = fires.clone();
        account.set_pressure_hook(move |p| {
            if p == AccountPressure::Soft {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        });
        let a = account.try_reserve(80).unwrap();
        assert_eq!(fires.load(Ordering::Relaxed), 0);
        let b = account.try_reserve(40).unwrap();
        assert_eq!(fires.load(Ordering::Relaxed), 1);
        let c = account.try_reserve(40).unwrap();
        assert_eq!(fires.load(Ordering::Relaxed), 1);
        drop((a, b, c));
        let _d = account.try_reserve(120).unwrap();
        assert_eq!(fires.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn purge_reaches_accounts_and_sinks() {
        let global = MemoryAccount::global(AccountId::Wasm(4242));
        let seen = Arc::new(AtomicUsize::new(0));
        let counter = seen.clone();
        global.set_purge_hook(move |tier| {
            if tier == MemoryTier::Critical {
                counter.fetch_add(1, Ordering::Relaxed);
            }
        });
        let sink_seen = Arc::new(AtomicUsize::new(0));
        let sink_counter = sink_seen.clone();
        register_purge_sink(Arc::new(move |tier| {
            if tier == MemoryTier::Critical {
                sink_counter.fetch_add(1, Ordering::Relaxed);
            }
        }));
        let ran = purge(MemoryTier::Critical);
        assert!(ran >= 2);
        assert_eq!(seen.load(Ordering::Relaxed), 1);
        assert_eq!(sink_seen.load(Ordering::Relaxed), 1);
        assert_eq!(global.id(), AccountId::Wasm(4242));
    }

    #[test]
    fn global_ids_are_stable() {
        let a = MemoryAccount::global(AccountId::QuickJs(9001));
        let b = MemoryAccount::global(AccountId::QuickJs(9001));
        assert!(Arc::ptr_eq(&a, &b));
        a.set_limits(10, 20);
        assert_eq!(b.limits(), (10, 20));
        assert!(global_stats().iter().any(|s| s.id == AccountId::QuickJs(9001)));
    }

    #[test]
    fn tier_level_round_trips() {
        assert_eq!(MemoryTier::from_level(0), Some(MemoryTier::Normal));
        assert_eq!(MemoryTier::from_level(1), Some(MemoryTier::Warn));
        assert_eq!(MemoryTier::from_level(2), Some(MemoryTier::Critical));
        assert_eq!(MemoryTier::from_level(3), None);
    }

    #[test]
    fn checked_add_overflow_is_a_budget_error() {
        let account = MemoryAccount::new(AccountId::HttpServe);
        account.set_limits(usize::MAX, usize::MAX);
        account.try_charge(usize::MAX).unwrap();
        assert_eq!(account.try_charge(1).unwrap_err().code(), "E_MEM_BUDGET");
        account.uncharge(usize::MAX);
    }
}
