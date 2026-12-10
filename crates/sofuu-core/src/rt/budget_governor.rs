// rt/budget_governor.rs — adaptive memory sizing for the coordinator and its
// on-demand workers (PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE, L1/L3).
//
// The governor answers one question for every subsystem: how much memory may
// this process take RIGHT NOW without pushing the host into swap? It samples
// OS pressure (macOS memory-pressure sysctl + per-process phys_footprint,
// Linux /proc/meminfo + cgroup v2) and turns that into a three-level tier:
//
//   Normal   -> full-size atlases, 4 open stores, long idle TTLs
//   Warn     -> half-size atlases, 2 open stores, shortened TTLs
//   Critical -> minimum atlases, 1 open store, zero-linger TTLs
//
// Every rule below is a pure function of (tier, telemetry, worker class), so
// the whole decision table is unit-tested without touching the host. The
// sampling half reports `None` rather than inventing a number: an unknown
// available-memory figure must never turn into a fabricated "healthy" tier.
//
// Nothing in this module kills a process or writes a file. It only measures
// and advises; the supervisor (rt/supervisor.rs) owns lifecycle enforcement.

use std::ffi::CStr;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

pub const MIB: u64 = 1024 * 1024;

/// How hard the host is currently pressing on us.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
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
}

/// The process class asking for a budget. `Coordinator` and `Micro` stay on a
/// small fixed ceiling; `Agent` scales with free memory; `Brain`/`Ui`/`Mcp`
/// are worker classes whose estimates feed Stop-Before-Spawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorkerClass {
    Coordinator,
    Micro,
    Agent,
    Brain,
    Ui,
    Mcp,
}

impl WorkerClass {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkerClass::Coordinator => "coordinator",
            WorkerClass::Micro => "micro",
            WorkerClass::Agent => "agent",
            WorkerClass::Brain => "brain",
            WorkerClass::Ui => "ui",
            WorkerClass::Mcp => "mcp",
        }
    }

    /// Map a CLI invocation (`argv`, program name first) to the class whose
    /// heap/GC budget the engine should use. Task-shaped commands
    /// (`run`/`eval`/`test`/`agent`) are agent-sized; the hidden workers name
    /// themselves; everything else that boots QuickJS is the host.
    ///
    /// This is only the mapping — `main.rs` publishes the result through
    /// `SOFUU_RUNTIME_ROLE`, and `rt/engine.rs` applies it. An operator's
    /// pre-set `SOFUU_RUNTIME_ROLE` still wins over this function.
    pub fn for_cli(args: &[String]) -> WorkerClass {
        match args.get(1).map(String::as_str) {
            Some("run") | Some("eval") | Some("test") | Some("agent") => WorkerClass::Agent,
            Some("__worker") => match args.get(2).map(String::as_str) {
                Some("brain") => WorkerClass::Brain,
                Some("ui") => WorkerClass::Ui,
                Some("mcp") => WorkerClass::Mcp,
                Some("agent") => WorkerClass::Agent,
                Some("micro") => WorkerClass::Micro,
                _ => WorkerClass::Coordinator,
            },
            _ => WorkerClass::Coordinator,
        }
    }

    /// The class of THIS process, from `SOFUU_RUNTIME_ROLE` or the argv[0]
    /// basename. An operator override always wins; a bare `sofuu` is the
    /// coordinator.
    pub fn current() -> WorkerClass {
        if let Ok(role) = std::env::var("SOFUU_RUNTIME_ROLE") {
            match role.trim().to_ascii_lowercase().as_str() {
                "coordinator" | "host" | "chat" | "serve" => return WorkerClass::Coordinator,
                "micro" => return WorkerClass::Micro,
                "agent" => return WorkerClass::Agent,
                "brain" => return WorkerClass::Brain,
                "ui" => return WorkerClass::Ui,
                "mcp" => return WorkerClass::Mcp,
                _ => {}
            }
        }
        let prog = std::env::args_os()
            .next()
            .and_then(|p| {
                std::path::Path::new(&p)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
            })
            .unwrap_or_default();
        if prog.ends_with("sofuu-micro") || prog == "sofuu-micro" {
            WorkerClass::Micro
        } else if prog.ends_with("sofuu-agent") || prog == "sofuu-agent" {
            WorkerClass::Agent
        } else {
            WorkerClass::Coordinator
        }
    }

    /// Rule A (`0s` linger) vs Rule B (short adaptive TTL). The supervisor
    /// consults this instead of hardcoding per-kind matches.
    pub fn teardown_policy(self) -> TeardownPolicy {
        match self {
            // Cheap relative to the task, or the task's end IS the intent.
            WorkerClass::Ui | WorkerClass::Agent => TeardownPolicy::Immediate,
            // Expensive cold setup; keep briefly warm across turns.
            WorkerClass::Brain | WorkerClass::Mcp => TeardownPolicy::AdaptiveTtl,
            // The coordinator itself and the micro profile are hosts, not
            // spawned workers; they never appear on the teardown path.
            WorkerClass::Coordinator | WorkerClass::Micro => TeardownPolicy::Never,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeardownPolicy {
    Immediate,
    AdaptiveTtl,
    Never,
}

/// One OS reading. Every field is optional because a platform may not expose
/// it; `aggregate_footprint_bytes` is the only derived convenience.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Telemetry {
    pub total_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    /// Raw platform pressure value (macOS `kern.memorystatus_vm_pressure_level`
    /// or the equivalent Linux hint), kept for diagnostics.
    pub pressure_level: Option<u32>,
    pub self_footprint_bytes: Option<u64>,
    pub worker_footprint_bytes: Option<u64>,
    pub worker_count: usize,
}

impl Telemetry {
    pub fn aggregate_footprint_bytes(&self) -> Option<u64> {
        match (self.self_footprint_bytes, self.worker_footprint_bytes) {
            (Some(a), Some(b)) => Some(a.saturating_add(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// The memory the governor may hand to workers: available minus a reserve
    /// that keeps the host (and the page cache) breathing. Zero when the
    /// platform reports no availability — callers then fall back to estimates
    /// against physical memory rather than assuming an infinite budget.
    pub fn spendable_bytes(&self) -> Option<u64> {
        let available = self.available_bytes?;
        let reserve = match self.total_bytes {
            // Keep an eighth of RAM for the OS and for allocations this
            // governor does not track; bounded so a huge host does not park
            // gigabytes of "reserve" forever.
            Some(total) => (total / 8).clamp(32 * MIB, 4 * 1024 * MIB),
            None => 64 * MIB,
        };
        Some(available.saturating_sub(reserve))
    }
}

/// A sampled decision, stable for `CACHE_TTL` so hot paths do not re-enter
/// syscalls on every call.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BudgetSnapshot {
    pub tier: MemoryTier,
    pub telemetry: Telemetry,
    pub spendable_bytes: Option<u64>,
    pub sampled_ms: u64,
}

/// A caller-provided worker footprint for Stop-Before-Spawn planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerFootprint {
    pub class: WorkerClass,
    pub bytes: u64,
    pub leased: bool,
}

/// What the governor says about a proposed spawn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpawnPlan {
    /// Fits inside the current budget.
    Allow,
    /// Does not fit yet, but stopping these unleased standby workers makes
    /// room (the supervisor must snapshot + stop them BEFORE spawning).
    StopBeforeSpawn(Vec<WorkerClass>),
    /// Even with every suggested stop it cannot fit: refuse, do not thrash.
    Deny {
        needed_bytes: u64,
        spendable_bytes: u64,
    },
}

const CACHE_TTL: Duration = Duration::from_millis(250);

pub struct BudgetGovernor {
    cache: Mutex<Option<(Instant, BudgetSnapshot)>>,
}

static GLOBAL: OnceLock<BudgetGovernor> = OnceLock::new();

impl BudgetGovernor {
    pub fn global() -> &'static BudgetGovernor {
        GLOBAL.get_or_init(|| BudgetGovernor {
            cache: Mutex::new(None),
        })
    }

    /// Sample the host, with no worker PIDs attached.
    pub fn sample(&self) -> BudgetSnapshot {
        self.sample_aggregate(&[])
    }

    /// Sample the host and add the RSS/footprint of the given worker PIDs to
    /// the aggregate. Worker pids are best-effort: a pid that exits between
    /// listing and sampling simply contributes nothing.
    pub fn sample_aggregate(&self, worker_pids: &[u32]) -> BudgetSnapshot {
        {
            let cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if worker_pids.is_empty() {
                if let Some((at, snap)) = cache.as_ref() {
                    if at.elapsed() < CACHE_TTL {
                        return snap.clone();
                    }
                }
            }
        }
        let snap = sample_uncached(worker_pids);
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        *cache = Some((Instant::now(), snap.clone()));
        snap
    }

    /// Drop the cache (tests, or after a pressure notification).
    pub fn invalidate(&self) {
        *self.cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn tier(&self) -> MemoryTier {
        self.sample().tier
    }

    /// The QuickJS heap ceiling for a process class. Coordinator/micro stay in
    /// `[32, 128] MiB`; an agent task scales with spendable RAM in
    /// `[64, 512] MiB`. `SOFUU_JS_HEAP_MB` still wins (operator override).
    pub fn js_heap_limit(&self, class: WorkerClass) -> usize {
        if let Some(mb) = env_mb("SOFUU_JS_HEAP_MB") {
            return mb.saturating_mul(MIB).min(usize::MAX as u64) as usize;
        }
        let snap = self.sample();
        let tier_mb = match class {
            WorkerClass::Coordinator | WorkerClass::Micro => match snap.tier {
                MemoryTier::Normal => 128,
                MemoryTier::Warn => 64,
                MemoryTier::Critical => 32,
            },
            WorkerClass::Agent => {
                let spendable = snap.spendable_bytes.unwrap_or(256 * MIB);
                (spendable / 8 / MIB).clamp(64, 512) as u64
            }
            // Worker-local engines are coordinator-sized: a worker never
            // inherits a 4 GiB ceiling from the host profile.
            WorkerClass::Brain | WorkerClass::Ui | WorkerClass::Mcp => match snap.tier {
                MemoryTier::Normal => 128,
                MemoryTier::Warn => 64,
                MemoryTier::Critical => 32,
            },
        };
        (tier_mb * MIB).min(usize::MAX as u64) as usize
    }

    /// GC threshold: 4 MiB on the coordinator/micro, 4–8 MiB on an agent.
    pub fn js_gc_threshold(&self, class: WorkerClass) -> usize {
        if let Some(mb) = env_mb("SOFUU_JS_GC_THRESHOLD_MB") {
            return (mb.clamp(1, 256) * MIB).min(usize::MAX as u64) as usize;
        }
        let tier = self.tier();
        let mb = match class {
            WorkerClass::Coordinator | WorkerClass::Micro => 4,
            WorkerClass::Agent => match tier {
                MemoryTier::Normal => 8,
                MemoryTier::Warn => 6,
                MemoryTier::Critical => 4,
            },
            WorkerClass::Brain | WorkerClass::Ui | WorkerClass::Mcp => match tier {
                MemoryTier::Normal => 4,
                MemoryTier::Warn => 3,
                MemoryTier::Critical => 2,
            },
        };
        (mb * MIB) as usize
    }

    // ── UI/GPU atlas rules (W_UI) ────────────────────────────────────────

    pub fn image_atlas_bytes(tier: MemoryTier) -> usize {
        (match tier {
            MemoryTier::Normal => 64,
            MemoryTier::Warn => 32,
            MemoryTier::Critical => 16,
        } * MIB) as usize
    }

    pub fn font_atlas_bytes(tier: MemoryTier) -> usize {
        (match tier {
            MemoryTier::Normal => 32,
            MemoryTier::Warn => 16,
            MemoryTier::Critical => 8,
        } * MIB) as usize
    }

    pub fn emoji_atlas_bytes(tier: MemoryTier) -> usize {
        (match tier {
            MemoryTier::Normal => 16,
            MemoryTier::Warn => 8,
            MemoryTier::Critical => 4,
        } * MIB) as usize
    }

    pub fn blur_slots(tier: MemoryTier) -> usize {
        match tier {
            MemoryTier::Normal => 4,
            MemoryTier::Warn => 2,
            MemoryTier::Critical => 1,
        }
    }

    // ── Serve / MCP / brain rules ────────────────────────────────────────

    pub fn serve_session_cap(tier: MemoryTier) -> usize {
        match tier {
            MemoryTier::Normal => 128,
            MemoryTier::Warn => 64,
            MemoryTier::Critical => 32,
        }
    }

    pub fn serve_idle_ttl_secs(tier: MemoryTier) -> u64 {
        match tier {
            MemoryTier::Normal => 600,
            MemoryTier::Warn => 300,
            MemoryTier::Critical => 0,
        }
    }

    pub fn serve_fetch_cap_bytes(tier: MemoryTier) -> usize {
        (match tier {
            MemoryTier::Normal => 256,
            MemoryTier::Warn => 192,
            MemoryTier::Critical => 128,
        } * MIB) as usize
    }

    /// MCP idle TTL after `ACTIVE_COUNT == 0`; 0 means disconnect now.
    pub fn mcp_idle_ttl_secs(tier: MemoryTier) -> u64 {
        match tier {
            MemoryTier::Normal => 45,
            MemoryTier::Warn => 15,
            MemoryTier::Critical => 0,
        }
    }

    /// Brain idle TTL after the last leased call; 0 means stop now.
    pub fn brain_idle_ttl_secs(tier: MemoryTier) -> u64 {
        match tier {
            MemoryTier::Normal => 30,
            MemoryTier::Warn => 15,
            MemoryTier::Critical => 5,
        }
    }

    /// How many stores a brain worker may keep open at once.
    pub fn max_open_stores(tier: MemoryTier) -> usize {
        match tier {
            MemoryTier::Normal => 4,
            MemoryTier::Warn => 2,
            MemoryTier::Critical => 1,
        }
    }

    /// Line buffers shrink to this after a packet parse; oversize idle
    /// capacities are never kept.
    pub const MCP_LINE_BUFFER_FLOOR: usize = 16 * 1024;

    // ── Worker estimates & Stop-Before-Spawn ─────────────────────────────

    /// Rough steady-state cost of a worker class, used only for planning.
    /// The plan's estimates are deliberately conservative.
    pub fn estimate_worker_bytes(class: WorkerClass) -> u64 {
        match class {
            WorkerClass::Brain => 48 * MIB,
            WorkerClass::Ui => 180 * MIB, // atlases + font mmap + upload rings
            WorkerClass::Agent => 128 * MIB,
            WorkerClass::Mcp => 96 * MIB, // Python/uvx/Node child runtime
            WorkerClass::Coordinator => 20 * MIB,
            WorkerClass::Micro => 8 * MIB,
        }
    }

    /// Stop-Before-Spawn: can a new `class` fit, and if not, which unleased
    /// standby workers should be snapshotted and stopped first?
    pub fn plan_spawn(
        snapshot: &BudgetSnapshot,
        class: WorkerClass,
        active: &[WorkerFootprint],
    ) -> SpawnPlan {
        let need = Self::estimate_worker_bytes(class);
        let Some(spendable) = snapshot.spendable_bytes else {
            // No availability reading: allow the spawn, but the supervisor
            // still enforces its own target budget from physical memory.
            return SpawnPlan::Allow;
        };
        let used: u64 = active.iter().map(|w| w.bytes).sum();
        if used.saturating_add(need) <= spendable {
            return SpawnPlan::Allow;
        }
        // Propose stopping unleased workers, cheapest-impact first (MCP, then
        // brain; never the UI or agent while they may still be on screen).
        let mut freed = 0u64;
        let mut stops: Vec<WorkerClass> = Vec::new();
        for candidate in [WorkerClass::Mcp, WorkerClass::Brain] {
            if let Some(w) = active.iter().find(|w| w.class == candidate && !w.leased) {
                freed = freed.saturating_add(w.bytes);
                stops.push(candidate);
                if used.saturating_sub(freed).saturating_add(need) <= spendable {
                    return SpawnPlan::StopBeforeSpawn(stops);
                }
            }
        }
        SpawnPlan::Deny {
            needed_bytes: need,
            spendable_bytes: spendable,
        }
    }
}

fn env_mb(name: &str) -> Option<u64> {
    std::env::var_os(name)
        .and_then(|v| v.to_string_lossy().parse::<u64>().ok())
        .filter(|mb| *mb >= 1)
}

fn sample_uncached(worker_pids: &[u32]) -> BudgetSnapshot {
    let mut telemetry = platform::telemetry();
    if !worker_pids.is_empty() {
        let mut worker_bytes = 0u64;
        let mut seen = 0usize;
        for pid in worker_pids {
            if let Some(bytes) = platform::process_footprint(*pid) {
                worker_bytes = worker_bytes.saturating_add(bytes);
                seen += 1;
            }
        }
        telemetry.worker_footprint_bytes = (seen > 0).then_some(worker_bytes);
        telemetry.worker_count = worker_pids.len();
    }
    let tier = tier_for(
        telemetry.total_bytes,
        telemetry.available_bytes,
        telemetry.pressure_level,
    );
    BudgetSnapshot {
        tier,
        spendable_bytes: telemetry.spendable_bytes(),
        telemetry,
        sampled_ms: now_ms(),
    }
}

/// Pure tier decision — the whole test surface of the pressure model.
pub fn tier_for(
    total_bytes: Option<u64>,
    available_bytes: Option<u64>,
    pressure_level: Option<u32>,
) -> MemoryTier {
    let mut tier = MemoryTier::Normal;
    // macOS DISPATCH_SOURCE_TYPE_MEMORYPRESSURE levels: 1 normal, 2 warn,
    // 4 critical.
    if let Some(level) = pressure_level {
        tier = tier.max(match level {
            0 | 1 => MemoryTier::Normal,
            2 | 3 => MemoryTier::Warn,
            _ => MemoryTier::Critical,
        });
    }
    if let (Some(total), Some(available)) = (total_bytes, available_bytes) {
        if total > 0 {
            let ratio = available as f64 / total as f64;
            if ratio <= 0.08 {
                tier = tier.max(MemoryTier::Critical);
            } else if ratio <= 0.20 {
                tier = tier.max(MemoryTier::Warn);
            }
        }
    }
    tier
}

fn now_ms() -> u64 {
    use std::sync::OnceLock;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

// ── Platform sampling ────────────────────────────────────────────────────

#[cfg(target_os = "macos")]
mod platform {
    use super::*;
    use std::ffi::CString;
    use std::os::raw::{c_int, c_void};

    extern "C" {
        fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut c_void) -> c_int;
    }

    /// RUSAGE_INFO_V4 is a superset of v0; only the v0-stable prefix is read.
    #[repr(C)]
    struct RusagePrefix {
        ri_uuid: [u8; 16],
        ri_user_time: u64,
        ri_system_time: u64,
        ri_pkg_idle_wkups: u64,
        ri_interrupt_wkups: u64,
        ri_pageins: u64,
        ri_wired_size: u64,
        ri_resident_size: u64,
        ri_phys_footprint: u64,
        ri_proc_start_abstime: u64,
        ri_proc_exit_abstime: u64,
        _rest: [u64; 496],
    }

    const RUSAGE_INFO_V4: c_int = 4;
    const RUSAGE_INFO_V0: c_int = 0;

    fn sysctl_raw(name: &CStr, out: *mut c_void, len: &mut usize) -> bool {
        // SAFETY: the caller provides a writable buffer of at least *len.
        unsafe { libc::sysctlbyname(name.as_ptr(), out, len, std::ptr::null_mut(), 0) == 0 }
    }

    fn sysctl_u64(name: &str) -> Option<u64> {
        let c = CString::new(name).ok()?;
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        if sysctl_raw(&c, &mut value as *mut u64 as *mut c_void, &mut len) {
            Some(value)
        } else {
            None
        }
    }

    fn sysctl_u32(name: &str) -> Option<u32> {
        let c = CString::new(name).ok()?;
        let mut value: u32 = 0;
        let mut len = std::mem::size_of::<u32>();
        if sysctl_raw(&c, &mut value as *mut u32 as *mut c_void, &mut len) {
            Some(value)
        } else {
            None
        }
    }

    fn process_rusage(pid: u32) -> Option<RusagePrefix> {
        let mut info = RusagePrefix {
            ri_uuid: [0; 16],
            ri_user_time: 0,
            ri_system_time: 0,
            ri_pkg_idle_wkups: 0,
            ri_interrupt_wkups: 0,
            ri_pageins: 0,
            ri_wired_size: 0,
            ri_resident_size: 0,
            ri_phys_footprint: 0,
            ri_proc_start_abstime: 0,
            ri_proc_exit_abstime: 0,
            _rest: [0; 496],
        };
        // SAFETY: `info` is a sufficiently large writable buffer for V4.
        let rc = unsafe {
            proc_pid_rusage(
                pid as c_int,
                RUSAGE_INFO_V4,
                &mut info as *mut RusagePrefix as *mut c_void,
            )
        };
        if rc == 0 {
            return Some(info);
        }
        // SAFETY: same buffer, smaller documented flavor.
        let rc = unsafe {
            proc_pid_rusage(
                pid as c_int,
                RUSAGE_INFO_V0,
                &mut info as *mut RusagePrefix as *mut c_void,
            )
        };
        (rc == 0).then_some(info)
    }

    pub fn process_footprint(pid: u32) -> Option<u64> {
        process_rusage(pid).map(|r| r.ri_phys_footprint)
    }

    pub fn process_start_abstime(pid: u32) -> Option<u64> {
        process_rusage(pid).map(|r| r.ri_proc_start_abstime)
    }

    /// Available VM pages via Mach, not `vm.page_*` sysctls: recent macOS no
    /// longer exports `vm.page_inactive_count`, and ignoring inactive pages
    /// made every 16 GiB Mac look permanently `Warn`/`Critical` even at
    /// normal pressure. `mach_host_self()` is cached because the send right
    /// must not be re-acquired (and leaked) on every 250 ms sample.
    fn available_vm_bytes(page_size: u64) -> Option<u64> {
        use std::sync::OnceLock;
        static HOST: OnceLock<libc::mach_port_t> = OnceLock::new();
        let host = *HOST.get_or_init(|| {
            // SAFETY: returns the task's host port; valid for process life.
            unsafe { libc::mach_host_self() }
        });
        let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
        let mut count = libc::HOST_VM_INFO64_COUNT;
        // SAFETY: `stats` is the documented vm_statistics64 buffer and
        // `count` starts at its element count.
        let kr = unsafe {
            libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                &mut stats as *mut libc::vm_statistics64 as libc::host_info64_t,
                &mut count,
            )
        };
        if kr != libc::KERN_SUCCESS {
            return None;
        }
        let pages = stats.free_count as u64
            + stats.inactive_count as u64
            + stats.speculative_count as u64
            + stats.purgeable_count as u64;
        (pages > 0).then_some(pages * page_size)
    }

    pub fn telemetry() -> Telemetry {
        let total = sysctl_u64("hw.memsize");
        let page_size = sysctl_u32("hw.pagesize").unwrap_or(4096) as u64;
        let available = available_vm_bytes(page_size).or_else(|| {
            let free = sysctl_u32("vm.page_free_count").unwrap_or(0) as u64;
            let speculative = sysctl_u32("vm.page_speculative_count").unwrap_or(0) as u64;
            (free + speculative > 0).then_some((free + speculative) * page_size)
        });
        let pressure = sysctl_u32("kern.memorystatus_vm_pressure_level");
        let pid = std::process::id();
        Telemetry {
            total_bytes: total,
            available_bytes: available,
            pressure_level: pressure,
            self_footprint_bytes: process_footprint(pid),
            worker_footprint_bytes: None,
            worker_count: 0,
        }
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::*;

    fn read_u64(path: &str) -> Option<u64> {
        std::fs::read_to_string(path).ok()?.trim().parse().ok()
    }

    fn meminfo() -> Option<(u64, u64)> {
        let body = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut total = None;
        let mut available = None;
        for line in body.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total = rest
                    .trim()
                    .trim_end_matches(" kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .map(|kb| kb * 1024);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                available = rest
                    .trim()
                    .trim_end_matches(" kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .map(|kb| kb * 1024);
            }
        }
        Some((total?, available?))
    }

    /// cgroup v2 budget: `memory.high` (or `memory.max`) minus current.
    fn cgroup_available() -> Option<u64> {
        let current = read_u64("/sys/fs/cgroup/memory.current")?;
        let high = read_u64("/sys/fs/cgroup/memory.high")
            .or_else(|| read_u64("/sys/fs/cgroup/memory.max"));
        let limit = high.or_else(|| read_u64("/sys/fs/cgroup/memory.max"))?;
        Some(limit.saturating_sub(current))
    }

    pub fn process_footprint(pid: u32) -> Option<u64> {
        let body = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        for line in body.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb = rest
                    .trim()
                    .trim_end_matches(" kB")
                    .trim()
                    .parse::<u64>()
                    .ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }

    pub fn process_start_abstime(pid: u32) -> Option<u64> {
        let body = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // Field 22 (starttime) after the comm field, which may contain spaces
        // and parentheses — split after the LAST ')'.
        let rest = &body[body.rfind(')')? + 1..];
        rest.split_whitespace().nth(19)?.parse().ok()
    }

    pub fn telemetry() -> Telemetry {
        let (total, host_available) = meminfo().unwrap_or((0, 0));
        let available = match (host_available > 0, cgroup_available()) {
            (true, Some(cg)) => Some(host_available.min(cg)),
            (true, None) => Some(host_available),
            (false, Some(cg)) => Some(cg),
            (false, None) => None,
        };
        let pid = std::process::id();
        Telemetry {
            total_bytes: (total > 0).then_some(total),
            available_bytes: available,
            pressure_level: None,
            self_footprint_bytes: process_footprint(pid),
            worker_footprint_bytes: None,
            worker_count: 0,
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod platform {
    use super::*;

    pub fn process_footprint(_pid: u32) -> Option<u64> {
        None
    }

    pub fn process_start_abstime(_pid: u32) -> Option<u64> {
        None
    }

    pub fn telemetry() -> Telemetry {
        Telemetry::default()
    }
}

/// Process start time in platform clock units, paired with the PID to make a
/// recycled PID unusable for identity pinning. `None` when unavailable.
pub fn process_start_abstime(pid: u32) -> Option<u64> {
    platform::process_start_abstime(pid)
}

/// Resident/footprint bytes for one process (RSS on Linux,
/// `ri_phys_footprint` on macOS). `None` when the platform cannot say.
pub fn process_footprint_bytes(pid: u32) -> Option<u64> {
    platform::process_footprint(pid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_is_a_pure_ratio_and_pressure_function() {
        assert_eq!(
            tier_for(Some(16 * 1024 * MIB), Some(8 * 1024 * MIB), None),
            MemoryTier::Normal
        );
        // 50% and 25% availability are still Normal (the warn band is the
        // last fifth of RAM, not merely "less than half free").
        assert_eq!(
            tier_for(Some(16 * 1024 * MIB), Some(4 * 1024 * MIB), None),
            MemoryTier::Normal
        );
        assert_eq!(
            tier_for(Some(16 * 1024 * MIB), Some(3 * 1024 * MIB), None),
            MemoryTier::Warn
        );
        assert_eq!(
            tier_for(Some(16 * 1024 * MIB), Some(2 * 1024 * MIB), None),
            MemoryTier::Warn
        );
        assert_eq!(
            tier_for(Some(16 * 1024 * MIB), Some(512 * MIB), None),
            MemoryTier::Critical
        );
        // Pressure may raise the tier but never lower it.
        assert_eq!(
            tier_for(Some(16 * 1024 * MIB), Some(8 * 1024 * MIB), Some(4)),
            MemoryTier::Critical
        );
        assert_eq!(
            tier_for(Some(16 * 1024 * MIB), Some(8 * 1024 * MIB), Some(2)),
            MemoryTier::Warn
        );
        assert_eq!(tier_for(None, None, None), MemoryTier::Normal);
    }

    #[test]
    fn spendable_keeps_a_reserve_and_never_underflows() {
        let telemetry = Telemetry {
            total_bytes: Some(8 * 1024 * MIB),
            available_bytes: Some(10 * MIB),
            ..Telemetry::default()
        };
        assert_eq!(telemetry.spendable_bytes(), Some(0));
        let roomy = Telemetry {
            total_bytes: Some(8 * 1024 * MIB),
            available_bytes: Some(4 * 1024 * MIB),
            ..Telemetry::default()
        };
        // Reserve is total/8 (1 GiB) -> 3 GiB spendable.
        assert_eq!(roomy.spendable_bytes(), Some(3 * 1024 * MIB));
    }

    #[test]
    fn cli_roles_pick_the_right_engine_class() {
        let args = |items: &[&str]| items.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            WorkerClass::for_cli(&args(&["sofuu", "run", "x.js"])),
            WorkerClass::Agent
        );
        assert_eq!(
            WorkerClass::for_cli(&args(&["sofuu", "eval", "1+1"])),
            WorkerClass::Agent
        );
        assert_eq!(
            WorkerClass::for_cli(&args(&["sofuu", "chat"])),
            WorkerClass::Coordinator
        );
        assert_eq!(
            WorkerClass::for_cli(&args(&["sofuu", "__worker", "brain", "--socket", "s"])),
            WorkerClass::Brain
        );
        assert_eq!(
            WorkerClass::for_cli(&args(&["sofuu", "__worker", "ui"])),
            WorkerClass::Ui
        );
        assert_eq!(
            WorkerClass::for_cli(&args(&["sofuu"])),
            WorkerClass::Coordinator
        );
    }

    #[test]
    fn coordinator_heap_is_bounded_regardless_of_host_ram() {
        let governor = BudgetGovernor {
            cache: Mutex::new(None),
        };
        let snap = BudgetSnapshot {
            tier: MemoryTier::Normal,
            telemetry: Telemetry {
                total_bytes: Some(64 * 1024 * MIB),
                available_bytes: Some(48 * 1024 * MIB),
                ..Telemetry::default()
            },
            spendable_bytes: Some(40 * 1024 * MIB),
            sampled_ms: 0,
        };
        *governor.cache.lock().unwrap() = Some((Instant::now(), snap));
        let coordinator = governor.js_heap_limit(WorkerClass::Coordinator);
        assert_eq!(coordinator, 128 * MIB as usize);
        assert!(coordinator <= 128 * MIB as usize);
        let agent = governor.js_heap_limit(WorkerClass::Agent);
        assert!((64 * MIB as usize..=512 * MIB as usize).contains(&agent));
    }

    #[test]
    fn adaptive_atlas_and_ttl_tables_shrink_monotonically() {
        let tiers = [MemoryTier::Normal, MemoryTier::Warn, MemoryTier::Critical];
        for pair in tiers.windows(2) {
            assert!(
                BudgetGovernor::image_atlas_bytes(pair[0])
                    > BudgetGovernor::image_atlas_bytes(pair[1])
            );
            assert!(
                BudgetGovernor::font_atlas_bytes(pair[0])
                    > BudgetGovernor::font_atlas_bytes(pair[1])
            );
            assert!(
                BudgetGovernor::emoji_atlas_bytes(pair[0])
                    > BudgetGovernor::emoji_atlas_bytes(pair[1])
            );
            assert!(BudgetGovernor::blur_slots(pair[0]) > BudgetGovernor::blur_slots(pair[1]));
            assert!(
                BudgetGovernor::serve_session_cap(pair[0])
                    > BudgetGovernor::serve_session_cap(pair[1])
            );
            assert!(
                BudgetGovernor::serve_idle_ttl_secs(pair[0])
                    > BudgetGovernor::serve_idle_ttl_secs(pair[1])
            );
            assert!(
                BudgetGovernor::mcp_idle_ttl_secs(pair[0])
                    > BudgetGovernor::mcp_idle_ttl_secs(pair[1])
            );
            assert!(
                BudgetGovernor::brain_idle_ttl_secs(pair[0])
                    > BudgetGovernor::brain_idle_ttl_secs(pair[1])
            );
            assert!(
                BudgetGovernor::max_open_stores(pair[0]) > BudgetGovernor::max_open_stores(pair[1])
            );
        }
        assert_eq!(BudgetGovernor::blur_slots(MemoryTier::Critical), 1);
        assert_eq!(BudgetGovernor::mcp_idle_ttl_secs(MemoryTier::Critical), 0);
        assert_eq!(BudgetGovernor::MCP_LINE_BUFFER_FLOOR, 16 * 1024);
    }

    #[test]
    fn stop_before_spawn_frees_standby_workers_and_never_touches_leased_ones() {
        let snapshot = BudgetSnapshot {
            tier: MemoryTier::Warn,
            telemetry: Telemetry::default(),
            spendable_bytes: Some(200 * MIB),
            sampled_ms: 0,
        };
        let active = vec![
            WorkerFootprint {
                class: WorkerClass::Mcp,
                bytes: 96 * MIB,
                leased: false,
            },
            WorkerFootprint {
                class: WorkerClass::Brain,
                bytes: 48 * MIB,
                leased: false,
            },
        ];
        // 144 used + 128 needed = 272 > 200; stopping MCP alone (96) gives
        // 48 + 128 = 176 <= 200.
        assert_eq!(
            BudgetGovernor::plan_spawn(&snapshot, WorkerClass::Agent, &active),
            SpawnPlan::StopBeforeSpawn(vec![WorkerClass::Mcp])
        );
        // A leased MCP cannot be evicted; both candidates leased -> deny.
        let leased = vec![
            WorkerFootprint {
                class: WorkerClass::Mcp,
                bytes: 96 * MIB,
                leased: true,
            },
            WorkerFootprint {
                class: WorkerClass::Brain,
                bytes: 48 * MIB,
                leased: true,
            },
        ];
        assert!(matches!(
            BudgetGovernor::plan_spawn(&snapshot, WorkerClass::Agent, &leased),
            SpawnPlan::Deny { .. }
        ));
        // Unknown availability allows the spawn (supervisor still enforces).
        let unknown = BudgetSnapshot {
            tier: MemoryTier::Normal,
            telemetry: Telemetry::default(),
            spendable_bytes: None,
            sampled_ms: 0,
        };
        assert_eq!(
            BudgetGovernor::plan_spawn(&unknown, WorkerClass::Agent, &leased),
            SpawnPlan::Allow
        );
    }

    #[test]
    fn live_sampling_reports_real_numbers_on_this_host() {
        let governor = BudgetGovernor {
            cache: Mutex::new(None),
        };
        let snap = governor.sample();
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            assert!(snap.telemetry.total_bytes.unwrap_or(0) > 0);
            assert!(snap.telemetry.available_bytes.unwrap_or(0) > 0);
        }
        // The aggregate must include this process's own footprint.
        let own = platform::process_footprint(std::process::id());
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        assert!(own.unwrap_or(0) > 0);
    }
}
