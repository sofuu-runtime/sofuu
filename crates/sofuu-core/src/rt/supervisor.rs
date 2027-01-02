// rt/supervisor.rs — leases, two-phase teardown, false-kill recovery and the
// phase-aware activity scheduler for on-demand workers
// (PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE §4/§6, L2).
//
// The supervisor is deliberately process-agnostic: a `WorkerProcess` is any
// child that can answer `PrepareShutdown` and be reaped. The brain worker in
// rt/brain_worker.rs implements it over a Unix socket; tests implement it with
// a mock that proves the state machine without spawning anything.
//
// Three rules are enforced structurally, not heuristically:
//
//   1. A worker with `leases > 0` is never teardown-eligible.
//   2. A drain is PrepareShutdown -> ACK_READY -> exit. A NACK means the
//      worker still had work and the supervisor aborts the drain.
//   3. A process exit is `CleanTeardown` only if the supervisor recorded the
//      ACK before reaping; anything else is `FalseOrUnexpectedKill` and goes
//      through idempotency-aware recovery, thrash backoff and quarantine.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::rt::budget_governor::{
    process_start_abstime, BudgetGovernor, MemoryTier, SpawnPlan, WorkerClass, WorkerFootprint,
};
use crate::rt::continuity::{ContinuityCache, Envelope};

/// A worker is never killed within this window of its previous teardown
/// without doubling its TTL (thrash detection, §6.3.3).
pub const THRASH_WINDOW_MS: u64 = 5_000;
/// Three unexpected deaths inside this window quarantine the worker class.
pub const CRASH_WINDOW_MS: u64 = 30_000;
pub const CRASH_QUARANTINE_COUNT: usize = 3;
/// After ACK_READY the process gets this long to exit on its own before
/// SIGTERM, then SIGKILL.
pub const EXIT_DEADLINE_MS: u64 = 500;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    Active,
    Draining,
    Respawning,
    Stopped,
    Quarantined,
    Failed,
}

impl WorkerState {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkerState::Active => "active",
            WorkerState::Draining => "draining",
            WorkerState::Respawning => "respawning",
            WorkerState::Stopped => "stopped",
            WorkerState::Quarantined => "quarantined",
            WorkerState::Failed => "failed",
        }
    }
}

#[derive(Clone, Debug)]
pub struct WorkerExit {
    pub code: Option<i32>,
    pub signal: Option<i32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DrainStats {
    pub active_leases: u32,
    pub in_flight_rpcs: u32,
    pub dirty_wal_queue: u32,
    pub critical_guards: u32,
}

#[derive(Clone, Debug)]
pub enum PrepareReply {
    AckReady {
        envelope: Option<Envelope>,
        stats: DrainStats,
    },
    NackBusy {
        epoch: u64,
        stats: DrainStats,
    },
    Failed(String),
}

/// The process surface the supervisor owns. `try_exit` must be non-blocking;
/// `prepare_shutdown` may block for up to its own transport timeout.
pub trait WorkerProcess: Send {
    fn pid(&self) -> u32;
    fn instance_uuid(&self) -> &str;
    fn try_exit(&mut self) -> Option<WorkerExit>;
    fn prepare_shutdown(&mut self, epoch: u64) -> PrepareReply;
    fn terminate(&mut self);
    fn kill(&mut self);

    /// The OS start time captured by the handshake. Real workers return it so
    /// a terminate/kill can be identity-pinned; mocks and platforms without
    /// start-time support keep the historical behaviour.
    fn start_time(&self) -> Option<u64> {
        None
    }

    /// True when `pid` still belongs to the process this handle owns. A
    /// recycled PID reports a different start time, and signalling it would
    /// hit an unrelated process. Unknown identity cannot be disproved, so it
    /// falls back to the old behaviour.
    fn identity_matches(&self) -> bool {
        process_identity_matches(self.pid(), self.start_time())
    }

    /// §5: a replacement worker adopts the `ContinuityEnvelope` returned by
    /// the previous instance's `ACK_READY`. Returns false when the envelope
    /// does not belong to this worker (wrong kind, store or shape), in which
    /// case the worker keeps its cold path instead of loading foreign state.
    fn adopt_warm_context(&mut self, _envelope: &Envelope) -> bool {
        false
    }

    /// §6.3.2: replace the inner process while keeping this same handle (and
    /// therefore every caller's clone) usable. Default false means the
    /// supervisor should use its spawn factory instead.
    fn respawn_in_place(&mut self) -> Result<bool, String> {
        Ok(false)
    }
}

/// Identity test shared by every signal path. `expected == None` means the
/// original handshake carried no start time; only then is the PID trusted on
/// its own. With a claim, a recycled PID (different start time) is refused.
pub fn process_identity_matches(pid: u32, expected: Option<u64>) -> bool {
    match expected {
        Some(expected) => process_start_abstime(pid) == Some(expected),
        None => true,
    }
}

pub struct NewWorker {
    pub label: String,
    pub process: Box<dyn WorkerProcess>,
    pub envelope: Option<Envelope>,
}

pub type SpawnFn = Arc<dyn Fn(WorkerClass, &str) -> Result<NewWorker, String> + Send + Sync>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SupervisorError {
    UnknownWorker(String),
    NotAWorker(WorkerClass),
    Draining(String),
    Respawning(String),
    Quarantined(String),
    NoFactory,
    Spawn(String),
    /// Pre-spawn admission refused: the child does not fit the spendable
    /// budget even after every legal Stop-Before-Spawn eviction.
    MemBudget {
        class: WorkerClass,
        needed_bytes: u64,
        spendable_bytes: u64,
    },
}

impl SupervisorError {
    /// The stable diagnostic code surfaced to CLI/JS callers.
    pub fn code(&self) -> &'static str {
        match self {
            SupervisorError::MemBudget { .. } => "E_MEM_BUDGET",
            SupervisorError::Quarantined(_) => "E_WORKER_CRASH_LOOP",
            SupervisorError::Spawn(_) => "E_WORKER_SPAWN",
            _ => "E_WORKER_STATE",
        }
    }
}

impl std::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SupervisorError::UnknownWorker(k) => write!(f, "unknown worker {k}"),
            SupervisorError::NotAWorker(c) => write!(f, "{c:?} is not a spawned worker class"),
            SupervisorError::Draining(k) => write!(f, "worker {k} is draining"),
            SupervisorError::Respawning(k) => write!(f, "worker {k} is respawning"),
            SupervisorError::Quarantined(k) => write!(f, "worker {k} is quarantined"),
            SupervisorError::NoFactory => write!(f, "no respawn factory is configured"),
            SupervisorError::Spawn(e) => write!(f, "respawn failed: {e}"),
            SupervisorError::MemBudget {
                class,
                needed_bytes,
                spendable_bytes,
            } => write!(
                f,
                "E_MEM_BUDGET: {} needs {} B, {} B spendable",
                class.as_str(),
                needed_bytes,
                spendable_bytes
            ),
        }
    }
}

impl std::error::Error for SupervisorError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExitClass {
    CleanTeardown,
    FalseOrUnexpectedKill,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum IdempotencyClass {
    /// Safe to replay transparently on a replacement worker.
    IdempotentRead,
    /// Deterministic `op_id`: check whether the write landed before replay.
    IdempotentKeyedWrite,
    /// Never re-run blindly (external side effects).
    NonIdempotentSideEffect,
}

impl IdempotencyClass {
    pub fn as_str(self) -> &'static str {
        match self {
            IdempotencyClass::IdempotentRead => "idempotent_read",
            IdempotencyClass::IdempotentKeyedWrite => "idempotent_keyed_write",
            IdempotencyClass::NonIdempotentSideEffect => "non_idempotent_side_effect",
        }
    }
}

pub const E_WORKER_INTERRUPTED_MID_OP: &str = "E_WORKER_INTERRUPTED_MID_OP";
pub const E_WORKER_CRASH_LOOP: &str = "E_WORKER_CRASH_LOOP";

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum ReplayDirective {
    /// Resubmit on the replacement worker.
    Replay,
    /// The coordinator must first ask the recovered store whether `op_id`
    /// committed; only an uncommitted write is replayed.
    CheckCommitted { op_id: String },
    /// Return a structured refusal to the caller; do not re-execute.
    RefuseInterrupted {
        code: &'static str,
        op_id: String,
        checkpoint_id: Option<String>,
    },
}

/// The idempotency barrier of §6.3.2 — pure, so every branch is tested.
pub fn classify_replay(
    class: IdempotencyClass,
    op_id: &str,
    checkpoint_id: Option<&str>,
) -> ReplayDirective {
    match class {
        IdempotencyClass::IdempotentRead => ReplayDirective::Replay,
        IdempotencyClass::IdempotentKeyedWrite => ReplayDirective::CheckCommitted {
            op_id: op_id.to_string(),
        },
        IdempotencyClass::NonIdempotentSideEffect => ReplayDirective::RefuseInterrupted {
            code: E_WORKER_INTERRUPTED_MID_OP,
            op_id: op_id.to_string(),
            checkpoint_id: checkpoint_id.map(str::to_string),
        },
    }
}

struct Entry {
    kind: WorkerClass,
    label: String,
    state: WorkerState,
    epoch: u64,
    leases: u32,
    last_used_ms: u64,
    registered_ms: u64,
    drain_started_ms: Option<u64>,
    teardown_ms: Option<u64>,
    intentional: bool,
    deaths: VecDeque<u64>,
    thrash_backoffs: u32,
    envelope: Option<Envelope>,
    proc: Option<Box<dyn WorkerProcess>>,
    last_error: Option<String>,
    /// A caller-owned companion (`sofuu-emu`, `sofuu.spawn`) that has no
    /// handshake: the supervisor tracks and bounds it but never asks it to
    /// drain over a protocol it does not speak.
    ephemeral: bool,
    /// Sustained-footprint ceiling for this slot, if any.
    rss_cap_bytes: Option<u64>,
    /// Consecutive sweeps over the cap; one sample is noise, two is a leak.
    over_cap_samples: u32,
    /// Last observed footprint (diagnostics only).
    footprint_bytes: Option<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct WorkerStatus {
    pub key: String,
    pub kind: WorkerClass,
    pub label: String,
    pub state: WorkerState,
    pub epoch: u64,
    pub leases: u32,
    pub pid: Option<u32>,
    pub instance_uuid: Option<String>,
    pub idle_ms: u64,
    pub age_ms: u64,
    pub ttl_ms: u64,
    pub deaths_30s: usize,
    pub last_error: Option<String>,
    pub ephemeral: bool,
    pub footprint_bytes: Option<u64>,
    pub rss_cap_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct SweepReport {
    pub drained: Vec<String>,
    pub respawned: Vec<String>,
    pub quarantined: Vec<String>,
    pub unexpected_exits: Vec<String>,
    pub crash_cards: Vec<String>,
    /// Workers stopped by the sustained-RSS watchdog this tick.
    pub mem_killed: Vec<String>,
}

/// One OS-observed process exit, still unreaped. `start_time` is the identity
/// pinned when the watch was installed, not a number read after the exit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExitEvent {
    pub pid: u32,
    pub start_time: Option<u64>,
}

/// A `WorkerProcess` for a child the caller owns and reaps itself.
///
/// `try_exit` observes a dead child without consuming its wait status
/// (`waitid(..., WNOWAIT)` on Unix, `WaitForSingleObject` + exit code on
/// Windows); the owning `libuv`/`std::process::Child` still reaps it. A
/// non-child or identity-mismatched PID is treated as gone instead of being
/// signalled. Identity is pinned at registration so a recycled PID cannot be
/// mistaken for the original child.
pub struct PidOnly {
    pid: u32,
    uuid: String,
    start_time: Option<u64>,
}

impl PidOnly {
    pub fn new(pid: u32, label: &str) -> Self {
        let start_time = process_start_abstime(pid);
        Self {
            pid,
            uuid: format!("ephemeral:{label}:{pid}:{}", start_time.unwrap_or(0)),
            start_time,
        }
    }

    #[cfg(unix)]
    fn try_exit_non_child(&self) -> Option<WorkerExit> {
        if !self.identity_matches() {
            // The PID now belongs to an unrelated process: our child is gone.
            return Some(WorkerExit {
                code: None,
                signal: None,
            });
        }
        // SAFETY: signal 0 performs existence/permission checking only.
        let rc = unsafe { libc::kill(self.pid as libc::pid_t, 0) };
        if rc == 0 {
            return None;
        }
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::EPERM) => None,
            Some(libc::ESRCH) => Some(WorkerExit {
                code: Some(-1),
                signal: None,
            }),
            _ => None,
        }
    }
}

impl WorkerProcess for PidOnly {
    fn pid(&self) -> u32 {
        self.pid
    }
    fn instance_uuid(&self) -> &str {
        &self.uuid
    }
    fn try_exit(&mut self) -> Option<WorkerExit> {
        #[cfg(unix)]
        {
            // Observe an exited child WITHOUT consuming its wait status:
            // `waited` keeps the zombie waitable so the owning libuv/Child
            // handle can still reap it and fire its exit callback. A
            // plain waitpid here would steal the owner's status.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                libc::waitid(
                    libc::P_PID,
                    self.pid as libc::id_t,
                    &mut info,
                    libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
                )
            };
            if rc == 0 {
                #[cfg(target_os = "macos")]
                let (spid, code, status) = unsafe {
                    (info.si_pid(), info.si_code, info.si_status())
                };
                #[cfg(not(target_os = "macos"))]
                let (spid, code, status) = unsafe {
                    (info.si_pid(), info.si_code, info.si_status())
                };
                if spid == 0 {
                    return None;
                }
                return Some(match code {
                    libc::CLD_EXITED => WorkerExit {
                        code: Some(status),
                        signal: None,
                    },
                    libc::CLD_KILLED | libc::CLD_DUMPED => WorkerExit {
                        code: None,
                        signal: Some(status),
                    },
                    _ => WorkerExit {
                        code: None,
                        signal: None,
                    },
                });
            }
            // Not our direct child (already reaped, or orphaned): fall back
            // to liveness pinned by the recorded start time.
            let err = std::io::Error::last_os_error().raw_os_error();
            if err == Some(libc::ECHILD) || err == Some(libc::EINVAL) {
                return self.try_exit_non_child();
            }
            None
        }
        #[cfg(windows)]
        {
            use std::ffi::c_void;
            #[link(name = "kernel32")]
            extern "system" {
                fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
                fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
                fn GetExitCodeProcess(handle: *mut c_void, code: *mut u32) -> i32;
                fn CloseHandle(handle: *mut c_void) -> i32;
            }
            const SYNCHRONIZE: u32 = 0x0010_0000;
            const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
            const WAIT_OBJECT_0: u32 = 0;
            // SAFETY: process handle is closed on every path.
            unsafe {
                let h = OpenProcess(
                    SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
                    0,
                    self.pid,
                );
                if h.is_null() {
                    return Some(WorkerExit {
                        code: None,
                        signal: None,
                    });
                }
                let waited = WaitForSingleObject(h, 0);
                let mut code: u32 = 0;
                let got = GetExitCodeProcess(h, &mut code);
                CloseHandle(h);
                if waited == WAIT_OBJECT_0 && got != 0 {
                    Some(WorkerExit {
                        code: Some(code as i32),
                        signal: None,
                    })
                } else {
                    None
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            None
        }
    }
    fn prepare_shutdown(&mut self, _epoch: u64) -> PrepareReply {
        PrepareReply::Failed("caller-owned child has no shutdown handshake".to_string())
    }
    fn terminate(&mut self) {
        if self.identity_matches() {
            #[cfg(unix)]
            // SAFETY: identity was verified immediately above.
            unsafe { libc::kill(self.pid as libc::pid_t, libc::SIGTERM) };
            #[cfg(windows)]
            {
                let _ = std::process::Command::new("taskkill")
                    .args(["/PID", &self.pid.to_string(), "/T"])
                    .status();
            }
        }
    }
    fn kill(&mut self) {
        if self.identity_matches() {
            #[cfg(unix)]
            // SAFETY: identity was verified immediately above.
            unsafe { libc::kill(self.pid as libc::pid_t, libc::SIGKILL) };
            #[cfg(windows)]
            {
                let _ = std::process::Command::new("taskkill")
                    .args(["/PID", &self.pid.to_string(), "/T", "/F"])
                    .status();
            }
        }
    }
    fn start_time(&self) -> Option<u64> {
        self.start_time
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ExitWatchStats {
    pub registered: usize,
    pub events: u64,
    pub fallback_polls: u64,
    /// One-shot `try_exit` probes performed when a watch was first installed.
    /// Closes the spawn-to-first-tick race without probing on later ticks.
    pub registration_probes: u64,
    pub registration_failures: u64,
    pub identity_mismatches: u64,
}

/// Kernel exit notification for supervised children (§6.1.4).
///
/// macOS uses `kqueue` + `EVFILT_PROC/NOTE_EXIT`; Linux uses `pidfd_open` +
/// `poll(POLLIN)`. Both attach to the *process*, not a bare PID, so a recycled
/// number cannot fire the old watch. On platforms without either primitive the
/// watcher is disabled and `poll` returns every target as a fallback, which
/// preserves the previous `try_exit` probe.
///
/// This is deliberately a non-blocking collector, not a thread: the
/// coordinator's 250 ms maintenance tick still drives TTL/drain decisions, but
/// a live worker is no longer `waitpid`-probed on every tick. `try_exit` runs
/// for an OS-reported exit, once when a watch is first installed, or for an
/// unwatched fallback.
pub struct ExitWatcher {
    #[cfg(target_os = "macos")]
    kq: libc::c_int,
    #[cfg(target_os = "linux")]
    pidfds: HashMap<u32, libc::c_int>,
    /// pid -> start time pinned at registration.
    watched: HashMap<u32, Option<u64>>,
    disabled: bool,
    stats: ExitWatchStats,
}

impl ExitWatcher {
    pub fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: kqueue() has no arguments and returns a fresh fd or -1.
            let kq = unsafe { libc::kqueue() };
            Self {
                kq,
                watched: HashMap::new(),
                disabled: kq < 0,
                stats: ExitWatchStats::default(),
            }
        }
        #[cfg(target_os = "linux")]
        {
            Self {
                pidfds: HashMap::new(),
                watched: HashMap::new(),
                disabled: false,
                stats: ExitWatchStats::default(),
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            Self {
                watched: HashMap::new(),
                disabled: true,
                stats: ExitWatchStats::default(),
            }
        }
    }

    pub fn stats(&self) -> ExitWatchStats {
        ExitWatchStats {
            registered: self.watched.len(),
            ..self.stats
        }
    }

    /// Reconcile the watch set with the live workers, then return the exits the
    /// kernel has already observed plus the PIDs the caller must probe itself.
    /// Newly watched workers get exactly one probe this tick: a process that
    /// died in the spawn-to-first-tick window may already be a zombie, and a
    /// fresh `EVFILT_PROC`/`pidfd` is not guaranteed to report a past exit.
    pub fn poll(&mut self, targets: &[(u32, Option<u64>)]) -> (Vec<ExitEvent>, Vec<u32>) {
        let mut probes = Vec::new();
        let mut unwatched = 0u64;
        self.sync(targets, &mut probes, &mut unwatched);
        let events = self.collect();
        self.stats.fallback_polls = self.stats.fallback_polls.saturating_add(unwatched);
        (events, probes)
    }

    fn sync(
        &mut self,
        targets: &[(u32, Option<u64>)],
        probes: &mut Vec<u32>,
        unwatched: &mut u64,
    ) {
        let wanted: std::collections::HashSet<u32> = targets.iter().map(|(pid, _)| *pid).collect();
        let stale: Vec<u32> = self
            .watched
            .keys()
            .copied()
            .filter(|pid| !wanted.contains(pid))
            .collect();
        for pid in stale {
            self.remove_watch(pid);
            self.watched.remove(&pid);
        }
        if self.disabled {
            probes.extend(targets.iter().map(|(pid, _)| *pid));
            *unwatched += targets.len() as u64;
            return;
        }
        for (pid, claimed) in targets {
            if self.watched.contains_key(pid) {
                continue;
            }
            // Without a start-time claim the watch cannot distinguish a
            // recycled PID, so keep probing the handle instead of attaching.
            let Some(expected) = claimed else {
                probes.push(*pid);
                *unwatched += 1;
                continue;
            };
            // Pin identity *before* installing the watch. If the PID already
            // belongs to a different process, do not attach: the caller's
            // fallback reaps its own child (or reports the mismatch).
            let actual = process_start_abstime(*pid);
            if let Some(actual) = actual {
                if *expected != actual {
                    self.stats.identity_mismatches = self.stats.identity_mismatches.saturating_add(1);
                    probes.push(*pid);
                    *unwatched += 1;
                    continue;
                }
            } else {
                // The process is already gone; waitpid/fallback decides.
                probes.push(*pid);
                *unwatched += 1;
                continue;
            }
            if self.install_watch(*pid) {
                self.watched.insert(*pid, Some(*expected));
                // One-shot race closer for an exit that predates the watch.
                probes.push(*pid);
                self.stats.registration_probes =
                    self.stats.registration_probes.saturating_add(1);
            } else {
                self.stats.registration_failures =
                    self.stats.registration_failures.saturating_add(1);
                probes.push(*pid);
                *unwatched += 1;
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn install_watch(&mut self, pid: u32) -> bool {
        // SAFETY: a zeroed kevent is a valid starting point; every field used
        // by EVFILT_PROC is assigned below.
        let mut change: libc::kevent = unsafe { std::mem::zeroed() };
        change.ident = pid as libc::uintptr_t;
        change.filter = libc::EVFILT_PROC;
        change.flags = libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT;
        change.fflags = libc::NOTE_EXIT;
        // SAFETY: kq is owned by this watcher; one change, no eventlist.
        unsafe {
            libc::kevent(
                self.kq,
                &change,
                1,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            ) == 0
        }
    }

    #[cfg(target_os = "linux")]
    fn install_watch(&mut self, pid: u32) -> bool {
        // SAFETY: pidfd_open(pid, 0) yields a pollable fd for that process.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid as libc::c_long, 0) } as libc::c_int;
        if fd < 0 {
            return false;
        }
        self.pidfds.insert(pid, fd);
        true
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    fn install_watch(&mut self, _pid: u32) -> bool {
        false
    }

    #[cfg(target_os = "macos")]
    fn remove_watch(&mut self, pid: u32) {
        // EV_ONESHOT already removed a fired watch; EV_DELETE for a live one.
        let mut change: libc::kevent = unsafe { std::mem::zeroed() };
        change.ident = pid as libc::uintptr_t;
        change.filter = libc::EVFILT_PROC;
        change.flags = libc::EV_DELETE;
        // SAFETY: same owned kq; a missing registration is ignored.
        unsafe {
            libc::kevent(
                self.kq,
                &change,
                1,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            );
        }
    }

    #[cfg(target_os = "linux")]
    fn remove_watch(&mut self, pid: u32) {
        if let Some(fd) = self.pidfds.remove(&pid) {
            // SAFETY: fd came from pidfd_open and is owned here.
            unsafe { libc::close(fd) };
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    fn remove_watch(&mut self, _pid: u32) {}

    #[cfg(target_os = "macos")]
    fn collect(&mut self) -> Vec<ExitEvent> {
        let zero = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let mut events: [libc::kevent; 16] = unsafe { std::mem::zeroed() };
        // SAFETY: no changelist; the event buffer is 16 valid kevents.
        let n = unsafe {
            libc::kevent(
                self.kq,
                std::ptr::null(),
                0,
                events.as_mut_ptr(),
                events.len() as libc::c_int,
                &zero,
            )
        };
        let mut out = Vec::new();
        for ev in events.iter().take(n.max(0) as usize) {
            if ev.filter != libc::EVFILT_PROC || ev.fflags & libc::NOTE_EXIT == 0 {
                continue;
            }
            let pid = ev.ident as u32;
            if let Some(start_time) = self.watched.remove(&pid) {
                self.stats.events = self.stats.events.saturating_add(1);
                out.push(ExitEvent { pid, start_time });
            }
        }
        out
    }

    #[cfg(target_os = "linux")]
    fn collect(&mut self) -> Vec<ExitEvent> {
        if self.pidfds.is_empty() {
            return Vec::new();
        }
        let pids: Vec<u32> = self.pidfds.keys().copied().collect();
        let mut fds: Vec<libc::pollfd> = pids
            .iter()
            .map(|pid| libc::pollfd {
                fd: self.pidfds[pid],
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        // SAFETY: fds is a live array of pollfd for the duration of the call.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, 0) };
        let mut out = Vec::new();
        if n <= 0 {
            return out;
        }
        for (i, fd) in fds.iter().enumerate() {
            if fd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) == 0 {
                continue;
            }
            let pid = pids[i];
            self.remove_watch(pid);
            if let Some(start_time) = self.watched.remove(&pid) {
                self.stats.events = self.stats.events.saturating_add(1);
                out.push(ExitEvent { pid, start_time });
            }
        }
        out
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    fn collect(&mut self) -> Vec<ExitEvent> {
        Vec::new()
    }
}

impl Default for ExitWatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ExitWatcher {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: kq is owned by this watcher and closed exactly once.
            if self.kq >= 0 {
                unsafe { libc::close(self.kq) };
            }
        }
        #[cfg(target_os = "linux")]
        {
            for (_, fd) in self.pidfds.drain() {
                // SAFETY: fd came from pidfd_open and is owned here.
                unsafe { libc::close(fd) };
            }
        }
    }
}

pub struct LeaseGuard<'a> {
    supervisor: &'a Supervisor,
    key: String,
    lease_id: u64,
}

impl Drop for LeaseGuard<'_> {
    fn drop(&mut self) {
        self.supervisor.release(&self.key, self.lease_id);
    }
}

struct Inner {
    workers: HashMap<String, Entry>,
    drain_notify: Arc<Condvar>,
    next_lease: u64,
    next_epoch: u64,
}

pub struct Supervisor {
    inner: Mutex<Inner>,
    /// Kernel exit notifications; see `ExitWatcher`.
    watcher: Mutex<ExitWatcher>,
    /// Phase-aware scheduling (U3). Independent of `inner` so a phase change
    /// never contends with registration or the sweep's worker map.
    activity: Mutex<ActivityScheduler>,
    /// Explicit base TTLs override the tier-derived defaults (tests, operators).
    brain_ttl_ms: Option<u64>,
    mcp_ttl_ms: Option<u64>,
    spawn: Option<SpawnFn>,
    continuity: Arc<ContinuityCache>,
}

impl Supervisor {
    pub fn new() -> Arc<Self> {
        Self::with_options(
            None,
            None,
            None,
            Arc::new(ContinuityCache::new(ContinuityCache::default_root())),
        )
    }

    pub fn with_options(
        brain_ttl_ms: Option<u64>,
        mcp_ttl_ms: Option<u64>,
        spawn: Option<SpawnFn>,
        continuity: Arc<ContinuityCache>,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                workers: HashMap::new(),
                drain_notify: Arc::new(Condvar::new()),
                next_lease: 1,
                next_epoch: 1,
            }),
            watcher: Mutex::new(ExitWatcher::new()),
            activity: Mutex::new(ActivityScheduler::new()),
            brain_ttl_ms,
            mcp_ttl_ms,
            spawn,
            continuity,
        })
    }

    pub fn continuity(&self) -> &ContinuityCache {
        &self.continuity
    }

    /// Drive the phase-aware scheduler (U3). The first call engages
    /// phase eviction; before that the supervisor keeps TTL-only behaviour.
    pub fn set_phase(&self, phase: ActivePhase, now_ms: u64) {
        self.activity
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_phase(phase, now_ms);
    }

    /// Tell the scheduler whether a window is on screen. Hiding starts the
    /// grace clock after which an unneeded `W_UI` is torn down.
    pub fn set_ui_visible(&self, visible: bool, now_ms: u64) {
        self.activity
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .set_ui_visible(visible, now_ms);
    }

    /// The scheduler's current view, for `runtime status --json`.
    pub fn activity_snapshot(&self) -> serde_json::Value {
        let a = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        serde_json::json!({
            "phase": a.phase,
            "phase_since_ms": a.phase_since_ms,
            "ui_visible": a.ui_visible,
            "ui_hidden_since_ms": a.ui_hidden_since_ms,
            "engaged": a.engaged,
        })
    }

    /// Phase eviction for one slot. Returns true when the slot was handled.
    /// Caller-owned (ephemeral) children are never evicted by the phase: the
    /// spawner owns their lifetime.
    fn enforce_phase_need(&self, key: &str, now_ms: u64, report: &mut SweepReport) -> bool {
        let evict = {
            let activity = self.activity.lock().unwrap_or_else(|e| e.into_inner());
            if !activity.engaged {
                return false;
            }
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match inner.workers.get(key) {
                Some(entry) if entry.state == WorkerState::Active => {
                    // W_MCP children are registered as ephemeral slots (their
                    // owner is the MCP client, not a protocol worker) but a
                    // phase transition to Code still has to reap them: they
                    // are StopNow there. Other ephemeral children (emu,
                    // caller-owned subprocesses) keep their owner's lifetime.
                    let eligible = !entry.ephemeral
                        || entry.kind == crate::rt::budget_governor::WorkerClass::Mcp;
                    eligible
                        && entry.leases == 0
                        && activity.need(entry.kind, now_ms) == Need::StopNow
                }
                _ => false,
            }
        };
        if !evict {
            return false;
        }
        self.begin_drain(key, now_ms, report)
    }

    /// Kernel watcher diagnostics (registered watches, events, fallbacks).
    pub fn exit_watch_stats(&self) -> ExitWatchStats {
        self.watcher
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    /// Register a worker whose handshake already succeeded. A rehydrated
    /// `envelope` is retained until the worker is first used.
    pub fn register(
        &self,
        kind: WorkerClass,
        label: impl Into<String>,
        process: Box<dyn WorkerProcess>,
        envelope: Option<Envelope>,
        now_ms: u64,
    ) -> Result<String, SupervisorError> {
        if !kind.is_supervised() {
            return Err(SupervisorError::NotAWorker(kind));
        }
        let tier = BudgetGovernor::global().tier();
        let key = process.instance_uuid().to_string();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.workers.insert(
            key.clone(),
            Entry {
                kind,
                label: label.into(),
                state: WorkerState::Active,
                epoch: 0,
                leases: 0,
                last_used_ms: now_ms,
                registered_ms: now_ms,
                drain_started_ms: None,
                teardown_ms: None,
                intentional: false,
                deaths: VecDeque::new(),
                thrash_backoffs: 0,
                envelope,
                proc: Some(process),
                last_error: None,
                ephemeral: false,
                rss_cap_bytes: BudgetGovernor::rss_cap_bytes(kind, tier),
                over_cap_samples: 0,
                footprint_bytes: None,
            },
        );
        trace(
            "worker_spawn",
            serde_json::json!({ "key": key, "kind": kind.as_str() }),
        );
        Ok(key)
    }

    /// Register a caller-owned child (companion or `sofuu.spawn`) so
    /// `runtime status`, aggregate footprint sampling and the RSS watchdog
    /// can see it. There is no protocol handshake and no TTL: the caller
    /// owns the lifetime and calls [`Supervisor::unregister_ephemeral`] when
    /// the child is reaped. `cap_bytes` overrides the class default.
    pub fn register_ephemeral(
        &self,
        kind: WorkerClass,
        label: impl Into<String>,
        process: Box<dyn WorkerProcess>,
        cap_bytes: Option<u64>,
        now_ms: u64,
    ) -> Result<String, SupervisorError> {
        if !kind.is_supervised() {
            return Err(SupervisorError::NotAWorker(kind));
        }
        let tier = BudgetGovernor::global().tier();
        let key = process.instance_uuid().to_string();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.workers.insert(
            key.clone(),
            Entry {
                kind,
                label: label.into(),
                state: WorkerState::Active,
                epoch: 0,
                leases: 0,
                last_used_ms: now_ms,
                registered_ms: now_ms,
                drain_started_ms: None,
                teardown_ms: None,
                intentional: false,
                deaths: VecDeque::new(),
                thrash_backoffs: 0,
                envelope: None,
                proc: Some(process),
                last_error: None,
                ephemeral: true,
                rss_cap_bytes: cap_bytes.or_else(|| BudgetGovernor::rss_cap_bytes(kind, tier)),
                over_cap_samples: 0,
                footprint_bytes: None,
            },
        );
        trace(
            "worker_spawn",
            serde_json::json!({ "key": key, "kind": kind.as_str(), "ephemeral": true }),
        );
        Ok(key)
    }

    /// Forget an ephemeral slot whose child the caller already reaped. This
    /// never signals the PID: the caller owns the process.
    pub fn unregister_ephemeral(&self, key: &str) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let is_ephemeral = inner
            .workers
            .get(key)
            .is_some_and(|e| e.ephemeral);
        if !is_ephemeral {
            return false;
        }
        inner.workers.remove(key);
        let notify = inner.drain_notify.clone();
        drop(inner);
        notify.notify_all();
        trace("worker_retire", serde_json::json!({ "key": key, "ephemeral": true }));
        true
    }

    /// The slot key for a registered child, by PID. Used by the spawn seams
    /// that only learn the PID after `spawn()` succeeds.
    pub fn key_for_pid(&self, pid: u32) -> Option<String> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .workers
            .iter()
            .find(|(_, e)| e.proc.as_ref().is_some_and(|p| p.pid() == pid))
            .map(|(k, _)| k.clone())
    }

    /// Re-attach a caller-owned handle after the supervisor stopped or lost
    /// its process. This is the on-demand half of §6.3.2 for a host that
    /// keeps a stable `SharedBrainWorker`: the handle replaces its own inner
    /// process, then tells the supervisor the slot is live again without
    /// minting a new key (so leases and `runtime status` keep the identity).
    pub fn revive(
        &self,
        key: &str,
        process: Box<dyn WorkerProcess>,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = inner.workers.get_mut(key) else {
            return Err(SupervisorError::UnknownWorker(key.to_string()));
        };
        if matches!(entry.state, WorkerState::Quarantined) {
            return Err(SupervisorError::Quarantined(key.to_string()));
        }
        // A live replacement already in the slot wins; dropping the extra
        // handle is harmless (its process belongs to this caller, not the
        // supervisor).
        if entry.proc.is_some() {
            return Ok(());
        }
        entry.proc = Some(process);
        entry.state = WorkerState::Active;
        entry.epoch = entry.epoch.wrapping_add(1);
        entry.last_used_ms = now_ms;
        entry.drain_started_ms = None;
        entry.intentional = false;
        entry.last_error = None;
        let notify = inner.drain_notify.clone();
        drop(inner);
        notify.notify_all();
        trace(
            "worker_revive",
            serde_json::json!({ "key": key, "epoch": now_ms }),
        );
        Ok(())
    }

    /// Forget a slot whose caller-owned handle is being evicted or closed.
    /// Removing the entry is deliberate: leaving a stopped slot behind would
    /// make the next maintenance sweep treat the caller's teardown as a
    /// false kill and respawn a worker nobody can reach.
    pub fn retire(&self, key: &str) -> bool {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mut entry) = inner.workers.remove(key) else {
            return false;
        };
        if let Some(mut process) = entry.proc.take() {
            process.kill();
        }
        let notify = inner.drain_notify.clone();
        drop(inner);
        notify.notify_all();
        trace("worker_retire", serde_json::json!({ "key": key }));
        true
    }

    /// Acquire an epoch-fenced work lease. A worker in `Respawning` parks the
    /// caller on the singleflight barrier for up to 2 s, then reports the
    /// state instead of failing a live session outright. A worker that was
    /// intentionally stopped is respawned on demand when a factory is
    /// configured (the on-demand lifecycle, not just crash recovery).
    pub fn acquire(&self, key: &str, now_ms: u64) -> Result<LeaseGuard<'_>, SupervisorError> {
        let started = Instant::now();
        loop {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(state) = inner.workers.get(key).map(|e| e.state) else {
                return Err(SupervisorError::UnknownWorker(key.to_string()));
            };
            match state {
                WorkerState::Active => {
                    let Some(entry) = inner.workers.get_mut(key) else {
                        return Err(SupervisorError::UnknownWorker(key.to_string()));
                    };
                    entry.leases = entry.leases.saturating_add(1);
                    entry.last_used_ms = now_ms;
                    // Re-request inside the thrash window: double the TTL so
                    // a cheap-but-hot worker is not torn down again at once.
                    if let Some(t) = entry.teardown_ms {
                        if now_ms.saturating_sub(t) < THRASH_WINDOW_MS {
                            entry.thrash_backoffs = entry.thrash_backoffs.saturating_add(1).min(4);
                            trace(
                                "worker_thrash",
                                serde_json::json!({
                                    "key": key,
                                    "kind": entry.kind.as_str(),
                                    "since_teardown_ms": now_ms.saturating_sub(t),
                                    "backoff": entry.thrash_backoffs,
                                }),
                            );
                        }
                    }
                    entry.teardown_ms = None;
                    let lease = inner.next_lease;
                    inner.next_lease = inner.next_lease.wrapping_add(1).max(1);
                    return Ok(LeaseGuard {
                        supervisor: self,
                        key: key.to_string(),
                        lease_id: lease,
                    });
                }
                WorkerState::Respawning => {
                    let notify = inner.drain_notify.clone();
                    if started.elapsed() > Duration::from_millis(2000) {
                        return Err(SupervisorError::Respawning(key.to_string()));
                    }
                    let (guard, _) = notify
                        .wait_timeout(inner, Duration::from_millis(50))
                        .unwrap_or_else(|e| e.into_inner());
                    drop(guard);
                }
                WorkerState::Draining => return Err(SupervisorError::Draining(key.to_string())),
                WorkerState::Quarantined => {
                    return Err(SupervisorError::Quarantined(key.to_string()))
                }
                WorkerState::Stopped | WorkerState::Failed => {
                    drop(inner);
                    // On-demand lifecycle: a stopped slot is respawned for
                    // the caller when a factory exists; without one the
                    // stop is terminal and reported as such.
                    if self.spawn.is_none() {
                        return Err(SupervisorError::Respawning(key.to_string()));
                    }
                    self.respawn(key, now_ms).map_err(SupervisorError::Spawn)?;
                }
            }
        }
    }

    /// Number of live leases on a worker (diagnostics/tests).
    pub fn leases(&self, key: &str) -> u32 {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .workers
            .get(key)
            .map(|e| e.leases)
            .unwrap_or(0)
    }

    pub fn state(&self, key: &str) -> Option<WorkerState> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .workers
            .get(key)
            .map(|e| e.state)
    }

    fn release(&self, key: &str, _lease_id: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = inner.workers.get_mut(key) {
            entry.leases = entry.leases.saturating_sub(1);
        }
    }

    /// One maintenance tick: reap exits, classify them, drain idle workers.
    /// `now_ms` is the caller's monotonic clock; tests drive it explicitly.
    pub fn sweep(&self, now_ms: u64) -> SweepReport {
        let tier = BudgetGovernor::global().tier();
        let mut report = SweepReport::default();
        let keys: Vec<String> = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.workers.keys().cloned().collect()
        };

        /* §6.1.4: one kernel poll per tick instead of a `waitpid` probe per
         * worker. macOS `EVFILT_PROC/NOTE_EXIT` and Linux `pidfd` both attach
         * to the process, so a recycled PID cannot wake a stale watch.
         * `try_exit` runs only when the kernel reports an exit, when a watch
         * was just installed (one race-closing probe), or when the watcher
         * could not be installed and the PID is an explicit fallback (mocks,
         * unsupported platforms, missing start time). */
        let targets: Vec<(u32, Option<u64>)> = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            keys.iter()
                .filter_map(|key| {
                    let proc = inner.workers.get(key)?.proc.as_ref()?;
                    Some((proc.pid(), proc.start_time()))
                })
                .collect()
        };
        let (events, probe_pids) = self
            .watcher
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .poll(&targets);
        let evented: HashMap<u32, Option<u64>> =
            events.iter().map(|e| (e.pid, e.start_time)).collect();
        let probe_pids: HashSet<u32> = probe_pids.into_iter().collect();

        for key in keys {
            // 1. Reap a process the kernel reported, or an unwatched fallback.
            let probe = {
                let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                match inner.workers.get(&key).and_then(|e| e.proc.as_ref()) {
                    Some(proc) => {
                        let pid = proc.pid();
                        match evented.get(&pid) {
                            Some(observed) => {
                                // The event is pinned to the identity captured
                                // at registration. If the live handle claims a
                                // different incarnation, this exit is not ours.
                                let claimed = proc.start_time();
                                if claimed.is_some() && *observed != claimed {
                                    trace(
                                        "worker_exit_ignored",
                                        serde_json::json!({
                                            "key": key,
                                            "pid": pid,
                                            "reason": "identity_mismatch",
                                        }),
                                    );
                                    false
                                } else {
                                    true
                                }
                            }
                            None => probe_pids.contains(&pid),
                        }
                    }
                    None => false,
                }
            };
            if probe {
                let exited = {
                    let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    match inner.workers.get_mut(&key) {
                        Some(entry) => match entry.proc.as_mut() {
                            Some(proc) => proc.try_exit(),
                            None => None,
                        },
                        None => continue,
                    }
                };
                if let Some(exit) = exited {
                    self.handle_exit(&key, exit, now_ms, &mut report);
                    continue;
                }
            }
            // 2. Sustained-footprint watchdog. This is the only place a live
            //    PID is polled for size, and it uses the bare per-PID query so
            //    it never overwrites the aggregate snapshot cache.
            if self.enforce_rss_cap(&key, now_ms, &mut report) {
                continue;
            }
            // 3. Phase eviction: a class the current phase does not need at
            //    all is torn down now instead of waiting out an idle TTL.
            if self.enforce_phase_need(&key, now_ms, &mut report) {
                continue;
            }
            // 4. Drain an active, unleased worker whose TTL expired.
            let ttl = {
                let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                match inner.workers.get(&key) {
                    Some(entry) if entry.state == WorkerState::Active => {
                        self.effective_ttl_ms(entry, tier)
                    }
                    _ => 0,
                }
            };
            if ttl > 0 {
                let eligible = {
                    let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.workers.get(&key).is_some_and(|e| {
                        e.state == WorkerState::Active
                            && e.leases == 0
                            && now_ms.saturating_sub(e.last_used_ms) >= ttl
                    })
                };
                if eligible && self.begin_drain(&key, now_ms, &mut report) {
                    continue;
                }
            }
            // 4. Escalate a drain that overran its deadline.
            let hung = {
                let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.workers.get(&key).is_some_and(|e| {
                    e.state == WorkerState::Draining
                        && e.drain_started_ms
                            .is_some_and(|t| now_ms.saturating_sub(t) > EXIT_DEADLINE_MS + 1_000)
                })
            };
            if hung {
                self.force_hung(&key, now_ms, &mut report);
            }
        }
        report
    }

    /// Sustained RSS enforcement for one slot. Returns true when the slot was
    /// handled (killed or removed) and the caller must stop processing it.
    ///
    /// One over-cap sample is noise (a raster spike, a lazy font mmap); two
    /// consecutive 250 ms samples is a sustained breach, which is what the
    /// 2026-12-11 incident looked like. Ephemeral children are killed and
    /// forgotten in the same tick so `runtime status` never shows a corpse.
    fn enforce_rss_cap(&self, key: &str, now_ms: u64, report: &mut SweepReport) -> bool {
        let (cap, pid, ephem, kind) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = inner.workers.get(key) else {
                return false;
            };
            let Some(cap) = entry.rss_cap_bytes else {
                return false;
            };
            if entry.state != WorkerState::Active {
                return false;
            }
            let Some(pid) = entry.proc.as_ref().map(|p| p.pid()) else {
                return false;
            };
            (cap, pid, entry.ephemeral, entry.kind)
        };
        if std::env::var_os("SOFUU_NO_RSS_WATCHDOG").is_some() {
            return false;
        }
        if kind == crate::rt::budget_governor::WorkerClass::Emu
            && std::env::var_os("SOFUU_EMU_NO_WATCHDOG").is_some()
        {
            return false;
        }
        let identity_ok = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .workers
                .get(key)
                .and_then(|entry| entry.proc.as_ref())
                .is_some_and(|proc| proc.identity_matches())
        };
        if !identity_ok {
            // The PID was recycled or is gone: never sample or attribute a
            // different process's footprint to this slot.
            return false;
        }
        let Some(bytes) = crate::rt::budget_governor::pid_footprint_bytes(pid) else {
            return false;
        };
        let over = bytes > cap;
        let kill = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = inner.workers.get_mut(key) else {
                return false;
            };
            entry.footprint_bytes = Some(bytes);
            if !over {
                entry.over_cap_samples = 0;
                return false;
            }
            entry.over_cap_samples = entry.over_cap_samples.saturating_add(1);
            entry.over_cap_samples >= 2
        };
        if !kill {
            return false;
        }
        let (terminated, envelope) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = inner.workers.get_mut(key) else {
                return false;
            };
            let terminated = if let Some(proc) = entry.proc.as_mut() {
                if proc.identity_matches() {
                    proc.kill();
                    let _ = proc.try_exit();
                    true
                } else {
                    false
                }
            } else {
                false
            };
            entry.state = WorkerState::Failed;
            entry.intentional = true;
            entry.teardown_ms = Some(now_ms);
            entry.last_error = Some(format!(
                "E_UI_MEM_BUDGET: {bytes} B > {cap} B cap"
            ));
            entry.proc = None;
            (terminated, entry.envelope.clone())
        };
        if let Some(env) = envelope {
            let _ = self.continuity.put(env);
        }
        trace(
            "worker_mem_kill",
            serde_json::json!({
                "key": key,
                "pid": pid,
                "footprint_bytes": bytes,
                "cap_bytes": cap,
                "ephemeral": ephem,
                "terminated": terminated,
            }),
        );
        report.mem_killed.push(key.to_string());
        if ephem {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.workers.remove(key);
        }
        true
    }

    fn effective_ttl_ms(&self, entry: &Entry, tier: MemoryTier) -> u64 {
        // Companions and caller-owned subprocesses have no supervisor TTL:
        // their exit (or the RSS watchdog) ends them.
        if entry.ephemeral {
            return 0;
        }
        let base = match entry.kind {
            WorkerClass::Brain => self
                .brain_ttl_ms
                .unwrap_or_else(|| BudgetGovernor::brain_idle_ttl_secs(tier) * 1000),
            WorkerClass::Mcp => self
                .mcp_ttl_ms
                .unwrap_or_else(|| BudgetGovernor::mcp_idle_ttl_secs(tier) * 1000),
            // Rule A: destroyed immediately once the task/window finishes.
            WorkerClass::Ui | WorkerClass::Agent => 0,
            WorkerClass::Coordinator
            | WorkerClass::Micro
            | WorkerClass::Emu
            | WorkerClass::Subprocess => 0,
        };
        if base == 0 {
            return 0;
        }
        let multiplier = 1u64 << entry.thrash_backoffs.min(4);
        base.saturating_mul(multiplier).min(120_000)
    }

    /// Two-phase teardown of one worker. Returns true when the pass handled
    /// the worker (drained, aborted, or left it unchanged on NACK).
    fn begin_drain(&self, key: &str, now_ms: u64, report: &mut SweepReport) -> bool {
        let (epoch, proc, ephemeral) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.next_epoch = inner.next_epoch.wrapping_add(1).max(1);
            let epoch = inner.next_epoch;
            let Some(entry) = inner.workers.get_mut(key) else {
                return false;
            };
            if entry.state != WorkerState::Active || entry.leases > 0 {
                return false;
            }
            entry.state = WorkerState::Draining;
            entry.epoch = epoch;
            entry.drain_started_ms = Some(now_ms);
            (epoch, entry.proc.take(), entry.ephemeral)
        };
        let Some(mut proc) = proc else {
            self.finish_stopped(key, now_ms, None, false);
            return true;
        };
        // A caller-owned child has no `PrepareShutdown`; terminate it with the
        // same deadline escalation and forget the slot.
        if ephemeral {
            if proc.identity_matches() {
                proc.terminate();
            }
            let started = Instant::now();
            let mut exited = proc.try_exit();
            while exited.is_none() && started.elapsed() < Duration::from_millis(EXIT_DEADLINE_MS) {
                std::thread::sleep(Duration::from_millis(5));
                exited = proc.try_exit();
            }
            if exited.is_none() {
                if proc.identity_matches() {
                    proc.kill();
                }
                let _ = proc.try_exit();
            }
            self.finish_stopped(key, now_ms, None, true);
            {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.workers.remove(key);
            }
            report.drained.push(key.to_string());
            trace(
                "worker_kill",
                serde_json::json!({ "key": key, "ephemeral": true, "intentional": true }),
            );
            return true;
        }
        let reply = proc.prepare_shutdown(epoch);
        match reply {
            PrepareReply::AckReady { envelope, stats } => {
                trace(
                    "worker_drain",
                    serde_json::json!({
                        "key": key,
                        "epoch": epoch,
                        "leases": stats.active_leases,
                        "in_flight": stats.in_flight_rpcs,
                        "dirty": stats.dirty_wal_queue,
                    }),
                );
                let mut exited = proc.try_exit();
                let wait_started = Instant::now();
                while exited.is_none()
                    && wait_started.elapsed() < Duration::from_millis(EXIT_DEADLINE_MS)
                {
                    std::thread::sleep(Duration::from_millis(5));
                    exited = proc.try_exit();
                }
                if exited.is_none() {
                    if proc.identity_matches() {
                        proc.terminate();
                    } else {
                        trace(
                            "worker_signal_refused",
                            serde_json::json!({ "key": key, "signal": "sigterm", "reason": "pid_recycled" }),
                        );
                    }
                    let term_started = Instant::now();
                    while exited.is_none()
                        && term_started.elapsed() < Duration::from_millis(EXIT_DEADLINE_MS)
                    {
                        std::thread::sleep(Duration::from_millis(5));
                        exited = proc.try_exit();
                    }
                }
                if exited.is_none() {
                    if proc.identity_matches() {
                        proc.kill();
                    } else {
                        trace(
                            "worker_signal_refused",
                            serde_json::json!({ "key": key, "signal": "sigkill", "reason": "pid_recycled" }),
                        );
                    }
                    let _ = proc.try_exit();
                }
                if let Some(env) = &envelope {
                    let _ = self.continuity.put(env.clone());
                }
                self.finish_stopped(key, now_ms, envelope, true);
                report.drained.push(key.to_string());
                trace(
                    "worker_kill",
                    serde_json::json!({
                        "key": key,
                        "rss_reclaimed_estimate_kb": BudgetGovernor::estimate_worker_bytes(WorkerClass::Brain) / 1024,
                        "intentional": true,
                    }),
                );
                true
            }
            PrepareReply::NackBusy { epoch, stats } => {
                trace(
                    "worker_drain_nack",
                    serde_json::json!({
                        "key": key,
                        "epoch": epoch,
                        "leases": stats.active_leases,
                        "in_flight": stats.in_flight_rpcs,
                        "dirty": stats.dirty_wal_queue,
                        "guards": stats.critical_guards,
                    }),
                );
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = inner.workers.get_mut(key) {
                    entry.state = WorkerState::Active;
                    entry.drain_started_ms = None;
                    entry.proc = Some(proc);
                    // Work appeared while draining; the next TTL window starts
                    // from this observation, not from the stale last use.
                    entry.last_used_ms = now_ms;
                }
                true
            }
            PrepareReply::Failed(reason) => {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = inner.workers.get_mut(key) {
                    entry.state = WorkerState::Active;
                    entry.drain_started_ms = None;
                    entry.proc = Some(proc);
                    entry.last_error = Some(reason.clone());
                }
                trace(
                    "worker_drain_failed",
                    serde_json::json!({ "key": key, "error": reason }),
                );
                true
            }
        }
    }

    fn finish_stopped(
        &self,
        key: &str,
        now_ms: u64,
        envelope: Option<Envelope>,
        intentional: bool,
    ) {
        let notify = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = inner.workers.get_mut(key) {
                entry.state = WorkerState::Stopped;
                entry.intentional = intentional;
                entry.teardown_ms = Some(now_ms);
                entry.drain_started_ms = None;
                entry.proc = None;
                if envelope.is_some() {
                    entry.envelope = envelope;
                }
            }
            inner.drain_notify.clone()
        };
        notify.notify_all();
    }

    fn force_hung(&self, key: &str, now_ms: u64, report: &mut SweepReport) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = inner.workers.get_mut(key) {
            if let Some(proc) = entry.proc.as_mut() {
                if proc.identity_matches() {
                    proc.kill();
                } else {
                    trace(
                        "worker_signal_refused",
                        serde_json::json!({ "key": key, "signal": "sigkill", "reason": "pid_recycled" }),
                    );
                }
            }
            entry.proc = None;
            entry.state = WorkerState::Stopped;
            entry.intentional = true;
            entry.teardown_ms = Some(now_ms);
            entry.drain_started_ms = None;
            trace(
                "worker_kill",
                serde_json::json!({ "key": key, "escalated": "sigkill" }),
            );
            report.drained.push(key.to_string());
        }
    }

    fn handle_exit(&self, key: &str, exit: WorkerExit, now_ms: u64, report: &mut SweepReport) {
        enum Action {
            Clean,
            FirstDeath,
            Quarantine,
            EphemeralGone,
        }
        let action = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = inner.workers.get_mut(key) else {
                return;
            };
            // A caller-owned child has no respawn contract: its exit is the
            // normal end of the spawn (the caller decides what it meant).
            if entry.ephemeral {
                entry.proc = None;
                entry.state = WorkerState::Stopped;
                entry.teardown_ms = Some(now_ms);
                Action::EphemeralGone
            } else if entry.intentional
                || (entry.state == WorkerState::Draining && entry.intentional)
            {
                entry.proc = None;
                entry.state = WorkerState::Stopped;
                entry.teardown_ms = Some(now_ms);
                Action::Clean
            } else {
                entry.deaths.push_back(now_ms);
                while entry
                    .deaths
                    .front()
                    .is_some_and(|t| now_ms.saturating_sub(*t) > CRASH_WINDOW_MS)
                {
                    entry.deaths.pop_front();
                }
                let deaths = entry.deaths.len();
                entry.last_error = Some(format!(
                    "unexpected exit code={:?} signal={:?}",
                    exit.code, exit.signal
                ));
                entry.state = WorkerState::Respawning;
                if deaths >= CRASH_QUARANTINE_COUNT {
                    entry.proc = None;
                    entry.state = WorkerState::Quarantined;
                    Action::Quarantine
                } else {
                    // Keep the handle: `respawn` asks it to replace its own
                    // process in place so every caller clone stays valid.
                    Action::FirstDeath
                }
            }
        };
        match action {
            Action::Clean => {
                report.drained.push(key.to_string());
            }
            Action::EphemeralGone => {
                {
                    let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.workers.remove(key);
                }
                report.drained.push(key.to_string());
            }
            Action::Quarantine => {
                let kind = {
                    let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.workers.get(key).map(|e| e.kind)
                };
                trace(
                    "false_kill_detected",
                    serde_json::json!({ "key": key, "quarantined": true }),
                );
                report.unexpected_exits.push(key.to_string());
                report.quarantined.push(key.to_string());
                if let Some(kind) = kind {
                    if let Some(card) = write_crash_card(kind, key, now_ms) {
                        report.crash_cards.push(card);
                    }
                }
                let notify = {
                    let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    inner.drain_notify.clone()
                };
                notify.notify_all();
            }
            Action::FirstDeath => {
                trace(
                    "false_kill_detected",
                    serde_json::json!({
                        "key": key,
                        "code": exit.code,
                        "signal": exit.signal,
                    }),
                );
                report.unexpected_exits.push(key.to_string());
                if let Err(e) = self.respawn(key, now_ms) {
                    trace(
                        "worker_respawn_failed",
                        serde_json::json!({ "key": key, "error": e }),
                    );
                    let notify = {
                        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(entry) = inner.workers.get_mut(key) {
                            entry.state = WorkerState::Failed;
                            entry.last_error = Some(e);
                        }
                        inner.drain_notify.clone()
                    };
                    // Wake singleflight waiters instead of making them spin
                    // out their 2 s budget on a failed respawn.
                    notify.notify_all();
                } else {
                    report.respawned.push(key.to_string());
                }
            }
        }
    }

    fn respawn(&self, key: &str, now_ms: u64) -> Result<(), String> {
        let (kind, label, warm) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let entry = inner
                .workers
                .get(key)
                .ok_or_else(|| format!("unknown worker {key}"))?;
            (entry.kind, entry.label.clone(), entry.envelope.clone())
        };
        // §6.3.2: a handle that can replace its inner process in place keeps
        // every caller clone valid across the false kill. Take it out first:
        // spawning can block for seconds and must not hold the supervisor
        // lock, while `acquire` parks on `Respawning` in the meantime.
        let existing = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .workers
                .get_mut(key)
                .and_then(|entry| entry.proc.take())
        };
        let mut in_place = false;
        let mut replacement = None;
        if let Some(mut process) = existing {
            match process.respawn_in_place() {
                Ok(true) => {
                    in_place = true;
                    replacement = Some(process);
                }
                Ok(false) => { /* the handle cannot self-respawn: use the factory */ }
                Err(e) => {
                    trace(
                        "worker_respawn_in_place_failed",
                        serde_json::json!({ "key": key, "error": e }),
                    );
                }
            }
        }
        let mut factory_envelope = None;
        let mut process = match replacement {
            Some(process) => process,
            None => {
                let factory = self.spawn.clone().ok_or("no spawn factory")?;
                let mut fresh = factory(kind, &label)?;
                factory_envelope = fresh.envelope.take();
                fresh.process
            }
        };
        // §5: hand the last acknowledged envelope to the replacement. The
        // envelope is advisory: a rejected one means the worker starts cold,
        // never that the respawn fails.
        let envelope = factory_envelope.or(warm);
        if let Some(env) = &envelope {
            let attached = process.adopt_warm_context(env);
            trace(
                "worker_warm_attach",
                serde_json::json!({
                    "key": key,
                    "kind": env.kind.as_str(),
                    "bytes": env.size_bytes(),
                    "adopted": attached,
                }),
            );
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = inner.workers.get_mut(key) {
            entry.proc = Some(process);
            entry.state = WorkerState::Active;
            entry.epoch = entry.epoch.wrapping_add(1);
            entry.last_used_ms = now_ms;
            entry.drain_started_ms = None;
            entry.intentional = false;
            if envelope.is_some() {
                entry.envelope = envelope;
            }
        }
        let notify = inner.drain_notify.clone();
        drop(inner);
        notify.notify_all();
        trace(
            "worker_respawn",
            serde_json::json!({ "key": key, "in_place": in_place }),
        );
        Ok(())
    }

    /// Operator override (`sofuu runtime drain`): stop every idle worker
    /// immediately, without waiting for its TTL. Leased workers are skipped.
    pub fn drain_idle(&self, now_ms: u64) -> SweepReport {
        let mut report = SweepReport::default();
        let keys: Vec<String> = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner
                .workers
                .iter()
                .filter(|(_, e)| e.state == WorkerState::Active && e.leases == 0 && !e.ephemeral)
                .map(|(k, _)| k.clone())
                .collect()
        };
        for key in keys {
            if self.begin_drain(&key, now_ms, &mut report) {
                continue;
            }
            // Agent/UI workers have TTL 0 and never enter the timed path, but
            // an explicit drain still stops them when they are unleased.
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = inner.workers.get_mut(&key) {
                if entry.state == WorkerState::Active && entry.leases == 0 {
                    if let Some(proc) = entry.proc.as_mut() {
                        if proc.identity_matches() {
                            proc.terminate();
                        } else {
                            trace(
                                "worker_signal_refused",
                                serde_json::json!({ "key": key, "signal": "sigterm", "reason": "pid_recycled" }),
                            );
                        }
                    }
                    entry.proc = None;
                    entry.state = WorkerState::Stopped;
                    entry.intentional = true;
                    entry.teardown_ms = Some(now_ms);
                    report.drained.push(key.clone());
                }
            }
        }
        report
    }

    pub fn status(&self, now_ms: u64) -> Vec<WorkerStatus> {
        let tier = BudgetGovernor::global().tier();
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut rows: Vec<WorkerStatus> = inner
            .workers
            .iter()
            .map(|(key, e)| WorkerStatus {
                key: key.clone(),
                kind: e.kind,
                label: e.label.clone(),
                state: e.state,
                epoch: e.epoch,
                leases: e.leases,
                pid: e.proc.as_ref().map(|p| p.pid()),
                instance_uuid: e.proc.as_ref().map(|p| p.instance_uuid().to_string()),
                idle_ms: now_ms.saturating_sub(e.last_used_ms),
                age_ms: now_ms.saturating_sub(e.registered_ms),
                ttl_ms: self.effective_ttl_ms(e, tier),
                deaths_30s: e.deaths.len(),
                last_error: e.last_error.clone(),
                ephemeral: e.ephemeral,
                footprint_bytes: e.footprint_bytes,
                rss_cap_bytes: e.rss_cap_bytes,
            })
            .collect();
        rows.sort_by(|a, b| a.key.cmp(&b.key));
        rows
    }

    /// Live worker PIDs for aggregate footprint sampling.
    pub fn worker_pids(&self) -> Vec<u32> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .workers
            .values()
            .filter_map(|e| e.proc.as_ref().map(|p| p.pid()))
            .filter(|pid| *pid > 1)
            .collect()
    }

    /// The governor snapshot that includes every live worker's footprint.
    pub fn budget_snapshot(&self) -> crate::rt::budget_governor::BudgetSnapshot {
        BudgetGovernor::global().sample_aggregate(&self.worker_pids())
    }

    /// Stop-Before-Spawn: evict unleased standby workers before a heavyweight
    /// spawn so peak RAM stays `max(A, B)` instead of `A + B`.
    pub fn stop_before_spawn(
        &self,
        class: WorkerClass,
        now_ms: u64,
    ) -> Result<SpawnPlan, SupervisorError> {
        let snapshot = self.budget_snapshot();
        let (active, keys_by_class): (Vec<WorkerFootprint>, HashMap<WorkerClass, Vec<String>>) = {
            let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut by_class: HashMap<WorkerClass, Vec<String>> = HashMap::new();
            let mut rows = Vec::new();
            for (key, e) in &inner.workers {
                if e.state != WorkerState::Active {
                    continue;
                }
                rows.push(WorkerFootprint {
                    class: e.kind,
                    bytes: BudgetGovernor::estimate_worker_bytes(e.kind),
                    leased: e.leases > 0,
                });
                by_class.entry(e.kind).or_default().push(key.clone());
            }
            (rows, by_class)
        };
        let plan = BudgetGovernor::plan_spawn(&snapshot, class, &active);
        if let SpawnPlan::StopBeforeSpawn(stops) = &plan {
            let mut report = SweepReport::default();
            for class in stops {
                if let Some(keys) = keys_by_class.get(class) {
                    for key in keys {
                        self.begin_drain(key, now_ms, &mut report);
                    }
                }
            }
            trace(
                "stop_before_spawn",
                serde_json::json!({
                    "spawning": class.as_str(),
                    "stopped_kinds": stops.iter().map(|c| c.as_str()).collect::<Vec<_>>(),
                }),
            );
        }
        Ok(plan)
    }

    /// Pre-spawn admission (U0): Stop-Before-Spawn first, then refuse when the
    /// freed budget still cannot hold the new child. Callers run this
    /// immediately before `spawn()` and fail closed with `E_MEM_BUDGET`.
    pub fn admit_spawn(
        &self,
        class: WorkerClass,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let plan = self.stop_before_spawn(class, now_ms)?;
        if let SpawnPlan::Deny {
            needed_bytes,
            spendable_bytes,
        } = plan
        {
            trace(
                "spawn_refused",
                serde_json::json!({
                    "class": class.as_str(),
                    "needed_bytes": needed_bytes,
                    "spendable_bytes": spendable_bytes,
                }),
            );
            return Err(SupervisorError::MemBudget {
                class,
                needed_bytes,
                spendable_bytes,
            });
        }
        Ok(())
    }

    /// A quiescence check used by the endurance gate: true when no worker is
    /// active and no lease is outstanding.
    pub fn is_quiescent(&self) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .workers
            .values()
            .all(|e| e.state != WorkerState::Active && e.leases == 0)
    }
}

// ── Phase-aware activity scheduler ───────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivePhase {
    Idle,
    Recall,
    Code,
    Ui,
    ToolCall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    NeededNow,
    Standby,
    StopNow,
}

#[derive(Clone, Debug)]
pub struct ActivityScheduler {
    pub phase: ActivePhase,
    pub phase_since_ms: u64,
    pub ui_visible: bool,
    pub ui_hidden_since_ms: Option<u64>,
    pub ui_hidden_grace_ms: u64,
    pub last_tool_ms: u64,
    /// Set once a host has driven the scheduler explicitly. A bare
    /// `Supervisor` (one-shot CLI, unit tests) keeps Plan 1's TTL-only
    /// behaviour instead of evicting on the default `Idle` phase.
    pub engaged: bool,
}

impl Default for ActivityScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl ActivityScheduler {
    pub fn new() -> Self {
        Self {
            phase: ActivePhase::Idle,
            phase_since_ms: 0,
            ui_visible: true,
            ui_hidden_since_ms: None,
            ui_hidden_grace_ms: 2_000,
            last_tool_ms: 0,
            engaged: false,
        }
    }

    pub fn set_phase(&mut self, phase: ActivePhase, now_ms: u64) {
        self.engaged = true;
        if self.phase != phase {
            trace(
                "phase_change",
                serde_json::json!({ "from": self.phase, "to": phase }),
            );
        }
        self.phase = phase;
        self.phase_since_ms = now_ms;
        if phase == ActivePhase::ToolCall {
            self.last_tool_ms = now_ms;
        }
    }

    pub fn set_ui_visible(&mut self, visible: bool, now_ms: u64) {
        self.engaged = true;
        if self.ui_visible == visible {
            return;
        }
        self.ui_visible = visible;
        self.ui_hidden_since_ms = (!visible).then_some(now_ms);
        trace("ui_visibility", serde_json::json!({ "visible": visible }));
    }

    /// Which scheduling bucket a class is in RIGHT NOW.
    pub fn need(&self, class: WorkerClass, now_ms: u64) -> Need {
        let ui_past_grace = self.ui_hidden_since_ms.is_some_and(|t| {
            !self.ui_visible && now_ms.saturating_sub(t) >= self.ui_hidden_grace_ms
        });
        match (self.phase, class) {
            (_, WorkerClass::Coordinator | WorkerClass::Micro) => Need::Standby,
            // Companions and user subprocesses are caller-owned: neither the
            // phase nor the visibility clock may evict them.
            (_, WorkerClass::Emu | WorkerClass::Subprocess) => Need::Standby,
            // A window that is on screen is needed in every phase; a window
            // that was just hidden keeps a short grace window for the close
            // animation before it becomes a teardown candidate.
            (_, WorkerClass::Ui) if self.ui_visible => Need::NeededNow,
            (_, WorkerClass::Ui) if ui_past_grace => Need::StopNow,
            (_, WorkerClass::Ui) => Need::Standby,
            (ActivePhase::Idle, WorkerClass::Brain | WorkerClass::Mcp) => Need::Standby,
            (ActivePhase::Idle, WorkerClass::Agent) => Need::StopNow,
            (ActivePhase::Recall, WorkerClass::Brain) => Need::NeededNow,
            (ActivePhase::Recall, WorkerClass::Agent) => Need::NeededNow,
            (ActivePhase::Recall, WorkerClass::Mcp) => Need::Standby,
            (ActivePhase::Code, WorkerClass::Agent) => Need::NeededNow,
            (ActivePhase::Code, WorkerClass::Brain) => Need::Standby,
            (ActivePhase::Code, WorkerClass::Mcp) => Need::StopNow,
            (ActivePhase::ToolCall, WorkerClass::Mcp) => Need::NeededNow,
            (ActivePhase::ToolCall, WorkerClass::Agent) => Need::NeededNow,
            (ActivePhase::ToolCall, WorkerClass::Brain) => Need::Standby,
            (ActivePhase::Ui, WorkerClass::Agent) => Need::Standby,
            (ActivePhase::Ui, WorkerClass::Brain) => Need::Standby,
            (ActivePhase::Ui, WorkerClass::Mcp) => Need::Standby,
        }
    }

    /// The classes that may be stopped immediately: StopNow and unleased.
    pub fn stop_now(&self, now_ms: u64, leases: impl Fn(WorkerClass) -> u32) -> Vec<WorkerClass> {
        [
            WorkerClass::Brain,
            WorkerClass::Ui,
            WorkerClass::Agent,
            WorkerClass::Mcp,
        ]
        .into_iter()
        .filter(|c| self.need(*c, now_ms) == Need::StopNow && leases(*c) == 0)
        .collect()
    }
}

// ── Lifecycle tracing ────────────────────────────────────────────────────

static TRACE_SEQ: AtomicU64 = AtomicU64::new(1);

/// Emit one structured lifecycle event. Disabled unless
/// `SOFUU_TRACE_LIFECYCLE=1`; writes JSON lines to `SOFUU_LIFECYCLE_LOG` when
/// set, else `.sofuu/logs/lifecycle.jsonl` best effort, and mirrors to stderr
/// so an operator watching the console sees it too.
pub fn trace(event: &str, fields: serde_json::Value) {
    if std::env::var_os("SOFUU_TRACE_LIFECYCLE").is_none() {
        return;
    }
    let seq = TRACE_SEQ.fetch_add(1, Ordering::Relaxed);
    let line = serde_json::json!({
        "ts_ms": now_ms(),
        "seq": seq,
        "pid": std::process::id(),
        "event": event,
        "fields": fields,
    });
    eprintln!("[lifecycle] {line}");
    let path = std::env::var("SOFUU_LIFECYCLE_LOG")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::Path::new(".sofuu")
                .join("logs")
                .join("lifecycle.jsonl")
        });
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = writeln!(f, "{line}");
    }
}

fn write_crash_card(kind: WorkerClass, key: &str, now_ms: u64) -> Option<String> {
    let dir = std::env::var_os("SOFUU_CRASH_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(".sofuu").join("crashes"));
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join(format!(
        "worker-{}-{}-{}.json",
        kind.as_str(),
        std::process::id(),
        now_ms
    ));
    let card = serde_json::json!({
        "diagnostic": {
            "code": E_WORKER_CRASH_LOOP,
            "class": "worker-crash-loop",
            "message": format!(
                "{} worker {} died unexpectedly >= {} times in {} s; respawn is quarantined",
                kind.as_str(), key, CRASH_QUARANTINE_COUNT, CRASH_WINDOW_MS / 1000
            ),
        },
        "worker": { "key": key, "kind": kind.as_str() },
        "created_ms": now_ms,
        "pid": std::process::id(),
    });
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&card).ok()?).ok()?;
    if !crate::rt::wal::publish_paths(&tmp, &path) {
        return None;
    }
    Some(path.display().to_string())
}

fn now_ms() -> u64 {
    use std::sync::OnceLock;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

// ── Tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::budget_governor::MIB;

    struct MockProc {
        pid: u32,
        uuid: String,
        exit_on_ack: bool,
        reply: Mutex<MockReply>,
        ack_envelope: Mutex<Option<Envelope>>,
        adopted: Arc<Mutex<Vec<String>>>,
        exited: Mutex<Option<WorkerExit>>,
        prepared_epochs: Mutex<Vec<u64>>,
        killed: Mutex<bool>,
    }

    #[derive(Clone)]
    enum MockReply {
        Ack,
        Nack,
    }

    impl MockProc {
        fn new(pid: u32, uuid: &str) -> Box<Self> {
            Box::new(Self {
                pid,
                uuid: uuid.to_string(),
                exit_on_ack: true,
                reply: Mutex::new(MockReply::Ack),
                ack_envelope: Mutex::new(None),
                adopted: Arc::new(Mutex::new(Vec::new())),
                exited: Mutex::new(None),
                prepared_epochs: Mutex::new(Vec::new()),
                killed: Mutex::new(false),
            })
        }
        fn with_reply(pid: u32, uuid: &str, reply: MockReply) -> Box<Self> {
            let mut p = Self::new(pid, uuid);
            *p.reply.get_mut().unwrap() = reply;
            p
        }
        fn with_envelope(pid: u32, uuid: &str, envelope: Envelope) -> Box<Self> {
            let mut p = Self::new(pid, uuid);
            *p.ack_envelope.get_mut().unwrap() = Some(envelope);
            p
        }
        fn with_adopt_sink(pid: u32, uuid: &str, sink: Arc<Mutex<Vec<String>>>) -> Box<Self> {
            let mut p = Self::new(pid, uuid);
            p.adopted = sink;
            p
        }
        fn force_exit(&self) {
            *self.exited.lock().unwrap() = Some(WorkerExit {
                code: None,
                signal: Some(9),
            });
        }
    }

    impl WorkerProcess for MockProc {
        fn pid(&self) -> u32 {
            self.pid
        }
        fn instance_uuid(&self) -> &str {
            &self.uuid
        }
        fn try_exit(&mut self) -> Option<WorkerExit> {
            self.exited.lock().unwrap().clone()
        }
        fn prepare_shutdown(&mut self, epoch: u64) -> PrepareReply {
            self.prepared_epochs.lock().unwrap().push(epoch);
            let reply = self.reply.lock().unwrap().clone();
            match reply {
                MockReply::Ack => {
                    if self.exit_on_ack {
                        *self.exited.lock().unwrap() = Some(WorkerExit {
                            code: Some(0),
                            signal: None,
                        });
                    }
                    PrepareReply::AckReady {
                        envelope: self.ack_envelope.lock().unwrap().clone(),
                        stats: DrainStats {
                            active_leases: 0,
                            in_flight_rpcs: 0,
                            dirty_wal_queue: 0,
                            critical_guards: 0,
                        },
                    }
                }
                MockReply::Nack => PrepareReply::NackBusy {
                    epoch,
                    stats: DrainStats {
                        active_leases: 1,
                        in_flight_rpcs: 1,
                        dirty_wal_queue: 0,
                        critical_guards: 0,
                    },
                },
            }
        }
        fn terminate(&mut self) {
            *self.exited.lock().unwrap() = Some(WorkerExit {
                code: None,
                signal: Some(15),
            });
        }
        fn kill(&mut self) {
            *self.killed.lock().unwrap() = true;
            *self.exited.lock().unwrap() = Some(WorkerExit {
                code: None,
                signal: Some(9),
            });
        }
        fn adopt_warm_context(&mut self, envelope: &Envelope) -> bool {
            self.adopted.lock().unwrap().push(envelope.cache_key());
            envelope.kind == crate::rt::continuity::EnvelopeKind::Brain
        }
    }

    fn sup(brain_ttl: u64, mcp_ttl: u64) -> Arc<Supervisor> {
        Supervisor::with_options(
            Some(brain_ttl),
            Some(mcp_ttl),
            None,
            Arc::new(ContinuityCache::with_caps(
                std::env::temp_dir().join(format!("sofuu-sup-{}-{}", std::process::id(), now_ms())),
                64 * 1024,
                32 * MIB,
            )),
        )
    }

    #[test]
    fn an_leased_worker_is_never_drained() {
        let s = sup(10, 10);
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::new(101, "i-1"),
                None,
                0,
            )
            .unwrap();
        let _lease = s.acquire(&key, 0).unwrap();
        // TTL is 10ms; sweep at t=1000 must NOT drain a leased worker.
        let report = s.sweep(1000);
        assert!(report.drained.is_empty());
        assert_eq!(s.state(&key), Some(WorkerState::Active));
        // Once the lease drops, the next sweep drains it.
        drop(_lease);
        let report = s.sweep(1000);
        assert_eq!(report.drained, vec![key.clone()]);
        assert_eq!(s.state(&key), Some(WorkerState::Stopped));
    }

    #[test]
    fn nack_busy_aborts_the_teardown_and_keeps_the_worker() {
        let s = sup(10, 10);
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::with_reply(102, "i-2", MockReply::Nack),
                None,
                0,
            )
            .unwrap();
        let report = s.sweep(1000);
        assert!(report.drained.is_empty());
        assert_eq!(s.state(&key), Some(WorkerState::Active));
    }

    #[test]
    fn ack_ready_is_an_intentional_clean_teardown() {
        let s = sup(10, 10);
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::new(103, "i-3"),
                None,
                0,
            )
            .unwrap();
        s.sweep(1000);
        assert_eq!(s.state(&key), Some(WorkerState::Stopped));
        // Reaping a stopped worker is not a false kill.
        let report = s.sweep(2000);
        assert!(report.unexpected_exits.is_empty());
        assert!(s.is_quiescent());
    }

    #[test]
    fn respawn_hands_the_ack_envelope_to_the_replacement() {
        let sink = Arc::new(Mutex::new(Vec::new()));
        let factory_sink = sink.clone();
        let s = Supervisor::with_options(
            Some(10),
            Some(10),
            Some(Arc::new(move |_kind, _label| {
                Ok(NewWorker {
                    label: "brain".to_string(),
                    process: MockProc::with_adopt_sink(210, "i-warm-2", factory_sink.clone()),
                    envelope: None,
                })
            })),
            Arc::new(ContinuityCache::with_caps(
                std::env::temp_dir().join(format!("sofuu-sup-warm-{}", std::process::id())),
                64 * 1024,
                32 * MIB,
            )),
        );
        let envelope = Envelope::new(
            crate::rt::continuity::EnvelopeKind::Brain,
            "/tmp/warm-store",
            7,
            true,
            serde_json::json!({ "snippets": ["alpha"] }),
        );
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::with_envelope(211, "i-warm-1", envelope),
                None,
                0,
            )
            .unwrap();
        s.sweep(1000);
        assert_eq!(s.state(&key), Some(WorkerState::Stopped));
        let lease = s.acquire(&key, 2000).expect("on-demand respawn");
        assert_eq!(s.state(&key), Some(WorkerState::Active));
        assert_eq!(
            *sink.lock().unwrap(),
            vec!["brain:/tmp/warm-store".to_string()],
            "the replacement adopted the envelope saved by the ACK"
        );
        drop(lease);
    }

    #[test]
    fn an_unexpected_exit_is_classified_and_respawned_once() {
        let s = Supervisor::with_options(
            Some(10_000),
            Some(10_000),
            Some(Arc::new(|_kind, _label| {
                Ok(NewWorker {
                    label: "brain".to_string(),
                    process: MockProc::new(200, "i-respawn"),
                    envelope: None,
                })
            })),
            Arc::new(ContinuityCache::with_caps(
                std::env::temp_dir().join(format!("sofuu-sup-respawn-{}", std::process::id())),
                64 * 1024,
                32 * MIB,
            )),
        );
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::new(104, "i-4"),
                None,
                0,
            )
            .unwrap();
        // Force the live proc to exit without a PrepareShutdown.
        {
            let mut inner = s.inner.lock().unwrap();
            let proc = inner.workers.get_mut(&key).unwrap().proc.as_mut().unwrap();
            // Downcast is impossible through the trait object; use the mock's
            // own behaviour instead: replace the process with one already dead.
            let dead = MockProc::new(104, "i-4");
            dead.force_exit();
            *proc = dead;
        }
        let report = s.sweep(1000);
        assert_eq!(report.unexpected_exits, vec![key.clone()]);
        assert_eq!(report.respawned, vec![key.clone()]);
        assert_eq!(s.state(&key), Some(WorkerState::Active));
        assert_eq!(s.worker_pids(), vec![200]);
    }

    #[test]
    fn three_unexpected_exits_in_the_window_quarantine_the_class() {
        let s = sup(10_000, 10_000);
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::new(105, "i-5"),
                None,
                0,
            )
            .unwrap();
        let mut now = 0u64;
        let mut last_report = SweepReport::default();
        for _ in 0..CRASH_QUARANTINE_COUNT {
            now += 1_000;
            {
                let mut inner = s.inner.lock().unwrap();
                let dead = MockProc::new(105, "i-5");
                dead.force_exit();
                inner.workers.get_mut(&key).unwrap().proc = Some(dead);
            }
            last_report = s.sweep(now);
            assert!(last_report.unexpected_exits.contains(&key));
        }
        assert_eq!(s.state(&key), Some(WorkerState::Quarantined));
        assert!(last_report.quarantined.contains(&key));
        assert!(matches!(
            s.acquire(&key, now),
            Err(SupervisorError::Quarantined(_))
        ));
        let report = s.sweep(now + 1_000);
        assert!(
            report.quarantined.is_empty(),
            "no repeated quarantine event"
        );
    }

    #[test]
    fn thrash_backoff_doubles_the_ttl_after_a_fast_re_request() {
        let s = sup(100, 100);
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::new(106, "i-6"),
                None,
                0,
            )
            .unwrap();
        s.sweep(1000); // drained at t=1000
        assert_eq!(s.state(&key), Some(WorkerState::Stopped));
        // Re-request inside 5s. The supervisor hands the caller a new lease on
        // a fresh instance registered under the SAME key.
        let fresh = MockProc::new(107, "i-6");
        {
            let mut inner = s.inner.lock().unwrap();
            let entry = inner.workers.get_mut(&key).unwrap();
            entry.proc = Some(fresh);
            entry.state = WorkerState::Active;
            entry.last_used_ms = 1500;
        }
        let _lease = s.acquire(&key, 1500).unwrap();
        let row = s.status(1500).into_iter().find(|r| r.key == key).unwrap();
        assert_eq!(row.ttl_ms, 200, "100ms base TTL doubled by thrash backoff");
    }

    #[test]
    fn idempotency_barrier_never_replays_a_side_effect() {
        assert_eq!(
            classify_replay(IdempotencyClass::IdempotentRead, "op-1", None),
            ReplayDirective::Replay
        );
        assert_eq!(
            classify_replay(IdempotencyClass::IdempotentKeyedWrite, "op-2", Some("ckpt")),
            ReplayDirective::CheckCommitted {
                op_id: "op-2".to_string()
            }
        );
        match classify_replay(
            IdempotencyClass::NonIdempotentSideEffect,
            "op-3",
            Some("ckpt-3"),
        ) {
            ReplayDirective::RefuseInterrupted {
                code,
                op_id,
                checkpoint_id,
            } => {
                assert_eq!(code, E_WORKER_INTERRUPTED_MID_OP);
                assert_eq!(op_id, "op-3");
                assert_eq!(checkpoint_id.as_deref(), Some("ckpt-3"));
            }
            other => panic!("side effect must refuse, got {other:?}"),
        }
    }

    #[test]
    fn phase_scheduler_stops_workers_that_are_not_part_of_the_phase() {
        let mut sched = ActivityScheduler::new();
        sched.set_phase(ActivePhase::Recall, 100);
        assert_eq!(sched.need(WorkerClass::Brain, 100), Need::NeededNow);
        assert_eq!(sched.need(WorkerClass::Mcp, 100), Need::Standby);
        sched.set_phase(ActivePhase::Code, 200);
        assert_eq!(sched.need(WorkerClass::Agent, 200), Need::NeededNow);
        assert_eq!(sched.need(WorkerClass::Mcp, 200), Need::StopNow);
        assert_eq!(sched.need(WorkerClass::Brain, 200), Need::Standby);
        assert_eq!(
            sched.stop_now(200, |_| 0),
            vec![WorkerClass::Mcp],
            "MCP is not part of the coding phase"
        );
        assert!(sched
            .stop_now(200, |c| if c == WorkerClass::Mcp { 1 } else { 0 })
            .is_empty());
    }

    #[test]
    fn activity_scheduler_phase_churn_benchmark() {
        let phases = [
            ActivePhase::Recall,
            ActivePhase::Code,
            ActivePhase::ToolCall,
            ActivePhase::Ui,
            ActivePhase::Idle,
        ];
        let mut sched = ActivityScheduler::new();
        let t0 = std::time::Instant::now();
        let transitions = 100_000usize;
        for i in 0..transitions {
            sched.set_phase(phases[i % phases.len()], i as u64);
            let _ = sched.stop_now(i as u64, |_| 0);
        }
        let elapsed = t0.elapsed();
        let per = elapsed.as_nanos() as f64 / transitions as f64;
        println!(
            "[bench] ActivityScheduler phase churn: {transitions} transitions in {:?} ({per:.1} ns/transition)",
            elapsed
        );
        assert!(per < 20_000.0, "phase churn too slow: {per:.1} ns/transition");
    }

    #[test]
    fn a_hidden_ui_becomes_stop_now_after_its_grace_window() {
        let mut sched = ActivityScheduler::new();
        sched.set_phase(ActivePhase::Code, 0);
        sched.set_ui_visible(false, 100);
        assert_eq!(sched.need(WorkerClass::Ui, 500), Need::Standby);
        assert_eq!(sched.need(WorkerClass::Ui, 2_100), Need::StopNow);
    }

    #[test]
    fn a_stopped_worker_is_respawned_on_the_next_lease() {
        let s = Supervisor::with_options(
            Some(10),
            Some(10),
            Some(Arc::new(|_kind, _label| {
                Ok(NewWorker {
                    label: "brain".to_string(),
                    process: MockProc::new(300, "i-next"),
                    envelope: None,
                })
            })),
            Arc::new(ContinuityCache::with_caps(
                std::env::temp_dir().join(format!("sofuu-sup-ondemand-{}", std::process::id())),
                64 * 1024,
                32 * MIB,
            )),
        );
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::new(109, "i-9"),
                None,
                0,
            )
            .unwrap();
        s.sweep(1_000);
        assert_eq!(s.state(&key), Some(WorkerState::Stopped));
        let _lease = s.acquire(&key, 2_000).expect("on-demand respawn");
        assert_eq!(s.state(&key), Some(WorkerState::Active));
        assert_eq!(s.worker_pids(), vec![300]);
    }

    #[test]
    fn stop_before_spawn_marks_the_spawn_and_stops_standby() {
        let s = sup(10, 10);
        let key = s
            .register(
                WorkerClass::Mcp,
                "blender",
                MockProc::new(108, "i-8"),
                None,
                0,
            )
            .unwrap();
        // A leased MCP must never be proposed for eviction.
        let _lease = s.acquire(&key, 0).unwrap();
        let plan = s.stop_before_spawn(WorkerClass::Ui, 0).unwrap();
        assert!(
            !matches!(&plan, SpawnPlan::StopBeforeSpawn(v) if v.contains(&WorkerClass::Mcp)),
            "a leased MCP must never be proposed for eviction"
        );
        // Any of Allow / StopBeforeSpawn / Deny is a legitimate answer for
        // this host at this instant; the invariant under test is that a
        // leased worker is never the thing offered up.
        assert_eq!(s.state(&key), Some(WorkerState::Active));
    }

    // ── U0/U1/U3: ephemeral slots, phase eviction, RSS watchdog ─────────

    #[test]
    fn an_ephemeral_slot_is_visible_but_never_ttl_drained() {
        let s = sup(10, 10);
        let key = s
            .register_ephemeral(
                WorkerClass::Subprocess,
                "spawn",
                MockProc::new(301, "eph-1"),
                None,
                0,
            )
            .unwrap();
        let rows = s.status(5_000);
        let row = rows.iter().find(|r| r.key == key).expect("slot is visible");
        assert!(row.ephemeral);
        assert_eq!(row.ttl_ms, 0, "a caller-owned child has no supervisor TTL");
        assert_eq!(row.pid, Some(301));
        assert_eq!(row.kind, WorkerClass::Subprocess);
        assert!(s.worker_pids().contains(&301));

        // A 10 ms class TTL must not touch it: the spawner owns the lifetime.
        let report = s.sweep(5_000);
        assert!(report.drained.is_empty(), "{report:?}");
        assert_eq!(s.state(&key), Some(WorkerState::Active));

        assert!(s.unregister_ephemeral(&key));
        assert!(s.status(5_000).iter().all(|r| r.key != key));
        assert!(!s.unregister_ephemeral(&key), "forgetting twice is a no-op");
    }

    #[test]
    fn unregister_ephemeral_never_removes_a_handshaken_worker() {
        let s = sup(60_000, 60_000);
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::new(302, "i-owned"),
                None,
                0,
            )
            .unwrap();
        assert!(!s.unregister_ephemeral(&key));
        assert_eq!(s.state(&key), Some(WorkerState::Active));
    }

    #[test]
    fn phase_eviction_stops_an_unneeded_class_on_the_sweep() {
        let s = sup(60_000, 60_000);
        s.register(
            WorkerClass::Mcp,
            "blender",
            MockProc::new(303, "i-mcp"),
            None,
            0,
        )
        .unwrap();
        s.register(
            WorkerClass::Brain,
            "brain",
            MockProc::new(304, "i-brain"),
            None,
            0,
        )
        .unwrap();
        // Not engaged: a bare supervisor keeps Plan 1's TTL-only behaviour.
        assert!(s.sweep(1_000).drained.is_empty());

        s.set_phase(ActivePhase::Code, 1_000);
        let report = s.sweep(1_100);
        assert!(report.drained.contains(&"i-mcp".to_string()), "{report:?}");
        assert!(
            !report.drained.contains(&"i-brain".to_string()),
            "the brain is standby in Code, not garbage"
        );
        assert_eq!(s.state("i-mcp"), Some(WorkerState::Stopped));
        assert_eq!(s.state("i-brain"), Some(WorkerState::Active));
    }

    #[test]
    fn a_visible_window_is_never_phase_evicted() {
        let s = sup(60_000, 60_000);
        s.register(
            WorkerClass::Ui,
            "window",
            MockProc::new(305, "i-ui"),
            None,
            0,
        )
        .unwrap();
        s.set_ui_visible(true, 0);
        s.set_phase(ActivePhase::Idle, 0);
        assert!(s.sweep(10_000).drained.is_empty());
        // Hiding it starts the grace clock; after that the renderer is a
        // teardown candidate in every phase.
        s.set_ui_visible(false, 10_000);
        let report = s.sweep(20_000);
        assert_eq!(report.drained, vec!["i-ui".to_string()]);
    }

    #[test]
    fn a_sustained_rss_breach_kills_on_the_second_sweep() {
        if std::env::var_os("SOFUU_NO_RSS_WATCHDOG").is_some() {
            return; // operator escape hatch is on for this host
        }
        let s = sup(60_000, 60_000);
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("spawn sleep");
        // A 1-byte ceiling makes any live process a sustained breach, so the
        // test exercises the two-sample rule without allocating 80 MB.
        let key = s
            .register_ephemeral(
                WorkerClass::Subprocess,
                "spawn",
                Box::new(PidOnly::new(child.id(), "spawn")),
                Some(1),
                0,
            )
            .unwrap();
        let first = s.sweep(1_000);
        assert!(first.mem_killed.is_empty(), "one sample is noise: {first:?}");
        let second = s.sweep(1_250);
        assert_eq!(second.mem_killed, vec![key.clone()]);
        assert!(
            s.status(1_300).iter().all(|r| r.key != key),
            "an ephemeral kill forgets the slot in the same tick"
        );
        // The child was signalled; the test owns the reap.
        let _ = child.wait();
    }

    #[test]
    fn supervisor_errors_carry_a_stable_code() {
        assert_eq!(
            SupervisorError::MemBudget {
                class: WorkerClass::Emu,
                needed_bytes: 1,
                spendable_bytes: 0,
            }
            .code(),
            "E_MEM_BUDGET"
        );
        assert_eq!(
            SupervisorError::Quarantined("k".into()).code(),
            "E_WORKER_CRASH_LOOP"
        );
        assert_eq!(
            SupervisorError::NotAWorker(WorkerClass::Coordinator).code(),
            "E_WORKER_STATE"
        );
    }

    // ── §6.1.4 kernel exit watching ─────────────────────────────────────

    /// A real child plus the start time captured at handshake, so the
    /// supervisor can exercise the kqueue/pidfd path instead of the
    /// mock fallback.
    struct RealProc {
        child: std::process::Child,
        uuid: String,
        start: u64,
        signalled: Arc<std::sync::atomic::AtomicBool>,
    }

    impl WorkerProcess for RealProc {
        fn pid(&self) -> u32 {
            self.child.id()
        }
        fn instance_uuid(&self) -> &str {
            &self.uuid
        }
        fn start_time(&self) -> Option<u64> {
            Some(self.start)
        }
        fn try_exit(&mut self) -> Option<WorkerExit> {
            use std::os::unix::process::ExitStatusExt;
            match self.child.try_wait() {
                Ok(Some(status)) => Some(WorkerExit {
                    code: status.code(),
                    signal: status.signal(),
                }),
                Ok(None) => None,
                Err(_) => Some(WorkerExit {
                    code: None,
                    signal: None,
                }),
            }
        }
        fn prepare_shutdown(&mut self, epoch: u64) -> PrepareReply {
            PrepareReply::NackBusy {
                epoch,
                stats: DrainStats {
                    active_leases: 0,
                    in_flight_rpcs: 0,
                    dirty_wal_queue: 0,
                    critical_guards: 0,
                },
            }
        }
        fn terminate(&mut self) {
            self.signalled
                .store(true, std::sync::atomic::Ordering::SeqCst);
            // SAFETY: test child; identity was checked by the caller.
            unsafe { libc::kill(self.pid() as libc::pid_t, libc::SIGTERM) };
        }
        fn kill(&mut self) {
            self.signalled
                .store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = self.child.kill();
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn spawn_sleep() -> std::process::Child {
        std::process::Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn /bin/sleep")
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn clean_teardown_and_an_external_kill_are_classified_differently() {
        // Clean: PrepareShutdown -> ACK_READY -> exit. No kernel event needed.
        let clean = sup(10, 10);
        let clean_key = clean
            .register(
                WorkerClass::Brain,
                "brain",
                MockProc::new(410, "i-clean"),
                None,
                0,
            )
            .unwrap();
        let report = clean.sweep(1_000);
        assert_eq!(report.drained, vec![clean_key.clone()]);
        assert!(report.unexpected_exits.is_empty(), "ACK is not a false kill");
        assert_eq!(clean.state(&clean_key), Some(WorkerState::Stopped));

        // Unexpected: someone SIGKILLs the worker. The kernel watch is the
        // only reason the supervisor learns about it; there is no waitpid
        // probe on every tick.
        let child = spawn_sleep();
        let pid = child.id();
        let start = process_start_abstime(pid).expect("child start time");
        let s = sup(60_000, 60_000);
        let signalled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                Box::new(RealProc {
                    child,
                    uuid: "i-watch".to_string(),
                    start,
                    signalled: signalled.clone(),
                }),
                None,
                0,
            )
            .unwrap();
        // Install the watch while the child is alive.
        let idle = s.sweep(1_000);
        assert!(idle.unexpected_exits.is_empty());
        assert_eq!(s.exit_watch_stats().registered, 1);
        // SAFETY: the test owns this child and deliberately kills it.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut report = SweepReport::default();
        while Instant::now() < deadline {
            report = s.sweep(2_000);
            if !report.unexpected_exits.is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(report.unexpected_exits, vec![key.clone()]);
        let stats = s.exit_watch_stats();
        assert!(
            stats.events >= 1,
            "classification must come from the kernel watch: {stats:?}"
        );
        assert_eq!(
            stats.fallback_polls, 0,
            "a watched child must never be waitpid-polled after registration"
        );
        assert_eq!(
            stats.registration_probes, 1,
            "the spawn-to-first-tick race is closed exactly once"
        );
        assert!(!signalled.load(std::sync::atomic::Ordering::SeqCst));
    }

    /// A handle with no real child: proves the *signal guard* independently
    /// of std's `Child`, which owns a live PID and would keep it reserved.
    struct IdentityOnlyProc {
        pid: u32,
        uuid: String,
        start: u64,
        signalled: Arc<std::sync::atomic::AtomicBool>,
    }

    impl WorkerProcess for IdentityOnlyProc {
        fn pid(&self) -> u32 {
            self.pid
        }
        fn instance_uuid(&self) -> &str {
            &self.uuid
        }
        fn start_time(&self) -> Option<u64> {
            Some(self.start)
        }
        fn try_exit(&mut self) -> Option<WorkerExit> {
            None
        }
        fn prepare_shutdown(&mut self, _epoch: u64) -> PrepareReply {
            PrepareReply::AckReady {
                envelope: None,
                stats: DrainStats {
                    active_leases: 0,
                    in_flight_rpcs: 0,
                    dirty_wal_queue: 0,
                    critical_guards: 0,
                },
            }
        }
        fn terminate(&mut self) {
            self.signalled
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        fn kill(&mut self) {
            self.signalled
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn a_recycled_pid_is_never_signalled() {
        let mut decoy = spawn_sleep();
        let pid = decoy.id();
        let started = process_start_abstime(pid).expect("decoy start time");
        assert!(process_identity_matches(pid, Some(started)));

        // The watcher refuses to attach to an unverifiable identity: no start
        // time, or a start time that belongs to a previous incarnation.
        let mut no_claim = ExitWatcher::new();
        let (_, fallback) = no_claim.poll(&[(pid, None)]);
        assert_eq!(fallback, vec![pid]);
        assert_eq!(no_claim.stats().registered, 0);

        let mut stale_watch = ExitWatcher::new();
        let (_, fallback) = stale_watch.poll(&[(pid, Some(started.wrapping_add(1)))]);
        assert_eq!(fallback, vec![pid]);
        assert_eq!(stale_watch.stats().identity_mismatches, 1);

        // The supervisor refuses to signal a handle whose start time no
        // longer matches the live PID. `force_hung` is the escalation path
        // that would otherwise send SIGKILL.
        let signalled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s = sup(10_000, 10_000);
        let key = s
            .register(
                WorkerClass::Brain,
                "brain",
                Box::new(IdentityOnlyProc {
                    pid,
                    uuid: "i-recycled".to_string(),
                    start: started.wrapping_add(1),
                    signalled: signalled.clone(),
                }),
                None,
                0,
            )
            .unwrap();
        {
            let mut inner = s.inner.lock().unwrap();
            let entry = inner.workers.get_mut(&key).unwrap();
            entry.state = WorkerState::Draining;
            entry.drain_started_ms = Some(0);
        }
        let mut report = SweepReport::default();
        s.force_hung(&key, 10_000, &mut report);
        assert!(
            !signalled.load(std::sync::atomic::Ordering::SeqCst),
            "a recycled PID must not receive SIGKILL"
        );
        assert_eq!(s.state(&key), Some(WorkerState::Stopped));
        assert!(
            decoy_still_alive(pid),
            "the unrelated process that inherited the PID must survive"
        );
        let _ = decoy.kill();
        let _ = decoy.wait();
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn a_death_before_the_first_watch_is_still_probed() {
        let mut child = spawn_sleep();
        let pid = child.id();
        let start = process_start_abstime(pid).expect("child start time");
        // SAFETY: own child; kill it before any watch exists.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
        std::thread::sleep(Duration::from_millis(50));
        let mut watcher = ExitWatcher::new();
        let (_events, probes) = watcher.poll(&[(pid, Some(start))]);
        assert!(
            probes.contains(&pid),
            "a newly installed watch must probe once for a past exit: {probes:?}"
        );
        // The caller's try_exit is authoritative and reaps the zombie.
        assert!(child.try_wait().expect("try_wait").is_some());
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    fn decoy_still_alive(pid: u32) -> bool {
        // SAFETY: signal 0 probes liveness without delivering a signal.
        unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn pid_only_try_exit_reports_exit_without_stealing_wait_status() {
        let mut child = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg("exit 7")
            .spawn()
            .expect("spawn sh");
        let pid = child.id();
        let mut proc = PidOnly::new(pid, "emu-serve");
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut exit = None;
        while Instant::now() < deadline {
            exit = proc.try_exit();
            if exit.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let exit = exit.expect("PidOnly::try_exit must report a dead child");
        assert_eq!(exit.code, Some(7), "exit status must be observed: {exit:?}");
        // WNOWAIT left the status for the real owner (std Child::wait).
        let status = child.wait().expect("owner still reaps its child");
        assert_eq!(status.code(), Some(7), "the owner must get the real wait status");
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn ephemeral_emu_slot_clears_on_sweep_after_idle_exit() {
        // LC2: an emu-serve child that exits on its own idle timer is observed
        // by PidOnly::try_exit on the next sweep without stealing its wait
        // status, so the phantom slot and its 256 MiB budget claim disappear.
        let mut child = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg("sleep 0.05; exit 0")
            .spawn()
            .expect("spawn sh");
        let pid = child.id();
        let s = sup(60_000, 60_000);
        let key = s
            .register_ephemeral(
                WorkerClass::Emu,
                "emu-serve",
                Box::new(PidOnly::new(pid, "emu-serve")),
                None,
                0,
            )
            .unwrap();
        std::thread::sleep(Duration::from_millis(250));
        let report = s.sweep(1_000);
        assert!(
            report.drained.contains(&key),
            "an exited emu-serve slot must clear on the first sweep: {report:?}"
        );
        assert!(s.status(1_100).iter().all(|r| r.key != key));
        let status = child.wait().expect("owner still reaps its child");
        assert!(status.success());
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn ephemeral_mcp_slot_is_evicted_on_phase_code() {
        let child = spawn_sleep();
        let pid = child.id();
        let s = sup(60_000, 60_000);
        let key = s
            .register_ephemeral(
                WorkerClass::Mcp,
                "mcp",
                Box::new(PidOnly::new(pid, "mcp")),
                None,
                0,
            )
            .unwrap();
        s.set_phase(ActivePhase::Code, 1_000);
        let report = s.sweep(1_100);
        assert!(
            report.drained.contains(&key),
            "Code phase must reap the ephemeral MCP slot: {report:?}"
        );
        assert!(s.status(1_200).iter().all(|r| r.key != key));
        let mut child = child;
        let _ = child.wait();
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn rss_cap_skips_a_mismatched_start_time() {
        if std::env::var_os("SOFUU_NO_RSS_WATCHDOG").is_some() {
            return;
        }
        let mut child = spawn_sleep();
        let pid = child.id();
        let mut proc = PidOnly::new(pid, "spawn");
        proc.start_time = proc.start_time.map(|t| t.wrapping_add(1));
        let s = sup(60_000, 60_000);
        let key = s
            .register_ephemeral(
                WorkerClass::Subprocess,
                "spawn",
                Box::new(proc),
                Some(1),
                0,
            )
            .unwrap();
        let first = s.sweep(1_000);
        let second = s.sweep(1_250);
        assert!(first.mem_killed.is_empty(), "{first:?}");
        assert!(second.mem_killed.is_empty(), "{second:?}");
        assert!(
            s.status(1_300)
                .iter()
                .find(|r| r.key == key)
                .is_some_and(|r| r.footprint_bytes.is_none()),
            "a mismatched PID must not be sampled for its footprint"
        );
        assert!(decoy_still_alive(pid), "the unrelated process must survive");
        let _ = child.kill();
        let _ = child.wait();
    }
}
