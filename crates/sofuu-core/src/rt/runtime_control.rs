// rt/runtime_control.rs — the coordinator control socket, the runtime
// registry behind `sofuu runtime drain|status`, and the process-wide
// coordinator installation used by managed commands
// (PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE §4.4/§7 L1–L2).
//
// A one-shot CLI command never installs a coordinator: it pays no supervisor
// tax. Managed commands (`chat`, `serve`, `agent`, `ui`) install one, which:
//
//   * publishes a 0600 registry entry under `~/.sofuu/run/`,
//   * serves `drain`/`status` on a 0600 Unix socket,
//   * ticks the supervisor every 250 ms for TTL expiry and exit reaping.
//
// `sofuu runtime drain` and `sofuu runtime status` are thin clients of that
// socket. They never guess a PID: the registry entry carries it, and a dead
// entry is pruned.

use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::rt::budget_governor::WorkerClass;
use crate::rt::deadline::{connect_unix, UnixIoDeadline};
use crate::rt::supervisor::Supervisor;
use crate::rt::wal;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegistryEntry {
    pub pid: u32,
    pub socket: String,
    pub started_ms: u64,
    pub version: u32,
}

pub const REGISTRY_VERSION: u32 = 1;

pub fn runtime_dir() -> PathBuf {
    crate::rt::brain_worker::runtime_dir()
}

fn registry_path(pid: u32) -> PathBuf {
    runtime_dir().join(format!("coordinator-{pid}.json"))
}

fn control_socket_path(pid: u32) -> PathBuf {
    crate::rt::brain_worker::socket_path_in_runtime(&format!("coordinator-{pid}.sock"))
}

fn restrict_dir(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::create_dir_all(path);
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
}

fn restrict_file(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
}

/// True while a PID exists (EPERM still means "alive, other user").
pub fn pid_alive(pid: u32) -> bool {
    if pid <= 1 {
        return false;
    }
    // SAFETY: signal 0 performs existence/permission checking only.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Every registry entry whose process is still alive. Dead entries are
/// removed from the registry directory as a side effect.
pub fn live_coordinators() -> Vec<RegistryEntry> {
    let dir = runtime_dir();
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(pid) = name
            .strip_prefix("coordinator-")
            .and_then(|rest| rest.strip_suffix(".json.tmp"))
            .and_then(|pid| pid.parse::<u32>().ok())
        {
            if !pid_alive(pid) {
                drop(ControlFiles::for_pid(pid));
            }
            continue;
        }
        if !name.starts_with("coordinator-") || !name.ends_with(".json") {
            continue;
        }
        let Ok(body) = std::fs::read(entry.path()) else {
            continue;
        };
        let Ok(reg) = serde_json::from_slice::<RegistryEntry>(&body) else {
            let _ = std::fs::remove_file(entry.path());
            continue;
        };
        if pid_alive(reg.pid) && Path::new(&reg.socket).exists() {
            out.push(reg);
        } else {
            let _ = std::fs::remove_file(&reg.socket);
            drop(ControlFiles::for_pid(reg.pid));
            let _ = std::fs::remove_file(entry.path());
        }
    }
    out.sort_by_key(|r| r.pid);
    out
}

/// Process-local monotonic milliseconds (the coordinator's clock).
pub fn now_ms() -> u64 {
    use std::sync::OnceLock;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

// ── Control server ───────────────────────────────────────────────────────

struct ControlFiles {
    pid: u32,
    socket: PathBuf,
    registry: PathBuf,
    pending: PathBuf,
}

impl ControlFiles {
    fn for_pid(pid: u32) -> Self {
        let registry = registry_path(pid);
        Self {
            pid,
            socket: control_socket_path(pid),
            pending: registry.with_extension("json.tmp"),
            registry,
        }
    }
}

impl Drop for ControlFiles {
    fn drop(&mut self) {
        crate::rt::brain_worker::remove_worker_sockets(self.pid);
        for path in [&self.socket, &self.registry, &self.pending] {
            let _ = std::fs::remove_file(path);
        }
        if let Some(dir) = self.registry.parent() {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

/// Used by the watchdog thread before `_exit` when the JS loop cannot
/// dispatch a signal. Only touches paths owned by the current PID.
pub(crate) fn cleanup_current_files() {
    drop(ControlFiles::for_pid(std::process::id()));
}

pub struct ControlServer {
    files: ControlFiles,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl ControlServer {
    pub fn start(supervisor: Arc<Supervisor>) -> Result<Self, String> {
        let dir = runtime_dir();
        restrict_dir(&dir);
        let pid = std::process::id();
        let files = ControlFiles::for_pid(pid);
        let ControlFiles { socket, registry, pending, .. } = &files;
        if let Some(parent) = socket.parent() {
            restrict_dir(parent);
        }
        let _ = std::fs::remove_file(socket);
        let listener = UnixListener::bind(socket)
            .map_err(|e| format!("bind coordinator control {}: {e}", socket.display()))?;
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        restrict_file(socket);
        let entry = RegistryEntry {
            pid,
            socket: socket.display().to_string(),
            started_ms: now_ms(),
            version: REGISTRY_VERSION,
        };
        std::fs::write(
            pending,
            serde_json::to_vec_pretty(&entry).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write registry: {e}"))?;
        if !wal::publish_paths(pending, registry) {
            return Err("publish coordinator registry failed".to_string());
        }
        restrict_file(registry);
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = stop.clone();
        let handle = std::thread::Builder::new()
            .name("sofuu-coordinator-control".to_string())
            .spawn(move || control_loop(listener, supervisor, thread_stop))
            .map_err(|e| format!("control thread: {e}"))?;
        Ok(Self {
            files,
            stop,
            thread: Mutex::new(Some(handle)),
        })
    }

    pub fn socket(&self) -> &Path {
        &self.files.socket
    }
}

impl Drop for ControlServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

fn control_loop(listener: UnixListener, supervisor: Arc<Supervisor>, stop: Arc<AtomicBool>) {
    let mut descriptor = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    while !stop.load(Ordering::SeqCst) {
        // SAFETY: listener owns the fd and descriptor is valid for one pollfd.
        if unsafe { libc::poll(&mut descriptor, 1, 100) } <= 0 {
            continue;
        }
        if let Ok((stream, _)) = listener.accept() {
            let _ = handle_control(&stream, &supervisor, &stop);
        }
    }
}

fn handle_control(stream: &UnixStream, supervisor: &Supervisor, stop: &AtomicBool) -> Result<(), String> {
    stream.set_nonblocking(false).map_err(|e| e.to_string())?;
    let end = Instant::now() + Duration::from_secs(1);
    let mut reader = BufReader::new(UnixIoDeadline::new(stream, end, Some(stop))).take(4096);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| format!("control read: {e}"))?;
    if !line.ends_with('\n') {
        return Err("incomplete coordinator request".into());
    }
    let req: serde_json::Value = serde_json::from_str(line.trim()).map_err(|e| e.to_string())?;
    let cmd = req.get("cmd").and_then(|v| v.as_str()).unwrap_or("status");
    let now = now_ms();
    let reply = match cmd {
        "ping" => serde_json::json!({ "ok": true, "pid": std::process::id() }),
        "drain" => {
            let report = supervisor.drain_idle(now);
            serde_json::json!({
                "ok": true,
                "pid": std::process::id(),
                "drained": report.drained,
                "quarantined": report.quarantined,
                "unexpected_exits": report.unexpected_exits,
            })
        }
        "status" => {
            let workers = supervisor.status(now);
            serde_json::json!({
                "ok": true,
                "pid": std::process::id(),
                // ri_phys_footprint on macOS; RSS on Linux. None when the
                // platform cannot report it, never a fabricated zero.
                "footprint_bytes": crate::rt::budget_governor::process_footprint_bytes(
                    std::process::id()
                ),
                "quiescent": supervisor.is_quiescent(),
                "workers": workers,
                "storage_backend": crate::rt::storage_backend::default_backend_name(),
                "qtsq_linked": cfg!(has_qtsq),
                "sqlite_linked": cfg!(has_sqlite),
                "allocator": allocator_status_json(),
                "backends": crate::rt::backend_posture(),
            })
        }
        other => serde_json::json!({ "ok": false, "error": format!("unknown command {other}") }),
    };
    let mut writer = UnixIoDeadline::new(stream, Instant::now() + Duration::from_secs(1), Some(stop));
    let body = serde_json::to_vec(&reply).map_err(|e| e.to_string())?;
    writer
        .write_all(&body)
        .and_then(|_| writer.write_all(b"\n"))
        .map_err(|e| format!("control reply: {e}"))
}


/// A1/A5: the process-wide allocator view for `runtime status --json`.
/// Values come from the live registry, never from a sample cache; a process
/// with no allocator activity reports zero accounts and zero bytes.
fn allocator_status_json() -> serde_json::Value {
    let accounts: Vec<serde_json::Value> = sofuu_alloc::account::global_stats()
        .into_iter()
        .map(|a| {
            serde_json::json!({
                "id": a.id.name(),
                "kind": a.id.kind(),
                "instance": a.id.instance(),
                "live_bytes": a.live_bytes,
                "peak_bytes": a.peak_bytes,
                "soft_limit": a.soft_limit,
                "hard_limit": a.hard_limit,
                "purges": a.purges,
            })
        })
        .collect();
    let pool = sofuu_alloc::pool::MmapBufferPool::global().stats();
    serde_json::json!({
        "live_bytes": sofuu_alloc::account::global_live_bytes(),
        "accounts": accounts,
        "pool": {
            "retained_bytes": pool.retained_bytes,
            "live_buffers": pool.live_buffers,
            "live_bytes": pool.live_bytes,
            "hits": pool.hits,
            "misses": pool.misses,
            "releases": pool.releases,
            "tier": pool.tier.as_str(),
        },
        // False means libuv kept its own allocator (UV_EBUSY); the account
        // then honestly reports zero rather than a fabricated credit.
        "libuv_metered": sofuu_alloc::uv::installed(),
    })
}

/// Ask one live coordinator to run a command. Returns its JSON reply.
pub fn control_call(entry: &RegistryEntry, cmd: &str) -> Result<serde_json::Value, String> {
    let end = Instant::now() + Duration::from_secs(10);
    let stream = connect_unix(Path::new(&entry.socket), end)
        .map_err(|e| format!("connect {}: {e}", entry.socket))?;
    let mut io = UnixIoDeadline::new(&stream, end, None);
    let req = serde_json::json!({ "cmd": cmd });
    io
        .write_all(serde_json::to_vec(&req).unwrap_or_default().as_slice())
        .and_then(|_| io.write_all(b"\n"))
        .map_err(|e| format!("send {cmd}: {e}"))?;
    let mut reader = BufReader::new(io).take(16 * 1024 * 1024);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| format!("read {cmd} reply: {e}"))?;
    serde_json::from_str(line.trim()).map_err(|e| format!("parse {cmd} reply: {e}"))
}

// ── Process-wide coordinator for managed commands ────────────────────────

pub struct CoordinatorRuntime {
    pub supervisor: Arc<Supervisor>,
    control: ControlServer,
    stop: Arc<AtomicBool>,
    maintenance: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl CoordinatorRuntime {
    pub fn start() -> Result<Self, String> {
        let supervisor = Supervisor::new();
        /* U3: a managed command starts in `Idle`, which engages phase
         * eviction. A bare `Supervisor` (one-shot CLI, unit tests) never
         * engages, so Plan 1's TTL-only behaviour is preserved there. */
        supervisor.set_phase(crate::rt::supervisor::ActivePhase::Idle, now_ms());
        let control = ControlServer::start(supervisor.clone())?;
        let stop = Arc::new(AtomicBool::new(false));

        /* U3: a live OS pressure notification must not wait for the 250 ms
         * sampler. The dispatch source invalidates the cached snapshot and
         * calls back here; the callback drains idle workers and drops the
         * governor cache immediately. The separate allocator track will
         * subscribe `purge(tier)` to this same hook. */
        let hook_supervisor = supervisor.clone();
        crate::rt::budget_governor::set_pressure_observer(move |tier| {
            crate::rt::budget_governor::BudgetGovernor::global().invalidate();
            // A1/A5: the allocator track rides the same live OOM seam. Purge
            // hooks only lock arenas/slabs/pools; they never touch a QuickJS
            // context, so running on the dispatch thread is safe.
            let alloc_tier = match tier {
                crate::rt::budget_governor::MemoryTier::Normal => {
                    sofuu_alloc::account::MemoryTier::Normal
                }
                crate::rt::budget_governor::MemoryTier::Warn => {
                    sofuu_alloc::account::MemoryTier::Warn
                }
                crate::rt::budget_governor::MemoryTier::Critical => {
                    sofuu_alloc::account::MemoryTier::Critical
                }
            };
            let _ = sofuu_alloc::account::purge(alloc_tier);
            let now = now_ms();
            match tier {
                crate::rt::budget_governor::MemoryTier::Normal => {}
                crate::rt::budget_governor::MemoryTier::Warn => {
                    let _ = hook_supervisor.drain_idle(now);
                }
                crate::rt::budget_governor::MemoryTier::Critical => {
                    // Immediate eviction; the JS loop performs the GC at its
                    // next safe point (a background thread must never touch a
                    // QuickJS context).
                    let _ = hook_supervisor.drain_idle(now);
                }
            }
        });
        let _ = crate::rt::budget_governor::install_pressure_source();

        let thread_stop = stop.clone();
        let sup = supervisor.clone();
        let maintenance = std::thread::Builder::new()
            .name("sofuu-coordinator-sweep".to_string())
            .spawn(move || {
                while !thread_stop.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(250));
                    if thread_stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let _ = sup.sweep(now_ms());
                    crate::rt::win_job::sweep();
                }
            })
            .map_err(|e| format!("maintenance thread: {e}"))?;
        Ok(Self {
            supervisor,
            control,
            stop,
            maintenance: Mutex::new(Some(maintenance)),
        })
    }

    pub fn control_socket(&self) -> &Path {
        self.control.socket()
    }
}

// ── Spawn admission & ephemeral tracking (U0) ────────────────────────────

/// Admit one spawn before it happens. With a live coordinator this uses the
/// full Stop-Before-Spawn path; a one-shot CLI invocation (which installs no
/// coordinator) falls back to a process-local budget check against the
/// governor snapshot, so admission is never silently skipped.
pub fn admit_spawn(class: WorkerClass) -> Result<(), String> {
    let now = now_ms();
    if let Some(rt) = installed() {
        return rt
            .supervisor
            .admit_spawn(class, now)
            .map_err(|e| e.to_string());
    }
    let snapshot = crate::rt::budget_governor::BudgetGovernor::global().sample();
    match crate::rt::budget_governor::BudgetGovernor::plan_spawn(&snapshot, class, &[]) {
        crate::rt::budget_governor::SpawnPlan::Deny {
            needed_bytes,
            spendable_bytes,
        } => Err(format!(
            "E_MEM_BUDGET: {} needs {needed_bytes} B, {spendable_bytes} B spendable",
            class.as_str()
        )),
        _ => Ok(()),
    }
}

/// Register a caller-owned child with the live coordinator (no-op without
/// one). The returned key must be passed to [`untrack_ephemeral`] after the
/// caller reaps the child.
pub fn track_ephemeral(class: WorkerClass, label: &str, pid: u32) -> Option<String> {
    if pid <= 1 {
        return None;
    }
    let rt = installed()?;
    rt.supervisor
        .register_ephemeral(
            class,
            label,
            Box::new(crate::rt::supervisor::PidOnly::new(pid, label)),
            None,
            now_ms(),
        )
        .ok()
}

/// Forget a tracked caller-owned child (its owner has already reaped it).
pub fn untrack_ephemeral(key: &str) {
    if let Some(rt) = installed() {
        rt.supervisor.unregister_ephemeral(key);
    }
    // The key shape is `ephemeral:{label}:{pid}:{start}`; release any Job
    // Object handle held for that child (no-op outside Windows).
    let pid = key
        .split(':')
        .nth(2)
        .and_then(|s| s.parse::<u32>().ok());
    if let Some(pid) = pid {
        crate::rt::win_job::release(pid);
    }
}

/// Option convenience for call sites that hold a slot that may be absent.
pub fn untrack_ephemeral_opt(key: Option<String>) {
    if let Some(key) = key {
        untrack_ephemeral(&key);
    }
}


impl Drop for CoordinatorRuntime {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.maintenance.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
        let _ = self.supervisor.drain_idle(now_ms());
    }
}

static GLOBAL: Mutex<Option<Arc<CoordinatorRuntime>>> = Mutex::new(None);

/// Install (or return) the process-wide coordinator. Managed commands call
/// this once; a second call is a no-op. `SOFUU_COORDINATOR=0` opts out.
pub fn install() -> Option<Arc<CoordinatorRuntime>> {
    if std::env::var("SOFUU_COORDINATOR").ok().as_deref() == Some("0") {
        return None;
    }
    /* A previous managed command that died by SIGKILL cannot run its own
     * cleanup; prune its dead registry entry now instead of leaving it under
     * the runtime dir until someone happens to run `runtime status`. */
    let _ = live_coordinators();
    let mut slot = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        match CoordinatorRuntime::start() {
            Ok(rt) => *slot = Some(Arc::new(rt)),
            Err(e) => {
                eprintln!("[sofuu/coordinator] not installed: {e}");
                return None;
            }
        }
    }
    slot.clone()
}

pub fn installed() -> Option<Arc<CoordinatorRuntime>> {
    GLOBAL.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Tear down the process-wide coordinator and remove its registry entry and
/// control socket. Called at CLI exit (normal teardown, SIGINT, SIGTERM).
///
/// The coordinator lives in a `static` Arc, which never drops on its own;
/// without this every managed command left `coordinator-<pid>.json` behind
/// under the runtime dir until the next `sofuu runtime status` pruned it.
pub fn shutdown() {
    let prev = {
        let mut slot = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
        slot.take()
    };
    drop(prev);
    /* Drop removed the registry entry + socket; remove the runtime dir too
     * when it is now empty so an exited command leaves no temp leftovers. */
    let _ = std::fs::remove_dir(runtime_dir());
}

// ── `sofuu runtime` CLI ──────────────────────────────────────────────────

pub fn print_help() {
    println!("Usage: sofuu runtime <drain|status> [--json]");
    println!();
    println!("  drain    Ask every running coordinator to stop its idle workers now.");
    println!("  status   Show each coordinator's live workers, leases and TTLs.");
    println!();
    println!("Managed commands (chat/serve/agent/ui) install a coordinator; one-shot");
    println!("commands (eval/run) do not. Set SOFUU_COORDINATOR=0 to opt out.");
}

pub fn run_cli(args: &[String]) -> i32 {
    let sub = args.get(2).map(String::as_str).unwrap_or("");
    let json = args.iter().any(|a| a == "--json");
    match sub {
        "drain" => {
            let coordinators = live_coordinators();
            if coordinators.is_empty() {
                println!("no running coordinator");
                return 0;
            }
            let mut total = 0usize;
            let mut rows = Vec::new();
            for entry in &coordinators {
                match control_call(entry, "drain") {
                    Ok(reply) => {
                        let drained = reply
                            .get("drained")
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default();
                        total += drained.len();
                        rows.push(serde_json::json!({
                            "pid": entry.pid,
                            "drained": drained,
                            "reply": reply,
                        }));
                    }
                    Err(e) => rows.push(serde_json::json!({ "pid": entry.pid, "error": e })),
                }
            }
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "drained_total": total,
                        "coordinators": rows
                    }))
                    .unwrap_or_default()
                );
            } else {
                println!(
                    "drained {total} idle worker(s) across {} coordinator(s)",
                    coordinators.len()
                );
                for row in &rows {
                    if let Some(err) = row.get("error").and_then(|v| v.as_str()) {
                        println!("  pid {}: error: {err}", row["pid"]);
                    } else {
                        let names = row["drained"]
                            .as_array()
                            .map(|a| {
                                a.iter()
                                    .filter_map(|v| v.as_str())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            })
                            .unwrap_or_default();
                        println!("  pid {}: [{}]", row["pid"], names);
                    }
                }
            }
            if rows.iter().any(|r| r.get("error").is_some()) {
                1
            } else {
                0
            }
        }
        "status" => {
            let coordinators = live_coordinators();
            if json {
                let mut out = Vec::new();
                for entry in &coordinators {
                    let reply = control_call(entry, "status")
                        .unwrap_or_else(|e| serde_json::json!({ "ok": false, "error": e }));
                    out.push(serde_json::json!({ "pid": entry.pid, "reply": reply }));
                }
                println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
                return 0;
            }
            if coordinators.is_empty() {
                println!("no running coordinator");
                return 0;
            }
            for entry in &coordinators {
                match control_call(entry, "status") {
                    Ok(reply) => {
                        let workers = reply
                            .get("workers")
                            .and_then(|v| v.as_array())
                            .cloned()
                            .unwrap_or_default();
                        println!(
                            "coordinator pid {} ({}) — {} worker(s), {}",
                            entry.pid,
                            entry.socket,
                            workers.len(),
                            if reply.get("quiescent").and_then(|v| v.as_bool()) == Some(true) {
                                "quiescent"
                            } else {
                                "active"
                            }
                        );
                        for w in workers {
                            println!(
                                "  {:<9} {:<10} leases={} idle={}ms ttl={}ms pid={}",
                                w.get("kind").and_then(|v| v.as_str()).unwrap_or("?"),
                                w.get("state").and_then(|v| v.as_str()).unwrap_or("?"),
                                w.get("leases").and_then(|v| v.as_u64()).unwrap_or(0),
                                w.get("idle_ms").and_then(|v| v.as_u64()).unwrap_or(0),
                                w.get("ttl_ms").and_then(|v| v.as_u64()).unwrap_or(0),
                                w.get("pid").and_then(|v| v.as_u64()).unwrap_or(0),
                            );
                        }
                    }
                    Err(e) => println!("coordinator pid {}: error: {e}", entry.pid),
                }
            }
            0
        }
        "" | "--help" | "-h" | "help" => {
            print_help();
            0
        }
        other => {
            eprintln!("sofuu runtime: unknown subcommand '{other}'");
            print_help();
            2
        }
    }
}

/// Test/operator helper: true when lifecycle tracing is enabled.
pub fn tracing_enabled() -> bool {
    std::env::var_os("SOFUU_TRACE_LIFECYCLE").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::budget_governor::WorkerClass;
    use crate::rt::continuity::ContinuityCache;

    struct NoopProc(u32, String);

    impl crate::rt::supervisor::WorkerProcess for NoopProc {
        fn pid(&self) -> u32 {
            self.0
        }
        fn instance_uuid(&self) -> &str {
            &self.1
        }
        fn try_exit(&mut self) -> Option<crate::rt::supervisor::WorkerExit> {
            None
        }
        fn prepare_shutdown(&mut self, _epoch: u64) -> crate::rt::supervisor::PrepareReply {
            crate::rt::supervisor::PrepareReply::AckReady {
                envelope: None,
                stats: crate::rt::supervisor::DrainStats {
                    active_leases: 0,
                    in_flight_rpcs: 0,
                    dirty_wal_queue: 0,
                    critical_guards: 0,
                },
            }
        }
        fn terminate(&mut self) {}
        fn kill(&mut self) {}
    }

    #[test]
    fn a_control_server_answers_status_and_drain_over_its_socket() {
        // Isolate the registry in a temp runtime dir.
        let dir =
            std::env::temp_dir().join(format!("sofuu-ctrl-{}-{}", std::process::id(), now_ms()));
        let _ = std::fs::remove_dir_all(&dir);
        std::env::set_var("SOFUU_RUNTIME_DIR", &dir);
        let supervisor = Supervisor::with_options(
            Some(10),
            Some(10),
            None,
            Arc::new(ContinuityCache::with_caps(
                dir.join("warm"),
                4096,
                1024 * 1024,
            )),
        );
        let server = ControlServer::start(supervisor.clone()).expect("control server");
        let entry = live_coordinators()
            .into_iter()
            .find(|e| e.pid == std::process::id())
            .expect("registry entry");
        let status = control_call(&entry, "status").expect("status");
        assert_eq!(status["ok"], true);
        assert_eq!(status["workers"].as_array().unwrap().len(), 0);
        assert!(
            status["footprint_bytes"].is_u64(),
            "the coordinator reports its live footprint: {status}"
        );
        supervisor
            .register(
                WorkerClass::Brain,
                "brain",
                Box::new(NoopProc(999, "uuid-1".to_string())),
                None,
                0,
            )
            .unwrap();
        let reply = control_call(&entry, "drain").expect("drain");
        assert_eq!(reply["ok"], true);
        assert_eq!(reply["drained"].as_array().unwrap().len(), 1);
        drop(server);
        let _ = std::fs::remove_dir_all(&dir);
        std::env::remove_var("SOFUU_RUNTIME_DIR");
    }
}
