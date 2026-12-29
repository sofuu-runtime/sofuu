// rt/ui_worker.rs — the `W_UI` child process and its stdio transport
// (PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE §5.2 / L4).
//
// The live GPU window used to be `dlopen`ed into whichever process ran the app,
// so closing the window did not return the ImageAtlas, SDF/Emoji atlases,
// font mmaps or Metal upload rings to the OS until that process exited. This
// module moves the renderer into `sofuu __worker ui`, a Rust-only child that:
//
//   * owns `libsofuu_gpu` and the window/headless loop,
//   * receives ScenePatches and input over newline-delimited JSON on stdin,
//   * returns semantic UI events, host actions and command replies on stdout,
//   * is killed (Rule A, `0 s`) as soon as the app finishes or the window
//     closes, and
//   * hands back a compact `UiWarmContext` before it dies so a replacement can
//     restore SceneIR/scroll/drafts without re-running expensive setup.
//
// The child never initialises QuickJS, policy, the coordinator or the brain:
// `main` dispatches `__worker ui` straight here, like `__worker brain`.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::rt::continuity::{UiFocus, UiWarmContext};

/// One line may carry a full `replace_scene` patch. 32 MiB is far above the
/// largest scene the engine accepts and still bounds a hostile/broken writer.
pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;
pub const PROTO_VERSION: u32 = 1;

/// Rule A: a W_UI that ignores the polite shutdown is escalated quickly. The
/// plan's 0 s TTL means "do not linger for a TTL", not "hang forever".
const SHUTDOWN_GRACE_MS: u64 = 350;
const SIGTERM_GRACE_MS: u64 = 350;

fn env_ms(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Append one diagnostic line to `SOFUU_UI_WORKER_LOG` when the gate or an
/// operator asked for a trace. Both the host and the child append; a small
/// line under O_APPEND is atomic on the platforms this ships to.
pub fn log_event(event: &str, fields: Value) {
    let Ok(path) = std::env::var("SOFUU_UI_WORKER_LOG") else {
        return;
    };
    if path.trim().is_empty() {
        return;
    }
    let mut row = json!({ "ev": event, "pid": std::process::id() });
    if let (Some(dst), Value::Object(src)) = (row.as_object_mut(), fields) {
        for (k, v) in src {
            dst.insert(k, v);
        }
    }
    let mut line = row.to_string();
    line.push('\n');
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = f.write_all(line.as_bytes());
    }
}

// ── Line framing ─────────────────────────────────────────────────────────

fn write_line<W: Write>(out: &mut W, value: &Value) -> std::io::Result<()> {
    let mut buf = serde_json::to_vec(value)?;
    buf.push(b'\n');
    out.write_all(&buf)?;
    out.flush()
}

fn write_raw_line<W: Write>(out: &mut W, prefix: &str, raw: &str) -> std::io::Result<()> {
    out.write_all(prefix.as_bytes())?;
    out.write_all(raw.as_bytes())?;
    out.write_all(b"}\n")?;
    out.flush()
}

fn read_line<R: BufRead>(reader: &mut R) -> Result<Option<Value>, String> {
    let mut buf = Vec::new();
    let n = reader
        .read_until(b'\n', &mut buf)
        .map_err(|e| format!("read ui worker frame: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > MAX_FRAME_BYTES {
        return Err(format!(
            "ui worker frame is {} bytes (cap {MAX_FRAME_BYTES})",
            buf.len()
        ));
    }
    let text = std::str::from_utf8(&buf).map_err(|e| format!("ui worker frame is not utf-8: {e}"))?;
    let value: Value =
        serde_json::from_str(text.trim_end()).map_err(|e| format!("invalid ui worker frame: {e}"))?;
    Ok(Some(value))
}

// ── Host-side client ─────────────────────────────────────────────────────

struct ClientState {
    events: Mutex<VecDeque<String>>,
    /* Signalled whenever an event is queued or the worker closes. The host
     * pump used to poll this queue every 2 ms (500 wakes/s, ~0.4% idle CPU);
     * a condvar makes an idle wait cost nothing. */
    events_cv: Condvar,
    actions: Mutex<VecDeque<String>>,
    pending: Mutex<std::collections::HashMap<u64, Sender<Result<Value, String>>>>,
    next_id: AtomicU64,
    ready: AtomicBool,
    closed: AtomicBool,
    window_closed: AtomicBool,
    fatal: Mutex<Option<String>>,
    warm: Mutex<Option<Value>>,
}

pub struct UiChild {
    pid: u32,
    child: Mutex<Child>,
    stdin: Mutex<std::process::ChildStdin>,
    state: Arc<ClientState>,
    pub title: String,
}

impl UiChild {
    /// Spawn the child and perform the launch handshake. `config` is the
    /// serialized `UiWindowSpec` (or `None` for the legacy 1080×720 window).
    pub fn spawn(
        exe: &Path,
        title: &str,
        config: Option<&str>,
        scene: &str,
        headless: bool,
        warm: Option<&Value>,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(exe);
        cmd.arg("__worker")
            .arg("ui")
            .arg("--ipc")
            .arg("stdio")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            // A replacement W_UI never spawns another renderer.
            .env("SOFUU_UI_WORKER", "0")
            .env("SOFUU_UI_WORKER_CHILD", "1")
            .env("SOFUU_RUNTIME_ROLE", "ui");
        // U1: the renderer gets the live tier's atlas ceilings unless the
        // operator already pinned them.
        crate::rt::budget_governor::BudgetGovernor::publish_atlas_env(
            &mut cmd,
            crate::rt::budget_governor::BudgetGovernor::global().tier(),
        );
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            let parent_pid = std::process::id() as libc::pid_t;
            // SAFETY: async-signal-safe syscalls only; no allocation.
            unsafe {
                cmd.pre_exec(move || {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                    if libc::getppid() != parent_pid {
                        libc::_exit(1);
                    }
                    Ok(())
                });
            }
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("E_UI_WORKER_SPAWN: cannot start {}: {e}", exe.display()))?;
        let pid = child.id();
        // RES-1: a macOS renderer has neither PDEATHSIG nor a Job Object. A
        // killed coordinator would leave its window parentless, so announce
        // the child to the orphan guard that sweeps tracked process groups
        // when this process dies (including SIGKILL). No-op off macOS.
        #[cfg(target_os = "macos")]
        crate::rt::orphan_guard::track(pid);
        // U4: on Windows the renderer joins its own Job Object so a crashed
        // coordinator cannot orphan a window (no-op on other platforms).
        let ui_cap = crate::rt::budget_governor::BudgetGovernor::rss_cap_bytes(
            crate::rt::budget_governor::WorkerClass::Ui,
            crate::rt::budget_governor::BudgetGovernor::global().tier(),
        );
        let _ = crate::rt::win_job::contain(pid, ui_cap);
        // FX-CORE-3: every early return from here until UiChild exists drops
        // a plain std::process::Child (which does not kill) before UiChild's
        // Drop can untrack it. Release the orphan-guard announcement on those
        // paths instead of leaving a dead PID in the kill list.
        let cleanup = |msg: String| -> String {
            #[cfg(target_os = "macos")]
            crate::rt::orphan_guard::untrack(pid);
            msg
        };
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| cleanup("E_UI_WORKER_SPAWN: no stdin pipe".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| cleanup("E_UI_WORKER_SPAWN: no stdout pipe".to_string()))?;

        let state = Arc::new(ClientState {
            events: Mutex::new(VecDeque::new()),
            events_cv: Condvar::new(),
            actions: Mutex::new(VecDeque::new()),
            pending: Mutex::new(std::collections::HashMap::new()),
            next_id: AtomicU64::new(1),
            ready: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            window_closed: AtomicBool::new(false),
            fatal: Mutex::new(None),
            warm: Mutex::new(None),
        });

        let reader_state = Arc::clone(&state);
        std::thread::Builder::new()
            .name("sofuu-ui-child-reader".to_string())
            .spawn(move || read_loop(stdout, reader_state))
            .map_err(|e| cleanup(format!("E_UI_WORKER_SPAWN: reader thread: {e}")))?;

        let client = UiChild {
            pid,
            child: Mutex::new(child),
            stdin: Mutex::new(stdin),
            state,
            title: title.to_string(),
        };

        let launch = json!({
            "t": "launch",
            "proto": PROTO_VERSION,
            "title": title,
            "config": config.map(|c| Value::String(c.to_string())),
            "scene": scene,
            "headless": headless,
            "warm": warm,
        });
        client.write(&launch)?;
        log_event(
            "spawn",
            json!({ "title": title, "headless": headless, "warm": warm.is_some() }),
        );

        let deadline = Instant::now() + Duration::from_secs(if headless { 10 } else { 20 });
        while !client.state.ready.load(Ordering::Acquire) {
            if let Some(err) = client.state.fatal.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                let _ = client.stop();
                return Err(format!("E_UI_WORKER_START: {err}"));
            }
            if client.state.closed.load(Ordering::Acquire) {
                let _ = client.stop();
                return Err("E_UI_WORKER_START: ui worker exited before ready".into());
            }
            if Instant::now() > deadline {
                let _ = client.stop();
                return Err("E_UI_WORKER_START: timed out waiting for the ui worker".into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(client)
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn closed(&self) -> bool {
        self.state.closed.load(Ordering::Acquire)
    }

    pub fn window_closed(&self) -> bool {
        self.state.window_closed.load(Ordering::Acquire)
    }

    pub fn fatal(&self) -> Option<String> {
        self.state.fatal.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn write(&self, frame: &Value) -> Result<(), String> {
        let mut out = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
        write_line(&mut *out, frame).map_err(|e| format!("E_UI_WORKER_IO: {e}"))
    }

    /// Fire-and-forget raw JSON frame (`{"t":"patch","v":<raw>}`).
    pub fn send_raw(&self, kind: &str, raw: &str) -> Result<(), String> {
        let prefix = format!("{{\"t\":\"{kind}\",\"v\":");
        let mut out = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
        write_raw_line(&mut *out, &prefix, raw).map_err(|e| format!("E_UI_WORKER_IO: {e}"))
    }

    pub fn send_frame(&self, frame: &Value) -> Result<(), String> {
        self.write(frame)
    }

    fn request_id(&self) -> u64 {
        self.state.next_id.fetch_add(1, Ordering::AcqRel)
    }

    fn wait_reply(&self, id: u64, timeout: Duration) -> Result<Value, String> {
        let (tx, rx) = mpsc::channel();
        self.state
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, tx);
        match rx.recv_timeout(timeout) {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(e)) => Err(e),
            Err(_) => {
                self.state
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id);
                Err("E_UI_WORKER_TIMEOUT: no reply from the ui worker".into())
            }
        }
    }

    /// Issue a request whose `v` payload is already serialized JSON.
    pub fn request_raw(&self, kind: &str, raw: &str, timeout: Duration) -> Result<Value, String> {
        let id = self.request_id();
        let prefix = format!("{{\"t\":\"{kind}\",\"id\":{id},\"v\":");
        let mut out = self.stdin.lock().unwrap_or_else(|e| e.into_inner());
        write_raw_line(&mut *out, &prefix, raw).map_err(|e| format!("E_UI_WORKER_IO: {e}"))?;
        drop(out);
        self.wait_reply(id, timeout)
    }

    pub fn request(&self, mut frame: Value, timeout: Duration) -> Result<Value, String> {
        let id = self.request_id();
        frame["id"] = json!(id);
        self.write(&frame)?;
        self.wait_reply(id, timeout)
    }

    pub fn poll_event(&self) -> Option<String> {
        self.state
            .events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
    }

    /// Bounded wait used by `ui_bridge::wait_event_raw`. A negative timeout
    /// waits forever; a closed worker returns immediately.
    pub fn wait_event(&self, timeout_ms: i64) -> Option<String> {
        let deadline = if timeout_ms < 0 {
            None
        } else {
            Some(Instant::now() + Duration::from_millis(timeout_ms as u64))
        };
        let mut queue = self.state.events.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(ev) = queue.pop_front() {
                return Some(ev);
            }
            if self.closed() {
                return None;
            }
            match deadline {
                None => {
                    queue = self
                        .state
                        .events_cv
                        .wait(queue)
                        .unwrap_or_else(|e| e.into_inner());
                }
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return None;
                    }
                    let (q, _) = self
                        .state
                        .events_cv
                        .wait_timeout(queue, d - now)
                        .unwrap_or_else(|e| e.into_inner());
                    queue = q;
                }
            }
        }
    }

    pub fn poll_action(&self) -> Option<String> {
        self.state
            .actions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
    }

    /// Ask the live renderer for `UiWarmContext`. The child answers from
    /// `command state`, which carries the compact SceneIR root, scroll
    /// offsets, focus and form values; it never serializes atlases.
    pub fn capture_warm(&self) -> Result<Value, String> {
        let reply = self.request(
            json!({ "t": "warm_capture" }),
            Duration::from_secs(10),
        )?;
        if let Some(err) = reply.get("error").and_then(Value::as_str) {
            return Err(err.to_string());
        }
        *self.state.warm.lock().unwrap_or_else(|e| e.into_inner()) = Some(reply.clone());
        Ok(reply)
    }

    pub fn warm(&self) -> Option<Value> {
        self.state.warm.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Rule A teardown. Returns the observed exit report. The child is given
    /// one short grace period to close its window and ack, then SIGTERM, then
    /// SIGKILL; the pid is never adopted by another process.
    pub fn shutdown(&self) -> Value {
        let started = Instant::now();
        let _ = self.write(&json!({ "t": "shutdown" }));
        let mut sigterm = false;
        let mut sigkill = false;
        let grace = Duration::from_millis(env_ms("SOFUU_UI_SHUTDOWN_GRACE_MS", SHUTDOWN_GRACE_MS));
        if !self.wait_exit(grace) {
            sigterm = true;
            let _ = unsafe { libc::kill(self.pid as libc::pid_t, libc::SIGTERM) };
            if !self.wait_exit(Duration::from_millis(env_ms(
                "SOFUU_UI_SIGTERM_GRACE_MS",
                SIGTERM_GRACE_MS,
            ))) {
                sigkill = true;
                let _ = unsafe { libc::kill(self.pid as libc::pid_t, libc::SIGKILL) };
                let _ = self.wait_exit(Duration::from_secs(2));
            }
        }
        log_event(
            "shutdown",
            json!({
                "ms": started.elapsed().as_millis() as u64,
                "sigterm": sigterm,
                "sigkill": sigkill,
            }),
        );
        json!({
            "ms": started.elapsed().as_millis() as u64,
            "sigterm": sigterm,
            "sigkill": sigkill,
        })
    }

    fn wait_exit(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            {
                let mut child = self.child.lock().unwrap_or_else(|e| e.into_inner());
                match child.try_wait() {
                    Ok(Some(_)) => {
                        // Reaped: forget it before its PID can be reused.
                        #[cfg(target_os = "macos")]
                        crate::rt::orphan_guard::untrack(self.pid);
                        return true;
                    }
                    Ok(None) => {}
                    Err(_) => return true,
                }
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Last-resort cleanup for error paths. Never blocks on a live renderer.
    pub fn stop(&self) -> Value {
        self.shutdown()
    }
}

impl Drop for UiChild {
    fn drop(&mut self) {
        if !self.state.closed.load(Ordering::Acquire) {
            let _ = self.write(&json!({ "t": "shutdown" }));
            let _ = self.wait_exit(Duration::from_millis(150));
        }
        {
            let mut child = self.child.lock().unwrap_or_else(|e| e.into_inner());
            let _ = child.kill();
            let _ = child.wait();
        }
        // The child is reaped by now, so its PID is safe to drop from the
        // guard list (a no-op if shutdown already untracked it).
        #[cfg(target_os = "macos")]
        crate::rt::orphan_guard::untrack(self.pid);
    }
}

/// Wake every thread blocked in `wait_event`. The events mutex is held while
/// notifying so a waiter that has just checked `closed()` cannot miss it.
fn notify_events(state: &ClientState) {
    let _guard = state.events.lock().unwrap_or_else(|e| e.into_inner());
    state.events_cv.notify_all();
}

fn read_loop(stdout: std::process::ChildStdout, state: Arc<ClientState>) {
    let mut reader = BufReader::new(stdout);
    loop {
        let frame = match read_line(&mut reader) {
            Ok(Some(v)) => v,
            Ok(None) => break,
            Err(e) => {
                *state.fatal.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                break;
            }
        };
        match frame.get("t").and_then(Value::as_str).unwrap_or("") {
            "ready" => {
                state.ready.store(true, Ordering::Release);
            }
            "event" => {
                if let Some(v) = frame.get("v") {
                    let text = v.to_string();
                    if text.contains("\"window_closed\"") {
                        state.window_closed.store(true, Ordering::Release);
                    }
                    state
                        .events
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push_back(text);
                    notify_events(&state);
                }
            }
            "host_action" => {
                if let Some(v) = frame.get("v") {
                    state
                        .actions
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push_back(v.to_string());
                }
            }
            "reply" => {
                let id = frame.get("id").and_then(Value::as_u64).unwrap_or(0);
                let value = frame.get("v").cloned().unwrap_or(Value::Null);
                if let Some(tx) = state
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id)
                {
                    let _ = tx.send(Ok(value));
                }
            }
            "err" => {
                let id = frame.get("id").and_then(Value::as_u64).unwrap_or(0);
                let err = frame
                    .get("e")
                    .and_then(Value::as_str)
                    .unwrap_or("ui worker error")
                    .to_string();
                if let Some(tx) = state
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&id)
                {
                    let _ = tx.send(Err(err));
                }
            }
            "closed" => {
                state.window_closed.store(true, Ordering::Release);
                state.closed.store(true, Ordering::Release);
                notify_events(&state);
                break;
            }
            "fatal" => {
                let err = frame
                    .get("e")
                    .and_then(Value::as_str)
                    .unwrap_or("ui worker failed")
                    .to_string();
                *state.fatal.lock().unwrap_or_else(|x| x.into_inner()) = Some(err);
                break;
            }
            _ => {}
        }
    }
    state.closed.store(true, Ordering::Release);
    notify_events(&state);
    let pending = std::mem::take(&mut *state.pending.lock().unwrap_or_else(|e| e.into_inner()));
    for (_, tx) in pending {
        let _ = tx.send(Err("E_UI_WORKER_EXIT: the ui worker exited".into()));
    }
    log_event("child_exit", json!({}));
}

/// The executable that can answer `__worker ui`. A compiled standalone agent
/// binary cannot; it falls back to the in-process renderer so behaviour never
/// regresses, while the shipped `sofuu` always isolates.
pub fn worker_exe() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("SOFUU_UI_WORKER_BIN") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let stem = exe.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if stem == "sofuu" && exe.is_file() {
            return Some(exe);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let cand = dir.join(if cfg!(windows) { "sofuu.exe" } else { "sofuu" });
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// True when the environment asks for the isolated renderer. `0` is the
/// documented opt-out for hosts where the child cannot load the GPU library.
pub fn wanted() -> bool {
    !matches!(
        std::env::var("SOFUU_UI_WORKER").ok().as_deref(),
        Some("0")
    ) && worker_exe().is_some()
}

// ── Child-side server ────────────────────────────────────────────────────

struct ChildShared {
    out: Mutex<std::io::Stdout>,
    stop: AtomicBool,
    closed: AtomicBool,
}

impl ChildShared {
    fn send(&self, frame: &Value) {
        let mut out = self.out.lock().unwrap_or_else(|e| e.into_inner());
        let _ = write_line(&mut *out, frame);
    }
}

pub fn run_worker_cli(args: &[String]) -> i32 {
    let mut i = 0;
    let mut ipc = false;
    while i < args.len() {
        match args[i].as_str() {
            "--ipc" => {
                ipc = args.get(i + 1).map(String::as_str) == Some("stdio");
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    if !ipc {
        eprintln!(
            "E_UI_WORKER_PROTOCOL: usage: sofuu __worker ui --ipc stdio"
        );
        return 2;
    }

    // stdout is the protocol channel from here on. Diagnostics go to stderr.
    let launch = {
        let stdin = std::io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        match read_line(&mut reader) {
            Ok(Some(v)) => v,
            Ok(None) => return 1,
            Err(e) => {
                eprintln!("E_UI_WORKER_PROTOCOL: {e}");
                return 2;
            }
        }
    };
    if launch.get("t").and_then(Value::as_str) != Some("launch") {
        eprintln!("E_UI_WORKER_PROTOCOL: first frame must be launch");
        return 2;
    }
    let proto = launch.get("proto").and_then(Value::as_u64).unwrap_or(0) as u32;
    if proto != PROTO_VERSION {
        eprintln!("E_UI_WORKER_PROTOCOL: host speaks v{proto}, worker speaks v{PROTO_VERSION}");
        return 2;
    }
    let title = launch
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("Sofuu")
        .to_string();
    let config = launch.get("config").and_then(Value::as_str).map(str::to_string);
    let boot_scene = launch
        .get("scene")
        .and_then(Value::as_str)
        .unwrap_or("{}")
        .to_string();
    let headless = launch
        .get("headless")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let warm = launch
        .get("warm")
        .and_then(|v| UiWarmContext::from_value(v.clone()).ok());

    let mut initial_scene = boot_scene;
    if let Some(ctx) = &warm {
        if ctx.scene_ir.as_object().map(|o| !o.is_empty()).unwrap_or(false) {
            initial_scene = json!({
                "title": if ctx.title.is_empty() { title.clone() } else { ctx.title.clone() },
                "theme": ctx.theme,
                "root": ctx.scene_ir,
            })
            .to_string();
        }
    }
    let spec = config
        .as_deref()
        .and_then(|c| serde_json::from_str::<crate::ui_bridge::UiWindowSpec>(c).ok());

    let shared = Arc::new(ChildShared {
        out: Mutex::new(std::io::stdout()),
        stop: AtomicBool::new(false),
        closed: AtomicBool::new(false),
    });
    let shared_for_worker = Arc::clone(&shared);
    let warm_for_worker = warm.clone();
    let warm_state = warm.clone();

    log_event(
        "child_launch",
        json!({
            "title": title,
            "headless": headless,
            "warm": warm.is_some(),
            "scene_bytes": initial_scene.len(),
        }),
    );

    let result = crate::ui_bridge::run_with_ui_inproc_scene(
        &title,
        spec.as_ref(),
        headless,
        Some(&initial_scene),
        move || -> i32 {
            // Restore the warm context on Thread 1 as soon as the session is
            // live, before announcing ready: the replacement's frame 1 is the
            // restored UI, not a cold boot.
            let restore = warm_for_worker
                .as_ref()
                .map(|w| restore_warm(w))
                .unwrap_or_default();
            shared_for_worker.send(&json!({
                "t": "ready",
                "pid": std::process::id(),
                "proto": PROTO_VERSION,
                "restore": restore,
            }));

            let pump = Arc::clone(&shared_for_worker);
            let reader_thread = std::thread::Builder::new()
                .name("sofuu-ui-command-reader".to_string())
                .spawn(move || {
                    let stdin = std::io::stdin();
                    let reader = BufReader::new(stdin.lock());
                    child_command_loop(reader, pump)
                })
                .ok();

            // Event pump: semantic events and native-strip actions are
            // forwarded while the window lives. It blocks on the GPU session's
            // event channel rather than sleeping 4 ms per turn (250 wakes/s
            // kept the idle worker at ~0.4% CPU); the 100 ms bound only limits
            // how long a stop/window_closed set by another thread can wait.
            let forward = |ev: &str| {
                let value = serde_json::from_str::<Value>(ev).unwrap_or(Value::String(ev.to_string()));
                shared_for_worker.send(&json!({ "t": "event", "v": value }));
                if value
                    .get("type")
                    .and_then(Value::as_str)
                    .map(|t| t == "window_closed")
                    .unwrap_or(false)
                {
                    shared_for_worker.stop.store(true, Ordering::Release);
                }
            };
            while !shared_for_worker.stop.load(Ordering::Acquire) {
                while let Ok(Some(ev)) = crate::ui_bridge::poll_event_raw() {
                    forward(&ev);
                }
                while let Some(action) = crate::ui_bridge::poll_host_action_raw() {
                    let value =
                        serde_json::from_str::<Value>(&action).unwrap_or(Value::String(action));
                    shared_for_worker.send(&json!({ "t": "host_action", "v": value }));
                }
                if crate::ui_bridge::window_closed() {
                    shared_for_worker.stop.store(true, Ordering::Release);
                }
                if shared_for_worker.stop.load(Ordering::Acquire) {
                    break;
                }
                match crate::ui_bridge::wait_event_raw(100) {
                    Ok(Some(ev)) => forward(&ev),
                    Ok(None) => {}
                    Err(_) => std::thread::sleep(Duration::from_millis(50)),
                }
            }
            shared_for_worker.closed.store(true, Ordering::Release);
            shared_for_worker.send(&json!({ "t": "closed" }));
            if let Some(t) = reader_thread {
                let _ = t.join();
            }
            0
        },
    );

    // The window loop returns after `window_closed`/shutdown; keep the final
    // state available to the host if it asks before we exit (the reader
    // thread already answered any in-flight warm_capture).
    let rc = if result == std::process::ExitCode::SUCCESS {
        0
    } else {
        1
    };
    log_event("child_exit", json!({ "rc": rc, "warm_present": warm_state.is_some() }));
    rc
}

fn child_command_loop(mut reader: BufReader<std::io::StdinLock<'_>>, shared: Arc<ChildShared>) {
    loop {
        let frame = match read_line(&mut reader) {
            Ok(Some(v)) => v,
            Ok(None) => break,
            Err(e) => {
                shared.send(&json!({ "t": "fatal", "e": e }));
                break;
            }
        };
        let kind = frame.get("t").and_then(Value::as_str).unwrap_or("");
        let id = frame.get("id").and_then(Value::as_u64).unwrap_or(0);
        let payload = frame.get("v").cloned().unwrap_or(Value::Null);
        let raw = if payload.is_null() {
            String::new()
        } else {
            payload.to_string()
        };
        match kind {
            "patch" => {
                let _ = crate::ui_bridge::push_patch_raw(&raw);
            }
            "patches_checked" => {
                // Atomic checked patch batch forwarding (`UR-6` / `ui-contract-v1`):
                // validates JSON structure and reports typed diagnostics instead of
                // dropping malformed patches silently.
                let mode = payload
                    .get("mode")
                    .and_then(Value::as_str)
                    .unwrap_or("strict");
                let patches = payload
                    .get("patches")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut diags: Vec<Value> = Vec::new();
                for (i, p) in patches.iter().enumerate() {
                    if !p.get("op").and_then(Value::as_str).is_some() {
                        diags.push(json!({
                            "contract": "ui-contract-v1",
                            "stage": "validate",
                            "code": "E_UI_INVALID_PATCH",
                            "severity": "error",
                            "detail": format!("patch entry {i} is missing string `op`"),
                        }));
                    }
                }
                let ok = diags.is_empty();
                let mut applied = 0usize;
                if ok {
                    for p in &patches {
                        if crate::ui_bridge::push_patch_raw(&p.to_string()) == 0 {
                            applied += 1;
                        } else if mode == "strict" {
                            diags.push(json!({
                                "contract": "ui-contract-v1",
                                "stage": "validate",
                                "code": "E_UI_INVALID_PATCH",
                                "severity": "error",
                                "detail": "host rejected patch in strict batch",
                            }));
                            break;
                        }
                    }
                }
                let final_ok = diags.is_empty();
                shared.send(&json!({
                    "t": "reply",
                    "id": id,
                    "v": json!({
                        "ok": final_ok,
                        "applied": applied,
                        "mode": mode,
                        "diagnostics": diags,
                    }).to_string()
                }));
            }
            "input" => {
                let _ = crate::ui_bridge::send_input_raw(&raw);
            }
            "paused" => {
                let on = payload.as_bool().unwrap_or(false);
                let _ = crate::ui_bridge::set_paused_raw(on);
            }
            "step" => {
                let _ = crate::ui_bridge::step_frame_raw();
            }
            "bounds" => {
                let on = payload.as_bool().unwrap_or(false);
                let _ = crate::ui_bridge::set_bounds_raw(on);
            }
            "cmd" => {
                let reply = crate::ui_bridge::command_raw(&raw);
                match reply {
                    Ok(s) => shared.send(&json!({ "t": "reply", "id": id, "v": s })),
                    Err(code) => shared.send(&json!({ "t": "err", "id": id, "e": format!("E_UI_COMMAND_{code}") })),
                }
            }
            "auto" => {
                let which = payload.get("which").and_then(Value::as_str).unwrap_or("");
                let body = payload.get("v").cloned().unwrap_or(Value::Null);
                let body_raw = if body.is_null() { String::new() } else { body.to_string() };
                let rc = match which {
                    "event" => crate::ui_bridge::auto_event_raw(&body_raw),
                    "triggers" => crate::ui_bridge::auto_triggers_raw(&body_raw),
                    "rows" => crate::ui_bridge::auto_rows_raw(&body_raw),
                    "mount" => crate::ui_bridge::auto_mount_raw(&body_raw),
                    _ => -1,
                };
                shared.send(&json!({ "t": "reply", "id": id, "v": rc }));
            }
            "auto_scene" => {
                let scene = crate::ui_bridge::auto_scene_json().unwrap_or_default();
                shared.send(&json!({ "t": "reply", "id": id, "v": scene }));
            }
            "kit" => {
                let widget = payload.get("widget").and_then(Value::as_str).unwrap_or("");
                let props = payload.get("props").cloned().unwrap_or(json!({}));
                let theme = payload.get("theme").and_then(Value::as_str).unwrap_or("light");
                let out = crate::ui_bridge::kit_build_json(widget, &props.to_string(), theme)
                    .unwrap_or_default();
                shared.send(&json!({ "t": "reply", "id": id, "v": out }));
            }
            "warm_capture" => {
                match capture_warm_from_state() {
                    Ok(warm) => shared.send(&json!({ "t": "reply", "id": id, "v": warm })),
                    Err(e) => shared.send(&json!({ "t": "err", "id": id, "e": e })),
                }
            }
            "shutdown" => {
                // Frame-serialised shutdown: lets the engine settle and
                // return `window_closed` before the process leaves.
                let _ = crate::ui_bridge::command_raw("{\"cmd\":\"shutdown\"}");
                shared.stop.store(true, Ordering::Release);
                break;
            }
            "" => {}
            other => {
                shared.send(&json!({ "t": "err", "id": id, "e": format!("E_UI_WORKER_PROTOCOL: unknown frame {other}") }));
            }
        }
    }
}

/// Build a `UiWarmContext` from the live engine state. Kept in the child so
/// the host never deserializes the full scene twice.
pub fn capture_warm_from_state() -> Result<Value, String> {
    // Let the last frame compile before sampling; a 16 ms wait is one frame at
    // 60 Hz and is bounded even when the loop is idle.
    let _ = crate::ui_bridge::command_raw("{\"cmd\":\"wait\",\"ms\":16,\"timeout_ms\":1000}");
    let raw = crate::ui_bridge::command_raw("{\"cmd\":\"state\"}")
        .map_err(|code| format!("E_UI_COMMAND_{code}"))?;
    let state: Value = serde_json::from_str(&raw).map_err(|e| format!("state json: {e}"))?;
    let root = state.get("root").cloned().unwrap_or_else(|| json!({}));
    let mut ctx = UiWarmContext::new(root);
    ctx.title = state
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    ctx.theme = match state.get("theme").and_then(Value::as_str) {
        Some("dark") => "dark".to_string(),
        _ => "light".to_string(),
    };
    if let Some(scrolls) = state.get("scrolls").and_then(Value::as_object) {
        for (id, row) in scrolls {
            let y = row.get("offset_y").and_then(Value::as_f64).unwrap_or(0.0) as f32;
            if y > 0.01 && id.len() <= 2048 {
                ctx.scroll.insert(id.clone(), [0.0, y]);
            }
        }
    }
    if let Some(focused) = state.get("focused").and_then(Value::as_str) {
        if !focused.is_empty() {
            // Interaction keys carry a kind prefix (`input::draft`); the IR
            // node id is the last component, and that is what a restore can
            // address.
            let node_id = focused.rsplit("::").next().unwrap_or(focused);
            ctx.focus = Some(UiFocus {
                node_id: node_id.to_string(),
                start: 0,
                end: 0,
            });
        }
    }
    if let Some(nodes) = state.get("nodes").and_then(Value::as_object) {
        for (id, node) in nodes {
            let kind = node.get("type").and_then(Value::as_str).unwrap_or("");
            if kind != "input" && kind != "text_area" {
                continue;
            }
            let Some(value) = node.get("value").and_then(Value::as_str) else {
                continue;
            };
            // Password fields are exported as bullets; never persist those as
            // a draft (they would restore the mask, not the secret).
            if value.is_empty() || value.chars().all(|c| c == '•') {
                continue;
            }
            ctx.form_drafts.insert(id.clone(), value.to_string());
        }
    }
    let scene = ctx.scene_ir.clone();
    collect_images(&scene, &mut ctx, 0);
    ctx.validate()?;
    ctx.to_value()
}

fn collect_images(node: &Value, ctx: &mut UiWarmContext, depth: usize) {
    if depth > 64 {
        return;
    }
    match node {
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("image") {
                if let Some(src) = map.get("src").and_then(Value::as_str) {
                    ctx.touch_asset(src);
                }
            }
            for key in ["children", "routes", "items"] {
                if let Some(Value::Array(items)) = map.get(key) {
                    for item in items {
                        collect_images(item, ctx, depth + 1);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Apply scroll/focus/drafts after the warm SceneIR is already the initial
/// scene. Scrolls are restored with the engine's own `Scroll` input at the
/// container centre, then a zero impulse cancels the kinetic velocity so the
/// offset is exact rather than animated.
fn restore_warm(ctx: &UiWarmContext) -> Value {
    let mut restored = json!({ "scrolls": 0, "focus": false, "drafts": 0 });
    let _ = crate::ui_bridge::command_raw("{\"cmd\":\"wait\",\"ms\":16,\"timeout_ms\":1000}");
    let state = crate::ui_bridge::command_raw("{\"cmd\":\"state\"}")
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
    let nodes = state
        .as_ref()
        .and_then(|s| s.get("nodes"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let rect_of = |id: &str| -> Option<[f64; 4]> {
        let r = nodes.get(id)?.get("rect")?.as_array()?;
        if r.len() != 4 {
            return None;
        }
        Some([r[0].as_f64()?, r[1].as_f64()?, r[2].as_f64()?, r[3].as_f64()?])
    };

    for (id, offset) in &ctx.scroll {
        let Some(rect) = rect_of(id) else { continue };
        let x = rect[0] + rect[2] * 0.5;
        let y = rect[1] + rect[3] * 0.5;
        let delta = -offset[1] as f64;
        if delta == 0.0 {
            continue;
        }
        let ev = json!({
            "type": "scroll",
            "x": x, "y": y, "delta_x": 0.0, "delta_y": delta
        });
        let _ = crate::ui_bridge::send_input_raw(&ev.to_string());
        let stop = json!({ "type": "scroll", "x": x, "y": y, "delta_x": 0.0, "delta_y": 0.0 });
        let _ = crate::ui_bridge::send_input_raw(&stop.to_string());
        restored["scrolls"] = json!(restored["scrolls"].as_u64().unwrap_or(0) + 1);
    }

    if let Some(focus) = &ctx.focus {
        if let Some(rect) = rect_of(&focus.node_id) {
            let x = rect[0] + rect[2] * 0.5;
            let y = rect[1] + rect[3] * 0.5;
            let down = json!({
                "type": "pointer_down", "x": x, "y": y, "button": 0,
                "modifiers": 0, "pointer_id": 0
            });
            let up = json!({
                "type": "pointer_up", "x": x, "y": y, "button": 0, "pointer_id": 0
            });
            let _ = crate::ui_bridge::send_input_raw(&down.to_string());
            let _ = crate::ui_bridge::send_input_raw(&up.to_string());
            restored["focus"] = json!(true);
        }
    }

    for (id, value) in &ctx.form_drafts {
        let patch = json!({ "op": "set_input", "id": id, "value": value });
        let _ = crate::ui_bridge::push_patch_raw(&patch.to_string());
        restored["drafts"] = json!(restored["drafts"].as_u64().unwrap_or(0) + 1);
    }
    let _ = crate::ui_bridge::command_raw("{\"cmd\":\"wait\",\"ms\":16,\"timeout_ms\":1000}");
    // Evidence for the gate: report the offsets/values the engine actually
    // holds after the restore, not just how many events were sent.
    if let Some(state) = crate::ui_bridge::command_raw("{\"cmd\":\"state\"}")
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
    {
        let mut after = serde_json::Map::new();
        if let Some(scrolls) = state.get("scrolls").and_then(Value::as_object) {
            for (id, row) in scrolls {
                if ctx.scroll.contains_key(id) {
                    after.insert(
                        id.clone(),
                        row.get("offset_y").cloned().unwrap_or(Value::Null),
                    );
                }
            }
        }
        restored["scroll_after"] = Value::Object(after);
        let mut drafts = serde_json::Map::new();
        if let Some(nodes) = state.get("nodes").and_then(Value::as_object) {
            for (id, node) in nodes {
                if ctx.form_drafts.contains_key(id) {
                    if let Some(v) = node.get("value") {
                        drafts.insert(id.clone(), v.clone());
                    }
                }
            }
        }
        restored["draft_after"] = Value::Object(drafts);
    }
    log_event("restore", restored.clone());
    restored
}

/// Host helper: add the fields only the app knows (route/tab) to the child's
/// typed context, then publish it through the continuity cache.
pub fn merge_host_state(
    mut ctx: UiWarmContext,
    route: &str,
    tab: &str,
) -> Result<UiWarmContext, String> {
    if !route.is_empty() {
        ctx.route = route.to_string();
    }
    if !tab.is_empty() {
        ctx.tab = tab.to_string();
    }
    ctx.validate()?;
    Ok(ctx)
}

/// Parse the child's `warm_capture` reply.
pub fn parse_warm(value: &Value) -> Result<UiWarmContext, String> {
    UiWarmContext::from_value(value.clone())
}

/// Read/write the gate's warm dump. This is a test seam, not production
/// persistence: a sensitive `UiWarmContext` only crosses a real process
/// boundary through the fail-closed continuity cache or an explicit file the
/// operator chose.
pub fn dump_path() -> Option<PathBuf> {
    std::env::var("SOFUU_UI_WARM_DUMP")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .map(PathBuf::from)
}

pub fn load_path() -> Option<PathBuf> {
    std::env::var("SOFUU_UI_WARM_FILE")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .map(PathBuf::from)
}

pub fn read_warm_file(path: &Path) -> Result<UiWarmContext, String> {
    let mut body = String::new();
    std::fs::File::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?
        .read_to_string(&mut body)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    let value: Value = serde_json::from_str(&body).map_err(|e| format!("parse warm dump: {e}"))?;
    UiWarmContext::from_value(value)
}

pub fn write_warm_file(path: &Path, ctx: &UiWarmContext) -> Result<(), String> {
    let value = ctx.to_value()?;
    let body = serde_json::to_vec_pretty(&value).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("publish {}: {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::continuity::{EnvelopeKind, UiWarmContext};

    #[test]
    fn warm_merge_keeps_the_child_fields_and_adds_route_tab() {
        let mut ctx = UiWarmContext::new(json!({ "id": "root", "kind": { "type": "container" } }));
        ctx.scroll.insert("list".into(), [0.0, 240.0]);
        ctx.form_drafts.insert("email".into(), "a@b.c".into());
        let merged = merge_host_state(ctx, "/settings", "security").unwrap();
        assert_eq!(merged.route, "/settings");
        assert_eq!(merged.tab, "security");
        assert_eq!(merged.scroll["list"], [0.0, 240.0]);
        assert_eq!(merged.form_drafts["email"], "a@b.c");
    }

    #[test]
    fn warm_dump_round_trips_atomically_and_rejects_foreign_shapes() {
        let dir = std::env::temp_dir().join(format!("sofuu-ui-warm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("warm.json");
        let mut ctx = UiWarmContext::new(json!({ "id": "root" }));
        ctx.title = "Probe".into();
        ctx.theme = "dark".into();
        ctx.scroll.insert("list".into(), [0.0, 120.0]);
        write_warm_file(&path, &ctx).unwrap();
        let back = read_warm_file(&path).unwrap();
        assert_eq!(back, ctx);
        assert!(!path.with_extension("tmp").exists());

        std::fs::write(&path, br#"{"scene_ir": []}"#).unwrap();
        assert!(read_warm_file(&path).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn child_envelope_is_sensitive_and_bounded() {
        let ctx = UiWarmContext::new(json!({ "id": "root" }));
        let env = ctx.to_envelope("ui:probe", 1).unwrap();
        assert_eq!(env.kind, EnvelopeKind::Ui);
        assert!(env.sensitive);
        assert!(env.size_bytes() <= crate::rt::continuity::UI_WARM_MAX_BYTES);
    }
}
