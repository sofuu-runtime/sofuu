//! Stable C ABI exported by the standalone shared library (`libsofuu_gpu.{dylib,so,dll}`).
//!
//! Keeps `sofuu` / compiled agent binaries 100% separate from the UI stack: when `--ui` is
//! passed, the CLI/agent dynamically loads this shared library via `dlopen()` / `LoadLibrary`
//! and communicates across these JSON/C-ABI entry points, while external native apps can link
//! or load the exact same library directly.
//!
//! The pointer/lifetime contract for every `unsafe extern "C"` entry point is
//! documented once in `include/sofuu_embed.h`; the Rust side keeps the ABI
//! types and validation in this module.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_void, CStr};
use std::os::raw::c_char;
use std::ptr;
use std::slice;
use std::sync::mpsc;
use std::sync::Mutex;

use sofuu_ui::{
    AutoAgentEvent, AutoComposer, AutoTriggerStat, InputEvent, Scene, ScenePatch, TableRow,
    ThemeMode, UIEvent,
};

use crate::{run_window, UiPatchSender, WindowConfig};

/// Incremented only on breaking C ABI changes.
pub const SOFUU_UI_ABI_VERSION: u32 = 2;

/// Semantic-event sender owned by the live session. Native chrome (the macOS
/// control strip) pushes an `EmuAction` through it, which wakes the worker's
/// blocking event wait instead of making it poll. Cleared when the window
/// closes.
static HOST_EVENT_TX: Mutex<Option<mpsc::Sender<UIEvent>>> = Mutex::new(None);

/// Serialized events that did not fit the caller's buffer on a previous
/// `sofuu_ui_wait_event_json` call. Bounded FIFO so large payloads are retried
/// in order instead of overwriting each other or growing without bound.
const MAX_PENDING_EVENTS: usize = 64;
static PENDING_EVENT_JSON: Mutex<std::collections::VecDeque<Vec<u8>>> =
    Mutex::new(std::collections::VecDeque::new());

/// Copy one serialized event into the caller's buffer, or stash it when the
/// buffer is too small. Returns the byte count or `-needed`.
unsafe fn copy_event_json(json: &[u8], out_buf: *mut u8, out_cap: usize) -> i64 {
    if out_buf.is_null() || json.len() > out_cap {
        if let Ok(mut queue) = PENDING_EVENT_JSON.lock() {
            if queue.len() >= MAX_PENDING_EVENTS {
                queue.pop_front();
            }
            queue.push_back(json.to_vec());
        }
        return -(json.len() as i64);
    }
    ptr::copy_nonoverlapping(json.as_ptr(), out_buf, json.len());
    json.len() as i64
}

/// Push a control-strip action onto the session's event stream. Returns false
/// when no live session is attached, so the caller can keep the legacy queue.
pub(crate) fn forward_strip_action(action: &str) -> bool {
    let Ok(guard) = HOST_EVENT_TX.lock() else {
        return false;
    };
    match guard.as_ref() {
        Some(tx) => tx
            .send(UIEvent::EmuAction {
                action: action.to_string(),
            })
            .is_ok(),
        None => false,
    }
}

/// Auto-Composer state owned by the native session (ABI v2).
///
/// The JS driver forwards generic telemetry here instead of rebuilding the
/// dashboard in JavaScript; `AutoComposer` builds the scene once and then
/// emits minimal `ScenePatch` deltas.
#[derive(Default)]
struct AutoUiState {
    composer: Option<AutoComposer>,
    mounted: bool,
}

/// Opaque handle handed to Thread 1 (`worker_cb`) while Thread 0 runs the native GPU window.
pub struct SofuuUiSession {
    sender: UiPatchSender,
    events: mpsc::Receiver<UIEvent>,
    auto: Mutex<AutoUiState>,
}

pub type SofuuUiWorkerFn = extern "C" fn(session: *mut SofuuUiSession, user_ctx: *mut c_void);

#[no_mangle]
pub extern "C" fn sofuu_ui_abi_version() -> u32 {
    SOFUU_UI_ABI_VERSION
}

/// Open the native GPU window on Thread 0 (caller's main thread), run `worker_cb` on a
/// spawned worker thread (`Thread 1`), and block Thread 0 until the window closes.
///
/// Returns `0` on clean exit, negative error codes on invalid arguments or GPU/display failure.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_run_json(
    title_utf8: *const libc::c_char,
    width: f32,
    height: f32,
    initial_scene_json: *const u8,
    initial_scene_len: usize,
    worker_cb: Option<SofuuUiWorkerFn>,
    user_ctx: *mut c_void,
) -> i32 {
    if initial_scene_json.is_null() || initial_scene_len == 0 {
        return -1;
    }
    let scene_bytes = slice::from_raw_parts(initial_scene_json, initial_scene_len);
    let scene: Scene = match serde_json::from_slice(scene_bytes) {
        Ok(s) => s,
        Err(_) => return -2,
    };

    let title = if title_utf8.is_null() {
        scene.title.clone()
    } else {
        CStr::from_ptr(title_utf8).to_string_lossy().into_owned()
    };

    let cfg = WindowConfig {
        title,
        width: if width > 100.0 { width } else { 1024.0 },
        height: if height > 100.0 { height } else { 680.0 },
        ..WindowConfig::default()
    };

    let user_ctx_addr = user_ctx as usize;
    let mut worker_join: Option<std::thread::JoinHandle<()>> = None;
    let res = run_window(cfg, scene, |handle| {
        if let Some(cb) = worker_cb {
            if let Ok(mut slot) = HOST_EVENT_TX.lock() {
                *slot = Some(handle.event_sender());
            }
            let (sender, events) = handle.split();
            worker_join = Some(std::thread::spawn(move || {
                let mut session = SofuuUiSession {
                    sender,
                    events,
                    auto: Mutex::new(AutoUiState::default()),
                };
                cb(&mut session, user_ctx_addr as *mut c_void);
            }));
        }
    });

    if let Ok(mut slot) = HOST_EVENT_TX.lock() {
        if let Some(tx) = slot.take() {
            let _ = tx.send(UIEvent::WindowClosed);
        }
    }
    if let Some(jh) = worker_join {
        let _ = jh.join();
    }

    match res {
        Ok(()) => 0,
        Err(err) => {
            // Without this the caller only sees `status -3` and has no idea
            // which backend/display failed.
            eprintln!("[ui] window backend failed: {err}");
            -3
        }
    }
}

/// Shared body of the live/headless extended launchers (E6/E9).
unsafe fn launch_ex(
    headless: bool,
    config_json: *const u8,
    config_len: usize,
    initial_scene_json: *const u8,
    initial_scene_len: usize,
    worker_cb: Option<SofuuUiWorkerFn>,
    user_ctx: *mut c_void,
) -> i32 {
    if config_json.is_null()
        || config_len == 0
        || initial_scene_json.is_null()
        || initial_scene_len == 0
    {
        return -1;
    }
    let cfg_bytes = slice::from_raw_parts(config_json, config_len);
    let cfg: serde_json::Value = match serde_json::from_slice(cfg_bytes) {
        Ok(v) => v,
        Err(_) => return -2,
    };
    let scene_bytes = slice::from_raw_parts(initial_scene_json, initial_scene_len);
    let scene: Scene = match serde_json::from_slice(scene_bytes) {
        Ok(s) => s,
        Err(_) => return -2,
    };
    let f = |k: &str, d: f32| {
        cfg.get(k)
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(d)
    };
    let b = |k: &str, d: bool| cfg.get(k).and_then(|v| v.as_bool()).unwrap_or(d);
    let s = |k: &str| cfg.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let emulator = match (s("platform"), s("device"), s("profiles_json")) {
        (Some(platform), Some(device), Some(profiles_json)) => Some(crate::EmulatorWindow {
            platform,
            device,
            profiles_json,
        }),
        _ => None,
    };
    let window = WindowConfig {
        title: s("title").unwrap_or_else(|| scene.title.clone()),
        width: f("width", 1024.0).max(100.0),
        height: f("height", 680.0).max(100.0),
        min_width: f("min_width", 360.0),
        min_height: f("min_height", 280.0),
        decorations: b("decorations", true),
        resizable: b("resizable", true),
        scale: cfg.get("scale").and_then(|v| v.as_f64()).map(|v| v as f32),
        corner_radius: f("corner_radius", 18.0),
        strip: b("strip", false),
        reticle: b("reticle", false),
        emulator,
        design: cfg
            .get("design")
            .cloned()
            .and_then(|v| serde_json::from_value(v).ok()),
        accent: cfg.get("accent").and_then(|v| v.as_u64()).map(|v| v as u32),
    };

    let user_ctx_addr = user_ctx as usize;
    let mut worker_join: Option<std::thread::JoinHandle<()>> = None;
    let on_ready = |handle: crate::UiHandle| {
        if let Some(cb) = worker_cb {
            if let Ok(mut slot) = HOST_EVENT_TX.lock() {
                *slot = Some(handle.event_sender());
            }
            let (sender, events) = handle.split();
            worker_join = Some(std::thread::spawn(move || {
                let mut session = SofuuUiSession {
                    sender,
                    events,
                    auto: Mutex::new(AutoUiState::default()),
                };
                cb(&mut session, user_ctx_addr as *mut c_void);
            }));
        }
    };
    let res = if headless {
        crate::run_headless(window, scene, on_ready)
    } else {
        run_window(window, scene, on_ready)
    };
    if let Ok(mut slot) = HOST_EVENT_TX.lock() {
        if let Some(tx) = slot.take() {
            let _ = tx.send(UIEvent::WindowClosed);
        }
    }
    if let Some(jh) = worker_join {
        let _ = jh.join();
    }
    match res {
        Ok(()) => 0,
        Err(err) => {
            eprintln!(
                "[ui] {} backend failed: {err}",
                if headless { "headless" } else { "window" }
            );
            -3
        }
    }
}

/// Extended launcher (E6): the config JSON carries the screen-exact window
/// contract (`decorations`, `resizable`, `scale`, `corner_radius`, `strip`,
/// platform/device/profiles) so the live emulator window is exactly the
/// simulated screen. Additive ABI; `sofuu_ui_run_json` keeps working.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_run_json_ex(
    config_json: *const u8,
    config_len: usize,
    initial_scene_json: *const u8,
    initial_scene_len: usize,
    worker_cb: Option<SofuuUiWorkerFn>,
    user_ctx: *mut c_void,
) -> i32 {
    unsafe {
        launch_ex(
            false,
            config_json,
            config_len,
            initial_scene_json,
            initial_scene_len,
            worker_cb,
            user_ctx,
        )
    }
}

/// Windowless extended launcher (E9 headless journeys): same config/worker
/// contract, but no native window or surface is created.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_run_headless_json_ex(
    config_json: *const u8,
    config_len: usize,
    initial_scene_json: *const u8,
    initial_scene_len: usize,
    worker_cb: Option<SofuuUiWorkerFn>,
    user_ctx: *mut c_void,
) -> i32 {
    unsafe {
        launch_ex(
            true,
            config_json,
            config_len,
            initial_scene_json,
            initial_scene_len,
            worker_cb,
            user_ctx,
        )
    }
}

/// Enqueue a JSON [`ScenePatch`] from Thread 1 and wake Thread 0 immediately.
/// Returns `0` on success, `-1` on null/invalid JSON, `-2` if window already closed.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_push_patch_json(
    session: *mut SofuuUiSession,
    patch_json: *const u8,
    patch_len: usize,
) -> i32 {
    if session.is_null() || patch_json.is_null() || patch_len == 0 {
        return -1;
    }
    let sess = &*session;
    let bytes = slice::from_raw_parts(patch_json, patch_len);
    let patch: ScenePatch = match serde_json::from_slice(bytes) {
        Ok(p) => p,
        Err(_) => return -1,
    };
    if sess.sender.push_patch(patch) {
        0
    } else {
        -2
    }
}

/// Freeze/unfreeze the engine clock (E7 step-frame). Additive ABI.
#[no_mangle]
pub extern "C" fn sofuu_ui_set_paused(paused: i32) -> i32 {
    crate::set_paused(paused != 0);
    0
}

/// Advance a paused engine by exactly one 60 Hz frame. Additive ABI.
#[no_mangle]
pub extern "C" fn sofuu_ui_step_frame() -> i32 {
    crate::step_frame();
    0
}

/// Toggle the live layout-bounds overlay. Additive ABI (E6 strip "Bounds").
#[no_mangle]
pub extern "C" fn sofuu_ui_set_bounds(on: i32) -> i32 {
    crate::set_bounds(on != 0);
    0
}

/// Inject a synthetic [`InputEvent`] (on-screen keyboard, agent gesture) into
/// Thread 0. Additive ABI (E7); returns `0` on success.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_send_input_json(
    session: *mut SofuuUiSession,
    input_json: *const u8,
    input_len: usize,
) -> i32 {
    if session.is_null() || input_json.is_null() || input_len == 0 {
        return -1;
    }
    let sess = &*session;
    let bytes = slice::from_raw_parts(input_json, input_len);
    let event: InputEvent = match serde_json::from_slice(bytes) {
        Ok(e) => e,
        Err(_) => return -1,
    };
    if sess.sender.send_input(event) {
        0
    } else {
        -2
    }
}

/// Execute one frame-serialised host command (E9.1) and return its JSON reply.
///
/// Request shapes:
/// `{"cmd":"state"}`, `{"cmd":"window"}`, `{"cmd":"anchor","id":"..."}`,
/// `{"cmd":"capture","path":"...","mode":"clean|annotated","audit_path":"...","rules":{...}}`,
/// `{"cmd":"gesture","events":[...],"step_ms":16}`, `{"cmd":"input","event":{...}}`,
/// `{"cmd":"shutdown"}`.
///
/// Returns bytes written, `0` for a command with no reply, `-needed` when the
/// caller's buffer is too small, `-1` invalid JSON, `-2` no live session and
/// `-3` when the engine did not reply in time.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_command_json(
    session: *mut SofuuUiSession,
    cmd_json: *const u8,
    cmd_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64 {
    if session.is_null() || cmd_json.is_null() || cmd_len == 0 {
        return -1;
    }
    let sess = &*session;
    let bytes = slice::from_raw_parts(cmd_json, cmd_len);
    let cmd: serde_json::Value = match serde_json::from_slice(bytes) {
        Ok(v) => v,
        Err(_) => return -1,
    };
    let name = cmd.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
    let reply = match name {
        "state" => {
            let (tx, rx) = mpsc::channel();
            if !sess
                .sender
                .command(crate::HostCommand::GetState { reply: tx })
            {
                return -2;
            }
            Some(rx.recv_timeout(std::time::Duration::from_secs(5)))
        }
        "window" => {
            let (tx, rx) = mpsc::channel();
            if !sess
                .sender
                .command(crate::HostCommand::GetWindow { reply: tx })
            {
                return -2;
            }
            Some(rx.recv_timeout(std::time::Duration::from_secs(5)))
        }
        "wait" => {
            let settled = cmd
                .get("settled")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let spec = if settled {
                crate::WaitSpec::Settled
            } else {
                crate::WaitSpec::Ms(cmd.get("ms").and_then(|v| v.as_f64()).unwrap_or(16.0))
            };
            let timeout_ms = cmd
                .get("timeout_ms")
                .and_then(|v| v.as_u64())
                .unwrap_or(5_000);
            let (tx, rx) = mpsc::channel();
            if !sess.sender.command(crate::HostCommand::Wait {
                spec,
                timeout_ms,
                reply: tx,
            }) {
                return -2;
            }
            Some(rx.recv_timeout(std::time::Duration::from_millis(
                timeout_ms.saturating_add(2_000),
            )))
        }
        "anchor" => {
            let Some(id) = cmd.get("id").and_then(|v| v.as_str()) else {
                return -1;
            };
            let (tx, rx) = mpsc::channel();
            if !sess.sender.command(crate::HostCommand::GetAnchor {
                id: id.to_string(),
                reply: tx,
            }) {
                return -2;
            }
            Some(rx.recv_timeout(std::time::Duration::from_secs(5)))
        }
        "gesture" | "input" => {
            let events = if name == "gesture" {
                match cmd.get("events").cloned() {
                    Some(v) => match serde_json::from_value::<Vec<InputEvent>>(v) {
                        Ok(e) => e,
                        Err(_) => return -1,
                    },
                    None => return -1,
                }
            } else {
                match cmd
                    .get("event")
                    .cloned()
                    .map(serde_json::from_value::<InputEvent>)
                {
                    Some(Ok(e)) => vec![e],
                    _ => return -1,
                }
            };
            let step_ms = cmd.get("step_ms").and_then(|v| v.as_f64()).unwrap_or(16.0);
            if !sess
                .sender
                .command(crate::HostCommand::Gesture { events, step_ms })
            {
                return -2;
            }
            None
        }
        "capture" => {
            let Some(path) = cmd.get("path").and_then(|v| v.as_str()) else {
                return -1;
            };
            let mode = match cmd.get("mode").and_then(|v| v.as_str()) {
                Some("annotated") => crate::CaptureMode::Annotated,
                _ => crate::CaptureMode::Clean,
            };
            let rules = match cmd.get("rules") {
                Some(v) => match serde_json::from_value::<sofuu_ui::audit::AuditRules>(v.clone()) {
                    Ok(r) => r,
                    Err(_) => return -1,
                },
                None => match serde_json::from_value(serde_json::json!({})) {
                    Ok(r) => r,
                    Err(_) => return -1,
                },
            };
            let (tx, rx) = mpsc::channel();
            let request = crate::CaptureRequest {
                path: path.to_string(),
                mode,
                audit_path: cmd
                    .get("audit_path")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                rules,
                overlay: cmd
                    .get("overlay")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            };
            if !sess
                .sender
                .command(crate::HostCommand::Capture { request, reply: tx })
            {
                return -2;
            }
            Some(rx.recv_timeout(std::time::Duration::from_secs(30)))
        }
        "design" => {
            let action = cmd
                .get("action")
                .and_then(|v| v.as_str())
                .unwrap_or("state")
                .to_string();
            let args = cmd.clone();
            let (tx, rx) = mpsc::channel();
            if !sess.sender.command(crate::HostCommand::Design {
                action,
                args,
                reply: tx,
            }) {
                return -2;
            }
            Some(rx.recv_timeout(std::time::Duration::from_secs(10)))
        }
        "strip_action" => {
            let Some(action) = cmd.get("action").and_then(|v| v.as_str()) else {
                return -1;
            };
            if !sess
                .sender
                .command(crate::HostCommand::Event(UIEvent::EmuAction {
                    action: action.to_string(),
                }))
            {
                return -2;
            }
            None
        }
        "event" => {
            let Some(event) = cmd.get("event").cloned() else {
                return -1;
            };
            let event = match serde_json::from_value::<UIEvent>(event) {
                Ok(e) => e,
                Err(_) => return -1,
            };
            if !sess.sender.command(crate::HostCommand::Event(event)) {
                return -2;
            }
            None
        }
        "activate" => {
            let _ = sess.sender.command(crate::HostCommand::Activate);
            None
        }
        "shutdown" => {
            let _ = sess.sender.command(crate::HostCommand::Shutdown);
            None
        }
        _ => return -1,
    };

    let Some(reply) = reply else {
        return 0;
    };
    let Ok(json) = reply else {
        return -3;
    };
    let bytes = json.as_bytes();
    if out_buf.is_null() || bytes.len() > out_cap {
        return -(bytes.len() as i64);
    }
    ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
    bytes.len() as i64
}

/// Non-blocking poll for the next semantic [`UIEvent`] serialized as UTF-8 JSON.
///
/// Returns bytes written (`> 0`) if an event was copied into `out_buf`, `0` if queue empty,
/// or negative needed length `-needed` if `out_cap` was too small.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_poll_event_json(
    session: *mut SofuuUiSession,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64 {
    if session.is_null() {
        return -1;
    }
    let sess = &*session;
    let Ok(ev) = sess.events.try_recv() else {
        return 0;
    };
    let Ok(json) = serde_json::to_vec(&ev) else {
        return -1;
    };
    if out_buf.is_null() || json.len() > out_cap {
        return -(json.len() as i64);
    }
    ptr::copy_nonoverlapping(json.as_ptr(), out_buf, json.len());
    json.len() as i64
}

/// Blocking poll used by the live pump. Waits up to `timeout_ms` for the next
/// semantic event (`< 0` = wait forever), returning `0` on timeout. This lets
/// an idle emulator sleep until a real input/strip event instead of waking at
/// 60 Hz. Additive ABI; callers fall back to `poll_event_json` when missing.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_wait_event_json(
    session: *mut SofuuUiSession,
    timeout_ms: i64,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64 {
    if session.is_null() {
        return -1;
    }
    if let Ok(mut queue) = PENDING_EVENT_JSON.lock() {
        if let Some(json) = queue.pop_front() {
            drop(queue);
            return copy_event_json(&json, out_buf, out_cap);
        }
    }
    let sess = &*session;
    let ev = if timeout_ms < 0 {
        sess.events.recv().ok()
    } else {
        sess.events
            .recv_timeout(std::time::Duration::from_millis(timeout_ms as u64))
            .ok()
    };
    let Some(ev) = ev else {
        return 0;
    };
    let Ok(json) = serde_json::to_vec(&ev) else {
        return -1;
    };
    copy_event_json(&json, out_buf, out_cap)
}

/// Poll a native control-strip action (`{"type":"emu_action","action":"rotate"}`).
/// Returns `0` when the queue is empty, a positive byte count on success, or
/// `-needed` when the caller's buffer is too small. Additive ABI (E6).
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_poll_host_action_json(out_buf: *mut u8, out_cap: usize) -> i64 {
    #[cfg(target_os = "macos")]
    {
        if let Some(action) = crate::backend::macos_metal::take_strip_action() {
            let json = serde_json::json!({
                "type": "emu_action",
                "action": action,
            })
            .to_string();
            let bytes = json.as_bytes();
            if out_buf.is_null() || bytes.len() > out_cap {
                return -(bytes.len() as i64);
            }
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
            return bytes.len() as i64;
        }
    }
    let _ = (out_buf, out_cap);
    0
}

// ── ABI v2: session-backed Auto-Composer ────────────────────────────────
//
// Additive symbols. A v1 caller is unaffected; a v2 driver can forward the
// generic runtime telemetry it already observes and let Rust own the
// dashboard scene + incremental patch stream.

fn lock_auto(session: &SofuuUiSession) -> std::sync::MutexGuard<'_, AutoUiState> {
    session.auto.lock().unwrap_or_else(|e| e.into_inner())
}

fn mount_auto(auto: &mut AutoUiState, title: &str, theme: ThemeMode) -> Vec<ScenePatch> {
    let composer = auto
        .composer
        .get_or_insert_with(|| AutoComposer::new(title, theme));
    if auto.mounted {
        return Vec::new();
    }
    auto.mounted = true;
    vec![ScenePatch::ReplaceScene(composer.build_scene())]
}

fn emit_patches(session: &SofuuUiSession, patches: Vec<ScenePatch>) -> i32 {
    for patch in patches {
        if !session.sender.push_patch(patch) {
            return -2;
        }
    }
    0
}

/// Ingest one generic agent/runtime telemetry event. Returns `0` on success,
/// `-1` on bad JSON, `-2` if the window already closed.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_ingest_agent_event_json(
    session: *mut SofuuUiSession,
    event_json: *const u8,
    event_len: usize,
) -> i32 {
    if session.is_null() || event_json.is_null() || event_len == 0 {
        return -1;
    }
    let bytes = slice::from_raw_parts(event_json, event_len);
    let Ok(raw) = std::str::from_utf8(bytes) else {
        return -1;
    };
    let Some(ev) = AutoAgentEvent::from_runtime_json(raw) else {
        return -1;
    };
    let sess = &*session;
    let mut auto = lock_auto(sess);
    let title = if ev.agent_name.is_empty() {
        "Sofuu Agent Runtime".to_string()
    } else {
        format!("Sofuu // {}", ev.agent_name)
    };
    let mut patches = mount_auto(&mut auto, &title, ThemeMode::Light);
    if let Some(composer) = auto.composer.as_mut() {
        patches.extend(composer.ingest_event(ev));
    }
    emit_patches(sess, patches)
}

/// Update the reactive-trigger telemetry table + gate KPI. Accepts
/// `sofuu.triggers.stats()` JSON verbatim (camelCase aliases included).
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_update_triggers_json(
    session: *mut SofuuUiSession,
    stats_json: *const u8,
    stats_len: usize,
) -> i32 {
    if session.is_null() || stats_json.is_null() || stats_len == 0 {
        return -1;
    }
    let bytes = slice::from_raw_parts(stats_json, stats_len);
    let Ok(stats) = serde_json::from_slice::<Vec<AutoTriggerStat>>(bytes) else {
        return -1;
    };
    let sess = &*session;
    let mut auto = lock_auto(sess);
    let mut patches = mount_auto(&mut auto, "Sofuu // Reactive Runtime", ThemeMode::Light);
    if let Some(composer) = auto.composer.as_mut() {
        patches.extend(composer.update_triggers(&stats));
    }
    emit_patches(sess, patches)
}

/// Replace generic operational state rows in the auto table.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_auto_state_rows_json(
    session: *mut SofuuUiSession,
    rows_json: *const u8,
    rows_len: usize,
) -> i32 {
    if session.is_null() || rows_json.is_null() || rows_len == 0 {
        return -1;
    }
    let bytes = slice::from_raw_parts(rows_json, rows_len);
    let Ok(rows) = serde_json::from_slice::<Vec<TableRow>>(bytes) else {
        return -1;
    };
    let sess = &*session;
    let mut auto = lock_auto(sess);
    let mut patches = mount_auto(&mut auto, "Sofuu // Reactive Runtime", ThemeMode::Light);
    if let Some(composer) = auto.composer.as_mut() {
        patches.extend(composer.update_state_rows(rows));
    }
    emit_patches(sess, patches)
}

/// Mount (or re-mount) the Auto-Composer scene with an optional
/// `{"title": "...", "theme": "dark"}` config.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_auto_mount_json(
    session: *mut SofuuUiSession,
    config_json: *const u8,
    config_len: usize,
) -> i32 {
    if session.is_null() {
        return -1;
    }
    let cfg: serde_json::Value = if config_json.is_null() || config_len == 0 {
        serde_json::Value::Null
    } else {
        let bytes = slice::from_raw_parts(config_json, config_len);
        serde_json::from_slice(bytes).unwrap_or(serde_json::Value::Null)
    };
    let title = cfg
        .get("title")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Sofuu Agent Runtime")
        .to_string();
    let theme = if cfg.get("theme").and_then(|v| v.as_str()) == Some("dark") {
        ThemeMode::Dark
    } else {
        ThemeMode::Light
    };
    let sess = &*session;
    let mut auto = lock_auto(sess);
    auto.mounted = true;
    let scene = if let Some(composer) = auto.composer.as_mut() {
        composer.title = title;
        composer.theme = theme;
        composer.build_scene()
    } else {
        let composer = AutoComposer::new(title, theme);
        let scene = composer.build_scene();
        auto.composer = Some(composer);
        scene
    };
    emit_patches(sess, vec![ScenePatch::ReplaceScene(scene)])
}

/// Serialize the current Auto-Composer scene (buffer contract matches
/// [`sofuu_ui_poll_event_json`]).
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_auto_scene_json(
    session: *mut SofuuUiSession,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64 {
    if session.is_null() {
        return -1;
    }
    let sess = &*session;
    let mut auto = lock_auto(sess);
    let composer = auto
        .composer
        .get_or_insert_with(|| AutoComposer::new("Sofuu Agent Runtime", ThemeMode::Light));
    let Ok(json) = serde_json::to_vec(&composer.build_scene()) else {
        return -1;
    };
    if out_buf.is_null() || json.len() > out_cap {
        return -(json.len() as i64);
    }
    ptr::copy_nonoverlapping(json.as_ptr(), out_buf, json.len());
    json.len() as i64
}

/// Build one pure-Rust `sofuu.uiKit` widget and return its `KitOutput` JSON.
///
/// Buffer contract matches [`sofuu_ui_poll_event_json`]: the caller passes a
/// buffer; a too-small buffer returns `-needed` and the caller retries.
///
/// # Safety
/// `widget`/`theme` must be NUL-terminated UTF-8; `props_json` must point to
/// `props_len` readable bytes (or be null with `props_len == 0`).
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_kit_build_json(
    widget: *const c_char,
    props_json: *const u8,
    props_len: usize,
    theme: *const c_char,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64 {
    if widget.is_null() {
        return -1;
    }
    let widget = match CStr::from_ptr(widget).to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    let theme = if theme.is_null() {
        ThemeMode::Light
    } else {
        match CStr::from_ptr(theme).to_str().unwrap_or("light") {
            "dark" => ThemeMode::Dark,
            _ => ThemeMode::Light,
        }
    };
    let props: serde_json::Value = if props_json.is_null() || props_len == 0 {
        serde_json::json!({})
    } else {
        let bytes = slice::from_raw_parts(props_json, props_len);
        match serde_json::from_slice(bytes) {
            Ok(v) => v,
            Err(e) => {
                let err = serde_json::json!({
                    "error": { "code": "E_KIT_PROPS", "message": e.to_string() }
                });
                return write_kit_json(&err, out_buf, out_cap);
            }
        }
    };
    let payload = match sofuu_ui::kit::build(widget, &props, theme) {
        Ok(out) => serde_json::to_value(out).unwrap_or_else(|e| {
            serde_json::json!({
                "error": { "code": "E_KIT_PROPS", "message": e.to_string() }
            })
        }),
        Err(e) => serde_json::json!({
            "error": { "code": e.code, "message": e.message }
        }),
    };
    write_kit_json(&payload, out_buf, out_cap)
}

unsafe fn write_kit_json(value: &serde_json::Value, out_buf: *mut u8, out_cap: usize) -> i64 {
    let Ok(json) = serde_json::to_vec(value) else {
        return -1;
    };
    if out_buf.is_null() || json.len() > out_cap {
        return -(json.len() as i64);
    }
    ptr::copy_nonoverlapping(json.as_ptr(), out_buf, json.len());
    json.len() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ui::{Align, Axis, Node, NodeKind, ThemeMode};
    use std::ffi::CString;

    #[test]
    fn kit_build_json_returns_a_node_and_handles() {
        let widget = CString::new("checkbox").unwrap();
        let theme = CString::new("light").unwrap();
        let props = br#"{"id":"cb","label":"Agree","checked":true}"#;
        let mut buf = vec![0u8; 4096];
        let n = unsafe {
            sofuu_ui_kit_build_json(
                widget.as_ptr(),
                props.as_ptr(),
                props.len(),
                theme.as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
            )
        };
        assert!(n > 0, "kit build returned {n}");
        let v: serde_json::Value = serde_json::from_slice(&buf[..n as usize]).unwrap();
        assert_eq!(v["node"]["id"], "cb");
        assert_eq!(v["node"]["kind"]["type"], "checkbox");
        assert_eq!(v["handles"][0]["event"], "change");
    }

    #[test]
    fn kit_build_json_reports_typed_errors() {
        let widget = CString::new("nope").unwrap();
        let theme = CString::new("light").unwrap();
        let props = br#"{"id":"x"}"#;
        let mut buf = vec![0u8; 1024];
        let n = unsafe {
            sofuu_ui_kit_build_json(
                widget.as_ptr(),
                props.as_ptr(),
                props.len(),
                theme.as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
            )
        };
        assert!(n > 0);
        let v: serde_json::Value = serde_json::from_slice(&buf[..n as usize]).unwrap();
        assert_eq!(v["error"]["code"], "E_UI_UNKNOWN_COMPONENT");
    }

    #[test]
    fn abi_version_and_json_patch_schema_roundtrip() {
        assert_eq!(sofuu_ui_abi_version(), 2);
        let scene = Scene::new(
            "Test",
            ThemeMode::Dark,
            Node::new(
                "root",
                NodeKind::Container {
                    axis: Axis::Column,
                    align: Align::Stretch,
                    gap: 8.0,
                    fold_width: None,
                    scrollable: false,
                    interactive: false,
                    style: None,
                    children: vec![],
                },
            ),
        );
        let json = serde_json::to_vec(&scene).unwrap();
        let parsed: Scene = serde_json::from_slice(&json).unwrap();
        assert_eq!(parsed, scene);

        let patch = ScenePatch::SetText {
            id: "a".into(),
            content: "ok".into(),
        };
        let pjson = serde_json::to_vec(&patch).unwrap();
        let pparsed: ScenePatch = serde_json::from_slice(&pjson).unwrap();
        assert_eq!(pparsed, patch);
    }

    #[test]
    fn runtime_event_and_trigger_normalization_match_js_streams() {
        let ev = AutoAgentEvent::from_runtime_json(
            r#"{"runId":"r1","agentName":"researcher","depth":1,"kind":"tool",
                "payload":{"name":"web.search","args":"{\"q\":\"x\"}","duration":42}}"#,
        )
        .expect("camelCase stream event");
        assert_eq!(ev.run_id, "r1");
        assert_eq!(ev.agent_name, "researcher");
        assert_eq!(ev.tool.as_deref(), Some("web.search"));
        assert_eq!(ev.elapsed_ms, Some(42));

        let approval = AutoAgentEvent::from_runtime_json(
            r#"{"kind":"approval_request",
                "payload":{"id":"a1","tool":"bash","args":"rm -rf","mode":"async"}}"#,
        )
        .expect("approval event");
        assert_eq!(approval.approval.unwrap().id, "a1");

        let stats: Vec<AutoTriggerStat> = serde_json::from_str(
            r#"[{"id":"t1","running":true,"ticks":4,"gateHits":2,"gateSkips":2,
                "aiCalls":1,"lastDurationMs":9}]"#,
        )
        .expect("triggers.stats() camelCase");
        assert_eq!(stats[0].gate_hits, 2);
        assert_eq!(stats[0].last_duration_ms, 9);
    }
}
