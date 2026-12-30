//! Zero-static-bloat dynamic loader & JS host bridge for `libsofuu_gpu.{dylib,so}` (`--ui`).
//!
//! `sofuu-core` has ZERO compile-time dependency on `sofuu-ui` or `sofuu-gpu`.
//! When `--ui` is passed on `sofuu run` or compiled standalone agent binaries, this module:
//!   1. Dynamically loads `libsofuu_gpu.{dylib,so}` via `dlopen()`.
//!   2. Hands Thread 0 (main OS thread) to `sofuu_ui_run_json(...)` for AppKit/Metal/GLES.
//!   3. Executes the Sofuu JS/agent runtime on Thread 1 while forwarding JSON `ScenePatch`
//!      updates and polling semantic `UIEvent` payloads cleanly across threads.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_void, CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, Ordering};
use std::sync::Arc;

use sofuu_ffi::bridge::{
    js_new_bool, js_new_string, js_to_string, register_global_fn, JSContext, JSValue,
    JSValueConst,
};
use sofuu_ffi::qjs;

pub const EXPECTED_UI_ABI_VERSION: u32 = 2;

type AbiVersionFn = unsafe extern "C" fn() -> u32;
type WorkerCb = extern "C" fn(session: *mut c_void, user_ctx: *mut c_void);
type RunJsonFn = unsafe extern "C" fn(
    title_utf8: *const c_char,
    width: f32,
    height: f32,
    initial_scene_json: *const u8,
    initial_scene_len: usize,
    worker_cb: Option<WorkerCb>,
    user_ctx: *mut c_void,
) -> i32;
type RunJsonExFn = unsafe extern "C" fn(
    config_json: *const u8,
    config_len: usize,
    initial_scene_json: *const u8,
    initial_scene_len: usize,
    worker_cb: Option<WorkerCb>,
    user_ctx: *mut c_void,
) -> i32;
type PushPatchJsonFn =
    unsafe extern "C" fn(session: *mut c_void, patch_json: *const u8, patch_len: usize) -> i32;
type PollEventJsonFn =
    unsafe extern "C" fn(session: *mut c_void, out_buf: *mut u8, out_cap: usize) -> i64;
type WaitEventJsonFn = unsafe extern "C" fn(
    session: *mut c_void,
    timeout_ms: i64,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64;
type IngestAgentEventFn =
    unsafe extern "C" fn(session: *mut c_void, event_json: *const u8, event_len: usize) -> i32;
type UpdateTriggersFn =
    unsafe extern "C" fn(session: *mut c_void, stats_json: *const u8, stats_len: usize) -> i32;
type AutoStateRowsFn =
    unsafe extern "C" fn(session: *mut c_void, rows_json: *const u8, rows_len: usize) -> i32;
type AutoMountFn =
    unsafe extern "C" fn(session: *mut c_void, config_json: *const u8, config_len: usize) -> i32;
type AutoSceneFn =
    unsafe extern "C" fn(session: *mut c_void, out_buf: *mut u8, out_cap: usize) -> i64;
type KitBuildFn = unsafe extern "C" fn(
    widget: *const c_char,
    props_json: *const u8,
    props_len: usize,
    theme: *const c_char,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64;
type HostActionFn = unsafe extern "C" fn(out_buf: *mut u8, out_cap: usize) -> i64;
type CommandFn = unsafe extern "C" fn(
    session: *mut c_void,
    cmd_json: *const u8,
    cmd_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
) -> i64;
type SendInputFn = unsafe extern "C" fn(session: *mut c_void, json: *const u8, len: usize) -> i32;
type PauseFn = extern "C" fn(paused: i32) -> i32;
type StepFn = extern "C" fn() -> i32;
type BoundsFn = extern "C" fn(on: i32) -> i32;

static ACTIVE_SESSION: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_PUSH_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_POLL_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_WAIT_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_HOST_ACTION_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_SEND_INPUT_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_COMMAND_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_PAUSE_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_STEP_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_BOUNDS_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_AUTO_EVENT_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_AUTO_TRIGGERS_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_AUTO_ROWS_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_AUTO_MOUNT_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_AUTO_SCENE_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static ACTIVE_KIT_BUILD_FN: AtomicPtr<c_void> = AtomicPtr::new(ptr::null_mut());
static UI_MOUNTED: AtomicBool = AtomicBool::new(false);
static WINDOW_CLOSED_SEEN: AtomicBool = AtomicBool::new(false);

/* PLAN-ADAPTIVE-COORDINATOR L4: in child mode the renderer lives in
 * `sofuu __worker ui`, so none of the ACTIVE_* function pointers above are
 * set in this process. These hold the spawn contract and the transport. */
#[cfg(unix)]
#[derive(Clone)]
struct PendingUi {
    title: String,
    config: Option<String>,
    scene: String,
    headless: bool,
    warm: Option<serde_json::Value>,
}

#[cfg(unix)]
static PENDING_UI: std::sync::Mutex<Option<PendingUi>> = std::sync::Mutex::new(None);
#[cfg(unix)]
static UI_CHILD: std::sync::Mutex<Option<Arc<crate::rt::ui_worker::UiChild>>> =
    std::sync::Mutex::new(None);
/// Supervisor slot for the live W_UI child (U0 PID registration).
#[cfg(unix)]
static UI_WORKER_SLOT: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
#[cfg(unix)]
static UI_HOST_ACTIVE: AtomicBool = AtomicBool::new(false);
/// U3: a window that is on screen pins the scheduler's `Ui` phase and
/// `ui_visible`; hiding it starts the grace clock that makes the renderer a
/// teardown candidate. No-op without a coordinator (one-shot CLI).
#[cfg(unix)]
fn note_ui_visible(visible: bool) {
    let Some(rt) = crate::rt::runtime_control::installed() else {
        return;
    };
    let now = crate::rt::runtime_control::now_ms();
    rt.supervisor.set_ui_visible(visible, now);
    rt.supervisor.set_phase(
        if visible {
            crate::rt::supervisor::ActivePhase::Ui
        } else {
            crate::rt::supervisor::ActivePhase::Idle
        },
        now,
    );
}#[cfg(unix)]
static UI_LAST_WARM: std::sync::Mutex<Option<(String, crate::rt::continuity::UiWarmContext)>> =
    std::sync::Mutex::new(None);
#[cfg(unix)]
static UI_ROUTE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
#[cfg(unix)]
static UI_TAB: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
/// The host sees every patch, so it is the cheapest place to retain the
/// compact SceneIR. The renderer's `state` carries the interaction fields
/// (scroll/focus/values); this carries the tree those fields address.
#[cfg(unix)]
static UI_SCENE: std::sync::Mutex<Option<serde_json::Value>> = std::sync::Mutex::new(None);
#[cfg(unix)]
static UI_SPAWN_WARNED: AtomicBool = AtomicBool::new(false);
/// True while a windowless W_UI session is running. `sofuu.ui` uses it to
/// skip the 16 ms event-pump interval, which would otherwise keep the host
/// event loop alive forever after a scripted headless mount.
pub(crate) static UI_HEADLESS_HOST: AtomicBool = AtomicBool::new(false);

/// Events pulled off the GPU session by the interactive emulator's own pump
/// loop. `sofuu ui emu` polls without running the uv loop (so it can also
/// watch files), so the event is queued for the JS pump that runs next.
static HOST_EVENTS: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

/// Pending interactive screenshot request: 0 none, 1 clean, 2 annotated.
static EMU_CAPTURE_REQUEST: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Toolbar state (theme/orientation/keyboard/platform/device) captured with
/// the request. The live loop uses it so `⌘S` reflects the window, not the
/// flags the process started with.
static EMU_CAPTURE_ENV: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Queue one already-parsed host event for the next `sofuu.ui.pump()`.
pub fn queue_host_event(json: &str) {
    let mut guard = HOST_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    guard.push_back(json.to_string());
}

fn host_poll_event() -> Option<String> {
    let mut guard = HOST_EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    guard.pop_front()
}

/// True after the GPU window reported `window_closed` (or its session died).
pub fn window_closed() -> bool {
    WINDOW_CLOSED_SEEN.load(Ordering::Acquire)
}

/// Toolbar / ⌘S request raised from JS. The interactive loop turns it into a
/// headless `sofuu ui snapshot` of the current profile.
pub fn take_emu_capture_request() -> Option<&'static str> {
    match EMU_CAPTURE_REQUEST.swap(0, Ordering::AcqRel) {
        1 => Some("clean"),
        2 => Some("annotated"),
        _ => None,
    }
}

/// Toolbar env queued with [`take_emu_capture_request`], if the shell sent one.
pub fn take_emu_capture_env() -> Option<String> {
    EMU_CAPTURE_ENV
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
}

/// Headless capture state used by `sofuu ui snapshot`.
///
/// The app runs through the ordinary `sofuu.ui` builders; the host functions
/// below simply record every `ScenePatch` instead of forwarding it to a GPU
/// window. `sofuu-emu` replays that patch stream through a real `UiEngine`,
/// so layout, springs and the audit are identical to the interactive path.
#[derive(Default)]
struct HeadlessUi {
    patches: Vec<String>,
    events: std::collections::VecDeque<String>,
    mounted: bool,
}

static HEADLESS_UI: std::sync::Mutex<Option<HeadlessUi>> = std::sync::Mutex::new(None);

/// Start recording UI patches for a headless render. Returns false when a
/// previous capture was still active (the caller decides whether to end it).
pub fn begin_headless() -> bool {
    let mut guard = HEADLESS_UI.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(HeadlessUi::default());
    true
}

pub fn end_headless() {
    let mut guard = HEADLESS_UI.lock().unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

pub fn headless_active() -> bool {
    HEADLESS_UI
        .lock()
        .map(|g| g.is_some())
        .unwrap_or(false)
}

/// Take the recorded patch stream, keeping the recorder active for another
/// action round.
pub fn headless_take_patches() -> Vec<String> {
    let mut guard = HEADLESS_UI.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_mut()
        .map(|h| std::mem::take(&mut h.patches))
        .unwrap_or_default()
}

/// True once any patch (usually `replace_scene`) has been recorded.
pub fn headless_mounted() -> bool {
    HEADLESS_UI
        .lock()
        .map(|g| g.as_ref().map(|h| h.mounted).unwrap_or(false))
        .unwrap_or(false)
}

/// Queue a semantic `UIEvent` for the next `sofuu.ui.pump()`.
pub fn headless_queue_event(json: &str) -> bool {
    let mut guard = HEADLESS_UI.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = guard.as_mut() {
        h.events.push_back(json.to_string());
        true
    } else {
        false
    }
}

fn headless_push_patch(json: &str) -> i32 {
    let mut guard = HEADLESS_UI.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = guard.as_mut() {
        h.mounted = true;
        h.patches.push(json.to_string());
        0
    } else {
        -2
    }
}

fn headless_poll_event() -> Option<String> {
    let mut guard = HEADLESS_UI.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_mut()
        .and_then(|h| h.events.pop_front())
}

/// Strip `--ui` (before an optional `--` separator) and return `(enabled, remaining_args)`.
pub fn take_ui_arg(args: &[String]) -> (bool, Vec<String>) {
    let mut enabled = false;
    let mut out = Vec::with_capacity(args.len());
    let mut passthrough = false;
    for a in args {
        if a == "--" {
            passthrough = true;
            out.push(a.clone());
            continue;
        }
        if !passthrough && a == "--ui" {
            enabled = true;
            continue;
        }
        out.push(a.clone());
    }
    (enabled, out)
}

#[cfg(target_os = "macos")]
const UI_LIB_FILENAME: &str = "libsofuu_gpu.dylib";
#[cfg(target_os = "windows")]
const UI_LIB_FILENAME: &str = "sofuu_gpu.dll";
#[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
const UI_LIB_FILENAME: &str = "libsofuu_gpu.so";

/// Search ordered candidate paths where `libsofuu_gpu` may live.
pub fn candidate_ui_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(env_p) = std::env::var("SOFUU_UI_LIB") {
        let trimmed = env_p.trim();
        if !trimmed.is_empty() {
            paths.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            paths.push(dir.join(UI_LIB_FILENAME));
            paths.push(dir.join("lib").join(UI_LIB_FILENAME));
            if let Some(parent) = dir.parent() {
                paths.push(parent.join("release").join(UI_LIB_FILENAME));
                paths.push(parent.join("debug").join(UI_LIB_FILENAME));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        paths.push(cwd.join(UI_LIB_FILENAME));
        paths.push(cwd.join("lib").join(UI_LIB_FILENAME));
        paths.push(cwd.join("target/release").join(UI_LIB_FILENAME));
        paths.push(cwd.join("target/debug").join(UI_LIB_FILENAME));
    }
    if let Ok(home) = std::env::var("HOME") {
        paths.push(PathBuf::from(home).join(".sofuu/lib").join(UI_LIB_FILENAME));
    }
    paths
}

struct LoadedUiLib {
    #[cfg(unix)]
    handle: *mut c_void,
    run_json: RunJsonFn,
    run_json_ex: Option<RunJsonExFn>,
    run_headless_ex: Option<RunJsonExFn>,
    push_patch_json: PushPatchJsonFn,
    poll_event_json: PollEventJsonFn,
    wait_event_json: Option<WaitEventJsonFn>,
    host_action: Option<HostActionFn>,
    command: Option<CommandFn>,
    send_input: Option<SendInputFn>,
    set_paused: Option<PauseFn>,
    step_frame: Option<StepFn>,
    set_bounds: Option<BoundsFn>,
    auto_event: Option<IngestAgentEventFn>,
    auto_triggers: Option<UpdateTriggersFn>,
    auto_rows: Option<AutoStateRowsFn>,
    auto_mount: Option<AutoMountFn>,
    auto_scene: Option<AutoSceneFn>,
    kit_build: Option<KitBuildFn>,
}

#[cfg(unix)]
impl Drop for LoadedUiLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
        }
    }
}

/// Pinned-key verification policy for `libsofuu_gpu` (PQC2 supply-chain
/// dual signing). Verification runs only when a root public key is pinned
/// via `SOFUU_PQC_PUBKEY` (1984-byte ML-DSA-65 or 2624-byte ML-DSA-87 dual
/// key, hex); until release keys are published the loader keeps its local
/// behaviour. `SOFUU_UI_DEV_UNSIGNED=1` is the explicit local override.
#[cfg(unix)]
#[derive(Debug, PartialEq, Eq)]
enum PqcPolicy {
    Off,
    Verify {
        pubkey_hex: String,
        params: &'static str,
    },
    InvalidKey,
}

#[cfg(unix)]
fn pqc_policy(pubkey_env: Option<&str>, dev_unsigned: bool) -> PqcPolicy {
    if dev_unsigned {
        return PqcPolicy::Off;
    }
    match pubkey_env.map(str::trim).filter(|s| !s.is_empty()) {
        None => PqcPolicy::Off,
        Some(hex) => match hex.len() {
            3968 => PqcPolicy::Verify {
                pubkey_hex: hex.to_string(),
                params: "65",
            },
            5248 => PqcPolicy::Verify {
                pubkey_hex: hex.to_string(),
                params: "87",
            },
            _ => PqcPolicy::InvalidKey,
        },
    }
}

#[cfg(unix)]
fn current_pqc_policy() -> PqcPolicy {
    let dev_unsigned = std::env::var("SOFUU_UI_DEV_UNSIGNED").is_ok_and(|v| v.trim() == "1");
    pqc_policy(
        std::env::var("SOFUU_PQC_PUBKEY").ok().as_deref(),
        dev_unsigned,
    )
}

/// Verify one candidate library against its `<lib>.sig.pqc.json` manifest
/// before `dlopen`, via the `pqc-artifact` helper (so the CLI binary pays
/// no size for the crypto). Any failure is fail-closed `E_UI_SIG_INVALID`.
#[cfg(unix)]
fn verify_ui_lib_pqc(path: &Path) -> Result<(), String> {
    let helper_env = std::env::var("SOFUU_PQC_BIN").ok().filter(|s| !s.is_empty());
    verify_ui_lib_pqc_with(path, &current_pqc_policy(), helper_env)
}

#[cfg(unix)]
fn verify_ui_lib_pqc_with(
    path: &Path,
    policy: &PqcPolicy,
    helper_env: Option<String>,
) -> Result<(), String> {
    let (pubkey_hex, params) = match policy {
        PqcPolicy::Off => return Ok(()),
        PqcPolicy::InvalidKey => {
            return Err(
                "E_UI_SIG_INVALID: SOFUU_PQC_PUBKEY is not a 1984-byte (ML-DSA-65) or \
                 2624-byte (ML-DSA-87) hex dual public key"
                    .to_string(),
            )
        }
        PqcPolicy::Verify { pubkey_hex, params } => (pubkey_hex, params),
    };
    let manifest = PathBuf::from(format!("{}.sig.pqc.json", path.display()));
    if !manifest.exists() {
        return Err(format!(
            "E_UI_SIG_INVALID: signed manifest missing next to {} (expected {})",
            path.display(),
            manifest.display()
        ));
    }
    let helper: PathBuf = match helper_env {
        Some(h) => PathBuf::from(h),
        None => {
            let sibling = std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(|d| d.join("pqc-artifact")));
            match sibling {
                Some(s) if s.exists() => s,
                _ => PathBuf::from("pqc-artifact"),
            }
        }
    };
    let provider = std::process::Command::new(&helper)
        .arg("provider")
        .output()
        .map_err(|e| format!(
            "E_UI_SIG_INVALID: could not run {}: {e} (build with `cargo build -p sofuu-pqc --bin pqc-artifact`)",
            helper.display()
        ))?;
    if !provider.status.success() || String::from_utf8_lossy(&provider.stdout).trim() != "ring+aws-lc" {
        return Err("E_UI_SIG_INVALID: pqc-artifact must use the ring and AWS-LC release provider".into());
    }
    let output = std::process::Command::new(&helper)
        .arg("verify")
        .arg("--artifact")
        .arg(path)
        .arg("--manifest")
        .arg(&manifest)
        .arg("--pubkey")
        .arg(pubkey_hex)
        .arg("--params")
        .arg(params)
        .output();
    match output {
        Err(e) => Err(format!(
            "E_UI_SIG_INVALID: could not run {}: {e}",
            helper.display()
        )),
        Ok(out) if out.status.success() => Ok(()),
        Ok(out) => {
            let detail = String::from_utf8_lossy(&out.stderr).trim().to_string();
            Err(format!(
                "E_UI_SIG_INVALID: {} rejected {}: {detail}",
                helper.display(),
                path.display()
            ))
        }
    }
}

#[cfg(unix)]
fn load_ui_lib() -> Result<LoadedUiLib, String> {
    let explicit_env = std::env::var("SOFUU_UI_LIB")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let candidates = if let Some(ref p) = explicit_env {
        vec![PathBuf::from(p)]
    } else {
        candidate_ui_lib_paths()
    };
    let mut handle: *mut c_void = ptr::null_mut();
    let mut last_err = String::new();

    for p in &candidates {
        if !p.exists() {
            continue;
        }
        // PQC2: when a root key is pinned, a candidate that fails dual
        // verification aborts the load instead of falling through to the
        // next (possibly attacker-planted) candidate.
        verify_ui_lib_pqc(p)?;
        let Ok(cpath) = CString::new(p.to_string_lossy().as_bytes()) else {
            continue;
        };
        let h = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !h.is_null() {
            handle = h;
            break;
        }
        let err_ptr = unsafe { libc::dlerror() };
        if !err_ptr.is_null() {
            last_err = unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy().into_owned();
        }
    }

    if handle.is_null()
        && explicit_env.is_none()
        && current_pqc_policy() == PqcPolicy::Off
    {
        // Final fallback: let dynamic linker search OS library paths by filename.
        // Skipped under a pinned PQC key: a system-path hit could not be
        // verified against a sidecar manifest, so it must not load.
        if let Ok(cpath) = CString::new(UI_LIB_FILENAME) {
            let h = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !h.is_null() {
                handle = h;
            }
        }
    }

    if handle.is_null() {
        let tried: Vec<String> = candidates.iter().map(|p| p.display().to_string()).collect();
        let detail = if last_err.is_empty() {
            format!("searched: {}", tried.join(", "))
        } else {
            last_err
        };
        return Err(format!(
            "E_UI_LIB_MISSING: could not load {UI_LIB_FILENAME} ({detail}). Build with `cargo build -p sofuu-gpu` or set SOFUU_UI_LIB."
        ));
    }

    unsafe fn sym<T>(handle: *mut c_void, name: &CStr) -> Result<T, String> {
        let ptr = libc::dlsym(handle, name.as_ptr());
        if ptr.is_null() {
            return Err(format!(
                "E_UI_ABI_MISMATCH: missing symbol `{}` in {UI_LIB_FILENAME}",
                name.to_string_lossy()
            ));
        }
        Ok(std::mem::transmute_copy(&ptr))
    }

    unsafe fn opt_sym<T>(handle: *mut c_void, name: &CStr) -> Option<T> {
        let ptr = libc::dlsym(handle, name.as_ptr());
        if ptr.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy(&ptr))
        }
    }

    let abi_fn: AbiVersionFn = unsafe { sym(handle, c"sofuu_ui_abi_version")? };
    let abi_ver = unsafe { abi_fn() };
    // v2 is additive: a v1 dylib keeps working without the auto-composer.
    if abi_ver != 1 && abi_ver != EXPECTED_UI_ABI_VERSION {
        unsafe { libc::dlclose(handle) };
        return Err(format!(
            "E_UI_ABI_MISMATCH: expected ABI v1 or v{EXPECTED_UI_ABI_VERSION}, got v{abi_ver}"
        ));
    }

    Ok(LoadedUiLib {
        handle,
        run_json: unsafe { sym(handle, c"sofuu_ui_run_json")? },
        run_json_ex: unsafe { opt_sym(handle, c"sofuu_ui_run_json_ex") },
        run_headless_ex: unsafe { opt_sym(handle, c"sofuu_ui_run_headless_json_ex") },
        push_patch_json: unsafe { sym(handle, c"sofuu_ui_push_patch_json")? },
        poll_event_json: unsafe { sym(handle, c"sofuu_ui_poll_event_json")? },
        wait_event_json: unsafe { opt_sym(handle, c"sofuu_ui_wait_event_json") },
        host_action: unsafe { opt_sym(handle, c"sofuu_ui_poll_host_action_json") },
        command: unsafe { opt_sym(handle, c"sofuu_ui_command_json") },
        send_input: unsafe { opt_sym(handle, c"sofuu_ui_send_input_json") },
        set_paused: unsafe { opt_sym(handle, c"sofuu_ui_set_paused") },
        step_frame: unsafe { opt_sym(handle, c"sofuu_ui_step_frame") },
        set_bounds: unsafe { opt_sym(handle, c"sofuu_ui_set_bounds") },
        auto_event: unsafe { opt_sym(handle, c"sofuu_ui_ingest_agent_event_json") },
        auto_triggers: unsafe { opt_sym(handle, c"sofuu_ui_update_triggers_json") },
        auto_rows: unsafe { opt_sym(handle, c"sofuu_ui_auto_state_rows_json") },
        auto_mount: unsafe { opt_sym(handle, c"sofuu_ui_auto_mount_json") },
        auto_scene: unsafe { opt_sym(handle, c"sofuu_ui_auto_scene_json") },
        kit_build: unsafe { opt_sym(handle, c"sofuu_ui_kit_build_json") },
    })
}

#[cfg(not(unix))]
fn load_ui_lib() -> Result<LoadedUiLib, String> {
    Err(format!(
        "E_UI_LIB_MISSING: dynamic UI loading on this OS requires Unix dlopen ({UI_LIB_FILENAME})"
    ))
}

/// Minimal domain-agnostic Light-theme boot scene shown instantaneously before JS mounts.
pub fn default_boot_scene_json(title: &str) -> String {
    let scene = serde_json::json!({
        "title": title,
        "theme": "light",
        "root": {
            "id": "boot_root",
            "padding": { "top": 18.0, "right": 18.0, "bottom": 18.0, "left": 18.0 },
            "kind": {
                "type": "container",
                "axis": "column",
                "align": "stretch",
                "gap": 12.0,
                "fold_width": null,
                "scrollable": false,
                "style": null,
                "children": [
                    {
                        "id": "boot_hdr",
                        "kind": {
                            "type": "container",
                            "axis": "row",
                            "align": "center",
                            "gap": 10.0,
                            "fold_width": null,
                            "scrollable": false,
                            "style": null,
                            "children": [
                                {
                                    "id": "boot_title",
                                    "width": { "fill": 1.0 },
                                    "kind": {
                                        "type": "text",
                                        "content": title,
                                        "size": 17.0,
                                        "color": null,
                                        "mono": false,
                                        "wrap": false
                                    }
                                },
                                {
                                    "id": "theme_toggle",
                                    "kind": { "type": "theme_toggle", "size": 34.0 }
                                }
                            ]
                        }
                    },
                    {
                        "id": "boot_stat",
                        "width": { "fill": 1.0 },
                        "height": { "fill": 1.0 },
                        "kind": {
                            "type": "stat",
                            "label": "Sofuu GPU Runtime",
                            "value": 1.0,
                            "value_text": "Ready",
                            "badge": "LIVE",
                            "caption": "Waiting for sofuu.ui.mount(...) or agent events",
                            "tone": "info",
                            "variant": "compact"
                        }
                    }
                ]
            }
        }
    });
    scene.to_string()
}

struct WorkerCtx {
    run: Option<Box<dyn FnOnce() -> i32 + Send>>,
    exit_code: Arc<AtomicI32>,
}

extern "C" fn ui_worker_trampoline(session: *mut c_void, user_ctx: *mut c_void) {
    ACTIVE_SESSION.store(session, Ordering::Release);
    UI_MOUNTED.store(false, Ordering::Release);
    WINDOW_CLOSED_SEEN.store(false, Ordering::Release);

    let ctx = unsafe { Box::from_raw(user_ctx as *mut WorkerCtx) };
    let rc = if let Some(f) = ctx.run { f() } else { 1 };
    ctx.exit_code.store(rc, Ordering::Release);

    // If the script succeeded and mounted a UI without running its own event wait loop,
    // keep the window interactive cleanly until the user closes it.
    if rc == 0 && UI_MOUNTED.load(Ordering::Acquire) && !WINDOW_CLOSED_SEEN.load(Ordering::Acquire) {
        while !WINDOW_CLOSED_SEEN.load(Ordering::Acquire) {
            match poll_event_raw() {
                Ok(Some(json)) => {
                    if json.contains("\"window_closed\"") {
                        WINDOW_CLOSED_SEEN.store(true, Ordering::Release);
                        break;
                    }
                }
                Ok(None) => std::thread::sleep(std::time::Duration::from_millis(40)),
                Err(_) => break,
            }
        }
    }

    ACTIVE_SESSION.store(ptr::null_mut(), Ordering::Release);
}

/// Screen-exact window contract for the live emulator (E6). `None` keeps the
/// legacy 1080×720 DevTools window for plain `--ui` apps. When `strip` is set,
/// backends embed the control surface in the same window while keeping the
/// screen subview at exactly `width × height` points.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct UiWindowSpec {
    pub width: f32,
    pub height: f32,
    pub decorations: bool,
    pub resizable: bool,
    pub scale: Option<f32>,
    pub corner_radius: f32,
    pub strip: bool,
    pub reticle: bool,
    pub platform: String,
    pub device: String,
    pub profiles_json: String,
    /// Emulator-only design launch config (`--design*`), passed through to the
    /// GPU launcher verbatim. `None` keeps the app-only pipeline.
    pub design: Option<serde_json::Value>,
    /// Brand accent override (`0xRRGGBBAA`), used by brand-transplant captures.
    pub accent: Option<u32>,
}

/// Launch the native GPU UI window on Thread 0 and execute `worker` on Thread 1.
pub fn run_with_ui<F>(title: &str, worker: F) -> ExitCode
where
    F: FnOnce() -> i32 + Send + 'static,
{
    run_with_ui_spec(title, None, worker)
}

/// Launch with an explicit screen-exact window contract (E6).
pub fn run_with_ui_spec<F>(title: &str, spec: Option<&UiWindowSpec>, worker: F) -> ExitCode
where
    F: FnOnce() -> i32 + Send + 'static,
{
    run_with_ui_mode(title, spec, false, worker)
}

/// Windowless variant of [`run_with_ui_spec`] for `--headless` journeys and
/// control sessions (E9): same engine/commands/capture, no OS window.
pub fn run_with_ui_spec_headless<F>(
    title: &str,
    spec: Option<&UiWindowSpec>,
    worker: F,
) -> ExitCode
where
    F: FnOnce() -> i32 + Send + 'static,
{
    run_with_ui_mode(title, spec, true, worker)
}

fn run_with_ui_mode<F>(
    title: &str,
    spec: Option<&UiWindowSpec>,
    headless: bool,
    worker: F,
) -> ExitCode
where
    F: FnOnce() -> i32 + Send + 'static,
{
    // CI/gate hook: a headless window still exercises the real renderer and
    // Rule A, but never asks AppKit for a display. Production commands leave
    // this unset.
    let headless = headless || std::env::var_os("SOFUU_UI_HEADLESS").is_some();
    #[cfg(unix)]
    {
        if crate::rt::ui_worker::wanted() {
            return run_with_ui_child(title, spec, headless, worker);
        }
        if std::env::var("SOFUU_UI_WORKER").ok().as_deref() != Some("0") {
            eprintln!(
                "[sofuu/ui] W_UI worker unavailable in this binary; \
                 rendering in-process (SOFUU_UI_WORKER=0 to silence)"
            );
        }
    }
    run_with_ui_inproc_raw(title, spec, headless, worker)
}

/// Spawn the renderer on first use, run the app in this process, then kill
/// the renderer (Rule A) and publish its warm context.
#[cfg(unix)]
fn run_with_ui_child<F>(
    title: &str,
    spec: Option<&UiWindowSpec>,
    headless: bool,
    worker: F,
) -> ExitCode
where
    F: FnOnce() -> i32 + Send + 'static,
{
    use crate::rt::ui_worker;

    let key = format!("app:{title}");
    let warm = load_warm_context(&key);
    let warm_json = warm.as_ref().and_then(|c| c.to_value().ok());
    let config = spec.and_then(|s| serde_json::to_string(s).ok());
    *UI_ROUTE.lock().unwrap_or_else(|e| e.into_inner()) = String::new();
    *UI_TAB.lock().unwrap_or_else(|e| e.into_inner()) = String::new();
    *UI_SCENE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *PENDING_UI.lock().unwrap_or_else(|e| e.into_inner()) = Some(PendingUi {
        title: title.to_string(),
        config,
        scene: default_boot_scene_json(title),
        headless,
        warm: warm_json.clone(),
    });
    UI_MOUNTED.store(false, Ordering::Release);
    WINDOW_CLOSED_SEEN.store(false, Ordering::Release);
    UI_HOST_ACTIVE.store(true, Ordering::Release);
    UI_HEADLESS_HOST.store(headless, Ordering::Release);
    note_ui_visible(true);
    ui_worker::log_event(
        "host_start",
        serde_json::json!({
            "title": title,
            "headless": headless,
            "warm": warm_json.is_some(),
        }),
    );

    let rc = worker();

    let child = UI_CHILD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(child) = child {
        let mounted = UI_MOUNTED.load(Ordering::Acquire);
        if !child.closed() {
            save_child_warm(&child, &key, "worker_done");
        }
        /* Legacy shell contract, preserved across the process boundary: a
         * script that mounted and returned keeps its window interactive until
         * the user closes it. A finished headless capture or a script that
         * never mounted is Rule A and leaves immediately. */
        if rc == 0 && mounted && !headless && !child.window_closed() && !child.closed() {
            let mut last_capture = std::time::Instant::now();
            while !child.window_closed() && !child.closed() {
                std::thread::sleep(std::time::Duration::from_millis(100));
                // Keep the warm snapshot fresh while the user interacts; a
                // kill during this wait can then resume the real scroll.
                if last_capture.elapsed() >= std::time::Duration::from_secs(2) {
                    if save_child_warm(&child, &key, "window_open") {
                        last_capture = std::time::Instant::now();
                    }
                }
            }
        }
        let report = child.shutdown();
        if let Some(key) = UI_WORKER_SLOT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            crate::rt::runtime_control::untrack_ephemeral(&key);
        }
        ui_worker::log_event(
            "host_exit",
            serde_json::json!({
                "mounted": mounted,
                "closed": child.window_closed(),
                "shutdown": report,
            }),
        );
    }

    UI_HOST_ACTIVE.store(false, Ordering::Release);
    UI_HEADLESS_HOST.store(false, Ordering::Release);
    *PENDING_UI.lock().unwrap_or_else(|e| e.into_inner()) = None;
    note_ui_visible(false);
    if rc == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from((rc.clamp(1, 255)) as u8)
    }
}

#[cfg(unix)]
fn load_warm_context(key: &str) -> Option<crate::rt::continuity::UiWarmContext> {
    use crate::rt::ui_worker;
    if let Some(path) = ui_worker::load_path() {
        match ui_worker::read_warm_file(&path) {
            Ok(ctx) => {
                ui_worker::log_event(
                    "warm_load",
                    serde_json::json!({ "source": "file", "bytes": ctx.to_value().map(|v| v.to_string().len()).unwrap_or(0) }),
                );
                return Some(ctx);
            }
            Err(e) => ui_worker::log_event("warm_load_reject", serde_json::json!({ "source": "file", "error": e })),
        }
    }
    if let Some((cached_key, ctx)) = UI_LAST_WARM
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
    {
        if cached_key == key {
            return Some(ctx.clone());
        }
    }
    let rt = crate::rt::runtime_control::installed()?;
    let envelope = rt
        .supervisor
        .continuity()
        .get(crate::rt::continuity::EnvelopeKind::Ui, key)?;
    match crate::rt::continuity::UiWarmContext::from_envelope(&envelope) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            ui_worker::log_event("warm_load_reject", serde_json::json!({ "source": "continuity", "error": e }));
            None
        }
    }
}

/// Ask the live renderer for its compact context and publish it. Returns
/// true when a valid, bounded context was stored.
#[cfg(unix)]
fn save_child_warm(child: &Arc<crate::rt::ui_worker::UiChild>, key: &str, why: &str) -> bool {
    use crate::rt::continuity::EnvelopeKind;
    use crate::rt::ui_worker;
    let value = match child.capture_warm() {
        Ok(v) => v,
        Err(e) => {
            ui_worker::log_event("warm_capture_fail", serde_json::json!({ "why": why, "error": e }));
            return false;
        }
    };
    let mut ctx = match ui_worker::parse_warm(&value) {
        Ok(c) => c,
        Err(e) => {
            ui_worker::log_event("warm_capture_reject", serde_json::json!({ "why": why, "error": e }));
            return false;
        }
    };
    // The renderer reports interaction state; the host owns the tree those
    // coordinates/ids address. Merging here keeps the child from shipping a
    // second full scene over the wire.
    if let Some(scene) = UI_SCENE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    {
        if let Some(root) = scene.get("root") {
            if root.is_object() {
                ctx.scene_ir = root.clone();
            }
        }
        if let Some(title) = scene.get("title").and_then(|t| t.as_str()) {
            if !title.is_empty() {
                ctx.title = title.to_string();
            }
        }
        if let Some(theme) = scene.get("theme").and_then(|t| t.as_str()) {
            if theme == "light" || theme == "dark" {
                ctx.theme = theme.to_string();
            }
        }
    }
    let route = UI_ROUTE.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let tab = UI_TAB.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let ctx = match ui_worker::merge_host_state(ctx, &route, &tab) {
        Ok(c) => c,
        Err(e) => {
            ui_worker::log_event("warm_capture_reject", serde_json::json!({ "why": why, "error": e }));
            return false;
        }
    };
    let bytes = ctx.to_value().ok().map(|v| v.to_string().len()).unwrap_or(0);
    *UI_LAST_WARM.lock().unwrap_or_else(|e| e.into_inner()) =
        Some((key.to_string(), ctx.clone()));
    if let Some(path) = ui_worker::dump_path() {
        if let Err(e) = ui_worker::write_warm_file(&path, &ctx) {
            ui_worker::log_event("warm_dump_fail", serde_json::json!({ "error": e }));
        }
    }
    if let Some(rt) = crate::rt::runtime_control::installed() {
        match ctx.to_envelope(key, 1) {
            Ok(envelope) => {
                if let Err(e) = rt.supervisor.continuity().put(envelope) {
                    ui_worker::log_event("warm_cache_reject", serde_json::json!({ "error": e }));
                }
            }
            Err(e) => ui_worker::log_event("warm_cache_reject", serde_json::json!({ "error": e })),
        }
    }
    ui_worker::log_event(
        "warm_saved",
        serde_json::json!({
            "why": why,
            "bytes": bytes,
            "scrolls": ctx.scroll.len(),
            "drafts": ctx.form_drafts.len(),
            "route": !ctx.route.is_empty(),
            "tab": !ctx.tab.is_empty(),
            "images": ctx.image_lru.len(),
        }),
    );
    let _ = EnvelopeKind::Ui;
    true
}

/// Direct in-process launcher. Used by hosts that opted out, by binaries that
/// cannot answer `__worker ui`, and by the child itself.
pub(crate) fn run_with_ui_inproc_raw<F>(
    title: &str,
    spec: Option<&UiWindowSpec>,
    headless: bool,
    worker: F,
) -> ExitCode
where
    F: FnOnce() -> i32 + Send + 'static,
{
    run_with_ui_inproc_scene(title, spec, headless, None, worker)
}

/// In-process launcher with an explicit initial Scene. The isolated child
/// uses this to make `UiWarmContext.scene_ir` (or the mounting patch) its
/// first frame instead of the generic boot scene.
pub(crate) fn run_with_ui_inproc_scene<F>(
    title: &str,
    spec: Option<&UiWindowSpec>,
    headless: bool,
    initial_scene: Option<&str>,
    worker: F,
) -> ExitCode
where
    F: FnOnce() -> i32 + Send + 'static,
{
    let lib = match load_ui_lib() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("\x1b[31mError:\x1b[0m {e}");
            return ExitCode::FAILURE;
        }
    };

    ACTIVE_PUSH_FN.store(lib.push_patch_json as *mut c_void, Ordering::Release);
    ACTIVE_POLL_FN.store(lib.poll_event_json as *mut c_void, Ordering::Release);
    ACTIVE_WAIT_FN.store(
        lib.wait_event_json
            .map_or(ptr::null_mut(), |f| f as *mut c_void),
        Ordering::Release,
    );
    ACTIVE_HOST_ACTION_FN.store(
        lib.host_action.map_or(ptr::null_mut(), |f| f as *mut c_void),
        Ordering::Release,
    );
    ACTIVE_SEND_INPUT_FN.store(
        lib.send_input.map_or(ptr::null_mut(), |f| f as *mut c_void),
        Ordering::Release,
    );
    ACTIVE_COMMAND_FN.store(
        lib.command.map_or(ptr::null_mut(), |f| f as *mut c_void),
        Ordering::Release,
    );
    ACTIVE_PAUSE_FN.store(
        lib.set_paused.map_or(ptr::null_mut(), |f| f as *mut c_void),
        Ordering::Release,
    );
    ACTIVE_STEP_FN.store(
        lib.step_frame.map_or(ptr::null_mut(), |f| f as *mut c_void),
        Ordering::Release,
    );
    ACTIVE_BOUNDS_FN.store(
        lib.set_bounds.map_or(ptr::null_mut(), |f| f as *mut c_void),
        Ordering::Release,
    );
    fn opt_ptr(f: Option<*mut c_void>) -> *mut c_void {
        f.unwrap_or(ptr::null_mut())
    }
    ACTIVE_AUTO_EVENT_FN.store(opt_ptr(lib.auto_event.map(|f| f as *mut c_void)), Ordering::Release);
    ACTIVE_AUTO_TRIGGERS_FN.store(opt_ptr(lib.auto_triggers.map(|f| f as *mut c_void)), Ordering::Release);
    ACTIVE_AUTO_ROWS_FN.store(opt_ptr(lib.auto_rows.map(|f| f as *mut c_void)), Ordering::Release);
    ACTIVE_AUTO_MOUNT_FN.store(opt_ptr(lib.auto_mount.map(|f| f as *mut c_void)), Ordering::Release);
    ACTIVE_AUTO_SCENE_FN.store(opt_ptr(lib.auto_scene.map(|f| f as *mut c_void)), Ordering::Release);
    ACTIVE_KIT_BUILD_FN.store(opt_ptr(lib.kit_build.map(|f| f as *mut c_void)), Ordering::Release);

    /* A windowless session is still a real engine: give the legacy
     * `run_with_ui_spec_headless(title, None, ..)` a default device box
     * instead of failing just because no screen contract was supplied. */
    let headless_default;
    let spec = if headless && spec.is_none() {
        headless_default = UiWindowSpec {
            width: 1080.0,
            height: 720.0,
            decorations: false,
            resizable: true,
            ..UiWindowSpec::default()
        };
        Some(&headless_default)
    } else {
        spec
    };

    let boot_scene = initial_scene
        .map(str::to_string)
        .unwrap_or_else(|| default_boot_scene_json(title));
    let title_c = CString::new(title).unwrap_or_else(|_| CString::new("Sofuu").unwrap());
    let exit_code = Arc::new(AtomicI32::new(0));
    let worker_box = Box::new(WorkerCtx {
        run: Some(Box::new(worker)),
        exit_code: Arc::clone(&exit_code),
    });
    let worker_ptr = Box::into_raw(worker_box) as *mut c_void;

    let run_ex = if headless {
        lib.run_headless_ex
    } else {
        lib.run_json_ex
    };
    if headless && (spec.is_none() || run_ex.is_none()) {
        eprintln!(
            "\x1b[31mError:\x1b[0m E_UI_HEADLESS_UNSUPPORTED: {UI_LIB_FILENAME} does not export sofuu_ui_run_headless_json_ex"
        );
        return ExitCode::FAILURE;
    }
    // A windowless in-process session (the `SOFUU_UI_WORKER=0` opt-out, a
    // standalone agent binary, or the child itself) must tell `sofuu.ui` to
    // stop installing its 16 ms event-pump interval; otherwise a scripted
    // headless mount never lets the host event loop finish.
    let prev_headless = UI_HEADLESS_HOST.swap(headless, Ordering::AcqRel);
    let ui_rc = if let (Some(spec), Some(run_ex)) = (spec, run_ex) {
        let cfg = serde_json::json!({
            "title": title,
            "width": spec.width,
            "height": spec.height,
            // Screen-exact emulator windows keep the device size as the floor;
            // plain app windows (the native desktop shell) stay resizable down
            // to a usable minimum so the shared phone layout can be reached.
            "min_width": if spec.strip { spec.width } else { 360.0f32.min(spec.width) },
            "min_height": if spec.strip { spec.height } else { 280.0f32.min(spec.height) },
            "decorations": spec.decorations,
            "resizable": spec.resizable,
            "scale": spec.scale,
            "corner_radius": spec.corner_radius,
            "strip": spec.strip,
            "reticle": spec.reticle,
            "platform": spec.platform,
            "device": spec.device,
            "profiles_json": spec.profiles_json,
            "design": spec.design,
            "accent": spec.accent,
        })
        .to_string();
        unsafe {
            run_ex(
                cfg.as_ptr(),
                cfg.len(),
                boot_scene.as_ptr(),
                boot_scene.len(),
                Some(ui_worker_trampoline),
                worker_ptr,
            )
        }
    } else {
        unsafe {
            (lib.run_json)(
                title_c.as_ptr(),
                spec.map_or(1080.0, |s| s.width),
                spec.map_or(720.0, |s| s.height),
                boot_scene.as_ptr(),
                boot_scene.len(),
                Some(ui_worker_trampoline),
                worker_ptr,
            )
        }
    };

    ACTIVE_SESSION.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_PUSH_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_POLL_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_WAIT_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_HOST_ACTION_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_SEND_INPUT_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_COMMAND_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_PAUSE_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_STEP_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_BOUNDS_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_AUTO_EVENT_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_AUTO_TRIGGERS_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_AUTO_ROWS_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_AUTO_MOUNT_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_AUTO_SCENE_FN.store(ptr::null_mut(), Ordering::Release);
    ACTIVE_KIT_BUILD_FN.store(ptr::null_mut(), Ordering::Release);
    UI_HEADLESS_HOST.store(prev_headless, Ordering::Release);

    if ui_rc != 0 {
        eprintln!(
            "\x1b[31mError:\x1b[0m E_UI_NO_DISPLAY: {} exited with status {ui_rc}",
            if headless {
                "headless UI session"
            } else {
                "UI window"
            }
        );
        return ExitCode::FAILURE;
    }

    let code = exit_code.load(Ordering::Acquire);
    if code == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from((code.clamp(1, 255)) as u8)
    }
}

#[cfg(unix)]
fn child_mode() -> bool {
    UI_HOST_ACTIVE.load(Ordering::Acquire)
}

#[cfg(unix)]
fn current_child() -> Option<Arc<crate::rt::ui_worker::UiChild>> {
    UI_CHILD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|c| !c.closed())
        .cloned()
}

/// Lazily create `W_UI`. Called from the first UI operation, so an app that
/// never mounts a scene never pays for a renderer. A launch patch replaces
/// the boot scene as the first frame when one is available.
#[cfg(unix)]
fn ensure_child(trigger: &str) -> Result<Arc<crate::rt::ui_worker::UiChild>, String> {
    use crate::rt::ui_worker;
    if let Some(child) = current_child() {
        return Ok(child);
    }
    let pending = PENDING_UI
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .ok_or_else(|| "E_UI_WORKER_STATE: no UI launch is pending".to_string())?;
    let exe = ui_worker::worker_exe()
        .ok_or_else(|| "E_UI_WORKER_UNAVAILABLE: cannot find a `sofuu` binary".to_string())?;
    /* U0: admission before the renderer boots. Over budget means a typed
     * refusal, never a best-effort spawn that pushes the host into swap. */
    crate::rt::runtime_control::admit_spawn(crate::rt::budget_governor::WorkerClass::Ui)
        .map_err(|e| {
            let detail = e.strip_prefix("E_MEM_BUDGET: ").unwrap_or(&e);
            format!("E_UI_MEM_BUDGET: {detail}")
        })?;
    let child = ui_worker::UiChild::spawn(
        &exe,
        &pending.title,
        pending.config.as_deref(),
        &pending.scene,
        pending.headless,
        pending.warm.as_ref(),
    )?;
    *UI_WORKER_SLOT
        .lock()
        .unwrap_or_else(|e| e.into_inner()) =
        crate::rt::runtime_control::track_ephemeral(
            crate::rt::budget_governor::WorkerClass::Ui,
            "ui",
            child.pid(),
        );
    ui_worker::log_event(
        "spawn_trigger",
        serde_json::json!({ "trigger": trigger, "lazy": true }),
    );
    let child = Arc::new(child);
    *UI_CHILD.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&child));
    Ok(child)
}

/// Build a `Scene` for the first frame from a `replace_scene` patch, so a
/// mount does not flash the generic boot scene.
#[cfg(unix)]
fn initial_scene_from_patch(json: &str) -> Option<String> {
    if !json.contains("\"replace_scene\"") {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(json).ok()?;
    if v.get("op").and_then(|o| o.as_str()) != Some("replace_scene") {
        return None;
    }
    let root = v.get("root")?.clone();
    if !root.is_object() {
        return None;
    }
    Some(
        serde_json::json!({
            "title": v.get("title").cloned().unwrap_or(serde_json::Value::Null),
            "theme": v.get("theme").cloned().unwrap_or_else(|| serde_json::json!("light")),
            "root": root,
        })
        .to_string(),
    )
}

/// Retain the compact SceneIR the interaction state points at. Only patches
/// that can change the warm payload are parsed; the hot path is still a pair
/// of substring tests for ordinary `set_*` traffic.
#[cfg(unix)]
fn track_patch(json: &str) {
    track_nav(json);
    let interesting = json.contains("\"replace_scene\"") || json.contains("\"set_");
    if !interesting {
        return;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
        return;
    };
    let op = v.get("op").and_then(|o| o.as_str()).unwrap_or("");
    if op == "replace_scene" {
        let root = v.get("root").cloned().unwrap_or(serde_json::Value::Null);
        if root.is_object() {
            *UI_SCENE.lock().unwrap_or_else(|e| e.into_inner()) = Some(serde_json::json!({
                "title": v.get("title").cloned().unwrap_or(serde_json::Value::Null),
                "theme": v.get("theme").cloned().unwrap_or_else(|| serde_json::json!("light")),
                "root": root,
            }));
        }
        return;
    }
    let mut guard = UI_SCENE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(scene) = guard.as_mut() else {
        return;
    };
    if op == "set_theme" {
        if let Some(mode) = v.get("mode").and_then(|m| m.as_str()) {
            scene["theme"] = serde_json::json!(mode);
        }
        return;
    }
    if let Some(root) = scene.get_mut("root") {
        apply_scene_patch(root, &v);
    }
}

#[cfg(unix)]
fn apply_scene_patch(node: &mut serde_json::Value, patch: &serde_json::Value) {
    let Some(map) = node.as_object_mut() else {
        return;
    };
    let id_matches = match (
        map.get("id").and_then(|v| v.as_str()),
        patch.get("id").and_then(|v| v.as_str()),
    ) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    };
    if id_matches {
        apply_scene_patch_at(map, patch);
    }
    for key in ["children", "routes", "items"] {
        if let Some(serde_json::Value::Array(items)) = map.get_mut(key) {
            for item in items {
                apply_scene_patch(item, patch);
            }
        }
    }
}

#[cfg(unix)]
fn apply_scene_patch_at(
    node: &mut serde_json::Map<String, serde_json::Value>,
    patch: &serde_json::Value,
) {
    let op = patch.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let Some(kind) = node
        .get_mut("kind")
        .and_then(|k| k.as_object_mut())
    else {
        return;
    };
    match op {
        "set_text" => {
            if let Some(v) = patch.get("content") {
                kind.insert("content".into(), v.clone());
            }
        }
        "set_input" | "set_text_area" => {
            if let Some(v) = patch.get("value") {
                kind.insert("value".into(), v.clone());
            }
        }
        "set_switch" | "set_checked" => {
            if let Some(v) = patch.get("checked") {
                kind.insert("checked".into(), v.clone());
            }
        }
        "set_tab" | "set_segmented" => {
            if let Some(v) = patch.get("active") {
                kind.insert("active".into(), v.clone());
            }
        }
        "set_select" => {
            if let Some(v) = patch.get("selected") {
                kind.insert("selected".into(), v.clone());
            }
            if let Some(v) = patch.get("open") {
                kind.insert("open".into(), v.clone());
            }
        }
        "set_disclosure_open" => {
            if let Some(v) = patch.get("open") {
                kind.insert("open".into(), v.clone());
            }
        }
        "set_children" => {
            if let Some(v) = patch.get("children") {
                kind.insert("children".into(), v.clone());
            }
        }
        "set_list_items" => {
            if let Some(v) = patch.get("items") {
                kind.insert("items".into(), v.clone());
            }
        }
        "set_image" => {
            if let Some(v) = patch.get("src") {
                kind.insert("src".into(), v.clone());
            }
        }
        "set_icon" => {
            if let Some(v) = patch.get("name") {
                kind.insert("name".into(), v.clone());
            }
            if let Some(v) = patch.get("color") {
                kind.insert("color".into(), v.clone());
            }
        }
        "set_slider" | "set_progress" => {
            if let Some(v) = patch.get("value") {
                kind.insert("value".into(), v.clone());
            }
        }
        "set_visible" => {
            if let Some(v) = patch.get("visible") {
                node.insert("visible".into(), v.clone());
            }
        }
        _ => {}
    }
}

/// Best-effort route/tab provenance for the warm context. This never affects
/// rendering; a malformed navigation patch is simply not recorded.
#[cfg(unix)]
fn track_nav(json: &str) {
    let interesting = json.contains("\"nav_") || json.contains("\"set_tab\"");
    if !interesting {
        return;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else {
        return;
    };
    match v.get("op").and_then(|o| o.as_str()).unwrap_or("") {
        "nav_push" | "nav_replace" => {
            let route = v.get("route").and_then(|r| {
                r.get("id")
                    .and_then(|i| i.as_str())
                    .or_else(|| r.as_str())
                    .or_else(|| r.get("title").and_then(|t| t.as_str()))
            });
            if let Some(route) = route {
                *UI_ROUTE.lock().unwrap_or_else(|e| e.into_inner()) = route.to_string();
            }
        }
        "nav_pop" | "nav_pop_to_root" => {
            *UI_ROUTE.lock().unwrap_or_else(|e| e.into_inner()) = String::new();
        }
        "set_tab" | "set_segmented" => {
            let id = v.get("id").and_then(|i| i.as_str()).unwrap_or("");
            let active = v.get("active").and_then(|a| a.as_u64()).unwrap_or(0);
            if !id.is_empty() {
                *UI_TAB.lock().unwrap_or_else(|e| e.into_inner()) = format!("{id}:{active}");
            }
        }
        _ => {}
    }
}

pub fn is_ui_attached() -> bool {
    #[cfg(unix)]
    if child_mode() {
        return true;
    }
    !ACTIVE_SESSION.load(Ordering::Acquire).is_null()
}

pub fn push_patch_raw(json: &str) -> i32 {
    #[cfg(unix)]
    if child_mode() {
        let spawned = current_child().is_some();
        let mut consumed = false;
        if !spawned {
            if let Some(scene) = initial_scene_from_patch(json) {
                if let Some(pending) = PENDING_UI
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_mut()
                {
                    pending.scene = scene;
                    consumed = true;
                }
            }
        }
        let child = match ensure_child("patch") {
            Ok(c) => c,
            Err(e) => {
                if !UI_SPAWN_WARNED.swap(true, Ordering::AcqRel) {
                    eprintln!("\x1b[31mError:\x1b[0m {e}");
                }
                return -2;
            }
        };
        if child.closed() {
            return -2;
        }
        if !consumed {
            if let Err(e) = child.send_raw("patch", json) {
                let _ = e;
                return -2;
            }
        }
        track_patch(json);
        UI_MOUNTED.store(true, Ordering::Release);
        return 0;
    }
    let sess = ACTIVE_SESSION.load(Ordering::Acquire);
    let fn_ptr = ACTIVE_PUSH_FN.load(Ordering::Acquire);
    if sess.is_null() || fn_ptr.is_null() {
        return -2;
    }
    let push_fn: PushPatchJsonFn = unsafe { std::mem::transmute(fn_ptr) };
    let rc = unsafe { push_fn(sess, json.as_ptr(), json.len()) };
    if rc == 0 {
        UI_MOUNTED.store(true, Ordering::Release);
    }
    rc
}

pub fn poll_event_raw() -> Result<Option<String>, i32> {
    #[cfg(unix)]
    if child_mode() {
        match current_child() {
            Some(child) => return Ok(child.poll_event()),
            None => return Ok(None),
        }
    }
    let sess = ACTIVE_SESSION.load(Ordering::Acquire);
    let fn_ptr = ACTIVE_POLL_FN.load(Ordering::Acquire);
    if sess.is_null() || fn_ptr.is_null() {
        return Err(-2);
    }
    let poll_fn: PollEventJsonFn = unsafe { std::mem::transmute(fn_ptr) };
    let mut buf = vec![0u8; 4096];
    let n = unsafe { poll_fn(sess, buf.as_mut_ptr(), buf.len()) };
    if n == 0 {
        return Ok(None);
    }
    if n < 0 {
        let needed = (-n) as usize;
        if needed == 0 || needed > 4 * 1024 * 1024 {
            return Err(-1);
        }
        buf.resize(needed, 0);
        let n2 = unsafe { poll_fn(sess, buf.as_mut_ptr(), buf.len()) };
        if n2 <= 0 {
            return Ok(None);
        }
        let s = String::from_utf8_lossy(&buf[..n2 as usize]).into_owned();
        if s.contains("\"window_closed\"") {
            WINDOW_CLOSED_SEEN.store(true, Ordering::Release);
        }
        return Ok(Some(s));
    }
    let s = String::from_utf8_lossy(&buf[..n as usize]).into_owned();
    if s.contains("\"window_closed\"") {
        WINDOW_CLOSED_SEEN.store(true, Ordering::Release);
    }
    Ok(Some(s))
}

/// Blocking counterpart to [`poll_event_raw`] for the live pump. Waits up to
/// `timeout_ms` (`< 0` = indefinitely) and returns `Ok(None)` on timeout.
/// When the loaded library predates the wait ABI, degrade to a bounded poll so
/// older dylibs still work.
pub fn wait_event_raw(timeout_ms: i64) -> Result<Option<String>, i32> {
    #[cfg(unix)]
    if child_mode() {
        match current_child() {
            Some(child) => return Ok(child.wait_event(timeout_ms)),
            None => return Ok(None),
        }
    }
    let sess = ACTIVE_SESSION.load(Ordering::Acquire);
    let wait_ptr = ACTIVE_WAIT_FN.load(Ordering::Acquire);
    if sess.is_null() {
        return Err(-2);
    }
    if wait_ptr.is_null() {
        let ms = if timeout_ms < 0 { 100 } else { timeout_ms as u64 };
        std::thread::sleep(std::time::Duration::from_millis(ms));
        return poll_event_raw();
    }
    thread_local! {
        static EVENT_BUF: std::cell::RefCell<Vec<u8>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    let wait_fn: WaitEventJsonFn = unsafe { std::mem::transmute(wait_ptr) };
    EVENT_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < 65536 {
            buf.resize(65536, 0);
        }
        let n = unsafe { wait_fn(sess, timeout_ms, buf.as_mut_ptr(), buf.len()) };
        if n == 0 {
            return Ok(None);
        }
        if n < 0 {
            return Err(-1);
        }
        let s = String::from_utf8_lossy(&buf[..n as usize]).into_owned();
        if s.contains("\"window_closed\"") {
            WINDOW_CLOSED_SEEN.store(true, Ordering::Release);
        }
        Ok(Some(s))
    })
}

/// Poll a native control-strip action (E6). Returns `None` when the strip is
/// absent or idle. The JSON is `{"type":"emu_action","action":"..."}`.
pub fn poll_host_action_raw() -> Option<String> {
    #[cfg(unix)]
    if child_mode() {
        return current_child().and_then(|c| c.poll_action());
    }
    let fp = ACTIVE_HOST_ACTION_FN.load(Ordering::Acquire);
    if fp.is_null() {
        return None;
    }
    let f: HostActionFn = unsafe { std::mem::transmute(fp) };
    let mut buf = vec![0u8; 4096];
    let n = unsafe { f(buf.as_mut_ptr(), buf.len()) };
    if n <= 0 {
        return None;
    }
    Some(String::from_utf8_lossy(&buf[..n as usize]).into_owned())
}

/// Inject a synthetic input event into the live engine (E7). Returns `0` on
/// success, `-2` when no live UI session is attached.
pub fn send_input_raw(json: &str) -> i32 {
    #[cfg(unix)]
    if child_mode() {
        let child = match ensure_child("input") {
            Ok(c) => c,
            Err(_) => return -2,
        };
        return match child.send_raw("input", json) {
            Ok(()) => 0,
            Err(_) => -2,
        };
    }
    let sess = ACTIVE_SESSION.load(Ordering::Acquire);
    let fp = ACTIVE_SEND_INPUT_FN.load(Ordering::Acquire);
    if sess.is_null() || fp.is_null() {
        return -2;
    }
    let f: SendInputFn = unsafe { std::mem::transmute(fp) };
    unsafe { f(sess, json.as_ptr(), json.len()) }
}

/// Execute one frame-serialised host command (E9) and return its JSON reply.
/// Blocks until the GPU thread has serviced the command.
pub fn command_raw(json: &str) -> Result<String, i32> {
    #[cfg(unix)]
    if child_mode() {
        let child = ensure_child("command").map_err(|_| -2)?;
        let reply = child
            .request_raw("cmd", json, std::time::Duration::from_secs(30))
            .map_err(|e| {
                if e.contains("TIMEOUT") {
                    -3
                } else {
                    -2
                }
            })?;
        return Ok(match reply {
            serde_json::Value::String(s) => s,
            other => other.to_string(),
        });
    }
    let sess = ACTIVE_SESSION.load(Ordering::Acquire);
    let fp = ACTIVE_COMMAND_FN.load(Ordering::Acquire);
    if sess.is_null() || fp.is_null() {
        return Err(-2);
    }
    let f: CommandFn = unsafe { std::mem::transmute(fp) };
    let mut cap = 64 * 1024usize;
    loop {
        let mut buf = vec![0u8; cap];
        let n = unsafe { f(sess, json.as_ptr(), json.len(), buf.as_mut_ptr(), buf.len()) };
        if n >= 0 {
            return Ok(String::from_utf8_lossy(&buf[..n as usize]).into_owned());
        }
        if n >= -3 {
            return Err(n as i32);
        }
        let needed = (-n) as usize;
        if needed <= cap {
            return Err(-4);
        }
        cap = needed + 1024;
    }
}

/// Freeze/unfreeze the live engine clock (E7). Returns `0` on success.
pub fn set_paused_raw(paused: bool) -> i32 {
    #[cfg(unix)]
    if child_mode() {
        let child = match ensure_child("pause") {
            Ok(c) => c,
            Err(_) => return -2,
        };
        return match child.send_frame(&serde_json::json!({ "t": "paused", "v": paused })) {
            Ok(()) => 0,
            Err(_) => -2,
        };
    }
    let fp = ACTIVE_PAUSE_FN.load(Ordering::Acquire);
    if fp.is_null() {
        return -2;
    }
    let f: PauseFn = unsafe { std::mem::transmute(fp) };
    f(if paused { 1 } else { 0 })
}

/// Advance a paused live engine by one 60 Hz frame (E7).
pub fn step_frame_raw() -> i32 {
    #[cfg(unix)]
    if child_mode() {
        let child = match ensure_child("step") {
            Ok(c) => c,
            Err(_) => return -2,
        };
        return match child.send_frame(&serde_json::json!({ "t": "step" })) {
            Ok(()) => 0,
            Err(_) => -2,
        };
    }
    let fp = ACTIVE_STEP_FN.load(Ordering::Acquire);
    if fp.is_null() {
        return -2;
    }
    let f: StepFn = unsafe { std::mem::transmute(fp) };
    f()
}

/// Toggle the live layout-bounds overlay (E6 strip "Bounds").
pub fn set_bounds_raw(on: bool) -> i32 {
    #[cfg(unix)]
    if child_mode() {
        let child = match ensure_child("bounds") {
            Ok(c) => c,
            Err(_) => return -2,
        };
        return match child.send_frame(&serde_json::json!({ "t": "bounds", "v": on })) {
            Ok(()) => 0,
            Err(_) => -2,
        };
    }
    let fp = ACTIVE_BOUNDS_FN.load(Ordering::Acquire);
    if fp.is_null() {
        return -2;
    }
    let f: BoundsFn = unsafe { std::mem::transmute(fp) };
    f(if on { 1 } else { 0 })
}

/// The Auto-Composer frames (`__sofuu_ui_auto_*`) are session ops, so they
/// cross the same transport as patches. `None` means "not in child mode".
#[cfg(unix)]
fn child_auto(which: &str, json: &str) -> Option<i32> {
    if !child_mode() {
        return None;
    }
    let payload: serde_json::Value = match serde_json::from_str(json) {
        Ok(v) => v,
        Err(_) => return Some(-1),
    };
    let child = match ensure_child("auto") {
        Ok(c) => c,
        Err(_) => return Some(-2),
    };
    let frame = serde_json::json!({
        "t": "auto",
        "v": { "which": which, "v": payload }
    });
    let rc = child
        .request(frame, std::time::Duration::from_secs(5))
        .ok()
        .and_then(|v| v.as_i64())
        .unwrap_or(-3) as i32;
    if rc == 0 {
        UI_MOUNTED.store(true, Ordering::Release);
    }
    Some(rc)
}

pub fn auto_event_raw(json: &str) -> i32 {
    #[cfg(unix)]
    if let Some(rc) = child_auto("event", json) {
        return rc;
    }
    auto_raw(&ACTIVE_AUTO_EVENT_FN, json)
}

pub fn auto_triggers_raw(json: &str) -> i32 {
    #[cfg(unix)]
    if let Some(rc) = child_auto("triggers", json) {
        return rc;
    }
    auto_raw(&ACTIVE_AUTO_TRIGGERS_FN, json)
}

pub fn auto_rows_raw(json: &str) -> i32 {
    #[cfg(unix)]
    if let Some(rc) = child_auto("rows", json) {
        return rc;
    }
    auto_raw(&ACTIVE_AUTO_ROWS_FN, json)
}

pub fn auto_mount_raw(json: &str) -> i32 {
    #[cfg(unix)]
    if let Some(rc) = child_auto("mount", json) {
        return rc;
    }
    auto_raw(&ACTIVE_AUTO_MOUNT_FN, json)
}

pub fn auto_scene_json() -> Option<String> {
    #[cfg(unix)]
    if child_mode() {
        let child = ensure_child("auto_scene").ok()?;
        let reply = child
            .request(
                serde_json::json!({ "t": "auto_scene" }),
                std::time::Duration::from_secs(5),
            )
            .ok()?;
        return reply.as_str().map(str::to_string);
    }
    auto_scene_raw()
}

fn auto_raw(fn_ptr: &AtomicPtr<c_void>, json: &str) -> i32 {
    let sess = ACTIVE_SESSION.load(Ordering::Acquire);
    let fp = fn_ptr.load(Ordering::Acquire);
    if sess.is_null() || fp.is_null() {
        return -2;
    }
    let f: unsafe extern "C" fn(*mut c_void, *const u8, usize) -> i32 =
        unsafe { std::mem::transmute(fp) };
    let rc = unsafe { f(sess, json.as_ptr(), json.len()) };
    if rc == 0 {
        UI_MOUNTED.store(true, Ordering::Release);
    }
    rc
}

fn auto_scene_raw() -> Option<String> {
    let sess = ACTIVE_SESSION.load(Ordering::Acquire);
    let fp = ACTIVE_AUTO_SCENE_FN.load(Ordering::Acquire);
    if sess.is_null() || fp.is_null() {
        return None;
    }
    let f: AutoSceneFn = unsafe { std::mem::transmute(fp) };
    let mut buf = vec![0u8; 4096];
    let mut n = unsafe { f(sess, buf.as_mut_ptr(), buf.len()) };
    if n < 0 {
        let needed = (-n) as usize;
        if needed == 0 || needed > 4 * 1024 * 1024 {
            return None;
        }
        buf.resize(needed, 0);
        n = unsafe { f(sess, buf.as_mut_ptr(), buf.len()) };
    }
    if n <= 0 {
        return None;
    }
    Some(String::from_utf8_lossy(&buf[..n as usize]).into_owned())
}

/// Public kit builder: pure layout, but it still belongs to the UI process so
/// a snapshot/headless host never `dlopen`s the renderer just to build a node.
pub fn kit_build_json(widget: &str, props: &str, theme: &str) -> Option<String> {
    #[cfg(unix)]
    if child_mode() {
        let child = ensure_child("kit").ok()?;
        let props: serde_json::Value =
            serde_json::from_str(props).unwrap_or_else(|_| serde_json::json!({}));
        let frame = serde_json::json!({
            "t": "kit",
            "v": { "widget": widget, "props": props, "theme": theme }
        });
        let reply = child
            .request(frame, std::time::Duration::from_secs(5))
            .ok()?;
        return reply.as_str().map(str::to_string);
    }
    kit_build_raw(widget, props, theme)
}

/// Call the loaded `sofuu_ui_kit_build_json` with a growable buffer.
fn kit_build_raw(widget: &str, props: &str, theme: &str) -> Option<String> {
    if ACTIVE_KIT_BUILD_FN.load(Ordering::Acquire).is_null() && !ensure_kit_builder() {
        return None;
    }
    let fp = ACTIVE_KIT_BUILD_FN.load(Ordering::Acquire);
    if fp.is_null() {
        return None;
    }
    let f: KitBuildFn = unsafe { std::mem::transmute(fp) };
    let widget_c = CString::new(widget).ok()?;
    let theme_c = CString::new(theme).ok()?;
    let mut buf = vec![0u8; 8192];
    let mut n = unsafe {
        f(
            widget_c.as_ptr(),
            props.as_ptr(),
            props.len(),
            theme_c.as_ptr(),
            buf.as_mut_ptr(),
            buf.len(),
        )
    };
    if n < 0 {
        let needed = (-n) as usize;
        if needed == 0 || needed > 8 * 1024 * 1024 {
            return None;
        }
        buf.resize(needed, 0);
        n = unsafe {
            f(
                widget_c.as_ptr(),
                props.as_ptr(),
                props.len(),
                theme_c.as_ptr(),
                buf.as_mut_ptr(),
                buf.len(),
            )
        };
    }
    if n <= 0 {
        return None;
    }
    Some(String::from_utf8_lossy(&buf[..n as usize]).into_owned())
}

/// Lazily load `libsofuu_gpu` for the pure-Rust kit builders.
///
/// Headless `sofuu ui snapshot` runs the app in this process without opening a
/// window, so no UI session is attached. The kit builder is still a Rust
/// function in the dylib; load it once and keep the handle alive for the
/// process (the dylib is a process-lifetime dependency, like `--ui`).
fn ensure_kit_builder() -> bool {
    static TRIED: AtomicBool = AtomicBool::new(false);
    if !ACTIVE_KIT_BUILD_FN.load(Ordering::Acquire).is_null() {
        return true;
    }
    if TRIED.swap(true, Ordering::AcqRel) {
        return false;
    }
    match load_ui_lib() {
        Ok(lib) => {
            if let Some(f) = lib.kit_build {
                ACTIVE_KIT_BUILD_FN.store(f as *mut c_void, Ordering::Release);
                std::mem::forget(lib);
                true
            } else {
                false
            }
        }
        Err(_) => false,
    }
}

unsafe extern "C" fn js_ui_kit_build(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let err = |code: &str, message: &str| {
        serde_json::json!({ "error": { "code": code, "message": message } }).to_string()
    };
    if argc < 2 || argv.is_null() {
        return js_new_string(
            ctx,
            &err("E_KIT_PROPS", "expected (widget, propsJson, theme?)"),
        );
    }
    let Some(widget) = js_to_string(ctx, *argv) else {
        return js_new_string(ctx, &err("E_KIT_PROPS", "widget must be a string"));
    };
    let Some(props) = js_to_string(ctx, *argv.add(1)) else {
        return js_new_string(ctx, &err("E_KIT_PROPS", "props must be a JSON string"));
    };
    let theme = if argc >= 3 {
        js_to_string(ctx, *argv.add(2)).unwrap_or_else(|| "light".to_string())
    } else {
        "light".to_string()
    };
    match kit_build_json(&widget, &props, &theme) {
        Some(json) => js_new_string(ctx, &json),
        None => js_new_string(
            ctx,
            &err(
                "E_KIT_UNAVAILABLE",
                "libsofuu_gpu does not export sofuu_ui_kit_build_json",
            ),
        ),
    }
}

unsafe fn first_string(
    ctx: *mut JSContext,
    argc: c_int,
    argv: *const JSValueConst,
) -> Option<String> {
    if argc < 1 || argv.is_null() {
        return None;
    }
    js_to_string(ctx, *argv)
}

unsafe extern "C" fn js_ui_auto_event(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    match first_string(ctx, argc, argv) {
        Some(json) => qjs::sofuu_js_new_int32(ctx, auto_raw(&ACTIVE_AUTO_EVENT_FN, &json)),
        None => qjs::sofuu_js_new_int32(ctx, -1),
    }
}

unsafe extern "C" fn js_ui_auto_triggers(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    match first_string(ctx, argc, argv) {
        Some(json) => qjs::sofuu_js_new_int32(ctx, auto_raw(&ACTIVE_AUTO_TRIGGERS_FN, &json)),
        None => qjs::sofuu_js_new_int32(ctx, -1),
    }
}

unsafe extern "C" fn js_ui_auto_rows(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    match first_string(ctx, argc, argv) {
        Some(json) => qjs::sofuu_js_new_int32(ctx, auto_raw(&ACTIVE_AUTO_ROWS_FN, &json)),
        None => qjs::sofuu_js_new_int32(ctx, -1),
    }
}

unsafe extern "C" fn js_ui_auto_mount(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    match first_string(ctx, argc, argv) {
        Some(json) => qjs::sofuu_js_new_int32(ctx, auto_raw(&ACTIVE_AUTO_MOUNT_FN, &json)),
        None => qjs::sofuu_js_new_int32(ctx, -1),
    }
}

unsafe extern "C" fn js_ui_auto_scene(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    match auto_scene_raw() {
        Some(json) => js_new_string(ctx, &json),
        None => qjs::sofuu_js_null(),
    }
}

unsafe extern "C" fn js_ui_is_attached(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    js_new_bool(ctx, is_ui_attached() || headless_active())
}

unsafe extern "C" fn js_ui_headless(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    js_new_bool(ctx, headless_active() || UI_HEADLESS_HOST.load(Ordering::Acquire))
}

/// `__sofuu_emu_request_capture('annotated'|'clean')` — the interactive
/// toolbar/⌘S hook. The emulator loop performs the actual headless capture.
unsafe extern "C" fn js_emu_request_capture(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let mode = if argc > 0 { js_to_string(ctx, *argv) } else { None };
    let value = match mode.as_deref() {
        Some("clean") => 1,
        _ => 2,
    };
    let env = if argc > 1 {
        js_to_string(ctx, *argv.add(1))
    } else {
        None
    };
    *EMU_CAPTURE_ENV.lock().unwrap_or_else(|e| e.into_inner()) = env;
    EMU_CAPTURE_REQUEST.store(value, Ordering::Release);
    js_new_bool(ctx, true)
}

unsafe extern "C" fn js_ui_push_patch(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_new_int32(ctx, -1);
    }
    let Some(json) = js_to_string(ctx, *argv) else {
        return qjs::sofuu_js_new_int32(ctx, -1);
    };
    let rc = if headless_active() {
        headless_push_patch(&json)
    } else {
        push_patch_raw(&json)
    };
    qjs::sofuu_js_new_int32(ctx, rc)
}

unsafe extern "C" fn js_ui_set_paused(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let mut flag = 0u32;
    let paused = argc >= 1
        && unsafe { qjs::sofuu_js_to_uint32(ctx, &mut flag, *argv) } == 0
        && flag != 0;
    qjs::sofuu_js_new_int32(ctx, set_paused_raw(paused))
}

unsafe extern "C" fn js_ui_step_frame(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    qjs::sofuu_js_new_int32(ctx, step_frame_raw())
}

unsafe extern "C" fn js_ui_set_bounds(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let mut flag = 0u32;
    let on = argc >= 1
        && unsafe { qjs::sofuu_js_to_uint32(ctx, &mut flag, *argv) } == 0
        && flag != 0;
    qjs::sofuu_js_new_int32(ctx, set_bounds_raw(on))
}

unsafe extern "C" fn js_ui_send_input(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_new_int32(ctx, -1);
    }
    let Some(json) = js_to_string(ctx, *argv) else {
        return qjs::sofuu_js_new_int32(ctx, -1);
    };
    qjs::sofuu_js_new_int32(ctx, send_input_raw(&json))
}

unsafe extern "C" fn js_ui_poll_event(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    if headless_active() {
        if let Some(json) = headless_poll_event() {
            return js_new_string(ctx, &json);
        }
    }
    if let Some(json) = host_poll_event() {
        return js_new_string(ctx, &json);
    }
    match poll_event_raw() {
        Ok(Some(json)) => js_new_string(ctx, &json),
        _ => qjs::sofuu_js_null(),
    }
}

/// JS entry point for the U4 emulator host bridge. Registered under the
/// canonical `__sofuu_host_invoke` and the legacy `__sofuu_android_invoke`
/// only when `--host-bridge` opted in, so `bridge.js` keeps reporting
/// `E_HOST_UNAVAILABLE` by default.
unsafe extern "C" fn js_emu_host_invoke(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let action = first_string(ctx, argc, argv).unwrap_or_default();
    let args = if argc >= 2 {
        let raw = unsafe { js_to_string(ctx, *argv.add(1)) };
        raw.and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .unwrap_or_else(|| serde_json::json!({}))
    } else {
        serde_json::json!({})
    };
    /* Read the live runtime policy on every call: a `sofuu.policy.set()` from
     * the app/tooling applies to the next host action without re-registering. */
    let policy = crate::rt::policy::policy_json(ctx);
    let out = crate::emu_host::invoke(&action, &args, Some(&policy));
    js_new_string(ctx, &out.to_string())
}

/// Install the canonical and legacy host-invoke globals for an opted-in
/// emulator session.
///
/// # Safety
/// `ctx` must be the live QuickJS context owned by the emulator runtime.
pub unsafe fn register_emu_host_global(ctx: *mut JSContext) {
    register_global_fn(ctx, "__sofuu_host_invoke", js_emu_host_invoke);
    register_global_fn(ctx, "__sofuu_android_invoke", js_emu_host_invoke);
}

pub unsafe fn mod_ui_register(ctx: *mut JSContext) {
    register_global_fn(ctx, "__sofuu_ui_is_attached", js_ui_is_attached);
    register_global_fn(ctx, "__sofuu_ui_headless", js_ui_headless);
    register_global_fn(ctx, "__sofuu_emu_request_capture", js_emu_request_capture);
    register_global_fn(ctx, "__sofuu_ui_push_patch", js_ui_push_patch);
    register_global_fn(ctx, "__sofuu_ui_poll_event", js_ui_poll_event);
    register_global_fn(ctx, "__sofuu_ui_send_input", js_ui_send_input);
    register_global_fn(ctx, "__sofuu_ui_set_paused", js_ui_set_paused);
    register_global_fn(ctx, "__sofuu_ui_step_frame", js_ui_step_frame);
    register_global_fn(ctx, "__sofuu_ui_set_bounds", js_ui_set_bounds);
    // ABI v2: only expose the Rust Auto-Composer bridge when the loaded
    // libsofuu_gpu actually provides it, so JS can feature-detect cleanly.
    #[cfg(unix)]
    let child_host = crate::rt::ui_worker::wanted();
    #[cfg(not(unix))]
    let child_host = false;
    if child_host || !ACTIVE_AUTO_EVENT_FN.load(Ordering::Acquire).is_null() {
        register_global_fn(ctx, "__sofuu_ui_auto_event", js_ui_auto_event);
        register_global_fn(ctx, "__sofuu_ui_auto_triggers", js_ui_auto_triggers);
        register_global_fn(ctx, "__sofuu_ui_auto_rows", js_ui_auto_rows);
        register_global_fn(ctx, "__sofuu_ui_auto_mount", js_ui_auto_mount);
        register_global_fn(ctx, "__sofuu_ui_auto_scene", js_ui_auto_scene);
    }
    // Registered unconditionally: the headless snapshot path lazy-loads
    // `libsofuu_gpu` on first use instead of requiring a live window.
    register_global_fn(ctx, "__sofuu_ui_kit_build", js_ui_kit_build);
    // PQC3 LAN tunnel globals: only in opt-in `pqc-lan` builds (size cap).
    #[cfg(feature = "pqc-lan")]
    crate::rt::pqc_lan::register(ctx);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_ui_arg_strips_only_ui_flag_before_separator() {
        let args: Vec<String> = ["sofuu", "run", "--ui", "agent.js", "--", "--ui"]
            .into_iter()
            .map(ToString::to_string)
            .collect();
        let (has_ui, clean) = take_ui_arg(&args);
        assert!(has_ui);
        assert_eq!(clean, vec!["sofuu", "run", "agent.js", "--", "--ui"]);

        let plain: Vec<String> = ["sofuu", "run", "agent.js"]
            .into_iter()
            .map(ToString::to_string)
            .collect();
        let (has_ui2, clean2) = take_ui_arg(&plain);
        assert!(!has_ui2);
        assert_eq!(clean2, plain);
    }

    #[test]
    fn default_boot_scene_json_is_valid_light_scene() {
        let raw = default_boot_scene_json("Test Title");
        let val: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(val["title"], "Test Title");
        assert_eq!(val["theme"], "light");
        assert_eq!(val["root"]["kind"]["type"], "container");
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn candidate_paths_respect_env_override_first() {
        let _g = ENV_LOCK.lock().unwrap();
        let prev = std::env::var_os("SOFUU_UI_LIB");
        std::env::set_var("SOFUU_UI_LIB", "/tmp/custom_libsofuu_gpu.dylib");
        let paths = candidate_ui_lib_paths();
        assert_eq!(paths[0], std::path::Path::new("/tmp/custom_libsofuu_gpu.dylib"));
        if let Some(p) = prev {
            std::env::set_var("SOFUU_UI_LIB", p);
        } else {
            std::env::remove_var("SOFUU_UI_LIB");
        }
    }

    #[test]
    fn explicit_missing_env_override_returns_diagnostic_code() {
        let _g = ENV_LOCK.lock().unwrap();
        let prev = std::env::var_os("SOFUU_UI_LIB");
        std::env::set_var("SOFUU_UI_LIB", "/tmp/definitely_missing_sofuu_gpu_999999.dylib");
        let err = match load_ui_lib() {
            Ok(_) => panic!("expected E_UI_LIB_MISSING error for missing SOFUU_UI_LIB"),
            Err(e) => e,
        };
        if let Some(p) = prev {
            std::env::set_var("SOFUU_UI_LIB", p);
        } else {
            std::env::remove_var("SOFUU_UI_LIB");
        }
        assert!(err.starts_with("E_UI_LIB_MISSING:"), "unexpected error: {err}");
    }

    #[test]
    #[cfg(unix)]
    fn pqc_policy_maps_pinned_keys() {
        assert_eq!(pqc_policy(None, false), PqcPolicy::Off);
        assert_eq!(pqc_policy(Some("  "), false), PqcPolicy::Off);
        // The explicit local override wins over any pinned key.
        assert_eq!(
            pqc_policy(Some(&"a".repeat(3968)), true),
            PqcPolicy::Off
        );
        assert_eq!(
            pqc_policy(Some(&"a".repeat(3968)), false),
            PqcPolicy::Verify {
                pubkey_hex: "a".repeat(3968),
                params: "65",
            }
        );
        assert_eq!(
            pqc_policy(Some(&"b".repeat(5248)), false),
            PqcPolicy::Verify {
                pubkey_hex: "b".repeat(5248),
                params: "87",
            }
        );
        assert_eq!(pqc_policy(Some("abcd"), false), PqcPolicy::InvalidKey);
    }

    #[test]
    #[cfg(unix)]
    fn pqc_verify_fails_closed_without_manifest_or_key() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu_pqc_policy_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let lib = dir.join("libsofuu_gpu.dylib");
        std::fs::write(&lib, b"fake library").expect("write fake lib");

        // No pinned key: verification is off.
        assert_eq!(
            verify_ui_lib_pqc_with(&lib, &PqcPolicy::Off, None),
            Ok(())
        );
        // Malformed pinned key: fail closed before touching the loader.
        let err = verify_ui_lib_pqc_with(&lib, &PqcPolicy::InvalidKey, None).unwrap_err();
        assert!(err.starts_with("E_UI_SIG_INVALID:"), "{err}");
        // Pinned key but no sidecar manifest: fail closed.
        let policy = PqcPolicy::Verify {
            pubkey_hex: "ab".repeat(1984),
            params: "65",
        };
        let err = verify_ui_lib_pqc_with(&lib, &policy, None).unwrap_err();
        assert!(err.contains("signed manifest missing"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(unix)]
    fn pqc_verify_rejects_a_tampered_library() {
        // Needs the helper binary (cargo build -p sofuu-pqc --bin
        // pqc-artifact); skip cleanly when it has not been built.
        let helper = std::env::var_os("SOFUU_PQC_BIN")
            .map(PathBuf::from)
            .filter(|p| p.exists())
            .or_else(|| {
                std::env::current_exe()
                    .ok()
                    .and_then(|exe| exe.parent().and_then(|d| d.parent()).map(|d| d.join("pqc-artifact")))
                    .filter(|p| p.exists())
            });
        let Some(helper) = helper else {
            return;
        };
        let dir = std::env::temp_dir().join(format!(
            "sofuu_pqc_tamper_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let run = |args: &[&str]| {
            let out = std::process::Command::new(&helper)
                .args(args)
                .output()
                .expect("run pqc-artifact");
            assert!(
                out.status.success(),
                "pqc-artifact {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        };
        run(&["keygen", "--out", dir.to_str().expect("utf8 dir")]);
        let seed = std::fs::read_to_string(dir.join("pqc-seed.hex")).expect("seed");
        let pubkey = std::fs::read_to_string(dir.join("pqc-pub.hex")).expect("pubkey");
        let lib = dir.join("libsofuu_gpu.dylib");
        std::fs::write(&lib, b"genuine library bytes").expect("write lib");
        let manifest = PathBuf::from(format!("{}.sig.pqc.json", lib.display()));
        run(&[
            "sign",
            "--artifact",
            lib.to_str().expect("utf8 lib"),
            "--seed",
            seed.trim(),
            "--out",
            manifest.to_str().expect("utf8 manifest"),
        ]);
        let policy = PqcPolicy::Verify {
            pubkey_hex: pubkey.trim().to_string(),
            params: "65",
        };
        let helper_arg = Some(helper.to_string_lossy().into_owned());
        verify_ui_lib_pqc_with(&lib, &policy, helper_arg.clone()).expect("genuine lib verifies");

        // One appended byte must be rejected before dlopen.
        let mut bytes = std::fs::read(&lib).expect("read lib");
        bytes.push(0xFF);
        std::fs::write(&lib, &bytes).expect("tamper lib");
        let err = verify_ui_lib_pqc_with(&lib, &policy, helper_arg).unwrap_err();
        assert!(err.starts_with("E_UI_SIG_INVALID:"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
