// rt/brain_binding.rs — the coordinator-managed `sofuu.memory` surface
// (PLAN-ADAPTIVE-COORDINATOR-ON-DEMAND-LIFECYCLE, L3).
//
// This build links no QTSQ codec, so `rt/memory.rs` compiles the whole
// in-process brain surface out.  The portable `W_BRAIN` worker is therefore
// the only memory backend available, and this module gives it the JS shape
// the drivers already expect:
//
//     var brain = sofuu.memory.open(path, dim, space);
//     brain.remember(vec, text, role);
//     brain.recall(vec, k, queryText);
//     brain.rememberEntity(vec, text, name, etype);
//
// Every call is an RPC to a `SharedBrainWorker` (a real `sofuu __worker
// brain` child) and, when the command installed a coordinator, the call runs
// under a lease and the worker is registered with the `Supervisor` for kernel
// exit watching, idle TTL, false-kill respawn and `sofuu runtime status`.
//
// The first `open` spawns lazily (the plan's "first memory access").  An idle
// worker is stopped by the supervisor after the brain TTL; the next call
// revives it in place through the same handle (see `Supervisor::revive`), so
// the JS handle never learns about the stop.
//
// Fail-closed: no worker binary, a quarantined slot or a disabled opt-out
// throws a typed error (`.code`), never a silent write to a second store.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sofuu_ffi::bridge::{
    js_new_string, js_to_string, register_global_fn, JSCFunction, JSContext, JSValue, JSValueConst,
};
use sofuu_ffi::qjs;

use crate::rt::brain_worker::{remember_entity_op_id, SharedBrainWorker, E_WORKER_PROTOCOL};
use crate::rt::budget_governor::WorkerClass;
use crate::rt::runtime_control;
use crate::rt::supervisor::{Supervisor, WorkerProcess, WorkerState};

pub const E_WORKER_DISABLED: &str = "E_WORKER_DISABLED";
pub const E_WORKER_HANDLE: &str = "E_WORKER_HANDLE";
pub const E_WORKER_SPAWN: &str = "E_WORKER_SPAWN";
pub const E_WORKER_BUSY: &str = "E_WORKER_BUSY";
pub const E_WORKER_QUARANTINED: &str = "E_WORKER_QUARANTINED";
pub const E_WORKER_OP: &str = "E_WORKER_OP";

/// Plan §3.1: at most 1–4 active stores. A long-lived host that switches
/// workspaces keeps this bounded; the LRU path flushes before eviction.
const MAX_ACTIVE_STORES: usize = 4;

struct Slot {
    shared: SharedBrainWorker,
    /// Supervisor key (`instance_uuid`) when a coordinator is installed.
    key: String,
    path: String,
    dim: usize,
    space: String,
    last_used_ms: u64,
}

static REGISTRY: Mutex<BTreeMap<u32, Slot>> = Mutex::new(BTreeMap::new());
static NEXT_HANDLE: AtomicU32 = AtomicU32::new(1);
static CLI_WORKER_PROGRAM: AtomicBool = AtomicBool::new(false);

/// Called by the CLI binary that dispatches `__worker brain`. An embedded
/// runtime cannot assume its host executable implements that entry point.
pub fn enable_cli_worker_program() {
    CLI_WORKER_PROGRAM.store(true, Ordering::Relaxed);
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn error_json(code: &str, message: impl Into<String>) -> String {
    json!({ "ok": false, "code": code, "message": message.into() }).to_string()
}

fn ok_json(value: Value) -> String {
    json!({ "ok": true, "value": value }).to_string()
}

fn worker_program() -> Result<PathBuf, String> {
    if std::env::var("SOFUU_BRAIN_WORKER").ok().as_deref() == Some("0") {
        return Err(format!(
            "{E_WORKER_DISABLED}: SOFUU_BRAIN_WORKER=0 opts out of the brain worker"
        ));
    }
    if let Some(bin) = std::env::var_os("SOFUU_BRAIN_WORKER_BIN") {
        let path = PathBuf::from(bin);
        if path.exists() {
            return Ok(path);
        }
        return Err(format!(
            "{E_WORKER_SPAWN}: SOFUU_BRAIN_WORKER_BIN {} does not exist",
            path.display()
        ));
    }
    if CLI_WORKER_PROGRAM.load(Ordering::Relaxed) {
        return std::env::current_exe().map_err(|e| format!("{E_WORKER_SPAWN}: current_exe: {e}"));
    }
    Err(format!("{E_WORKER_SPAWN}: set SOFUU_BRAIN_WORKER_BIN to a Sofuu CLI executable"))
}

fn map_supervisor_error(err: crate::rt::supervisor::SupervisorError) -> (String, String) {
    use crate::rt::supervisor::SupervisorError as E;
    match err {
        E::Quarantined(key) => (
            E_WORKER_QUARANTINED.to_string(),
            format!("brain worker {key} is quarantined after repeated crashes"),
        ),
        E::Draining(key) | E::Respawning(key) => (
            E_WORKER_BUSY.to_string(),
            format!("brain worker {key} is respawning; retry"),
        ),
        E::UnknownWorker(key) => (
            E_WORKER_HANDLE.to_string(),
            format!("brain worker {key} is no longer registered"),
        ),
        E::MemBudget {
            class,
            needed_bytes,
            spendable_bytes,
        } => (
            "E_MEM_BUDGET".to_string(),
            format!(
                "E_MEM_BUDGET: {class:?} needs {needed_bytes} B, {spendable_bytes} B spendable"
            ),
        ),
        other => (E_WORKER_SPAWN.to_string(), other.to_string()),
    }
}

/// A plain spawn error keeps a budget refusal's own stable code so a JS
/// caller can branch on `E_MEM_BUDGET` instead of parsing a wrapped message.
fn spawn_error_code(message: &str) -> String {
    if message.starts_with("E_MEM_BUDGET") {
        "E_MEM_BUDGET".to_string()
    } else {
        E_WORKER_SPAWN.to_string()
    }
}

/// Register the worker with the process-wide coordinator when one exists.
/// One-shot commands deliberately have no coordinator; their worker lives
/// for the process and is flushed by the shim's `process.on('exit')` hook.
fn register_with_coordinator(shared: &SharedBrainWorker) -> String {
    let Some(rt) = runtime_control::installed() else {
        return String::new();
    };
    match rt.supervisor.register(
        WorkerClass::Brain,
        "brain",
        Box::new(shared.clone()),
        None,
        unix_ms(),
    ) {
        Ok(key) => key,
        Err(e) => {
            eprintln!("[sofuu/brain-binding] register worker: {e}");
            String::new()
        }
    }
}

fn supervisor_slot(key: &str) -> Option<(std::sync::Arc<Supervisor>, WorkerState)> {
    if key.is_empty() {
        return None;
    }
    let rt = runtime_control::installed()?;
    let state = rt.supervisor.state(key)?;
    Some((rt.supervisor.clone(), state))
}

/// Make sure the slot has a live process before a lease is taken. A stopped
/// or failed slot is restored by the handle itself and then re-attached with
/// `Supervisor::revive`; a quarantined slot is never bypassed.
fn ensure_live(slot: &Slot, supervisor: &Supervisor) -> Result<(), (String, String)> {
    let state = supervisor.state(&slot.key).ok_or_else(|| {
        (
            E_WORKER_HANDLE.to_string(),
            format!("brain worker {} is no longer registered", slot.key),
        )
    })?;
    match state {
        WorkerState::Active | WorkerState::Respawning | WorkerState::Draining => Ok(()),
        WorkerState::Quarantined => Err((
            E_WORKER_QUARANTINED.to_string(),
            format!("brain worker {} is quarantined", slot.key),
        )),
        WorkerState::Stopped | WorkerState::Failed => {
            // `respawn_in_place` takes `&mut self` on the trait, but every
            // field it touches is an `Arc`: the mutable clone replaces the
            // process and the registry's clone observes the new generation.
            let mut shared = slot.shared.clone();
            shared
                .respawn_in_place()
                .map_err(|e| (spawn_error_code(&e), e))?;
            supervisor
                .revive(&slot.key, Box::new(slot.shared.clone()), unix_ms())
                .map_err(map_supervisor_error)
        }
    }
}

fn with_lease<T>(
    slot: &Slot,
    call: impl FnOnce() -> Result<T, String>,
) -> Result<T, (String, String)> {
    match supervisor_slot(&slot.key) {
        Some((supervisor, _)) => {
            ensure_live(slot, &supervisor)?;
            let _lease = supervisor
                .acquire(&slot.key, unix_ms())
                .map_err(map_supervisor_error)?;
            call().map_err(|e| {
                let code = if e.starts_with(E_WORKER_PROTOCOL) {
                    E_WORKER_PROTOCOL
                } else {
                    E_WORKER_OP
                };
                (code.to_string(), e)
            })
        }
        None => call().map_err(|e| (E_WORKER_OP.to_string(), e)),
    }
}

fn floats(payload: &Value, key: &str) -> Result<Vec<f32>, String> {
    let values = payload
        .get(key)
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{E_WORKER_OP}: missing float array '{key}'"))?;
    let mut out = Vec::with_capacity(values.len());
    for v in values {
        let n = v
            .as_f64()
            .ok_or_else(|| format!("{E_WORKER_OP}: non-number in '{key}'"))?;
        out.push(n as f32);
    }
    Ok(out)
}

fn text_field(payload: &Value, key: &str, default: &str) -> String {
    payload
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
        .to_string()
}

fn dispatch(shared: &SharedBrainWorker, op: &str, payload: &Value) -> Result<Value, String> {
    match op {
        "remember" => {
            let vec = floats(payload, "vec")?;
            let text = text_field(payload, "text", "");
            let role = text_field(payload, "role", "user");
            let kv = payload.get("kv_page_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let id = if kv > 0 {
                let data = shared.call_op(
                    "brain_remember",
                    json!({ "vec": vec, "text": text, "role": role, "kv_page_id": kv }),
                )?;
                data.get("id")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| format!("{E_WORKER_OP}: remember returned no id"))?
                    as u32
            } else {
                shared.remember(&vec, &text, &role)?
            };
            Ok(json!({ "id": id }))
        }
        "remember_entity" | "remember_entity_turn" => {
            let vec = floats(payload, "vec")?;
            let text = text_field(payload, "text", "");
            let name = text_field(payload, "entity", "");
            if name.is_empty() {
                return Err(format!("{E_WORKER_OP}: {op} requires a non-empty entity"));
            }
            let etype = text_field(payload, "entity_type", "unknown");
            let scoped = op == "remember_entity_turn";
            let op_id = remember_entity_op_id(&vec, &text, &name, &etype, scoped);
            let receipt =
                shared.remember_entity_with_op_id(&vec, &text, &name, &etype, scoped, &op_id)?;
            Ok(json!({ "id": receipt.id, "replayed": receipt.replayed }))
        }
        "recall" => {
            let vec = floats(payload, "vec")?;
            let k = payload.get("k").and_then(|v| v.as_u64()).unwrap_or(15) as usize;
            let query = payload
                .get("query_text")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let hits = shared.recall_with_text(&vec, k, query)?;
            Ok(json!({ "hits": hits }))
        }
        "stats" => shared.stats(),
        "flush" => shared.flush(),
        "forget" | "pin" | "unpin" | "mark_positive" | "decay_tick" | "consolidate"
        | "kv_hints" | "list" => {
            let rpc = format!("brain_{op}");
            shared.call_op(&rpc, payload.clone())
        }
        other => Err(format!("{E_WORKER_OP}: unknown brain op {other}")),
    }
}

fn teardown(slot: Slot) {
    // Flushing a dead worker would park on the replacement barrier; only a
    // live incarnation can still make the pending records durable.
    if slot.shared.is_alive() {
        let _ = slot.shared.flush();
    }
    if !slot.key.is_empty() {
        if let Some(rt) = runtime_control::installed() {
            rt.supervisor.retire(&slot.key);
        }
    } else {
        let mut worker = slot.shared.clone();
        worker.kill();
    }
}

fn evict_lru() {
    let victim = {
        let slots = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        slots
            .iter()
            .min_by_key(|(_, slot)| slot.last_used_ms)
            .map(|(id, _)| *id)
    };
    if let Some(id) = victim {
        let slot = REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
        if let Some(slot) = slot {
            teardown(slot);
        }
    }
}

fn open(path: &str, dim: usize, space: &str, native_modes: bool) -> Result<u32, (String, String)> {
    if path.trim().is_empty() {
        return Err((
            E_WORKER_OP.to_string(),
            "memory.open: the path must name a brain file".to_string(),
        ));
    }
    if dim == 0 {
        return Err((
            E_WORKER_OP.to_string(),
            "memory.open: dimension must be > 0".to_string(),
        ));
    }
    use crate::rt::storage_backend::{existing_brain_file, is_existing_qtsq_store, BackendKind};
    let brain_path = std::path::Path::new(path);
    let existing = existing_brain_file(brain_path).map_err(|e| (e.code.to_string(), e.message))?;
    if existing == Some(BackendKind::Qtsq)
        || (existing.is_none() && is_existing_qtsq_store(brain_path))
    {
        if !cfg!(has_qtsq) {
            return Err((
                "E_CAPABILITY".to_string(),
                format!("existing QTSQ store at {path} requires a build with QTSQ"),
            ));
        }
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[sofuu/memory] legacy QTSQ store detected at {path}; opening via native QTSQ to avoid split-brain. Migrate with: sofuu brain migrate --from qtsq --to sqlite --in {path} --out <new.db>"
            );
        }
        return Err((
            "E_USE_NATIVE_QTSQ".to_string(),
            format!("existing QTSQ store at {path}; delegating to native QTSQ"),
        ));
    }
    if native_modes {
        return Err(("E_CAPABILITY".into(), "memory.open: the worker does not support readonly, verifyFull or plaintext modes".into()));
    }
    // Hold the registry lock across the idempotent lookup only. Spawn
    // outside the lock so a slow disk open cannot hold up handle teardown.
    {
        let mut slots = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((id, slot)) = slots.iter_mut().find(|(_, slot)| {
            slot.path == path && slot.dim == dim && slot.space == space
        }) {
            slot.last_used_ms = unix_ms();
            return Ok(*id);
        }
    }
    if REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).len() >= MAX_ACTIVE_STORES {
        evict_lru();
    }
    let program = worker_program().map_err(|e| (E_WORKER_SPAWN.to_string(), e))?;
    let shared = SharedBrainWorker::respawnable(&program, path, dim)
        .map_err(|e| (spawn_error_code(&e), format!("memory.open: {e}")))?;
    let key = register_with_coordinator(&shared);
    let id = NEXT_HANDLE.fetch_add(1, Ordering::SeqCst);
    let mut slots = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    slots.insert(
        id,
        Slot {
            shared,
            key,
            path: path.to_string(),
            dim,
            space: space.to_string(),
            last_used_ms: unix_ms(),
        },
    );
    Ok(id)
}

fn call(handle: u32, op: &str, payload: &Value) -> Result<Value, (String, String)> {
    let slot = {
        let mut slots = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        let slot = slots.get_mut(&handle).ok_or_else(|| {
            (
                E_WORKER_HANDLE.to_string(),
                format!("memory: no active worker handle {handle}"),
            )
        })?;
        slot.last_used_ms = unix_ms();
        Slot {
            shared: slot.shared.clone(),
            key: slot.key.clone(),
            path: slot.path.clone(),
            dim: slot.dim,
            space: slot.space.clone(),
            last_used_ms: slot.last_used_ms,
        }
    };
    with_lease(&slot, || dispatch(&slot.shared, op, payload))
}

fn close(handle: u32) {
    let slot = REGISTRY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&handle);
    if let Some(slot) = slot {
        teardown(slot);
    }
}

#[cfg(debug_assertions)]
fn info(handle: u32) -> Option<Value> {
    let slots = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let slot = slots.get(&handle)?;
    Some(json!({
        "handle": handle,
        "pid": slot.shared.pid(),
        "generation": slot.shared.generation(),
        "path": slot.path,
        "dim": slot.dim,
        "space": slot.space,
        "key": slot.key,
        "registered": !slot.key.is_empty(),
        "alive": slot.shared.is_alive(),
    }))
}

// ── QuickJS seam ─────────────────────────────────────────────────────────

unsafe fn arg_string(ctx: *mut JSContext, argv: *const JSValueConst, i: i32) -> Option<String> {
    if i < 0 {
        return None;
    }
    unsafe { js_to_string(ctx, *argv.add(i as usize)) }
}

unsafe fn arg_i32(ctx: *mut JSContext, argv: *const JSValueConst, i: i32) -> Option<i32> {
    let mut out = 0i32;
    // SAFETY: argv[i] is owned by the live engine and only read here.
    unsafe { qjs::JS_ToInt32(ctx, &mut out, *argv.add(i as usize)) };
    Some(out)
}

unsafe extern "C" fn js_open(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: i32,
    argv: *const JSValueConst,
) -> JSValue {
    let reply = if argc < 3 {
        error_json(
            E_WORKER_OP,
            "memory.open(path, dim, space): missing argument",
        )
    } else {
        // SAFETY: the engine owns argv for the duration of this call.
        let path = unsafe { arg_string(ctx, argv, 0) };
        let dim = unsafe { arg_i32(ctx, argv, 1) }.unwrap_or(0);
        let space = unsafe { arg_string(ctx, argv, 2) }.unwrap_or_default();
        let native_modes = argc >= 4 && unsafe { qjs::JS_ToBool(ctx, *argv.add(3)) } != 0;
        match path {
            Some(path) if dim > 0 => match open(&path, dim as usize, &space, native_modes) {
                Ok(handle) => ok_json(json!(handle)),
                Err((code, message)) => error_json(&code, message),
            },
            Some(_) => error_json(E_WORKER_OP, "memory.open: dim must be > 0"),
            None => error_json(E_WORKER_OP, "memory.open: path must be a string"),
        }
    };
    // SAFETY: pure value constructor into the live context.
    unsafe { js_new_string(ctx, &reply) }
}

unsafe extern "C" fn js_call(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: i32,
    argv: *const JSValueConst,
) -> JSValue {
    let reply = if argc < 3 {
        error_json(
            E_WORKER_OP,
            "brain call(handle, op, payload): missing argument",
        )
    } else {
        let handle = unsafe { arg_i32(ctx, argv, 0) }.unwrap_or(0) as u32;
        let op = unsafe { arg_string(ctx, argv, 1) }.unwrap_or_default();
        let raw = unsafe { arg_string(ctx, argv, 2) }.unwrap_or_else(|| "{}".to_string());
        let payload: Value = serde_json::from_str(&raw).unwrap_or_else(|_| json!({}));
        match call(handle, &op, &payload) {
            Ok(value) => ok_json(value),
            Err((code, message)) => error_json(&code, message),
        }
    };
    // SAFETY: pure value constructor into the live context.
    unsafe { js_new_string(ctx, &reply) }
}

unsafe extern "C" fn js_close(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: i32,
    argv: *const JSValueConst,
) -> JSValue {
    if argc >= 1 {
        let handle = unsafe { arg_i32(ctx, argv, 0) }.unwrap_or(0) as u32;
        close(handle);
    }
    // SAFETY: pure value constructor into the live context.
    unsafe { qjs::sofuu_js_new_bool(ctx, 1) }
}

#[cfg(debug_assertions)]
unsafe extern "C" fn js_info(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: i32,
    argv: *const JSValueConst,
) -> JSValue {
    let handle = if argc >= 1 {
        unsafe { arg_i32(ctx, argv, 0) }.unwrap_or(0) as u32
    } else {
        0
    };
    let reply = match info(handle) {
        Some(value) => ok_json(value),
        None => error_json(E_WORKER_HANDLE, format!("no active worker handle {handle}")),
    };
    unsafe { js_new_string(ctx, &reply) }
}

const SHIM_GZ: &[u8] = include_bytes!("brain_worker_shim.js.gz");

/// Install policy:
/// * `SOFUU_BRAIN_WORKER=0` — never install (native only).
/// * `SOFUU_BRAIN_WORKER=1` — force the worker even when `has_qtsq` linked
///   the native surface; the native object stays reachable as
///   `sofuu.nativeMemory` for the same process.
/// * unset — default to SQLite if the host can launch its worker. A host
///   with QTSQ linked can open an in-process brain without a CLI executable.
pub(crate) fn uses_worker() -> bool {
    match std::env::var("SOFUU_BRAIN_WORKER").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => match crate::rt::storage_backend::env_backend_pref() {
            Ok(Some(crate::rt::storage_backend::BackendKind::Qtsq)) => false,
            Ok(Some(crate::rt::storage_backend::BackendKind::Sqlite)) => true,
            _ => !cfg!(has_qtsq)
                || (cfg!(has_sqlite) && (CLI_WORKER_PROGRAM.load(Ordering::Relaxed)
                    || std::env::var_os("SOFUU_BRAIN_WORKER_BIN").is_some())),
        },
    }
}

/// Install the worker-backed namespace on first access.
///
/// # Safety
/// `ctx` must be the live engine context.
pub unsafe fn install(ctx: *mut JSContext) -> bool {
    #[cfg_attr(not(debug_assertions), allow(unused_mut))]
    let mut names: Vec<(&str, JSCFunction)> = vec![
        ("__sofuu_brain_open", js_open as JSCFunction),
        ("__sofuu_brain_call", js_call as JSCFunction),
        ("__sofuu_brain_close", js_close as JSCFunction),
    ];
    // `__workerInfo` is a debugging/probe surface, not part of the memory
    // contract; keep it out of the release globals table.
    #[cfg(debug_assertions)]
    names.push(("__sofuu_brain_info", js_info as JSCFunction));
    for (name, func) in names {
        // SAFETY: ctx is live; every function is `'static`.
        unsafe { register_global_fn(ctx, name, func) };
    }
    let Some(shim) = crate::shipped::inflate_gz(SHIM_GZ, "brain_worker_shim.js") else {
        eprintln!("[sofuu/brain-binding] shim failed to inflate; not installed");
        return false;
    };
    let mut source = String::with_capacity(shim.len() + 48);
    source.push_str("globalThis.__sofuu_brain_forced=");
    source.push_str(if cfg!(has_qtsq) { "true" } else { "false" });
    source.push_str(";\n");
    source.push_str(&shim);
    let Ok(source) = CString::new(source) else {
        eprintln!("[sofuu/brain-binding] shim contains NUL; not installed");
        return false;
    };
    let name = c"<brain-worker-shim>";
    // SAFETY: ctx is live; source and name outlive the call.
    let result = unsafe {
        qjs::JS_Eval(
            ctx,
            source.as_ptr(),
            source.as_bytes().len(),
            name.as_ptr(),
            qjs::JS_EVAL_TYPE_GLOBAL,
        )
    };
    let ok = !unsafe { qjs::is_exception(result) };
    if !ok {
        let exc = unsafe { qjs::JS_GetException(ctx) };
        let msg = unsafe { qjs::sofuu_js_to_cstring(ctx, exc) };
        if !msg.is_null() {
            let text = unsafe { std::ffi::CStr::from_ptr(msg) }.to_string_lossy();
            eprintln!("[sofuu/brain-binding] shim eval failed: {text}");
            unsafe { qjs::sofuu_js_free_cstring(ctx, msg) };
        }
        unsafe { qjs::sofuu_js_free_value(ctx, exc) };
    }
    unsafe { qjs::sofuu_js_free_value(ctx, result) };
    if ok {
        unsafe { crate::rt::memory::install_flat_api(ctx) };
    }
    ok
}

/// Test seam: open a handle exactly as the JS shim does. No QuickJS context
/// is required, so an integration test can drive the registry and the real
/// worker process without embedding the engine.
#[doc(hidden)]
#[cfg(debug_assertions)]
pub fn open_handle(path: &str, dim: usize, space: &str) -> Result<u32, String> {
    open(path, dim, space, false).map_err(|(_, message)| message)
}

/// Test seam: dispatch one operation with a JSON payload.
#[doc(hidden)]
#[cfg(debug_assertions)]
pub fn call_json(handle: u32, op: &str, payload: &str) -> Result<Value, String> {
    let payload: Value = serde_json::from_str(payload).map_err(|e| e.to_string())?;
    call(handle, op, &payload).map_err(|(_, message)| message)
}

/// Test seam: close one handle (flush + supervisor retire + process exit).
#[doc(hidden)]
#[cfg(debug_assertions)]
pub fn close_handle(handle: u32) {
    close(handle);
}

/// Test seam: inspect a handle (pid, generation, supervisor key, liveness).
#[doc(hidden)]
#[cfg(debug_assertions)]
pub fn handle_info(handle: u32) -> Option<Value> {
    info(handle)
}

/// Test seam: the active worker pid for a handle (0 when absent).
#[cfg(debug_assertions)]
pub fn worker_pid(handle: u32) -> u32 {
    REGISTRY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&handle)
        .map(|s| s.shared.pid())
        .unwrap_or(0)
}

/// Test seam: force a teardown of every handle (process-global).
#[cfg(debug_assertions)]
pub fn close_all() {
    let slots: Vec<Slot> = {
        let mut registry = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *registry).into_values().collect()
    };
    for slot in slots {
        teardown(slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_budget_refusal_keeps_its_own_code() {
        assert_eq!(
            spawn_error_code("E_MEM_BUDGET: Brain needs 1 B, 0 B spendable"),
            "E_MEM_BUDGET"
        );
        assert_eq!(spawn_error_code("spawn /x: no such file"), E_WORKER_SPAWN);
    }
}
