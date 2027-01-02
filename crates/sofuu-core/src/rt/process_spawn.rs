// rt/process_spawn.rs — sofuu.spawn / sofuu.exec (PLAN-RUST-MIGRATION M2).
//
// Port of the deleted `src/io/subprocess.c`, semantics verbatim. The C code
// embedded the uv handles inside the request structs; here each handle is a
// separate malloc'd block whose leading `data` field points back at the
// Box'd request. The close-callback fence is preserved: the LAST of the
// (pipes + process) close callbacks frees the request AND the handle
// storages, so neither the GC finalizer nor libuv can touch freed memory.
//
// C symbol replaced: `mod_subprocess_register` (engine.c calls it unchanged).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use sofuu_ffi::qjs::{self, JSCFunctionListEntry, JSContext, JSValue, JSValueConst};
use sofuu_ffi::uv::{
    self, UvBuf, UvHandle, UvPipe, UvProcess, UvProcessOptions, UvStdioContainer, UvStdioData,
    UvStream, UvTimer, UvWriteReq,
};

use crate::rt::event_loop::sofuu_loop_get;
use crate::rt::promise::{
    sofuu_flush_jobs, sofuu_promise_new, sofuu_promise_reject, sofuu_promise_reject_str,
    sofuu_promise_resolve, PromiseHandle,
};

// ── P1-10 (AUDIT-2026-09-07): the child-environment allowlist ────────
//
// Children (sofuu.spawn, sofuu.exec, MCP servers) no longer inherit the
// FULL parent environment. The host process carries provider keys in env
// (rt/ai.rs reads OPENAI_API_KEY et al), and a spawned child — a
// third-party MCP server above all — could exfiltrate them with one
// `console.log(process.env)`. Every uv_spawn site builds the child env
// through build_child_env: the parent environment filtered to a
// functional allowlist (paths, locale, terminal identity — no
// credentials), optionally extended by the JS caller's `env` option
// ({ NAME: "value" } sets/replaces, { NAME: null } removes).
const CHILD_ENV_UNIX: &[&str] = &[
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "SHELL", "USER", "LOGNAME", "LANG", "LANGUAGE",
    "LC_ALL", "LC_CTYPE", "LC_COLLATE", "LC_TIME", "LC_NUMERIC", "LC_MESSAGES", "TERM",
    "COLORTERM", "TZ", "PWD", "SSH_AUTH_SOCK", "DISPLAY", "WAYLAND_DISPLAY",
    "XDG_RUNTIME_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME",
];

const CHILD_ENV_WINDOWS: &[&str] = &[
    "PATH", "SystemRoot", "SystemDrive", "windir", "ComSpec", "PATHEXT", "TEMP", "TMP",
    "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "ProgramData",
    "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "CommonProgramFiles",
    "CommonProgramFiles(x86)", "USERNAME", "COMPUTERNAME", "OS", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
];

pub(crate) const CHILD_ENV_ERR: &CStr = c"env values must be strings or null";

/// The command lines `shell.allow` is judged against. Both call sites push the
/// program as argv[0], so the first entry is what the caller would have typed
/// (`/bin/sh -c 'echo hi'`). When that argv is a POSIX shell running
/// `-c <payload>`, the payload is offered too: it is the command that will
/// actually run, and without it `shell.allow: ["git *"]` would allow the bash
/// tool's `git status` and then deny the identical spawn because the native
/// argv spells it `/bin/sh -c git status`.
fn policy_command_lines(argv: &[CString]) -> Vec<String> {
    let joined = argv
        .iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect::<Vec<String>>()
        .join(" ");
    let mut out = vec![joined];
    if argv.len() >= 3 {
        let prog = argv[0].to_string_lossy();
        let base = prog.rsplit('/').next().unwrap_or(prog.as_ref());
        let flag = argv[1].to_string_lossy();
        if matches!(base, "sh" | "bash" | "zsh" | "dash" | "ksh" | "busybox")
            && flag.starts_with('-')
            && flag.contains('c')
        {
            out.push(argv[2].to_string_lossy().into_owned());
        }
    }
    out
}

fn child_env_name_eq(a: &str, b: &str) -> bool {
    if cfg!(windows) {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

fn child_env_del(entries: &mut Vec<CString>, name: &str) {
    entries.retain(|e| match e.to_string_lossy().split_once('=') {
        Some((n, _)) => !child_env_name_eq(n, name),
        None => true,
    });
}

fn child_env_set(entries: &mut Vec<CString>, name: &str, value: &str) -> Result<(), &'static CStr> {
    let assignment = CString::new(format!("{name}={value}")).map_err(|_| CHILD_ENV_ERR)?;
    child_env_del(entries, name);
    entries.push(assignment);
    Ok(())
}

/// Copy the actual JS string bytes so an embedded NUL can be rejected by the
/// environment parser instead of truncating the assignment at that byte.
unsafe fn env_string(ctx: *mut JSContext, value: JSValueConst) -> Result<String, &'static CStr> {
    let mut len = 0;
    // SAFETY: the caller supplies a live value of ctx and len is writable.
    let raw = unsafe { qjs::JS_ToCStringLen2(ctx, &mut len, value, 0) };
    if raw.is_null() {
        return Err(CHILD_ENV_ERR);
    }
    // SAFETY: QuickJS returned len initialized bytes in its owned allocation.
    let value = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), len) }).into_owned();
    // SAFETY: release the string in the context that allocated it.
    unsafe { qjs::sofuu_js_free_cstring(ctx, raw) };
    Ok(value)
}

/// Build the child environment for the three spawn sites. Returns the
/// "NAME=VALUE" C strings; the caller builds the NULL-terminated pointer
/// array and keeps the Vec alive across uv_spawn (libuv consumes env
/// synchronously — posix_spawn/execve run inside the call).
///
/// # Safety
/// `ctx` must be the live current-thread context for `opts`.
pub(crate) unsafe fn build_child_env(
    ctx: *mut JSContext,
    opts: JSValueConst,
) -> Result<Vec<CString>, &'static CStr> {
    let allow: &[&str] = if cfg!(windows) { CHILD_ENV_WINDOWS } else { CHILD_ENV_UNIX };
    let mut entries: Vec<CString> = Vec::new();

    for (name_os, val_os) in std::env::vars_os() {
        let name = name_os.to_string_lossy();
        if !allow.iter().any(|a| child_env_name_eq(a, &name)) {
            continue;
        }
        if let Ok(c) = CString::new(format!("{}={}", name, val_os.to_string_lossy())) {
            entries.push(c);
        }
    }

    // SAFETY: ctx and opts are the caller's live values. Every property
    // reference and the enumeration table are owned by guards.
    unsafe {
        if !qjs::is_object(opts) {
            return Ok(entries);
        }
        let ctx_ptr = qjs::CtxPtr::new(ctx);
        let env = qjs::Rooted::new(ctx_ptr, qjs::sofuu_js_get_property_str(ctx, opts, c"env".as_ptr()));
        if qjs::is_exception(env.as_value()) {
            return Err(CHILD_ENV_ERR);
        }
        if !qjs::is_object(env.as_value()) {
            return Ok(entries);
        }
        let names = qjs::PropertyNames::get(ctx_ptr, env.as_value(), qjs::JS_GPN_STRING_MASK | qjs::JS_GPN_ENUM_ONLY)
            .ok_or(CHILD_ENV_ERR)?;
        for atom in names.atoms() {
            let key = qjs::Rooted::new(ctx_ptr, qjs::JS_AtomToString(ctx, atom));
            if qjs::is_exception(key.as_value()) {
                return Err(CHILD_ENV_ERR);
            }
            let name = env_string(ctx, key.as_value())?;
            if name.is_empty() || name.contains(['=', '\0']) {
                return Err(CHILD_ENV_ERR);
            }
            let value = qjs::Rooted::new(ctx_ptr, qjs::sofuu_js_get_property(ctx, env.as_value(), atom));
            let value = value.as_value();
            if qjs::sofuu_js_is_string(value) != 0 {
                child_env_set(&mut entries, &name, &env_string(ctx, value)?)?;
            } else if qjs::is_null(value) {
                child_env_del(&mut entries, &name);
            } else if !qjs::is_undefined(value) {
                return Err(CHILD_ENV_ERR);
            }
        }
    }

    Ok(entries)
}

// ── sofuu.spawn — callback-based child process ───────────────────────

/// Replaces the C `subprocess_req_t` (which embedded `uv_process_t`, three
/// `uv_pipe_t`, options and stdio — here those are separate allocations
/// referenced by pointer; only handle->data and pipe->data point back).
struct SpawnReq {
    ctx: *mut JSContext,
    process: *mut UvProcess,
    stdin_pipe: *mut UvPipe,
    stdout_pipe: *mut UvPipe,
    stderr_pipe: *mut UvPipe,

    on_stdout: JSValue,
    on_stderr: JSValue,
    on_exit: JSValue,

    /* Dup'd ref to the JS Subprocess object: the close-callback fence frees
     * the request before the object is necessarily GC'd, so the fence must
     * be able to null the object's opaque (post-exit write()/kill() would
     * otherwise dereference freed memory). Released in spawn_free. */
    self_obj: JSValue,

    command: CString,
    args: Vec<CString>,
    args_ptr: Vec<*mut c_char>,
    cwd: Option<CString>,
    /* P1-10: the filtered child environment — the CStrings own the memory
     * the opts.env pointer array points into; both must outlive uv_spawn. */
    env: Vec<CString>,
    env_ptr: Vec<*mut c_char>,
    opts: UvProcessOptions,
    stdio: [UvStdioContainer; 3],

    /* Lifecycle: `done` is set in on_process_exit; `closing` counts the 4
     * handles (3 pipes + process) being closed — the LAST close callback
     * frees the request + handle storages. */
    done: c_int,
    closing: c_int,
    /// Supervisor slot for this child while the coordinator is installed.
    /// `None` for a one-shot CLI process with no coordinator.
    tracked_key: Option<String>,
    /// LC4: pid announced to the orphan guard (0 until spawn succeeds).
    child_pid: ChildPid,
}

/// Classify a spawn by its command line so the supervisor can budget it.
/// Only the two worker entry points and the emulator companion are special;
/// everything else is a generic caller-owned subprocess.
fn spawn_class(command: &CStr, args: &[CString]) -> crate::rt::budget_governor::WorkerClass {
    use crate::rt::budget_governor::WorkerClass;
    let file = command.to_string_lossy();
    let base = file.rsplit('/').next().unwrap_or(&file);
    if base.contains("sofuu-emu") {
        return WorkerClass::Emu;
    }
    let a1 = args.get(1).map(|a| a.to_string_lossy().to_string());
    let a2 = args.get(2).map(|a| a.to_string_lossy().to_string());
    if a1.as_deref() == Some("__worker") {
        return match a2.as_deref() {
            Some("agent") => WorkerClass::Agent,
            Some("ui") => WorkerClass::Ui,
            Some("brain") => WorkerClass::Brain,
            Some("mcp") => WorkerClass::Mcp,
            _ => WorkerClass::Subprocess,
        };
    }
    WorkerClass::Subprocess
}

/// # Safety
/// `req` must be a valid, uniquely owned `Box::into_raw(SpawnReq)` whose
/// four libuv handles have all completed their close callbacks (or were never
/// initialized).
unsafe fn spawn_free(req: *mut SpawnReq) {
    if (*req).child_pid > 0 {
        crate::rt::orphan_guard::untrack((*req).child_pid as u32);
        (*req).child_pid = 0;
    }
    // The JS object may still be referenced by user code — null its opaque
    // so a post-exit write()/kill() sees the NULL guard instead of this
    // freed request, then drop our keeping reference.
    if !qjs::is_undefined((*req).self_obj) {
        qjs::JS_SetOpaque((*req).self_obj, ptr::null_mut());
        qjs::sofuu_js_free_value((*req).ctx, (*req).self_obj);
        (*req).self_obj = qjs::sofuu_js_undefined();
    }
    // All 4 handles are closed by now — release their storages.
    // (On the uv_spawn failure path `process` was already freed directly and
    // nulled — free(NULL) is a no-op there.)
    libc::free((*req).process as *mut c_void);
    libc::free((*req).stdin_pipe as *mut c_void);
    libc::free((*req).stdout_pipe as *mut c_void);
    libc::free((*req).stderr_pipe as *mut c_void);
    drop(Box::from_raw(req)); /* drops command/args/cwd */
}

/// The last of the 4 handle close callbacks owns the req free.
///
/// # Safety
/// Invoked by libuv once per closed handle belonging to `SpawnReq`.
unsafe extern "C" fn spawn_close_cb(handle: *mut UvHandle) {
    crate::rt::event_loop::untrack_handle(handle);
    // SAFETY: `handle->data` (offset 0) stores the `SpawnReq` pointer set at init.
    let req = *(handle as *mut *mut SpawnReq);
    if req.is_null() {
        return;
    }
    if (*req).closing > 0 {
        (*req).closing -= 1;
        if (*req).closing == 0 {
            spawn_free(req);
        }
    }
}

/// # Safety
/// Invoked by libuv; `buf` must be a valid writable `UvBuf`.
unsafe extern "C" fn alloc_buffer(
    _handle: *mut UvHandle,
    suggested_size: usize,
    buf: *mut UvBuf,
) {
    // SAFETY: `buf` is libuv-provided storage for this allocation.
    (*buf).base = libc::malloc(suggested_size) as *mut c_char;
    /* On OOM libuv delivers nread > 0 with a NULL base — len must be 0 so
     * the read callbacks never build a slice from NULL. */
    (*buf).len = if (*buf).base.is_null() { 0 } else { suggested_size };
}

/// # Safety
/// Invoked by libuv for a `SpawnReq` stdout pipe with `buf` from `alloc_buffer`.
unsafe extern "C" fn on_stdout_read(
    pipe: *mut UvStream,
    nread: isize,
    buf: *const UvBuf,
) {
    // SAFETY: `pipe->data` (offset 0) was set to the live `SpawnReq` at init.
    let req = *(pipe as *mut *mut SpawnReq);
    if !req.is_null() && nread > 0 && !buf.is_null() && !(*buf).base.is_null() {
        if qjs::JS_IsFunction((*req).ctx, (*req).on_stdout) != 0 {
            let str_v = qjs::JS_NewStringLen((*req).ctx, (*buf).base, nread as usize);
            if qjs::is_exception(str_v) {
                /* P1-11: a failed build (OOM or a >2^30−1-char chunk; invalid
                 * UTF-8 does NOT take this path — QuickJS maps it to U+FFFD)
                 * leaves an exception-tagged value + a pending exception.
                 * Handing the tag to JS_Call is UB, and there is no channel
                 * to deliver the chunk while allocation is failing — clear
                 * the exception and drop it. */
                let exc = qjs::sofuu_js_get_exception((*req).ctx);
                qjs::sofuu_js_free_value((*req).ctx, exc);
            } else {
                let ret = qjs::JS_Call((*req).ctx, (*req).on_stdout, qjs::sofuu_js_undefined(), 1, &str_v);
                qjs::sofuu_js_free_value((*req).ctx, ret);
                sofuu_flush_jobs((*req).ctx);
            }
            qjs::sofuu_js_free_value((*req).ctx, str_v);
        }
    } else if nread < 0 {
        uv::uv_read_stop(pipe);
    }
    // SAFETY: `buf.base` was malloc'd by `alloc_buffer`.
    if !buf.is_null() && !(*buf).base.is_null() {
        libc::free((*buf).base as *mut c_void);
    }
}

/// # Safety
/// Invoked by libuv for a `SpawnReq` stderr pipe with `buf` from `alloc_buffer`.
unsafe extern "C" fn on_stderr_read(
    pipe: *mut UvStream,
    nread: isize,
    buf: *const UvBuf,
) {
    // SAFETY: `pipe->data` (offset 0) was set to the live `SpawnReq` at init.
    let req = *(pipe as *mut *mut SpawnReq);
    if !req.is_null() && nread > 0 && !buf.is_null() && !(*buf).base.is_null() {
        if qjs::JS_IsFunction((*req).ctx, (*req).on_stderr) != 0 {
            let str_v = qjs::JS_NewStringLen((*req).ctx, (*buf).base, nread as usize);
            if qjs::is_exception(str_v) {
                /* P1-11: same contract as on_stdout_read. */
                let exc = qjs::sofuu_js_get_exception((*req).ctx);
                qjs::sofuu_js_free_value((*req).ctx, exc);
            } else {
                let ret = qjs::JS_Call((*req).ctx, (*req).on_stderr, qjs::sofuu_js_undefined(), 1, &str_v);
                qjs::sofuu_js_free_value((*req).ctx, ret);
                sofuu_flush_jobs((*req).ctx);
            }
            qjs::sofuu_js_free_value((*req).ctx, str_v);
        }
    } else if nread < 0 {
        uv::uv_read_stop(pipe);
    }
    // SAFETY: `buf.base` was malloc'd by `alloc_buffer`.
    if !buf.is_null() && !(*buf).base.is_null() {
        libc::free((*buf).base as *mut c_void);
    }
}

/// # Safety
/// Invoked by libuv when a `SpawnReq` child exits; `process->data` points at `SpawnReq`.
unsafe extern "C" fn on_process_exit(
    process: *mut UvProcess,
    exit_status: i64,
    term_signal: c_int,
) {
    // SAFETY: process->data set at init.
    let req = *(process as *mut *mut SpawnReq);
    if req.is_null() || (*req).done != 0 {
        return;
    }
    (*req).done = 1;
    let pid = uv::uv_process_get_pid(process as *const uv::UvProcess);
    untrack_child_pid(pid as ChildPid);
    crate::rt::orphan_guard::untrack(pid as u32);
    (*req).child_pid = 0;
    if let Some(key) = (*req).tracked_key.take() {
        crate::rt::runtime_control::untrack_ephemeral(&key);
    }

    uv::uv_read_stop((*req).stdout_pipe as *mut UvStream);
    uv::uv_read_stop((*req).stderr_pipe as *mut UvStream);

    if qjs::JS_IsFunction((*req).ctx, (*req).on_exit) != 0 {
        /* proc-2: onExit receives (code, signal) — term_signal was parsed
         * but never delivered, so children killed by a signal reported
         * signal 0 forever. */
        let vals = [
            qjs::sofuu_js_new_int32((*req).ctx, exit_status as i32),
            qjs::sofuu_js_new_int32((*req).ctx, term_signal),
        ];
        let ret = qjs::JS_Call((*req).ctx, (*req).on_exit, qjs::sofuu_js_undefined(), 2, vals.as_ptr());
        qjs::sofuu_js_free_value((*req).ctx, vals[0]);
        qjs::sofuu_js_free_value((*req).ctx, vals[1]);
        qjs::sofuu_js_free_value((*req).ctx, ret);
        sofuu_flush_jobs((*req).ctx);
    }

    /* Callbacks done — the JS refs are released here (the finalizer may
     * have replaced them with undefined first, which frees as a no-op). */
    qjs::sofuu_js_free_value((*req).ctx, (*req).on_stdout);
    qjs::sofuu_js_free_value((*req).ctx, (*req).on_stderr);
    qjs::sofuu_js_free_value((*req).ctx, (*req).on_exit);
    (*req).on_stdout = qjs::sofuu_js_undefined();
    (*req).on_stderr = qjs::sofuu_js_undefined();
    (*req).on_exit = qjs::sofuu_js_undefined();

    /* Free the request only when ALL FOUR handles finished closing. */
    (*req).closing = 4;
    uv::uv_close((*req).stdin_pipe as *mut UvHandle, Some(spawn_close_cb));
    uv::uv_close((*req).stdout_pipe as *mut UvHandle, Some(spawn_close_cb));
    uv::uv_close((*req).stderr_pipe as *mut UvHandle, Some(spawn_close_cb));
    uv::uv_close(process as *mut UvHandle, Some(spawn_close_cb));
}

static SUBPROCESS_CLASS_ID: AtomicU32 = AtomicU32::new(0);

/// # Safety
/// Invoked by QuickJS GC for a `Subprocess` instance.
unsafe extern "C" fn js_subprocess_finalizer(_rt: *mut qjs::JSRuntime, val: JSValue) {
    let req = qjs::JS_GetOpaque(val, SUBPROCESS_CLASS_ID.load(Ordering::Relaxed));
    if req.is_null() {
        return;
    }
    let req = req as *mut SpawnReq;
    /* NEVER free req here — see the C comment: the close-callback fence in
     * on_process_exit owns the memory. Only detach the JS callback refs
     * (freeing the old values — on_process_exit frees the undefined
     * replacements as a no-op, so without this they would leak). */
    if (*req).done == 0 {
        qjs::sofuu_js_free_value((*req).ctx, (*req).on_stdout);
        qjs::sofuu_js_free_value((*req).ctx, (*req).on_stderr);
        qjs::sofuu_js_free_value((*req).ctx, (*req).on_exit);
        (*req).on_stdout = qjs::sofuu_js_undefined();
        (*req).on_stderr = qjs::sofuu_js_undefined();
        (*req).on_exit = qjs::sofuu_js_undefined();
    }
}

#[cfg(unix)]
type ChildPid = libc::pid_t;
#[cfg(not(unix))]
type ChildPid = c_int;

static LIVE_CHILD_PIDS: std::sync::Mutex<Vec<ChildPid>> = std::sync::Mutex::new(Vec::new());

pub fn track_child_pid(pid: ChildPid) {
    if pid > 1 {
        if let Ok(mut lock) = LIVE_CHILD_PIDS.lock() {
            if !lock.contains(&pid) {
                lock.push(pid);
            }
        }
    }
}

pub fn untrack_child_pid(pid: ChildPid) {
    if pid > 1 {
        if let Ok(mut lock) = LIVE_CHILD_PIDS.lock() {
            lock.retain(|&p| p != pid);
        }
    }
}

pub fn kill_all_live_children() {
    #[cfg(unix)]
    if let Ok(mut lock) = LIVE_CHILD_PIDS.lock() {
        for &pid in lock.iter() {
            if pid > 1 {
                // SAFETY: `pid > 1`, so `-pid` targets only the child's detached process group.
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        }
        lock.clear();
    }
}

/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_subprocess_kill(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let req = qjs::JS_GetOpaque(this_val, SUBPROCESS_CLASS_ID.load(Ordering::Relaxed));
    if req.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"process already exited".as_ptr());
    }
    let req = req as *mut SpawnReq;
    let mut sig: c_int = 15; /* SIGTERM */
    if argc > 0 && !argv.is_null() {
        let arg0 = *argv;
        if qjs::is_string(arg0) {
            let s_ptr = qjs::sofuu_js_to_cstring(ctx, arg0);
            if !s_ptr.is_null() {
                let s = CStr::from_ptr(s_ptr).to_string_lossy();
                match s.as_ref() {
                    "SIGKILL" | "KILL" | "9" => sig = 9,
                    "SIGTERM" | "TERM" | "15" => sig = 15,
                    "SIGINT" | "INT" | "2" => sig = 2,
                    "SIGHUP" | "HUP" | "1" => sig = 1,
                    "SIGQUIT" | "QUIT" | "3" => sig = 3,
                    _ => {}
                }
                qjs::sofuu_js_free_cstring(ctx, s_ptr);
            }
        } else if qjs::is_number(arg0) {
            let mut num: i32 = 0;
            if qjs::JS_ToInt32(ctx, &mut num, arg0) == 0 && num > 0 {
                sig = num as c_int;
            }
        }
    }
    let pid = uv::uv_process_get_pid((*req).process as *const uv::UvProcess);
    #[cfg(unix)]
    {
        if pid > 1 {
            libc::kill(-pid, sig);
            libc::kill(pid, sig);
        }
    }
    uv::uv_process_kill((*req).process, sig);
    qjs::sofuu_js_undefined()
}

/// Write payload — owned by the Box, recovered from `uv_write_t.data`
/// (libuv reserves req->data for user state and `uv__req_init` never
/// touches offset 0 on Unix; embedding a uv_write_t mirror inside the req
/// region corrupts it — uv_write_t is larger than the mirror and
/// `uv__req_init` stores `type` at offset 8, which the mirror reserved for
/// buf.base. Same M5 pattern as mcp.rs `write_str_dup`.)
struct WriteReq {
    data: *mut c_char,
}

struct WriteReqPool(Vec<*mut UvWriteReq>);

impl Drop for WriteReqPool {
    fn drop(&mut self) {
        for req in self.0.drain(..) {
            // SAFETY: every entry in the pool was allocated by `libc::malloc`
            // in `write_req_alloc` and has no pending libuv operation.
            unsafe { libc::free(req as *mut c_void) };
        }
    }
}

thread_local! {
    static WRITE_REQ_POOL: std::cell::RefCell<WriteReqPool> = const { std::cell::RefCell::new(WriteReqPool(Vec::new())) };
}
const WRITE_REQ_POOL_MAX: usize = 64;

/// # Safety
/// Allocates or reuses a zeroed `uv_write_t`-sized buffer from the thread-local pool.
unsafe fn write_req_alloc() -> *mut UvWriteReq {
    let req = WRITE_REQ_POOL.with(|p| p.borrow_mut().0.pop());
    match req {
        Some(r) => {
            // SAFETY: pooled pointers came from `malloc(sofuu_uv_write_size())` and are unused.
            std::ptr::write_bytes(r as *mut u8, 0, uv::sofuu_uv_write_size());
            r
        }
        None => libc::malloc(uv::sofuu_uv_write_size()) as *mut UvWriteReq,
    }
}

/// # Safety
/// `req` must be null or a `uv_write_t` buffer from `write_req_alloc` with no pending libuv work.
unsafe fn write_req_free(req: *mut UvWriteReq) {
    if req.is_null() {
        return;
    }
    let pooled = WRITE_REQ_POOL.with(|p| {
        let mut p = p.borrow_mut();
        if p.0.len() < WRITE_REQ_POOL_MAX {
            p.0.push(req);
            true
        } else {
            false
        }
    });
    if !pooled {
        libc::free(req as *mut c_void);
    }
}

/// # Safety
/// Invoked by libuv once a `uv_write` request completes.
unsafe extern "C" fn on_write_done(req: *mut UvWriteReq, _status: c_int) {
    // SAFETY: `req->data` (first field of `uv_req_t`) was set at write time.
    let wr = *(req as *mut *mut WriteReq);
    libc::free((*wr).data as *mut c_void);
    write_req_free(req);
    drop(Box::from_raw(wr));
}

/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_subprocess_write(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"write expects 1 arg".as_ptr());
    }
    let req = qjs::JS_GetOpaque(this_val, SUBPROCESS_CLASS_ID.load(Ordering::Relaxed));
    if req.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"process already exited".as_ptr());
    }
    let req = req as *mut SpawnReq;

    let mut len: usize = 0;
    let str_v = qjs::JS_ToCStringLen2(ctx, &mut len, *argv, 0);
    if str_v.is_null() {
        return qjs::sofuu_js_exception();
    }

    let data = libc::malloc(len) as *mut c_char;
    if data.is_null() {
        qjs::sofuu_js_free_cstring(ctx, str_v);
        return qjs::JS_ThrowTypeError(ctx, c"out of memory".as_ptr());
    }
    // SAFETY: copies len bytes from the JS string into the new buffer.
    std::ptr::copy_nonoverlapping(str_v as *const u8, data as *mut u8, len);
    qjs::sofuu_js_free_cstring(ctx, str_v);

    /* P0-1 (AUDIT-2026-09-07): the write req is a full-size uv_write_t with
     * the payload Box hung off req->data (offset 0 — uv__req_init never
     * touches it); the payload itself is a separate malloc freed in
     * on_write_done. */
    let wr = Box::into_raw(Box::new(WriteReq { data }));
    let wreq = write_req_alloc();
    if wreq.is_null() {
        libc::free(data as *mut c_void);
        drop(Box::from_raw(wr));
        return qjs::JS_ThrowTypeError(ctx, c"out of memory".as_ptr());
    }
    *(wreq as *mut *mut WriteReq) = wr;
    let b = UvBuf { base: data, len };

    let rc = uv::uv_write(
        wreq,
        (*req).stdin_pipe as *mut UvStream,
        &b,
        1,
        Some(on_write_done),
    );
    if rc < 0 {
        /* Synchronous failure: libuv will NOT call on_write_done — free the
         * req and its payload here or they leak. */
        libc::free(data as *mut c_void);
        write_req_free(wreq);
        drop(Box::from_raw(wr));
        return qjs::JS_ThrowTypeError(ctx, c"write failed: %s".as_ptr(), uv::uv_strerror(rc));
    }
    qjs::sofuu_js_undefined()
}

thread_local! {
    // JS_CFUNC_DEF(name, length, func): magic=0, u.func = { length, generic, func }.
    static SUBPROCESS_PROTO_FUNCS: [JSCFunctionListEntry; 2] = [
        JSCFunctionListEntry {
            name: c"kill".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE | qjs::JS_PROP_ENUMERABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc {
                length: 0,
                cproto: 0, /* JS_CFUNC_generic */
                _pad: [0; 6],
                cfunc: js_subprocess_kill,
            },
        },
        JSCFunctionListEntry {
            name: c"write".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE | qjs::JS_PROP_ENUMERABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc {
                length: 1,
                cproto: 0, /* JS_CFUNC_generic */
                _pad: [0; 6],
                cfunc: js_subprocess_write,
            },
        },
    ];
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_sofuu_spawn(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() || !qjs::is_object(*argv) {
        return qjs::JS_ThrowTypeError(ctx, c"spawn requires options object".as_ptr());
    }

    let opts = *argv;
    let cmd_val = qjs::sofuu_js_get_property_str(ctx, opts, c"command".as_ptr());
    if qjs::is_undefined(cmd_val) {
        return qjs::JS_ThrowTypeError(ctx, c"options.command is required".as_ptr());
    }

    let cmd_ptr = qjs::sofuu_js_to_cstring(ctx, cmd_val);
    if cmd_ptr.is_null() {
        qjs::sofuu_js_free_value(ctx, cmd_val);
        return qjs::JS_ThrowTypeError(ctx, c"command must be a string".as_ptr());
    }
    let command = CString::new(CStr::from_ptr(cmd_ptr).to_bytes()).unwrap_or_default();
    qjs::sofuu_js_free_cstring(ctx, cmd_ptr);
    qjs::sofuu_js_free_value(ctx, cmd_val);

    /* P1-10 (AUDIT-2026-09-07): build the filtered child env FIRST so a bad
     * `env` option rejects before any uv resource is allocated. */
    let child_env = match build_child_env(ctx, opts) {
        Ok(e) => e,
        Err(msg) => {
            return qjs::JS_ThrowTypeError(ctx, c"spawn: %s".as_ptr(), msg.as_ptr());
        }
    };

    // Allocate + size the request; failures below just drop it.
    let mut req = Box::new(SpawnReq {
        ctx,
        process: ptr::null_mut(),
        stdin_pipe: ptr::null_mut(),
        stdout_pipe: ptr::null_mut(),
        stderr_pipe: ptr::null_mut(),
        on_stdout: qjs::sofuu_js_undefined(),
        on_stderr: qjs::sofuu_js_undefined(),
        on_exit: qjs::sofuu_js_undefined(),
        self_obj: qjs::sofuu_js_undefined(),
        command,
        args: Vec::new(),
        args_ptr: Vec::new(),
        cwd: None,
        env: child_env,
        env_ptr: Vec::new(),
        opts: UvProcessOptions {
            exit_cb: Some(on_process_exit),
            file: ptr::null(),
            args: ptr::null_mut(),
            env: ptr::null_mut(),
            cwd: ptr::null(),
            flags: 0,
            stdio_count: 0,
            stdio: ptr::null_mut(),
            #[cfg(unix)]
            uid: 0,
            #[cfg(unix)]
            gid: 0,
        },
        stdio: [
            UvStdioContainer { flags: 0, data: UvStdioData { stream: ptr::null_mut() } },
            UvStdioContainer { flags: 0, data: UvStdioData { stream: ptr::null_mut() } },
            UvStdioContainer { flags: 0, data: UvStdioData { stream: ptr::null_mut() } },
        ],
        done: 0,
        closing: 0,
        tracked_key: None,
        child_pid: 0,
    });

    let mut args_val = qjs::sofuu_js_get_property_str(ctx, opts, c"args".as_ptr());
    if qjs::JS_IsArray(ctx, args_val) != 0 {
        let len_val = qjs::sofuu_js_get_property_str(ctx, args_val, c"length".as_ptr());
        let mut len: u32 = 0;
        qjs::sofuu_js_to_uint32(ctx, &mut len, len_val);
        qjs::sofuu_js_free_value(ctx, len_val);

        req.args.push(req.command.clone());
        for i in 0..len {
            let el = qjs::JS_GetPropertyUint32(ctx, args_val, i);
            let el_ptr = qjs::sofuu_js_to_cstring(ctx, el);
            if el_ptr.is_null() {
                /* Non-string arg — clean up and reject. */
                qjs::sofuu_js_free_value(ctx, el);
                qjs::sofuu_js_free_value(ctx, args_val);
                drop(req);
                return qjs::JS_ThrowTypeError(ctx, c"spawn args must be strings".as_ptr());
            }
            req.args.push(CString::new(CStr::from_ptr(el_ptr).to_bytes()).unwrap_or_default());
            qjs::sofuu_js_free_cstring(ctx, el_ptr);
            qjs::sofuu_js_free_value(ctx, el);
        }
    } else {
        req.args.push(req.command.clone());
    }
    qjs::sofuu_js_free_value(ctx, args_val);

    /* H-02(a) (AUDIT-2026-10-29): the shell policy governs EVERY way this
     * runtime can start a process, not just the bash tool. sofuu.spawn used
     * to ignore it entirely, so shell.enabled:false + SOFUU_NO_SHELL=1 still
     * ran /bin/sh while the bash tool in the same process refused. The gate
     * reads the policy from THIS runtime's global (policy_json) — never from
     * process-wide state — so a harness/child that installs its own policy
     * answers with its own document. Refuse before any libuv resource is
     * allocated: nothing is spawned and nothing leaks. */
    let cmdlines = policy_command_lines(&req.args);
    if let Some(code) = crate::rt::fault_inject::take("spawn") {
        drop(req);
        let msg = CString::new(format!("{code}: injected fault at spawn")).unwrap_or_default();
        let _ = qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), msg.as_ptr());
        let err = qjs::sofuu_js_get_exception(ctx);
        if qjs::is_object(err) {
            qjs::sofuu_js_set_property_str(ctx, err, c"outcome".as_ptr(), qjs::sofuu_js_new_string(ctx, c"denied".as_ptr()));
            qjs::sofuu_js_set_property_str(ctx, err, c"retryable".as_ptr(), qjs::sofuu_js_new_bool(ctx, 0));
            qjs::sofuu_js_set_property_str(ctx, err, c"degraded".as_ptr(), qjs::sofuu_js_new_bool(ctx, 0));
        }
        return qjs::JS_Throw(ctx, err);
    }
    if let Err(denied) = crate::rt::policy::gate_process_spawn(ctx, &cmdlines) {
        drop(req);
        /* typed refusal with .code / .rule (R7.3) */
        return crate::rt::policy::throw_denied(ctx, &denied);
    }

    /* U0: pre-spawn admission. A companion or worker that does not fit the
     * spendable budget is refused before any libuv resource is allocated. */
    let class = spawn_class(&req.command, &req.args);
    if let Err(e) = crate::rt::runtime_control::admit_spawn(class) {
        drop(req);
        let msg = CString::new(e).unwrap_or_default();
        return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), msg.as_ptr());
    }

    /* Validate and copy `cwd` BEFORE allocating or initializing any libuv
     * handles so a non-string `cwd` cannot leak initialized handles into the
     * event loop. */
    let cwd_val = qjs::sofuu_js_get_property_str(ctx, opts, c"cwd".as_ptr());
    if !qjs::is_undefined(cwd_val) {
        let cwd_ptr = qjs::sofuu_js_to_cstring(ctx, cwd_val);
        if cwd_ptr.is_null() {
            qjs::sofuu_js_free_value(ctx, cwd_val);
            drop(req);
            return qjs::JS_ThrowTypeError(ctx, c"cwd must be a string".as_ptr());
        }
        req.cwd = Some(CString::new(CStr::from_ptr(cwd_ptr).to_bytes()).unwrap_or_default());
        qjs::sofuu_js_free_cstring(ctx, cwd_ptr);
    }
    qjs::sofuu_js_free_value(ctx, cwd_val);
    req.opts.cwd = req.cwd.as_ref().map_or(ptr::null(), |c| c.as_ptr());

    /* Callbacks: read AFTER args/cwd (no libuv handles exist yet) */
    let _ = &mut args_val; // (args_val already freed — C frees it at the same point)
    req.on_stdout = qjs::sofuu_js_get_property_str(ctx, opts, c"onStdout".as_ptr());
    req.on_stderr = qjs::sofuu_js_get_property_str(ctx, opts, c"onStderr".as_ptr());
    req.on_exit = qjs::sofuu_js_get_property_str(ctx, opts, c"onExit".as_ptr());

    // ── uv side ─────────────────────────────────────────────────────
    let loop_ = sofuu_loop_get();
    // SAFETY: pipe/process storages malloc'd at their true size and checked for NULL.
    let stdin_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let stdout_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let stderr_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let process = libc::malloc(uv::sofuu_uv_process_size()) as *mut UvProcess;
    if stdin_pipe.is_null() || stdout_pipe.is_null() || stderr_pipe.is_null() || process.is_null() {
        libc::free(stdin_pipe as *mut c_void);
        libc::free(stdout_pipe as *mut c_void);
        libc::free(stderr_pipe as *mut c_void);
        libc::free(process as *mut c_void);
        qjs::sofuu_js_free_value(ctx, req.on_stdout);
        qjs::sofuu_js_free_value(ctx, req.on_stderr);
        qjs::sofuu_js_free_value(ctx, req.on_exit);
        drop(req);
        return qjs::JS_ThrowTypeError(ctx, c"spawn: out of memory".as_ptr());
    }
    req.stdin_pipe = stdin_pipe;
    req.stdout_pipe = stdout_pipe;
    req.stderr_pipe = stderr_pipe;
    req.process = process;

    uv::uv_pipe_init(loop_, stdin_pipe, 0);
    uv::uv_pipe_init(loop_, stdout_pipe, 0);
    uv::uv_pipe_init(loop_, stderr_pipe, 0);
    *(stdin_pipe as *mut *mut SpawnReq) = &mut *req;
    *(stdout_pipe as *mut *mut SpawnReq) = &mut *req;
    *(stderr_pipe as *mut *mut SpawnReq) = &mut *req;

    req.args_ptr = req.args.iter().map(|a| a.as_ptr() as *mut c_char).collect();
    /* execvpe/posix_spawn walk argv until NULL — without the terminator
     * they read past the Vec (EFAULT, heap-layout dependent). */
    req.args_ptr.push(ptr::null_mut());
    req.opts.file = req.command.as_ptr();
    req.opts.args = req.args_ptr.as_mut_ptr();
    /* P1-10: the filtered child env (never the full parent environment). */
    req.env_ptr = req.env.iter().map(|e| e.as_ptr() as *mut c_char).collect();
    req.env_ptr.push(ptr::null_mut());
    req.opts.env = req.env_ptr.as_mut_ptr();
    req.opts.flags = uv::UV_PROCESS_DETACHED;
    #[cfg(unix)]
    {
        req.opts.uid = 0;
        req.opts.gid = 0;
    }

    req.stdio[0] = UvStdioContainer {
        flags: uv::UV_CREATE_PIPE | uv::UV_READABLE_PIPE,
        data: UvStdioData { stream: stdin_pipe as *mut c_void },
    };
    req.stdio[1] = UvStdioContainer {
        flags: uv::UV_CREATE_PIPE | uv::UV_WRITABLE_PIPE,
        data: UvStdioData { stream: stdout_pipe as *mut c_void },
    };
    req.stdio[2] = UvStdioContainer {
        flags: uv::UV_CREATE_PIPE | uv::UV_WRITABLE_PIPE,
        data: UvStdioData { stream: stderr_pipe as *mut c_void },
    };
    req.opts.stdio_count = 3;
    req.opts.stdio = req.stdio.as_mut_ptr();

    let req_ptr = Box::into_raw(req);
    // (re-pointer the pipes now that the Box is stable)
    *(stdin_pipe as *mut *mut SpawnReq) = req_ptr;
    *(stdout_pipe as *mut *mut SpawnReq) = req_ptr;
    *(stderr_pipe as *mut *mut SpawnReq) = req_ptr;

    let r = uv::uv_spawn(loop_, process, &(*req_ptr).opts);
    if r != 0 {
        /* Cleanup on failure: release the JS callback refs and close all
         * four handles with the spawn_close_cb fence — the LAST close
         * frees the req Box AND all four handle storages. The process
         * handle MUST go through uv_close too: uv_spawn already queued it
         * in loop->handle_queue (the dequeue-on-error path is #if 0'd in
         * the vendored libuv), so freeing its storage directly would
         * leave a dangling entry that uv_walk visits later. */
        qjs::sofuu_js_free_value(ctx, (*req_ptr).on_stdout);
        qjs::sofuu_js_free_value(ctx, (*req_ptr).on_stderr);
        qjs::sofuu_js_free_value(ctx, (*req_ptr).on_exit);
        (*req_ptr).on_stdout = qjs::sofuu_js_undefined();
        (*req_ptr).on_stderr = qjs::sofuu_js_undefined();
        (*req_ptr).on_exit = qjs::sofuu_js_undefined();
        (*req_ptr).closing = 4;
        /* The process handle's data must point at the req BEFORE its close
         * callback runs (spawn_close_cb reads it) — the success path sets
         * it after uv_spawn, which we never reach here. */
        *(process as *mut *mut SpawnReq) = req_ptr;
        uv::uv_close(stdin_pipe as *mut UvHandle, Some(spawn_close_cb));
        uv::uv_close(stdout_pipe as *mut UvHandle, Some(spawn_close_cb));
        uv::uv_close(stderr_pipe as *mut UvHandle, Some(spawn_close_cb));
        uv::uv_close(process as *mut UvHandle, Some(spawn_close_cb));
        return qjs::JS_ThrowTypeError(ctx, c"spawn failed: %s".as_ptr(), uv::uv_strerror(r));
    }

    (*req_ptr).process = process;
    let pid = uv::uv_process_get_pid(process as *const uv::UvProcess);
    track_child_pid(pid as ChildPid);
    (*req_ptr).child_pid = pid;
    // LC4: DETACHED made the child a process-group leader; announce it so
    // the guard kills -pid if this process dies without cleanup.
    crate::rt::orphan_guard::track(pid as u32);
    /* U4: Windows has no `preexec`; a per-child Job Object is the only
     * kernel-enforced ceiling and the only way a dead coordinator takes its
     * worker tree with it. No-op on Unix. */
    let _ = crate::rt::win_job::contain(
        pid as u32,
        crate::rt::budget_governor::BudgetGovernor::rss_cap_bytes(
            class,
            crate::rt::budget_governor::BudgetGovernor::global().tier(),
        ),
    );
    /* U0: make the child visible to `runtime status`, aggregate sampling and
     * the RSS watchdog. A one-shot CLI has no coordinator, so this is a
     * no-op there. */
    (*req_ptr).tracked_key =
        crate::rt::runtime_control::track_ephemeral(class, class.as_str(), pid as u32);
    /* The process handle's data field must point back at the req too —
     * on_process_exit reads it (same as C's req->process.data = req). */
    *(process as *mut *mut SpawnReq) = req_ptr;
    /* F-2: all four handles are armed per-ctx — a multi-engine teardown
     * must close them. Their lifetime is fence-based (spawn_close_cb's
     * counter frees everything), so they track with a None close cb: the
     * shutdown just requests the close, parity with the last-engine walk. */
    // SAFETY: all four handles are initialized on the current engine's loop and
    // their close fence (`spawn_close_cb`) frees storage after all four close.
    unsafe {
        crate::rt::event_loop::track_handle(ctx, process as *mut UvHandle, None);
        crate::rt::event_loop::track_handle(ctx, stdin_pipe as *mut UvHandle, None);
        crate::rt::event_loop::track_handle(ctx, stdout_pipe as *mut UvHandle, None);
        crate::rt::event_loop::track_handle(ctx, stderr_pipe as *mut UvHandle, None);
    }
    let _ = uv::uv_read_start(stdout_pipe as *mut UvStream, Some(alloc_buffer), Some(on_stdout_read));
    let _ = uv::uv_read_start(stderr_pipe as *mut UvStream, Some(alloc_buffer), Some(on_stderr_read));

    let obj = qjs::JS_NewObjectClass(ctx, SUBPROCESS_CLASS_ID.load(Ordering::Relaxed) as c_int);
    qjs::JS_SetOpaque(obj, req_ptr as *mut c_void);
    /* Keep the object alive until the fence frees the request: spawn_free
     * needs a valid JSValue to null the opaque through. */
    (*req_ptr).self_obj = qjs::sofuu_js_dup_value(ctx, obj);
    /* JR-077 (AUDIT-2026-11-08): a handle with no pid gave the caller no way
     * to signal, poll or correlate the child — the audit saw spawn() resolve
     * to an object with none of the fields it documented. */
    qjs::sofuu_js_set_property_str(
        ctx,
        obj,
        c"pid".as_ptr(),
        qjs::sofuu_js_new_int32(ctx, pid as i32),
    );

    /* The argv/cwd buffers must stay valid until exit_cb — they live in
     * the Box, which the close-callback fence frees. */
    obj
}

// ── sofuu.exec(cmd[, args[, opts]]) → Promise<{code, stdout, stderr}> ──
// Captures stdout/stderr; resolves on exit. Rejects if the child cannot
// be spawned (no exit callback runs in that case).

struct ExecReq {
    ctx: *mut JSContext,
    promise: *mut PromiseHandle,
    process: *mut UvProcess,
    stdout_pipe: *mut UvPipe,
    stderr_pipe: *mut UvPipe,
    opts: UvProcessOptions,
    stdio: [UvStdioContainer; 3],
    argv: Vec<CString>,
    argv_ptr: Vec<*mut c_char>,
    command: CString,
    cwd: Option<CString>,
    /* P1-10: filtered child env; keeps the memory opts.env points into. */
    env: Vec<CString>,
    env_ptr: Vec<*mut c_char>,
    out_buf: Vec<u8>,
    err_buf: Vec<u8>,
    /* proc-1: exec() drops chunks past EXEC_CAP (memory safety) — these
     * flags make the loss visible as stdoutTruncated/stderrTruncated. */
    out_trunc: c_int,
    err_trunc: c_int,
    /* proc-3: exec(opts).timeout (ms) — a uv_timer that SIGTERMs the child
     * so the promise settles; NULL when no timeout was requested. */
    timer: *mut UvTimer,
    done: c_int,
    closing: c_int,
    /// LC4: pid announced to the orphan guard (0 until spawn succeeds).
    child_pid: ChildPid,
}

const EXEC_CAP: usize = 64 * 1024 * 1024; /* 64MB hard cap, like C */

fn exec_capture(buf: &mut Vec<u8>, trunc: &mut c_int, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    if buf.len().saturating_add(data.len()).saturating_add(1) > EXEC_CAP {
        /* proc-1: the drop is now recorded — exec_on_exit surfaces it as
         * stdoutTruncated/stderrTruncated instead of silently shortening
         * the captured output. */
        *trunc = 1;
        return;
    }
    buf.extend_from_slice(data);
}

/// # Safety
/// `req` must be a valid, uniquely owned `Box::into_raw(ExecReq)` whose
/// three libuv handles have all completed their close callbacks.
unsafe fn exec_free(req: *mut ExecReq) {
    if (*req).child_pid > 0 {
        crate::rt::orphan_guard::untrack((*req).child_pid as u32);
        (*req).child_pid = 0;
    }
    // Both pipes (and the process) — the fence frees the storages with the Box.
    libc::free((*req).process as *mut c_void);
    libc::free((*req).stdout_pipe as *mut c_void);
    libc::free((*req).stderr_pipe as *mut c_void);
    drop(Box::from_raw(req));
}

/// # Safety
/// Invoked by libuv once per closed handle belonging to `ExecReq`.
unsafe extern "C" fn exec_close_cb(handle: *mut UvHandle) {
    crate::rt::event_loop::untrack_handle(handle);
    // SAFETY: `handle->data` (offset 0) stores the `ExecReq` pointer set at init.
    let req = *(handle as *mut *mut ExecReq);
    if req.is_null() {
        return;
    }
    if (*req).closing > 0 {
        (*req).closing -= 1;
        if (*req).closing == 0 {
            exec_free(req);
        }
    }
}

/// # Safety
/// Invoked by libuv; `buf` must be a valid writable `UvBuf`.
unsafe extern "C" fn exec_alloc_buffer(
    _handle: *mut UvHandle,
    suggested_size: usize,
    buf: *mut UvBuf,
) {
    (*buf).base = libc::malloc(suggested_size) as *mut c_char;
    /* On OOM libuv delivers nread > 0 with a NULL base — len must be 0 so
     * the read callbacks never build a slice from NULL. */
    (*buf).len = if (*buf).base.is_null() { 0 } else { suggested_size };
}

/// # Safety
/// Invoked by libuv for an `ExecReq` stdout pipe with `buf` from `exec_alloc_buffer`.
unsafe extern "C" fn exec_on_stdout(pipe: *mut UvStream, nread: isize, buf: *const UvBuf) {
    // SAFETY: `pipe->data` (offset 0) stores the live `ExecReq` pointer.
    let req = *(pipe as *mut *mut ExecReq);
    if !req.is_null() && nread > 0 && !buf.is_null() && !(*buf).base.is_null() {
        let slice = std::slice::from_raw_parts((*buf).base as *const u8, nread as usize);
        exec_capture(&mut (*req).out_buf, &mut (*req).out_trunc, slice);
    } else if nread < 0 {
        uv::uv_read_stop(pipe);
    }
    if !buf.is_null() && !(*buf).base.is_null() {
        libc::free((*buf).base as *mut c_void);
    }
}

/// # Safety
/// Invoked by libuv for an `ExecReq` stderr pipe with `buf` from `exec_alloc_buffer`.
unsafe extern "C" fn exec_on_stderr(pipe: *mut UvStream, nread: isize, buf: *const UvBuf) {
    // SAFETY: `pipe->data` (offset 0) stores the live `ExecReq` pointer.
    let req = *(pipe as *mut *mut ExecReq);
    if !req.is_null() && nread > 0 && !buf.is_null() && !(*buf).base.is_null() {
        let slice = std::slice::from_raw_parts((*buf).base as *const u8, nread as usize);
        exec_capture(&mut (*req).err_buf, &mut (*req).err_trunc, slice);
    } else if nread < 0 {
        uv::uv_read_stop(pipe);
    }
    if !buf.is_null() && !(*buf).base.is_null() {
        libc::free((*buf).base as *mut c_void);
    }
}

/* proc-3: exec(opts).timeout — fired once when the child outlives the
 * deadline; SIGTERM gives the child a real chance to clean up, and
 * exec_on_exit then settles the promise with signal 15. */
/// # Safety
/// Invoked by libuv; `timer->data` stores the `ExecReq` pointer (cleared before free).
unsafe extern "C" fn exec_timer_cb(timer: *mut UvTimer) {
    let req = *(timer as *mut *mut ExecReq);
    if req.is_null() || (*req).done != 0 {
        uv::uv_timer_stop(timer);
        return;
    }
    #[cfg(unix)]
    {
        let pid = uv::uv_process_get_pid((*req).process as *const uv::UvProcess);
        if pid > 1 {
            libc::kill(-pid, libc::SIGTERM);
        }
    }
    uv::uv_process_kill((*req).process, libc::SIGTERM);
}

/* The timer handle has its own close callback — it only frees the handle
 * storage and never touches the closing counter (which tracks the two
 * pipes + the process). */
/// # Safety
/// Invoked by libuv once the malloc'd `UvTimer` handle has finished closing.
unsafe extern "C" fn exec_timer_close_cb(timer: *mut UvHandle) {
    crate::rt::event_loop::untrack_handle(timer);
    libc::free(timer as *mut c_void);
}

/// # Safety
/// Invoked by libuv when an `ExecReq` child exits; `process->data` points at `ExecReq`.
unsafe extern "C" fn exec_on_exit(
    process: *mut UvProcess,
    exit_status: i64,
    term_signal: c_int,
) {
    let req = *(process as *mut *mut ExecReq);
    if req.is_null() || (*req).done != 0 {
        return;
    }
    (*req).done = 1;
    crate::rt::orphan_guard::untrack((*req).child_pid as u32);
    (*req).child_pid = 0;

    uv::uv_read_stop((*req).stdout_pipe as *mut UvStream);
    uv::uv_read_stop((*req).stderr_pipe as *mut UvStream);

    let ctx = (*req).ctx;
    let result = qjs::sofuu_js_new_object(ctx);
    qjs::sofuu_js_set_property_str(
        ctx,
        result,
        c"code".as_ptr(),
        qjs::sofuu_js_new_int32(ctx, exit_status as i32),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        result,
        c"signal".as_ptr(),
        qjs::sofuu_js_new_int32(ctx, term_signal),
    );
    /* proc-1: report capture-cap drops instead of silently shortening. */
    qjs::sofuu_js_set_property_str(
        ctx,
        result,
        c"stdoutTruncated".as_ptr(),
        qjs::sofuu_js_new_bool(ctx, (*req).out_trunc),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        result,
        c"stderrTruncated".as_ptr(),
        qjs::sofuu_js_new_bool(ctx, (*req).err_trunc),
    );
    let out = if (*req).out_buf.is_empty() {
        qjs::sofuu_js_new_string(ctx, c"".as_ptr())
    } else {
        qjs::JS_NewStringLen(ctx, (*req).out_buf.as_ptr() as *const c_char, (*req).out_buf.len())
    };
    let err = if (*req).err_buf.is_empty() {
        qjs::sofuu_js_new_string(ctx, c"".as_ptr())
    } else {
        qjs::JS_NewStringLen(ctx, (*req).err_buf.as_ptr() as *const c_char, (*req).err_buf.len())
    };
    if qjs::is_exception(out) || qjs::is_exception(err) {
        /* P1-11: a failed string build (OOM, or output beyond the 2^30−1
         * char cap; invalid UTF-8 does NOT take this path — QuickJS maps it
         * to U+FFFD) leaves an exception-tagged value + a pending exception.
         * Passing the tag into JS_SetPropertyStr/promise resolution is UB —
         * clear the exception and reject the exec promise instead. */
        let exc = qjs::sofuu_js_get_exception(ctx);
        qjs::sofuu_js_free_value(ctx, exc);
        qjs::sofuu_js_free_value(ctx, out);
        qjs::sofuu_js_free_value(ctx, err);
        sofuu_promise_reject_str(
            (*req).promise,
            c"subprocess output could not be converted to a string (out of memory)".as_ptr(),
        );
    } else {
        qjs::sofuu_js_set_property_str(ctx, result, c"stdout".as_ptr(), out);
        qjs::sofuu_js_set_property_str(ctx, result, c"stderr".as_ptr(), err);
        sofuu_promise_resolve((*req).promise, result);
    }
    qjs::sofuu_js_free_value(ctx, result);

    /* proc-3: the timeout timer is no longer needed once the child exited
     * (the close cb frees only the handle — closing stays 3). */
    if !(*req).timer.is_null() {
        uv::uv_timer_stop((*req).timer);
        uv::uv_close((*req).timer as *mut UvHandle, Some(exec_timer_close_cb));
        (*req).timer = ptr::null_mut();
    }

    (*req).closing = 3;
    uv::uv_close((*req).stdout_pipe as *mut UvHandle, Some(exec_close_cb));
    uv::uv_close((*req).stderr_pipe as *mut UvHandle, Some(exec_close_cb));
    uv::uv_close(process as *mut UvHandle, Some(exec_close_cb));
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_sofuu_exec(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() || qjs::sofuu_js_is_string(*argv) == 0 {
        return qjs::JS_ThrowTypeError(ctx, c"exec expects a command string".as_ptr());
    }

    let cmd_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
    if cmd_ptr.is_null() {
        return qjs::sofuu_js_exception();
    }
    let command = CString::new(CStr::from_ptr(cmd_ptr).to_bytes()).unwrap_or_default();
    qjs::sofuu_js_free_cstring(ctx, cmd_ptr);

    /* P1-10: filtered child env; exec's opts (argv[2]) may carry `env`. */
    let child_env = if argc > 2 && {
        // SAFETY: argc > 2 checked — argv[2] is in range.
        qjs::is_object(*argv.add(2))
    } {
        // SAFETY: argv[2] in range and live for the call.
        match build_child_env(ctx, *argv.add(2)) {
            Ok(e) => e,
            Err(msg) => {
                return qjs::JS_ThrowTypeError(ctx, c"exec: %s".as_ptr(), msg.as_ptr());
            }
        }
    } else {
        // SAFETY: no opts object — still apply the allowlist.
        build_child_env(ctx, qjs::sofuu_js_undefined()).unwrap_or_default()
    };

    let mut req = Box::new(ExecReq {
        ctx,
        promise: ptr::null_mut(),
        process: ptr::null_mut(),
        stdout_pipe: ptr::null_mut(),
        stderr_pipe: ptr::null_mut(),
        opts: UvProcessOptions {
            exit_cb: Some(exec_on_exit),
            file: ptr::null(),
            args: ptr::null_mut(),
            env: ptr::null_mut(),
            cwd: ptr::null(),
            flags: 0,
            stdio_count: 0,
            stdio: ptr::null_mut(),
            #[cfg(unix)]
            uid: 0,
            #[cfg(unix)]
            gid: 0,
        },
        stdio: [
            UvStdioContainer { flags: 0, data: UvStdioData { stream: ptr::null_mut() } },
            UvStdioContainer { flags: 0, data: UvStdioData { stream: ptr::null_mut() } },
            UvStdioContainer { flags: 0, data: UvStdioData { stream: ptr::null_mut() } },
        ],
        argv: Vec::new(),
        argv_ptr: Vec::new(),
        command,
        cwd: None,
        env: child_env,
        env_ptr: Vec::new(),
        out_buf: Vec::new(),
        err_buf: Vec::new(),
        out_trunc: 0,
        err_trunc: 0,
        timer: ptr::null_mut(),
        done: 0,
        closing: 0,
        child_pid: 0,
    });

    req.argv.push(req.command.clone());

    /* argv: [command, args..., NULL] */
    if argc > 1 && qjs::JS_IsArray(ctx, *argv.add(1)) != 0 {
        let lv = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"length".as_ptr());
        let mut arg_count: u32 = 0;
        qjs::sofuu_js_to_uint32(ctx, &mut arg_count, lv);
        qjs::sofuu_js_free_value(ctx, lv);

        for i in 0..arg_count {
            let el = qjs::JS_GetPropertyUint32(ctx, *argv.add(1), i);
            if qjs::sofuu_js_is_string(el) == 0 {
                qjs::sofuu_js_free_value(ctx, el);
                drop(req);
                return qjs::JS_ThrowTypeError(ctx, c"exec args must be strings".as_ptr());
            }
            let s = qjs::sofuu_js_to_cstring(ctx, el);
            if s.is_null() {
                qjs::sofuu_js_free_value(ctx, el);
                drop(req);
                return qjs::sofuu_js_exception();
            }
            req.argv.push(CString::new(CStr::from_ptr(s).to_bytes()).unwrap_or_default());
            qjs::sofuu_js_free_cstring(ctx, s);
            qjs::sofuu_js_free_value(ctx, el);
        }
    }

    /* opts: { cwd, timeout (ms, proc-3) } */
    let mut timeout_ms: i64 = 0;
    if argc > 2 && qjs::is_object(*argv.add(2)) {
        let cwd_val = qjs::sofuu_js_get_property_str(ctx, *argv.add(2), c"cwd".as_ptr());
        if qjs::sofuu_js_is_string(cwd_val) != 0 {
            let cs = qjs::sofuu_js_to_cstring(ctx, cwd_val);
            if !cs.is_null() {
                req.cwd = Some(CString::new(CStr::from_ptr(cs).to_bytes()).unwrap_or_default());
                qjs::sofuu_js_free_cstring(ctx, cs);
            }
        }
        qjs::sofuu_js_free_value(ctx, cwd_val);

        let tmo_val = qjs::sofuu_js_get_property_str(ctx, *argv.add(2), c"timeout".as_ptr());
        if !qjs::is_undefined(tmo_val) && !qjs::is_null(tmo_val) {
            let mut t: i64 = 0;
            if qjs::JS_ToInt64(ctx, &mut t, tmo_val) == 0 && t > 0 {
                timeout_ms = t;
            }
        }
        qjs::sofuu_js_free_value(ctx, tmo_val);
    }

    /* H-02(a): sofuu.exec is the same process primitive and answers to the
     * same shell policy (a spawn-only gate would leave this door open). */
    let cmdlines = policy_command_lines(&req.argv);
    if let Err(denied) = crate::rt::policy::gate_process_spawn(ctx, &cmdlines) {
        drop(req);
        /* typed refusal with .code / .rule (R7.3) */
        return crate::rt::policy::throw_denied(ctx, &denied);
    }

    // ── uv side ─────────────────────────────────────────────────────
    let loop_ = sofuu_loop_get();
    let stdout_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let stderr_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let process = libc::malloc(uv::sofuu_uv_process_size()) as *mut UvProcess;
    if stdout_pipe.is_null() || stderr_pipe.is_null() || process.is_null() {
        libc::free(stdout_pipe as *mut c_void);
        libc::free(stderr_pipe as *mut c_void);
        libc::free(process as *mut c_void);
        drop(req);
        return qjs::JS_ThrowTypeError(ctx, c"exec: out of memory".as_ptr());
    }
    req.stdout_pipe = stdout_pipe;
    req.stderr_pipe = stderr_pipe;
    req.process = process;

    uv::uv_pipe_init(loop_, stdout_pipe, 0);
    uv::uv_pipe_init(loop_, stderr_pipe, 0);

    req.argv_ptr = req.argv.iter().map(|a| a.as_ptr() as *mut c_char).collect();
    /* Same NULL terminator requirement as sofuu.spawn (execvpe walks argv). */
    req.argv_ptr.push(ptr::null_mut());
    req.opts.file = req.command.as_ptr();
    req.opts.args = req.argv_ptr.as_mut_ptr();
    /* P1-10: the filtered child env (never the full parent environment). */
    req.env_ptr = req.env.iter().map(|e| e.as_ptr() as *mut c_char).collect();
    req.env_ptr.push(ptr::null_mut());
    req.opts.env = req.env_ptr.as_mut_ptr();
    req.opts.cwd = req.cwd.as_ref().map_or(ptr::null(), |c| c.as_ptr());
    // LC4: own process group so the orphan guard can reap the whole tree.
    #[cfg(unix)]
    {
        req.opts.flags = uv::UV_PROCESS_DETACHED;
    }
    req.opts.stdio_count = 3;
    req.opts.stdio = req.stdio.as_mut_ptr();
    /* stdio[0] (child stdin) is ignored → /dev/null; we only capture
     * stdout/stderr. */
    req.stdio[0] = UvStdioContainer { flags: uv::UV_IGNORE, data: UvStdioData { stream: ptr::null_mut() } };
    req.stdio[1] = UvStdioContainer {
        flags: uv::UV_CREATE_PIPE | uv::UV_WRITABLE_PIPE,
        data: UvStdioData { stream: stdout_pipe as *mut c_void },
    };
    req.stdio[2] = UvStdioContainer {
        flags: uv::UV_CREATE_PIPE | uv::UV_WRITABLE_PIPE,
        data: UvStdioData { stream: stderr_pipe as *mut c_void },
    };

    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);
    req.promise = out;

    let req_ptr = Box::into_raw(req);
    *(stdout_pipe as *mut *mut ExecReq) = req_ptr;
    *(stderr_pipe as *mut *mut ExecReq) = req_ptr;

    /* proc-3: arm the timeout timer AFTER into_raw — the callback reads
     * handle->data. Fires once; exec_on_exit stops+closes it. */
    if timeout_ms > 0 {
        let timer = libc::malloc(uv::sofuu_uv_timer_size()) as *mut UvTimer;
        if !timer.is_null() {
            uv::uv_timer_init(loop_, timer);
            *(timer as *mut *mut ExecReq) = req_ptr;
            (*req_ptr).timer = timer;
            uv::uv_timer_start(timer, Some(exec_timer_cb), timeout_ms as u64, 0);
        }
    }

    let r = uv::uv_spawn(loop_, process, &(*req_ptr).opts);
    if r != 0 {
        sofuu_promise_reject((*req_ptr).promise, qjs::sofuu_js_new_string(ctx, uv::uv_strerror(r)));
        /* All three handles go through uv_close (the process handle too —
         * uv_spawn queued it even though it failed; see js_sofuu_spawn). */
        (*req_ptr).closing = 3;
        /* exec_close_cb reads handle->data — set it for the process handle
         * (the success path does this after uv_spawn). */
        *(process as *mut *mut ExecReq) = req_ptr;
        /* proc-3: release the timeout timer too, or the Box would outlive
         * its last closer (leak) with the timer armed. */
        if !(*req_ptr).timer.is_null() {
            uv::uv_timer_stop((*req_ptr).timer);
            uv::uv_close(
                (*req_ptr).timer as *mut UvHandle,
                Some(exec_timer_close_cb),
            );
            (*req_ptr).timer = ptr::null_mut();
        }
        uv::uv_close(stdout_pipe as *mut UvHandle, Some(exec_close_cb));
        uv::uv_close(stderr_pipe as *mut UvHandle, Some(exec_close_cb));
        uv::uv_close(process as *mut UvHandle, Some(exec_close_cb));
        return promise;
    }

    (*req_ptr).process = process;
    let pid = uv::uv_process_get_pid(process as *const uv::UvProcess);
    (*req_ptr).child_pid = pid;
    crate::rt::orphan_guard::track(pid as u32);
    /* process handle data → req (exec_on_exit reads it). */
    *(process as *mut *mut ExecReq) = req_ptr;
    uv::uv_read_start(stdout_pipe as *mut UvStream, Some(exec_alloc_buffer), Some(exec_on_stdout));
    uv::uv_read_start(stderr_pipe as *mut UvStream, Some(exec_alloc_buffer), Some(exec_on_stderr));

    /* F-2: all four handles (3 fence-freed + the timeout timer) are armed
     * per-ctx — a multi-engine teardown must close them. The fence handles
     * track with None (parity with the last-engine walk); the timer's own
     * close cb frees its storage. */
    // SAFETY: all initialized handles live on the current engine's loop; fence
    // handles free via `exec_close_cb`, and the timer frees via `exec_timer_close_cb`.
    unsafe {
        crate::rt::event_loop::track_handle(ctx, process as *mut UvHandle, None);
        crate::rt::event_loop::track_handle(ctx, stdout_pipe as *mut UvHandle, None);
        crate::rt::event_loop::track_handle(ctx, stderr_pipe as *mut UvHandle, None);
        if !(*req_ptr).timer.is_null() {
            crate::rt::event_loop::track_handle(
                ctx,
                (*req_ptr).timer as *mut UvHandle,
                Some(exec_timer_close_cb),
            );
        }
    }

    promise
}

// ── Registration (C symbol replacement for mod_subprocess_register) ──

/// # Safety
/// `ctx` must be the live engine context (called once at boot).
#[no_mangle]
pub unsafe extern "C" fn mod_subprocess_register(ctx: *mut JSContext) {
    let mut class_id: qjs::JSClassID = 0;
    qjs::JS_NewClassID(&mut class_id);
    SUBPROCESS_CLASS_ID.store(class_id, Ordering::Relaxed);

    let class_def = qjs::JSClassDef {
        class_name: c"Subprocess".as_ptr(),
        finalizer: Some(js_subprocess_finalizer),
        gc_mark: ptr::null_mut(),
        call: ptr::null_mut(),
        exotic: ptr::null_mut(),
    };
    qjs::JS_NewClass(qjs::JS_GetRuntime(ctx), class_id, &class_def);

    let proto = qjs::sofuu_js_new_object(ctx);
    SUBPROCESS_PROTO_FUNCS.with(|f| qjs::JS_SetPropertyFunctionList(ctx, proto, f.as_ptr(), 2));
    qjs::JS_SetClassProto(ctx, class_id, proto);

    let global = qjs::sofuu_js_get_global_object(ctx);
    let mut sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());
    if qjs::is_undefined(sofuu_obj) {
        sofuu_obj = qjs::sofuu_js_new_object(ctx);
    }

    qjs::sofuu_js_set_property_str(
        ctx,
        sofuu_obj,
        c"spawn".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_sofuu_spawn, c"spawn".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        sofuu_obj,
        c"exec".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_sofuu_exec, c"exec".as_ptr(), 3),
    );
    qjs::sofuu_js_set_property_str(ctx, global, c"sofuu".as_ptr(), sofuu_obj);
    qjs::sofuu_js_free_value(ctx, global);
}

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ffi::qjs::{self, CtxPtr};

    /// Audit P0-2 regression: a failed uv_spawn must throw a TypeError and
    /// tear down cleanly — the old code freed the process storage directly
    /// AND again in spawn_free via the pipe-close fence (double free).
    /// Also covers P0-6: after a normal exit, write()/kill() on the kept
    /// JS object must throw "process already exited" instead of touching
    /// the freed request.
    #[test]
    fn spawn_failure_and_post_exit_use_are_clean() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers the Subprocess class + sofuu.spawn/exec.
        unsafe { mod_subprocess_register(ctx) };

        let script = c"var phase1 = 'no-throw', exited = false, after = 'none'; \
try { sofuu.spawn({ command: 'sofuu_no_such_binary_zzz', args: [] }); } \
catch (e) { phase1 = (e && e.message) ? e.message : String(e); } \
var proc = sofuu.spawn({ command: '/bin/sleep', args: ['0.05'], \
onExit: function () { exited = true; } });";
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<spawn-audit>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "spawn setup must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: the failed spawn's pipes close (fence → spawn_free — this
        // is where the old code double-freed), then sleep exits.
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::global_object(ctp) };
        let phase1 = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"phase1".as_ptr()) };
        let phase1_s = unsafe { qjs::sofuu_js_to_cstring(ctx, phase1) };
        let msg = if phase1_s.is_null() {
            String::new()
        } else {
            // SAFETY: phase1_s is a live CString from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(phase1_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, phase1_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, phase1) };
        assert!(
            msg.starts_with("spawn failed"),
            "failed spawn must throw a TypeError naming the failure, got: {msg}"
        );

        let exited = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"exited".as_ptr()) };
        assert!(unsafe { qjs::JS_ToBool(ctx, exited) } == 1, "onExit must have fired");
        unsafe { qjs::sofuu_js_free_value(ctx, exited) };

        // Post-exit write(): the fence already freed the request and nulled
        // the opaque — this must be a clean TypeError, not a UAF.
        let post = c"try { proc.write('x'); after = 'no-throw'; } \
catch (e) { after = (e && e.message) ? e.message : 'caught'; }";
        let r2 = unsafe {
            qjs::JS_Eval(
                ctx,
                post.as_ptr(),
                post.to_bytes().len(),
                c"<spawn-audit-2>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        assert!(!unsafe { qjs::is_exception(r2) });
        unsafe { qjs::sofuu_js_free_value(ctx, r2) };
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let after = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"after".as_ptr()) };
        let after_s = unsafe { qjs::sofuu_js_to_cstring(ctx, after) };
        let after_msg = if after_s.is_null() {
            String::new()
        } else {
            // SAFETY: after_s is a live CString from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(after_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, after_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, after) };
        assert_eq!(after_msg, "process already exited", "post-exit write must throw cleanly");

        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        // SAFETY: teardown AFTER the loop is closed (M0/M1 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
    }

    /// Audit P0-1 regression: Subprocess.write() must deliver the payload
    /// through a full-size uv_write_t whose payload Box hangs off req->data.
    /// The old code embedded a uv_write_t mirror inside the req allocation —
    /// uv__req_init's `type` store landed on buf.base, libuv wrote the
    /// payload through the resulting wild pointer and on_write_done freed
    /// the clobbered value (crash/heap corruption on essentially every
    /// write). head -n 2 echoes exactly two lines back, proving both queued
    /// writes arrived intact; with the old layout this test crashes or
    /// aborts in malloc before reaching the assertions.
    #[test]
    fn subprocess_write_delivers_payload() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers the Subprocess class + sofuu.spawn/exec.
        unsafe { mod_subprocess_register(ctx) };

        let script = c"var chunks = '', exited = false, code = -1; \
var p = sofuu.spawn({ command: '/usr/bin/head', args: ['-n', '2'], \
onStdout: function (s) { chunks += s; }, \
onExit: function (c) { exited = true; code = c; } }); \
p.write('hello-p0-1\\n'); \
p.write('second-line\\n');";
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<spawn-p0-1>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "spawn+write must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: both writes flush, head echoes two lines and exits, the
        // close fence tears the request down (frees payload + req + Box).
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::global_object(ctp) };
        let chunks_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"chunks".as_ptr()) };
        let chunks_s = unsafe { qjs::sofuu_js_to_cstring(ctx, chunks_v) };
        let got = if chunks_s.is_null() {
            String::new()
        } else {
            // SAFETY: chunks_s is a live CString from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(chunks_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, chunks_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, chunks_v) };
        assert_eq!(
            got, "hello-p0-1\nsecond-line\n",
            "both writes must reach the child byte-intact"
        );

        let exited_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"exited".as_ptr()) };
        assert!(unsafe { qjs::JS_ToBool(ctx, exited_v) } == 1, "onExit must have fired");
        unsafe { qjs::sofuu_js_free_value(ctx, exited_v) };

        let code_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"code".as_ptr()) };
        let mut code: i32 = -1;
        // SAFETY: ctx live; code_v is a JS number (head exit status).
        unsafe { qjs::JS_ToInt32(ctx, &mut code, code_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, code_v) };
        assert_eq!(code, 0, "head must exit cleanly after consuming both lines");

        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        // SAFETY: teardown AFTER the loop is closed (M0/M1 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
    }

    /// Audit P1-10 regression: children receive the FILTERED child env —
    /// never the full parent environment. A secret planted in the parent
    /// env must NOT reach the child, an allowlisted var (PATH) must, and an
    /// explicit `env` override must.
    #[test]
    #[cfg(unix)]
    fn spawn_env_is_filtered() {
        // SAFETY: no other test reads this name; the process env write is
        // the same pattern the chat.rs config tests already use.
        std::env::set_var("SOFUU_P1_10_SECRET", "hunter2-secret-value");
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers the Subprocess class + sofuu.spawn/exec.
        unsafe { mod_subprocess_register(ctx) };

        let script = c"var envOut = '', exited = false, code = -1; \
sofuu.spawn({ command: '/usr/bin/env', args: [], \
env: { SOFUU_P1_10_PASSTHROUGH: 'yes' }, \
onStdout: function (s) { envOut += s; }, \
onExit: function (c) { exited = true; code = c; } });";
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<spawn-p1-10>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "spawn with env option must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: env prints, child exits, close fence tears the req down.
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::global_object(ctp) };
        let out_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"envOut".as_ptr()) };
        let out_s = unsafe { qjs::sofuu_js_to_cstring(ctx, out_v) };
        let got = if out_s.is_null() {
            String::new()
        } else {
            // SAFETY: out_s is a live CString from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(out_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, out_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, out_v) };

        let exited_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"exited".as_ptr()) };
        assert!(unsafe { qjs::JS_ToBool(ctx, exited_v) } == 1, "onExit must have fired");
        unsafe { qjs::sofuu_js_free_value(ctx, exited_v) };

        let code_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"code".as_ptr()) };
        let mut code: i32 = -1;
        // SAFETY: ctx live; code_v is a JS number (env exit status).
        unsafe { qjs::JS_ToInt32(ctx, &mut code, code_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, code_v) };
        assert_eq!(code, 0, "env must exit cleanly");

        assert!(
            got.contains("SOFUU_P1_10_PASSTHROUGH=yes"),
            "the explicit env override must reach the child; got: {got}"
        );
        assert!(got.contains("PATH="), "allowlisted PATH must reach the child");
        assert!(
            !got.contains("SOFUU_P1_10_SECRET"),
            "a non-allowlisted parent var must NOT reach the child"
        );
        assert!(
            !got.contains("hunter2-secret-value"),
            "the planted secret value must NOT reach the child"
        );

        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        // SAFETY: teardown AFTER the loop is closed (M0/M1 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
    }

    /// Audit P1-11 regression: in exec_on_exit a failed JS_NewStringLen
    /// over the captured output returns an exception-tagged JSValue that
    /// used to flow straight into JS_SetPropertyStr/promise resolution —
    /// UB. Deterministic trigger: the child's output is buffered in a
    /// Rust Vec (libc heap, invisible to the JS limit); capping the JS
    /// heap (8 MB) AFTER issuing the exec makes the 32 MB stdout string
    /// build OOM while the tiny handlers still run. (The audit's original
    /// trigger claim — binary/invalid-UTF-8 output — is wrong: QuickJS
    /// maps invalid bytes to U+FFFD; only OOM and the 2^30−1 char cap
    /// throw.) With the fix the exec promise rejects cleanly and the
    /// runtime stays usable; the positive control proves a small exec
    /// under the same limit still resolves.
    #[test]
    fn exec_rejects_when_output_string_build_ooms() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers the Subprocess class + sofuu.spawn/exec.
        unsafe { mod_subprocess_register(ctx) };

        let tmp = std::env::temp_dir().join(format!("sofuu_p111x_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let big = tmp.join("big.txt");
        let small = tmp.join("small.txt");
        std::fs::write(&big, vec![b'a'; 32 * 1024 * 1024]).unwrap();
        std::fs::write(&small, b"ok").unwrap();

        let script = CString::new(format!(
            "var rejected = 'no-reject', resolved = false, posVal = '', posErr = ''; \
sofuu.exec('/bin/cat', ['{}/big.txt']).then(function (r) {{ resolved = true; }}, \
function (e) {{ rejected = (e && e.message) ? e.message : String(e); }}); \
sofuu.exec('/bin/cat', ['{}/small.txt']).then(function (r) {{ posVal = r.stdout; }}, \
function (e) {{ posErr = (e && e.message) ? e.message : String(e); }});",
            tmp.to_string_lossy(),
            tmp.to_string_lossy(),
        ))
        .unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<spawn-p111>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "exec setup must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // P1-11 fault injection: cap the JS heap between issuing the execs
        // and draining them. exec buffers the child's bytes in a Rust Vec
        // (libc heap), so the capture itself succeeds; only the final
        // 32 MB string build in exec_on_exit fails. libc/libuv buffers are
        // not JS allocations and are unaffected by the limit.
        // SAFETY: rt is live on this thread.
        unsafe { qjs::JS_SetMemoryLimit(rt, 8 * 1024 * 1024) };

        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::global_object(ctp) };
        let rejected = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"rejected".as_ptr()) };
        let rejected_s = unsafe { qjs::sofuu_js_to_cstring(ctx, rejected) };
        let rejected_msg = if rejected_s.is_null() {
            String::new()
        } else {
            // SAFETY: rejected_s is a live CString from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(rejected_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, rejected_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, rejected) };

        let resolved_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"resolved".as_ptr()) };
        let resolved_b = unsafe { qjs::JS_ToBool(ctx, resolved_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, resolved_v) };

        let pos_val = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"posVal".as_ptr()) };
        let pos_s = unsafe { qjs::sofuu_js_to_cstring(ctx, pos_val) };
        let pos_val_s = if pos_s.is_null() {
            String::new()
        } else {
            // SAFETY: pos_s is a live CString from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(pos_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, pos_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, pos_val) };
        let pos_err = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"posErr".as_ptr()) };
        let pos_err_s = unsafe { qjs::sofuu_js_to_cstring(ctx, pos_err) };
        let pos_err_msg = if pos_err_s.is_null() {
            String::new()
        } else {
            // SAFETY: pos_err_s is a live CString from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(pos_err_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, pos_err_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, pos_err) };

        assert!(
            rejected_msg.contains("out of memory"),
            "OOM string build must reject with the out-of-memory error, got: {rejected_msg}"
        );
        assert!(resolved_b == 0, "the failed exec must NOT resolve");
        assert_eq!(pos_val_s, "ok", "small exec under the same limit must still resolve");
        assert_eq!(pos_err_msg, "", "positive control must not reject: {pos_err_msg}");

        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        // SAFETY: teardown AFTER the loop is closed (M0/M1 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Audit proc-1 regression: exec() dropped every chunk past the 64MB
    /// capture cap SILENTLY — the caller saw a short stdout with no hint
    /// that anything was lost. The cap stays (memory safety), but the
    /// result must now carry stdoutTruncated/stderrTruncated. 70MB of
    /// zeroes through the pipe flips the flag while staying under the
    /// 2^30-1 character string cap; the positive control (small output)
    /// must report stdoutTruncated === false.
    #[test]
    fn exec_flags_truncated_capture() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers the Subprocess class + sofuu.spawn/exec.
        unsafe { mod_subprocess_register(ctx) };

        let script = c"var res = null, err = ''; \
sofuu.exec('/usr/bin/head', ['-c', '70000000', '/dev/zero']).then(function (r) { res = r; }, \
function (e) { err = (e && e.message) ? e.message : String(e); }); \
var pres = null; \
sofuu.exec('/bin/echo', ['small-pos']).then(function (r) { pres = r; });";
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<spawn-proc-1>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "exec setup must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: head streams 70MB, both children exit, promises settle.
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::global_object(ctp) };
        let err_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"err".as_ptr()) };
        let err_s = unsafe { qjs::sofuu_js_to_cstring(ctx, err_v) };
        let err = if err_s.is_null() {
            String::new()
        } else {
            // SAFETY: err_s is a live C string from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(err_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, err_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, err_v) };
        assert_eq!(err, "", "the big-output exec must resolve, not reject");

        let res_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"res".as_ptr()) };
        let trunc_v = unsafe { qjs::sofuu_js_get_property_str(ctx, res_v, c"stdoutTruncated".as_ptr()) };
        let trunc_b = unsafe { qjs::JS_ToBool(ctx, trunc_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, trunc_v) };
        let code_v = unsafe { qjs::sofuu_js_get_property_str(ctx, res_v, c"code".as_ptr()) };
        let mut code: i32 = -1;
        // SAFETY: ctx live; code_v is a JS number (head exit status).
        unsafe { qjs::JS_ToInt32(ctx, &mut code, code_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, code_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, res_v) };
        assert_eq!(code, 0, "head must exit cleanly after streaming 70MB");
        assert!(
            trunc_b == 1,
            "70MB through a 64MB capture cap must set stdoutTruncated"
        );

        let pres_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"pres".as_ptr()) };
        let ptrunc_v = unsafe { qjs::sofuu_js_get_property_str(ctx, pres_v, c"stdoutTruncated".as_ptr()) };
        let ptrunc_b = unsafe { qjs::JS_ToBool(ctx, ptrunc_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, ptrunc_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, pres_v) };
        assert!(
            ptrunc_b == 0,
            "small output must report stdoutTruncated === false (positive control)"
        );

        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        // SAFETY: teardown AFTER the loop is closed (M0/M1 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
    }

    /// Audit proc-2 regression: the Subprocess exit event dropped
    /// term_signal — on_exit was invoked with (exit_status) only, so a
    /// SIGTERM/SIGKILL death was indistinguishable from a clean exit 0.
    /// The callback now receives (exit_status, term_signal); one-argument
    /// call sites keep working (additive contract).
    #[test]
    #[cfg(unix)]
    fn subprocess_on_exit_reports_signal() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers the Subprocess class + sofuu.spawn/exec.
        unsafe { mod_subprocess_register(ctx) };

        let script = c"var code = -1, sig = -1, exited = false; \
var p = sofuu.spawn({ command: '/bin/sh', args: ['-c', 'kill -TERM $$'], \
onExit: function (c, s) { exited = true; code = c; sig = s; } });";
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<spawn-proc-2>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "spawn must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: sh TERMs itself, the close fence tears the req down.
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::global_object(ctp) };
        let exited_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"exited".as_ptr()) };
        assert!(unsafe { qjs::JS_ToBool(ctx, exited_v) } == 1, "onExit must have fired");
        unsafe { qjs::sofuu_js_free_value(ctx, exited_v) };

        let sig_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"sig".as_ptr()) };
        let mut sig: i32 = -1;
        // SAFETY: ctx live; sig_v is a JS number (or undefined pre-fix → 0).
        unsafe { qjs::JS_ToInt32(ctx, &mut sig, sig_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, sig_v) };
        assert_eq!(sig, 15, "a SIGTERM death must reach on_exit as term_signal=15");

        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        // SAFETY: teardown AFTER the loop is closed (M0/M1 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
    }

    /// Audit proc-3 regression: exec() had no timeout — a child that never
    /// exited held the promise (and the event loop) forever. opts.timeout
    /// (ms) now arms a uv_timer that SIGTERMs the child so the promise
    /// settles with signal=15; the loop must drain right after.
    #[test]
    #[cfg(unix)]
    fn exec_timeout_kills_child() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers the Subprocess class + sofuu.spawn/exec.
        unsafe { mod_subprocess_register(ctx) };

        let script = c"var res = null, err = ''; \
sofuu.exec('/bin/sleep', ['30'], { timeout: 150 }).then(function (r) { res = r; }, \
function (e) { err = (e && e.message) ? e.message : String(e); });";
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<spawn-proc-3>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "exec with timeout must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: the timer fires at 150ms, SIGTERM kills sleep, the exec
        // promise settles and the loop drains (pre-fix: blocked 30s here,
        // then resolved with signal=0 → the assertion below fails).
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::global_object(ctp) };
        let err_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"err".as_ptr()) };
        let err_s = unsafe { qjs::sofuu_js_to_cstring(ctx, err_v) };
        let err = if err_s.is_null() {
            String::new()
        } else {
            // SAFETY: err_s is a live C string from QuickJS.
            unsafe { std::ffi::CStr::from_ptr(err_s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, err_s) };
        unsafe { qjs::sofuu_js_free_value(ctx, err_v) };
        assert_eq!(err, "", "the timed-out exec must still resolve");

        let res_v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"res".as_ptr()) };
        let sig_v = unsafe { qjs::sofuu_js_get_property_str(ctx, res_v, c"signal".as_ptr()) };
        let mut sig: i32 = -1;
        // SAFETY: ctx live; sig_v is a JS number (SIGTERM from the timer).
        unsafe { qjs::JS_ToInt32(ctx, &mut sig, sig_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, sig_v) };
        unsafe { qjs::sofuu_js_free_value(ctx, res_v) };
        assert_eq!(sig, 15, "the timeout must kill the child with SIGTERM");
        // The loop drained well under a second of wall clock — but the
        // real proof is that it drained at all (assertions ran).

        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        // SAFETY: teardown AFTER the loop is closed (M0/M1 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
    }
}

