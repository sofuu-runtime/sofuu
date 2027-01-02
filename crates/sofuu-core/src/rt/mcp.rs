// rt/mcp.rs — Sofuu MCP (Model Context Protocol) module (PLAN-RUST-MIGRATION M6).
//
// Port of the deleted `src/mcp/mcp.c` (1,245 lines), semantics verbatim:
//   sofuu.mcp.connect(command) → Promise<MCPClient> (spawns a child, JSON-RPC
//   over stdin/stdout pipes; initialize handshake)
//   client.call/listTools/listResources/disconnect
//   sofuu.mcp.serve(opts) → MCPServer (stdio transport) with
//   server.tool(name, opts, handler) + server.start()
//
// THE M6 MANDATE: the client RESPONSE routing uses the Rust
// `mcp::jsonrpc::parse` (safe serde) — the retired C `json_get_field`
// string scan is GONE. The old C-scan path was kept only because the first
// Rust attempt crashed (refcount/GC inside the uv read callback); here the
// discipline is: every JSValue created in a read-callback path is freed
// within the same function, promises are the M1 Rust handles, and no jobs
// are flushed from inside a libuv callback except at the exact points the C
// code flushed (mcp_process_line's tail + initialize completion).
//
// C symbols replaced: `mod_mcp_register` (engine.c calls it unchanged).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicI32, Ordering};
use std::sync::{Mutex, Once};

use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};
use sofuu_ffi::uv::{self, UvHandle, UvPipe, UvProcess, UvStream, UvTimer, UvWriteReq};

use crate::mcp::jsonrpc::Inbound;
use crate::rt::event_loop::sofuu_loop_get;
use crate::rt::promise::{
    sofuu_flush_jobs, sofuu_promise_new, sofuu_promise_reject, sofuu_promise_resolve,
    PromiseHandle,
};

const MAX_PENDING: usize = 64;
/* P2-7: how much of the child's stderr the early-exit error quotes. */
const MCP_STDERR_CAP: usize = 1024;

/* MC-019 (AUDIT-2026-11-08): the line buffer used to be a fixed 64 KiB array,
 * so a response bigger than one read chunk was truncated and the call died on
 * a timeout. It now starts at this size and doubles; a single JSON-RPC line
 * may grow to MCP_MAX_LINE, well past the 5 MiB payload the plan requires. */
const MCP_READ_BUF: usize = 65536;

/// Hard ceiling for ONE newline-delimited JSON-RPC message. A peer that sends
/// 32 MiB with no newline is refused with E_MCP_PAYLOAD_TOO_LARGE instead of
/// hanging the call until its deadline.
const MCP_MAX_LINE: usize = 32 * 1024 * 1024;

/// CA4: line-buffer storage for MCP stdio. Once a buffer is >= 16 KiB it is
/// backed by the shared `MmapBufferPool` instead of the system heap, so a
/// multi-megabyte tool response returns its pages to the pool/OS as soon as
/// the idle shrink runs. Small buffers keep a Vec to avoid mmap churn.
pub enum LineBuf {
    Heap(Vec<u8>),
    Pooled(sofuu_alloc::PageBuf),
}

impl LineBuf {
    pub fn zeroed(len: usize) -> Self {
        if len >= sofuu_alloc::LARGE_THRESHOLD {
            if let Ok(mut buf) = sofuu_alloc::pool::MmapBufferPool::global().get(len) {
                buf.as_mut_slice().fill(0);
                return Self::Pooled(buf);
            }
        }
        Self::Heap(vec![0u8; len])
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Heap(v) => v.len(),
            Self::Pooled(b) => b.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        match self {
            Self::Heap(v) => v.capacity(),
            Self::Pooled(b) => b.capacity(),
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap(v) => v,
            Self::Pooled(b) => b,
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Heap(v) => v,
            Self::Pooled(b) => b,
        }
    }

    pub fn grow_zeroed(&mut self, new_len: usize) {
        let cur = self.len();
        if new_len <= self.capacity() {
            match self {
                Self::Heap(v) => v.resize(new_len, 0),
                Self::Pooled(b) => {
                    b.set_len(new_len);
                    b.as_mut_slice()[cur..new_len].fill(0);
                }
            }
            return;
        }
        let mut next = Self::zeroed(new_len);
        next.as_mut_slice()[..cur].copy_from_slice(self.as_slice());
        *self = next;
    }

}

impl std::ops::Deref for LineBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for LineBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

/// Ensure the line buffer can hold existing + extra bytes, growing it (never
/// shrinking) up to MCP_MAX_LINE. Returns false when the line would cross the
/// ceiling; the caller then refuses the payload.
fn reserve_line_buf(buf: &mut LineBuf, read_len: usize, extra: usize) -> bool {
    let need = read_len.saturating_add(extra).saturating_add(1);
    if need > MCP_MAX_LINE {
        return false;
    }
    if need <= buf.len() {
        return true;
    }
    let mut cap = buf.len().max(MCP_READ_BUF);
    while cap < need {
        cap = cap.saturating_mul(2);
    }
    buf.grow_zeroed(cap.min(MCP_MAX_LINE));
    true
}

/// PLAN-ADAPTIVE-COORDINATOR §3.1: deterministic idle shrink floor.
/// When all pending lines have been consumed (read_len == 0) and the buffer
/// grew past 16 KiB for a heavy payload burst, shrink it back to 16 KiB so
/// transient megabytes are released to the OS immediately. A partial line is
/// never shrunk.
const MCP_IDLE_BUF: usize = 16 * 1024;

fn maybe_shrink_line_buf(buf: &mut LineBuf, read_len: usize) {
    if read_len == 0 && buf.len() > MCP_IDLE_BUF {
        // The buffer is empty here, so swap the oversized pool page for a
        // fresh 16 KiB one instead of copying/reusing the large mapping.
        *buf = LineBuf::zeroed(MCP_IDLE_BUF);
    }
}
const MAX_TOOLS: usize = 64;

#[cfg(unix)]
type ChildPid = libc::pid_t;
#[cfg(not(unix))]
type ChildPid = c_int;

static ACTIVE_MCP_CHILDREN: Mutex<Vec<ChildPid>> = Mutex::new(Vec::new());
static MCP_ATEXIT_INIT: Once = Once::new();

/// Terminate ONE MCP child process — never a process group, never pid 0.
///
/// MC-017 (AUDIT-2026-11-08): disconnect() called uv_process_kill(handle,
/// SIGTERM), which is kill(pid, SIGTERM). Once the child had already exited,
/// the pid could read back as 0, and kill(0, SIGTERM) signals the CALLER'S own
/// process group — the shell running sofuu. The pid is now checked, and the
/// signal always goes to that one positive pid (never 0, never negative).
///
/// Returns true when a signal was delivered.
///
/// # Safety
/// process is a live libuv process handle, or null.
unsafe fn terminate_mcp_child(process: *mut UvProcess) -> bool {
    if process.is_null() {
        return false;
    }
    let pid = uv::uv_process_get_pid(process);
    if pid <= 1 {
        return false;
    }
    #[cfg(unix)]
    {
        unsafe { libc::kill(pid, libc::SIGTERM) == 0 }
    }
    #[cfg(not(unix))]
    {
        unsafe { uv::uv_process_kill(process, libc::SIGTERM) == 0 }
    }
}

/// Zombie defense: terminate all active MCP child processes when parent exits.
pub extern "C" fn mcp_reap_active_children() {
    if let Ok(mut lock) = ACTIVE_MCP_CHILDREN.lock() {
        for &pid in lock.iter() {
            if pid > 1 {
                unsafe {
                    #[cfg(unix)]
                    libc::kill(pid, libc::SIGTERM);
                }
            }
        }
        lock.clear();
    }
}

/* ── R-30: the client's OWN error codes ──────────────────────────────
 * A server's JSON-RPC codes (-32700…-32603 and its own -32000..-32099
 * band) now pass through the rejected `Error.code` unchanged. The five
 * constants below are produced by THIS client for failures that never got
 * a JSON-RPC answer, so a caller can branch on "the server said no" vs
 * "the transport broke". They live in JSON-RPC's implementation-defined
 * server-error band, are documented in the MCP client error map
 * (REMEDIATION §7.1 / R-mcp.md), and are never written to the wire. */
/// Child exited, stdout closed, or a write failed: the pipe is gone.
const MCP_ERR_TRANSPORT_LOST: i32 = -32000;
/// `client.call(..., {timeoutMs})` (or `mcp.callTimeoutMs`) expired.
const MCP_ERR_TIMEOUT: i32 = -32001;
/// `mcp.connect()` could not spawn the command (ENOENT, EACCES, …).
const MCP_ERR_CONNECT_FAILED: i32 = -32002;
/// The requested transport does not exist in the native client (a URL
/// argument, where only the JS layer owns Streamable HTTP).
const MCP_ERR_TRANSPORT_UNAVAILABLE: i32 = -32003;
/// A single JSON-RPC line crossed MCP_MAX_LINE (MC-019).
const MCP_ERR_PAYLOAD_TOO_LARGE: i32 = -32005;
/// The host policy refused the server command (R7.6/shell.*, or the
/// operator's SOFUU_NO_SHELL switch). The command was never spawned, so
/// this is a refusal, not an uncertain completion.
const MCP_ERR_POLICY_DENIED: i32 = -32006;

/// g_next_id (C static).
static NEXT_ID: AtomicI32 = AtomicI32::new(1);

fn next_id() -> i32 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

// ── pending call tracking ───────────────────────────────────────────

#[derive(Clone, Copy)]
struct PendingCall {
    id: i32,
    promise: *mut PromiseHandle,
    ctx: *mut JSContext,
    /* Active calls always carry a deadline. Empty slots carry None. */
    deadline: Option<std::time::Instant>,
    timeout_ms: u64,
}

// ── MCP Client ──────────────────────────────────────────────────────

static MCP_CLIENT_CLASS_ID: AtomicU32 = AtomicU32::new(0);

struct McpClient {
    process: *mut UvProcess,
    stdin_pipe: *mut UvPipe,
    stdout_pipe: *mut UvPipe,
    stderr_pipe: *mut UvPipe,

    ctx: *mut JSContext,
    self_val: JSValue, /* the JS MCPClient object */

    /* MC-019: grows with the line (see reserve_line_buf) instead of a fixed
     * 64 KiB array that truncated any larger response. */
    read_buf: LineBuf,
    read_len: usize,

    /* P2-7 (AUDIT-2026-10-31): the child's stderr, captured (first
     * MCP_STDERR_CAP bytes) so a server that dies on startup can SAY why.
     * Before this the child's stderr was UV_IGNORE'd — discarded — and every
     * mistake in the launch shape surfaced as the bare "MCP server exited
     * before initialize", which is indistinguishable from a real protocol
     * failure. */
    stderr_buf: [u8; MCP_STDERR_CAP],
    stderr_len: usize,

    pending: [PendingCall; MAX_PENDING],
    pending_count: usize,

    /* M1d: one unref'd repeating timer per client scans pending deadlines.
     * Started only while a timed call is outstanding, so a connected MCP
     * server never holds the loop open. Counted in the close fence. */
    timeout_timer: *mut UvTimer,
    timer_armed: c_int,
    stop_deadline: Option<std::time::Instant>,

    initialized: c_int,   /* whether initialize handshake done */
    initialize_id: i32,   /* req id of the initialize call */
    connect_promise: *mut PromiseHandle,

    /* AGP-035: the client capabilities we advertised at initialize. A server
     * that sends sampling/elicitation anyway gets -32601 instead of reaching
     * a handler that was never promised. */
    caps_sampling: c_int,
    caps_elicitation: c_int,
    caps_roots: c_int,
    /* Whether the host installed a JS roots handler. Without one the native
     * policy sandbox answers, so a roots request still gets a real reply. */
    caps_roots_forward: c_int,

    /* M1 (2026-10-23): the protocol version the SERVER negotiated, stored
     * from its initialize result so a host can inspect it. Fixed-size —
     * protocol versions are short dates ("2025-06-18"). */
    protocol_version: [u8; 32],
    protocol_version_len: usize,

    /* Lifecycle: `done` is set in mcp_on_exit; `closing` counts the 4
     * handles (stdin/stdout/stderr pipes + process) being closed — the LAST
     * close callback frees the client + the handle storages. */
    done: c_int,
    closing: c_int,
    /// LC1: supervisor ephemeral slot for this child while registered.
    tracked_key: Option<String>,
}

/// P0-2 regression witness: counts completed client frees (test builds only).
/// The disconnect bug's failure mode is heap-garbage-dependent (wild deref OR
/// a stalled fence that leaks silently), so the JS surface cannot observe it
/// — the fence completion is asserted through this counter instead.
#[cfg(test)]
static TEST_MCP_CLIENT_FREES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// P1-7 witness: the server Box must be freed exactly once per server — and
/// NEVER while a tool promise is still pending. The old closure held the
/// server as a raw int64 pointer, so the finalizer could run (Box freed)
/// while the settle callback still read the stale pointer = UAF.
#[cfg(test)]
static TEST_MCP_SERVER_FREES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

unsafe fn mcp_client_free(client: *mut McpClient) {
    #[cfg(test)]
    TEST_MCP_CLIENT_FREES.fetch_add(1, Ordering::Relaxed);
    if let Some(key) = (*client).tracked_key.take() {
        crate::rt::runtime_control::untrack_ephemeral(&key);
    }
    if !(*client).process.is_null() {
        let pid = uv::uv_process_get_pid((*client).process);
        if pid > 0 {
            crate::rt::orphan_guard::untrack(pid as u32);
        }
    }
    libc::free((*client).process as *mut c_void);
    libc::free((*client).stdin_pipe as *mut c_void);
    libc::free((*client).stdout_pipe as *mut c_void);
    libc::free((*client).stderr_pipe as *mut c_void);
    libc::free((*client).timeout_timer as *mut c_void);
    drop(Box::from_raw(client));
}

/// P0-2 (AUDIT-2026-09-07): every handle closed through this callback must
/// carry the client pointer in handle->data — mcp_on_exit closes all four
/// (stdin/stdout/stderr pipes + process), and stdin/stderr never had ->data
/// written before, so the callback read stale malloc garbage and dereferenced
/// it. The connect path now stamps all four.
unsafe extern "C" fn mcp_client_close_cb(handle: *mut UvHandle) {
    crate::rt::event_loop::untrack_handle(handle);
    // SAFETY: all four client handles get ->data = client at connect.
    let client = *(handle as *mut *mut McpClient);
    if client.is_null() {
        return;
    }
    if (*client).closing > 0 {
        (*client).closing -= 1;
        if (*client).closing == 0 {
            mcp_client_free(client);
        }
    }
}

unsafe extern "C" fn mcp_client_finalizer(_rt: *mut qjs::JSRuntime, _val: JSValue) {
    /* NEVER free the client here: while the child runs, the uv handles and
     * their callbacks still point at it; once it exited, the close-callback
     * fence already freed it. */
}

// ── write plumbing (M5 pattern: payload Box in req->data) ───────────

struct WriteReq {
    data: *mut c_char,
    /// CA4/M2.6: large MCP write frames (>=16 KiB) are backed by the shared
    /// mmap PageBuf pool so a multi-MB tool response returns pages immediately
    /// when the write completes instead of sitting in libc's heap bins.
    pooled: Option<sofuu_alloc::PageBuf>,
}

unsafe extern "C" fn on_mcp_write_done(req: *mut UvWriteReq, _status: c_int) {
    // SAFETY: req->data set at send.
    let wr = *(req as *mut *mut WriteReq);
    if (*wr).pooled.is_none() {
        libc::free((*wr).data as *mut c_void);
    }
    libc::free(req as *mut c_void);
    drop(Box::from_raw(wr));
}

/// Returns libuv's rc: 0 when the write was queued, <0 on a synchronous
/// failure (EBADF/EPIPE — libuv will NOT call on_write_done in that case,
/// so the caller owns any promise that was waiting on this write; P1-9).
unsafe fn write_str_dup(stream: *mut UvStream, msg: &[u8]) -> c_int {
    let mut pooled = None;
    let mut copy: *mut c_char = std::ptr::null_mut();
    if msg.len() >= sofuu_alloc::LARGE_THRESHOLD {
        if let Ok(mut pb) = sofuu_alloc::pool::MmapBufferPool::global().get(msg.len()) {
            pb.as_mut_slice().copy_from_slice(msg);
            copy = pb.as_mut_ptr() as *mut c_char;
            pooled = Some(pb);
        }
    }
    if copy.is_null() {
        copy = libc::malloc(msg.len().max(1)) as *mut c_char;
        if copy.is_null() {
            return -libc::ENOMEM;
        }
        std::ptr::copy_nonoverlapping(msg.as_ptr(), copy as *mut u8, msg.len());
    }
    let wr = Box::into_raw(Box::new(WriteReq { data: copy, pooled }));
    let req = libc::malloc(uv::sofuu_uv_write_size()) as *mut UvWriteReq;
    if req.is_null() {
        if let Some(pb) = (*wr).pooled.take() {
            drop(pb);
        } else {
            libc::free(copy as *mut c_void);
        }
        drop(Box::from_raw(wr));
        return -libc::ENOMEM;
    }
    *(req as *mut *mut WriteReq) = wr;
    let buf = uv::UvBuf {
        base: copy,
        len: msg.len(),
    };
    let rc = uv::uv_write(req, stream, &buf, 1, Some(on_mcp_write_done));
    if rc < 0 {
        /* Synchronous failure (EPIPE/EBADF after child death): libuv will
         * NOT call on_write_done — free here or the req + payload leak. */
        if (*wr).pooled.is_none() {
            libc::free(copy as *mut c_void);
        }
        libc::free(req as *mut c_void);
        drop(Box::from_raw(wr));
    }
    rc
}

/// Frees a bare pipe storage once libuv is fully done with it. uv_close is
/// asynchronous — libuv's closing-handles pass still reads the handle (and
/// its close_cb slot) on later loop iterations, so the storage must not be
/// freed directly after uv_close.
unsafe extern "C" fn free_pipe_cb(handle: *mut UvHandle) {
    crate::rt::event_loop::untrack_handle(handle);
    libc::free(handle as *mut c_void);
}

/// Returns the uv_write rc: 0 = queued, <0 = synchronous failure (libuv will
/// NOT call on_write_done). A caller with a promise riding on the write MUST
/// settle it when rc < 0 — P1-9: a swallowed failure left pending call()
/// promises pending forever and the MAX_PENDING slot never reclaimed.
unsafe fn mcp_client_send(client: *mut McpClient, msg: &[u8]) -> c_int {
    write_str_dup((*client).stdin_pipe as *mut UvStream, msg)
}

// ── client response routing (pure Rust parse — M6 mandate) ──────────

unsafe fn mcp_process_line(client: *mut McpClient, line: &[u8]) {
    let Ok(input) = std::str::from_utf8(line) else {
        return;
    };
    match crate::mcp::jsonrpc::parse(input) {
        Inbound::Response { id, result, error } => {
            if id as i32 != (*client).initialize_id {
                for (point, code) in [
                    ("mcp.timeout", MCP_ERR_TIMEOUT),
                    ("mcp.drop_post_send", MCP_ERR_TRANSPORT_LOST),
                    ("mcp.malformed", -32700),
                    ("mcp.oversize", MCP_ERR_PAYLOAD_TOO_LARGE),
                ] {
                    if let Some(fault) = crate::rt::fault_inject::take_boundary(point) {
                        mcp_reject_peer(client, code, &fault.message);
                        return;
                    }
                }
            }
            /* R-30: `RpcError` carries code+message only, so the server's
             * `error.data` is read from the raw line here — it is part of
             * the typed error the caller sees. */
            let error_data = if error.is_some() {
                serde_json::from_str::<serde_json::Value>(input.trim())
                    .ok()
                    .and_then(|v| v.get("error").and_then(|e| e.get("data")).cloned())
            } else {
                None
            };
            mcp_handle_response(client, id, result, error, error_data)
        }
        /* M1 (2026-10-23): a server may send REQUESTS and NOTIFICATIONS.
         * Dropping them (the old behavior: "not for us") violates the
         * spec — a server's ping would never be answered and list_changed
         * would leave every cached inventory stale. */
        Inbound::Request { id, method, params } => {
            mcp_answer_server_request(client, id, &method, params)
        }
        Inbound::Notification { method, params } => {
            mcp_dispatch_notification(client, &method, params)
        }
        Inbound::Invalid(_) => {}
    }
}

unsafe fn mcp_reject_peer(client: *mut McpClient, code: i32, message: &str) {
    let ctx = (*client).ctx;
    let count = std::mem::take(&mut (*client).pending_count);
    for pending in &(&(*client).pending)[..count] {
        if !pending.promise.is_null() {
            let err = mcp_error_value(ctx, code, message, None);
            sofuu_promise_reject(pending.promise, err);
        }
    }
    let connect = std::mem::replace(&mut (*client).connect_promise, ptr::null_mut());
    if !connect.is_null() {
        let err = mcp_error_value(ctx, code, message, None);
        sofuu_promise_reject(connect, err);
    }
    if !(*client).stdout_pipe.is_null() {
        uv::uv_read_stop((*client).stdout_pipe as *mut UvStream);
    }
    mcp_stop(client, false);
}

/// Answer a server→client request (AGP-035).
///
/// A capability the client did NOT advertise is refused with -32601 before
/// any JS runs, so a misbehaving server cannot reach an uninstalled handler.
/// `ping` is always answered natively. `roots/list` is answered from the
/// policy sandbox unless the host installed an `onServerRequest` handler;
/// sampling/elicitation are forwarded ONLY when advertised, and the handler
/// replies later through `client.respond()` / `client.respondError()` —
/// forwarding cannot block the read loop on a model call.
unsafe fn mcp_answer_server_request(
    client: *mut McpClient,
    id: u64,
    method: &str,
    params: Option<serde_json::Value>,
) {
    let rid = id as i32;
    let ctx = (*client).ctx;
    let allowed = match method {
        "ping" => true,
        "roots/list" => (*client).caps_roots != 0,
        "sampling/createMessage" => (*client).caps_sampling != 0,
        "elicitation/create" => (*client).caps_elicitation != 0,
        _ => false,
    };
    if !allowed {
        let resp = jsonrpc_error_cstr(
            rid,
            -32601,
            "Method not found: the client did not advertise this capability",
        );
        mcp_client_send(client, resp.as_bytes());
        return;
    }
    let forwardable = method != "roots/list" || (*client).caps_roots_forward != 0;
    if method != "ping" && forwardable {
        let cb = qjs::sofuu_js_get_property_str(ctx, (*client).self_val, c"onServerRequest".as_ptr());
        if qjs::JS_IsFunction(ctx, cb) != 0 {
            let params_json = params
                .as_ref()
                .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "null".into()))
                .unwrap_or_else(|| "null".into());
            let idv = qjs::sofuu_js_new_int32(ctx, rid);
            let m = CString::new(method).unwrap_or_default();
            let mv = qjs::sofuu_js_new_string(ctx, m.as_ptr());
            let pm = CString::new(params_json).unwrap_or_default();
            let pv = qjs::sofuu_js_new_string(ctx, pm.as_ptr());
            let args: [JSValueConst; 3] = [idv, mv, pv];
            let ret = qjs::JS_Call(ctx, cb, qjs::sofuu_js_undefined(), 3, args.as_ptr());
            if qjs::is_exception(ret) {
                qjs::js_std_dump_error(ctx);
                /* The handler threw before it could answer: settle the
                 * server's request with a real JSON-RPC error rather than
                 * leaving it pending forever. */
                let resp = jsonrpc_error_cstr(rid, -32603, "MCP client request handler failed");
                mcp_client_send(client, resp.as_bytes());
            }
            qjs::sofuu_js_free_value(ctx, ret);
            qjs::sofuu_js_free_value(ctx, pv);
            qjs::sofuu_js_free_value(ctx, mv);
            qjs::sofuu_js_free_value(ctx, idv);
            qjs::sofuu_js_free_value(ctx, cb);
            return;
        }
        qjs::sofuu_js_free_value(ctx, cb);
    }
    let resp = match method {
        "ping" => jsonrpc_response_cstr(rid, "{}"),
        "roots/list" => {
            /* M1 residual (2026-10-23): advertise the policy's fs.roots so a
             * server sees the same sandbox the tools enforce. */
            let roots: Vec<serde_json::Value> =
                crate::rt::policy::fs_roots((*client).ctx)
                    .into_iter()
                    .map(|p| serde_json::json!({ "uri": format!("file://{p}") }))
                    .collect();
            let body = serde_json::json!({ "roots": roots }).to_string();
            jsonrpc_response_cstr(rid, &body)
        }
        _ => jsonrpc_error_cstr(rid, -32601, "Method not found"),
    };
    mcp_client_send(client, resp.as_bytes());
}

/// Dispatch a server notification to `client.onNotification(method,
/// paramsJson)` when the host installed one. Notifications without a
/// listener are ignored (there is nothing to invalidate natively).
unsafe fn mcp_dispatch_notification(
    client: *mut McpClient,
    method: &str,
    params: Option<serde_json::Value>,
) {
    let ctx = (*client).ctx;
    let cb = qjs::sofuu_js_get_property_str(ctx, (*client).self_val, c"onNotification".as_ptr());
    if qjs::JS_IsFunction(ctx, cb) == 0 {
        qjs::sofuu_js_free_value(ctx, cb);
        return;
    }
    let cm = CString::new(method).unwrap_or_default();
    let params_json = params
        .as_ref()
        .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "null".into()))
        .unwrap_or_else(|| "null".into());
    let cp = CString::new(params_json).unwrap_or_default();
    let m = qjs::sofuu_js_new_string(ctx, cm.as_ptr());
    let p = qjs::sofuu_js_new_string(ctx, cp.as_ptr());
    let args: [JSValueConst; 2] = [m, p];
    let ret = qjs::JS_Call(ctx, cb, qjs::sofuu_js_undefined(), 2, args.as_ptr());
    if qjs::is_exception(ret) {
        qjs::js_std_dump_error(ctx);
    }
    qjs::sofuu_js_free_value(ctx, ret);
    qjs::sofuu_js_free_value(ctx, p);
    qjs::sofuu_js_free_value(ctx, m);
    qjs::sofuu_js_free_value(ctx, cb);
}

unsafe fn mcp_handle_response(
    client: *mut McpClient,
    id: u64,
    result: Option<serde_json::Value>,
    error: Option<crate::mcp::jsonrpc::RpcError>,
    error_data: Option<serde_json::Value>,
) {
    let ctx = (*client).ctx;
    let msg_id = id as i32;

    /* Check if this is a response to a pending call */
    for i in 0..(*client).pending_count {
        if (*client).pending[i].id != msg_id {
            continue;
        }

        let promise = (*client).pending[i].promise;
        let was_init_id = msg_id == (*client).initialize_id;

        /* M1: record the version the SERVER chose before the result moves.
         * The client offered 2025-06-18; a server may counter-offer. */
        if was_init_id {
            if let Some(pv) = result
                .as_ref()
                .and_then(|v| v.get("protocolVersion"))
                .and_then(|v| v.as_str())
            {
                let bytes = pv.as_bytes();
                let n = bytes.len().min(31);
                let slot: &mut [u8; 32] = &mut (*client).protocol_version;
                slot[..n].copy_from_slice(&bytes[..n]);
                (*client).protocol_version_len = n;
            }
        }

        if let Some(result_v) = result {
            /* Parse result into a JS value */
            let result_json = serde_json::to_string(&result_v).unwrap_or_else(|_| "null".into());
            let rc = cstr_json(&result_json);
            let mut jresult = qjs::JS_ParseJSON(ctx, rc.as_ptr(), rc.as_bytes().len(), c"<mcp>".as_ptr());
            if qjs::is_exception(jresult) {
                qjs::sofuu_js_get_exception(ctx);
                jresult = qjs::sofuu_js_new_string(ctx, rc.as_ptr());
            }
            sofuu_promise_resolve(promise, jresult);
            qjs::sofuu_js_free_value(ctx, jresult);
        } else if let Some(error_v) = error {
            /* R-30: the JSON-RPC code and data survive to JS — the old
             * path rejected with `error_v.message` as a BARE STRING, so
             * -32601, -32602 and a dropped connection all looked alike. */
            let msg = if error_v.message.is_empty() {
                format!("MCP error {}", error_v.code)
            } else {
                error_v.message.clone()
            };
            let data_text = error_data
                .as_ref()
                .map(|d| serde_json::to_string(d).unwrap_or_else(|_| "null".into()));
            let jerr = mcp_error_value(ctx, error_v.code as i32, &msg, data_text.as_deref());
            sofuu_promise_reject(promise, jerr); /* reject consumes jerr */
        } else {
            sofuu_promise_resolve(promise, qjs::sofuu_js_null());
        }

        /* Remove from pending */
        (*client).pending[i] = (*client).pending[(*client).pending_count - 1];
        (*client).pending_count -= 1;
        mcp_maybe_disarm_timeout(client);

        sofuu_flush_jobs(ctx);

        /*
         * Resolve the connect promise only if this response matches the
         * exact request ID we sent for "initialize".
         */
        if (*client).initialized == 0 && !(*client).connect_promise.is_null() && was_init_id {
            (*client).initialized = 1;
            /* Send initialized notification */
            let notif = jsonrpc_notify_cstr("notifications/initialized", None);
            mcp_client_send(client, notif.as_bytes());
            drop(notif);

            /* Resolve the connect promise with the client object itself */
            let self_js = qjs::sofuu_js_dup_value(ctx, (*client).self_val);
            sofuu_promise_resolve((*client).connect_promise, self_js);
            qjs::sofuu_js_free_value(ctx, self_js);
            sofuu_flush_jobs(ctx);
            (*client).connect_promise = ptr::null_mut();
        }
        return;
    }
}

/* P3 (AUDIT-2026-09-07): `CString::new(..).unwrap_or_default()` handed back
 * an EMPTY string whenever the payload carried an interior NUL — a server
 * error message containing \u0000 became an empty rejection, and a JSON
 * frame would have been silently dropped. These builders escape instead:
 * JSON paths use the \u0000 escape (a raw NUL byte is invalid inside JSON
 * text anyway), text paths a readable \0. */
fn cstr_json_bytes(b: &[u8]) -> CString {
    if !b.contains(&0) {
        return CString::new(b.to_vec()).unwrap_or_default();
    }
    let mut out = Vec::with_capacity(b.len() + 16);
    for &c in b {
        if c == 0 {
            out.extend_from_slice(b"\\u0000");
        } else {
            out.push(c);
        }
    }
    CString::new(out).unwrap_or_default()
}

fn cstr_json(s: &str) -> CString {
    cstr_json_bytes(s.as_bytes())
}

/// Text-facing variant (error messages shown to JS): NUL becomes a
/// readable \0 escape instead of emptying the message.
fn cstr_text(s: &str) -> CString {
    if !s.contains('\0') {
        return CString::new(s).unwrap_or_default();
    }
    CString::new(s.replace('\0', "\\0")).unwrap_or_default()
}

/// Thin adapters over the Rust jsonrpc builders — same strings the C
/// adapters produced (newline-terminated).
fn jsonrpc_request_cstr(id: i32, method: &str, params_json: Option<&str>) -> CString {
    let s = crate::mcp::jsonrpc::request(id as u32, method, params_json);
    cstr_json(&s)
}

fn jsonrpc_notify_cstr(method: &str, params_json: Option<&str>) -> CString {
    let s = crate::mcp::jsonrpc::notify(method, params_json);
    cstr_json(&s)
}

fn jsonrpc_response_cstr(id: i32, result_json: &str) -> CString {
    let s = crate::mcp::jsonrpc::response(id as u32, Some(result_json));
    cstr_json(&s)
}

fn jsonrpc_error_cstr(id: i32, code: i32, message: &str) -> CString {
    let s = crate::mcp::jsonrpc::error(id as u32, code, message);
    cstr_json(&s)
}

/// JSON-RPC error response that also carries `data` (the `-32602` schema
/// violations name the field, the expected type and the actual type there).
/// Built through serde so message/field escaping is never hand-rolled;
/// `crate::mcp::jsonrpc::error` has no data slot and that module is not
/// part of this change's file set.
fn jsonrpc_error_data_cstr(id: i32, code: i32, message: &str, data: &serde_json::Value) -> CString {
    let v = serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message, "data": data },
    });
    let mut s = serde_json::to_string(&v)
        .unwrap_or_else(|_| format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"error\":{{\"code\":{code},\"message\":\"error\"}}}}"));
    s.push('\n');
    cstr_json(&s)
}

/* ── R-30: ONE error shape for every client rejection ────────────────
 * The old stdio path rejected with a bare JS string, so `typeof e` was
 * "string", `e.code` was undefined for -32601 AND -32602, and a caller
 * could not tell a protocol refusal from a spawn failure. Every rejection
 * below now goes through `mcp_error_value`: a real `Error` carrying
 * `.code` (JSON-RPC code passed through, or one of the MCP_ERR_* codes),
 * `.data` (the server's error data, `null` when it sent none) and the
 * server's own message. */

/// Build an `Error` with `.code`, `.data` and `message`. Ownership of the
/// returned value passes to the caller (reject, or free).
unsafe fn mcp_error_value(
    ctx: *mut JSContext,
    code: i32,
    message: &str,
    data_json: Option<&str>,
) -> JSValue {
    let err = qjs::JS_NewError(ctx);
    if qjs::is_exception(err) {
        return err;
    }
    let mc = cstr_text(message);
    let msg = qjs::sofuu_js_new_string(ctx, mc.as_ptr());
    qjs::sofuu_js_set_property_str(ctx, err, c"message".as_ptr(), msg);
    let code_v = qjs::sofuu_js_new_int32(ctx, code);
    qjs::sofuu_js_set_property_str(ctx, err, c"code".as_ptr(), code_v);
    let data_v = match data_json {
        Some(d) => {
            let dc = cstr_json(d);
            let v = qjs::JS_ParseJSON(ctx, dc.as_ptr(), dc.as_bytes().len(), c"<mcp-error>".as_ptr());
            if qjs::is_exception(v) {
                /* Unparseable data must not poison the error: clear the
                 * pending exception and expose null instead. */
                qjs::sofuu_js_get_exception(ctx);
                qjs::sofuu_js_null()
            } else {
                v
            }
        }
        None => qjs::sofuu_js_null(),
    };
    qjs::sofuu_js_set_property_str(ctx, err, c"data".as_ptr(), data_v);
    // boundary-v1: stamp additive outcome/retryable/degraded (and
    // outcome_unknown for post-dispatch timeout/transport-loss failures).
    let (outcome, retryable) = match code {
        MCP_ERR_POLICY_DENIED => ("denied", false),
        MCP_ERR_PAYLOAD_TOO_LARGE => ("invalid", false),
        MCP_ERR_CONNECT_FAILED | MCP_ERR_TRANSPORT_UNAVAILABLE => ("transient", true),
        MCP_ERR_TIMEOUT | MCP_ERR_TRANSPORT_LOST => ("outcome_unknown", false),
        _ => ("invalid", false),
    };
    let oc = cstr_text(outcome);
    qjs::sofuu_js_set_property_str(
        ctx,
        err,
        c"outcome".as_ptr(),
        qjs::sofuu_js_new_string(ctx, oc.as_ptr()),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        err,
        c"retryable".as_ptr(),
        qjs::sofuu_js_new_bool(ctx, i32::from(retryable)),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        err,
        c"degraded".as_ptr(),
        qjs::sofuu_js_new_bool(ctx, 0),
    );
    if outcome == "outcome_unknown" {
        qjs::sofuu_js_set_property_str(
            ctx,
            err,
            c"outcome_unknown".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, 1),
        );
    }
    err
}

/// Build an `Error` whose `.code` is a STRING (e.g. `E_MEM_BUDGET`) for the
/// non-JSON-RPC admission refusals (LC1). Ownership passes to the caller.
unsafe fn mcp_named_error_value(ctx: *mut JSContext, code: &str, message: &str) -> JSValue {
    let err = mcp_error_value(ctx, 0, message, None);
    if qjs::is_exception(err) {
        return err;
    }
    let cc = cstr_text(code);
    let code_v = qjs::sofuu_js_new_string(ctx, cc.as_ptr());
    qjs::sofuu_js_set_property_str(ctx, err, c"code".as_ptr(), code_v);
    err
}

/// A `TypeError` (the shape JS callers expect for a misuse) that still
/// carries `.code`, built from `JS_ThrowTypeError` so `instanceof
/// TypeError` holds. Ownership passes to the caller.
unsafe fn mcp_type_error_value(ctx: *mut JSContext, message: &str, code: i32) -> JSValue {
    let mc = cstr_text(message);
    let _ = qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), mc.as_ptr());
    let err = qjs::sofuu_js_get_exception(ctx);
    if qjs::is_exception(err) {
        return err;
    }
    if !qjs::is_object(err) {
        /* No Error object to decorate (should not happen after
         * JS_ThrowTypeError): fall back to a fresh Error rather than
         * setting properties on a primitive/null. */
        qjs::sofuu_js_free_value(ctx, err);
        return mcp_error_value(ctx, code, message, None);
    }
    let code_v = qjs::sofuu_js_new_int32(ctx, code);
    qjs::sofuu_js_set_property_str(ctx, err, c"code".as_ptr(), code_v);
    let data_v = qjs::sofuu_js_null();
    qjs::sofuu_js_set_property_str(ctx, err, c"data".as_ptr(), data_v);
    // boundary-v1: stamp additive outcome/retryable/degraded (and
    // outcome_unknown for post-dispatch timeout/transport-loss failures).
    let (outcome, retryable) = match code {
        MCP_ERR_POLICY_DENIED => ("denied", false),
        MCP_ERR_PAYLOAD_TOO_LARGE => ("invalid", false),
        MCP_ERR_CONNECT_FAILED | MCP_ERR_TRANSPORT_UNAVAILABLE => ("transient", true),
        MCP_ERR_TIMEOUT | MCP_ERR_TRANSPORT_LOST => ("outcome_unknown", false),
        _ => ("invalid", false),
    };
    let oc = cstr_text(outcome);
    qjs::sofuu_js_set_property_str(
        ctx,
        err,
        c"outcome".as_ptr(),
        qjs::sofuu_js_new_string(ctx, oc.as_ptr()),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        err,
        c"retryable".as_ptr(),
        qjs::sofuu_js_new_bool(ctx, i32::from(retryable)),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        err,
        c"degraded".as_ptr(),
        qjs::sofuu_js_new_bool(ctx, 0),
    );
    if outcome == "outcome_unknown" {
        qjs::sofuu_js_set_property_str(
            ctx,
            err,
            c"outcome_unknown".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, 1),
        );
    }
    err
}

/// Reject a FRESH promise with `err` (ownership moves). Connect-time
/// failures happen before a client exists, and the API is a promise —
/// returning a rejection keeps `.catch()`/`await` uniform instead of
/// throwing out of a call the caller wrapped in `.then`. No job flush: the
/// reaction the caller attaches right after must win the race against the
/// unhandled-rejection tracker (the loop pumps jobs after this returns).
unsafe fn mcp_rejected_promise(ctx: *mut JSContext, err: JSValue) -> JSValue {
    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);
    if qjs::is_exception(promise) {
        qjs::sofuu_js_free_value(ctx, err);
        return promise;
    }
    sofuu_promise_reject(out, err); /* consumes err */
    promise
}

/* ── M1d: per-call deadlines (2026-10-23) ──────────────────────────
 * `client.call(method, params, {timeoutMs})` arms one unref'd repeating
 * timer per client. On expiry the request is cancelled on the wire
 * (notifications/cancelled), its promise rejects with a typed timeout
 * error, and the pending slot is reclaimed — so a hung server can never
 * wedge the 64-slot pending table. The timer stops itself when no timed
 * call remains. */

unsafe fn mcp_has_timed_pending(client: *mut McpClient) -> bool {
    (*client).stop_deadline.is_some()
        || (0..(*client).pending_count).any(|i| (*client).pending[i].deadline.is_some())
}

unsafe fn mcp_stop(client: *mut McpClient, immediate: bool) {
    let process = (*client).process;
    if process.is_null() {
        return;
    }
    let pid = uv::uv_process_get_pid(process);
    if pid <= 1 {
        return;
    }
    if immediate {
        // libuv gave this child its own session. The positive PID check
        // above ensures signals cannot reach the caller's own group.
        #[cfg(unix)]
        libc::kill(-pid, libc::SIGKILL);
        #[cfg(not(unix))]
        uv::uv_process_kill(process, 9);
    } else if (*client).stop_deadline.is_none() {
        terminate_mcp_child(process);
        (*client).stop_deadline = Some(std::time::Instant::now() + std::time::Duration::from_millis(250));
        mcp_arm_timeout(client);
    }
}

unsafe fn mcp_maybe_disarm_timeout(client: *mut McpClient) {
    if (*client).timer_armed == 0 || (*client).timeout_timer.is_null() {
        return;
    }
    if !mcp_has_timed_pending(client) {
        uv::uv_timer_stop((*client).timeout_timer);
        (*client).timer_armed = 0;
    }
}

unsafe fn mcp_arm_timeout(client: *mut McpClient) {
    if (*client).timeout_timer.is_null() || (*client).timer_armed != 0 {
        return;
    }
    (*client).timer_armed = 1;
    uv::uv_timer_start((*client).timeout_timer, Some(mcp_timeout_tick), 50, 50);
}

unsafe extern "C" fn mcp_timeout_tick(timer: *mut UvTimer) {
    let client = *(timer as *mut *mut McpClient);
    if client.is_null() || (*client).done != 0 {
        return;
    }
    let ctx = (*client).ctx;
    let now = std::time::Instant::now();
    if (*client).stop_deadline.is_some_and(|end| now >= end) {
        (*client).stop_deadline = None;
        mcp_stop(client, true);
    }
    let mut expired_any = false;
    let mut i = 0usize;
    while i < (*client).pending_count {
        let expired = (*client).pending[i].deadline.map_or(false, |d| now >= d);
        if !expired {
            i += 1;
            continue;
        }
        let id = (*client).pending[i].id;
        let promise = (*client).pending[i].promise;
        let ms = (*client).pending[i].timeout_ms;
        (*client).pending[i] = (*client).pending[(*client).pending_count - 1];
        (*client).pending_count -= 1;
        if id == (*client).initialize_id && !(*client).connect_promise.is_null() {
            let connect = std::mem::replace(&mut (*client).connect_promise, ptr::null_mut());
            let msg = format!("E_TIMEOUT: MCP initialize timed out after {ms} ms");
            let err = mcp_error_value(ctx, MCP_ERR_TIMEOUT, &msg, None);
            sofuu_promise_reject(connect, err);
            mcp_stop(client, true);
            expired_any = true;
            continue;
        }
        if promise.is_null() {
            continue;
        }
        let params = format!(
            "{{\"requestId\":{},\"reason\":\"call timed out after {} ms\"}}",
            id, ms
        );
        let notif = jsonrpc_notify_cstr("notifications/cancelled", Some(&params));
        mcp_client_send(client, notif.as_bytes());
        let msg = format!("MCP call timed out after {} ms", ms);
        /* R-30: a timeout is a DISTINCT typed code, not a bare string. */
        let data = serde_json::json!({ "requestId": id, "timeoutMs": ms });
        let data_text = serde_json::to_string(&data).unwrap_or_else(|_| "null".into());
        let err = mcp_error_value(ctx, MCP_ERR_TIMEOUT, &msg, Some(&data_text));
        sofuu_promise_reject(promise, err); /* consumes err */
        expired_any = true;
    }
    if expired_any {
        sofuu_flush_jobs(ctx);
    }
    mcp_maybe_disarm_timeout(client);
}

/// Called by libuv when data arrives from child stdout.
///
/// # Safety
/// Invoked by libuv for an `McpClient` stdout pipe with `buf` from `mcp_on_alloc`.
unsafe extern "C" fn mcp_on_read(stream: *mut UvStream, nread: isize, buf: *const uv::UvBuf) {
    // SAFETY: stdout pipe's data set at connect.
    let client = *(stream as *mut *mut McpClient);

    if !client.is_null() && nread > 0 && !buf.is_null() && !(*buf).base.is_null() {
        let chunk = std::slice::from_raw_parts((*buf).base as *const u8, nread as usize);
        /* Append to line buffer */
        let c = &mut *client;
        if !reserve_line_buf(&mut c.read_buf, c.read_len, chunk.len()) {
            /* MC-019: one JSON-RPC line crossed the 32 MiB ceiling. Refuse it
             * as a typed error and fail every call waiting on this peer now,
             * instead of letting them die on their own 5s/45s deadlines. */
            c.read_len = 0;
            uv::uv_read_stop(stream);
            let msg = format!(
                "MCP payload too large (E_MCP_PAYLOAD_TOO_LARGE): a single JSON-RPC \
                 line exceeded {MCP_MAX_LINE} bytes"
            );
            let ctx = c.ctx;
            mcp_reject_peer(client, MCP_ERR_PAYLOAD_TOO_LARGE, &msg);
            sofuu_flush_jobs(ctx);
            if !buf.is_null() && !(*buf).base.is_null() {
                libc::free((*buf).base as *mut c_void);
            }
            return;
        }
        c.read_buf[c.read_len..c.read_len + chunk.len()].copy_from_slice(chunk);
        c.read_len += chunk.len();

        /* Process complete newline-delimited JSON lines */
        let mut head = 0usize;
        while let Some(nl) = c.read_buf[head..c.read_len]
            .iter()
            .position(|&b| b == b'\n')
        {
            let nl = head + nl;
            let mut end = nl;
            if end > head && c.read_buf[end - 1] == b'\r' {
                end -= 1;
            }
            if end > head {
                mcp_process_line(client, &c.read_buf[head..end]);
            }
            head = nl + 1;
        }

        /* Slide remaining partial line to front */
        let remaining = c.read_len - head;
        c.read_buf.copy_within(head..c.read_len, 0);
        c.read_len = remaining;
        maybe_shrink_line_buf(&mut c.read_buf, c.read_len);

        /* NOTE: no sofuu_flush_jobs here at all — we are inside a libuv
         * read callback; running JS re-enters the loop mid-dispatch and
         * races the write side. The loop pumps jobs after uv_run. */
    } else if nread < 0 {
        /* The pipe is gone: no response can arrive for the calls that are
         * still pending, so they must be REJECTED instead of left hanging.
         * A caller that waits on a dead pipe forever is the one outcome an
         * error must never become. The rejection carries the transport-loss
         * code, so the JS layer reads it as an uncertain completion and
         * never replays a possibly-executed call. */
        if (*client).connect_promise.is_null() {
            mcp_reject_peer(client, MCP_ERR_TRANSPORT_LOST,
                            "MCP server disconnected: stdout closed before the response arrived");
            sofuu_flush_jobs((*client).ctx);
        } else {
            // Let the exit callback retain the exit/stderr diagnostic.
            // If the peer stays alive after closing stdout, stop it within
            // the same finite disconnect grace period.
            mcp_stop(client, false);
        }
    }

    if !(*buf).base.is_null() {
        libc::free((*buf).base as *mut c_void);
    }
}

/// P2-7: drain the child's stderr into the client's bounded buffer. Keeps
/// the FIRST bytes (a startup crash explains itself at the top) and drops the
/// rest without unbounded growth: a chatty server must not cost memory.
unsafe extern "C" fn mcp_on_stderr(
    stream: *mut UvStream,
    nread: isize,
    buf: *const uv::UvBuf,
) {
    let client = *(stream as *mut *mut McpClient);
    if !client.is_null() && nread > 0 && !buf.is_null() && !(*buf).base.is_null() {
        let chunk = std::slice::from_raw_parts((*buf).base as *const u8, nread as usize);
        let room = MCP_STDERR_CAP.saturating_sub((*client).stderr_len);
        let take = chunk.len().min(room);
        if take > 0 {
            let at = (*client).stderr_len;
            (&mut (*client).stderr_buf)[at..at + take].copy_from_slice(&chunk[..take]);
            (*client).stderr_len += take;
        }
    } else if nread < 0 {
        /* EOF (child closed stderr) or read error: nothing more to learn. */
        uv::uv_read_stop(stream);
    }
    if !buf.is_null() && !(*buf).base.is_null() {
        libc::free((*buf).base as *mut c_void);
    }
}

/// # Safety
/// Invoked by libuv; `buf` must be a valid writable `UvBuf`.
unsafe extern "C" fn mcp_on_alloc(_h: *mut UvHandle, suggested: usize, buf: *mut uv::UvBuf) {
    (*buf).base = libc::malloc(suggested) as *mut c_char;
    (*buf).len = if (*buf).base.is_null() { 0 } else { suggested };
}

unsafe extern "C" fn mcp_on_exit(_proc: *mut UvProcess, exit_status: i64, term_signal: c_int) {
    let pid = uv::uv_process_get_pid(_proc);
    if pid > 0 {
        #[cfg(unix)]
        if pid > 1 {
            // A cooperative leader may exit while one of its descendants
            // still holds the stdio pipes open.
            libc::kill(-pid, libc::SIGKILL);
        }
        crate::rt::orphan_guard::untrack(pid as u32);
        if let Ok(mut lock) = ACTIVE_MCP_CHILDREN.lock() {
            lock.retain(|&p| p != pid);
        }
    }
    // SAFETY: process handle's data set after spawn.
    let client = *(_proc as *mut *mut McpClient);
    if !client.is_null() {
        if let Some(key) = (*client).tracked_key.take() {
            crate::rt::runtime_control::untrack_ephemeral(&key);
        }
    }
    if client.is_null() || (*client).done != 0 {
        return;
    }
    (*client).done = 1;
    let ctx = (*client).ctx;

    /* Reject all pending call promises so callers don't hang forever */
    for i in 0..(*client).pending_count {
        if (*client).pending[i].promise.is_null() {
            continue;
        }
        let err =
            mcp_error_value(ctx, MCP_ERR_TRANSPORT_LOST, "MCP server process exited", None);
        sofuu_promise_reject((*client).pending[i].promise, err); /* consumes err */
    }
    (*client).pending_count = 0;

    /* Reject the connect promise if still pending */
    if !(*client).connect_promise.is_null() {
        /* P2-7 (AUDIT-2026-10-31): say HOW the child died and quote what it
         * printed. The bare message was the whole diagnosis budget for a
         * wrong launch shape (`{command, args}` pointing at a CLI that needs
         * a subcommand, a server that needs stdio but got a TTY, a missing
         * module, ...) — indistinguishable from a real protocol failure. */
        let mut msg = String::from("MCP server exited before initialize");
        if term_signal != 0 {
            msg.push_str(&format!(" (killed by signal {term_signal})"));
        } else {
            msg.push_str(&format!(" (exit code {exit_status})"));
        }
        if (*client).stderr_len > 0 {
            let raw = String::from_utf8_lossy(&(&(*client).stderr_buf)[..(*client).stderr_len]);
            let flat = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            if !flat.is_empty() {
                let mut quoted: String = flat.chars().take(300).collect();
                if flat.chars().count() > 300 {
                    quoted.push('…');
                }
                msg.push_str(": ");
                msg.push_str(&quoted);
            }
        }
        let err = mcp_error_value(ctx, MCP_ERR_TRANSPORT_LOST, &msg, None);
        sofuu_promise_reject((*client).connect_promise, err); /* consumes err */
        (*client).connect_promise = ptr::null_mut();
    }

    sofuu_flush_jobs(ctx);

    /* Stop reads; close stdin/stdout/stderr/process — the last close callback
     * frees the client. stderr was uv_pipe_init'd at connect even though it
     * is UV_IGNORE'd for the child, so it must be closed too (else its
     * storage leaks and the handle stays in the loop). */
    uv::uv_read_stop((*client).stdout_pipe as *mut UvStream);
    if !(*client).timeout_timer.is_null() {
        uv::uv_timer_stop((*client).timeout_timer);
        (*client).timer_armed = 0;
    }
    (*client).closing = 5;
    uv::uv_close((*client).stdin_pipe as *mut UvHandle, Some(mcp_client_close_cb));
    uv::uv_close((*client).stdout_pipe as *mut UvHandle, Some(mcp_client_close_cb));
    uv::uv_close((*client).stderr_pipe as *mut UvHandle, Some(mcp_client_close_cb));
    uv::uv_close(_proc as *mut UvHandle, Some(mcp_client_close_cb));
    uv::uv_close((*client).timeout_timer as *mut UvHandle, Some(mcp_client_close_cb));
}

// ── JS: client.call / listTools / listResources / disconnect ────────

/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_mcp_call(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let client = qjs::JS_GetOpaque(this_val, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed)) as *mut McpClient;
    if client.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPClient".as_ptr());
    }
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"call: method required".as_ptr());
    }

    let method_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
    if method_ptr.is_null() {
        return qjs::sofuu_js_exception();
    }
    let method_js = CStr::from_ptr(method_ptr).to_bytes().to_vec();
    qjs::sofuu_js_free_cstring(ctx, method_ptr);
    let mut method = method_js; /* may be replaced by the static tools/call */

    /* Serialize params to JSON */
    let mut params_json: Option<CString> = None;
    if argc > 1 && !qjs::is_undefined(*argv.add(1)) {
        let json_str = qjs::JS_JSONStringify(ctx, *argv.add(1), qjs::sofuu_js_undefined(), qjs::sofuu_js_undefined());
        if !qjs::is_exception(json_str) {
            let s = qjs::sofuu_js_to_cstring(ctx, json_str);
            if !s.is_null() {
                let bytes = CStr::from_ptr(s).to_bytes();
                params_json = Some(cstr_json_bytes(bytes));
                qjs::sofuu_js_free_cstring(ctx, s);
            }
            qjs::sofuu_js_free_value(ctx, json_str);
        }
    }

    /* M1d: optional call timeout — `{timeoutMs:N}` or a bare number as the
     * third argument. Clamped to 10 minutes. */
    let mut timeout_ms: u64 = 45_000;
    if argc > 2 {
        let opt = *argv.add(2);
        if qjs::is_object(opt) {
            let tv = qjs::sofuu_js_get_property_str(ctx, opt, c"timeoutMs".as_ptr());
            if qjs::sofuu_js_is_number(tv) != 0 {
                let mut f: f64 = 0.0;
                if qjs::JS_ToFloat64(ctx, &mut f, tv) == 0 && f > 0.0 {
                    timeout_ms = (f as u64).max(1);
                }
            }
            qjs::sofuu_js_free_value(ctx, tv);
        } else if qjs::sofuu_js_is_number(opt) != 0 {
            let mut f: f64 = 0.0;
            if qjs::JS_ToFloat64(ctx, &mut f, opt) == 0 && f > 0.0 {
                timeout_ms = (f as u64).max(1);
            }
        }
        if timeout_ms > 600_000 {
            timeout_ms = 600_000;
        }
    }

    /* Bare tool name → wrap into tools/call. Protocol methods (ping) are
     * called verbatim — `client.call('ping')` must reach the server's ping,
     * not become a tool named "ping". */
    let method_is_bare = !method.contains(&b'/') && method != b"ping";
    let wrapped_params: Option<CString>;
    if method_is_bare {
        let name_str = String::from_utf8_lossy(&method);
        /* proc-9: the old hand-rolled escaper covered only `"` and `\` —
         * a newline or tab inside a tool name produced invalid JSON that
         * the server would drop or misparse. json_escape handles every
         * control character plus U+2028/2029. */
        let esc = crate::rt::ai::json_escape(Some(&name_str));
        let pj = params_json.as_ref().map(|c| c.to_string_lossy().into_owned());
        let wrap = format!(
            "{{\"name\":\"{}\",\"arguments\":{}}}",
            esc,
            pj.as_deref().unwrap_or("{}")
        );
        wrapped_params = Some(cstr_json(&wrap));
        params_json = wrapped_params;
        method = b"tools/call".to_vec();
    }

    let id = next_id();
    let msg = jsonrpc_request_cstr(
        id,
        std::str::from_utf8(&method).unwrap_or("tools/call"),
        params_json.as_ref().map(|c| c.to_string_lossy().into_owned()).as_deref(),
    );

    /* Register pending promise */
    if (*client).pending_count >= MAX_PENDING {
        return qjs::JS_ThrowRangeError(ctx, c"Too many pending MCP calls".as_ptr());
    }

    let mut promise_out: *mut PromiseHandle = ptr::null_mut();
    let ret = sofuu_promise_new(ctx, &mut promise_out);

    (*client).pending[(*client).pending_count].id = id;
    (*client).pending[(*client).pending_count].promise = promise_out;
    (*client).pending[(*client).pending_count].ctx = ctx;
    (*client).pending[(*client).pending_count].deadline = if timeout_ms > 0 {
        Some(std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms))
    } else {
        None
    };
    (*client).pending[(*client).pending_count].timeout_ms = timeout_ms;
    (*client).pending_count += 1;

    let msg_bytes = msg.as_bytes();
    let msg_owned = msg_bytes.to_vec();
    let rc = mcp_client_send(client, &msg_owned);
    if rc < 0 {
        /* P1-9: the write failed synchronously (EPIPE/EBADF — dead child).
         * No response can ever arrive, so settle the promise NOW and
         * reclaim the pending slot, or `call()` promises pile up until
         * MAX_PENDING wedges the client. */
        let p = (*client).pending[(*client).pending_count - 1].promise;
        (*client).pending_count -= 1;
        let err = mcp_error_value(
            ctx,
            MCP_ERR_TRANSPORT_LOST,
            "MCP write failed (server unreachable)",
            None,
        );
        sofuu_promise_reject(p, err); /* consumes err; caller attaches handler on ret */
    } else if timeout_ms > 0 {
        mcp_arm_timeout(client);
    }

    ret
}

unsafe extern "C" fn js_mcp_list_tools(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let method = qjs::sofuu_js_new_string(ctx, c"tools/list".as_ptr());
    let result = js_mcp_call(ctx, this_val, 1, &method);
    qjs::sofuu_js_free_value(ctx, method);
    result
}

unsafe extern "C" fn js_mcp_list_resources(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let method = qjs::sofuu_js_new_string(ctx, c"resources/list".as_ptr());
    let result = js_mcp_call(ctx, this_val, 1, &method);
    qjs::sofuu_js_free_value(ctx, method);
    result
}

unsafe extern "C" fn js_mcp_disconnect(
    _ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let client = qjs::JS_GetOpaque(this_val, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed)) as *mut McpClient;
    if !client.is_null() && !(*client).process.is_null() {
        let pid = uv::uv_process_get_pid((*client).process);
        if pid > 0 {
            if let Ok(mut lock) = ACTIVE_MCP_CHILDREN.lock() {
                lock.retain(|&p| p != pid);
            }
        }
        mcp_stop(client, false);
    }
    qjs::sofuu_js_undefined()
}

unsafe extern "C" fn js_mcp_pid(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let client = qjs::JS_GetOpaque(this_val, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed)) as *mut McpClient;
    if client.is_null() || (*client).process.is_null() {
        return qjs::sofuu_js_new_int32(ctx, 0);
    }
    let pid = uv::uv_process_get_pid((*client).process);
    qjs::sofuu_js_new_int32(ctx, pid)
}

/// M1: the protocol version the server negotiated (offered 2025-06-18;
/// "unknown" before the initialize response lands).
unsafe extern "C" fn js_mcp_protocol_version(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let client = qjs::JS_GetOpaque(this_val, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed)) as *mut McpClient;
    if client.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPClient".as_ptr());
    }
    if (*client).protocol_version_len == 0 {
        return qjs::sofuu_js_new_string(ctx, c"unknown".as_ptr());
    }
    let mut buf = [0u8; 33];
    let n = (*client).protocol_version_len.min(32);
    let src: &[u8; 32] = &(*client).protocol_version;
    buf[..n].copy_from_slice(&src[..n]);
    qjs::sofuu_js_new_string(ctx, buf.as_ptr() as *const c_char)
}

/// AGP-035: answer a forwarded server request. The result is validated as
/// JSON before it is framed — a malformed reply would corrupt every later
/// message on the pipe, not just this one.
///
/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_mcp_respond(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let client = qjs::JS_GetOpaque(this_val, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed)) as *mut McpClient;
    if client.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPClient".as_ptr());
    }
    if argc < 2 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"respond(id, result): id and result required".as_ptr());
    }
    let mut rid: i32 = 0;
    if qjs::JS_ToInt32(ctx, &mut rid, *argv) != 0 {
        return qjs::sofuu_js_exception();
    }
    let rp = qjs::sofuu_js_to_cstring(ctx, *argv.add(1));
    if rp.is_null() {
        return qjs::sofuu_js_exception();
    }
    let text = CStr::from_ptr(rp).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, rp);
    let result = match serde_json::from_str::<serde_json::Value>(&text) {
        Ok(v) => v.to_string(),
        Err(_) => {
            return qjs::JS_ThrowTypeError(ctx, c"respond: result must be JSON".as_ptr());
        }
    };
    let resp = jsonrpc_response_cstr(rid, &result);
    mcp_client_send(client, resp.as_bytes());
    qjs::sofuu_js_undefined()
}

/// AGP-035: answer a forwarded server request with a JSON-RPC error.
///
/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_mcp_respond_error(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let client = qjs::JS_GetOpaque(this_val, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed)) as *mut McpClient;
    if client.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPClient".as_ptr());
    }
    if argc < 3 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"respondError(id, code, message): all three required".as_ptr());
    }
    let mut rid: i32 = 0;
    if qjs::JS_ToInt32(ctx, &mut rid, *argv) != 0 {
        return qjs::sofuu_js_exception();
    }
    let mut code: i32 = 0;
    if qjs::JS_ToInt32(ctx, &mut code, *argv.add(1)) != 0 {
        return qjs::sofuu_js_exception();
    }
    let mp = qjs::sofuu_js_to_cstring(ctx, *argv.add(2));
    if mp.is_null() {
        return qjs::sofuu_js_exception();
    }
    let message = CStr::from_ptr(mp).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, mp);
    let resp = jsonrpc_error_cstr(rid, code, &message);
    mcp_client_send(client, resp.as_bytes());
    qjs::sofuu_js_undefined()
}

thread_local! {
    // JS_CFUNC_DEF(name, length, func): magic=0, u.func = { length, generic, func }.
    static MCP_CLIENT_PROTO: [qjs::JSCFunctionListEntry; 8] = [
        qjs::JSCFunctionListEntry {
            name: c"call".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 2, cproto: 0, _pad: [0; 6], cfunc: js_mcp_call },
        },
        qjs::JSCFunctionListEntry {
            name: c"listTools".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 0, cproto: 0, _pad: [0; 6], cfunc: js_mcp_list_tools },
        },
        qjs::JSCFunctionListEntry {
            name: c"listResources".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 0, cproto: 0, _pad: [0; 6], cfunc: js_mcp_list_resources },
        },
        qjs::JSCFunctionListEntry {
            name: c"disconnect".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 0, cproto: 0, _pad: [0; 6], cfunc: js_mcp_disconnect },
        },
        qjs::JSCFunctionListEntry {
            name: c"protocolVersion".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 0, cproto: 0, _pad: [0; 6], cfunc: js_mcp_protocol_version },
        },
        qjs::JSCFunctionListEntry {
            name: c"pid".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 0, cproto: 0, _pad: [0; 6], cfunc: js_mcp_pid },
        },
        qjs::JSCFunctionListEntry {
            name: c"respond".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 2, cproto: 0, _pad: [0; 6], cfunc: js_mcp_respond },
        },
        qjs::JSCFunctionListEntry {
            name: c"respondError".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 3, cproto: 0, _pad: [0; 6], cfunc: js_mcp_respond_error },
        },
    ];
}

/// AGP-035: one boolean capability out of a JS object.
unsafe fn mcp_cap_flag(ctx: *mut JSContext, obj: JSValueConst, key: &std::ffi::CStr) -> bool {
    let v = qjs::sofuu_js_get_property_str(ctx, obj, key.as_ptr());
    let b = !qjs::is_undefined(v) && !qjs::is_null(v) && qjs::JS_ToBool(ctx, v) != 0;
    qjs::sofuu_js_free_value(ctx, v);
    b
}

/// AGP-035: which client capabilities the caller asked us to advertise.
/// `roots` defaults ON because this client always answers `roots/list`; a
/// caller that does not want to be asked can pass `roots: false`.
unsafe fn mcp_read_capabilities(ctx: *mut JSContext, opts: JSValueConst) -> (bool, bool, bool, bool) {
    let mut sampling = false;
    let mut elicitation = false;
    let mut roots = false;
    let mut roots_forward = false;
    if qjs::is_object(opts) {
        let caps = qjs::sofuu_js_get_property_str(ctx, opts, c"capabilities".as_ptr());
        if qjs::is_object(caps) {
            sampling = mcp_cap_flag(ctx, caps, c"sampling");
            elicitation = mcp_cap_flag(ctx, caps, c"elicitation");
            let rv = qjs::sofuu_js_get_property_str(ctx, caps, c"roots".as_ptr());
            if !qjs::is_undefined(rv) && !qjs::is_null(rv) {
                roots = qjs::JS_ToBool(ctx, rv) != 0;
            }
            qjs::sofuu_js_free_value(ctx, rv);
            roots_forward = mcp_cap_flag(ctx, caps, c"rootsHandler");
        }
        qjs::sofuu_js_free_value(ctx, caps);
    }
    (sampling, elicitation, roots, roots_forward)
}

/// AGP-035: the initialize `capabilities` object. Empty capability groups are
/// the MCP shape; omitting a group is what makes a server's request illegal.
fn mcp_capabilities_json(sampling: bool, elicitation: bool, roots: bool) -> serde_json::Value {
    let mut caps = serde_json::Map::new();
    if sampling {
        caps.insert("sampling".into(), serde_json::json!({}));
    }
    if elicitation {
        caps.insert("elicitation".into(), serde_json::json!({}));
    }
    if roots {
        caps.insert("roots".into(), serde_json::json!({ "listChanged": false }));
    }
    serde_json::Value::Object(caps)
}

// ── shell-lite tokenizer (quotes + backslash escapes, max 63 args) ──

/// The command-line spellings the process policy is asked about: the joined
/// argv, plus — for `sh -c <payload>` — the payload itself. The gate itself
/// also tries argv[0] reduced to its basename, so a `shell.allow` pattern
/// means the same thing here as it does for sofuu.spawn.
fn mcp_policy_command_lines(args: &[String]) -> Vec<String> {
    let mut out = vec![args.join(" ")];
    if args.len() >= 3 {
        let base = args[0].rsplit('/').next().unwrap_or(args[0].as_str());
        let flag = args[1].as_str();
        if matches!(base, "sh" | "bash" | "zsh" | "dash" | "ksh" | "busybox")
            && flag.starts_with('-')
            && flag.contains('c')
        {
            out.push(args[2].clone());
        }
    }
    out
}

fn tokenize_command(cmd: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = cmd.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && out.len() < 63 {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }

        let mut tok: Vec<u8> = Vec::new();
        while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
            let c = bytes[i];
            match c {
                b'\'' => {
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'\'' {
                        tok.push(bytes[i]);
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                }
                b'"' => {
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'"' {
                        if bytes[i] == b'\\' && i + 1 < bytes.len() {
                            i += 1;
                        }
                        tok.push(bytes[i]);
                        i += 1;
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                }
                b'\\' if i + 1 < bytes.len() => {
                    i += 1;
                    tok.push(bytes[i]);
                    i += 1;
                }
                _ => {
                    tok.push(c);
                    i += 1;
                }
            }
        }
        out.push(String::from_utf8_lossy(&tok).into_owned());
    }
    out
}

// ── JS: sofuu.mcp.connect(command) → Promise<MCPClient> ─────────────

/// The URL a connect() argument names, if any: an explicit `{url}` (the
/// shape the JS wrapper uses for the Streamable HTTP transport, which would
/// only reach the native client when that wrapper is not loaded) or a
/// scheme-prefixed command string.
unsafe fn mcp_url_argument(ctx: *mut JSContext, opts: JSValueConst, cmd: &str) -> Option<String> {
    if !qjs::is_undefined(opts) {
        let uv_ = qjs::sofuu_js_get_property_str(ctx, opts, c"url".as_ptr());
        let mut url = String::new();
        if qjs::sofuu_js_is_string(uv_) != 0 {
            let p = qjs::sofuu_js_to_cstring(ctx, uv_);
            if !p.is_null() {
                url = CStr::from_ptr(p).to_string_lossy().into_owned();
                qjs::sofuu_js_free_cstring(ctx, p);
            }
        }
        qjs::sofuu_js_free_value(ctx, uv_);
        if !url.is_empty() {
            return Some(url);
        }
    }
    let head = cmd.trim_start().to_ascii_lowercase();
    if head.starts_with("http://") || head.starts_with("https://") {
        return Some(cmd.trim_start().to_string());
    }
    None
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_mcp_connect(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"mcp.connect: command required".as_ptr());
    }

    /* S6 (2026-10-23): connect accepts either the legacy command string or
     * an options object {command, args[], env{}, cwd}. The JS wrapper also
     * passes {server} for the policy allowlist; unknown keys are ignored. */
    let mut opts_val: JSValueConst = qjs::sofuu_js_undefined();
    let mut cmd = String::new();
    let mut extra_args: Vec<String> = Vec::new();
    if qjs::is_object(*argv) {
        opts_val = *argv;
        let cv = qjs::sofuu_js_get_property_str(ctx, opts_val, c"command".as_ptr());
        if qjs::sofuu_js_is_string(cv) != 0 {
            let p = qjs::sofuu_js_to_cstring(ctx, cv);
            if !p.is_null() {
                cmd = CStr::from_ptr(p).to_string_lossy().into_owned();
                qjs::sofuu_js_free_cstring(ctx, p);
            }
        }
        qjs::sofuu_js_free_value(ctx, cv);
    } else {
        let cmd_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
        if cmd_ptr.is_null() {
            return qjs::sofuu_js_exception();
        }
        cmd = CStr::from_ptr(cmd_ptr).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, cmd_ptr);
        if argc > 1 && qjs::is_object(*argv.add(1)) {
            opts_val = *argv.add(1);
        }
    }
    if cmd.is_empty() {
        return qjs::JS_ThrowTypeError(ctx, c"mcp.connect: command required".as_ptr());
    }

    /* R-30: `mcp.connect("http://…")` used to reach uv_spawn, which tried to
     * exec the URL and failed with `TypeError: no such file or directory`.
     * The native client is stdio-only (Streamable HTTP lives in the JS
     * layer), so a URL is refused with a typed, actionable TypeError — and
     * as a REJECTION, because connect() is a promise API. */
    if let Some(url) = mcp_url_argument(ctx, opts_val, &cmd) {
        let msg = format!(
            "mcp.connect: HTTP transport not available in the native client for '{url}' — pass a command to spawn, or use sofuu.mcp.connect({{ url: '{url}', transport: 'http' }})"
        );
        let err = mcp_type_error_value(ctx, &msg, MCP_ERR_TRANSPORT_UNAVAILABLE);
        return mcp_rejected_promise(ctx, err);
    }

    /* LC1: W_MCP is a real child process and must be admitted before any
     * pipe/client allocation or uv_spawn. With a live coordinator this is
     * the full Stop-Before-Spawn path; a one-shot CLI falls back to the
     * process-local BudgetGovernor check. Exhausted headroom fails closed
     * with a typed `E_MEM_BUDGET` rejection before a child exists. */
    if let Err(err) = crate::rt::runtime_control::admit_spawn(
        crate::rt::budget_governor::WorkerClass::Mcp,
    ) {
        let ev = mcp_named_error_value(ctx, "E_MEM_BUDGET", &err);
        return mcp_rejected_promise(ctx, ev);
    }

    let mut args_arr = tokenize_command(&cmd);
    /* S6: explicit args (v2 config) append to the tokenized command. */
    if !qjs::is_undefined(opts_val) {
        let av = qjs::sofuu_js_get_property_str(ctx, opts_val, c"args".as_ptr());
        if qjs::JS_IsArray(ctx, av) != 0 {
            let lv = qjs::sofuu_js_get_property_str(ctx, av, c"length".as_ptr());
            let mut n: i32 = 0;
            if qjs::JS_ToInt32(ctx, &mut n, lv) == 0 {
                for ai in 0..n.max(0) as u32 {
                    let item = qjs::JS_GetPropertyUint32(ctx, av, ai);
                    let ip = qjs::sofuu_js_to_cstring(ctx, item);
                    if !ip.is_null() {
                        extra_args.push(CStr::from_ptr(ip).to_string_lossy().into_owned());
                        qjs::sofuu_js_free_cstring(ctx, ip);
                    }
                    qjs::sofuu_js_free_value(ctx, item);
                }
            }
            qjs::sofuu_js_free_value(ctx, lv);
        }
        qjs::sofuu_js_free_value(ctx, av);
    }
    args_arr.extend(extra_args);
    if args_arr.is_empty() {
        return qjs::JS_ThrowTypeError(ctx, c"mcp.connect: empty command".as_ptr());
    }

    /* M3.3: pin the server binary path/hash when mcp.servers.allow carries
     * object entries. Runs after tokenization/argv expansion and before the
     * child exists, so a substituted binary never reaches exec. */
    let server_name = {
        let mut name = String::new();
        if !qjs::is_undefined(opts_val) {
            let sv = qjs::sofuu_js_get_property_str(ctx, opts_val, c"server".as_ptr());
            if qjs::sofuu_js_is_string(sv) != 0 {
                let sp = qjs::sofuu_js_to_cstring(ctx, sv);
                if !sp.is_null() {
                    name = CStr::from_ptr(sp).to_string_lossy().into_owned();
                    qjs::sofuu_js_free_cstring(ctx, sp);
                }
            }
            qjs::sofuu_js_free_value(ctx, sv);
        }
        name
    };
    if let Err(denied) = crate::rt::policy::gate_mcp_server(ctx, &server_name, &args_arr) {
        let msg = format!("mcp.connect: {}", denied.text_rule());
        let data = serde_json::json!({
            "code": denied.code,
            "rule": denied.rule,
            "command": args_arr.first().cloned().unwrap_or_default(),
        });
        let data_text = serde_json::to_string(&data).unwrap_or_else(|_| "null".into());
        let err = mcp_error_value(ctx, MCP_ERR_POLICY_DENIED, &msg, Some(&data_text));
        return mcp_rejected_promise(ctx, err);
    }

    if let Some(code) = crate::rt::fault_inject::take("mcp.spawn") {
        let msg = format!("{code}: injected fault at mcp.spawn");
        let err = mcp_type_error_value(ctx, &msg, MCP_ERR_TRANSPORT_UNAVAILABLE);
        return mcp_rejected_promise(ctx, err);
    }

    /* An MCP server is a process THIS runtime starts, so the process policy
     * binds it exactly as it binds sofuu.spawn: the operator's kill switch
     * (SOFUU_NO_SHELL) and `shell.enabled` / `shell.allow` apply to the
     * server command. Without this an MCP server was the way around them.
     * The gate runs before the child exists, so a refused server reaches no
     * backend at all. */
    let cmdlines = mcp_policy_command_lines(&args_arr);
    if let Err(denied) = crate::rt::policy::gate_process_spawn(ctx, &cmdlines) {
        let msg = format!("mcp.connect: {}", denied.text_rule());
        let data = serde_json::json!({
            "code": denied.code,
            "rule": denied.rule,
            "command": cmdlines.first().cloned().unwrap_or_default(),
        });
        let data_text = serde_json::to_string(&data).unwrap_or_else(|_| "null".into());
        let err = mcp_error_value(ctx, MCP_ERR_POLICY_DENIED, &msg, Some(&data_text));
        return mcp_rejected_promise(ctx, err);
    }

    /* MCP servers are third-party code — the child env must be the
     * functional allowlist, NEVER the full parent environment (provider
     * keys live in env; one `console.log(process.env)` from a hostile
     * server would exfiltrate them). Parsed BEFORE any pipe/client
     * allocation so a bad `env` value throws without leaking handles. */
    let env_c = match crate::rt::process_spawn::build_child_env(ctx, opts_val) {
        Ok(v) => v,
        Err(_) => {
            return qjs::JS_ThrowTypeError(
                ctx,
                c"mcp.connect: env values must be strings (null removes a name)".as_ptr(),
            )
        }
    };
    let args_count = args_arr.len();

    /* AGP-035: capabilities are advertised BEFORE connect resolves, because
     * the initialize handshake is the only place the server can learn them.
     * The JS wrapper passes booleans under `capabilities`. roots defaults on
     * (the client answers roots/list); sampling/elicitation default off and
     * are only advertised when the caller installed a handler. */
    let (cap_sampling, cap_elicitation, cap_roots, cap_roots_fwd) = mcp_read_capabilities(ctx, opts_val);
    let caps_json = mcp_capabilities_json(cap_sampling, cap_elicitation, cap_roots);

    /* Allocate client */
    let mut client = Box::new(McpClient {
        process: ptr::null_mut(),
        stdin_pipe: ptr::null_mut(),
        stdout_pipe: ptr::null_mut(),
        stderr_pipe: ptr::null_mut(),
        ctx,
        self_val: qjs::sofuu_js_undefined(),
        read_buf: LineBuf::zeroed(MCP_READ_BUF),
        read_len: 0,
        stderr_buf: [0u8; MCP_STDERR_CAP],
        stderr_len: 0,
        pending: [PendingCall {
            id: 0,
            promise: ptr::null_mut(),
            ctx: ptr::null_mut(),
            deadline: None,
            timeout_ms: 0,
        }; MAX_PENDING],
        pending_count: 0,
        timeout_timer: ptr::null_mut(),
        timer_armed: 0,
        stop_deadline: None,
        initialized: 0,
        initialize_id: 0,
        caps_sampling: 0,
        caps_elicitation: 0,
        caps_roots: 0,
        caps_roots_forward: 0,
        protocol_version: [0u8; 32],
        protocol_version_len: 0,
        connect_promise: ptr::null_mut(),
        done: 0,
        closing: 0,
        tracked_key: None,
    });

    client.caps_sampling = if cap_sampling { 1 } else { 0 };
    client.caps_elicitation = if cap_elicitation { 1 } else { 0 };
    client.caps_roots = if cap_roots { 1 } else { 0 };
    client.caps_roots_forward = if cap_roots_fwd { 1 } else { 0 };

    /* Create JS object for the client (the opaque is the Box'd client — the
     * failure path detaches it before dropping the last ref). */
    client.self_val = qjs::JS_NewObjectClass(ctx, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed) as c_int);
    qjs::JS_SetOpaque(client.self_val, &mut *client as *mut McpClient as *mut c_void);

    /* Setup pipes */
    let loop_ = sofuu_loop_get();
    let stdin_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let stdout_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let stderr_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let process = libc::malloc(uv::sofuu_uv_process_size()) as *mut UvProcess;
    let timeout_timer = libc::malloc(uv::sofuu_uv_timer_size()) as *mut UvTimer;
    if stdin_pipe.is_null()
        || stdout_pipe.is_null()
        || stderr_pipe.is_null()
        || process.is_null()
        || timeout_timer.is_null()
    {
        libc::free(stdin_pipe as *mut c_void);
        libc::free(stdout_pipe as *mut c_void);
        libc::free(stderr_pipe as *mut c_void);
        libc::free(process as *mut c_void);
        libc::free(timeout_timer as *mut c_void);
        qjs::JS_SetOpaque(client.self_val, ptr::null_mut());
        qjs::sofuu_js_free_value(ctx, client.self_val);
        let err = mcp_type_error_value(ctx, "mcp.connect: out of memory", MCP_ERR_TRANSPORT_LOST);
        return mcp_rejected_promise(ctx, err);
    }
    client.stdin_pipe = stdin_pipe;
    client.stdout_pipe = stdout_pipe;
    client.stderr_pipe = stderr_pipe;
    client.process = process;
    client.timeout_timer = timeout_timer;

    uv::uv_pipe_init(loop_, stdin_pipe, 0);
    uv::uv_pipe_init(loop_, stdout_pipe, 0);
    uv::uv_pipe_init(loop_, stderr_pipe, 0);
    uv::uv_timer_init(loop_, timeout_timer);
    /* Unref'd: the timer must never keep the loop alive on its own. */
    uv::uv_unref(timeout_timer as *mut UvHandle);

    let mut stdio: [uv::UvStdioContainer; 3] = [
        uv::UvStdioContainer { flags: 0, data: uv::UvStdioData { stream: ptr::null_mut() } },
        uv::UvStdioContainer { flags: 0, data: uv::UvStdioData { stream: ptr::null_mut() } },
        uv::UvStdioContainer { flags: 0, data: uv::UvStdioData { stream: ptr::null_mut() } },
    ];
    stdio[0].flags = uv::UV_CREATE_PIPE | uv::UV_READABLE_PIPE;
    stdio[0].data.stream = stdin_pipe as *mut c_void;
    stdio[1].flags = uv::UV_CREATE_PIPE | uv::UV_WRITABLE_PIPE;
    stdio[1].data.stream = stdout_pipe as *mut c_void;
    /* P2-7: pipe the child stderr instead of discarding it. */
    stdio[2].flags = uv::UV_CREATE_PIPE | uv::UV_WRITABLE_PIPE;
    stdio[2].data.stream = stderr_pipe as *mut c_void;

    // P3: args derive from `cmd`, which arrived through a C string — no
    // interior NUL can reach this CString::new, so it cannot silently
    // empty an argument.
    let argv_c: Vec<CString> = args_arr
        .iter()
        .map(|a| CString::new(a.as_str()).unwrap_or_default())
        .collect();
    let mut argv_ptr: Vec<*mut c_char> = argv_c.iter().map(|c| c.as_ptr() as *mut c_char).collect();
    argv_ptr.push(ptr::null_mut());

    /* P1-10 (AUDIT-2026-09-07): env_c was built above, before allocation. */
    let mut env_ptr: Vec<*mut c_char> = env_c.iter().map(|e| e.as_ptr() as *mut c_char).collect();
    env_ptr.push(ptr::null_mut());

    /* S6: per-server cwd (the v2 config's `cwd`); inherits when absent. */
    let mut cwd_c: Option<CString> = None;
    if !qjs::is_undefined(opts_val) {
        let cv = qjs::sofuu_js_get_property_str(ctx, opts_val, c"cwd".as_ptr());
        if qjs::sofuu_js_is_string(cv) != 0 {
            let p = qjs::sofuu_js_to_cstring(ctx, cv);
            if !p.is_null() {
                let cwd_s = CStr::from_ptr(p).to_string_lossy().into_owned();
                qjs::sofuu_js_free_cstring(ctx, p);
                if !cwd_s.is_empty() {
                    cwd_c = CString::new(cwd_s).ok();
                }
            }
        }
        qjs::sofuu_js_free_value(ctx, cv);
    }

    let opts = uv::UvProcessOptions {
        exit_cb: Some(mcp_on_exit),
        file: argv_c[0].as_ptr(),
        args: argv_ptr.as_mut_ptr(),
        env: env_ptr.as_mut_ptr(),
        cwd: cwd_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
        /* MC-017 (AUDIT-2026-11-08): the MCP child gets its OWN session and
         * process group. Before this, the child shared the host's group, so a
         * group-directed signal — or kill(0, SIGTERM) from a stale child pid —
         * took down the shell that launched sofuu. Unix only: libuv maps the
         * flag to setsid there; on Windows it means DETACHED_PROCESS, which
         * would hide the child's console, so the flag stays off. */
        flags: {
            #[cfg(unix)]
            {
                uv::UV_PROCESS_DETACHED
            }
            #[cfg(not(unix))]
            {
                0
            }
        },
        stdio_count: 3,
        stdio: stdio.as_mut_ptr(),
        #[cfg(unix)]
        uid: 0,
        #[cfg(unix)]
        gid: 0,
    };

    let client_ptr = Box::into_raw(client);
    let r = uv::uv_spawn(loop_, process, &opts);
    let _ = args_count;

    if r < 0 {
        /* uv_spawn never fired exit_cb and no pipe reads started, so the
         * only owner of the client is the JS object. Detach the opaque
         * BEFORE dropping the last ref: otherwise the GC finalizer runs
         * free(client) and this explicit free() double-frees. */
        qjs::JS_SetOpaque((*client_ptr).self_val, ptr::null_mut());
        qjs::sofuu_js_free_value(ctx, (*client_ptr).self_val);
        /* The pipe storages are freed from the close callbacks — freeing
         * them here would race libuv's closing-handles pass (UAF). The
         * process handle also goes through uv_close: uv_spawn queued it
         * in loop->handle_queue even though it failed (the vendored
         * libuv's error-dequeue is #if 0'd), so a direct free would leave
         * a dangling entry for uv_walk. */
        uv::uv_close(stdin_pipe as *mut UvHandle, Some(free_pipe_cb));
        uv::uv_close(stdout_pipe as *mut UvHandle, Some(free_pipe_cb));
        uv::uv_close(stderr_pipe as *mut UvHandle, Some(free_pipe_cb));
        uv::uv_close(process as *mut UvHandle, Some(free_pipe_cb));
        uv::uv_close(timeout_timer as *mut UvHandle, Some(free_pipe_cb));
        drop(Box::from_raw(client_ptr));
        /* R-30: a spawn failure is its own typed code (-32002), rejectable
         * like any other connect failure — not a bare `TypeError: no such
         * file or directory` that a caller cannot branch on. */
        let estr = uv::uv_strerror(r);
        let detail = if estr.is_null() {
            format!("error {r}")
        } else {
            CStr::from_ptr(estr).to_string_lossy().into_owned()
        };
        let msg = format!("mcp.connect: cannot spawn '{cmd}': {detail}");
        let data = serde_json::json!({ "command": cmd, "error": detail });
        let data_text = serde_json::to_string(&data).unwrap_or_else(|_| "null".into());
        let err = mcp_error_value(ctx, MCP_ERR_CONNECT_FAILED, &msg, Some(&data_text));
        return mcp_rejected_promise(ctx, err);
    }

    MCP_ATEXIT_INIT.call_once(|| {
        unsafe {
            libc::atexit(mcp_reap_active_children);
        }
    });

    let pid = uv::uv_process_get_pid(process);
    if pid > 0 {
        if let Ok(mut lock) = ACTIVE_MCP_CHILDREN.lock() {
            lock.push(pid);
        }
        // LC4: MCP children are DETACHED (own session/group); announce to
        // the orphan guard so a SIGKILLed host does not orphan the server.
        crate::rt::orphan_guard::track(pid as u32);
        // LC1: register the live MCP child with the coordinator so status,
        // aggregate sampling, the RSS watchdog and phase eviction see it.
        (*client_ptr).tracked_key = crate::rt::runtime_control::track_ephemeral(
            crate::rt::budget_governor::WorkerClass::Mcp,
            "mcp",
            pid as u32,
        );
        // LC1: Windows Job Object containment (no-op on Unix).
        let _ = crate::rt::win_job::contain(
            pid as u32,
            crate::rt::budget_governor::BudgetGovernor::rss_cap_bytes(
                crate::rt::budget_governor::WorkerClass::Mcp,
                crate::rt::budget_governor::BudgetGovernor::global().tier(),
            ),
        );
    }

    /* CRITICAL: proc->data must point back at the client so mcp_on_exit
     * fires (bug fixed in C; kept here). */
    *(process as *mut *mut McpClient) = client_ptr;

    /* P0-2 (AUDIT-2026-09-07): ALL FOUR handles must carry ->data. The
     * exit path closes stdin/stdout/stderr/process with
     * mcp_client_close_cb, which reads handle->data; stdin/stderr were
     * left as stale malloc garbage (uv__handle_init never zeroes it and
     * the pipes are plain malloc, not calloc), so every disconnect
     * dereferenced a wild pointer. The spawn-fail path above is unaffected
     * — its free_pipe_cb never reads ->data. */
    *(stdin_pipe as *mut *mut McpClient) = client_ptr;
    *(stdout_pipe as *mut *mut McpClient) = client_ptr;
    *(stderr_pipe as *mut *mut McpClient) = client_ptr;
    *(timeout_timer as *mut *mut McpClient) = client_ptr;
    let _rs_rc = uv::uv_read_start(stdout_pipe as *mut UvStream, Some(mcp_on_alloc), Some(mcp_on_read));
    /* P2-7: same allocator, separate sink (see mcp_on_stderr). */
    let _rs_err = uv::uv_read_start(stderr_pipe as *mut UvStream, Some(mcp_on_alloc), Some(mcp_on_stderr));

    /* F-2: all four handles are armed per-ctx — a multi-engine teardown must
     * close them (with free_pipe_cb, which only frees storage: the client
     * box is fence-freed via the closing counter, parity with the
     * last-engine walk that closes with None). */
    unsafe {
        crate::rt::event_loop::track_handle(ctx, process as *mut UvHandle, Some(free_pipe_cb));
        crate::rt::event_loop::track_handle(ctx, stdin_pipe as *mut UvHandle, Some(free_pipe_cb));
        crate::rt::event_loop::track_handle(ctx, stdout_pipe as *mut UvHandle, Some(free_pipe_cb));
        crate::rt::event_loop::track_handle(ctx, stderr_pipe as *mut UvHandle, Some(free_pipe_cb));
        crate::rt::event_loop::track_handle(ctx, timeout_timer as *mut UvHandle, Some(free_pipe_cb));
    }

    /* Create the connect promise */
    let mut cp_out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut cp_out);
    (*client_ptr).connect_promise = cp_out;

    /* Send MCP initialize request */
    let init_id = next_id();
    let init_params = serde_json::json!({
        "protocolVersion": "2025-06-18",
        "capabilities": caps_json,
        "clientInfo": { "name": "sofuu", "version": "0.1.0" },
    })
    .to_string();
    let init_msg = jsonrpc_request_cstr(init_id, "initialize", Some(&init_params));

    /* Register initialize as a pending call and remember its id */
    (*client_ptr).initialize_id = init_id;
    (*client_ptr).pending[0].id = init_id;
    (*client_ptr).pending[0].promise = ptr::null_mut(); /* handled via connect_promise */
    (*client_ptr).pending[0].ctx = ctx;
    const INITIALIZE_MS: u64 = 5_000;
    (*client_ptr).pending[0].timeout_ms = INITIALIZE_MS;
    (*client_ptr).pending[0].deadline =
        Some(std::time::Instant::now() + std::time::Duration::from_millis(INITIALIZE_MS));
    (*client_ptr).pending_count = 1;

    let rc = mcp_client_send(client_ptr, init_msg.as_bytes());
    if rc < 0 {
        /* P1-9: the initialize write failed synchronously (EPIPE/EBADF).
         * No initialize response can ever arrive, so settle the connect
         * promise NOW — otherwise a dead-at-birth server leaves callers
         * awaiting `connect()` forever. pending[0] is the initialize
         * registration (null promise — it rides on connect_promise);
         * mcp_on_exit later sees count 0 / null handle and no-ops. */
        if !(*client_ptr).connect_promise.is_null() {
            let err = mcp_error_value(
                ctx,
                MCP_ERR_TRANSPORT_LOST,
                "MCP write failed (server unreachable)",
                None,
            );
            sofuu_promise_reject((*client_ptr).connect_promise, err); /* consumes err */
            (*client_ptr).connect_promise = ptr::null_mut();
        }
        (*client_ptr).pending_count = 0;
        mcp_stop(client_ptr, true);
        sofuu_flush_jobs(ctx);
    } else {
        mcp_arm_timeout(client_ptr);
    }

    promise
}

// ── MCP Server (stdio transport) ────────────────────────────────────

static MCP_SERVER_CLASS_ID: AtomicU32 = AtomicU32::new(0);

/* ── H-10: the JSON-Schema subset this server validates AND advertises ──
 * The tool's `schema` option is parsed ONCE at registration. `tools/list`
 * advertises that registered value verbatim; `tools/call` validates against
 * `JsonSchema`, the projection of the SAME value — so what a client is told
 * and what the server enforces cannot drift. Supported keywords: type,
 * required, properties, items, enum, additionalProperties. Any other
 * keyword is advertised but NOT enforced (that is the documented subset). */

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SchemaType {
    Object,
    Array,
    String,
    Number,
    Integer,
    Boolean,
    Null,
}

impl SchemaType {
    fn parse(s: &str) -> Option<SchemaType> {
        match s {
            "object" => Some(SchemaType::Object),
            "array" => Some(SchemaType::Array),
            "string" => Some(SchemaType::String),
            "number" => Some(SchemaType::Number),
            "integer" => Some(SchemaType::Integer),
            "boolean" => Some(SchemaType::Boolean),
            "null" => Some(SchemaType::Null),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            SchemaType::Object => "object",
            SchemaType::Array => "array",
            SchemaType::String => "string",
            SchemaType::Number => "number",
            SchemaType::Integer => "integer",
            SchemaType::Boolean => "boolean",
            SchemaType::Null => "null",
        }
    }

    fn accepts(self, v: &serde_json::Value) -> bool {
        match self {
            SchemaType::Object => v.is_object(),
            SchemaType::Array => v.is_array(),
            SchemaType::String => v.is_string(),
            SchemaType::Number => v.is_number(),
            SchemaType::Integer => {
                v.is_i64() || v.is_u64() || v.as_f64().map(|f| f.fract() == 0.0).unwrap_or(false)
            }
            SchemaType::Boolean => v.is_boolean(),
            SchemaType::Null => v.is_null(),
        }
    }
}

/// The JSON type name of a value ("object", "string", …) — the "got Y" half
/// of the `expected X, got Y` part of a -32602 message.
fn json_type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

#[derive(Clone, Debug, Default)]
struct JsonSchema {
    types: Vec<SchemaType>,
    required: Vec<String>,
    properties: Vec<(String, JsonSchema)>,
    items: Option<Box<JsonSchema>>,
    enum_values: Option<Vec<serde_json::Value>>,
    additional_properties: Option<bool>,
}

/// One violation, in the shape both the -32602 `message` and its `data`
/// payload use.
#[derive(Clone, Debug)]
struct SchemaViolation {
    field: String,
    expected: String,
    actual: String,
    /* "missing_required" | "wrong_type" | "enum" | "additional_property" */
    reason: &'static str,
}

impl JsonSchema {
    /// Parse the supported subset. An unsupported/misshaped schema yields an
    /// EMPTY schema (accepts anything) instead of a half-enforced one.
    fn parse(v: &serde_json::Value) -> JsonSchema {
        let mut out = JsonSchema::default();
        let Some(obj) = v.as_object() else {
            return out;
        };
        match obj.get("type") {
            Some(serde_json::Value::String(s)) => {
                if let Some(t) = SchemaType::parse(s) {
                    out.types.push(t);
                }
            }
            Some(serde_json::Value::Array(list)) => {
                for item in list {
                    if let Some(s) = item.as_str() {
                        if let Some(t) = SchemaType::parse(s) {
                            out.types.push(t);
                        }
                    }
                }
            }
            _ => {}
        }
        if let Some(serde_json::Value::Array(req)) = obj.get("required") {
            for name in req {
                if let Some(s) = name.as_str() {
                    out.required.push(s.to_string());
                }
            }
        }
        if let Some(serde_json::Value::Object(props)) = obj.get("properties") {
            for (name, sub) in props {
                out.properties.push((name.clone(), JsonSchema::parse(sub)));
            }
        }
        if let Some(it) = obj.get("items") {
            out.items = Some(Box::new(JsonSchema::parse(it)));
        }
        if let Some(serde_json::Value::Array(vals)) = obj.get("enum") {
            out.enum_values = Some(vals.clone());
        }
        if let Some(b) = obj.get("additionalProperties").and_then(|b| b.as_bool()) {
            out.additional_properties = Some(b);
        }
        out
    }

    /// The expected type(s) as one string, for the -32602 message.
    fn type_label(&self) -> String {
        if self.types.is_empty() {
            "any".to_string()
        } else {
            self.types
                .iter()
                .map(|t| t.name())
                .collect::<Vec<_>>()
                .join("|")
        }
    }

    /// Validate from the root (`arguments`); returns the FIRST violation —
    /// one -32602 that names one field is what a caller can act on.
    fn validate(&self, value: &serde_json::Value) -> Option<SchemaViolation> {
        let mut out: Vec<SchemaViolation> = Vec::new();
        self.validate_at(value, "", &mut out);
        out.into_iter().next()
    }

    fn validate_at(&self, value: &serde_json::Value, path: &str, out: &mut Vec<SchemaViolation>) {
        if !out.is_empty() {
            return;
        }
        if !self.types.is_empty() && !self.types.iter().any(|t| t.accepts(value)) {
            out.push(SchemaViolation {
                field: path_label(path),
                expected: self.type_label(),
                actual: json_type_name(value).to_string(),
                reason: "wrong_type",
            });
            return;
        }
        if let Some(vals) = &self.enum_values {
            if !vals.iter().any(|e| e == value) {
                out.push(SchemaViolation {
                    field: path_label(path),
                    expected: serde_json::Value::Array(vals.clone()).to_string(),
                    actual: value.to_string(),
                    reason: "enum",
                });
                return;
            }
        }
        if let Some(obj) = value.as_object() {
            for name in &self.required {
                if !obj.contains_key(name) {
                    let expected = self
                        .properties
                        .iter()
                        .find(|(k, _)| k == name)
                        .map(|(_, s)| s.type_label())
                        .unwrap_or_else(|| "any".to_string());
                    out.push(SchemaViolation {
                        field: child_path(path, name),
                        expected,
                        actual: "missing".to_string(),
                        reason: "missing_required",
                    });
                    return;
                }
            }
            for (name, sub) in &self.properties {
                if let Some(v) = obj.get(name) {
                    sub.validate_at(v, &child_path(path, name), out);
                    if !out.is_empty() {
                        return;
                    }
                }
            }
            if self.additional_properties == Some(false) {
                for name in obj.keys() {
                    if !self.properties.iter().any(|(k, _)| k == name) {
                        out.push(SchemaViolation {
                            field: child_path(path, name),
                            expected: "no additional property".to_string(),
                            actual: obj
                                .get(name)
                                .map(json_type_name)
                                .unwrap_or("value")
                                .to_string(),
                            reason: "additional_property",
                        });
                        return;
                    }
                }
            }
        }
        if let Some(items) = &self.items {
            if let Some(arr) = value.as_array() {
                for (i, v) in arr.iter().enumerate() {
                    items.validate_at(v, &format!("{path}[{i}]"), out);
                    if !out.is_empty() {
                        return;
                    }
                }
            }
        }
    }
}

/// Field label for a schema path: the root object is `arguments`.
fn path_label(path: &str) -> String {
    if path.is_empty() {
        "arguments".to_string()
    } else {
        path.to_string()
    }
}

fn child_path(path: &str, name: &str) -> String {
    if path.is_empty() {
        name.to_string()
    } else {
        format!("{path}.{name}")
    }
}

/// The -32602 response for a schema violation: the message names the field
/// and BOTH types; `data` carries the same facts machine-readably.
fn mcp_schema_violation_cstr(req_id: i32, v: &SchemaViolation) -> CString {
    let msg = match v.reason {
        "missing_required" => format!(
            "Invalid params: missing required field '{}' (expected {})",
            v.field, v.expected
        ),
        "enum" => format!(
            "Invalid params: field '{}' must be one of {} (got {})",
            v.field, v.expected, v.actual
        ),
        "additional_property" => format!("Invalid params: field '{}' is not allowed", v.field),
        _ => format!(
            "Invalid params: field '{}' expects {} but got {}",
            v.field, v.expected, v.actual
        ),
    };
    let data = serde_json::json!({
        "field": v.field,
        "expected": v.expected,
        "actual": v.actual,
        "reason": v.reason,
    });
    jsonrpc_error_data_cstr(req_id, -32602, &msg, &data)
}

struct McpTool {
    name: Vec<u8>,        /* up to 127 bytes (C: char[128]) */
    description: CString, /* heap — unbounded */
    /* H-10: ONE source for the advertised and the enforced schema. The
     * registered value is what `tools/list` advertises verbatim; `schema` is
     * its parsed projection, used by `tools/call`. Both are built once, at
     * registration, from the same JS value — they cannot drift. */
    schema_json: serde_json::Value,
    schema: JsonSchema,
    handler: JSValue, /* JS async function */
}

struct McpResource {
    uri: String,
    name: String,
    mime: String,
    handler: JSValue,
}

struct McpPrompt {
    name: String,
    description: String,
    handler: JSValue,
}

struct McpServer {
    ctx: *mut JSContext,
    self_val: JSValue,
    /* While started, libuv holds only a raw pointer to this Box: a server
     * created inside a bundle factory loses its last JS reference when the
     * factory returns and the GC would free it under the stdin handle. A
     * dup'd anchor is an external root until stop() (same as http_server). */
    anchor: JSValue,
    /* MC-051 (AUDIT-2026-11-08): the identity the caller gave
     * sofuu.mcp.serve({name, version}) — mirrored verbatim in the
     * initialize result's serverInfo. Defaults preserved when omitted. */
    name: String,
    version: String,
    tools: Vec<McpTool>,
    tool_count: usize,
    /* M3 (2026-10-23): resources/prompts + lifecycle flags. */
    resources: Vec<McpResource>,
    prompts: Vec<McpPrompt>,
    started: c_int,

    stdin_pipe: *mut UvPipe,
    stdout_pipe: *mut UvPipe,

    read_buf: LineBuf,
    read_len: usize,
}

unsafe extern "C" fn mcp_server_finalizer(rt: *mut qjs::JSRuntime, val: JSValue) {
    let srv = qjs::JS_GetOpaque(val, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
    if srv.is_null() {
        return;
    }
    #[cfg(test)]
    TEST_MCP_SERVER_FREES.fetch_add(1, Ordering::Relaxed);
    for tool in (*srv).tools.iter() {
        /* handlers were dup'd with JS_DupValue — free them using the runtime */
        qjs::sofuu_js_free_value_rt(rt, tool.handler);
    }
    for res in (*srv).resources.iter() {
        qjs::sofuu_js_free_value_rt(rt, res.handler);
    }
    for pr in (*srv).prompts.iter() {
        qjs::sofuu_js_free_value_rt(rt, pr.handler);
    }
    if !qjs::is_undefined((*srv).anchor) {
        qjs::sofuu_js_free_value_rt(rt, (*srv).anchor);
    }
    drop(Box::from_raw(srv));
}

unsafe fn mcp_server_write_str(srv: *mut McpServer, msg: &[u8]) {
    write_str_dup((*srv).stdout_pipe as *mut UvStream, msg);
}

/// Recover the server from a settle-callback's data[1] slot. The old code
/// stored the raw `*mut McpServer` as an int64 — but the finalizer frees the
/// Box unconditionally, so a GC'd server between `.then` attach and settle
/// made every later read of data[1] a use-after-free (P1-7). data[1] is now
/// the server's own JSValue (GC-marked in C-function data, quickjs.c:1485),
/// keeping the object — and its Box — alive while the reaction lives; a
/// non-object slot recovers to null and the response is reported lost.
///
/// # Safety
/// `data` must point at the C-function's 2-entry data array (or be null).
unsafe fn mcp_tool_data_server(data: *mut JSValue) -> *mut McpServer {
    if data.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: data points at the C-function data array.
    let v = *data.add(1);
    if !qjs::is_object(v) {
        return ptr::null_mut();
    }
    let srv = qjs::JS_GetOpaque(v, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
    if srv.is_null() {
        return ptr::null_mut();
    }
    srv
}

/// Shared tail for both settle callbacks: write through the server's stdout
/// pipe while the server object is reachable, else say where it went.
unsafe fn mcp_tool_write_response(srv: *mut McpServer, resp: &[u8]) {
    if !srv.is_null() {
        mcp_server_write_str(srv, resp);
    } else {
        eprintln!("[sofuu mcp] async tool response lost (no server)");
    }
}

/// Callback for resolving async tool handlers. data[0] = req_id (int32),
/// data[1] = the server's JSValue — captured at JS_NewCFunctionData time so
/// the response is written through the server's own stdout pipe.
unsafe extern "C" fn mcp_tool_then_cb(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    argv: *const JSValueConst,
    _magic: c_int,
    data: *mut JSValue,
) -> JSValue {
    let mut req_id: i32 = -1;
    qjs::JS_ToInt32(ctx, &mut req_id, *data);
    let srv = mcp_tool_data_server(data);

    /* M3: async successes get the same body builder as sync ones — and the
     * builder owns the serialization: it reports a value that cannot be
     * serialized as a tool failure and takes the exception JSON.stringify
     * raised, so a failed serialization never reaches the next JS call. */
    let body = mcp_success_body(ctx, *argv);

    let resp = jsonrpc_response_cstr(req_id, &body);
    mcp_tool_write_response(srv, resp.as_bytes());

    qjs::sofuu_js_undefined()
}

/// P1-8: rejection twin of mcp_tool_then_cb. Without it a rejected handler
/// promise answered nothing — the client's pending slot (MAX_PENDING=64)
/// only frees when a response line arrives (mcp_process_line), so repeated
/// handler rejections permanently exhausted tool calls.
unsafe extern "C" fn mcp_tool_reject_cb(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    argv: *const JSValueConst,
    _magic: c_int,
    data: *mut JSValue,
) -> JSValue {
    let mut req_id: i32 = -1;
    qjs::JS_ToInt32(ctx, &mut req_id, *data);
    let srv = mcp_tool_data_server(data);
    /* M3: a rejected handler is an in-band tool failure. H-10: the reason's
     * REAL message is what the client must see. */
    let msg = mcp_value_message(ctx, *argv);
    let body = mcp_iserror_text(&msg);
    let resp = jsonrpc_response_cstr(req_id, &body);
    mcp_tool_write_response(srv, resp.as_bytes());
    qjs::sofuu_js_undefined()
}

/// The outcome of serializing a handler's return value.
///
/// `Empty` is a genuinely empty result — the value has no JSON form
/// (`undefined`, a function) — and stays a successful empty response.
/// `Unserializable` is a FAILURE (a cycle, a throwing `toJSON`, a BigInt):
/// it must never be reported as a successful empty result, or the model
/// reads "the tool produced no output" where it produced nothing at all.
enum McpPayload {
    Text(String),
    Empty,
    Unserializable(String),
}

/// Serialize a handler's return value, telling "no JSON form" apart from
/// "could not be serialized". The exception JSON.stringify may have raised is
/// taken here, so it never leaks into the next JS call.
unsafe fn mcp_payload(ctx: *mut JSContext, val: JSValue) -> McpPayload {
    let json = qjs::JS_JSONStringify(ctx, val, qjs::sofuu_js_undefined(), qjs::sofuu_js_undefined());
    if qjs::is_exception(json) {
        let msg = mcp_take_exception_message(ctx);
        return McpPayload::Unserializable(if msg.is_empty() {
            "the value could not be serialized".to_string()
        } else {
            msg
        });
    }
    if qjs::is_undefined(json) {
        qjs::sofuu_js_free_value(ctx, json);
        return McpPayload::Empty;
    }
    let s = qjs::sofuu_js_to_cstring(ctx, json);
    let out = if s.is_null() {
        String::new()
    } else {
        let text = CStr::from_ptr(s).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, s);
        text
    };
    qjs::sofuu_js_free_value(ctx, json);
    McpPayload::Text(out)
}

/// MCP tools/call result for a successful handler value.
///
/// H-10: `TextContent.text` MUST be a JSON *string*. It used to be the raw
/// `JSON.stringify` output, so an object result emitted `"text":{...}` — an
/// object where the spec requires a string. Now:
///   * object result → text = the JSON text (a string), PLUS
///     `structuredContent` = the object itself (per spec);
///   * string result → text = that string (not its quoted form);
///   * anything else → text = its JSON text (`"42"`, `"null"`, `"[1,2]"`).
///
/// A result that cannot be serialized at all is an in-band tool FAILURE, not
/// an empty success: the old path answered `"text":""` and the model read a
/// serialization error as "the tool returned nothing".
unsafe fn mcp_success_body(ctx: *mut JSContext, val: JSValue) -> String {
    match mcp_payload(ctx, val) {
        McpPayload::Unserializable(reason) => mcp_iserror_text(&format!(
            "tool result could not be serialized: {reason}"
        )),
        McpPayload::Empty => "{\"content\":[{\"type\":\"text\",\"text\":\"\"}]}".to_string(),
        McpPayload::Text(js) => {
            let parsed: serde_json::Value =
                serde_json::from_str(&js).unwrap_or(serde_json::Value::Null);
            let text = match &parsed {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let text_json = serde_json::to_string(&text).unwrap_or_else(|_| "\"\"".into());
            if parsed.is_object() {
                let structured = serde_json::to_string(&parsed).unwrap_or_else(|_| "{}".into());
                return format!(
                    "{{\"content\":[{{\"type\":\"text\",\"text\":{text_json}}}],\"structuredContent\":{structured}}}"
                );
            }
            format!("{{\"content\":[{{\"type\":\"text\",\"text\":{text_json}}}]}}")
        }
    }
}

/// M3: a TOOL failure is in-band (`isError:true` with content), never a
/// JSON-RPC error — the model must see it as a tool result. H-10: `text` is
/// the handler's OWN message (a string), not the old placeholder.
fn mcp_iserror_text(msg: &str) -> String {
    let esc = serde_json::to_string(msg).unwrap_or_else(|_| "\"tool error\"".into());
    format!("{{\"content\":[{{\"type\":\"text\",\"text\":{esc}}}],\"isError\":true}}")
}

/// The message a thrown/rejected JS value carries: `err.message` when the
/// value is Error-like, else `String(value)`. Shared by the synchronous
/// throw path and the async rejection path so both report the handler's own
/// words (H-10 — the old code answered the literal "handler threw" and sent
/// the real text to stderr only).
unsafe fn mcp_value_message(ctx: *mut JSContext, val: JSValueConst) -> String {
    if qjs::is_undefined(val) || qjs::is_null(val) {
        return "tool handler failed".to_string();
    }
    let mv = qjs::sofuu_js_get_property_str(ctx, val, c"message".as_ptr());
    let mut out = String::new();
    if qjs::sofuu_js_is_string(mv) != 0 {
        let p = qjs::sofuu_js_to_cstring(ctx, mv);
        if !p.is_null() {
            out = CStr::from_ptr(p).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, p);
        }
    }
    qjs::sofuu_js_free_value(ctx, mv);
    if out.is_empty() {
        let p = qjs::sofuu_js_to_cstring(ctx, val);
        if !p.is_null() {
            out = CStr::from_ptr(p).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, p);
        }
    }
    if out.is_empty() {
        "tool handler failed".to_string()
    } else {
        out
    }
}

/// Take (and CLEAR) the pending exception, returning its message — a
/// pending exception left behind would poison the next allocation.
unsafe fn mcp_take_exception_message(ctx: *mut JSContext) -> String {
    let exc = qjs::sofuu_js_get_exception(ctx);
    let msg = mcp_value_message(ctx, exc);
    qjs::sofuu_js_free_value(ctx, exc);
    msg
}

/// Cursor is an opaque `off:<n>` string; absent = 0.
fn mcp_cursor(params: &Option<serde_json::Value>) -> usize {
    params
        .as_ref()
        .and_then(|p| p.get("cursor"))
        .and_then(|c| c.as_str())
        .and_then(|s| s.strip_prefix("off:"))
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(0)
}

fn mcp_page_start(total: usize, cursor: usize, size: usize) -> (usize, usize) {
    let start = cursor.min(total);
    (start, start.saturating_add(size).min(total))
}

/// Handle ONE JSON-RPC message and RETURN its response line.
///
/// `None` means nothing must be written: a notification, a response to a
/// request this server never sent, or malformed input (the single-message
/// path keeps the pre-existing "garbage gets no reply" behavior; the batch
/// path in `mcp_server_handle_batch` answers a non-object element with
/// -32600). Async tool handlers answer later through `mcp_tool_write_response`
/// when their promise settles, so they contribute nothing here.
unsafe fn mcp_server_handle_message(srv: *mut McpServer, input: &str) -> Option<String> {
    let ctx = (*srv).ctx;
    let mut out = String::new();

    /* AGP-035: a response to a server-initiated request (no `method`, has
     * `id` plus result/error) settles the JS-side pending promise; it is
     * never treated as an inbound request. */
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(input) {
        if v.is_object() && v.get("method").is_none() && v.get("id").is_some()
            && (v.get("result").is_some() || v.get("error").is_some())
        {
            let cb = qjs::sofuu_js_get_property_str(
                ctx,
                (*srv).self_val,
                c"__onServerResponse".as_ptr(),
            );
            if qjs::JS_IsFunction(ctx, cb) != 0 {
                let id_s = v.get("id").map(|x| x.to_string()).unwrap_or_else(|| "null".into());
                let res_s = v.get("result").map(|x| x.to_string()).unwrap_or_else(|| "null".into());
                let err_s = v.get("error").map(|x| x.to_string()).unwrap_or_else(|| "null".into());
                let mk = |raw: &str| -> qjs::JSValue {
                    let cs = cstr_json(raw);
                    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
                };
                let args = [mk(&id_s), mk(&res_s), mk(&err_s)];
                let ret = qjs::JS_Call(
                    ctx,
                    cb,
                    qjs::sofuu_js_undefined(),
                    3,
                    args.as_ptr(),
                );
                if qjs::is_exception(ret) {
                    qjs::js_std_dump_error(ctx);
                }
                qjs::sofuu_js_free_value(ctx, ret);
                for a in args {
                    qjs::sofuu_js_free_value(ctx, a);
                }
            }
            qjs::sofuu_js_free_value(ctx, cb);
            return None;
        }
    }

    /* Parse inbound with the Rust jsonrpc::parse (safe serde). */
    let (req_id, method, req_params) = match crate::mcp::jsonrpc::parse(input) {
        Inbound::Request { id, method, params } => (id as i32, Some(method), params),
        _ => (0, None, None), /* notifications (and garbage) get no reply */
    };

    /* JSON-RPC notifications carry no id and MUST NOT get a response. */
    let Some(method) = method else {
        return None;
    };

    /* --- initialize (M3: negotiate the version) --- */
    if method == "initialize" {
        let client_v = req_params
            .as_ref()
            .and_then(|p| p.get("protocolVersion"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let chosen = if client_v == "2025-06-18" || client_v == "2024-11-05" {
            client_v
        } else {
            "2025-06-18"
        };
        /* MC-051: the registered name/version, not a hardcoded label. */
        let srv_name =
            serde_json::to_string(&(*srv).name).unwrap_or_else(|_| "\"sofuu-mcp\"".into());
        let srv_version =
            serde_json::to_string(&(*srv).version).unwrap_or_else(|_| "\"0.1.0\"".into());
        let result = format!(
            "{{\"protocolVersion\":\"{chosen}\",\"capabilities\":{{\"tools\":{{}},\"resources\":{{}},\"prompts\":{{}}}},\"serverInfo\":{{\"name\":{srv_name},\"version\":{srv_version}}}}}"
        );
        let resp = jsonrpc_response_cstr(req_id, &result);
        out.push_str(&resp.to_string_lossy());

    /* --- ping (M3) --- */
    } else if method == "ping" {
        let resp = jsonrpc_response_cstr(req_id, "{}");
        out.push_str(&resp.to_string_lossy());

    /* --- tools/list (paginated) --- */
    } else if method == "tools/list" {
        let tool_list: &Vec<McpTool> = &(*srv).tools;
        let total = tool_list.len();
        let (start, end) = mcp_page_start(total, mcp_cursor(&req_params), 50);
        let mut tools_json = String::from("[");
        for (n, i) in (start..end).enumerate() {
            if n > 0 {
                tools_json.push(',');
            }
            let tool = &tool_list[i];
            let name = String::from_utf8_lossy(&tool.name);
            let d = tool.description.to_string_lossy();
            /* The advertised schema is the registered value itself (the same
             * one `tools/call` validates against). */
            let sc = serde_json::to_string(&tool.schema_json).unwrap_or_else(|_| "{}".to_string());
            tools_json.push_str(&format!(
                "{{\"name\":\"{}\",\"description\":\"{}\",\"inputSchema\":{}}}",
                json_escape(&name),
                json_escape(&d),
                sc
            ));
        }
        tools_json.push(']');
        let next = if end < total {
            format!(",\"nextCursor\":\"off:{end}\"")
        } else {
            String::new()
        };
        let result = format!("{{\"tools\":{tools_json}{next}}}");
        let resp = jsonrpc_response_cstr(req_id, &result);
        out.push_str(&resp.to_string_lossy());

    /* --- resources/list + resources/read (M3; sync handlers) --- */
    } else if method == "resources/list" {
        let res_list: &Vec<McpResource> = &(*srv).resources;
        let total = res_list.len();
        let (start, end) = mcp_page_start(total, mcp_cursor(&req_params), 50);
        let mut arr = String::from("[");
        for (n, i) in (start..end).enumerate() {
            if n > 0 {
                arr.push(',');
            }
            let r = &res_list[i];
            arr.push_str(&format!(
                "{{\"uri\":\"{}\",\"name\":\"{}\",\"mimeType\":\"{}\"}}",
                json_escape(&r.uri),
                json_escape(&r.name),
                json_escape(&r.mime)
            ));
        }
        arr.push(']');
        let next = if end < total {
            format!(",\"nextCursor\":\"off:{end}\"")
        } else {
            String::new()
        };
        let result = format!("{{\"resources\":{arr}{next}}}");
        let resp = jsonrpc_response_cstr(req_id, &result);
        out.push_str(&resp.to_string_lossy());

    } else if method == "resources/read" {
        let uri = req_params
            .as_ref()
            .and_then(|p| p.get("uri"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let res_list: &Vec<McpResource> = &(*srv).resources;
        let found = res_list.iter().position(|r| r.uri == uri);
        match found {
            None => {
                let err = jsonrpc_error_cstr(req_id, -32602, "Resource not found");
                out.push_str(&err.to_string_lossy());
            }
            Some(i) => {
                let handler = res_list[i].handler;
                let mime = res_list[i].mime.clone();
                let cs = CString::new(uri.clone()).unwrap_or_default();
                let arg = qjs::sofuu_js_new_string(ctx, cs.as_ptr());
                let ret = qjs::JS_Call(ctx, handler, qjs::sofuu_js_undefined(), 1, &arg);
                qjs::sofuu_js_free_value(ctx, arg);
                if qjs::is_exception(ret) {
                    qjs::js_std_dump_error(ctx);
                    let err = jsonrpc_error_cstr(req_id, -32603, "Resource handler threw");
                    out.push_str(&err.to_string_lossy());
                } else {
                    let then_fn = qjs::sofuu_js_get_property_str(ctx, ret, c"then".as_ptr());
                    if qjs::JS_IsFunction(ctx, then_fn) != 0 {
                        /* Sync-only in this slice: say so instead of hanging. */
                        let err = jsonrpc_error_cstr(
                            req_id,
                            -32603,
                            "Async resource handlers are not supported yet",
                        );
                        out.push_str(&err.to_string_lossy());
                    } else if qjs::sofuu_js_is_string(ret) != 0 {
                        let sp = qjs::sofuu_js_to_cstring(ctx, ret);
                        let text = if sp.is_null() {
                            String::new()
                        } else {
                            let v = CStr::from_ptr(sp).to_string_lossy().into_owned();
                            qjs::sofuu_js_free_cstring(ctx, sp);
                            v
                        };
                        let body = format!(
                            "{{\"contents\":[{{\"uri\":\"{}\",\"mimeType\":\"{}\",\"text\":{}}}]}}",
                            json_escape(&uri),
                            json_escape(&mime),
                            serde_json::to_string(&text)
                                .unwrap_or_else(|_| "\"\"".into())
                        );
                        let resp = jsonrpc_response_cstr(req_id, &body);
                        out.push_str(&resp.to_string_lossy());
                    } else {
                        /* A handler result that cannot be serialized is a
                         * failure, not an empty resource: the old path
                         * answered `{"contents":[]}` and the client read a
                         * serialization error as "the resource is empty". */
                        match mcp_payload(ctx, ret) {
                            McpPayload::Unserializable(reason) => {
                                let err = jsonrpc_error_cstr(
                                    req_id,
                                    -32603,
                                    &format!(
                                        "Resource handler result could not be serialized: {reason}"
                                    ),
                                );
                                out.push_str(&err.to_string_lossy());
                            }
                            McpPayload::Empty => {
                                let resp = jsonrpc_response_cstr(req_id, "{\"contents\":[]}");
                                out.push_str(&resp.to_string_lossy());
                            }
                            McpPayload::Text(j) => {
                                let body = format!("{{\"contents\":{j}}}");
                                let resp = jsonrpc_response_cstr(req_id, &body);
                                out.push_str(&resp.to_string_lossy());
                            }
                        }
                    }
                    qjs::sofuu_js_free_value(ctx, then_fn);
                }
                qjs::sofuu_js_free_value(ctx, ret);
            }
        }

    /* --- prompts/list + prompts/get (M3; sync handlers) --- */
    } else if method == "prompts/list" {
        let prompt_list: &Vec<McpPrompt> = &(*srv).prompts;
        let total = prompt_list.len();
        let (start, end) = mcp_page_start(total, mcp_cursor(&req_params), 50);
        let mut arr = String::from("[");
        for (n, i) in (start..end).enumerate() {
            if n > 0 {
                arr.push(',');
            }
            let p = &prompt_list[i];
            arr.push_str(&format!(
                "{{\"name\":\"{}\",\"description\":\"{}\"}}",
                json_escape(&p.name),
                json_escape(&p.description)
            ));
        }
        arr.push(']');
        let next = if end < total {
            format!(",\"nextCursor\":\"off:{end}\"")
        } else {
            String::new()
        };
        let result = format!("{{\"prompts\":{arr}{next}}}");
        let resp = jsonrpc_response_cstr(req_id, &result);
        out.push_str(&resp.to_string_lossy());

    } else if method == "prompts/get" {
        let pname = req_params
            .as_ref()
            .and_then(|p| p.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let prompt_list: &Vec<McpPrompt> = &(*srv).prompts;
        let found = prompt_list.iter().position(|p| p.name == pname);
        match found {
            None => {
                let err = jsonrpc_error_cstr(req_id, -32602, "Prompt not found");
                out.push_str(&err.to_string_lossy());
            }
            Some(i) => {
                let handler = prompt_list[i].handler;
                let desc = prompt_list[i].description.clone();
                let args_val = req_params
                    .as_ref()
                    .and_then(|p| p.get("arguments"))
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                let ac = cstr_json(&args_val.to_string());
                let mut arg = qjs::JS_ParseJSON(
                    ctx,
                    ac.as_ptr(),
                    ac.as_bytes().len(),
                    c"<prompt-args>".as_ptr(),
                );
                if qjs::is_exception(arg) {
                    qjs::sofuu_js_get_exception(ctx);
                    arg = qjs::sofuu_js_new_object(ctx);
                }
                let ret = qjs::JS_Call(ctx, handler, qjs::sofuu_js_undefined(), 1, &arg);
                qjs::sofuu_js_free_value(ctx, arg);
                if qjs::is_exception(ret) {
                    qjs::js_std_dump_error(ctx);
                    let err = jsonrpc_error_cstr(req_id, -32603, "Prompt handler threw");
                    out.push_str(&err.to_string_lossy());
                } else {
                    let then_fn = qjs::sofuu_js_get_property_str(ctx, ret, c"then".as_ptr());
                    if qjs::JS_IsFunction(ctx, then_fn) != 0 {
                        let err = jsonrpc_error_cstr(
                            req_id,
                            -32603,
                            "Async prompt handlers are not supported yet",
                        );
                        out.push_str(&err.to_string_lossy());
                    } else {
                        let text: Option<String> = if qjs::sofuu_js_is_string(ret) != 0 {
                            let sp = qjs::sofuu_js_to_cstring(ctx, ret);
                            let v = if sp.is_null() {
                                String::new()
                            } else {
                                let out = CStr::from_ptr(sp).to_string_lossy().into_owned();
                                qjs::sofuu_js_free_cstring(ctx, sp);
                                out
                            };
                            Some(v)
                        } else {
                            match mcp_payload(ctx, ret) {
                                /* A prompt that cannot be serialized is an
                                 * error, not an empty prompt. */
                                McpPayload::Unserializable(reason) => {
                                    let err = jsonrpc_error_cstr(
                                        req_id,
                                        -32603,
                                        &format!(
                                            "Prompt handler result could not be serialized: {reason}"
                                        ),
                                    );
                                    out.push_str(&err.to_string_lossy());
                                    None
                                }
                                McpPayload::Empty => Some(String::new()),
                                McpPayload::Text(j) => Some(j),
                            }
                        };
                        if let Some(text) = text {
                            let body = format!(
                                "{{\"description\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":{{\"type\":\"text\",\"text\":{}}}}}]}}",
                                json_escape(&desc),
                                serde_json::to_string(&text).unwrap_or_else(|_| "\"\"".into())
                            );
                            let resp = jsonrpc_response_cstr(req_id, &body);
                            out.push_str(&resp.to_string_lossy());
                        }
                    }
                    qjs::sofuu_js_free_value(ctx, then_fn);
                }
                qjs::sofuu_js_free_value(ctx, ret);
            }
        }

    /* --- tools/call (M3: tool failures are in-band isError) --- */
    } else if method == "tools/call" {
        for (point, rpc_code) in [
            ("tool.invalid", -32602),
            ("tool.denied", MCP_ERR_POLICY_DENIED),
            ("tool.timeout", MCP_ERR_TIMEOUT),
        ] {
            if let Some(fault) = crate::rt::fault_inject::take_boundary(point) {
                let data = serde_json::json!({"code":fault.code});
                return Some(jsonrpc_error_data_cstr(req_id, rpc_code, &fault.message, &data)
                    .to_string_lossy().into_owned());
            }
        }
        /* H-10: `params.name` must name a registered tool and its
         * `arguments` must satisfy that tool's inputSchema BEFORE anything
         * is dispatched. The old code ran whatever arrived (`echo {}` with
         * the required `message` missing, `add {a:"forty"}` concatenating)
         * and never emitted -32602 at all. */
        let toolname = req_params
            .as_ref()
            .and_then(|p| p.get("name"))
            .and_then(|n| n.as_str())
            .map(|s| s.to_string());
        let args_value = req_params
            .as_ref()
            .and_then(|p| p.get("arguments"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));

        /* Find the tool */
        let mut tool: Option<usize> = None;
        if let Some(name) = &toolname {
            for (i, t) in (*srv).tools.iter().enumerate() {
                if String::from_utf8_lossy(&t.name) == name.as_str() {
                    tool = Some(i);
                    break;
                }
            }
        }

        match tool {
            None => {
                /* Protocol: an unknown TOOL is "invalid params" (-32602) —
                 * the METHOD (`tools/call`) exists. -32601 stays reserved
                 * for an unknown method (see the else branch below). */
                let msg = match &toolname {
                    Some(n) => format!("Invalid params: unknown tool '{n}'"),
                    None => "Invalid params: tools/call requires params.name (string)".to_string(),
                };
                let data = serde_json::json!({
                    "field": "name",
                    "expected": "a registered tool name",
                    "actual": toolname.clone().unwrap_or_default(),
                    "reason": "unknown_tool",
                });
                let err = jsonrpc_error_data_cstr(req_id, -32602, &msg, &data);
                out.push_str(&err.to_string_lossy());
            }
            Some(ti) => {
                /* Validate against the SAME schema tools/list advertises. A
                 * handler never runs with invalid params. */
                // `&*srv` is written out explicitly: an implicit autoref of a
                // raw-pointer deref is denied by rustc (implicit_autorefs).
                let violation = (&*srv).tools[ti].schema.validate(&args_value);
                if let Some(v) = violation {
                    let err = mcp_schema_violation_cstr(req_id, &v);
                    out.push_str(&err.to_string_lossy());
                } else {
                    /* Parse the (validated) arguments into a JS object. */
                    let arg_text =
                        serde_json::to_string(&args_value).unwrap_or_else(|_| "{}".to_string());
                    let ac = cstr_json(&arg_text);
                    let parsed = qjs::JS_ParseJSON(
                        ctx,
                        ac.as_ptr(),
                        ac.as_bytes().len(),
                        c"<mcp-args>".as_ptr(),
                    );
                    let js_args = if qjs::is_exception(parsed) {
                        /* Clear the pending exception before allocating. */
                        qjs::sofuu_js_get_exception(ctx);
                        qjs::sofuu_js_new_object(ctx)
                    } else {
                        parsed
                    };

                    /* Call the JS handler and handle both sync and async results */
                    let handler = (&*srv).tools[ti].handler;
                    let ret = qjs::JS_Call(ctx, handler, qjs::sofuu_js_undefined(), 1, &js_args);
                    qjs::sofuu_js_free_value(ctx, js_args);

                    if qjs::is_exception(ret) {
                        /* H-10: the handler's REAL message goes to the
                         * client. The old code answered the literal
                         * "handler threw" and let the message reach only
                         * the server's stderr. */
                        let msg = mcp_take_exception_message(ctx);
                        eprintln!(
                            "[sofuu mcp] tool '{}' threw: {}",
                            toolname.clone().unwrap_or_default(),
                            msg
                        );
                        let body = mcp_iserror_text(&msg);
                        let resp = jsonrpc_response_cstr(req_id, &body);
                        out.push_str(&resp.to_string_lossy());
                    } else {
                        /* Check if the return value is a Promise by testing for
                         * a callable .then property. */
                        let then_fn = qjs::sofuu_js_get_property_str(ctx, ret, c"then".as_ptr());
                        let is_promise = qjs::JS_IsFunction(ctx, then_fn) != 0;
                        qjs::sofuu_js_free_value(ctx, then_fn);

                        if is_promise {
                            let js_id = qjs::sofuu_js_new_int32(ctx, req_id);
                            let js_srv = qjs::sofuu_js_dup_value(ctx, (*srv).self_val);
                            let mut data_arr: [JSValue; 2] = [js_id, js_srv];

                            let then_ok =
                                qjs::JS_NewCFunctionData(ctx, mcp_tool_then_cb, 1, 0, 2, data_arr.as_mut_ptr());
                            let then_err =
                                qjs::JS_NewCFunctionData(ctx, mcp_tool_reject_cb, 1, 0, 2, data_arr.as_mut_ptr());

                            let handlers: [JSValueConst; 2] = [then_ok, then_err];
                            let ret2 = qjs::JS_Call(ctx, then_fn, ret, 2, handlers.as_ptr());
                            if qjs::is_exception(ret2) {
                                let msg = mcp_take_exception_message(ctx);
                                eprintln!("[sofuu mcp] tool promise chain failed: {}", msg);
                                let err = jsonrpc_error_cstr(req_id, -32603, "Internal error in promise chain");
                                out.push_str(&err.to_string_lossy());
                            }

                            qjs::sofuu_js_free_value(ctx, then_err);
                            qjs::sofuu_js_free_value(ctx, then_ok);
                            qjs::sofuu_js_free_value(ctx, ret2);
                            qjs::sofuu_js_free_value(ctx, data_arr[1]);
                            qjs::sofuu_js_free_value(ctx, data_arr[0]);

                            sofuu_flush_jobs(ctx);
                        } else {
                            let body = mcp_success_body(ctx, ret);
                            let resp = jsonrpc_response_cstr(req_id, &body);
                            out.push_str(&resp.to_string_lossy());
                        }

                        qjs::sofuu_js_free_value(ctx, ret);
                    }
                }
            }
        }

    /* --- unknown method --- */
    } else {
        let err = jsonrpc_error_cstr(req_id, -32601, "Method not found");
        out.push_str(&err.to_string_lossy());
    }

    /* NOTE: no sofuu_flush_jobs here — inside a libuv read callback; the
     * loop pumps jobs after uv_run. */

    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// MC-062 (AUDIT-2026-11-08): answer a JSON-RPC 2.0 batch array with ONE
/// batch array, preserving each element's id. A notification element adds no
/// response element (JSON-RPC 2.0 §6), and a batch of nothing but
/// notifications gets no response at all. Async tool handlers still answer
/// when their promise settles (a separate frame — the batch array carries
/// only the responses this call produced).
unsafe fn mcp_server_handle_batch(srv: *mut McpServer, input: &str) {
    let parsed: serde_json::Value = match serde_json::from_str(input.trim()) {
        Ok(v) => v,
        Err(_) => {
            let err = jsonrpc_error_cstr(0, -32700, "Parse error");
            mcp_server_write_str(srv, err.as_bytes());
            return;
        }
    };
    let Some(items) = parsed.as_array() else {
        return;
    };
    if items.is_empty() {
        let line = invalid_request_body("empty batch");
        mcp_server_write_str(srv, line.as_bytes());
        return;
    }
    let mut parts: Vec<String> = Vec::new();
    for item in items {
        if !item.is_object() {
            parts.push(
                invalid_request_body("batch element is not an object")
                    .trim_end_matches('\n')
                    .to_string(),
            );
            continue;
        }
        if let Some(resp) = mcp_server_handle_message(srv, &item.to_string()) {
            parts.push(resp.trim_end_matches(['\r', '\n']).to_string());
        }
    }
    if parts.is_empty() {
        return; /* every element was a notification: no response at all */
    }
    let mut out = String::with_capacity(2 + parts.iter().map(|p| p.len() + 1).sum::<usize>());
    out.push('[');
    out.push_str(&parts.join(","));
    out.push_str("]\n");
    mcp_server_write_str(srv, out.as_bytes());
}

/// The `-32600 Invalid Request` element for a batch member that is not a
/// JSON-RPC message at all. Its id must be null (there is no id to echo).
fn invalid_request_body(reason: &str) -> String {
    let v = serde_json::json!({
        "jsonrpc": "2.0",
        "id": serde_json::Value::Null,
        "error": { "code": -32600, "message": format!("Invalid Request: {reason}") },
    });
    let mut s = serde_json::to_string(&v).unwrap_or_else(|_| {
        "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32600,\"message\":\"Invalid Request\"}}"
            .to_string()
    });
    s.push('\n');
    s
}

/// Route ONE inbound line: a single JSON-RPC message, or a batch array.
unsafe fn mcp_server_handle_request(srv: *mut McpServer, line: &[u8]) {
    let Ok(input) = std::str::from_utf8(line) else {
        return;
    };
    /* A batch is one line beginning with '['; everything else is the
     * single-message path this function has always been. */
    if input.trim_start().starts_with('[') {
        mcp_server_handle_batch(srv, input);
        return;
    }
    if let Some(resp) = mcp_server_handle_message(srv, input) {
        mcp_server_write_str(srv, resp.as_bytes());
    }
}

/// Escape `"` and `\` inside a JSON string body (the tools/list appender —
/// C only escaped quotes for names; keep the same shape).
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out
}

/// # Safety
/// Invoked by libuv for an `McpServer` stdin pipe with `buf` from `mcp_server_on_alloc`.
unsafe extern "C" fn mcp_server_on_read(stream: *mut UvStream, nread: isize, buf: *const uv::UvBuf) {
    // SAFETY: stdin pipe's data set at start().
    let srv = *(stream as *mut *mut McpServer);

    if !srv.is_null() && nread > 0 && !buf.is_null() && !(*buf).base.is_null() {
        let chunk = std::slice::from_raw_parts((*buf).base as *const u8, nread as usize);
        let s = &mut *srv;
        if !reserve_line_buf(&mut s.read_buf, s.read_len, chunk.len()) {
            /* MC-019: the same ceiling on the serving side. Answer with a
             * JSON-RPC error frame, then stop reading this stdin. */
            s.read_len = 0;
            uv::uv_read_stop(stream);
            let msg = format!(
                "MCP payload too large (E_MCP_PAYLOAD_TOO_LARGE): a single request \
                 exceeded {MCP_MAX_LINE} bytes"
            );
            let frame = jsonrpc_error_cstr(0, MCP_ERR_PAYLOAD_TOO_LARGE, &msg);
            mcp_server_write_str(srv, frame.as_bytes());
            if !buf.is_null() && !(*buf).base.is_null() {
                libc::free((*buf).base as *mut c_void);
            }
            return;
        }
        s.read_buf[s.read_len..s.read_len + chunk.len()].copy_from_slice(chunk);
        s.read_len += chunk.len();

        let mut head = 0usize;
        while let Some(nl) = s.read_buf[head..s.read_len]
            .iter()
            .position(|&b| b == b'\n')
        {
            let nl = head + nl;
            let mut end = nl;
            if end > head && s.read_buf[end - 1] == b'\r' {
                end -= 1;
            }
            if end > head {
                mcp_server_handle_request(srv, &s.read_buf[head..end]);
            }
            head = nl + 1;
        }

        let remaining = s.read_len - head;
        s.read_buf.copy_within(head..s.read_len, 0);
        s.read_len = remaining;
        maybe_shrink_line_buf(&mut s.read_buf, s.read_len);
    }

    if !(*buf).base.is_null() {
        libc::free((*buf).base as *mut c_void);
    }
}

/// # Safety
/// Invoked by libuv; `buf` must be a valid writable `UvBuf`.
unsafe extern "C" fn mcp_server_on_alloc(_h: *mut UvHandle, sz: usize, buf: *mut uv::UvBuf) {
    (*buf).base = libc::malloc(sz) as *mut c_char;
    (*buf).len = if (*buf).base.is_null() { 0 } else { sz };
}

// ── JS: server.tool(name, { description, schema }, handler) ─────────

/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_server_tool(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let srv = qjs::JS_GetOpaque(this_val, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
    if srv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPServer".as_ptr());
    }
    if argc < 3 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"tool: name, opts, handler required".as_ptr());
    }
    if (*srv).tool_count >= MAX_TOOLS {
        return qjs::JS_ThrowRangeError(ctx, c"Too many tools".as_ptr());
    }

    let name_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
    if name_ptr.is_null() {
        return qjs::sofuu_js_exception();
    }
    let mut name = CStr::from_ptr(name_ptr).to_bytes().to_vec();
    name.truncate(127);
    qjs::sofuu_js_free_cstring(ctx, name_ptr);

    let mut description: CString = CString::new("").unwrap_or_default();
    /* H-10: the schema below is BOTH advertised (tools/list) and enforced
     * (tools/call). `{}` — the default for a schema-less tool — accepts any
     * arguments, which is the old permissive behavior for those tools. */
    let mut schema_value: serde_json::Value = serde_json::json!({});

    /* opts: { description, schema } */
    if qjs::is_object(*argv.add(1)) {
        let desc = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"description".as_ptr());
        if !qjs::is_undefined(desc) {
            let d = qjs::sofuu_js_to_cstring(ctx, desc);
            if !d.is_null() {
                description = CString::new(CStr::from_ptr(d).to_bytes()).unwrap_or_default();
                qjs::sofuu_js_free_cstring(ctx, d);
            }
        }
        qjs::sofuu_js_free_value(ctx, desc);

        let schema = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"schema".as_ptr());
        if !qjs::is_undefined(schema) {
            let json = qjs::JS_JSONStringify(ctx, schema, qjs::sofuu_js_undefined(), qjs::sofuu_js_undefined());
            if !qjs::is_exception(json) {
                let s = qjs::sofuu_js_to_cstring(ctx, json);
                if !s.is_null() {
                    let text = CStr::from_ptr(s).to_string_lossy().into_owned();
                    qjs::sofuu_js_free_cstring(ctx, s);
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                        if v.is_object() {
                            schema_value = v;
                        }
                    }
                }
                qjs::sofuu_js_free_value(ctx, json);
            } else {
                /* A schema that cannot be stringified (cycle, throwing
                 * toJSON) must not leave an exception pending for the next
                 * JS call to trip over. */
                qjs::sofuu_js_get_exception(ctx);
            }
        }
        qjs::sofuu_js_free_value(ctx, schema);
    }

    if qjs::JS_IsFunction(ctx, *argv.add(2)) == 0 {
        return qjs::JS_ThrowTypeError(ctx, c"tool: handler must be a function".as_ptr());
    }
    let handler = qjs::sofuu_js_dup_value(ctx, *argv.add(2));
    /* The validator is parsed from the very value tools/list advertises. */
    let validator = JsonSchema::parse(&schema_value);
    (*srv).tools.push(McpTool {
        name,
        description,
        schema_json: schema_value,
        schema: validator,
        handler,
    });
    (*srv).tool_count += 1;
    /* MC-066 (AUDIT-2026-11-08): a tool registered after the server started
     * is ANNOUNCED. The old condition also required that the client had
     * already called tools/list, so a post-start registration before the
     * first list changed the inventory silently. */
    if (*srv).started != 0 {
        let note = jsonrpc_notify_cstr("notifications/tools/list_changed", None);
        mcp_server_write_str(srv, note.as_bytes());
    }

    qjs::sofuu_js_undefined()
}

// ── JS: server.resource(uri, { name, mimeType }, handler) ───────────

/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_server_resource(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let srv = qjs::JS_GetOpaque(this_val, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
    if srv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPServer".as_ptr());
    }
    if argc < 3 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"resource: uri, opts, handler required".as_ptr());
    }
    if (*srv).resources.len() >= 512 {
        return qjs::JS_ThrowRangeError(ctx, c"Too many resources".as_ptr());
    }
    let uri_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
    if uri_ptr.is_null() {
        return qjs::sofuu_js_exception();
    }
    let uri = CStr::from_ptr(uri_ptr).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, uri_ptr);
    let mut name = uri.clone();
    let mut mime = String::from("text/plain");
    if qjs::is_object(*argv.add(1)) {
        let nv = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"name".as_ptr());
        if qjs::sofuu_js_is_string(nv) != 0 {
            let p = qjs::sofuu_js_to_cstring(ctx, nv);
            if !p.is_null() {
                name = CStr::from_ptr(p).to_string_lossy().into_owned();
                qjs::sofuu_js_free_cstring(ctx, p);
            }
        }
        qjs::sofuu_js_free_value(ctx, nv);
        let mv = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"mimeType".as_ptr());
        if qjs::sofuu_js_is_string(mv) != 0 {
            let p = qjs::sofuu_js_to_cstring(ctx, mv);
            if !p.is_null() {
                mime = CStr::from_ptr(p).to_string_lossy().into_owned();
                qjs::sofuu_js_free_cstring(ctx, p);
            }
        }
        qjs::sofuu_js_free_value(ctx, mv);
    }
    if qjs::JS_IsFunction(ctx, *argv.add(2)) == 0 {
        return qjs::JS_ThrowTypeError(ctx, c"resource: handler must be a function".as_ptr());
    }
    let handler = qjs::sofuu_js_dup_value(ctx, *argv.add(2));
    (*srv).resources.push(McpResource { uri, name, mime, handler });
    qjs::sofuu_js_undefined()
}

// ── JS: server.prompt(name, { description }, handler) ───────────────

/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_server_prompt(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let srv = qjs::JS_GetOpaque(this_val, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
    if srv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPServer".as_ptr());
    }
    if argc < 3 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"prompt: name, opts, handler required".as_ptr());
    }
    if (*srv).prompts.len() >= 512 {
        return qjs::JS_ThrowRangeError(ctx, c"Too many prompts".as_ptr());
    }
    let name_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
    if name_ptr.is_null() {
        return qjs::sofuu_js_exception();
    }
    let name = CStr::from_ptr(name_ptr).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, name_ptr);
    let mut description = String::new();
    if qjs::is_object(*argv.add(1)) {
        let dv = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"description".as_ptr());
        if qjs::sofuu_js_is_string(dv) != 0 {
            let p = qjs::sofuu_js_to_cstring(ctx, dv);
            if !p.is_null() {
                description = CStr::from_ptr(p).to_string_lossy().into_owned();
                qjs::sofuu_js_free_cstring(ctx, p);
            }
        }
        qjs::sofuu_js_free_value(ctx, dv);
    }
    if qjs::JS_IsFunction(ctx, *argv.add(2)) == 0 {
        return qjs::JS_ThrowTypeError(ctx, c"prompt: handler must be a function".as_ptr());
    }
    let handler = qjs::sofuu_js_dup_value(ctx, *argv.add(2));
    (*srv).prompts.push(McpPrompt { name, description, handler });
    qjs::sofuu_js_undefined()
}

// ── JS: server.start() — begins listening on stdio ──────────────────

unsafe extern "C" fn js_server_start(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let srv = qjs::JS_GetOpaque(this_val, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
    if srv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPServer".as_ptr());
    }
    if qjs::is_undefined((*srv).anchor) {
        (*srv).anchor = qjs::sofuu_js_dup_value(ctx, this_val);
    }

    let loop_ = sofuu_loop_get();
    let stdin_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    let stdout_pipe = libc::malloc(uv::sofuu_uv_pipe_size()) as *mut UvPipe;
    if stdin_pipe.is_null() || stdout_pipe.is_null() {
        libc::free(stdin_pipe as *mut c_void);
        libc::free(stdout_pipe as *mut c_void);
        return qjs::JS_ThrowTypeError(ctx, c"mcp server start: out of memory".as_ptr());
    }
    (*srv).stdin_pipe = stdin_pipe;
    (*srv).stdout_pipe = stdout_pipe;
    uv::uv_pipe_init(loop_, stdin_pipe, 0);
    uv::uv_pipe_init(loop_, stdout_pipe, 0);

    uv::uv_pipe_open(stdin_pipe, 0); /* fd 0 = stdin  */
    uv::uv_pipe_open(stdout_pipe, 1); /* fd 1 = stdout */

    *(stdin_pipe as *mut *mut McpServer) = srv;
    uv::uv_read_start(stdin_pipe as *mut UvStream, Some(mcp_server_on_alloc), Some(mcp_server_on_read));

    /* F-2: both stdio pipes are armed per-ctx (data = srv, freed by
     * free_pipe_cb) — a multi-engine teardown must close them. */
    unsafe {
        crate::rt::event_loop::track_handle((*srv).ctx, stdin_pipe as *mut UvHandle, Some(free_pipe_cb));
        crate::rt::event_loop::track_handle((*srv).ctx, stdout_pipe as *mut UvHandle, Some(free_pipe_cb));
    }

    (*srv).started = 1;
    eprintln!(
        "[sofuu mcp] server started ({} tools registered)",
        (*srv).tool_count
    );
    let _ = ctx;
    qjs::sofuu_js_undefined()
}

// ── JS: server.stop() — detach from stdio (idempotent) ──────────────

unsafe extern "C" fn js_server_stop(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let srv = qjs::JS_GetOpaque(this_val, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
    if srv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPServer".as_ptr());
    }
    if !(*srv).stdin_pipe.is_null() {
        uv::uv_read_stop((*srv).stdin_pipe as *mut UvStream);
    }
    (*srv).started = 0;
    if !qjs::is_undefined((*srv).anchor) {
        qjs::sofuu_js_free_value(ctx, (*srv).anchor);
        (*srv).anchor = qjs::sofuu_js_undefined();
    }
    qjs::sofuu_js_undefined()
}

/// AGP-035: raw JSON-RPC line writer used by the JS `server.request()` API
/// for server-initiated sampling/elicitation/roots requests over stdio.
///
/// # Safety
/// QuickJS C callback; `ctx` and `this_val` are live, and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_server_send_line(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let srv = qjs::JS_GetOpaque(this_val, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
    if srv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid MCPServer".as_ptr());
    }
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"_sendLine: a JSON string is required".as_ptr());
    }
    let ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
    if ptr.is_null() {
        return qjs::sofuu_js_exception();
    }
    let line = CStr::from_ptr(ptr).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, ptr);
    if (*srv).stdout_pipe.is_null() {
        return qjs::sofuu_js_undefined();
    }
    let mut buf = line.into_bytes();
    buf.push(b'\n');
    mcp_server_write_str(srv, &buf);
    qjs::sofuu_js_undefined()
}

thread_local! {
    static MCP_SERVER_PROTO: [qjs::JSCFunctionListEntry; 6] = [
        qjs::JSCFunctionListEntry {
            name: c"tool".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 3, cproto: 0, _pad: [0; 6], cfunc: js_server_tool },
        },
        qjs::JSCFunctionListEntry {
            name: c"start".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 0, cproto: 0, _pad: [0; 6], cfunc: js_server_start },
        },
        qjs::JSCFunctionListEntry {
            name: c"resource".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 3, cproto: 0, _pad: [0; 6], cfunc: js_server_resource },
        },
        qjs::JSCFunctionListEntry {
            name: c"prompt".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 3, cproto: 0, _pad: [0; 6], cfunc: js_server_prompt },
        },
        qjs::JSCFunctionListEntry {
            name: c"stop".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 0, cproto: 0, _pad: [0; 6], cfunc: js_server_stop },
        },
        qjs::JSCFunctionListEntry {
            name: c"_sendLine".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 1, cproto: 0, _pad: [0; 6], cfunc: js_server_send_line },
        },
    ];
}

// ── JS: sofuu.mcp.serve(opts?) → MCPServer ──────────────────────────

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_mcp_serve(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    /* MC-051 (AUDIT-2026-11-08): sofuu.mcp.serve({name, version}) is the
     * identity the initialize result reports. An omitted value keeps the
     * historical default, so existing callers see no change. */
    let mut name = String::from("sofuu-mcp");
    let mut version = String::from("0.1.0");
    if argc > 0 && !argv.is_null() && qjs::is_object(*argv) {
        for (key, slot) in [(c"name", &mut name), (c"version", &mut version)] {
            let v = qjs::sofuu_js_get_property_str(ctx, *argv, key.as_ptr());
            if qjs::sofuu_js_is_string(v) != 0 {
                let p = qjs::sofuu_js_to_cstring(ctx, v);
                if !p.is_null() {
                    *slot = CStr::from_ptr(p).to_string_lossy().into_owned();
                    qjs::sofuu_js_free_cstring(ctx, p);
                }
            }
            qjs::sofuu_js_free_value(ctx, v);
        }
    }
    let srv = Box::new(McpServer {
        ctx,
        self_val: qjs::sofuu_js_undefined(),
        anchor: qjs::sofuu_js_undefined(),
        name,
        version,
        tools: Vec::new(),
        tool_count: 0,
        resources: Vec::new(),
        prompts: Vec::new(),
        started: 0,
        stdin_pipe: ptr::null_mut(),
        stdout_pipe: ptr::null_mut(),
        read_buf: LineBuf::zeroed(MCP_READ_BUF),
        read_len: 0,
    });

    let obj = qjs::JS_NewObjectClass(ctx, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed) as c_int);
    let srv_ptr = Box::into_raw(srv);
    qjs::JS_SetOpaque(obj, srv_ptr as *mut c_void);
    (*srv_ptr).self_val = obj;

    obj
}

thread_local! {
    static MCP_FUNCS: [qjs::JSCFunctionListEntry; 2] = [
        qjs::JSCFunctionListEntry {
            name: c"connect".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 1, cproto: 0, _pad: [0; 6], cfunc: js_mcp_connect },
        },
        qjs::JSCFunctionListEntry {
            name: c"serve".as_ptr(),
            prop_flags: qjs::JS_PROP_WRITABLE | qjs::JS_PROP_CONFIGURABLE,
            def_type: qjs::JS_DEF_CFUNC,
            magic: 0,
            u: qjs::JSCFunctionListEntryFunc { length: 1, cproto: 0, _pad: [0; 6], cfunc: js_mcp_serve },
        },
    ];
}

// ── registration (C symbol replacement for mod_mcp_register) ────────

/// # Safety
/// `ctx` must be the live engine context (called once at boot).
#[no_mangle]
pub unsafe extern "C" fn mod_mcp_register(ctx: *mut JSContext) {
    /* Register MCPClient class */
    let mut class_id: qjs::JSClassID = 0;
    qjs::JS_NewClassID(&mut class_id);
    MCP_CLIENT_CLASS_ID.store(class_id, Ordering::Relaxed);
    let client_class = qjs::JSClassDef {
        class_name: c"MCPClient".as_ptr(),
        finalizer: Some(mcp_client_finalizer),
        gc_mark: ptr::null_mut(),
        call: ptr::null_mut(),
        exotic: ptr::null_mut(),
    };
    let _nc1 = qjs::JS_NewClass(qjs::JS_GetRuntime(ctx), class_id, &client_class);
    let client_proto = qjs::sofuu_js_new_object(ctx);
    MCP_CLIENT_PROTO.with(|f| qjs::JS_SetPropertyFunctionList(ctx, client_proto, f.as_ptr(), f.len() as i32));
    qjs::JS_SetClassProto(ctx, class_id, client_proto);

    /* Register MCPServer class — JS_NewClassID only ALLOCATES when
     * *pclass_id == 0 (quickjs.c:3396-3412), so reset the local like the
     * C code's `static JSClassID id = 0` did per class. */
    class_id = 0;
    qjs::JS_NewClassID(&mut class_id);
    MCP_SERVER_CLASS_ID.store(class_id, Ordering::Relaxed);
    let server_class = qjs::JSClassDef {
        class_name: c"MCPServer".as_ptr(),
        finalizer: Some(mcp_server_finalizer),
        gc_mark: ptr::null_mut(),
        call: ptr::null_mut(),
        exotic: ptr::null_mut(),
    };
    let _nc2 = qjs::JS_NewClass(qjs::JS_GetRuntime(ctx), class_id, &server_class);
    let server_proto = qjs::sofuu_js_new_object(ctx);
    MCP_SERVER_PROTO.with(|f| {
        qjs::JS_SetPropertyFunctionList(ctx, server_proto, f.as_ptr(), f.len() as i32)
    });
    qjs::JS_SetClassProto(ctx, class_id, server_proto);

    /* Attach mcp object to sofuu global */
    let global = qjs::sofuu_js_get_global_object(ctx);
    let mut sofuu = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());

    if qjs::is_undefined(sofuu) {
        sofuu = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(ctx, global, c"sofuu".as_ptr(), qjs::sofuu_js_dup_value(ctx, sofuu));
    }

    let mcp_obj = qjs::sofuu_js_new_object(ctx);
    MCP_FUNCS.with(|f| qjs::JS_SetPropertyFunctionList(ctx, mcp_obj, f.as_ptr(), 2));
    qjs::sofuu_js_set_property_str(ctx, sofuu, c"mcp".as_ptr(), mcp_obj);

    qjs::sofuu_js_free_value(ctx, sofuu);
    qjs::sofuu_js_free_value(ctx, global);
}

// ── tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// PLAN-ADAPTIVE-COORDINATOR §3.1: an idle oversized line buffer goes back
    /// to 16 KiB immediately; a partial line is preserved.
    #[test]
    fn idle_mcp_line_buffer_shrinks_to_16k_without_touching_partial_lines() {
        let mut idle = LineBuf::zeroed(8 * 1024 * 1024);
        maybe_shrink_line_buf(&mut idle, 0);
        assert_eq!(idle.len(), MCP_IDLE_BUF);
        assert!(idle.capacity() <= MCP_IDLE_BUF * 2, "capacity is released");

        let mut partial = LineBuf::zeroed(1024 * 1024);
        maybe_shrink_line_buf(&mut partial, 512);
        assert_eq!(
            partial.len(),
            1024 * 1024,
            "an incomplete line stays buffered"
        );
    }

    /// H-10: the validator enforces the documented subset and reports the
    /// field plus the expected/actual type for each class of violation —
    /// these are the strings the -32602 message and its `data` carry.
    #[test]
    fn schema_subset_validates_type_required_enum_items_and_additional() {
        let advertised = serde_json::json!({
            "type": "object",
            "properties": {
                "message": { "type": "string" },
                "count": { "type": "integer" },
                "tags": { "type": "array", "items": { "type": "string" } },
                "mode": { "type": "string", "enum": ["fast", "slow"] }
            },
            "required": ["message"],
            "additionalProperties": false
        });
        /* The validator is a projection of the advertised value — same
         * source, so tools/list and tools/call cannot disagree. */
        let s = JsonSchema::parse(&advertised);
        assert_eq!(s.type_label(), "object");

        let ok = serde_json::json!({"message": "hi", "count": 2, "tags": ["a"], "mode": "fast"});
        assert!(s.validate(&ok).is_none(), "valid arguments must pass");

        let v = s.validate(&serde_json::json!({})).expect("missing required must fail");
        assert_eq!(v.reason, "missing_required");
        assert_eq!(v.field, "message");
        assert_eq!(v.expected, "string");

        let v = s
            .validate(&serde_json::json!({"message": 42}))
            .expect("wrong type must fail");
        assert_eq!(v.reason, "wrong_type");
        assert_eq!(v.field, "message");
        assert_eq!(v.expected, "string");
        assert_eq!(v.actual, "number");

        let v = s
            .validate(&serde_json::json!({"message": "hi", "mode": "wrong"}))
            .expect("enum must fail");
        assert_eq!(v.reason, "enum");
        assert_eq!(v.field, "mode");
        assert!(v.expected.contains("fast") && v.actual.contains("wrong"));

        let v = s
            .validate(&serde_json::json!({"message": "hi", "tags": ["a", 7]}))
            .expect("items must fail");
        assert_eq!(v.reason, "wrong_type");
        assert_eq!(v.field, "tags[1]");
        assert_eq!(v.actual, "number");

        let v = s
            .validate(&serde_json::json!({"message": "hi", "nope": 1}))
            .expect("extra property must fail");
        assert_eq!(v.reason, "additional_property");
        assert_eq!(v.field, "nope");

        /* A schema-less tool (`{}`) accepts anything — the old permissive
         * behavior, preserved deliberately. */
        let any = JsonSchema::parse(&serde_json::json!({}));
        assert!(any.validate(&serde_json::json!({"anything": [1, 2, 3]})).is_none());
    }

    /// P0-2 regression (AUDIT-2026-09-07): a real MCP disconnect must run
    /// the 4-handle close fence to completion. Before the fix, stdin/stderr
    /// carried stale malloc garbage in ->data: mcp_client_close_cb either
    /// dereferenced it (wild read/write, sometimes abort) or the null check
    /// short-circuited and the fence stalled at closing=2 — the client and
    /// all four handle storages leaked. Either way the witness counter
    /// never reaches one free per disconnect, deterministically.
    #[test]
    fn mcp_disconnect_runs_the_close_fence() {
        let _loop_guard = crate::rt::test_loop_lock();
        let base = TEST_MCP_CLIENT_FREES.load(Ordering::Relaxed);
        // SAFETY: standalone runtime + context (M0 pattern, as in the
        // P0-1 subprocess_write_delivers_payload test).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.mcp on the global.
        unsafe { mod_mcp_register(ctx) };

        // /usr/bin/true exits immediately: exit_cb → mcp_on_exit → close×4.
        // (Not /bin/true — macOS ships `true` in /usr/bin; the ENOENT there
        // is correct spawn behavior, verified live.) The connect promise
        // rejects ("exited before initialize"); the catch keeps it from
        // surfacing as an unhandled rejection.
        let script = c"sofuu.mcp.connect('/usr/bin/true').catch(function () {});";
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<mcp-p0-2>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            // The bare test runtime has no std helpers, so js_std_dump_error
            // is silent — pull the exception message out directly.
            let exc = unsafe { qjs::JS_GetException(ctx) };
            let msg = unsafe { qjs::sofuu_js_to_cstring(ctx, exc) };
            let detail = if msg.is_null() {
                String::from("<unknown>")
            } else {
                // SAFETY: msg is a live C string from QuickJS.
                unsafe { std::ffi::CStr::from_ptr(msg).to_string_lossy().into_owned() }
            };
            unsafe {
                if !msg.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, msg);
                }
                qjs::sofuu_js_free_value(ctx, exc);
            }
            panic!("connect must not throw: {detail}");
        }
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: exit + all four close callbacks run, fence reaches zero.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let frees = TEST_MCP_CLIENT_FREES.load(Ordering::Relaxed) - base;
        assert_eq!(
            frees, 1,
            "the 4-handle close fence must free the client exactly once \
             (0 = fence stalled — a handle's ->data is not stamped)"
        );

        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
    }

    /// P2-7 regression (AUDIT-2026-10-31): a child that dies during startup
    /// must say HOW it died and WHAT it printed. Before the fix the child's
    /// stderr was UV_IGNORE'd — discarded — so every wrong launch shape
    /// (`{command, args}` naming a CLI that needs a subcommand, a server
    /// that wants stdio but got no args, a missing module …) surfaced as the
    /// bare "MCP server exited before initialize", indistinguishable from a
    /// real protocol failure.
    #[test]
    fn early_exit_reports_exit_code_and_child_stderr() {
        let _loop_guard = crate::rt::test_loop_lock();
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        unsafe { mod_mcp_register(ctx) };

        unsafe {
            // The child writes stderr FIRST, then exits: the read callback
            // must land before exit_cb for the assertion to be meaningful.
            let r = eval_or_panic(
                ctx,
                c"<mcp-p2-7>",
                c"globalThis.msg = '';
                  sofuu.mcp.connect({ command: '/bin/sh',
                                      args: ['-c', 'echo p2-7-child-stderr >&2; sleep 0.2; exit 3'] })
                    .then(function () { globalThis.msg = 'RESOLVED'; },
                          function (e) { globalThis.msg = String((e && e.message) || e); });",
            );
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(
                ctx,
                Some(std::time::Duration::from_secs(60)),
            );

            let global = qjs::sofuu_js_get_global_object(ctx);
            let v = qjs::sofuu_js_get_property_str(ctx, global, c"msg".as_ptr());
            qjs::sofuu_js_free_value(ctx, global);
            let p = qjs::sofuu_js_to_cstring(ctx, v);
            qjs::sofuu_js_free_value(ctx, v);
            let msg = if p.is_null() {
                String::new()
            } else {
                let out = CStr::from_ptr(p).to_string_lossy().into_owned();
                qjs::sofuu_js_free_cstring(ctx, p);
                out
            };

            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);

            assert!(msg.starts_with("MCP server exited before initialize"), "got: {msg:?}");
            assert!(
                msg.contains("exit code 3"),
                "the rejection must carry the child's exit code, got: {msg:?}"
            );
            assert!(
                msg.contains("p2-7-child-stderr"),
                "the rejection must quote the child's stderr, got: {msg:?}"
            );
        }
    }

    /// An MCP server is a process this runtime starts, so the process policy
    /// binds it: a `shell.allow` that does not cover the server command
    /// refuses the connect BEFORE the child exists. The refusal is a typed
    /// rejection (the policy code), never a started server.
    #[test]
    fn mcp_connect_refuses_a_server_command_the_process_policy_denies() {
        let _loop_guard = crate::rt::test_loop_lock();
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.mcp on the global.
        unsafe { mod_mcp_register(ctx) };

        unsafe {
            // The same global the policy driver installs.
            let global = qjs::sofuu_js_get_global_object(ctx);
            let text = std::ffi::CString::new("{\"shell\":{\"allow\":[\"git *\"]}}").unwrap();
            let val = qjs::sofuu_js_new_string(ctx, text.as_ptr());
            qjs::sofuu_js_set_property_str(ctx, global, c"__sofuu_policy_json".as_ptr(), val);
            qjs::sofuu_js_free_value(ctx, global);

            let r = eval_or_panic(
                ctx,
                c"<mcp-policy>",
                c"globalThis.msg = '';
                  sofuu.mcp.connect('/usr/bin/true')
                    .then(function () { globalThis.msg = 'RESOLVED'; },
                          function (e) { globalThis.msg = 'REFUSED:' + String(e && e.code) + ':' + String(e && e.message); });",
            );
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(
                ctx,
                Some(std::time::Duration::from_secs(60)),
            );

            let global = qjs::sofuu_js_get_global_object(ctx);
            let v = qjs::sofuu_js_get_property_str(ctx, global, c"msg".as_ptr());
            qjs::sofuu_js_free_value(ctx, global);
            let p = qjs::sofuu_js_to_cstring(ctx, v);
            qjs::sofuu_js_free_value(ctx, v);
            let msg = if p.is_null() {
                String::new()
            } else {
                let out = CStr::from_ptr(p).to_string_lossy().into_owned();
                qjs::sofuu_js_free_cstring(ctx, p);
                out
            };

            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);

            assert!(
                msg.starts_with(&format!("REFUSED:{MCP_ERR_POLICY_DENIED}:")),
                "the connect must be refused by the process policy, got: {msg:?}"
            );
            assert!(
                msg.contains("R7.6/shell.allow"),
                "the refusal must name the rule that fired, got: {msg:?}"
            );
        }
    }

    /// The command-line spellings the process policy is asked about: the
    /// joined argv, plus the payload of a `sh -c <payload>` command.
    #[test]
    fn mcp_policy_command_lines_offer_the_shell_payload() {
        let plain = mcp_policy_command_lines(&[
            "/usr/bin/node".to_string(),
            "server.js".to_string(),
        ]);
        assert_eq!(plain, vec!["/usr/bin/node server.js".to_string()]);

        let sh = mcp_policy_command_lines(&[
            "/bin/sh".to_string(),
            "-c".to_string(),
            "node server.js".to_string(),
        ]);
        assert_eq!(
            sh,
            vec!["/bin/sh -c node server.js".to_string(), "node server.js".to_string()]
        );
    }

    /// Eval a script, panicking with the exception text on failure (the bare
    /// test runtime has no std helpers, so js_std_dump_error is silent).
    /// Returns the result value — caller frees.
    unsafe fn eval_or_panic(ctx: *mut JSContext, tag: &CStr, script: &CStr) -> JSValue {
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                tag.as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            let exc = unsafe { qjs::JS_GetException(ctx) };
            let msg = unsafe { qjs::sofuu_js_to_cstring(ctx, exc) };
            let detail = if msg.is_null() {
                String::from("<unknown>")
            } else {
                // SAFETY: msg is a live C string from QuickJS.
                unsafe { CStr::from_ptr(msg).to_string_lossy().into_owned() }
            };
            unsafe {
                if !msg.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, msg);
                }
                qjs::sofuu_js_free_value(ctx, exc);
            }
            panic!("{} must not throw: {detail}", tag.to_string_lossy());
        }
        r
    }

    /// Read one newline-terminated response line from the capture pipe. The
    /// uv_write that produced it must already have been dispatched by the
    /// caller running the loop; the fd is blocking, so data (or EOF) waits.
    unsafe fn read_response_line(fd: c_int) -> String {
        let mut buf = [0u8; 4096];
        let mut out: Vec<u8> = Vec::new();
        loop {
            let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut c_void, buf.len()) };
            assert!(n >= 0, "read from capture pipe failed");
            if n == 0 {
                panic!("capture pipe closed before a response line arrived");
            }
            out.extend_from_slice(&buf[..n as usize]);
            if out.contains(&b'\n') {
                break;
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    /// Shared P1-7/P1-8 harness: standalone runtime with sofuu.mcp registered
    /// and the server's stdout wired to a capture pipe (uv_pipe_open ADOPTS
    /// the write end — libuv closes it at handle close, so the test owns only
    /// the read end). Returns (rt, ctx, server pointer, stdout pipe, read fd,
    /// base free count). The test never calls start(), which would adopt
    /// real stdio.
    unsafe fn p1_server_harness(
        script: &CStr,
    ) -> (
        *mut qjs::JSRuntime,
        *mut JSContext,
        *mut McpServer,
        *mut UvPipe,
        c_int,
        usize,
    ) {
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.mcp on the global.
        unsafe { mod_mcp_register(ctx) };

        let mut fds = [0 as c_int; 2];
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0, "pipe");
        let resp_rd = fds[0];
        let stdout_pipe = unsafe { libc::malloc(uv::sofuu_uv_pipe_size()) } as *mut UvPipe;
        unsafe {
            uv::uv_pipe_init(crate::rt::event_loop::sofuu_loop_get(), stdout_pipe, 0);
            uv::uv_pipe_open(stdout_pipe, fds[1] as u64);
        }

        // SAFETY: script registers globalThis.srv (+ tools); may not throw.
        unsafe {
            let r = eval_or_panic(ctx, c"<mcp-p1>", script);
            qjs::sofuu_js_free_value(ctx, r);
        }

        // Recover the server pointer from the live JS object and wire stdout.
        let srv = unsafe {
            let v = eval_or_panic(ctx, c"<mcp-p1-srv>", c"globalThis.srv");
            assert!(qjs::is_object(v), "globalThis.srv must be the server object");
            let p = qjs::JS_GetOpaque(v, MCP_SERVER_CLASS_ID.load(Ordering::Relaxed)) as *mut McpServer;
            qjs::sofuu_js_free_value(ctx, v);
            assert!(!p.is_null(), "server opaque missing");
            (*p).stdout_pipe = stdout_pipe;
            p
        };
        let base = TEST_MCP_SERVER_FREES.load(Ordering::Relaxed);
        (rt, ctx, srv, stdout_pipe, resp_rd, base)
    }

    /// Shared teardown: close the capture handle (fires free_pipe_cb — frees
    /// the storage; libuv closes the adopted write end), then the read end,
    /// then the loop + runtime.
    unsafe fn p1_server_teardown(
        rt: *mut qjs::JSRuntime,
        ctx: *mut JSContext,
        stdout_pipe: *mut UvPipe,
        resp_rd: c_int,
    ) {
        unsafe {
            uv::uv_close(stdout_pipe as *mut UvHandle, Some(free_pipe_cb));
            uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE);
            crate::rt::event_loop::sofuu_loop_close();
            libc::close(resp_rd);
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    /// P1-7 regression (AUDIT-2026-09-07): dropping the JS server object
    /// while an async tool call is pending must NOT free the server Box —
    /// the settle callbacks capture a GC-marked reference to the server
    /// (C-function data), not a raw pointer. The old int64 capture let the
    /// finalizer run between `.then` attach and settle, making every later
    /// read of data[1] a use-after-free; the counter pins that precondition
    /// deterministically (free while pending = delta 1, not 0).
    #[test]
    fn mcp_pending_tool_promise_keeps_server_alive_until_settle() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone harness per the P0-2 pattern.
        let (rt, ctx, srv, stdout_pipe, resp_rd, base) =
            unsafe { p1_server_harness(c"globalThis.srv = sofuu.mcp.serve(); globalThis.resolveIt = null; srv.tool('slow', {}, function () { return new Promise(function (res) { globalThis.resolveIt = res; }); });") };

        // Fire an async tools/call: handle_request attaches both settle
        // handlers (their C-function data holds a reference to the server
        // object) and flushes jobs once — the promise is still pending.
        let call = c"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\",\"params\":{\"name\":\"slow\",\"arguments\":{}}}";
        unsafe { mcp_server_handle_request(srv, call.to_bytes()) };

        // THE P1-7 INVARIANT: drop the only JS reference and collect — the
        // pending reaction pins the server, so the finalizer must not run.
        unsafe {
            let r = eval_or_panic(ctx, c"<mcp-p1-7-drop>", c"globalThis.srv = null;");
            qjs::sofuu_js_free_value(ctx, r);
            qjs::JS_RunGC(rt);
        }
        let delta_pending = TEST_MCP_SERVER_FREES.load(Ordering::Relaxed) - base;
        assert_eq!(
            delta_pending, 0,
            "server Box was freed while a tool promise was still pending — \
             the settle-callback capture is not GC-reachable (P1-7 UAF precondition)"
        );

        // Settle: the reaction job runs, mcp_tool_then_cb stringifies the
        // result and writes the response through the capture pipe.
        unsafe {
            let r = eval_or_panic(ctx, c"<mcp-p1-7-settle>", c"globalThis.resolveIt('done');");
            qjs::sofuu_js_free_value(ctx, r);
            sofuu_flush_jobs(ctx);
            // uv_write is asynchronous — dispatch it before reading.
            uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE);
        }
        let line = unsafe { read_response_line(resp_rd) };
        assert!(
            line.contains("\"id\":7") && line.contains("done"),
            "async tool response must arrive after settle, got: {line}"
        );

        // After settle the reaction detaches, the captured reference dies,
        // and the server is freed exactly once.
        unsafe {
            qjs::JS_RunGC(rt);
            sofuu_flush_jobs(ctx);
        }
        let delta_total = TEST_MCP_SERVER_FREES.load(Ordering::Relaxed) - base;
        assert_eq!(delta_total, 1, "server must be freed exactly once, after settle");

        unsafe { p1_server_teardown(rt, ctx, stdout_pipe, resp_rd) };
    }

    /// P1-8 regression (AUDIT-2026-09-07): a rejected async tool handler
    /// must still produce a JSON-RPC error line — before the fix `.then`
    /// carried only a fulfill handler, so rejections answered nothing and
    /// the client's pending slot (MAX_PENDING=64) leaked per rejection.
    #[test]
    fn mcp_rejected_tool_handler_still_answers_the_request() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone harness per the P0-2 pattern.
        let (rt, ctx, srv, stdout_pipe, resp_rd, _base) =
            unsafe { p1_server_harness(c"globalThis.srv = sofuu.mcp.serve(); srv.tool('boom', {}, function () { return Promise.reject(new Error('boom')); });") };

        // The already-rejected promise settles its reaction during
        // handle_request's internal flush; dispatch the queued uv_write.
        let call = c"{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"tools/call\",\"params\":{\"name\":\"boom\",\"arguments\":{}}}";
        unsafe { mcp_server_handle_request(srv, call.to_bytes()) };
        unsafe { uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE) };

        let line = unsafe { read_response_line(resp_rd) };
        assert!(
            line.contains("\"id\":9") && line.contains("\"isError\":true"),
            "rejected handler must answer with in-band isError, got: {line}"
        );

        unsafe { p1_server_teardown(rt, ctx, stdout_pipe, resp_rd) };
    }

    /// A handler result that cannot be serialized (a cycle) is a FAILURE,
    /// not a successful empty result. The old path answered `"text":""` for
    /// tools and `{"contents":[]}` for resources, so the client read a
    /// serialization error as "the tool produced nothing" — the fabricated
    /// success RULES §1.9 forbids.
    #[test]
    fn mcp_unserializable_handler_result_is_reported_as_a_failure() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone harness per the P0-2 pattern.
        let (rt, ctx, srv, stdout_pipe, resp_rd, _base) = unsafe {
            p1_server_harness(c"globalThis.srv = sofuu.mcp.serve();
                srv.tool('cycle', {}, function () { var o = {}; o.self = o; return o; });
                srv.resource('file:///cycle', {}, function () { var o = {}; o.self = o; return o; });
                srv.prompt('cycle', {}, function () { var o = {}; o.self = o; return o; });")
        };

        let call = c"{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{\"name\":\"cycle\",\"arguments\":{}}}";
        unsafe { mcp_server_handle_request(srv, call.to_bytes()) };
        unsafe { uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE) };
        let line = unsafe { read_response_line(resp_rd) };
        assert!(
            line.contains("\"isError\":true"),
            "an unserializable tool result must be a tool failure, got: {line}"
        );
        assert!(
            line.contains("could not be serialized"),
            "the failure must name the cause, got: {line}"
        );

        let read = c"{\"jsonrpc\":\"2.0\",\"id\":22,\"method\":\"resources/read\",\"params\":{\"uri\":\"file:///cycle\"}}";
        unsafe { mcp_server_handle_request(srv, read.to_bytes()) };
        unsafe { uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE) };
        let line = unsafe { read_response_line(resp_rd) };
        assert!(
            line.contains("\"code\":-32603"),
            "an unserializable resource result must be an error, got: {line}"
        );
        assert!(
            !line.contains("\"contents\":[]"),
            "an unserializable resource must not be reported as empty, got: {line}"
        );

        let get = c"{\"jsonrpc\":\"2.0\",\"id\":23,\"method\":\"prompts/get\",\"params\":{\"name\":\"cycle\"}}";
        unsafe { mcp_server_handle_request(srv, get.to_bytes()) };
        unsafe { uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE) };
        let line = unsafe { read_response_line(resp_rd) };
        assert!(
            line.contains("\"code\":-32603"),
            "an unserializable prompt result must be an error, got: {line}"
        );

        unsafe { p1_server_teardown(rt, ctx, stdout_pipe, resp_rd) };
    }

    /// The other half of the contract: a GENUINELY empty result (a handler
    /// that returns undefined) stays a successful empty response. The fix
    /// above must not turn an honest empty answer into a failure.
    #[test]
    fn mcp_empty_handler_result_is_still_a_successful_response() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone harness per the P0-2 pattern.
        let (rt, ctx, srv, stdout_pipe, resp_rd, _base) = unsafe {
            p1_server_harness(c"globalThis.srv = sofuu.mcp.serve(); srv.tool('nothing', {}, function () { return undefined; });")
        };

        let call = c"{\"jsonrpc\":\"2.0\",\"id\":31,\"method\":\"tools/call\",\"params\":{\"name\":\"nothing\",\"arguments\":{}}}";
        unsafe { mcp_server_handle_request(srv, call.to_bytes()) };
        unsafe { uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE) };
        let line = unsafe { read_response_line(resp_rd) };
        assert!(line.contains("\"id\":31"), "got: {line}");
        assert!(
            !line.contains("\"isError\":true"),
            "an empty result is not a failure, got: {line}"
        );
        assert!(
            line.contains("\"text\":\"\""),
            "an empty result stays an empty text, got: {line}"
        );

        unsafe { p1_server_teardown(rt, ctx, stdout_pipe, resp_rd) };
    }

    /// P1-9 regression (AUDIT-2026-09-07): a synchronous uv_write failure
    /// (EPIPE/EBADF after child death) must settle the pending `call()`
    /// promise and reclaim the MAX_PENDING slot — before the fix the rc was
    /// swallowed, libuv never fires on_write_done on a sync failure, and the
    /// promise hung forever while slots piled up until the client wedged.
    /// The failure vector is deterministic without any process: a freshly
    /// uv_pipe_init'd pipe was never opened, so its fd is −1 and
    /// uv__check_before_write returns UV_EBADF before uv__req_init (deps/
    /// libuv/src/unix/stream.c) — on_write_done will never run.
    #[test]
    fn mcp_sync_write_failure_settles_the_call_promise() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone harness per the P0-2 pattern.
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.mcp + both class IDs on the runtime.
        unsafe { mod_mcp_register(ctx) };

        // A Rust-constructed client with NO spawn: stdin is a pipe that was
        // init'd but never opened (fd −1). js_mcp_call recovers it through
        // JS_GetOpaque exactly as it would a connect()ed client.
        let stdin_pipe = unsafe { libc::malloc(uv::sofuu_uv_pipe_size()) } as *mut UvPipe;
        unsafe { uv::uv_pipe_init(crate::rt::event_loop::sofuu_loop_get(), stdin_pipe, 0) };
        let client = unsafe {
            Box::new(McpClient {
                process: ptr::null_mut(),
                stdin_pipe,
                stdout_pipe: ptr::null_mut(),
                stderr_pipe: ptr::null_mut(),
                ctx,
                self_val: qjs::sofuu_js_undefined(),
                read_buf: LineBuf::zeroed(MCP_READ_BUF),
                read_len: 0,
                stderr_buf: [0u8; MCP_STDERR_CAP],
                stderr_len: 0,
                pending: [PendingCall { id: 0, promise: ptr::null_mut(), ctx: ptr::null_mut(), deadline: None, timeout_ms: 0 }; MAX_PENDING],
                pending_count: 0,
                timeout_timer: ptr::null_mut(),
                timer_armed: 0,
                stop_deadline: None,
                initialized: 0,
                initialize_id: 0,
                caps_sampling: 0,
                caps_elicitation: 0,
                caps_roots: 0,
                caps_roots_forward: 0,
                protocol_version: [0u8; 32],
                protocol_version_len: 0,
                connect_promise: ptr::null_mut(),
                done: 0,
                closing: 0,
        tracked_key: None,
            })
        };
        let client_ptr = Box::into_raw(client);
        // Same wiring as js_mcp_connect: the single ref lives in self_val.
        unsafe {
            (*client_ptr).self_val =
                qjs::JS_NewObjectClass(ctx, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed) as c_int);
            qjs::JS_SetOpaque((*client_ptr).self_val, client_ptr as *mut c_void);
        }

        // Fire the call: argv[0] = method string; this_val = the client object.
        let method_val = unsafe { qjs::sofuu_js_new_string(ctx, c"tools/list".as_ptr()) };
        let argv_arr: [qjs::JSValueConst; 1] = [method_val];
        let ret = unsafe { js_mcp_call(ctx, (*client_ptr).self_val, 1, argv_arr.as_ptr()) };
        unsafe { qjs::sofuu_js_free_value(ctx, method_val) };
        if unsafe { qjs::is_exception(ret) } {
            let exc = unsafe { qjs::sofuu_js_get_exception(ctx) };
            let msg = unsafe { qjs::sofuu_js_to_cstring(ctx, exc) };
            let detail = if msg.is_null() { String::from("<unknown>") } else {
                unsafe { CStr::from_ptr(msg).to_string_lossy().into_owned() }
            };
            unsafe {
                if !msg.is_null() { qjs::sofuu_js_free_cstring(ctx, msg); }
                qjs::sofuu_js_free_value(ctx, exc);
            }
            panic!("call must not throw: {detail}");
        }
        assert!(unsafe { qjs::is_object(ret) }, "call must return the promise");

        // Park the promise on the global (SetPropertyStr steals the ref),
        // attach a catch, and drain the reaction the fix's flush queued.
        unsafe {
            let global = qjs::sofuu_js_get_global_object(ctx);
            qjs::sofuu_js_set_property_str(ctx, global, c"p9".as_ptr(), ret);
            qjs::sofuu_js_free_value(ctx, global);
            let r = eval_or_panic(ctx, c"<mcp-p1-9-catch>",
                c"globalThis.p9msg = null; globalThis.p9.catch(function (e) { globalThis.p9msg = (e instanceof Error) + '|' + e.code + '|' + e.message; });");
            qjs::sofuu_js_free_value(ctx, r);
            sofuu_flush_jobs(ctx);
            let r = eval_or_panic(ctx, c"<mcp-p1-9-read>", c"String(globalThis.p9msg)");
            assert!(qjs::sofuu_js_is_string(r) != 0, "catch handler must have settled the promise");
            let s = qjs::sofuu_js_to_cstring(ctx, r);
            let msg = CStr::from_ptr(s).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, s);
            qjs::sofuu_js_free_value(ctx, r);
            /* R-30: a typed Error, not the old bare string — `.code` is the
             * transport-lost code, `.message` the human text. */
            assert_eq!(
                msg, "true|-32000|MCP write failed (server unreachable)",
                "the pending promise must settle with a typed write-failure error"
            );
        }

        // THE P1-9 INVARIANT: the slot was reclaimed synchronously.
        assert_eq!(
            unsafe { (*client_ptr).pending_count },
            0,
            "failed write must reclaim its pending slot (rc swallowed = leak)"
        );

        // Teardown: never-spawned client — free the pipe through the close
        // callback (free_pipe_cb frees the storage; it never reads ->data),
        // detach the opaque, drop the Box manually (finalizer is a no-op).
        unsafe {
            uv::uv_close(stdin_pipe as *mut UvHandle, Some(free_pipe_cb));
            uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE);
            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_SetOpaque((*client_ptr).self_val, ptr::null_mut());
            qjs::sofuu_js_free_value(ctx, (*client_ptr).self_val);
            drop(Box::from_raw(client_ptr));
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    /// A pending call whose server closes stdout must be REJECTED, not left
    /// hanging: the response can never arrive, and a promise that never
    /// settles is the one outcome a transport failure must never become.
    #[test]
    fn mcp_stdout_close_rejects_pending_calls() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone harness per the P0-2 pattern.
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.mcp + both class IDs on the runtime.
        unsafe { mod_mcp_register(ctx) };

        let stdin_pipe = unsafe { libc::malloc(uv::sofuu_uv_pipe_size()) } as *mut UvPipe;
        let stdout_pipe = unsafe { libc::malloc(uv::sofuu_uv_pipe_size()) } as *mut UvPipe;
        unsafe {
            uv::uv_pipe_init(crate::rt::event_loop::sofuu_loop_get(), stdin_pipe, 0);
            uv::uv_pipe_init(crate::rt::event_loop::sofuu_loop_get(), stdout_pipe, 0);
        }
        let client = unsafe {
            Box::new(McpClient {
                process: ptr::null_mut(),
                stdin_pipe,
                stdout_pipe,
                stderr_pipe: ptr::null_mut(),
                ctx,
                self_val: qjs::sofuu_js_undefined(),
                read_buf: LineBuf::zeroed(MCP_READ_BUF),
                read_len: 0,
                stderr_buf: [0u8; MCP_STDERR_CAP],
                stderr_len: 0,
                pending: [PendingCall { id: 0, promise: ptr::null_mut(), ctx: ptr::null_mut(), deadline: None, timeout_ms: 0 }; MAX_PENDING],
                pending_count: 0,
                timeout_timer: ptr::null_mut(),
                timer_armed: 0,
                stop_deadline: None,
                initialized: 0,
                initialize_id: 0,
                caps_sampling: 0,
                caps_elicitation: 0,
                caps_roots: 0,
                caps_roots_forward: 0,
                protocol_version: [0u8; 32],
                protocol_version_len: 0,
                connect_promise: ptr::null_mut(),
                done: 0,
                closing: 0,
        tracked_key: None,
            })
        };
        let client_ptr = Box::into_raw(client);
        unsafe {
            (*client_ptr).self_val =
                qjs::JS_NewObjectClass(ctx, MCP_CLIENT_CLASS_ID.load(Ordering::Relaxed) as c_int);
            qjs::JS_SetOpaque((*client_ptr).self_val, client_ptr as *mut c_void);
            /* The stdout pipe's ->data carries the client, as at connect. */
            *(stdout_pipe as *mut *mut McpClient) = client_ptr;
        }

        /* One pending call with a real promise. */
        let mut promise_out: *mut PromiseHandle = ptr::null_mut();
        let promise = unsafe { sofuu_promise_new(ctx, &mut promise_out) };
        unsafe {
            (*client_ptr).pending[0].id = 42;
            (*client_ptr).pending[0].promise = promise_out;
            (*client_ptr).pending[0].ctx = ctx;
            (*client_ptr).pending_count = 1;
            let global = qjs::sofuu_js_get_global_object(ctx);
            qjs::sofuu_js_set_property_str(ctx, global, c"p".as_ptr(), promise);
            qjs::sofuu_js_free_value(ctx, global);
            let r = eval_or_panic(
                ctx,
                c"<mcp-eof-catch>",
                c"globalThis.pmsg = null; globalThis.p.catch(function (e) { globalThis.pmsg = String((e && e.code) + '|' + (e && e.message)); });",
            );
            qjs::sofuu_js_free_value(ctx, r);
        }

        /* The server closes stdout: no response can arrive any more. */
        let mut buf = uv::UvBuf { base: ptr::null_mut(), len: 0 };
        unsafe { mcp_on_read(stdout_pipe as *mut UvStream, uv::UV_EOF as isize, &mut buf) };
        unsafe { sofuu_flush_jobs(ctx) };

        assert_eq!(
            unsafe { (*client_ptr).pending_count },
            0,
            "a closed stdout must reclaim the pending slot, not leave the call pending forever"
        );
        unsafe {
            let r = eval_or_panic(ctx, c"<mcp-eof-read>", c"String(globalThis.pmsg)");
            assert!(
                qjs::sofuu_js_is_string(r) != 0,
                "the pending call must have been rejected"
            );
            let s = qjs::sofuu_js_to_cstring(ctx, r);
            let msg = CStr::from_ptr(s).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, s);
            qjs::sofuu_js_free_value(ctx, r);
            assert!(
                msg.contains("-32000"),
                "the rejection must carry the transport-loss code, got: {msg}"
            );
        }

        unsafe {
            uv::uv_close(stdin_pipe as *mut UvHandle, Some(free_pipe_cb));
            uv::uv_close(stdout_pipe as *mut UvHandle, Some(free_pipe_cb));
            uv::uv_run(crate::rt::event_loop::sofuu_loop_get(), uv::UV_RUN_ONCE);
            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_SetOpaque((*client_ptr).self_val, ptr::null_mut());
            qjs::sofuu_js_free_value(ctx, (*client_ptr).self_val);
            drop(Box::from_raw(client_ptr));
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }
}
