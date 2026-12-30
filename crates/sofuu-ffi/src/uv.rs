// sofuu-ffi — libuv bindings (M0 keystone, PLAN-RUST-MIGRATION.md).
//
// Rust calls uv_* over FFI the same way the C glue did. Mirrors for the
// handle structs we touch (libuv structs are public; we only access the
// `data` field, which is first in every handle). All uv callbacks run on
// the loop thread — the `LoopPtr` wrapper is `!Send` to make that
// compile-time-enforced, matching `qjs::CtxPtr`.

use std::os::raw::{c_char, c_int, c_uint, c_void};

pub const UV_RUN_DEFAULT: c_int = 0;
pub const UV_RUN_ONCE: c_int = 1;
pub const UV_RUN_NOWAIT: c_int = 2;

// ── uv error codes (uv/errno.h — POSIX mapping: -errno) ──────────────
pub const UV_EOF: c_int = -4095;
pub const UV_EPERM: c_int = -1;
pub const UV_ENOENT: c_int = -2;
pub const UV_EEXIST: c_int = -17;
pub const UV_EISDIR: c_int = -21;

/// `uv_dirent_t { const char *name; uv_dirent_type_t type; }`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UvDirent {
    pub name: *const c_char,
    pub d_type: c_int,
}

/// `uv_walk_cb` — visits every live handle in the loop (`uv_walk`).
pub type UvWalkCb = unsafe extern "C" fn(*mut UvHandle, *mut c_void);

pub type UvLoop = c_void;
pub type UvHandle = c_void;
pub type UvStream = c_void;
pub type UvTimer = c_void;
pub type UvCheck = c_void;
pub type UvAsync = c_void;
pub type UvFs = c_void;
pub type UvProcess = c_void;
pub type UvSignal = c_void;
pub type UvTty = c_void;
pub type UvPoll = c_void;
pub type UvTcp = c_void;
pub type UvUdp = c_void;
/// `uv_udp_send_t` — a uv_req_t subclass; `data` is its first field.
pub type UvUdpSend = c_void;

/// uv_alloc_cb — (handle, suggested_size, buf) (uv.h:323).
pub type UvAllocCb = unsafe extern "C" fn(*mut UvHandle, usize, *mut UvBuf);
/// uv_udp_send_cb — (req, status) (uv.h:713).
pub type UvUdpSendCb = unsafe extern "C" fn(*mut UvUdpSend, c_int);
/// uv_udp_recv_cb — (handle, nread, buf, addr, flags) (uv.h:714).
pub type UvUdpRecvCb =
    unsafe extern "C" fn(*mut UvUdp, isize, *const UvBuf, *const libc::sockaddr, c_uint);

/// uv_connection_cb — (server_stream, status).
pub type UvConnectionCb = unsafe extern "C" fn(*mut UvStream, c_int);

/// uv_poll_cb — (handle, status, events) (curl socket bridge, M4).
pub type UvPollCb = unsafe extern "C" fn(*mut UvPoll, c_int, c_int);

/// uv_poll_cb event bits — must match deps/libuv/include/uv.h
/// (UV_READABLE=1, UV_WRITABLE=2, UV_DISCONNECT=4).
pub const UV_DISCONNECT: c_int = 4;
pub const UV_READABLE: c_int = 1;
pub const UV_WRITABLE: c_int = 2;

/// Loop handle — `!Send`: libuv loops must run on their creating thread.
pub struct LoopPtr {
    ptr: *mut UvLoop,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl LoopPtr {
    /// # Safety
    /// `p` must be a valid, initialized uv_loop_t owned by this thread.
    pub unsafe fn new(p: *mut UvLoop) -> Self {
        Self { ptr: p, _not_send: std::marker::PhantomData }
    }

    pub fn as_ptr(&self) -> *mut UvLoop {
        self.ptr
    }
}

// ── extern decls (only the surface the runtime uses) ─────────────

extern "C" {
    /// `uv_replace_allocator` (libuv >= 1.45): must run before the first
    /// libuv allocation, else libuv returns UV_EBUSY and keeps its own.
    pub fn uv_replace_allocator(
        malloc_func: sofuu_alloc::uv::MallocFn,
        realloc_func: sofuu_alloc::uv::ReallocFn,
        calloc_func: sofuu_alloc::uv::CallocFn,
        free_func: sofuu_alloc::uv::FreeFn,
    ) -> c_int;
    pub fn uv_loop_init(loop_: *mut UvLoop) -> c_int;
    pub fn uv_loop_close(loop_: *mut UvLoop) -> c_int;
    pub fn uv_loop_alive(loop_: *const UvLoop) -> c_int;
    pub fn uv_backend_timeout(loop_: *const UvLoop) -> c_int;
    pub fn uv_run(loop_: *mut UvLoop, mode: c_int) -> c_int;
    pub fn uv_close(handle: *mut UvHandle, close_cb: Option<unsafe extern "C" fn(*mut UvHandle)>);
    pub fn uv_is_closing(handle: *const UvHandle) -> c_int;
    pub fn uv_ref(handle: *mut UvHandle);
    pub fn uv_unref(handle: *mut UvHandle);
    pub fn uv_walk(loop_: *mut UvLoop, walk_cb: Option<UvWalkCb>, arg: *mut c_void);

    // ── M10: real libuv accessors that replace the src/ffi_shim.c size and
    // field shims (the sofuu_uv_* functions below are plain Rust now) ──
    pub fn uv_loop_size() -> usize;
    pub fn uv_handle_size(handle_type: c_int) -> usize;
    pub fn uv_req_size(req_type: c_int) -> usize;
    pub fn uv_fs_get_result(req: *const UvFs) -> isize;
    pub fn uv_fs_get_statbuf(req: *mut UvFs) -> *mut UvStat;

    pub fn uv_timer_init(loop_: *mut UvLoop, timer: *mut UvTimer) -> c_int;
    pub fn uv_timer_start(
        timer: *mut UvTimer,
        cb: Option<unsafe extern "C" fn(*mut UvTimer)>,
        timeout: u64,
        repeat: u64,
    ) -> c_int;
    pub fn uv_timer_stop(timer: *mut UvTimer) -> c_int;
    /// Cached loop time in ms (updated by the loop between polls) — the
    /// coarse clock for UI notice timers.
    pub fn uv_now(loop_: *const UvLoop) -> i64;

    pub fn uv_check_init(loop_: *mut UvLoop, check: *mut UvCheck) -> c_int;
    pub fn uv_check_start(check: *mut UvCheck, cb: Option<unsafe extern "C" fn(*mut UvCheck)>) -> c_int;
    pub fn uv_check_stop(check: *mut UvCheck) -> c_int;

    // ── host poke (PLAN-DESKTOP A): cross-thread wakeup of a blocked loop ──
    pub fn uv_async_init(
        loop_: *mut UvLoop,
        async_: *mut UvAsync,
        cb: Option<unsafe extern "C" fn(*mut UvAsync)>,
    ) -> c_int;
    pub fn uv_async_send(async_: *mut UvAsync) -> c_int;

    pub fn uv_fs_open(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        path: *const c_char,
        flags: c_int,
        mode: c_int,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_close(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        file: u64,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_read(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        file: u64,
        bufs: *const UvBuf,
        nbufs: usize,
        offset: i64,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_write(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        file: u64,
        bufs: *const UvBuf,
        nbufs: usize,
        offset: i64,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_unlink(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        path: *const c_char,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_mkdir(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        path: *const c_char,
        mode: c_int,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_rmdir(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        path: *const c_char,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_req_cleanup(req: *mut UvFs);
    pub fn uv_fs_stat(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        path: *const c_char,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_fstat(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        file: u64,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_scandir(
        loop_: *mut UvLoop,
        req: *mut UvFs,
        path: *const c_char,
        flags: c_int,
        cb: Option<unsafe extern "C" fn(*mut UvFs)>,
    ) -> c_int;
    pub fn uv_fs_scandir_next(req: *mut UvFs, ent: *mut UvDirent) -> c_int;

    pub fn uv_spawn(
        loop_: *mut UvLoop,
        process: *mut UvProcess,
        options: *const UvProcessOptions,
    ) -> c_int;

    pub fn uv_write(
        req: *mut UvWriteReq,
        stream: *mut UvStream,
        bufs: *const UvBuf,
        nbufs: usize,
        cb: Option<unsafe extern "C" fn(*mut UvWriteReq, c_int)>,
    ) -> c_int;
    pub fn uv_read_start(
        stream: *mut UvStream,
        alloc_cb: Option<unsafe extern "C" fn(*mut UvHandle, usize, *mut UvBuf)>,
        read_cb: Option<unsafe extern "C" fn(*mut UvStream, isize, *const UvBuf)>,
    ) -> c_int;
    pub fn uv_read_stop(stream: *mut UvStream) -> c_int;
    pub fn uv_pipe_init(loop_: *mut UvLoop, pipe: *mut UvPipe, ipc: c_int) -> c_int;
    pub fn uv_pipe_open(pipe: *mut UvPipe, fd: u64) -> c_int;

    pub fn uv_process_kill(process: *mut UvProcess, signum: c_int) -> c_int;
    pub fn uv_process_get_pid(process: *const UvProcess) -> c_int;
    pub fn uv_signal_init(loop_: *mut UvLoop, signal: *mut UvSignal) -> c_int;
    pub fn uv_signal_start(
        signal: *mut UvSignal,
        cb: Option<unsafe extern "C" fn(*mut UvSignal, c_int)>,
        signum: c_int,
    ) -> c_int;

    // ── M3: process module (TTY readline + cwd) ──────────────────
    pub fn uv_tty_init(loop_: *mut UvLoop, tty: *mut UvTty, fd: c_int, readable: c_int) -> c_int;
    pub fn uv_tty_set_mode(tty: *mut UvTty, mode: c_int) -> c_int;
    pub fn uv_tty_reset_mode() -> c_int;
    pub fn uv_cwd(buf: *mut c_char, size: *mut usize) -> c_int;
    pub fn uv_chdir(dir: *const c_char) -> c_int;

    // ── M4: HTTP client (curl ↔ libuv socket bridge) ─────────────
    pub fn uv_poll_init_socket(loop_: *mut UvLoop, poll: *mut UvPoll, socket: c_int) -> c_int;
    pub fn uv_poll_start(
        poll: *mut UvPoll,
        events: c_int,
        cb: Option<UvPollCb>,
    ) -> c_int;
    pub fn uv_poll_stop(poll: *mut UvPoll) -> c_int;

    // ── M5: HTTP server (uv_tcp) ────────────────────────────────
    pub fn uv_tcp_init(loop_: *mut UvLoop, tcp: *mut UvTcp) -> c_int;
    pub fn uv_tcp_bind(tcp: *mut UvTcp, addr: *const libc::sockaddr, flags: u32) -> c_int;
    pub fn uv_ip4_addr(ip: *const c_char, port: c_int, addr: *mut SockaddrIn) -> c_int;
    pub fn uv_listen(stream: *mut UvStream, backlog: c_int, cb: Option<UvConnectionCb>) -> c_int;
    pub fn uv_accept(server: *mut UvStream, client: *mut UvStream) -> c_int;

    // ── PLAN-DRONES M-D2: MAVLink over UDP (uv_udp) ─────────────
    // Signatures verbatim from deps/libuv/include/uv.h:744-796.
    pub fn uv_udp_init(loop_: *mut UvLoop, handle: *mut UvUdp) -> c_int;
    pub fn uv_udp_bind(handle: *mut UvUdp, addr: *const libc::sockaddr, flags: u32) -> c_int;
    pub fn uv_udp_send(
        req: *mut UvUdpSend,
        handle: *mut UvUdp,
        bufs: *const UvBuf,
        nbufs: c_uint,
        addr: *const libc::sockaddr,
        send_cb: Option<UvUdpSendCb>,
    ) -> c_int;
    pub fn uv_udp_recv_start(
        handle: *mut UvUdp,
        alloc_cb: Option<UvAllocCb>,
        recv_cb: Option<UvUdpRecvCb>,
    ) -> c_int;
    pub fn uv_udp_recv_stop(handle: *mut UvUdp) -> c_int;
    pub fn uv_udp_set_broadcast(handle: *mut UvUdp, on: c_int) -> c_int;

    pub fn uv_strerror(err: c_int) -> *const c_char;
}


/// A5: install the metered libuv allocator. Idempotent; returns whether
/// libuv is now metered. A `false` result means libuv had already allocated
/// (UV_EBUSY) and the status surface must report it rather than claim the
/// account is live.
///
/// # Safety
/// Must run on the main thread before the first `uv_loop_init` (the runtime
/// calls it from `sofuu_loop_init*`).
pub unsafe fn install_metered_allocator() -> bool {
    // Serialize concurrent runtime inits (sofuu-capi may create runtimes on
    // several threads): the install must run exactly once, before the first
    // libuv allocation, and every later caller must observe the same result.
    static UV_ALLOC_INIT: std::sync::Once = std::sync::Once::new();
    static UV_ALLOC_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if sofuu_alloc::mode() == sofuu_alloc::AllocMode::System {
        return false;
    }
    UV_ALLOC_INIT.call_once(|| {
        let ok = if sofuu_alloc::uv::installed() {
            true
        } else if sofuu_alloc::uv::replace_failed() {
            false
        } else {
            let (m, r, c, f) = sofuu_alloc::uv::functions();
            match (m, r, c, f) {
                (Some(m), Some(r), Some(c), Some(f)) => {
                    // SAFETY: libuv owns the four C-ABI callbacks for the
                    // process lifetime; they only touch our static
                    // account/pool, which live in process-lifetime statics.
                    let rc = unsafe { uv_replace_allocator(m, r, c, f) };
                    let ok = rc == 0;
                    sofuu_alloc::uv::mark_installed(ok);
                    ok
                }
                _ => {
                    sofuu_alloc::uv::mark_installed(false);
                    false
                }
            }
        };
        UV_ALLOC_OK.store(ok, std::sync::atomic::Ordering::Release);
    });
    UV_ALLOC_OK.load(std::sync::atomic::Ordering::Acquire)
}

/// IPv4 socket address, filled by `uv_ip4_addr` and consumed as a
/// `*const libc::sockaddr` by `uv_tcp_bind`. The libc crate does not export
/// `sockaddr_in` for windows-gnu, so we pin the (POSIX == winsock) 16-byte
/// layout ourselves: family, port (network order), address, padding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SockaddrIn {
    pub sin_family: u16,
    pub sin_port: u16,
    pub sin_addr: u32,
    pub sin_zero: [u8; 8],
}

// ── M10: the deleted src/ffi_shim.c size/field shims, now plain Rust ──
// The opaque-to-Rust structs (uv_loop_t, uv_timer_t, uv_fs_t, …) are
// allocated at their true size through libuv's own public accessors
// (uv_loop_size / uv_handle_size / uv_req_size) and read through
// uv_fs_get_result / uv_fs_get_statbuf — no layout guessing, no C.

/// `uv_handle_type` values — enum order from UV_HANDLE_TYPE_MAP (uv.h).
const UV_HANDLE_ASYNC: c_int = 1;
const UV_HANDLE_CHECK: c_int = 2;
const UV_HANDLE_NAMED_PIPE: c_int = 7;
const UV_HANDLE_POLL: c_int = 8;
const UV_HANDLE_PROCESS: c_int = 10;
const UV_HANDLE_TCP: c_int = 12;
const UV_HANDLE_TIMER: c_int = 13;
const UV_HANDLE_TTY: c_int = 14;
const UV_HANDLE_UDP: c_int = 15;
const UV_HANDLE_SIGNAL: c_int = 16;

/// `UV_WRITE` / `UV_FS` (uv_req_type) — enum order from UV_REQ_TYPE_MAP.
const UV_REQ_WRITE: c_int = 3;
const UV_REQ_UDP_SEND: c_int = 5;
const UV_REQ_FS: c_int = 6;

/// `uv_stat_t` — the portable libuv stat struct (uv.h:376-401). st_size is
/// the 8th u64 field (offset 56) on every platform libuv normalizes into
/// this shape, so reading `.st_size` is portable.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UvStat {
    pub st_dev: u64,
    pub st_mode: u64,
    pub st_nlink: u64,
    pub st_uid: u64,
    pub st_gid: u64,
    pub st_rdev: u64,
    pub st_ino: u64,
    pub st_size: u64,
    pub st_blksize: u64,
    pub st_blocks: u64,
    pub st_flags: u64,
    pub st_gen: u64,
    pub st_atim: [i64; 2],
    pub st_mtim: [i64; 2],
    pub st_ctim: [i64; 2],
    pub st_birthtim: [i64; 2],
}

/// `sizeof(uv_loop_t)` — global loop storage (rt/loop.rs).
#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_loop_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_loop_size() }
}

/// `sizeof(uv_timer_t)` — M1 timer handles.
#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_timer_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_TIMER) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_fs_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_req_size(UV_REQ_FS) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_write_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_req_size(UV_REQ_WRITE) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_pipe_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_NAMED_PIPE) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_process_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_PROCESS) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_tty_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_TTY) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_signal_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_SIGNAL) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_poll_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_POLL) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_check_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_CHECK) }
}

/// `sizeof(uv_async_t)` — host poke handle (PLAN-DESKTOP A).
#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_async_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_ASYNC) }
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_tcp_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_TCP) }
}

/// PLAN-DRONES M-D2: `uv_udp_t`'s true size (opaque to Rust; libuv owns layout).
#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_udp_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_handle_size(UV_HANDLE_UDP) }
}

/// `uv_udp_send_t`'s true size — one allocation per datagram send.
#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_udp_send_size() -> usize {
    // SAFETY: trivial getter.
    unsafe { uv_req_size(UV_REQ_UDP_SEND) }
}

/// `req->result` (ssize_t) — via libuv's public accessor.
#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_fs_result(req: *mut UvFs) -> isize {
    // SAFETY: req must be a live uv_fs_t.
    unsafe { uv_fs_get_result(req) }
}

/// `req->statbuf.st_size` — via uv_fs_get_statbuf + the portable uv_stat_t.
#[no_mangle]
pub unsafe extern "C" fn sofuu_uv_fs_stat_size(req: *mut UvFs) -> u64 {
    // SAFETY: req must be a live uv_fs_t (stat/fstat already completed).
    let st = unsafe { uv_fs_get_statbuf(req) };
    if st.is_null() {
        return 0;
    }
    // SAFETY: st is the live statbuf of req.
    unsafe { (*st).st_size }
}

pub const UV_TTY_MODE_NORMAL: c_int = 0;
pub const UV_TTY_MODE_RAW: c_int = 1;
pub const UV_TTY_MODE_IO: c_int = 2;

// ── struct mirrors (fields we touch) ──────────────────────────────

/// `uv_buf_t` — { base, len }.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UvBuf {
    pub base: *mut c_char,
    pub len: usize,
}

impl UvBuf {
    pub fn from_slice(data: &[u8]) -> Self {
        Self {
            base: data.as_ptr() as *mut c_char,
            len: data.len(),
        }
    }
}

/// `uv_write_t` — libuv write request; `data` is the first field.
#[repr(C)]
pub struct UvWriteReq {
    pub data: *mut c_void,
    // (the rest of uv_write_t is internal — we never touch it)
}

/// `uv_pipe_t` — the first field is `data` (uv_handle_t starts with data).
#[repr(C)]
pub struct UvPipe {
    pub data: *mut c_void,
}

/// `uv_process_options_t` — stdio_count + stdio array + exit_cb.
/// We mirror the fields the spawn path sets.
/// P2-23 (AUDIT-2026-09-01): uid/gid are `uv_uid_t`/`uv_gid_t` — 4 bytes
/// on Unix, but a full `unsigned int` on Windows where the spawn path
/// never sets them. cfg-gated to keep the mirror honest per-platform.
#[repr(C)]
pub struct UvProcessOptions {
    pub exit_cb: Option<unsafe extern "C" fn(*mut UvProcess, i64, c_int)>,
    pub file: *const c_char,
    pub args: *mut *mut c_char,
    pub env: *mut *mut c_char,
    pub cwd: *const c_char,
    pub flags: u32,
    pub stdio_count: c_int,
    pub stdio: *mut UvStdioContainer,
    #[cfg(unix)]
    pub uid: u32,
    #[cfg(unix)]
    pub gid: u32,
}

/// `uv_stdio_container_t.data` — the union { uv_stream_t *stream; int fd; }.
#[repr(C)]
#[derive(Clone, Copy)]
pub union UvStdioData {
    pub stream: *mut c_void,
    pub fd: c_int,
}

/// `uv_stdio_container_t` — { int flags; union { stream | fd } data; }.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct UvStdioContainer {
    pub flags: c_int,
    pub data: UvStdioData,
}

pub const UV_IGNORE: c_int = 0x00;
pub const UV_CREATE_PIPE: c_int = 0x01;
pub const UV_WRITABLE_PIPE: c_int = 0x20; // uv.h: WRITABLE=0x20, READABLE=0x10
pub const UV_READABLE_PIPE: c_int = 0x10;
pub const UV_PROCESS_DETACHED: u32 = 1 << 3;

// `uv_poll_t`/`uv_tcp_t`/`uv_tty_t` — same leading `data` field pattern;
// the runtime mostly uses pipe/timer/fs/process/signal/check, so those are
// the ones mirrored above. (tcp/tty/poll can be added when M5 needs them.)


#[cfg(test)]
mod spawn_tests {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::ptr;

    #[repr(C)]
    struct Mini {
        out: *mut UvPipe,
        proc: *mut UvProcess,
        got: [u8; 64],
        got_len: usize,
        done: std::sync::atomic::AtomicI32,
    }

    unsafe extern "C" fn mini_alloc(_h: *mut UvHandle, sz: usize, b: *mut UvBuf) {
        (*b).base = libc::malloc(sz) as *mut c_char;
        (*b).len = sz;
    }

    unsafe extern "C" fn mini_read(s: *mut UvStream, nread: isize, b: *const UvBuf) {
        let m = *(s as *mut *mut Mini);
        if nread > 0 {
            let c = std::slice::from_raw_parts((*b).base as *const u8, nread as usize);
            (&mut (*m).got)[(*m).got_len..(*m).got_len + c.len()].copy_from_slice(c);
            (*m).got_len += c.len();
        }
        if !(*b).base.is_null() {
            libc::free((*b).base as *mut c_void);
        }
        if nread < 0 {
            (*m).done.store(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    unsafe extern "C" fn mini_exit(p: *mut UvProcess, _s: i64, _t: c_int) {
        let m = *(p as *mut *mut Mini);
        (*m).done.store(1, std::sync::atomic::Ordering::SeqCst);
    }

    #[test]
    fn m6_mini_spawn_reads_child_stdout() {
        // SAFETY: standalone loop (test-scoped, like the M1/M2 tests).
        unsafe {
        let loop_storage = libc::malloc(sofuu_uv_loop_size()) as *mut UvLoop;
        uv_loop_init(loop_storage);
        let lp = LoopPtr::new(loop_storage);

        let out = libc::malloc(sofuu_uv_pipe_size()) as *mut UvPipe;
        let proc = libc::malloc(sofuu_uv_process_size()) as *mut UvProcess;
        let init_rc = uv_pipe_init(lp.as_ptr(), out, 0);
        let t0 = *(out.add(16 / 8) as *mut c_int);
        eprintln!("[mini] pipe_init_rc={} type_after_init={}", init_rc, t0);

        let mut m = Box::new(Mini {
            out,
            proc,
            got: [0u8; 64],
            got_len: 0,
            done: std::sync::atomic::AtomicI32::new(0),
        });
        *(out as *mut *mut Mini) = &mut *m;

        let file = CString::new("sh").unwrap();
        let arg1 = CString::new("-c").unwrap();
        let arg2 = CString::new("echo MINI-OK").unwrap();
        let mut args = [file.as_ptr() as *mut c_char, arg1.as_ptr() as *mut c_char, arg2.as_ptr() as *mut c_char, ptr::null_mut()];

        let mut stdio: [UvStdioContainer; 3] = [
            UvStdioContainer { flags: 0, data: UvStdioData { stream: ptr::null_mut() } },
            UvStdioContainer { flags: UV_CREATE_PIPE | UV_WRITABLE_PIPE, data: UvStdioData { stream: out as *mut c_void } },
            UvStdioContainer { flags: 0, data: UvStdioData { stream: ptr::null_mut() } },
        ];
        let opts = UvProcessOptions {
            exit_cb: Some(mini_exit),
            file: file.as_ptr(),
            args: args.as_mut_ptr(),
            env: ptr::null_mut(),
            cwd: ptr::null(),
            flags: 0,
            stdio_count: 3,
            stdio: stdio.as_mut_ptr(),
            uid: 0,
            gid: 0,
        };
        let m_ptr = Box::into_raw(m);
        *(out as *mut *mut Mini) = m_ptr;
        let spawn_rc = uv_spawn(lp.as_ptr(), proc, &opts);
        // PROBE: uv_handle_t { data(0), loop_(8), type(16), flags(20) }
        let typev = *(out.add(16 / 8) as *mut c_int);
        let flags = *(out.add(20 / 8) as *mut c_int);
        eprintln!("[mini] spawn={} type={} flags=0x{:x}", spawn_rc, typev, flags);
        assert_eq!(spawn_rc, 0, "spawn");
        *(proc as *mut *mut Mini) = m_ptr;
        let rs = uv_read_start(out as *mut UvStream, Some(mini_alloc), Some(mini_read));
        eprintln!("[mini] spawn={} read_start={}", spawn_rc, rs);
        assert_eq!(rs, 0, "read_start must not be ENOTCONN");

        while (*m_ptr).done.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            uv_run(lp.as_ptr(), UV_RUN_ONCE);
        }
        let close_rc;
        uv_read_stop(out as *mut UvStream);
        uv_close(out as *mut UvHandle, None);
        // P3 (AUDIT-2026-09-07): the process handle was never closed, so
        // uv_loop_close returned EBUSY and the result was ignored — the
        // test leaked the handle. Close it and drain the loop so the
        // close callbacks run, then REQUIRE a clean close.
        uv_close(proc as *mut UvHandle, None);
        while uv_run(lp.as_ptr(), UV_RUN_ONCE) != 0 {}
        close_rc = uv_loop_close(lp.as_ptr());
        // P3: from_bytes_with_nul_unchecked panicked if got_len hit the
        // 64-byte cap with no terminator (index out of bounds) — read the
        // buffer defensively instead.
        let got_buf = &(*m_ptr).got;
        let gl = ((*m_ptr).got_len as usize).min(got_buf.len());
        let got = if gl < got_buf.len() {
            CStr::from_bytes_with_nul(&got_buf[..=gl])
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_else(|_| String::from_utf8_lossy(&got_buf[..gl]).into_owned())
        } else {
            String::from_utf8_lossy(&got_buf[..gl]).into_owned()
        };
        eprintln!("[mini] close_rc={} got={:?}", close_rc, got);
        assert_eq!(close_rc, 0, "loop must close cleanly once every handle is closed");
        assert!(got.contains("MINI-OK"), "child stdout must arrive: {got}");
        drop(Box::from_raw(m_ptr));
        libc::free(lp.as_ptr() as *mut c_void);
        }
    }
}

// ffi-3 pin: these must mirror deps/libuv/include/uv.h (uv_poll_event bits).
// UV_DISCONNECT was 0, which would make the first uv_poll consumer silently
// never observe disconnects (libuv defines it as 4, uv.h:913).
#[cfg(test)]
mod poll_event_bits {
    use super::*;

    #[test]
    fn uv_poll_event_bits_match_libuv() {
        assert_eq!(UV_READABLE, 1);
        assert_eq!(UV_WRITABLE, 2);
        assert_eq!(UV_DISCONNECT, 4);
    }
}
