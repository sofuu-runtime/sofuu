// rt/fs.rs — async file I/O on libuv (PLAN-RUST-MIGRATION M2).
//
// Port of the deleted `src/io/fs.c`, semantics verbatim: sofuu.fs.readFile /
// writeFile / appendFile / exists / readdir / mkdir{recursive} / rm /
// readFileBytes. Request structs live in Boxes (indexed by the malloc'd
// uv_fs_t's leading `data` field); the uv_fs_t storages are freed by the
// request's final callback, exactly like the C calloc/free pairing.
//
// C symbol replaced: `mod_fs_register` (engine.c calls it unchanged).

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;

use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};
use sofuu_ffi::uv::{self, UvBuf, UvFs};

use crate::rt::event_loop::sofuu_loop_get;
use crate::rt::promise::{
    sofuu_flush_jobs, sofuu_promise_new, sofuu_promise_reject_str, sofuu_promise_resolve,
    PromiseHandle,
};

// libuv requests are allocated at their true size via the C shim.
//
// MS4.4: a request block is fixed-size and carries no state across
// `uv_fs_req_cleanup`, so the completion path recycles it instead of
// returning it to malloc. A readFile does 4 requests (open/fstat/read/close);
// the old path paid 4 malloc/free pairs per file.
thread_local! {
    static FS_REQ_POOL: RefCell<FsRequestPool> = const { RefCell::new(FsRequestPool(Vec::new())) };
}
const FS_REQ_POOL_MAX: usize = 128;

struct FsRequestPool(Vec<*mut UvFs>);

impl Drop for FsRequestPool {
    fn drop(&mut self) {
        for req in self.0.drain(..) {
            // SAFETY: only completed, cleaned requests enter the pool.
            unsafe { libc::free(req.cast()) };
        }
    }
}

fn fs_req_alloc() -> *mut UvFs {
    let req = FS_REQ_POOL.with(|p| p.borrow_mut().0.pop());
    match req {
        Some(req) => {
            // SAFETY: pooled blocks are exactly sofuu_uv_fs_size() bytes and
            // are no longer referenced by libuv after req_cleanup.
            unsafe {
                ptr::write_bytes(req as *mut u8, 0, uv::sofuu_uv_fs_size());
            }
            req
        }
        // SAFETY: libuv defines the size; the caller handles allocation failure.
        None => unsafe { libc::malloc(uv::sofuu_uv_fs_size()) as *mut UvFs },
    }
}

/// Return a completed fs request to the pool.
///
/// # Safety
/// `req` must be a block from `fs_req_alloc`, and `uv_fs_req_cleanup` must
/// already have released its owned resources.
unsafe fn fs_req_free(req: *mut UvFs) {
    if req.is_null() {
        return;
    }
    let pooled = FS_REQ_POOL.with(|p| {
        let mut p = p.borrow_mut();
        if p.0.len() < FS_REQ_POOL_MAX {
            p.0.push(req);
            true
        } else {
            false
        }
    });
    if !pooled {
        // SAFETY: req is either free here or owned by the pool.
        unsafe { libc::free(req as *mut c_void); }
    }
}

/// C error formatting: uv_strerror(neg_errno) — the helper mirrors fs.c.
fn uv_err_str(err: c_int) -> CString {
    // SAFETY: uv_strerror returns a static string.
    let p = unsafe { uv::uv_strerror(err) };
    if p.is_null() {
        CString::new("unknown error").unwrap_or_default()
    } else {
        CString::new(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()).unwrap_or_default()
    }
}

/// Reject a promise synchronously created for an openat error (M3.2).
///
/// # Safety
/// `ctx` must be a live QuickJS context.
unsafe fn rejected_promise(ctx: *mut JSContext, errno: c_int) -> JSValue {
    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);
    if !out.is_null() {
        let msg = CString::new(std::io::Error::from_raw_os_error(errno).to_string())
            .unwrap_or_default();
        sofuu_promise_reject_str(out, msg.as_ptr());
        sofuu_flush_jobs(ctx);
    }
    promise
}

// ── read_file: open → fstat → read → close → resolve ─────────────────

/// proc-4: readFile refuses to buffer more than 256MB (the JS string for it
/// would need the same again; the 2^30−1 char cap would reject far above
/// this anyway). Oversize stat claims reject up front.
const READ_FILE_MAX: u64 = 1 << 28;
/// proc-4: when fstat's size is 0 or a lie (FIFOs, procfs-style nodes), the
/// read grows the buffer in chunks of this size until EOF instead of
/// trusting the stat.
const READ_CHUNK: usize = 64 * 1024;

struct ReadReq {
    promise: *mut PromiseHandle, /* NULL after resolve/reject */
    fd: c_int,
    buf: Vec<u8>,
    path: CString,
    /* proc-4: bytes read so far + the stat's size claim (0 when unknown) —
     * the chunk loop reads until EOF, never trusting st_size alone. */
    offset: usize,
    fsize: u64,
}

/// # Safety
/// Invoked by libuv; `req_fs->data` holds the uniquely owned `Box<ReadReq>`.
unsafe extern "C" fn rf_close_cb(req_fs: *mut UvFs) {
    // SAFETY: req_fs is a live uv_fs_t whose data points at the Box.
    uv::uv_fs_req_cleanup(req_fs);
    let r = *(req_fs as *mut *mut ReadReq);
    fs_req_free(req_fs);
    drop(Box::from_raw(r)); /* frees path + buf */
}

/// # Safety
/// Invoked by libuv; `req_fs->data` holds the live `ReadReq` pointer.
unsafe extern "C" fn rf_read_cb(req_fs: *mut UvFs) {
    // SAFETY: live request; result read via shim BEFORE cleanup.
    let r = *(req_fs as *mut *mut ReadReq);
    let n = uv::sofuu_uv_fs_result(req_fs);
    uv::uv_fs_req_cleanup(req_fs);
    fs_req_free(req_fs);

    let ctx = (*(*r).promise).ctx;

    if n < 0 {
        sofuu_promise_reject_str((*r).promise, uv_err_str(n as c_int).as_ptr());
        (*r).promise = ptr::null_mut();
        /* Close the fd */
        let cr = fs_req_alloc();
        *(cr as *mut *mut ReadReq) = r;
        uv::uv_fs_close(sofuu_loop_get(), cr, (*r).fd as u64, Some(rf_close_cb));
        return;
    }

    /* proc-4: chunk loop — accumulate until EOF (n == 0) or the stat size
     * is consumed. The buffer already has room for one more chunk; grow it
     * only when the next read would overflow it. */
    let r_ref = &mut *r;
    r_ref.offset += n as usize;
    let more_needed = if r_ref.fsize > 0 {
        (r_ref.offset as u64) < r_ref.fsize && n > 0
    } else {
        n > 0
    };

    if more_needed {
        if r_ref.offset + READ_CHUNK > r_ref.buf.len() {
            r_ref.buf.resize(r_ref.offset + READ_CHUNK, 0);
        }
        let rr = fs_req_alloc();
        *(rr as *mut *mut ReadReq) = r;
        let buf = UvBuf {
            base: r_ref.buf.as_mut_ptr().add(r_ref.offset) as *mut c_char,
            len: r_ref.buf.len() - r_ref.offset,
        };
        /* offset −1 = "use the fd's file position" (pread would fail with
         * ESPIPE on FIFOs); uv advances the position per read. */
        uv::uv_fs_read(sofuu_loop_get(), rr, (*r).fd as u64, &buf, 1, -1, Some(rf_read_cb));
        return;
    }

    let len = r_ref.offset;
    let str_v = qjs::JS_NewStringLen(ctx, (*r).buf.as_ptr() as *const c_char, len);
    if qjs::is_exception(str_v) {
        /* P1-11: a failed build (OOM, or a file beyond the 2^30−1 char
         * cap; invalid UTF-8 does NOT take this path — QuickJS maps it
         * to U+FFFD) leaves an exception-tagged value + a pending
         * exception. Resolving the promise with the tag is UB — reject
         * the readFile promise instead. */
        let exc = qjs::sofuu_js_get_exception(ctx);
        qjs::sofuu_js_free_value(ctx, exc);
        sofuu_promise_reject_str(
            (*r).promise,
            c"file could not be converted to a string (out of memory)".as_ptr(),
        );
    } else {
        sofuu_promise_resolve((*r).promise, str_v);
    }
    qjs::sofuu_js_free_value(ctx, str_v);
    sofuu_flush_jobs(ctx);
    (*r).promise = ptr::null_mut();

    /* Close the fd */
    let cr = fs_req_alloc();
    *(cr as *mut *mut ReadReq) = r;
    uv::uv_fs_close(sofuu_loop_get(), cr, (*r).fd as u64, Some(rf_close_cb));
}

unsafe extern "C" fn rf_open_cb(req_fs: *mut UvFs) {
    // SAFETY: live request; result saved before cleanup.
    let r = *(req_fs as *mut *mut ReadReq);
    let result = uv::sofuu_uv_fs_result(req_fs);
    uv::uv_fs_req_cleanup(req_fs);
    fs_req_free(req_fs);

    if result < 0 {
        sofuu_promise_reject_str((*r).promise, uv_err_str(result as c_int).as_ptr());
        drop(Box::from_raw(r)); /* frees path + buf */
        return;
    }
    (*r).fd = result as c_int;
    rf_after_open(r);
}

unsafe fn rf_after_open(r: *mut ReadReq) {
    /* Synchronous fstat to get file size */
    let st = fs_req_alloc();
    uv::uv_fs_fstat(sofuu_loop_get(), st, (*r).fd as u64, None);
    let sz = uv::sofuu_uv_fs_stat_size(st);
    uv::uv_fs_req_cleanup(st);
    libc::free(st as *mut c_void);

    /* proc-4: refuse to buffer a stat claim beyond the read cap. */
    if sz > READ_FILE_MAX {
        sofuu_promise_reject_str(
            (*r).promise,
            c"readFile: file is over the 256MB read cap".as_ptr(),
        );
        (*r).promise = ptr::null_mut();
        let cr = fs_req_alloc();
        *(cr as *mut *mut ReadReq) = r;
        uv::uv_fs_close(sofuu_loop_get(), cr, (*r).fd as u64, Some(rf_close_cb));
        return;
    }

    /* proc-4: zero/unknown stat size (FIFOs, procfs nodes) gets one chunk
     * and the EOF loop decides the real length; honest sizes get their
     * exact buffer. Either way the first read asks for a full chunk's
     * window so short reads loop instead of truncating. */
    let first_len = if sz > 0 { sz as usize } else { READ_CHUNK };
    (*r).fsize = sz;
    (*r).offset = 0;
    (*r).buf = vec![0u8; first_len + 1];

    let rr = fs_req_alloc();
    *(rr as *mut *mut ReadReq) = r;
    let buf = UvBuf {
        base: (*r).buf.as_mut_ptr() as *mut c_char,
        len: first_len,
    };
    /* offset −1 = streaming (fd position), not pread — FIFOs fail pread. */
    uv::uv_fs_read(sofuu_loop_get(), rr, (*r).fd as u64, &buf, 1, -1, Some(rf_read_cb));
}

/* ── S1b (2026-10-23): opt-in NATIVE fs root ───────────────────────
 * tools.js has a jail, but an inline/host tool calling sofuu.fs.* directly
 * bypassed it. setRoot() installs one canonical root on this runtime; every
 * fs entry point then resolves relative paths under it and refuses anything
 * that escapes (lexically, or after realpath when the target exists). No
 * root = the previous behaviour, so hosts reading HOME/model paths are
 * unaffected unless they opt in.
 *
 * H-02(c)/R-24 (2026-10-29): the POLICY is the second, always-on layer.
 * setRoot() is one host's private jail; `fs.write` / `fs.read` + `fs.roots`
 * is the shared policy every surface answers to. fs_path_arg applies both, in
 * that order, and hands the caller the canonical path the gates vetted. */
thread_local! {
    static FS_ROOT: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

fn fs_root_now() -> Option<String> {
    FS_ROOT.with(|r| r.borrow().clone())
}

/// Fold `.`/`..` lexically without touching the filesystem. Shared with the
/// policy resolver so the two jail layers agree on what `..` means.
fn lexical_clean(p: &std::path::Path) -> std::path::PathBuf {
    crate::rt::policy::lexical_clean(p)
}

/// True when `p` is inside `root` lexically AND, when the target (or its
/// deepest existing parent) can be canonicalised, after following symlinks.
fn fs_contained(p: &std::path::Path, root: &str) -> bool {
    let root_p = std::path::Path::new(root);
    let real_root = std::fs::canonicalize(root_p).unwrap_or_else(|_| root_p.to_path_buf());
    if !p.starts_with(root_p) && !p.starts_with(&real_root) {
        return false;
    }
    // Walk up to the deepest existing ancestor and fail closed if none can be canonicalized.
    let mut cur = p;
    loop {
        if let Ok(real) = std::fs::canonicalize(cur) {
            return real.starts_with(&real_root);
        }
        match cur.parent() {
            Some(parent) if parent != cur => cur = parent,
            _ => return false,
        }
    }
}

/// Resolve a JS path argument under the active root and the active POLICY.
/// Err carries a THROWN JS value (the caller returns it verbatim).
///
/// # Safety
/// `ctx` must be a live QuickJS context for `v`.
pub(crate) unsafe fn fs_path_arg(
    ctx: *mut JSContext,
    v: JSValueConst,
    label: &str,
    kind: crate::rt::policy::FsKind,
) -> Result<CString, JSValue> {
    let fault_point = match kind {
        crate::rt::policy::FsKind::Read => "fs.read",
        crate::rt::policy::FsKind::Write => "fs.write",
    };
    if let Some(fault) = crate::rt::fault_inject::take_boundary(fault_point) {
        let code = if fault_point == "fs.write" { "E_ENOSPC" } else { "E_NETWORK" };
        let denied = crate::rt::policy::PolicyDenied::new(code, fault_point, fault.message);
        return Err(crate::rt::policy::throw_denied(ctx, &denied));
    }
    let path_ptr = qjs::sofuu_js_to_cstring(ctx, v);
    if path_ptr.is_null() {
        return Err(qjs::sofuu_js_exception());
    }
    let raw = CStr::from_ptr(path_ptr).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, path_ptr);
    let chosen = match fs_root_now() {
        None => raw,
        Some(root) => {
            let cand = if std::path::Path::new(&raw).is_absolute() {
                std::path::PathBuf::from(&raw)
            } else {
                std::path::Path::new(&root).join(&raw)
            };
            let clean = lexical_clean(&cand);
            if !fs_contained(&clean, &root) {
                let msg = format!("{label}: path escapes the native fs root ({root})");
                let cm = CString::new(msg).unwrap_or_default();
                return Err(qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), cm.as_ptr()));
            }
            clean.to_string_lossy().into_owned()
        }
    };
    /* H-02(c)/R-24: the policy layer. gate_fs canonicalises the target (and
     * `fs.roots` + cwd), rejects `..` escapes and symlinks that resolve
     * outside, and returns the vetted path — so the open/stat below can only
     * touch the file that was judged. A denial is a typed throw naming the
     * offending path (`E_PATH_OUTSIDE: …` / `E_PERMISSION_DENIED: …`). */
    let gated = match crate::rt::policy::gate_fs(ctx, kind, &chosen) {
        Ok(p) => p,
        /* R7.3 / H-02(c): a typed throw carrying .code and .rule, not just a
         * prefixed string — `catch (e) { e.code === 'E_PATH_OUTSIDE' }`. */
        Err(denied) => return Err(crate::rt::policy::throw_denied(ctx, &denied)),
    };
    CString::new(gated.to_string_lossy().into_owned()).map_err(|_| {
        let msg = format!("{label}: path contains NUL");
        let cm = CString::new(msg).unwrap_or_default();
        qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), cm.as_ptr())
    })
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_fs_set_root(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"setRoot: path required".as_ptr());
    }
    let p = qjs::sofuu_js_to_cstring(ctx, *argv);
    if p.is_null() {
        return qjs::sofuu_js_exception();
    }
    let raw = CStr::from_ptr(p).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, p);
    let canonical = match std::fs::canonicalize(&raw) {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("setRoot: {e}");
            let cm = CString::new(msg).unwrap_or_default();
            return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), cm.as_ptr());
        }
    };
    if !canonical.is_dir() {
        return qjs::JS_ThrowTypeError(ctx, c"setRoot: not a directory".as_ptr());
    }
    let s = canonical.to_string_lossy().into_owned();
    FS_ROOT.with(|r| *r.borrow_mut() = Some(s.clone()));
    let cs = CString::new(s).unwrap_or_default();
    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
}

/// `fs.chmod(path, mode)` — used by the tool-result spill to keep full
/// outputs 0600. Unix only (a no-op true elsewhere).
///
/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_chmod(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"chmod: path and mode required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "chmod", crate::rt::policy::FsKind::Write) { Ok(p) => p, Err(e) => return e };
    let mv = *argv.add(1);
    if qjs::sofuu_js_is_number(mv) == 0 {
        return qjs::JS_ThrowTypeError(ctx, c"chmod: mode must be a number".as_ptr());
    }
    let mut fm: f64 = 0.0;
    if qjs::JS_ToFloat64(ctx, &mut fm, mv) != 0 {
        return qjs::sofuu_js_exception();
    }
    let mode = fm as u32;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::set_permissions(
            path.to_string_lossy().as_ref(),
            std::fs::Permissions::from_mode(mode),
        ) {
            Ok(_) => qjs::sofuu_js_new_bool(ctx, 1),
            Err(e) => {
                let msg = format!("chmod: {e}");
                let cm = CString::new(msg).unwrap_or_default();
                qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), cm.as_ptr())
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = mode;
        qjs::sofuu_js_new_bool(ctx, 1)
    }
}

/// # Safety
/// QuickJS C callback; no raw arguments are dereferenced.
unsafe extern "C" fn js_fs_clear_root(
    _ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    FS_ROOT.with(|r| *r.borrow_mut() = None);
    qjs::sofuu_js_undefined()
}

/// # Safety
/// QuickJS C callback; `ctx` must be live.
unsafe extern "C" fn js_fs_get_root(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    match fs_root_now() {
        Some(s) => {
            let cs = CString::new(s).unwrap_or_default();
            qjs::sofuu_js_new_string(ctx, cs.as_ptr())
        }
        None => qjs::sofuu_js_null(),
    }
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_read_file(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"readFile: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "readFile", crate::rt::policy::FsKind::Read) { Ok(p) => p, Err(e) => return e };

    let gated_fd = match crate::rt::policy::open_confined_fd(
        ctx,
        crate::rt::policy::FsKind::Read,
        &path.to_string_lossy(),
        libc::O_RDONLY,
        0,
    ) {
        Ok(v) => v,
        Err(crate::rt::policy::OpenError::Denied(d)) => {
            return crate::rt::policy::throw_denied(ctx, &d)
        }
        Err(crate::rt::policy::OpenError::Io(errno)) => return rejected_promise(ctx, errno),
    };

    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);

    let r = Box::into_raw(Box::new(ReadReq {
        promise: out,
        fd: gated_fd.unwrap_or(-1),
        buf: Vec::new(),
        path,
        offset: 0,
        fsize: 0,
    }));
    if gated_fd.is_some() {
        rf_after_open(r);
    } else {
        let req = fs_req_alloc();
        *(req as *mut *mut ReadReq) = r;
        uv::uv_fs_open(sofuu_loop_get(), req, (*r).path.as_ptr(), libc::O_RDONLY, 0, Some(rf_open_cb));
    }

    promise
}

// ── write_file / append_file: open → write → close → resolve ─────────

struct WriteReq {
    promise: *mut PromiseHandle,
    fd: c_int,
    buf: Vec<u8>,
    path: CString,
}

/// # Safety
/// Invoked by libuv; `req_fs->data` holds the uniquely owned `Box<WriteReq>`.
unsafe extern "C" fn wf_close_cb(req_fs: *mut UvFs) {
    uv::uv_fs_req_cleanup(req_fs);
    let r = *(req_fs as *mut *mut WriteReq);
    fs_req_free(req_fs);
    drop(Box::from_raw(r));
}

/// # Safety
/// Invoked by libuv; `req_fs->data` holds the live `WriteReq` pointer.
unsafe extern "C" fn wf_write_cb(req_fs: *mut UvFs) {
    let r = *(req_fs as *mut *mut WriteReq);
    let ctx = (*(*r).promise).ctx;
    let result = uv::sofuu_uv_fs_result(req_fs);
    uv::uv_fs_req_cleanup(req_fs);
    fs_req_free(req_fs);

    if result < 0 {
        sofuu_promise_reject_str((*r).promise, uv_err_str(result as c_int).as_ptr());
    } else {
        /* Pi audit 2026-10-29 (H-02c rider): writeFile/appendFile resolved
         * `undefined`, so a caller that used the result (the reported probe
         * did `.slice(...)`) blew up with "cannot read property 'slice' of
         * undefined" AFTER the write had already succeeded — a success that
         * then looks like a crash. A write now answers with the path it wrote
         * (the gate-vetted one), so success is a usable string and failure is
         * always a typed rejection. Node note: this is deliberately MORE than
         * node's fs.writeFile (which resolves undefined); nothing in this repo
         * depended on the undefined value. */
        let pv = qjs::sofuu_js_new_string(ctx, (*r).path.as_ptr());
        sofuu_promise_resolve((*r).promise, pv);
        qjs::sofuu_js_free_value(ctx, pv); /* resolve borrows; caller frees */
    }
    sofuu_flush_jobs(ctx);
    (*r).promise = ptr::null_mut();

    let cr = fs_req_alloc();
    *(cr as *mut *mut WriteReq) = r;
    uv::uv_fs_close(sofuu_loop_get(), cr, (*r).fd as u64, Some(wf_close_cb));
}

/// # Safety
/// Invoked by libuv; `req_fs->data` holds the live `WriteReq` pointer.
unsafe extern "C" fn wf_open_cb(req_fs: *mut UvFs) {
    let r = *(req_fs as *mut *mut WriteReq);
    let result = uv::sofuu_uv_fs_result(req_fs);
    uv::uv_fs_req_cleanup(req_fs);
    fs_req_free(req_fs);

    if result < 0 {
        sofuu_promise_reject_str((*r).promise, uv_err_str(result as c_int).as_ptr());
        drop(Box::from_raw(r));
        return;
    }
    (*r).fd = result as c_int;
    wf_after_open(r);
}

/// # Safety
/// `r` must be a uniquely owned `Box::into_raw(WriteReq)` with a valid open `fd`.
unsafe fn wf_after_open(r: *mut WriteReq) {
    let wr = fs_req_alloc();
    *(wr as *mut *mut WriteReq) = r;
    let buf = UvBuf {
        base: (*r).buf.as_mut_ptr() as *mut c_char,
        len: (*r).buf.len(),
    };
    uv::uv_fs_write(sofuu_loop_get(), wr, (*r).fd as u64, &buf, 1, -1, Some(wf_write_cb));
}

/// # Safety
/// `ctx`, `path_val`, and `data_val` must be live QuickJS values for this call.
unsafe fn write_impl(
    ctx: *mut JSContext,
    path_val: JSValueConst,
    data_val: JSValueConst,
    flags: c_int,
) -> JSValue {
    let path = match fs_path_arg(ctx, path_val, "writeFile", crate::rt::policy::FsKind::Write) { Ok(p) => p, Err(e) => return e };

    /* proc-5: length-preserving extraction — the C-string round trip
     * truncated content at the first NUL (writeFile('a\0b') wrote "a").
     * JS_ToCStringLen2 reports the real UTF-8 byte length; embedded NULs
     * inside the string survive the copy. */
    let mut data_len: usize = 0;
    let data_ptr = qjs::JS_ToCStringLen2(ctx, &mut data_len, data_val, 0);
    if data_ptr.is_null() {
        return qjs::sofuu_js_exception();
    }
    // SAFETY: data_ptr points at data_len bytes from QuickJS's allocator.
    let data = unsafe { std::slice::from_raw_parts(data_ptr as *const u8, data_len) }.to_vec();
    qjs::sofuu_js_free_cstring(ctx, data_ptr);

    let gated_fd = match crate::rt::policy::open_confined_fd(
        ctx,
        crate::rt::policy::FsKind::Write,
        &path.to_string_lossy(),
        flags,
        0o644,
    ) {
        Ok(v) => v,
        Err(crate::rt::policy::OpenError::Denied(d)) => {
            return crate::rt::policy::throw_denied(ctx, &d)
        }
        Err(crate::rt::policy::OpenError::Io(errno)) => return rejected_promise(ctx, errno),
    };

    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);

    let r = Box::into_raw(Box::new(WriteReq {
        promise: out,
        fd: gated_fd.unwrap_or(-1),
        buf: data,
        path,
    }));
    if gated_fd.is_some() {
        wf_after_open(r);
    } else {
        let req = fs_req_alloc();
        *(req as *mut *mut WriteReq) = r;
        /* P1-12 (AUDIT-2026-09-07): O_NOFOLLOW closes the final-component
         * symlink swap window on unconfined paths too. */
        #[cfg(unix)]
        let flags = flags | libc::O_NOFOLLOW;
        uv::uv_fs_open(
            sofuu_loop_get(),
            req,
            (*r).path.as_ptr(),
            flags,
            0o644,
            Some(wf_open_cb),
        );
    }
    promise
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_write_file(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"writeFile: 2 args required".as_ptr());
    }
    write_impl(ctx, *argv, *argv.add(1), libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC)
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_append_file(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"appendFile: 2 args required".as_ptr());
    }
    write_impl(ctx, *argv, *argv.add(1), libc::O_WRONLY | libc::O_CREAT | libc::O_APPEND)
}

// ── exists — sync stat wrapped in a resolved promise ─────────────────

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_exists(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::sofuu_js_new_bool(ctx, 0);
    }
    /* A path outside the native root is "not present" to a probe — no throw. */
    let path = match fs_path_arg(ctx, *argv, "exists", crate::rt::policy::FsKind::Read) {
        Ok(p) => p,
        Err(_) => return qjs::sofuu_js_new_bool(ctx, 0),
    };
    let req = fs_req_alloc();
    let r = uv::uv_fs_stat(sofuu_loop_get(), req, path.as_ptr(), None);
    uv::uv_fs_req_cleanup(req);
    fs_req_free(req);

    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);
    sofuu_promise_resolve(out, qjs::sofuu_js_new_bool(ctx, if r == 0 { 1 } else { 0 }));
    promise
}

// ── readdir — sync scandir wrapped in a resolved promise ─────────────

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_readdir(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"readdir: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "readdir", crate::rt::policy::FsKind::Read) { Ok(p) => p, Err(e) => return e };
    let req = fs_req_alloc();
    let r = uv::uv_fs_scandir(sofuu_loop_get(), req, path.as_ptr(), 0, None);

    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);

    if r < 0 {
        uv::uv_fs_req_cleanup(req);
        fs_req_free(req);
        sofuu_promise_reject_str(out, uv_err_str(r).as_ptr());
        return promise;
    }

    let arr = qjs::JS_NewArray(ctx);
    let mut idx: u32 = 0;
    loop {
        let mut ent = uv::UvDirent {
            name: ptr::null(),
            d_type: 0,
        };
        if uv::uv_fs_scandir_next(req, &mut ent) == uv::UV_EOF {
            break;
        }
        // SAFETY: ent.name is NUL-terminated during the scandir iteration.
        let name = CStr::from_ptr(ent.name).to_string_lossy();
        let sv = qjs::sofuu_js_new_string(ctx, ent.name);
        qjs::JS_SetPropertyUint32(ctx, arr, idx, sv);
        let _ = name;
        idx += 1;
    }
    uv::uv_fs_req_cleanup(req);
    fs_req_free(req);

    sofuu_promise_resolve(out, arr);
    qjs::sofuu_js_free_value(ctx, arr); /* resolve dups it */
    promise
}

// ── mkdir — sync uv calls wrapped in a pre-resolved promise ──────────
// Recursive: creates missing parents when opts.recursive is truthy.

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_mkdir(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"mkdir: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "mkdir", crate::rt::policy::FsKind::Write) { Ok(p) => p, Err(e) => return e };
    let path_bytes = path.as_bytes();

    let mut recursive = 0;
    if argc > 1 && qjs::is_object(*argv.add(1)) {
        let rv = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"recursive".as_ptr());
        recursive = qjs::JS_ToBool(ctx, rv);
        qjs::sofuu_js_free_value(ctx, rv);
    }

    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);
    let r: c_int;

    if recursive == 0 {
        let req = fs_req_alloc();
        r = uv::uv_fs_mkdir(sofuu_loop_get(), req, path.as_ptr(), 0o755, None);
        uv::uv_fs_req_cleanup(req);
        fs_req_free(req);
    } else {
        /* Recursive: mkdir every path component (left to right), ignoring
         * EEXIST — the C port also scanned for an existing ancestor, but its
         * mkdir loop always started from the path root anyway, so the scan
         * had no observable effect and is dropped here. */
        let mut bytes = path_bytes.to_vec();
        // strip trailing slashes (C: while (n > 0 && copy[n-1] == '/') ...)
        let mut n = bytes.len();
        while n > 0 && bytes[n - 1] == b'/' {
            bytes.truncate(n - 1);
            n -= 1;
        }
        let result: c_int;
        let mut s = 0usize;
        loop {
            if s == bytes.len() || bytes[s] == b'/' {
                let prefix = if s == 0 && bytes.first() == Some(&b'/') {
                    CString::new("/").unwrap_or_default()
                } else {
                    // SAFETY: no interior NUL (bytes came from a C string).
                    CString::new(&bytes[..s]).unwrap_or_default()
                };
                let p = if prefix.as_bytes().is_empty() { c"/".as_ptr() } else { prefix.as_ptr() };
                let req = fs_req_alloc();
                let er = uv::uv_fs_mkdir(sofuu_loop_get(), req, p, 0o755, None);
                uv::uv_fs_req_cleanup(req);
                fs_req_free(req);
                if er < 0 && er != uv::UV_EEXIST {
                    result = er;
                    break;
                }
                if s == bytes.len() {
                    result = 0;
                    break;
                }
            }
            s += 1;
        }
        r = result;
    }

    if r == 0 {
        sofuu_promise_resolve(out, qjs::sofuu_js_undefined());
    } else {
        sofuu_promise_reject_str(out, uv_err_str(r).as_ptr());
    }

    promise
}

// ── rm — sync unlink with rmdir fallback, in a pre-resolved promise ──
// Does not recurse into non-empty dirs. UV_ENOENT is success (no-op).

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_rm(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"rm: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "rm", crate::rt::policy::FsKind::Write) { Ok(p) => p, Err(e) => return e };
    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);

    let req = fs_req_alloc();
    let mut r = uv::uv_fs_unlink(sofuu_loop_get(), req, path.as_ptr(), None);
    uv::uv_fs_req_cleanup(req);
    fs_req_free(req);
    if r == uv::UV_EISDIR || r == uv::UV_EPERM {
        /* Likely a directory (or a dir where unlink is denied) — try rmdir. */
        let req2 = fs_req_alloc();
        r = uv::uv_fs_rmdir(sofuu_loop_get(), req2, path.as_ptr(), None);
        uv::uv_fs_req_cleanup(req2);
        fs_req_free(req2);
    }
    /* UV_ENOENT is treated as success: rm of a missing path is a no-op. */
    if r == 0 || r == uv::UV_ENOENT {
        sofuu_promise_resolve(out, qjs::sofuu_js_undefined());
    } else {
        sofuu_promise_reject_str(out, uv_err_str(r).as_ptr());
    }

    promise
}

// ── readFileBytes — binary read returning a Uint8Array ───────────────

struct RfbReq {
    promise: *mut PromiseHandle,
    fd: c_int,
    buf: Vec<u8>,
    path: CString,
}

/// # Safety
/// Invoked by libuv; `req_fs->data` holds the uniquely owned `Box<RfbReq>`.
unsafe extern "C" fn rfb_close_cb(req_fs: *mut UvFs) {
    uv::uv_fs_req_cleanup(req_fs);
    let r = *(req_fs as *mut *mut RfbReq);
    fs_req_free(req_fs);
    drop(Box::from_raw(r));
}

/// # Safety
/// Invoked by libuv; `req_fs->data` holds the live `RfbReq` pointer.
unsafe extern "C" fn rfb_read_cb(req_fs: *mut UvFs) {
    let r = *(req_fs as *mut *mut RfbReq);
    let n = uv::sofuu_uv_fs_result(req_fs);
    uv::uv_fs_req_cleanup(req_fs);
    fs_req_free(req_fs);

    let ctx = (*(*r).promise).ctx;

    if n < 0 {
        sofuu_promise_reject_str((*r).promise, uv_err_str(n as c_int).as_ptr());
        (*r).promise = ptr::null_mut();
    } else {
        // SAFETY: uv_fs_read wrote exactly n bytes into the spare capacity
        // reserved in rfb_open_cb; the Vec's length now covers only those
        // bytes, so no uninitialized byte is ever observable.
        unsafe { (*r).buf.set_len(n as usize) };
        /* MS1.2: hand the Vec to QuickJS as an external ArrayBuffer and view
         * it as a Uint8Array — zero copies. The old path allocated a second
         * `n`-byte Uint8Array and memcpy'd the whole read into it, doubling
         * the transient peak for a 256 MB file. `create_typed_view` consumes
         * the ArrayBuffer reference; the free_vec_u8_cb destructor returns
         * the Vec when JS collects the view. */
        let bytes = unsafe { std::mem::take(&mut (*r).buf) };
        let ab = unsafe { crate::rt::zerocopy::new_zerocopy_u8_buffer(ctx, bytes) };
        if qjs::is_exception(ab) {
            qjs::sofuu_js_free_value(ctx, ab);
            sofuu_promise_reject_str((*r).promise, c"failed to allocate Uint8Array".as_ptr());
            (*r).promise = ptr::null_mut();
        } else {
            let arr = unsafe {
                crate::rt::zerocopy::create_typed_view(ctx, ab, "Uint8Array", None, None)
            };
            if qjs::is_exception(arr) {
                qjs::sofuu_js_free_value(ctx, arr);
                sofuu_promise_reject_str((*r).promise, c"failed to allocate Uint8Array".as_ptr());
                (*r).promise = ptr::null_mut();
            } else {
                sofuu_promise_resolve((*r).promise, arr);
                qjs::sofuu_js_free_value(ctx, arr);
            }
        }
        sofuu_flush_jobs(ctx);
    }

    let cr = fs_req_alloc();
    *(cr as *mut *mut RfbReq) = r;
    uv::uv_fs_close(sofuu_loop_get(), cr, (*r).fd as u64, Some(rfb_close_cb));
}

/// # Safety
/// Invoked by libuv; `req_fs->data` holds the live `RfbReq` pointer.
unsafe extern "C" fn rfb_open_cb(req_fs: *mut UvFs) {
    let r = *(req_fs as *mut *mut RfbReq);
    let result = uv::sofuu_uv_fs_result(req_fs);
    uv::uv_fs_req_cleanup(req_fs);
    fs_req_free(req_fs);

    if result < 0 {
        sofuu_promise_reject_str((*r).promise, uv_err_str(result as c_int).as_ptr());
        drop(Box::from_raw(r));
        return;
    }
    (*r).fd = result as c_int;
    rfb_after_open(r);
}

/// # Safety
/// `r` must be a uniquely owned `Box::into_raw(RfbReq)` with a valid open `fd`.
unsafe fn rfb_after_open(r: *mut RfbReq) {
    let st = fs_req_alloc();
    uv::uv_fs_fstat(sofuu_loop_get(), st, (*r).fd as u64, None);
    let sz = uv::sofuu_uv_fs_stat_size(st);
    uv::uv_fs_req_cleanup(st);
    libc::free(st as *mut c_void);

    // P3 (AUDIT-2026-09-07) pf-2: the buffer is reserved WITHOUT zeroing —
    // the old `vec![0u8; sz]` memset the whole file before uv_fs_read
    // overwrote it (2× memory traffic). The Vec stays len 0 (clippy::uninit_vec
    // clean) until the read lands: rfb_read_cb set_len's exactly the n bytes
    // uv wrote, and an error path drops the Vec without ever observing the
    // capacity. SAFETY: uv writes only into the spare capacity reserved here.
    let cap = if sz > 0 { sz as usize } else { 1 };
    let b: Vec<u8> = Vec::with_capacity(cap);
    (*r).buf = b;

    let rr = fs_req_alloc();
    *(rr as *mut *mut RfbReq) = r;
    let buf = UvBuf {
        base: (*r).buf.as_mut_ptr() as *mut c_char,
        len: sz as usize,
    };
    uv::uv_fs_read(sofuu_loop_get(), rr, (*r).fd as u64, &buf, 1, 0, Some(rfb_read_cb));
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_read_file_bytes(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"readFileBytes: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "readFileBytes", crate::rt::policy::FsKind::Read) { Ok(p) => p, Err(e) => return e };

    let gated_fd = match crate::rt::policy::open_confined_fd(
        ctx,
        crate::rt::policy::FsKind::Read,
        &path.to_string_lossy(),
        libc::O_RDONLY,
        0,
    ) {
        Ok(v) => v,
        Err(crate::rt::policy::OpenError::Denied(d)) => {
            return crate::rt::policy::throw_denied(ctx, &d)
        }
        Err(crate::rt::policy::OpenError::Io(errno)) => return rejected_promise(ctx, errno),
    };

    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);

    let r = Box::into_raw(Box::new(RfbReq {
        promise: out,
        fd: gated_fd.unwrap_or(-1),
        buf: Vec::new(),
        path,
    }));
    if gated_fd.is_some() {
        rfb_after_open(r);
    } else {
        let req = fs_req_alloc();
        *(req as *mut *mut RfbReq) = r;
        uv::uv_fs_open(sofuu_loop_get(), req, (*r).path.as_ptr(), libc::O_RDONLY, 0, Some(rfb_open_cb));
    }

    promise
}

// ── realpath — canonicalize via std::fs (SYMLINK-AWARE jail primitive) ─
// P1-4 (AUDIT-2026-09-01): the write jail used to be purely lexical, so a
// symlink inside the project pointing outside it passed the prefix check
// and write_file/edit_file could write through the link. Callers
// (tools.js mustBeInRoot) now resolve the realpath of BOTH the target and
// the project root before the prefix comparison — the same check
// std::fs::canonicalize makes resistant to symlinks, `..`, and case
// tricks. Resolved promise: string canonical path, or reject on missing
// path / failure (a jail check on a nonexistent target falls back to the
// lexical result in the JS caller).

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_realpath(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"realpath: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "realpath", crate::rt::policy::FsKind::Read) { Ok(p) => p, Err(e) => return e };
    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);

    match std::fs::canonicalize(path.to_string_lossy().as_ref()) {
        Ok(canonical) => {
            /* The lexical check cannot see a symlink; the realpath can. */
            if let Some(root) = fs_root_now() {
                if !canonical.starts_with(std::path::Path::new(&root)) {
                    let msg = format!("realpath: target escapes the native fs root ({root})");
                    let c = CString::new(msg).unwrap_or_default();
                    sofuu_promise_reject_str(out, c.as_ptr());
                    return promise;
                }
            }
            let s = canonical.to_string_lossy().into_owned();
            let c = CString::new(s).unwrap_or_default();
            let sv = qjs::sofuu_js_new_string(ctx, c.as_ptr());
            sofuu_promise_resolve(out, sv);
            qjs::sofuu_js_free_value(ctx, sv); /* resolve borrows; caller frees */
        }
        Err(e) => {
            let msg = format!("realpath: {e}");
            let c = CString::new(msg).unwrap_or_default();
            sofuu_promise_reject_str(out, c.as_ptr());
        }
    }
    promise
}

// ── isSymlink — one lstat for the reader jail (S1, 2026-10-23) ───────
// tools.js walk() must not descend into or read a symlink that leaves the
// project. Canonicalising every entry costs a component walk per file; one
// lstat tells the walker whether canonicalisation is needed at all. Missing
// or unreadable paths answer false (the following read/report handles them).

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_is_symlink(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"isSymlink: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "isSymlink", crate::rt::policy::FsKind::Read) { Ok(p) => p, Err(_) => return qjs::sofuu_js_new_bool(ctx, 0) };
    let is_link = std::fs::symlink_metadata(path.to_string_lossy().as_ref())
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false);
    qjs::sofuu_js_new_bool(ctx, if is_link { 1 } else { 0 })
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_read_file_sync(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"readFileSync: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "readFileSync", crate::rt::policy::FsKind::Read) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let path_str = path.to_string_lossy();
    let is_utf8 = if argc > 1 {
        let enc_ptr = qjs::sofuu_js_to_cstring(ctx, *argv.add(1));
        if !enc_ptr.is_null() {
            let enc = CStr::from_ptr(enc_ptr).to_string_lossy().to_lowercase();
            qjs::sofuu_js_free_cstring(ctx, enc_ptr);
            enc == "utf8" || enc == "utf-8"
        } else {
            false
        }
    } else {
        false
    };

    let gated_fd = match crate::rt::policy::open_confined_fd(
        ctx,
        crate::rt::policy::FsKind::Read,
        path_str.as_ref(),
        libc::O_RDONLY,
        0,
    ) {
        Ok(v) => v,
        Err(crate::rt::policy::OpenError::Denied(d)) => {
            return crate::rt::policy::throw_denied(ctx, &d)
        }
        Err(crate::rt::policy::OpenError::Io(_)) => {
            return qjs::JS_ThrowInternalError(ctx, c"readFileSync failed".as_ptr())
        }
    };
    let read_bytes = || -> std::io::Result<Vec<u8>> {
        #[cfg(unix)]
        if let Some(fd) = gated_fd {
            use std::io::Read as _;
            use std::os::unix::io::FromRawFd;
            let mut f = std::fs::File::from_raw_fd(fd);
            let mut buf = Vec::new();
            f.read_to_end(&mut buf)?;
            return Ok(buf);
        }
        std::fs::read(path_str.as_ref())
    };
    if is_utf8 {
        match read_bytes().and_then(|b| String::from_utf8(b).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))) {
            Ok(content) => {
                let Ok(c_str) = CString::new(content) else {
                    return qjs::JS_ThrowInternalError(ctx, c"invalid utf8 in file".as_ptr());
                };
                qjs::sofuu_js_new_string(ctx, c_str.as_ptr())
            }
            Err(_) => qjs::JS_ThrowInternalError(ctx, c"readFileSync failed".as_ptr()),
        }
    } else {
        match read_bytes() {
            Ok(bytes) => {
                let ab = qjs::JS_NewArrayBufferCopy(ctx, bytes.as_ptr(), bytes.len());
                if qjs::is_exception(ab) {
                    return ab;
                }
                let global = qjs::sofuu_js_get_global_object(ctx);
                let ctor = qjs::sofuu_js_get_property_str(ctx, global, c"Uint8Array".as_ptr());
                qjs::sofuu_js_free_value(ctx, global);
                let arr = qjs::JS_CallConstructor(ctx, ctor, 1, &ab);
                qjs::sofuu_js_free_value(ctx, ab);
                qjs::sofuu_js_free_value(ctx, ctor);
                arr
            }
            Err(_) => qjs::JS_ThrowInternalError(ctx, c"readFileSync failed".as_ptr()),
        }
    }
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_write_file_sync(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"writeFileSync: path and data required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "writeFileSync", crate::rt::policy::FsKind::Write) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let data_val = *argv.add(1);
    let path_str = path.to_string_lossy();

    let write_bytes = |bytes: &[u8]| -> bool {
        let gated_fd = match crate::rt::policy::open_confined_fd(
            ctx,
            crate::rt::policy::FsKind::Write,
            path_str.as_ref(),
            libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC,
            0o644,
        ) {
            Ok(v) => v,
            Err(_) => return false,
        };
        #[cfg(unix)]
        if let Some(fd) = gated_fd {
            use std::io::Write as _;
            use std::os::unix::io::FromRawFd;
            let mut f = std::fs::File::from_raw_fd(fd);
            return f.write_all(bytes).is_ok();
        }
        let _ = gated_fd;
        std::fs::write(path_str.as_ref(), bytes).is_ok()
    };

    let mut off: usize = 0;
    let mut len: usize = 0;
    let ab = qjs::JS_GetTypedArrayBuffer(ctx, data_val, &mut off, &mut len, std::ptr::null_mut());
    if !qjs::is_exception(ab) {
        let mut ab_len: usize = 0;
        let ptr = qjs::JS_GetArrayBuffer(ctx, &mut ab_len, ab);
        qjs::sofuu_js_free_value(ctx, ab);
        if !ptr.is_null() && off.checked_add(len).is_some_and(|end| end <= ab_len) {
            // SAFETY: the checked view lies entirely in the buffer. The
            // synchronous write does not call JavaScript while borrowing it.
            let slice = std::slice::from_raw_parts(ptr.add(off), len);
            if !write_bytes(slice) {
                return qjs::JS_ThrowInternalError(ctx, c"writeFileSync failed".as_ptr());
            }
            return qjs::sofuu_js_undefined();
        }
    } else {
        let exc = qjs::sofuu_js_get_exception(ctx);
        qjs::sofuu_js_free_value(ctx, exc);
    }

    let str_ptr = qjs::sofuu_js_to_cstring(ctx, data_val);
    if str_ptr.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"writeFileSync: data must be string or Buffer".as_ptr());
    }
    let text = CStr::from_ptr(str_ptr).to_bytes().to_vec();
    qjs::sofuu_js_free_cstring(ctx, str_ptr);
    if !write_bytes(&text) {
        return qjs::JS_ThrowInternalError(ctx, c"writeFileSync failed".as_ptr());
    }
    qjs::sofuu_js_undefined()
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_exists_sync(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::sofuu_js_new_bool(ctx, 0);
    }
    let path = match fs_path_arg(ctx, *argv, "existsSync", crate::rt::policy::FsKind::Read) {
        Ok(p) => p,
        Err(_) => return qjs::sofuu_js_new_bool(ctx, 0),
    };
    let path_str = path.to_string_lossy();
    let exists = std::path::Path::new(path_str.as_ref()).exists();
    qjs::sofuu_js_new_bool(ctx, if exists { 1 } else { 0 })
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_readdir_sync(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"readdirSync: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "readdirSync", crate::rt::policy::FsKind::Read) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let path_str = path.to_string_lossy();
    match std::fs::read_dir(path_str.as_ref()) {
        Ok(entries) => {
            let arr = qjs::JS_NewArray(ctx);
            let mut idx: u32 = 0;
            for entry in entries.flatten() {
                if let Ok(name) = entry.file_name().into_string() {
                    let Ok(c_name) = CString::new(name) else { continue };
                    let s = qjs::sofuu_js_new_string(ctx, c_name.as_ptr());
                    qjs::JS_SetPropertyUint32(ctx, arr, idx, s);
                    idx += 1;
                }
            }
            arr
        }
        Err(_) => qjs::JS_ThrowInternalError(ctx, c"readdirSync failed".as_ptr()),
    }
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_mkdir_sync(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"mkdirSync: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "mkdirSync", crate::rt::policy::FsKind::Write) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let path_str = path.to_string_lossy();
    if std::fs::create_dir_all(path_str.as_ref()).is_err() {
        return qjs::JS_ThrowInternalError(ctx, c"mkdirSync failed".as_ptr());
    }
    qjs::sofuu_js_undefined()
}

/// Atomic replace primitive. `std::fs::rename` is atomic on POSIX when both
/// paths live on the same filesystem, which is the one property a caller
/// needs to swap a fully-written temp file into place. Both ends are jailed
/// as writes, so a rename can never move data out of (or into) the native
/// root. Kept generic on purpose: no caller-specific semantics live here.
/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_rename_sync(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 2 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"renameSync: from and to required".as_ptr());
    }
    let from = match fs_path_arg(ctx, *argv, "renameSync", crate::rt::policy::FsKind::Write) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let to = match fs_path_arg(
        ctx,
        *argv.add(1),
        "renameSync",
        crate::rt::policy::FsKind::Write,
    ) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if std::fs::rename(
        from.to_string_lossy().as_ref(),
        to.to_string_lossy().as_ref(),
    )
    .is_err()
    {
        return qjs::JS_ThrowInternalError(ctx, c"renameSync failed".as_ptr());
    }
    qjs::sofuu_js_undefined()
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_unlink_sync(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"unlinkSync: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "unlinkSync", crate::rt::policy::FsKind::Write) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let path_str = path.to_string_lossy();
    if std::fs::remove_file(path_str.as_ref()).is_err() {
        return qjs::JS_ThrowInternalError(ctx, c"unlinkSync failed".as_ptr());
    }
    qjs::sofuu_js_undefined()
}

/// # Safety
/// QuickJS C callback; `ctx` is live and `argv` has `argc` items when non-null.
unsafe extern "C" fn js_stat_sync(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"statSync: path required".as_ptr());
    }
    let path = match fs_path_arg(ctx, *argv, "statSync", crate::rt::policy::FsKind::Read) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let path_str = path.to_string_lossy();
    match std::fs::metadata(path_str.as_ref()) {
        Ok(meta) => {
            let obj = qjs::sofuu_js_new_object(ctx);
            let size = meta.len() as f64;
            let is_dir = meta.is_dir();
            let is_file = meta.is_file();
            let mtime_ms = meta.modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as f64)
                .unwrap_or(0.0);
            
            qjs::sofuu_js_set_property_str(ctx, obj, c"size".as_ptr(), qjs::sofuu_js_new_float64(ctx, size));
            qjs::sofuu_js_set_property_str(ctx, obj, c"mtimeMs".as_ptr(), qjs::sofuu_js_new_float64(ctx, mtime_ms));
            qjs::sofuu_js_set_property_str(ctx, obj, c"is_dir".as_ptr(), qjs::sofuu_js_new_bool(ctx, if is_dir { 1 } else { 0 }));
            qjs::sofuu_js_set_property_str(ctx, obj, c"is_file".as_ptr(), qjs::sofuu_js_new_bool(ctx, if is_file { 1 } else { 0 }));
            obj
        }
        Err(_) => qjs::JS_ThrowInternalError(ctx, c"statSync failed".as_ptr()),
    }
}

// ── Registration (C symbol replacement for mod_fs_register) ──────────

/// # Safety
/// `ctx` must be the live engine context (called once at boot).
#[no_mangle]
pub unsafe extern "C" fn mod_fs_register(ctx: *mut JSContext) {
    let global = qjs::sofuu_js_get_global_object(ctx);

    let mut sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());
    if qjs::is_undefined(sofuu_obj) {
        sofuu_obj = qjs::sofuu_js_new_object(ctx);
    }

    let fs = qjs::sofuu_js_new_object(ctx);
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"readFile".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_read_file, c"readFile".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"writeFile".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_write_file, c"writeFile".as_ptr(), 2),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"appendFile".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_append_file, c"appendFile".as_ptr(), 2),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"exists".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_exists, c"exists".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"readdir".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_readdir, c"readdir".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"mkdir".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_mkdir, c"mkdir".as_ptr(), 2),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"rm".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_rm, c"rm".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"readFileBytes".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_read_file_bytes, c"readFileBytes".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"realpath".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_realpath, c"realpath".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"isSymlink".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_is_symlink, c"isSymlink".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"chmod".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_chmod, c"chmod".as_ptr(), 2),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"setRoot".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_fs_set_root, c"setRoot".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"clearRoot".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_fs_clear_root, c"clearRoot".as_ptr(), 0),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"root".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_fs_get_root, c"root".as_ptr(), 0),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"readFileSync".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_read_file_sync, c"readFileSync".as_ptr(), 2),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"writeFileSync".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_write_file_sync, c"writeFileSync".as_ptr(), 2),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"existsSync".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_exists_sync, c"existsSync".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"readdirSync".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_readdir_sync, c"readdirSync".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"mkdirSync".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_mkdir_sync, c"mkdirSync".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"unlinkSync".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_unlink_sync, c"unlinkSync".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"statSync".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_stat_sync, c"statSync".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        fs,
        c"renameSync".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_rename_sync, c"renameSync".as_ptr(), 2),
    );

    qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"fs".as_ptr(), fs);
    qjs::sofuu_js_set_property_str(ctx, global, c"sofuu".as_ptr(), sofuu_obj);
    qjs::sofuu_js_free_value(ctx, global);
}

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ffi::qjs::{self, CtxPtr};
    use std::sync::atomic::{AtomicU32, Ordering};

    fn read_str_global(ctx: *mut JSContext, global: JSValue, name: &CStr) -> String {
        // SAFETY: global is a live object; the returned value is freed here.
        let v = unsafe { qjs::sofuu_js_get_property_str(ctx, global, name.as_ptr()) };
        let s = unsafe { qjs::sofuu_js_to_cstring(ctx, v) };
        let out = if s.is_null() {
            String::new()
        } else {
            // SAFETY: s is a live C string from QuickJS, freed below.
            unsafe { CStr::from_ptr(s).to_string_lossy().into_owned() }
        };
        unsafe { qjs::sofuu_js_free_cstring(ctx, s) };
        unsafe { qjs::sofuu_js_free_value(ctx, v) };
        out
    }

    /// Audit P1-12 regression: a symlink swapped into the FINAL component of
    /// a write path must not be followed. The old open used O_WRONLY|O_CREAT
    /// (no O_NOFOLLOW), so `writeFile('<proj>/link', …)` — with link →
    /// `<outside>/victim.txt` — happily wrote through the link and escaped
    /// the project root. With the fix, the open fails with ELOOP and the
    /// promise rejects; the victim file is untouched. The positive control
    /// proves ordinary in-project writes still work under O_NOFOLLOW.
    /// (The tools.js half of P1-12 — mustBeInRoot returning the canonical
    /// path — is exercised by tests/agent_test.js via ./sofuu.)
    #[cfg(unix)]
    #[test]
    fn write_rejects_symlinked_final_component() {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir()
            .join(format!("sofuu_p112_{}_{}", std::process::id(), seq));
        let proj = tmp.join("proj");
        let victim = tmp.join("victim.txt");
        std::fs::create_dir_all(&proj).unwrap();
        std::fs::write(&victim, b"safe").unwrap();
        std::os::unix::fs::symlink(&victim, proj.join("link")).unwrap();

        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.fs.
        unsafe { mod_fs_register(ctx) };

        let script = CString::new(format!(
            "var rejected = 'no-reject', resolved = false, posOk = false, posErr = ''; \
sofuu.fs.writeFile('{}/link', 'pwned').then(function () {{ resolved = true; }}, \
function (e) {{ rejected = (e && e.message) ? e.message : String(e); }}); \
sofuu.fs.writeFile('{}/real.txt', 'hello').then(function () {{ posOk = true; }}, \
function (e) {{ posErr = (e && e.message) ? e.message : String(e); }});",
            proj.to_string_lossy(),
            proj.to_string_lossy(),
        ))
        .unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<fs-p112>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "fs setup must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: both opens resolve/reject and their handlers run.
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
        let rejected = read_str_global(ctx, global, c"rejected");
        let pos_ok = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"posOk".as_ptr()) };
        let pos_ok_b = unsafe { qjs::JS_ToBool(ctx, pos_ok) };
        unsafe { qjs::sofuu_js_free_value(ctx, pos_ok) };
        let pos_err = read_str_global(ctx, global, c"posErr");

        assert_ne!(rejected, "no-reject", "symlink write must be rejected");
        assert!(
            rejected.contains("symbolic"),
            "ELOOP rejection must name the open failure, got: {rejected}"
        );
        assert_eq!(
            std::fs::read_to_string(&victim).unwrap(),
            "safe",
            "victim file outside the project must be untouched"
        );
        assert!(pos_ok_b == 1, "ordinary in-project write must still succeed");
        assert_eq!(pos_err, "", "positive control must not reject: {pos_err}");
        assert_eq!(
            std::fs::read_to_string(proj.join("real.txt")).unwrap(),
            "hello",
            "positive-control payload must be written verbatim"
        );
        unsafe { qjs::sofuu_js_free_value(ctx, global) };

        // SAFETY: teardown AFTER the loop is closed (M0 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// AUDIT-2026-10-31 P2-11: this "finding" does not reproduce — a
    /// character device reads as an empty result, not as `{}`.
    ///
    /// The audit's probe was `JSON.stringify(sofuu.fs.readFile('/dev/null'))`
    /// without an await, and JSON.stringify of a *pending promise* is "{}" for
    /// every path in every runtime. Awaiting it gives '' (the readFile
    /// contract), and the synchronous form gives a zero-length Uint8Array
    /// (the Node Buffer substitute this API documents). Pinned here so a
    /// future rewrite cannot change either without a test saying so.
    #[cfg(unix)]
    #[test]
    fn read_dev_null_is_empty_not_an_object() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.fs on this fresh context.
        unsafe { mod_fs_register(ctx) };

        let script = CString::new(
            "var asyncVal = 'pending'; \
             sofuu.fs.readFile('/dev/null').then( \
                 function (v) { asyncVal = typeof v + ':' + v.length + ':' + (v === ''); }, \
                 function (e) { asyncVal = 'REJECT:' + e; }); \
             var syncVal = sofuu.fs.readFileSync('/dev/null'); \
             var syncStr = typeof syncVal + ':' + syncVal.length;",
        )
        .unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<fs-p211>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        assert!(!unsafe { qjs::is_exception(r) }, "the probe must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };
        // SAFETY: ctx live on this thread; drain the readFile promise.
        unsafe {
            crate::rt::event_loop::sofuu_loop_run_bounded(
                ctx,
                Some(std::time::Duration::from_secs(30)),
            )
        };

        let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
        let async_val = read_str_global(ctx, global, c"asyncVal");
        let sync_str = read_str_global(ctx, global, c"syncStr");
        unsafe { qjs::sofuu_js_free_value(ctx, global) };

        assert_eq!(async_val, "string:0:true", "readFile('/dev/null') must resolve to ''");
        assert_eq!(sync_str, "object:0", "readFileSync('/dev/null') must be a 0-byte view");

        // SAFETY: teardown AFTER the loop is closed (M0 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
    }

    /// P3 (AUDIT-2026-09-07) pf-2 companion: readFileBytes reserves its
    /// buffer WITHOUT zeroing (capacity only, `set_len(n)` after the read —
    /// the clippy::uninit_vec-clean discipline). This pins the observable
    /// contract end to end: every byte of a 0..=255 payload (NULs and high
    /// bytes included) must come back exactly, and an empty file must give
    /// a zero-length Uint8Array, never garbage or a wrong length.
    #[test]
    fn read_file_bytes_delivers_exact_bytes_from_uninit_capacity() {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir()
            .join(format!("sofuu_rfb_{}_{}", std::process::id(), seq));
        std::fs::create_dir_all(&tmp).unwrap();
        let payload: Vec<u8> = (0..=255u8).collect();
        std::fs::write(tmp.join("bin.dat"), &payload).unwrap();
        std::fs::write(tmp.join("empty.bin"), b"").unwrap();

        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.fs.
        unsafe { mod_fs_register(ctx) };

        let script = CString::new(format!(
            "var got = 'unset', gotEmpty = 'unset'; \
sofuu.fs.readFileBytes('{}/bin.dat').then(function (b) {{ \
var s = ''; for (var i = 0; i < b.length; i++) s += b[i] + ','; \
got = s + 'len=' + b.length; }}, \
function (e) {{ got = 'ERR:' + ((e && e.message) ? e.message : String(e)); }}); \
sofuu.fs.readFileBytes('{}/empty.bin').then(function (b) {{ \
gotEmpty = 'len=' + b.length; }}, \
function (e) {{ gotEmpty = 'ERR:' + ((e && e.message) ? e.message : String(e)); }});",
            tmp.to_string_lossy(),
            tmp.to_string_lossy(),
        ))
        .unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<fs-rfb>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        assert!(!unsafe { qjs::is_exception(r) }, "readFileBytes eval must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: both reads resolve and their handlers run.
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
        let got = read_str_global(ctx, global, c"got");
        let got_empty = read_str_global(ctx, global, c"gotEmpty");
        unsafe { qjs::sofuu_js_free_value(ctx, global) };

        let mut expected = String::new();
        for i in 0..=255u8 {
            expected.push_str(&i.to_string());
            expected.push(',');
        }
        expected.push_str("len=256");
        assert_eq!(got, expected, "256-byte payload must round-trip byte-exact");
        assert_eq!(got_empty, "len=0", "empty file must give a zero-length view");
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Audit P1-11 regression: when JS_NewStringLen fails in rf_read_cb the
    /// returned JSValue is exception-tagged; resolving the readFile promise
    /// with it is UB. Deterministic trigger: JS_SetMemoryLimit caps the JS
    /// heap (8 MB) AFTER the readFile calls are issued but BEFORE the read
    /// completes, so the 32 MB ASCII file's string build OOMs while the
    /// tiny handlers still run. (The audit's original trigger claim — any
    /// invalid-UTF-8/binary file — is wrong: QuickJS maps invalid bytes to
    /// U+FFFD; only OOM and the 2^30−1 char cap throw.) With the fix the
    /// big read rejects cleanly and the runtime stays usable; the positive
    /// control proves ordinary reads under the same limit still resolve.
    #[test]
    fn read_rejects_when_string_build_ooms() {
        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.fs.
        unsafe { mod_fs_register(ctx) };

        let tmp = std::env::temp_dir().join(format!("sofuu_p111_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let big = tmp.join("big.txt");
        let small = tmp.join("small.txt");
        std::fs::write(&big, vec![b'a'; 32 * 1024 * 1024]).unwrap();
        std::fs::write(&small, b"ok").unwrap();

        let script = CString::new(format!(
            "var rejected = 'no-reject', resolved = false, posVal = '', posErr = ''; \
sofuu.fs.readFile('{}').then(function (v) {{ resolved = true; }}, \
function (e) {{ rejected = (e && e.message) ? e.message : String(e); }}); \
sofuu.fs.readFile('{}').then(function (v) {{ posVal = v; }}, \
function (e) {{ posErr = (e && e.message) ? e.message : String(e); }});",
            big.to_string_lossy(),
            small.to_string_lossy(),
        ))
        .unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<fs-p111>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "fs setup must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // P1-11 fault injection: cap the JS heap between issuing the reads
        // and draining them. The 32 MB string build now fails; libc/libuv
        // buffers (the Rust Vec holding file bytes) are not JS allocations
        // and are unaffected.
        // SAFETY: rt is live on this thread.
        unsafe { qjs::JS_SetMemoryLimit(rt, 8 * 1024 * 1024) };

        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
        let rejected = read_str_global(ctx, global, c"rejected");
        let resolved = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"resolved".as_ptr()) };
        let resolved_b = unsafe { qjs::JS_ToBool(ctx, resolved) };
        unsafe { qjs::sofuu_js_free_value(ctx, resolved) };
        let pos_val = read_str_global(ctx, global, c"posVal");
        let pos_err = read_str_global(ctx, global, c"posErr");

        assert!(
            rejected.contains("out of memory"),
            "OOM string build must reject with the out-of-memory error, got: {rejected}"
        );
        assert!(resolved_b == 0, "the failed read must NOT resolve");
        assert_eq!(pos_val, "ok", "small read under the same limit must still resolve");
        assert_eq!(pos_err, "", "positive control must not reject: {pos_err}");
        unsafe { qjs::sofuu_js_free_value(ctx, global) };

        // SAFETY: teardown AFTER the loop is closed (M0 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Audit proc-4 regression: the read was sized from fstat and ran ONCE —
    /// any file whose stat size is 0 (FIFOs, procfs-style nodes) resolved as
    /// EMPTY because st_size said 0 bytes even though content arrives. The
    /// read is now a chunk loop until EOF. A FIFO with a writer proves the
    /// content path; the positive control proves ordinary files still read.
    #[cfg(unix)]
    #[test]
    fn read_file_reads_fifo_to_eof() {
        use std::io::Write;
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir().join(format!("sofuu_proc4a_{}_{}", std::process::id(), seq));
        std::fs::create_dir_all(&tmp).unwrap();
        let fifo = tmp.join("pipe.fifo");
        let cpath = CString::new(fifo.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0, "mkfifo must succeed");

        // The writer blocks in open() until the reader side opens — start
        // it now so the readFile below can't deadlock alone.
        let wpath = fifo.clone();
        let writer = std::thread::spawn(move || {
            let mut f = std::fs::File::create(&wpath).unwrap();
            let _ = f.write_all(b"hello-fifo");
        });

        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.fs.
        unsafe { mod_fs_register(ctx) };

        let script = CString::new(format!(
            "var got = 'unset', err = ''; \
sofuu.fs.readFile('{}').then(function (v) {{ got = v; }}, \
function (e) {{ err = (e && e.message) ? e.message : String(e); }});",
            fifo.to_string_lossy(),
        ))
        .unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<fs-proc4a>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "fs setup must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // Drain: open unblocks, the chunk loop reads to EOF, promise
        // resolves (pre-fix: one 0-sized read → resolves "").
        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };
        writer.join().unwrap();

        let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
        let got = read_str_global(ctx, global, c"got");
        let err = read_str_global(ctx, global, c"err");
        assert_eq!(err, "", "the FIFO read must not reject: {err}");
        assert_eq!(got, "hello-fifo", "zero-stat files must still deliver content");

        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        // SAFETY: teardown AFTER the loop is closed (M0 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Audit proc-4 regression: the allocation was stat_size+1 bytes with no
    /// cap — a stat size beyond the string cap was a straight OOM abort
    /// path. A sparse file larger than the 256MB read cap must reject
    /// cleanly instead.
    #[cfg(unix)]
    #[test]
    fn read_file_rejects_oversize_stat() {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir().join(format!("sofuu_proc4b_{}_{}", std::process::id(), seq));
        std::fs::create_dir_all(&tmp).unwrap();
        let big = tmp.join("sparse.bin");
        // Sparse: set_len costs no real disk on APFS/ext4.
        let f = std::fs::File::create(&big).unwrap();
        f.set_len((1u64 << 28) + 1).unwrap(); // 256MB + 1 — over the cap
        drop(f);

        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.fs.
        unsafe { mod_fs_register(ctx) };

        let script = CString::new(format!(
            "var rejected = 'no-reject', resolved = false; \
sofuu.fs.readFile('{}').then(function (v) {{ resolved = true; }}, \
function (e) {{ rejected = (e && e.message) ? e.message : String(e); }});",
            big.to_string_lossy(),
        ))
        .unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<fs-proc4b>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "fs setup must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
        let rejected = read_str_global(ctx, global, c"rejected");
        let resolved = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"resolved".as_ptr()) };
        let resolved_b = unsafe { qjs::JS_ToBool(ctx, resolved) };
        unsafe { qjs::sofuu_js_free_value(ctx, resolved) };
        unsafe { qjs::sofuu_js_free_value(ctx, global) };

        assert!(
            rejected.contains("cap"),
            "an over-cap stat size must reject naming the cap, got: {rejected}"
        );
        assert!(resolved_b == 0, "the over-cap read must NOT resolve");

        // SAFETY: teardown AFTER the loop is closed (M0 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Audit proc-5 regression: write_impl extracted content through a C
    /// string (CStr::to_bytes) — writeFile('a\u0000b') truncated at the NUL
    /// and wrote "a". Content must be extracted length-exact and land on
    /// disk byte-exact.
    #[cfg(unix)]
    #[test]
    fn write_file_writes_embedded_nul() {
        static SEQ: AtomicU32 = AtomicU32::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir().join(format!("sofuu_proc5_{}_{}", std::process::id(), seq));
        std::fs::create_dir_all(&tmp).unwrap();
        let target = tmp.join("nul.bin");

        let _loop_guard = crate::rt::test_loop_lock();
        // SAFETY: standalone runtime + context (M0 pattern).
        let rt = unsafe { qjs::JS_NewRuntime() };
        let ctx = unsafe { qjs::JS_NewContext(rt) };
        let _ctp = unsafe { CtxPtr::new(ctx) };
        unsafe { crate::rt::event_loop::sofuu_loop_init() };
        // SAFETY: registers sofuu.fs.
        unsafe { mod_fs_register(ctx) };

        let script = CString::new(format!(
            "var err = ''; \
sofuu.fs.writeFile('{}', 'a\\u0000b').then(function () {{}}, \
function (e) {{ err = (e && e.message) ? e.message : String(e); }});",
            target.to_string_lossy(),
        ))
        .unwrap();
        let r = unsafe {
            qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<fs-proc5>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            )
        };
        if unsafe { qjs::is_exception(r) } {
            unsafe { qjs::js_std_dump_error(ctx) };
        }
        assert!(!unsafe { qjs::is_exception(r) }, "fs setup must not throw");
        unsafe { qjs::sofuu_js_free_value(ctx, r) };

        // SAFETY: ctx live on this thread.
        unsafe { crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60))) };

        let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
        let err = read_str_global(ctx, global, c"err");
        unsafe { qjs::sofuu_js_free_value(ctx, global) };
        assert_eq!(err, "", "the NUL write must not reject: {err}");
        assert_eq!(
            std::fs::read(&target).unwrap(),
            b"a\0b",
            "embedded NUL must reach disk byte-exact (pre-fix: 1 byte \"a\")"
        );

        // SAFETY: teardown AFTER the loop is closed (M0 discipline).
        unsafe { crate::rt::event_loop::sofuu_loop_close() };
        unsafe { qjs::JS_FreeContext(ctx) };
        unsafe { qjs::JS_FreeRuntime(rt) };
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
