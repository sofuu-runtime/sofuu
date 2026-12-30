// rt/http_client.rs — the Fetch API over libcurl (PLAN-RUST-MIGRATION M4).
//
// Port of the deleted `src/http/client.c` (1,032 lines), semantics verbatim:
// fetch(url, {method, headers, body}) → Promise<Response> with
// Response.{status,ok,statusText,url,headers.get,text,json,arrayBuffer} and
// streaming Response.body (async iterator over curl write-callback chunks).
// One CURLM multi handle is bridged to the libuv loop via
// CURLMOPT_SOCKETFUNCTION/TIMERFUNCTION + uv_poll sockets + a uv_check_t
// that fulfils stream waiters OUTSIDE curl callbacks (never run JS inside
// curl_multi_socket_action — CURLM_RECURSIVE_API_CALL).
//
// C symbols replaced: `mod_http_client_register` (engine.c calls it
// unchanged) + the global `fetch`/`sofuu.fetch`/`__fetch_stream_*` surface.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_int, c_long, c_void};
use std::ptr;

use sofuu_ffi::curl::{self, Curl, CurlM, CurlSlist};
use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};
use sofuu_ffi::uv::{self, UvCheck, UvHandle, UvPoll, UvTimer};

use crate::rt::event_loop::sofuu_loop_get;
use crate::rt::promise::{
    sofuu_flush_jobs, sofuu_promise_new, sofuu_promise_reject, sofuu_promise_reject_str,
    sofuu_promise_resolve, PromiseHandle,
};

const STREAM_CAP: usize = 256 * 1024 * 1024; /* 256MB hard cap, like C */
const BODY_CAP: usize = 256 * 1024 * 1024; /* 256MB hard cap on the buffered body */
const MAX_REDIRECTS: c_int = 5; /* manual hop cap (net-4); replaces FOLLOWLOCATION */
const HEADER_CAP: usize = 256 * 1024; /* accumulated header-block cap, per response stage */

/// Test-only gate that restores the pre-net-7 per-byte chunk fill so the
/// bulk-delivery test can A/B the two paths in one process. Never set in
/// production builds (cfg(test) + default false).
#[cfg(test)]
static NET7_LEGACY_FILL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Test-only A/B instrumentation: how many chunk fills ran, on which branch,
// and how much time the fill itself took (thread-local; printed per leg).
#[cfg(test)]
thread_local! {
    static N7_FILL_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static N7_FILL_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static N7_LEGACY_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// ── global curl-multi / libuv state ──────────────────────────────────

thread_local! {
    static CURL_HANDLE: Cell<*mut CurlM> = const { Cell::new(ptr::null_mut()) };
    static GLOBAL_INIT_DONE: Cell<c_int> = const { Cell::new(0) };

    /// Per-loop curl libuv handles (LC5). Each dedicated engine loop gets its
    /// own timer/check handles: binding one thread-local timer to the first
    /// `sofuu_loop_get()` wedged a second CAPI runtime polled on the same
    /// thread. Entries are removed and closed by `close_loop_state` before
    /// `uv_loop_close`.
    static TIMEOUT_TIMERS: RefCell<Vec<(usize, *mut UvTimer)>> = const { RefCell::new(Vec::new()) };
    static STREAM_CHECKS: RefCell<Vec<(usize, *mut UvCheck)>> = const { RefCell::new(Vec::new()) };

    /// Live responses — so the uv_check_t can fulfil waiters. (C used an
    /// intrusive linked list; Vec iteration order is functionally equal.)
    static RESPONSES: RefCell<Vec<*mut ResponseData>> = const { RefCell::new(Vec::new()) };
}

/// Allocate or return the curl timeout timer bound to `lp`.
unsafe fn timeout_timer_for(lp: *mut uv::UvLoop) -> *mut UvTimer {
    if lp.is_null() {
        return ptr::null_mut();
    }
    let key = lp as usize;
    TIMEOUT_TIMERS.with(|cell| {
        let mut map = cell.borrow_mut();
        if let Some(&(_, timer)) = map.iter().find(|(k, _)| *k == key) {
            return timer;
        }
        let timer = libc::malloc(uv::sofuu_uv_timer_size()) as *mut UvTimer;
        if timer.is_null() {
            return ptr::null_mut();
        }
        uv::uv_timer_init(lp, timer);
        map.push((key, timer));
        timer
    })
}

/// Allocate or return the streaming-pump check handle bound to `lp`.
unsafe fn stream_check_for(lp: *mut uv::UvLoop) -> *mut UvCheck {
    if lp.is_null() {
        return ptr::null_mut();
    }
    let key = lp as usize;
    STREAM_CHECKS.with(|cell| {
        let mut map = cell.borrow_mut();
        if let Some(&(_, check)) = map.iter().find(|(k, _)| *k == key) {
            return check;
        }
        let check = libc::malloc(uv::sofuu_uv_check_size()) as *mut UvCheck;
        if check.is_null() {
            return ptr::null_mut();
        }
        uv::uv_check_init(lp, check);
        map.push((key, check));
        check
    })
}

unsafe extern "C" fn free_curl_handle_cb(handle: *mut UvHandle) {
    libc::free(handle as *mut c_void);
}

/// Close libuv handles owned by this thread's curl bridge that live on `lp`.
/// Called by loop teardown before `uv_walk`/`uv_loop_close`, so a closed
/// `CapiRuntime` loop never leaks a timer/check or leaves a dangling
/// `uv_loop_t*` in thread-local state.
pub(crate) unsafe fn close_loop_state(lp: *mut uv::UvLoop) {
    if lp.is_null() {
        return;
    }
    let key = lp as usize;
    let timers: Vec<*mut UvTimer> = TIMEOUT_TIMERS.with(|cell| {
        let mut map = cell.borrow_mut();
        let mut out = Vec::new();
        let mut i = 0;
        while i < map.len() {
            if map[i].0 == key {
                out.push(map.remove(i).1);
            } else {
                i += 1;
            }
        }
        out
    });
    for timer in timers {
        if !timer.is_null() && uv::uv_is_closing(timer as *mut UvHandle) == 0 {
            uv::uv_close(timer as *mut UvHandle, Some(free_curl_handle_cb));
        }
    }
    let checks: Vec<*mut UvCheck> = STREAM_CHECKS.with(|cell| {
        let mut map = cell.borrow_mut();
        let mut out = Vec::new();
        let mut i = 0;
        while i < map.len() {
            if map[i].0 == key {
                out.push(map.remove(i).1);
            } else {
                i += 1;
            }
        }
        out
    });
    for check in checks {
        if !check.is_null() && uv::uv_is_closing(check as *mut UvHandle) == 0 {
            uv::uv_close(check as *mut UvHandle, Some(free_curl_handle_cb));
        }
    }
    // The abort poller also owns a per-loop timer (see below).
    abort_timer_close_for_loop(lp);
}

fn curl_multi() -> *mut CurlM {
    CURL_HANDLE.with(|c| c.get())
}

// ── fetch_req_t — per-request state ──────────────────────────────────

struct FetchReq {
    /* Magic check: curl callbacks can fire on stale userdata (e.g. a
     * socket event after the transfer's DONE freed the req). Derefing
     * garbage was the model-picker SIGBUS. */
    magic: usize,
    ctx: *mut JSContext,
    promise: *mut PromiseHandle,

    /* Response body */
    body: Vec<u8>,

    /* Raw response headers (concatenated) */
    headers_raw: Vec<u8>,

    /* The streaming response (created on the first header block; NULL until
     * then or if the transfer fails before any header arrives). */
    resp: *mut ResponseData,
    resp_cap: usize,

    /* libcurl handle + slist */
    easy: *mut Curl,
    req_headers: *mut CurlSlist,
    require_pqc_tls: bool,
    /* Pins handed to CURLOPT_RESOLVE. libcurl stores this pointer and walks
     * it at pretransfer (Curl_loadhostpairs) — it does NOT copy the list, so
     * freeing it after setopt left a dangling pointer and crashed the next
     * pinned fetch in Curl_loadhostpairs. Owned here, freed at teardown. */
    resolve_list: *mut CurlSlist,

    /* Manual redirect state (net-4/net-5/P1-3): FOLLOWLOCATION is off, so
     * check_multi_info_global re-issues 3xx hops itself. */
    hops: c_int,
    /* 1 once opensocket_cb refused a link-local/metadata address (net-4). */
    refused: c_int,
    /* H-02(b) (AUDIT-2026-10-29): the network policy, resolved ONCE per fetch
     * and then enforced on the RESOLVED address libcurl is about to dial — for
     * the initial connection and every redirect hop — so a DNS name (or a 302)
     * cannot smuggle the request into a range the policy forbids.
     *   1 = net.ssrf / net.allow_private:false → refuse internal ranges
     *   the list = net.deny entries that are IP literals
     * Both stay 0/empty when this runtime has no policy: the zero-overhead
     * path the audit asks for (no extra DNS, no extra JSON parse). */
    policy_ssrf: c_int,
    policy_deny_ips: Vec<std::net::IpAddr>,
    /* The R7 rule that refused the resolved address (None = the built-in
     * metadata guard fired, or nothing did), so the DONE path can word the
     * rejection truthfully and name its rule. */
    policy_refused: Option<&'static str>,
    /* Parsed request headers, kept so each redirect hop can rebuild a fresh
     * slist (credentials get stripped on origin change — net-5). CurlSlist
     * is opaque in the FFI, so the list cannot be walked/rebuilt in place. */
    headers_vec: Vec<(String, String)>,
    /* CUSTOMREQUEST value if the caller set one (method-conversion rules). */
    method: Option<String>,
    /* js-9 (AUDIT-2026-09-07): per-request body cap from options.maxBodyBytes
     * (0 = the BODY_CAP default). write_body_cb aborts the transfer when the
     * buffered body would cross it; cap_hit makes the DONE error path word
     * the rejection after the cap instead of a generic curl write error. */
    max_body: usize,
    cap_hit: c_int,

    /* P1-2 (AUDIT-2026-10-31): AbortSignal support. `signal` is a dup'd
     * JSValue (undefined when the caller passed none) polled by
     * abort_poll_cb while the transfer is in flight; `aborted` latches the
     * first observation so the promise/stream settles exactly once. */
    signal: JSValue,
    aborted: c_int,
}

const REQ_MAGIC: usize = 0x5FF51_0002;

/// Validate the userdata passed to a curl callback. On failure: log once
/// and return false — the callback then aborts the transfer (return 0)
/// instead of dereferencing stale memory.
unsafe fn valid_req(req: *mut FetchReq) -> bool {
    if req.is_null() || (*req).magic != REQ_MAGIC {
        eprintln!("[http] stale curl callback userdata {req:p}");
        return false;
    }
    true
}

/// Response JS class state — owned by the QuickJS finalizer (Box::into_raw
/// at build_response; freed in response_finalizer).
struct ResponseData {
    body: Vec<u8>,
    headers_raw: Vec<u8>,
    url: CString,
    status_text: CString,

    /* Streaming: enqueued chunks + end flags. */
    chunks: VecDeque<Vec<u8>>,
    done: c_int,
    errored: c_int,
    /* P1-5: curl's error text captured when the transfer failed mid-flight —
     * consumers reject with this instead of a clean end-of-stream. */
    err_msg: Option<String>,
    /* 1 once the finalizer ran while the transfer was still writing into
     * this ResponseData — the free is deferred to the transfer's DONE. */
    finalized: usize,
    /* 1 once the pointer was queued in ORPHAN_RESP (park_orphan_resp) —
     * keeps the park idempotent across the DONE path and the pump. */
    parked: c_int,
    /* 1 when the transfer ended because the caller aborted its signal, so
     * every body consumer rejects with name "AbortError" (P1-2). */
    aborted: c_int,
    pending_next: *mut PromiseHandle, /* one awaiting consumer at a time */
    pending_resolve: JSValue,         /* the resolver for the stream */
    /* net-8: a LIST — a single slot made the second mid-stream text()/
     * json()/arrayBuffer() waiter pre-resolve and read a partial body. */
    pending_settle: Vec<*mut PromiseHandle>,
    ctx: *mut JSContext,              /* the context that owns the response */
}

// ── Response finalizer ───────────────────────────────────────────────

unsafe extern "C" fn response_finalizer(_rt: *mut qjs::JSRuntime, val: JSValue) {
    let r = qjs::JS_GetOpaque(val, RESPONSE_CLASS_ID.load(std::sync::atomic::Ordering::Relaxed));
    if r.is_null() {
        return;
    }
    let r = r as *mut ResponseData;
    /* If the transfer is still writing into this ResponseData (streaming:
     * req.resp → it), the free must be deferred to the transfer's DONE —
     * the curl callbacks fault on freed memory (the app-closing crash).
     * Keep the response in the RESPONSES list and its waiters pending: the
     * DONE pump settles them and the orphan is reclaimed at the next fetch. */
    if (*r).done == 0
        || !(*r).pending_settle.is_empty()
        || !(*r).pending_next.is_null()
    {
        /* AUDIT-2026-10-31 P1-3: DONE with armed waiters defers too. done=1
         * arms the uv_check pump, but a collection inside the microtask
         * flush in between used to reject those waiters with "response
         * finalized" — an ordinary concurrent fetch turned into an error.
         * Serving them is the pump's job; it parks the response afterwards. */
        (*r).finalized = 1;
        if (*r).done != 0 {
            fetch_stream_pump();
        }
        return;
    }

    /* Transfer finished — the response is dead from here on. */
    RESPONSES.with(|rs| {
        let mut rs = rs.borrow_mut();
        if let Some(i) = rs.iter().position(|x| *x == r) {
            rs.swap_remove(i);
        }
    });
    /* Waiters still armed at this point would leak — reject them all (net-8).
     * P1-3: unreachable — the deferral above keeps every armed response in
     * RESPONSES until the pump has served it; kept as a belt-and-braces
     * cleanup if a future path arms a waiter after the park. */
    for p in (*r).pending_settle.drain(..) {
        sofuu_promise_reject_str(p, c"response finalized".as_ptr());
    }
    if !(*r).pending_next.is_null() {
        /* A pending stream waiter would leak too — reject it. */
        let p = (*r).pending_next;
        sofuu_promise_reject_str(p, c"response finalized".as_ptr());
        (*r).pending_next = ptr::null_mut();
    }
    // pending_resolve holds a dup'd JSValue resolver (see js_fetch_stream_wait).
    // Free it here or one JSValue ref leaks per GC'd streaming Response.
    // JSValue is a tagged 64-bit value; JS_FREE value releases the ref.
    if !qjs::is_undefined((*r).pending_resolve) {
        qjs::sofuu_js_free_value((*r).ctx, (*r).pending_resolve);
        (*r).pending_resolve = qjs::sofuu_js_undefined();
    }
    drop(Box::from_raw(r));
}

static RESPONSE_CLASS_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/* Responses whose JS object was collected before all of their readers were
 * served. The transfer's DONE settles the waiters; the body stays readable
 * only inside that eval_string, so the free happens at the NEXT fetch, when
 * every prior microtask has long flushed.
 *
 * AUDIT-2026-10-31 P1-3: this is a LIST. The single slot lost the first of
 * two orphans completed in one multi drain (leak) and forced the reclaim
 * below to reject the still-armed waiters of whatever it found. */
thread_local! {
    static ORPHAN_RESP: std::cell::RefCell<Vec<*mut ResponseData>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Park a collected response for a later reclaim. Idempotent (the DONE path
/// parks, then the pump parks again once the waiters are drained).
unsafe fn park_orphan_resp(r: *mut ResponseData) {
    if r.is_null() || (*r).parked != 0 {
        return;
    }
    (*r).parked = 1;
    ORPHAN_RESP.with(|o| o.borrow_mut().push(r));
}

/// Reclaim parked responses (safe: called at fetch start, far from any curl
/// callback and after all earlier microtasks ran).
///
/// AUDIT-2026-10-31 P1-3: an orphan whose waiters are still armed is NOT
/// freeable. The uv_check pump that serves them runs after the current multi
/// drain, so this reclaim — the next fetch entry, which is exactly the shape
/// `Promise.all(urls.map(u => fetch(u).then(r => r.json())))` produces — used
/// to reject them with "response finalized". Anything still pending stays
/// parked and is freed on a later pass, once the pump has delivered the body
/// (the reader's continuation is queued before any later fetch can run, so it
/// has always consumed the body by then).
unsafe fn reclaim_orphan_resp() {
    let parked = ORPHAN_RESP.with(|o| std::mem::take(&mut *o.borrow_mut()));
    for orphan in parked {
        if orphan.is_null() {
            continue;
        }
        if !(*orphan).pending_settle.is_empty() || !(*orphan).pending_next.is_null() {
            /* net-9: serving them is the pump's job — never strand the await
             * by dropping the handles, and never free the body it reads. */
            ORPHAN_RESP.with(|o| o.borrow_mut().push(orphan));
            continue;
        }
        RESPONSES.with(|rs| {
            let mut rs = rs.borrow_mut();
            if let Some(i) = rs.iter().position(|x| *x == orphan) {
                rs.swap_remove(i);
            }
        });
        if !qjs::is_undefined((*orphan).pending_resolve) {
            qjs::sofuu_js_free_value((*orphan).ctx, (*orphan).pending_resolve);
            (*orphan).pending_resolve = qjs::sofuu_js_undefined();
        }
        drop(Box::from_raw(orphan));
    }
}

/// Idle-pump entry for the engine loop: reclaim parked response buffers once
/// their reader continuations have run. Unlike the fetch-entry reclaim, this
/// runs every loop iteration after the microtask queue flushes, so a
/// `Promise.all` burst that finishes while the agent goes idle does not pin
/// multi-megabyte bodies until some future `fetch()` (MS1.1).
///
/// # Safety
/// Must run on the engine thread, outside any curl callback and after
/// `sofuu_flush_jobs` has drained the reader continuations.
pub(crate) unsafe fn reclaim_orphans_idle() {
    if ORPHAN_RESP.with(|o| o.borrow().is_empty()) {
        return;
    }
    reclaim_orphan_resp();
}

// ── Response.text() / json() / arrayBuffer() ─────────────────────────

/// The transport-error text carried by an errored ResponseData (P1-5) —
/// the curl message captured at the completion ERROR branch.
unsafe fn resp_err_msg(r: *mut ResponseData) -> String {
    (*r).err_msg
        .clone()
        .unwrap_or_else(|| "fetch response incomplete: connection error".to_string())
}

/// The rejection a body consumer sees: an aborted transfer keeps its
/// AbortError identity (P1-2), everything else is the transport error (P1-5).
unsafe fn body_error(ctx: *mut JSContext, r: *mut ResponseData) -> JSValue {
    if (*r).aborted != 0 {
        new_abort_error(ctx)
    } else {
        new_fetch_error(ctx, &resp_err_msg(r))
    }
}

/// A promise rejected with the response's transport error (P1-5: an errored
/// transfer must surface as a rejection everywhere — stream next()/wait(),
/// pending read fulfillment, settle waiters, and direct body reads — never
/// as a clean end-of-stream or a truncated-body resolve).
unsafe fn rejected_body_promise(ctx: *mut JSContext, r: *mut ResponseData) -> JSValue {
    let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
    let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
    let err = body_error(ctx, r);
    let ret = qjs::JS_Call(ctx, resolvers[1], qjs::sofuu_js_undefined(), 1, &err);
    qjs::sofuu_js_free_value(ctx, ret);
    qjs::sofuu_js_free_value(ctx, err);
    qjs::sofuu_js_free_value(ctx, resolvers[0]);
    qjs::sofuu_js_free_value(ctx, resolvers[1]);
    promise
}

unsafe fn response_text_impl(ctx: *mut JSContext, r: *mut ResponseData) -> JSValue {
    if (*r).done != 0 && (*r).errored != 0 {
        /* P1-5: never resolve with a truncated body. */
        return rejected_body_promise(ctx, r);
    }
    let data = (*r).body.clone();
    /* net-1: JS_NewStringLen is length-based, so pass the raw bytes —
     * a CString detour truncated the body at its first NUL byte. */
    let str_v = qjs::JS_NewStringLen(ctx, data.as_ptr() as *const c_char, data.len());

    /* Wrap in a pre-resolved promise (spec says .text() returns Promise) */
    let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
    let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
    let ret = qjs::JS_Call(ctx, resolvers[0], qjs::sofuu_js_undefined(), 1, &str_v);
    qjs::sofuu_js_free_value(ctx, ret);
    qjs::sofuu_js_free_value(ctx, str_v);
    qjs::sofuu_js_free_value(ctx, resolvers[0]);
    qjs::sofuu_js_free_value(ctx, resolvers[1]);
    promise
}

/// JS_NewCFunctionData callback: (ctx, this, argc, argv, magic, data).
unsafe extern "C" fn response_text_then(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
    _magic: c_int,
    data: *mut JSValue,
) -> JSValue {
    let mut r: *mut ResponseData = ptr::null_mut();
    if !data.is_null() {
        let mut p: i64 = 0;
        qjs::JS_ToInt64(ctx, &mut p, *data);
        r = p as *mut ResponseData;
    }
    if r.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid Response".as_ptr());
    }
    response_text_impl(ctx, r)
}

unsafe extern "C" fn response_text(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let r = qjs::JS_GetOpaque(this_val, RESPONSE_CLASS_ID.load(std::sync::atomic::Ordering::Relaxed));
    if r.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid Response".as_ptr());
    }
    let r = r as *mut ResponseData;
    if (*r).done != 0 {
        return response_text_impl(ctx, r);
    }

    /* Wait for the transfer, then read the body. */
    let wait = response_wait_done(ctx, r);
    let data_arr: [JSValue; 1] = [qjs::sofuu_js_new_int64(ctx, r as i64)];
    let cb = qjs::JS_NewCFunctionData(ctx, response_text_then, 0, 0, 1, data_arr.as_ptr());
    let then_fn = qjs::sofuu_js_get_property_str(ctx, wait, c"then".as_ptr());
    let chained = qjs::JS_Call(ctx, then_fn, wait, 1, &cb);
    qjs::sofuu_js_free_value(ctx, then_fn);
    qjs::sofuu_js_free_value(ctx, cb);
    qjs::sofuu_js_free_value(ctx, data_arr[0]);
    qjs::sofuu_js_free_value(ctx, wait);
    chained
}

/// Parse JSON from a host-side byte slice.
///
/// QuickJS reads one byte past `buf_len` when its tokenizer decides end of
/// input, so the buffer must be NUL-terminated. Every host-side parse goes
/// through here rather than passing a raw `&[u8]` (see response_json_impl).
pub(crate) unsafe fn parse_json_bytes(
    ctx: *mut JSContext,
    src: &[u8],
    name: *const c_char,
) -> JSValue {
    let mut buf: Vec<u8> = Vec::with_capacity(src.len() + 1);
    buf.extend_from_slice(src);
    buf.push(0);
    qjs::JS_ParseJSON(ctx, buf.as_ptr() as *const c_char, src.len(), name)
}

unsafe fn response_json_impl(ctx: *mut JSContext, r: *mut ResponseData) -> JSValue {
    if (*r).done != 0 && (*r).errored != 0 {
        /* P1-5: never resolve with a truncated body. */
        return rejected_body_promise(ctx, r);
    }
    /* net-1: parse the raw bytes — a CString detour dropped everything
     * past the first NUL, silently parsing only the surviving prefix.
     * Empty body still parses as literal "null". */
    let src: &[u8] = if (*r).body.is_empty() { b"null" } else { &(*r).body };
    /* QuickJS's JSON tokenizer reads ONE byte past buf_len to decide EOF
     * (js_parse_init keeps the caller's buffer and never terminates it), so
     * parsing a bare slice succeeds or fails on whatever heap byte happens to
     * follow the body: a 384-byte httpbin echo failed with "unexpected data
     * at the end" while the identical bytes plus a NUL parsed fine. Always
     * hand the parser a terminated copy. */
    let parsed = parse_json_bytes(ctx, src, c"<fetch response>".as_ptr());

    let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
    let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
    if qjs::is_exception(parsed) {
        /* Reject with the parse error */
        let exc = qjs::sofuu_js_get_exception(ctx);
        let ret = qjs::JS_Call(ctx, resolvers[1], qjs::sofuu_js_undefined(), 1, &exc);
        qjs::sofuu_js_free_value(ctx, ret);
        qjs::sofuu_js_free_value(ctx, exc);
    } else {
        let ret = qjs::JS_Call(ctx, resolvers[0], qjs::sofuu_js_undefined(), 1, &parsed);
        qjs::sofuu_js_free_value(ctx, ret);
        qjs::sofuu_js_free_value(ctx, parsed);
    }
    qjs::sofuu_js_free_value(ctx, resolvers[0]);
    qjs::sofuu_js_free_value(ctx, resolvers[1]);
    promise
}

unsafe extern "C" fn response_json_then(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
    _magic: c_int,
    data: *mut JSValue,
) -> JSValue {
    let mut r: *mut ResponseData = ptr::null_mut();
    if !data.is_null() {
        let mut p: i64 = 0;
        qjs::JS_ToInt64(ctx, &mut p, *data);
        r = p as *mut ResponseData;
    }
    if r.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid Response".as_ptr());
    }
    response_json_impl(ctx, r)
}

unsafe extern "C" fn response_json(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let r = qjs::JS_GetOpaque(this_val, RESPONSE_CLASS_ID.load(std::sync::atomic::Ordering::Relaxed));
    if r.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid Response".as_ptr());
    }
    let r = r as *mut ResponseData;
    if (*r).done != 0 {
        return response_json_impl(ctx, r);
    }

    let wait = response_wait_done(ctx, r);
    let data_arr: [JSValue; 1] = [qjs::sofuu_js_new_int64(ctx, r as i64)];
    let cb = qjs::JS_NewCFunctionData(ctx, response_json_then, 0, 0, 1, data_arr.as_ptr());
    let then_fn = qjs::sofuu_js_get_property_str(ctx, wait, c"then".as_ptr());
    let chained = qjs::JS_Call(ctx, then_fn, wait, 1, &cb);
    qjs::sofuu_js_free_value(ctx, then_fn);
    qjs::sofuu_js_free_value(ctx, cb);
    qjs::sofuu_js_free_value(ctx, data_arr[0]);
    qjs::sofuu_js_free_value(ctx, wait);
    chained
}

unsafe fn response_ab_impl(ctx: *mut JSContext, r: *mut ResponseData) -> JSValue {
    if (*r).done != 0 && (*r).errored != 0 {
        /* P1-5: never resolve with a truncated body. */
        return rejected_body_promise(ctx, r);
    }
    let len = (*r).body.len();
    /* js_malloc takes the JSContext (quickjs.h:393), not the runtime —
     * passing JS_GetRuntime(ctx) here corrupted the malloc-state read. */
    let buf = qjs::js_malloc(ctx, if len > 0 { len } else { 1 });
    let buf = buf as *mut u8;
    if len > 0 {
        std::ptr::copy_nonoverlapping((*r).body.as_ptr(), buf, len);
    }
    let ab = qjs::JS_NewArrayBuffer(ctx, buf as *mut c_void, len, None, ptr::null_mut(), 0);

    let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
    let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
    let ret = qjs::JS_Call(ctx, resolvers[0], qjs::sofuu_js_undefined(), 1, &ab);
    qjs::sofuu_js_free_value(ctx, ret);
    qjs::sofuu_js_free_value(ctx, ab);
    qjs::sofuu_js_free_value(ctx, resolvers[0]);
    qjs::sofuu_js_free_value(ctx, resolvers[1]);
    promise
}

unsafe extern "C" fn response_ab_then(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
    _magic: c_int,
    data: *mut JSValue,
) -> JSValue {
    let mut r: *mut ResponseData = ptr::null_mut();
    if !data.is_null() {
        let mut p: i64 = 0;
        qjs::JS_ToInt64(ctx, &mut p, *data);
        r = p as *mut ResponseData;
    }
    if r.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid Response".as_ptr());
    }
    response_ab_impl(ctx, r)
}

unsafe extern "C" fn response_array_buffer(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let r = qjs::JS_GetOpaque(this_val, RESPONSE_CLASS_ID.load(std::sync::atomic::Ordering::Relaxed));
    if r.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid Response".as_ptr());
    }
    let r = r as *mut ResponseData;
    if (*r).done != 0 {
        return response_ab_impl(ctx, r);
    }

    let wait = response_wait_done(ctx, r);
    let data_arr: [JSValue; 1] = [qjs::sofuu_js_new_int64(ctx, r as i64)];
    let cb = qjs::JS_NewCFunctionData(ctx, response_ab_then, 0, 0, 1, data_arr.as_ptr());
    let then_fn = qjs::sofuu_js_get_property_str(ctx, wait, c"then".as_ptr());
    let chained = qjs::JS_Call(ctx, then_fn, wait, 1, &cb);
    qjs::sofuu_js_free_value(ctx, then_fn);
    qjs::sofuu_js_free_value(ctx, cb);
    qjs::sofuu_js_free_value(ctx, data_arr[0]);
    qjs::sofuu_js_free_value(ctx, wait);
    chained
}

/*
 * headers.get(name) — minimal but correct case-insensitive lookup.
 * The function is bound (JS_NewCFunctionData) to the live ResponseData
 * pointer, so every call sees the headers that have arrived so far —
 * including the ones that came in AFTER the Response object was built.
 */
unsafe extern "C" fn headers_get(
    ctx: *mut JSContext,
    _this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
    _magic: c_int,
    data: *mut JSValue,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_null();
    }
    let mut r: *mut ResponseData = ptr::null_mut();
    if !data.is_null() {
        let mut p: i64 = 0;
        qjs::JS_ToInt64(ctx, &mut p, *data);
        r = p as *mut ResponseData;
    }
    if r.is_null() || !is_live_response(r) {
        return qjs::sofuu_js_null();
    }
    let raw: &[u8] = &(*r).headers_raw;

    let name_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
    if name_ptr.is_null() {
        return qjs::sofuu_js_null();
    }
    let name = CStr::from_ptr(name_ptr).to_bytes();

    /* Case-insensitive scan through raw headers.
     * P2-34 (AUDIT-2026-09-01): duplicate header names return the LAST
     * occurrence (the JS Headers/Response spec — get() is last-wins), and
     * obs-fold continuation lines (a line starting with SP/HTAB, RFC 7230
     * deprecated but still emitted by some servers) join the previous
     * header's value with a single space. */
    let mut result = qjs::sofuu_js_null();
    let mut p: &[u8] = raw;
    /* Pending match: (value bytes) of the most recent matching header,
     * possibly still being extended by obs-fold lines. */
    let mut pending: Option<Vec<u8>> = None;
    /* True while subsequent fold lines extend `pending`. */
    let mut extending = false;

    while !p.is_empty() {
        /* Find end of this header line */
        let eol = p
            .windows(2)
            .position(|w| w == b"\r\n")
            .map(|i| i)
            .unwrap_or(p.len());

        /* Obs-fold continuation: a line starting with SP/HTAB extends the
         * previous header line's value. */
        if p[0] == b' ' || p[0] == b'\t' {
            if extending {
                if let Some(v) = pending.as_mut() {
                    let mut vstart = 0usize;
                    while vstart < eol && (p[vstart] == b' ' || p[vstart] == b'\t') {
                        vstart += 1;
                    }
                    let mut vend = eol;
                    while vend > vstart && (p[vend - 1] == b'\r' || p[vend - 1] == b' ') {
                        vend -= 1;
                    }
                    if vend > vstart {
                        v.push(b' ');
                        v.extend_from_slice(&p[vstart..vend]);
                    }
                }
            }
            /* Non-extending folds (after a non-matching header) are ignored. */
            if eol < p.len() && p[eol] == b'\r' {
                p = &p[(eol + 2).min(p.len())..];
            } else {
                p = &p[(eol + 1).min(p.len())..];
            }
            continue;
        }

        /* A fresh header line closes the obs-fold window (the previous
         * match is final). The match itself SURVIVES non-matching lines —
         * clearing it here made every lookup miss whenever the wanted
         * header wasn't the LAST header on the wire (P2-34 regression,
         * caught by the rewritten fetch_test against python http.server). */
        extending = false;

        /* Find the colon */
        if let Some(colon) = p[..eol].iter().position(|&b| b == b':') {
            let key_len = colon;
            if key_len == name.len() && p[..key_len].eq_ignore_ascii_case(name) {
                /* Found it — extract value; keep scanning so a LATER
                 * duplicate can win. */
                let mut vstart = colon + 1;
                while vstart < p.len() && p[vstart] == b' ' {
                    vstart += 1;
                }
                let mut vlen = eol.saturating_sub(vstart);
                while vlen > 0 && (p[vstart + vlen - 1] == b'\r' || p[vstart + vlen - 1] == b' ') {
                    vlen -= 1;
                }
                pending = Some(p[vstart..vstart + vlen].to_vec());
                extending = true;
            }
        }

        if eol < p.len() && p[eol] == b'\r' {
            p = &p[(eol + 2).min(p.len())..];
        } else {
            p = &p[(eol + 1).min(p.len())..];
        }
    }

    if let Some(v) = pending {
        let c = CString::new(v).unwrap_or_default();
        result = qjs::JS_NewStringLen(ctx, c.as_ptr(), c.as_bytes().len());
    }

    qjs::sofuu_js_free_cstring(ctx, name_ptr);
    result
}

// ── Streaming helpers ────────────────────────────────────────────────

/// Drain one chunk into the consumer-facing Uint8Array.
unsafe fn response_next_chunk(ctx: *mut JSContext, r: *mut ResponseData) -> JSValue {
    let Some(chunk) = (*r).chunks.pop_front() else {
        return qjs::sofuu_js_undefined();
    };

    /* net-7: one JS_NewArrayBufferCopy + a single Uint8Array view — the old
     * per-byte JS_SetPropertyUint32 loop crossed the FFI once per byte,
     * which dominated large-stream delivery. The constructor call is kept
     * (not bypassed) because the P1-4 GC probe depends on running inside
     * it; `new Uint8Array(ab)` copies again once, still O(n) native. */
    #[cfg(test)]
    let t_fill = std::time::Instant::now();
    #[cfg(test)]
    N7_FILL_CALLS.with(|c| c.set(c.get() + 1));
    #[cfg(test)]
    if NET7_LEGACY_FILL.load(std::sync::atomic::Ordering::Relaxed) {
        /* A/B leg: pre-fix per-byte fill (used only by the bulk test). */
        let global = qjs::sofuu_js_get_global_object(ctx);
        let ctor = qjs::sofuu_js_get_property_str(ctx, global, c"Uint8Array".as_ptr());
        qjs::sofuu_js_free_value(ctx, global);
        let lenv = qjs::sofuu_js_new_int32(ctx, chunk.len() as i32);
        let arr = qjs::JS_CallConstructor(ctx, ctor, 1, &lenv);
        qjs::sofuu_js_free_value(ctx, lenv);
        qjs::sofuu_js_free_value(ctx, ctor);
        if !qjs::is_exception(arr) {
            for (i, &b) in chunk.iter().enumerate() {
                qjs::JS_SetPropertyUint32(ctx, arr, i as u32, qjs::sofuu_js_new_int32(ctx, b as i32));
            }
        }
        N7_LEGACY_CALLS.with(|c| c.set(c.get() + 1));
        N7_FILL_NS.with(|c| c.set(c.get() + t_fill.elapsed().as_nanos() as u64));
        return arr;
    }
    let global = qjs::sofuu_js_get_global_object(ctx);
    let ctor = qjs::sofuu_js_get_property_str(ctx, global, c"Uint8Array".as_ptr());
    qjs::sofuu_js_free_value(ctx, global);
    let ab = qjs::JS_NewArrayBufferCopy(ctx, chunk.as_ptr(), chunk.len());
    if qjs::is_exception(ab) {
        qjs::sofuu_js_free_value(ctx, ctor);
        #[cfg(test)]
        N7_FILL_NS.with(|c| c.set(c.get() + t_fill.elapsed().as_nanos() as u64));
        return ab;
    }
    let arr = qjs::JS_CallConstructor(ctx, ctor, 1, &ab);
    qjs::sofuu_js_free_value(ctx, ab);
    qjs::sofuu_js_free_value(ctx, ctor);
    #[cfg(test)]
    N7_FILL_NS.with(|c| c.set(c.get() + t_fill.elapsed().as_nanos() as u64));
    arr
}

/// The JS stream implementation (one global instance, driven per-response).
const BODY_ITER_FACTORY: &str = "(function() { \
    return { \
      [Symbol.asyncIterator]: function() { return this; }, \
      next: function() { \
        var r = globalThis.__fetch_stream_get(this); \
        if (r === null) return Promise.resolve({ done: true }); \
        var res = globalThis.__fetch_stream_next(r); \
        if (res) return Promise.resolve(res); \
        return globalThis.__fetch_stream_wait(r); \
      } \
    }; \
  })";

/// Response.body as a WHATWG ReadableStream (PLAN-MODERN-NPM pillar B).
///
/// The chunks still come from the native curl write callbacks through
/// `__fetch_stream_next` / `__fetch_stream_wait`; this factory only wraps
/// them in the standard interface the official SDKs call
/// (`getReader()`, `pipeThrough(new TextDecoderStream())`, `for await`).
/// `r` is the ResponseData handle, captured by the closure so the stream
/// keeps working after the Response object is collected.
const BODY_STREAM_FACTORY: &str = "(function(r) { \
    return new globalThis.ReadableStream({ \
      pull: function(c) { \
        var res = globalThis.__fetch_stream_next(r); \
        if (res) { \
          if (res.done) { c.close(); return; } \
          c.enqueue(res.value); \
          return; \
        } \
        return globalThis.__fetch_stream_wait(r).then(function(x) { \
          if (x.done) c.close(); else c.enqueue(x.value); \
        }); \
      } \
    }); \
  })";

/// Response.body — a ReadableStream when the runtime has one, else the
/// async iterator the engine shipped before web streams existed.
unsafe extern "C" fn response_body_getter(
    ctx: *mut JSContext,
    this_val: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let r = qjs::JS_GetOpaque(this_val, RESPONSE_CLASS_ID.load(std::sync::atomic::Ordering::Relaxed));
    if r.is_null() {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid Response".as_ptr());
    }
    /* The getter is stable: repeated `response.body` returns the SAME
     * stream (spec), so a reader cannot silently fork the byte stream. */
    let cached = qjs::sofuu_js_get_property_str(ctx, this_val, c"__bodyStream".as_ptr());
    if !qjs::is_undefined(cached) && !qjs::is_null(cached) {
        return cached;
    }
    qjs::sofuu_js_free_value(ctx, cached);

    let global = qjs::sofuu_js_get_global_object(ctx);
    let rs = qjs::sofuu_js_get_property_str(ctx, global, c"ReadableStream".as_ptr());
    let has_streams = qjs::JS_IsFunction(ctx, rs) != 0;
    qjs::sofuu_js_free_value(ctx, rs);

    /* P3 (AUDIT-2026-09-07): both factories are compiled once at boot and
     * cached as globals — re-evaluating the source on every body access was
     * pure waste. Fall back to an inline eval if the global is missing. */
    let (factory_name, factory_src, with_arg): (&std::ffi::CStr, &str, bool) = if has_streams {
        (
            c"__fetch_body_stream_factory",
            BODY_STREAM_FACTORY,
            true,
        )
    } else {
        (c"__fetch_body_iter_factory", BODY_ITER_FACTORY, false)
    };
    let mut factory = qjs::sofuu_js_get_property_str(ctx, global, factory_name.as_ptr());
    qjs::sofuu_js_free_value(ctx, global);
    let mut owned = false;
    if qjs::is_undefined(factory) || qjs::is_null(factory) {
        qjs::sofuu_js_free_value(ctx, factory);
        owned = true;
        let factory_c = CString::new(factory_src).unwrap();
        factory = qjs::JS_Eval(
            ctx,
            factory_c.as_ptr(),
            factory_c.as_bytes().len(),
            c"<body-stream>".as_ptr(),
            qjs::JS_EVAL_TYPE_GLOBAL,
        );
    }
    if qjs::is_exception(factory) {
        return qjs::sofuu_js_exception();
    }
    let body = if with_arg {
        let arg = qjs::sofuu_js_new_int64(ctx, r as i64);
        let v = qjs::JS_Call(ctx, factory, qjs::sofuu_js_undefined(), 1, &arg);
        qjs::sofuu_js_free_value(ctx, arg);
        v
    } else {
        let v = qjs::JS_Call(ctx, factory, qjs::sofuu_js_undefined(), 0, ptr::null());
        if !qjs::is_exception(v) {
            /* The iterator shape reads __resp off itself. */
            qjs::sofuu_js_set_property_str(
                ctx,
                v,
                c"__resp".as_ptr(),
                qjs::sofuu_js_new_int64(ctx, r as i64),
            );
        }
        v
    };
    if owned {
        qjs::sofuu_js_free_value(ctx, factory);
    }
    if qjs::is_exception(body) {
        return qjs::sofuu_js_exception();
    }
    qjs::sofuu_js_set_property_str(
        ctx,
        this_val,
        c"__bodyStream".as_ptr(),
        qjs::sofuu_js_dup_value(ctx, body),
    );
    body
}

/// Validate that `p` is a live ResponseData pointer from the RESPONSES list
/// (bridges receive raw int64s from JS, so we must not deref arbitrary values).
fn is_live_response(r: *const ResponseData) -> bool {
    RESPONSES.with(|rs| rs.borrow().iter().any(|x| *x as *const ResponseData == r))
}

/// __fetch_stream_get(iter) → the response pointer (int64) or JS_NULL.
unsafe extern "C" fn js_fetch_stream_get(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || !qjs::is_object(*argv) {
        return qjs::sofuu_js_null();
    }
    let pv = qjs::sofuu_js_get_property_str(ctx, *argv, c"__resp".as_ptr());
    let mut p: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut p, pv);
    qjs::sofuu_js_free_value(ctx, pv);
    if p != 0 {
        let r = p as *mut ResponseData;
        if !is_live_response(r) {
            return qjs::sofuu_js_null();
        }
        qjs::sofuu_js_new_int64(ctx, p)
    } else {
        qjs::sofuu_js_null()
    }
}

/// __fetch_stream_next(respPtr) → {value,done} or undefined if none ready.
unsafe extern "C" fn js_fetch_stream_next(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_undefined();
    }
    let mut p: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut p, *argv);
    let r = p as *mut ResponseData;
    if r.is_null() || !is_live_response(r) {
        return qjs::JS_ThrowTypeError(ctx, c"Invalid Response stream handle".as_ptr());
    }

    let chunk = response_next_chunk(ctx, r);
    if !qjs::is_undefined(chunk) {
        let obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(ctx, obj, c"value".as_ptr(), chunk); /* consumes */
        qjs::sofuu_js_set_property_str(ctx, obj, c"done".as_ptr(), qjs::sofuu_js_new_bool(ctx, 0));
        return obj;
    }
    if (*r).done != 0 && (*r).errored != 0 {
        /* P1-5: a transport error surfaces as a REJECTED next() — the
         * factory's Promise.resolve preserves the rejection, so for-await
         * consumers see the failure instead of a clean end-of-stream. */
        return rejected_body_promise(ctx, r);
    }
    if (*r).done != 0 {
        let obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(ctx, obj, c"done".as_ptr(), qjs::sofuu_js_new_bool(ctx, 1));
        qjs::sofuu_js_set_property_str(ctx, obj, c"value".as_ptr(), qjs::sofuu_js_undefined());
        return obj;
    }
    qjs::sofuu_js_undefined() /* no chunk yet — the consumer must wait */
}

/// __fetch_stream_wait(respPtr) → Promise<{value,done}>.
unsafe extern "C" fn js_fetch_stream_wait(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::sofuu_js_undefined();
    }
    let mut p: i64 = 0;
    qjs::JS_ToInt64(ctx, &mut p, *argv);
    let r = p as *mut ResponseData;

    /* Helper: resolved promise with one argument value (or none). */
    macro_rules! resolved {
        ($val:expr) => {{
            let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
            let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
            let ret = qjs::JS_Call(ctx, resolvers[0], qjs::sofuu_js_undefined(), 1, &$val);
            qjs::sofuu_js_free_value(ctx, ret);
            qjs::sofuu_js_free_value(ctx, $val);
            qjs::sofuu_js_free_value(ctx, resolvers[0]);
            qjs::sofuu_js_free_value(ctx, resolvers[1]);
            promise
        }};
    }

    if r.is_null() || !is_live_response(r) {
        let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
        let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
        let ret = qjs::JS_Call(ctx, resolvers[0], qjs::sofuu_js_undefined(), 0, ptr::null());
        qjs::sofuu_js_free_value(ctx, ret);
        qjs::sofuu_js_free_value(ctx, resolvers[0]);
        qjs::sofuu_js_free_value(ctx, resolvers[1]);
        return promise;
    }
    if (*r).done != 0 && (*r).errored != 0 {
        /* P1-5: the transfer failed — waiters reject, never see {done:true}. */
        return rejected_body_promise(ctx, r);
    }
    /* If a chunk arrived between next() and wait(), return it directly. */
    let chunk = response_next_chunk(ctx, r);
    if !qjs::is_undefined(chunk) {
        let obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(ctx, obj, c"value".as_ptr(), chunk);
        qjs::sofuu_js_set_property_str(ctx, obj, c"done".as_ptr(), qjs::sofuu_js_new_bool(ctx, 0));
        return resolved!(obj);
    }
    if (*r).done != 0 {
        let obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(ctx, obj, c"done".as_ptr(), qjs::sofuu_js_new_bool(ctx, 1));
        return resolved!(obj);
    }
    /* No chunk, not done — create a pending promise to resolve on arrival.
     * Only ONE consumer may wait at a time (single pending_next slot); a
     * second waiter would silently overwrite the first and strand it. */
    if !(*r).pending_next.is_null() {
        return qjs::JS_ThrowTypeError(
            ctx,
            c"Response stream already has a pending reader — wait for it before calling next() again".as_ptr(),
        );
    }
    let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
    let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
    let pnext = Box::into_raw(Box::new(PromiseHandle {
        ctx,
        resolve: qjs::sofuu_js_dup_value(ctx, resolvers[0]),
        reject: qjs::sofuu_js_dup_value(ctx, resolvers[1]),
        async_context: qjs::JS_GetAsyncContext(qjs::JS_GetRuntime(ctx)),
    }));
    (*r).pending_next = pnext;
    (*r).pending_resolve = qjs::sofuu_js_dup_value(ctx, resolvers[0]);
    qjs::sofuu_js_free_value(ctx, resolvers[0]);
    qjs::sofuu_js_free_value(ctx, resolvers[1]);
    promise
}

/// Resolve a pending stream waiter with the next chunk (or done).
/// Called from the write callback and the completion path (loop thread).
unsafe fn response_fulfill_pending(ctx: *mut JSContext, r: *mut ResponseData) {
    if (*r).pending_next.is_null() {
        return;
    }
    let p = (*r).pending_next;
    let resolve = (*r).pending_resolve;
    (*r).pending_next = ptr::null_mut();
    (*r).pending_resolve = qjs::sofuu_js_undefined();

    if (*r).errored != 0 {
        /* P1-5: the transfer failed mid-body — reject the pending read
         * instead of handing it a clean {done:true} end-of-stream. r is
         * read only before new_fetch_error runs any JS (P1-4 rule). */
        let err = body_error(ctx, r);
        let p_box = Box::from_raw(p);
        let ret = qjs::JS_Call(ctx, p_box.reject, qjs::sofuu_js_undefined(), 1, &err);
        qjs::sofuu_js_free_value(ctx, ret);
        qjs::sofuu_js_free_value(ctx, err);
        qjs::sofuu_js_free_value(ctx, resolve);
        qjs::sofuu_js_free_value(ctx, p_box.resolve);
        qjs::sofuu_js_free_value(ctx, p_box.reject);
        return;
    }

    let chunk = response_next_chunk(ctx, r);
    let obj = qjs::sofuu_js_new_object(ctx);
    if !qjs::is_undefined(chunk) {
        qjs::sofuu_js_set_property_str(ctx, obj, c"value".as_ptr(), chunk); /* consumes */
        qjs::sofuu_js_set_property_str(ctx, obj, c"done".as_ptr(), qjs::sofuu_js_new_bool(ctx, 0));
    } else {
        qjs::sofuu_js_set_property_str(ctx, obj, c"done".as_ptr(), qjs::sofuu_js_new_bool(ctx, 1));
    }
    let ret = qjs::JS_Call(ctx, resolve, qjs::sofuu_js_undefined(), 1, &obj);
    qjs::sofuu_js_free_value(ctx, ret);
    qjs::sofuu_js_free_value(ctx, obj);
    qjs::sofuu_js_free_value(ctx, resolve);
    let p_box = Box::from_raw(p);
    qjs::sofuu_js_free_value(ctx, p_box.resolve);
    qjs::sofuu_js_free_value(ctx, p_box.reject);
}

/// Build a Response JS object from a completed fetch_req_t. With streaming
/// (take_body=0) the response is built on the first header line while the
/// body is still arriving; the response_data_t is stored back into
/// req->resp so the write callback and completion path enqueue/finalize on
/// the SAME struct the JS object holds.
unsafe fn build_response(
    ctx: *mut JSContext,
    req: &mut FetchReq,
    status: c_long,
    final_url: *const c_char,
    take_body: bool,
) -> JSValue {
    let data = Box::new(ResponseData {
        body: if take_body { std::mem::take(&mut req.body) } else { Vec::new() },
        headers_raw: std::mem::take(&mut req.headers_raw),
        url: CString::new(if final_url.is_null() { b"".to_vec() } else { CStr::from_ptr(final_url).to_bytes().to_vec() })
            .unwrap_or_default(),
        status_text: CString::new(match status {
            200 => "OK",
            201 => "Created",
            204 => "No Content",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            500 => "Internal Server Error",
            _ => "",
        })
        .unwrap_or_default(),
        chunks: VecDeque::new(),
        done: 0,
        errored: 0,
        err_msg: None,
        finalized: 0,
        parked: 0,
        aborted: 0,
        pending_next: ptr::null_mut(),
        pending_resolve: qjs::sofuu_js_undefined(),
        pending_settle: Vec::new(),
        ctx,
    });
    let data_ptr = Box::into_raw(data);
    req.resp = data_ptr;
    /* Register for the stream check callback. */
    RESPONSES.with(|rs| rs.borrow_mut().push(data_ptr));

    /* Create the JS object */
    let obj = qjs::JS_NewObjectClass(ctx, RESPONSE_CLASS_ID.load(std::sync::atomic::Ordering::Relaxed) as c_int);
    qjs::JS_SetOpaque(obj, data_ptr as *mut c_void);

    /* Properties */
    qjs::sofuu_js_set_property_str(ctx, obj, c"status".as_ptr(), qjs::sofuu_js_new_int32(ctx, status as i32));
    qjs::sofuu_js_set_property_str(
        ctx,
        obj,
        c"ok".as_ptr(),
        qjs::sofuu_js_new_bool(ctx, if (200..300).contains(&status) { 1 } else { 0 }),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        obj,
        c"statusText".as_ptr(),
        qjs::sofuu_js_new_string(ctx, (*data_ptr).status_text.as_ptr()),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        obj,
        c"url".as_ptr(),
        qjs::sofuu_js_new_string(ctx, (*data_ptr).url.as_ptr()),
    );

    /* Methods */
    qjs::sofuu_js_set_property_str(
        ctx,
        obj,
        c"text".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, response_text, c"text".as_ptr(), 0),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        obj,
        c"json".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, response_json, c"json".as_ptr(), 0),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        obj,
        c"arrayBuffer".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, response_array_buffer, c"arrayBuffer".as_ptr(), 0),
    );
    /* Response.body — a real accessor returning the async iterator. */
    let body_getter = qjs::sofuu_js_new_cfunction(ctx, response_body_getter, c"body".as_ptr(), 0);
    let body_atom = qjs::JS_NewAtom(ctx, c"body".as_ptr());
    qjs::JS_DefineProperty(
        ctx,
        obj,
        body_atom,
        qjs::sofuu_js_undefined(),
        body_getter,
        qjs::sofuu_js_undefined(),
        qjs::JS_PROP_HAS_GET | qjs::JS_PROP_HAS_CONFIGURABLE,
    );
    qjs::JS_FreeAtom(ctx, body_atom);
    qjs::sofuu_js_free_value(ctx, body_getter);

    /* headers object with .get() method — a getter function that resolves
     * headers from the LIVE ResponseData each call, so headers arriving
     * after the first callback are always visible. */
    let headers_obj = qjs::sofuu_js_new_object(ctx);
    let hdr_data: [JSValue; 1] = [qjs::sofuu_js_new_int64(ctx, data_ptr as i64)];
    let get_fn = qjs::JS_NewCFunctionData(
        ctx,
        headers_get as qjs::JSCFunctionDataFn,
        1,
        0,
        1,
        hdr_data.as_ptr(),
    );
    /* NOTE: set_property_str STEALS the reference — do NOT free get_fn
     * afterwards (a double-free corrupts the heap and crashes later). */
    qjs::sofuu_js_set_property_str(ctx, headers_obj, c"get".as_ptr(), get_fn);
    qjs::sofuu_js_free_value(ctx, hdr_data[0]);
    qjs::sofuu_js_set_property_str(ctx, obj, c"headers".as_ptr(), headers_obj);

    obj
}

// ── curl-multi ↔ libuv bridge ────────────────────────────────────────

struct CurlContext {
    sockfd: c_int,
    poll_handle: *mut UvPoll,
}

unsafe extern "C" fn curl_close_cb(handle: *mut UvHandle) {
    // SAFETY: data set at creation; handle fully closed here.
    let ctx = *(handle as *mut *mut CurlContext);
    libc::free(handle as *mut c_void);
    drop(Box::from_raw(ctx));
}

/// Mirror C exactly: uv_close the poll handle; the close callback (which
/// reads handle->data) frees BOTH the poll storage and the Box'd context.
unsafe fn destroy_curl_context(context: *mut CurlContext) {
    uv::uv_close((*context).poll_handle as *mut UvHandle, Some(curl_close_cb));
}

unsafe fn create_curl_context(sockfd: c_int) -> *mut CurlContext {
    let context = Box::into_raw(Box::new(CurlContext {
        sockfd,
        poll_handle: ptr::null_mut(),
    }));
    let poll = libc::malloc(uv::sofuu_uv_poll_size()) as *mut UvPoll;
    (*context).poll_handle = poll;
    uv::uv_poll_init_socket(sofuu_loop_get(), poll, sockfd);
    *(poll as *mut *mut CurlContext) = context;
    context
}

// ── Response body + header write callbacks ───────────────────────────

unsafe extern "C" fn write_body_cb(
    ptr: *mut c_void,
    size: usize,
    nmemb: usize,
    userdata: *mut c_void,
) -> usize {
    let n = size * nmemb;
    let req = userdata as *mut FetchReq;
    if !valid_req(req) {
        return 0;
    }
    /* Keep the full body for text()/json()/arrayBuffer() — capped so a
     * misbehaving endpoint cannot exhaust memory. js-9: the caller may
     * lower the cap per request (maxBodyBytes); crossing it aborts the
     * transfer and the DONE error path names the cap. */
    let body_cap = if (*req).max_body > 0 { (*req).max_body } else { BODY_CAP };
    if (*req).body.len() + n > body_cap {
        (*req).cap_hit = 1;
        return 0; /* hard cap; aborts the transfer */
    }
    (*req).body.extend_from_slice(std::slice::from_raw_parts(ptr as *const u8, n));

    /* Streaming: enqueue the chunk ONLY — never run JS here (we are inside
     * curl_multi_socket_action; the uv_check_t fulfils waiters in a safe
     * loop context after this callback returns). */
    if !(*req).resp.is_null() {
        /* Chunks queue unconditionally once the response exists. A reader
         * gate ("queue only once .body is iterated") was tried and reverted:
         * bytes that arrive before the first read would be lost — on
         * localhost that is every byte (the transfer completes inside one
         * loop tick, before the consumer's first microtask). The duplicate
         * buffering this costs is bounded by STREAM_CAP and freed with the
         * response; correctness of late-attached consumers outranks it. */
        if (*req).resp_cap + n > STREAM_CAP {
            return 0; /* hard cap */
        }
        (*req).resp_cap += n;
        response_enqueue((*req).resp, std::slice::from_raw_parts(ptr as *const u8, n));
        fetch_stream_pump();
    }
    n
}

unsafe extern "C" fn write_header_cb(
    ptr: *mut c_void,
    size: usize,
    nmemb: usize,
    userdata: *mut c_void,
) -> usize {
    let n = size * nmemb;
    let req = userdata as *mut FetchReq;
    if !valid_req(req) {
        return 0;
    }
    let block = std::slice::from_raw_parts(ptr as *const u8, n);
    let is_header_line = !block.starts_with(b"HTTP/")
        && !block.starts_with(b":")
        && block.iter().any(|&b| b == b':');

    if is_header_line {
        /* net-4 hardening: cap the accumulated header block so a hostile
         * endpoint cannot balloon memory with endless headers. Returning 0
         * aborts the transfer (surfaces as a write error). */
        let dst_len = if (*req).resp.is_null() {
            (*req).headers_raw.len()
        } else {
            (*(*req).resp).headers_raw.len()
        };
        if dst_len.saturating_add(n) > HEADER_CAP {
            return 0;
        }
        if (*req).resp.is_null() {
            /* Response not built yet — accumulate in the req. */
            (*req).headers_raw.extend_from_slice(block);
        } else {
            /* Response exists — append straight into its live buffer so
             * headers.get() (which reads the ResponseData) sees them. */
            (*(*req).resp).headers_raw.extend_from_slice(block);
        }
    }

    /* The first NON-status callback = the response headers: build the
     * Response now (status known) and resolve the fetch promise, so
     * consumers can start reading res.body while the transfer is still in
     * flight. build_response moves the accumulated headers into the
     * ResponseData; later header lines append directly to it.
     *
     * P1-3: NOT on a 3xx — the fetch promise must resolve only on the FINAL
     * response (r.status must never be the first hop's 3xx). Redirect-hop
     * headers keep accumulating in req.headers_raw so the completion path
     * can read Location and re-issue the transfer. */
    if (*req).resp.is_null() && is_header_line {
        let mut status: c_long = 0;
        curl::curl_easy_getinfo((*req).easy, curl::CURLINFO_RESPONSE_CODE, &mut status as *mut c_long);
        if !(300..400).contains(&status) {
            let mut final_url: *mut c_char = ptr::null_mut();
            curl::curl_easy_getinfo((*req).easy, curl::CURLINFO_EFFECTIVE_URL, &mut final_url);

            let ctx = (*req).ctx;
            let mut req_ref = &mut *req;
            let response = build_response(ctx, &mut req_ref, status, final_url, false);
            (*(*req).resp).done = 0;
            sofuu_promise_resolve((*req).promise, response);
            qjs::sofuu_js_free_value(ctx, response);
            /* NOTE: no sofuu_flush_jobs here — we are inside
             * curl_multi_socket_action; running JS microtasks would re-enter
             * curl (CURLM_RECURSIVE_API_CALL). The loop pumps after uv_run. */
        }
    }
    n
}

/// Enqueue a chunk (called from the curl write callback, loop thread).
unsafe fn response_enqueue(r: *mut ResponseData, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    // P3 (AUDIT-2026-09-07): the old ResponseChunk wrapper heap-allocated a
    // Box per chunk just to carry a dead `len` field (suppressed with
    // `let _ = c.len;`) before the Vec was moved out — plain push_back.
    (*r).chunks.push_back(data.to_vec());
}

/// Kick the check handle so pending waiters are fulfilled after the current
/// uv_run iteration (safe JS context). Safe to call from curl callbacks.
unsafe fn fetch_stream_pump() {
    let check = stream_check_for(sofuu_loop_get());
    if check.is_null() {
        return;
    }
    uv::uv_check_start(check, Some(stream_check_cb));
}

unsafe extern "C" fn stream_check_cb(check: *mut UvCheck) {
    uv::uv_check_stop(check);
    /* One pass: fulfill any response with queued chunks or done.
     * P1-4: the worklist is snapshotted under the borrow and the borrow is
     * DROPPED before any JS runs — response_fulfill_pending's
     * JS_CallConstructor allocates and can collect a dead Response, whose
     * finalizer borrow_mut()s this same cell (BorrowMutError abort).
     * Candidates are re-validated with is_live_response before their JS
     * runs; after its constructor call response_fulfill_pending never
     * dereferences r again, so a response collected mid-fulfillment is
     * harmless. Per-response order (fulfill, then settle) is preserved. */
    let mut work: Vec<(
        *mut JSContext,
        *mut ResponseData,
        Vec<*mut PromiseHandle>,
        Option<String>,
        bool,
    )> = Vec::new();
    RESPONSES.with(|rs| {
        let rs = rs.borrow();
        for &r in rs.iter() {
            let mut settle_err: Option<String> = None;
            let mut settle_abort = false;
            let mut settles: Vec<*mut PromiseHandle> = Vec::new();
            if (*r).done != 0 {
                settles = std::mem::take(&mut (*r).pending_settle);
                /* P1-5: snapshot the error message under the borrow — the
                 * settle path below never dereferences r again (P1-4 rule).
                 * P1-2: the abort flag rides along so the rejection keeps its
                 * AbortError name. */
                if (*r).errored != 0 {
                    settle_err = Some(resp_err_msg(r));
                    settle_abort = (*r).aborted != 0;
                }
            }
            let needs_fulfill =
                !(*r).pending_next.is_null() && (!(*r).chunks.is_empty() || (*r).done != 0);
            if !settles.is_empty() || needs_fulfill {
                work.push(((*r).ctx, r, settles, settle_err, settle_abort));
            }
        }
    });
    for (ctx, r, settles, settle_err, settle_abort) in work {
        if is_live_response(r) {
            response_fulfill_pending(ctx, r);
        }
        for settle in settles {
            match &settle_err {
                /* P1-5: an errored transfer rejects its text()/json()/
                 * arrayBuffer() waiters instead of resolving them. reject
                 * consumes the error (promise.rs memory contract). */
                Some(msg) => {
                    let err = if settle_abort {
                        new_abort_error(ctx)
                    } else {
                        new_fetch_error(ctx, msg)
                    };
                    sofuu_promise_reject(settle, err)
                }
                None => sofuu_promise_resolve(settle, qjs::sofuu_js_undefined()),
            }
        }
    }
    /* AUDIT-2026-10-31 P1-3: a response collected after DONE (the finalizer
     * defers while its waiters are armed) is parked HERE, once it has none
     * left — the reader's continuation is queued by the settle above, so the
     * next fetch's reclaim runs after it consumed the body. */
    let mut park: Vec<*mut ResponseData> = Vec::new();
    RESPONSES.with(|rs| {
        let rs = rs.borrow();
        for &r in rs.iter() {
            if (*r).finalized != 0
                && (*r).done != 0
                && (*r).parked == 0
                && (*r).pending_settle.is_empty()
                && (*r).pending_next.is_null()
            {
                park.push(r);
            }
        }
    });
    for r in park {
        park_orphan_resp(r);
    }
}

/// Return a promise that resolves (undefined) once the body transfer is
/// complete — text()/json()/arrayBuffer() await this before reading.
unsafe fn response_wait_done(ctx: *mut JSContext, r: *mut ResponseData) -> JSValue {
    if (*r).done != 0 && (*r).errored != 0 {
        /* P1-5: an errored transfer's waiters reject — resolving here made
         * the chained text()/json()/arrayBuffer() read a truncated body. */
        return rejected_body_promise(ctx, r);
    }
    if (*r).done != 0 {
        /* Done AND clean (the errored case returned above): pre-resolve so
         * the chained text() reads the completed body synchronously. */
        let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
        let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
        let ret = qjs::JS_Call(ctx, resolvers[0], qjs::sofuu_js_undefined(), 0, ptr::null());
        qjs::sofuu_js_free_value(ctx, ret);
        qjs::sofuu_js_free_value(ctx, resolvers[0]);
        qjs::sofuu_js_free_value(ctx, resolvers[1]);
        return promise;
    }
    /* net-8: NOT done — always arm. The old `|| !pending_settle.is_null()`
     * pre-resolved every waiter after the first, so the second mid-stream
     * text()/json()/arrayBuffer() read a partial body. A Vec holds any
     * number of concurrent waiters; the DONE pump settles them all. */
    let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
    let promise = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
    let p = Box::into_raw(Box::new(PromiseHandle {
        ctx,
        resolve: qjs::sofuu_js_dup_value(ctx, resolvers[0]),
        reject: qjs::sofuu_js_dup_value(ctx, resolvers[1]),
        async_context: qjs::JS_GetAsyncContext(qjs::JS_GetRuntime(ctx)),
    }));
    (*r).pending_settle.push(p);
    qjs::sofuu_js_free_value(ctx, resolvers[0]);
    qjs::sofuu_js_free_value(ctx, resolvers[1]);
    promise
}

// ── Multi-handle completion ──────────────────────────────────────────

unsafe fn check_multi_info_global() {
    let mut pending: c_int = 0;
    loop {
        let message = curl::curl_multi_info_read(curl_multi(), &mut pending);
        if message.is_null() {
            break;
        }
        let msg = *message;
        if msg.msg != curl::CURLMSG_DONE {
            continue;
        }

        let easy = msg.easy_handle;
        let return_code = msg.result;

        let mut req_ptr: *mut c_void = ptr::null_mut();
        curl::curl_easy_getinfo(easy, curl::CURLINFO_PRIVATE, &mut req_ptr);
        let req = req_ptr as *mut FetchReq;

        /* A redirect hop re-arms the SAME easy handle — the transfer must
         * stay registered with the multi and req must stay alive. */
        let mut keep_transfer = false;

        if !req.is_null() {
            let ctx = (*req).ctx;

            if return_code == curl::CURLE_OK {
                let mut status: c_long = 0;
                let mut final_url: *mut c_char = ptr::null_mut();
                curl::curl_easy_getinfo(easy, curl::CURLINFO_RESPONSE_CODE, &mut status as *mut c_long);
                curl::curl_easy_getinfo(easy, curl::CURLINFO_EFFECTIVE_URL, &mut final_url);

                /* P1-3 + net-4: FOLLOWLOCATION is off, so a 3xx here is a
                 * HOP, not the response — re-issue the next request and keep
                 * the promise pending. It resolves only on the final (non-
                 * 3xx) response, so r.status is never the first hop's 3xx. */
                /* Settled in an arm below → the fall-through finalize must
                 * NOT touch the promise again: reject frees the handle
                 * (promise.rs memory contract), so a second settle would be
                 * a use-after-free. */
                let mut rejected = false;
                if (*req).resp.is_null() && (300..400).contains(&status) {
                    let cur_url = if final_url.is_null() {
                        String::new()
                    } else {
                        CStr::from_ptr(final_url).to_string_lossy().into_owned()
                    };
                    match extract_location(&(*req).headers_raw) {
                        Some(_loc) if (*req).hops >= MAX_REDIRECTS => {
                            sofuu_promise_reject(
                                (*req).promise,
                                new_fetch_error(ctx, "fetch: too many redirects"),
                            );
                            rejected = true;
                        }
                        Some(loc) => match resolve_location(&cur_url, &loc) {
                            Some(next) => match redirect_reissue(req, status, &cur_url, &next) {
                                Ok(()) => keep_transfer = true,
                                Err(reason) => {
                                    sofuu_promise_reject((*req).promise, new_fetch_error(ctx, reason));
                                    rejected = true;
                                }
                            },
                            None => {
                                sofuu_promise_reject(
                                    (*req).promise,
                                    new_fetch_error(ctx, "fetch: invalid redirect Location"),
                                );
                                rejected = true;
                            }
                        },
                        /* No Location (304 and friends) — this IS the final
                         * response: fall through with the accumulated
                         * headers/body. */
                        None => {}
                    }
                }

                if !keep_transfer && !rejected {
                    if !(*req).resp.is_null() {
                        /* Streaming: the response already resolved on the first
                         * header line; transfer the buffered body + mark done.
                         * Pending waiters are fulfilled by the uv_check_t. */
                        let resp = (*req).resp;
                        (*resp).body = std::mem::take(&mut (*req).body);
                        (*resp).done = 1;
                        if (*resp).finalized != 0 {
                            /* The JS object was collected mid-transfer; the pump
                             * will settle its waiters, and the response is
                             * reclaimed at the next fetch — after which every
                             * reader microtask has run and nothing references it
                             * (freeing now would hit the async parse). */
                            reclaim_orphan_resp();
                            park_orphan_resp(resp);
                            (*req).resp = ptr::null_mut();
                        }
                        fetch_stream_pump();
                    } else {
                        /* No header block (e.g. empty body) — build + resolve. */
                        let mut req_ref = &mut *req;
                        let response = build_response(ctx, &mut req_ref, status, final_url, true);
                        sofuu_promise_resolve((*req).promise, response);
                        qjs::sofuu_js_free_value(ctx, response);
                    }
                }
            } else {
                /* net-4: when opensocket refused a link-local/metadata
                 * target, say so — the generic connect error hides the why. */
                let msg_c = if (*req).refused != 0 {
                    match (*req).policy_refused {
                        /* H-02(b): the policy refused the RESOLVED address. */
                        Some(rule) => CString::new(format!(
                            "E_PERMISSION_DENIED: address refused by network policy ({rule})"
                        ))
                        .unwrap_or_default(),
                        None => CString::new(
                            "fetch blocked: link-local/metadata address refused",
                        )
                        .unwrap(),
                    }
                } else if (*req).cap_hit != 0 {
                    /* js-9: write_body_cb aborted this transfer on the
                     * caller's maxBodyBytes — name the cap instead of
                     * surfacing curl's generic write error. */
                    CString::new(format!(
                        "fetch: response body exceeds maxBodyBytes ({} bytes cap)",
                        (*req).max_body
                    ))
                    .unwrap_or_default()
                } else {
                    CString::new(CStr::from_ptr(curl::curl_easy_strerror(return_code)).to_bytes())
                        .unwrap_or_default()
                };
                let err = qjs::JS_NewError(ctx);
                qjs::sofuu_js_set_property_str(ctx, err, c"message".as_ptr(), qjs::sofuu_js_new_string(ctx, msg_c.as_ptr()));
                // boundary-v1: classify pre-dispatch vs post-dispatch curl failures
                // so drops after bytes may have left the process never trigger silent retries.
                let env = if (*req).refused != 0 {
                    crate::rt::boundary::BoundaryEnvelope::from_code(
                        "E_PERMISSION_DENIED",
                        crate::rt::boundary::SideEffectClass::ReadOnly,
                        "",
                    )
                } else if (*req).cap_hit != 0 {
                    crate::rt::boundary::BoundaryEnvelope::from_code(
                        "E_SCHEMA",
                        crate::rt::boundary::SideEffectClass::ReadOnly,
                        "",
                    )
                } else {
                    let pre_dispatch = matches!(
                        return_code,
                        3 | 5 | 6 | curl::CURLE_COULDNT_CONNECT // URL_MALFORMAT | RESOLVE_PROXY | RESOLVE_HOST | CONNECT
                    );
                    let se = if (*req).resp.is_null() {
                        crate::rt::boundary::SideEffectClass::NonIdempotentWrite
                    } else {
                        crate::rt::boundary::SideEffectClass::ReadOnly
                    };
                    let code = if return_code == curl::CURLE_OPERATION_TIMEDOUT {
                        "E_NETWORK_TIMEOUT"
                    } else {
                        "E_NETWORK"
                    };
                    crate::rt::boundary::classify_dispatch_failure(!pre_dispatch, code, se, "")
                };
                if let Ok(oc) = CString::new(env.outcome.as_str()) {
                    qjs::sofuu_js_set_property_str(ctx, err, c"outcome".as_ptr(), qjs::sofuu_js_new_string(ctx, oc.as_ptr()));
                }
                qjs::sofuu_js_set_property_str(ctx, err, c"retryable".as_ptr(), qjs::sofuu_js_new_bool(ctx, i32::from(env.retryable)));
                qjs::sofuu_js_set_property_str(ctx, err, c"degraded".as_ptr(), qjs::sofuu_js_new_bool(ctx, 0));
                if env.outcome == crate::rt::boundary::Outcome::OutcomeUnknown {
                    qjs::sofuu_js_set_property_str(ctx, err, c"outcome_unknown".as_ptr(), qjs::sofuu_js_new_bool(ctx, 1));
                }
                if !(*req).resp.is_null() {
                    /* Transfer error: end the stream with done. */
                    qjs::sofuu_js_free_value(ctx, err); /* not consumed below */
                    let resp = (*req).resp;
                    (*resp).done = 1;
                    (*resp).errored = 1;
                    /* P1-5: capture curl's error text — every consume surface
                     * rejects with this instead of ending cleanly. */
                    (*resp).err_msg = Some(msg_c.to_string_lossy().into_owned());
                    if (*resp).finalized != 0 {
                        /* P1-2: same park as the DONE path — the JS object was
                         * collected mid-transfer, so the error path must not
                         * drop this ~body-sized buffer unreclaimable. The pump
                         * settles its waiters; the orphan is reclaimed at the
                         * next fetch, after every reader microtask has run. */
                        reclaim_orphan_resp();
                        park_orphan_resp(resp);
                        (*req).resp = ptr::null_mut();
                    }
                    fetch_stream_pump();
                } else {
                    sofuu_promise_reject((*req).promise, err);
                }
            }

            if !keep_transfer {
                if !(*req).req_headers.is_null() {
                    curl::curl_slist_free_all((*req).req_headers);
                }
                if !(*req).resolve_list.is_null() {
                    curl::curl_slist_free_all((*req).resolve_list);
                    (*req).resolve_list = ptr::null_mut();
                }
                /* P1-2: the transfer is over — untrack it and drop the
                 * caller's signal ref (the poller's list must never hold a
                 * freed pointer). */
                unregister_req(req);
                let signal = (*req).signal;
                (*req).signal = qjs::sofuu_js_undefined();
                drop(Box::from_raw(req));
                if !qjs::is_undefined(signal) {
                    qjs::sofuu_js_free_value(ctx, signal);
                }

                sofuu_flush_jobs(ctx);
            }
        }

        if !keep_transfer {
            curl::curl_multi_remove_handle(curl_multi(), easy);
            curl::curl_easy_cleanup(easy);
        }
    }
}

unsafe extern "C" fn curl_perform_global(req: *mut UvPoll, _status: c_int, events: c_int) {
    // SAFETY: the poll handle's data points at its CurlContext (set at
    // creation) — exactly C's `req->data` contract.
    let context = *(req as *mut *mut CurlContext);
    let sockfd = (*context).sockfd;
    let mut flags: c_int = 0;
    if events & uv::UV_READABLE != 0 {
        flags |= curl::CURL_CSELECT_IN;
    }
    if events & uv::UV_WRITABLE != 0 {
        flags |= curl::CURL_CSELECT_OUT;
    }
    let mut running_handles: c_int = 0;
    curl::curl_multi_socket_action(curl_multi(), sockfd, flags, &mut running_handles);
    check_multi_info_global();
}

unsafe extern "C" fn on_timeout(_t: *mut UvTimer) {
    let mut running_handles: c_int = 0;
    curl::curl_multi_socket_action(curl_multi(), curl::CURL_SOCKET_TIMEOUT, 0, &mut running_handles);
    check_multi_info_global();
}

unsafe extern "C" fn handle_socket(
    _easy: *mut Curl,
    s: c_int,
    action: c_int,
    _userp: *mut c_void,
    socketp: *mut c_void,
) -> c_int {
    if action == curl::CURL_POLL_IN || action == curl::CURL_POLL_OUT || action == curl::CURL_POLL_INOUT {
        let curl_context: *mut CurlContext = if !socketp.is_null() {
            socketp as *mut CurlContext
        } else {
            let ctx = create_curl_context(s);
            curl::curl_multi_assign(curl_multi(), s, ctx as *mut c_void);
            ctx
        };
        let mut events: c_int = 0;
        if action != curl::CURL_POLL_IN {
            events |= uv::UV_WRITABLE;
        }
        if action != curl::CURL_POLL_OUT {
            events |= uv::UV_READABLE;
        }
        uv::uv_poll_start((*curl_context).poll_handle, events, Some(curl_perform_global));
    } else {
        if !socketp.is_null() {
            let ctx = socketp as *mut CurlContext;
            uv::uv_poll_stop((*ctx).poll_handle);
            destroy_curl_context(ctx); /* ctx freed by curl_close_cb */
            curl::curl_multi_assign(curl_multi(), s, ptr::null_mut());
        }
    }
    0
}

unsafe extern "C" fn start_timeout(_multi: *mut CurlM, timeout_ms: c_long, _userp: *mut c_void) -> c_int {
    let timer = timeout_timer_for(sofuu_loop_get());
    if timer.is_null() {
        return 0;
    }
    if timeout_ms < 0 {
        uv::uv_timer_stop(timer);
    } else {
        let ms = if timeout_ms == 0 { 1 } else { timeout_ms as u64 };
        uv::uv_timer_start(timer, Some(on_timeout), ms, 0);
    }
    0
}

// ── SSRF guards + manual redirect machinery (net-4 / net-5 / net-6 / P1-3) ──

/// Entry-level URL guard: loopback, RFC 1918 private subnets, and cloud-metadata
/// IPs are refused by default unless loopback is allowed explicitly.
fn ssrf_url_reject(url: &str, policy_loop_ok: bool) -> Option<&'static str> {
    /* JR-092 (AUDIT-2026-11-08): a set-but-false switch (SOFUU_ALLOW_LOOPBACK=0)
     * used to switch the guard OFF; only a truthy value may. */
    if crate::rt::policy::env_truthy("SOFUU_WEB_ALLOW_INTERNAL") {
        return None;
    }
    /* SOFUU_ALLOW_LOOPBACK=1 permits LOOPBACK only; the metadata endpoint and
     * private ranges stay refused (JR-090/JR-092). */
    let loop_ok = policy_loop_ok || crate::rt::policy::env_truthy("SOFUU_ALLOW_LOOPBACK");
    if let Some((_scheme, authority, _path)) = url_parts(url) {
        let host = authority.rsplit('@').next().unwrap_or(authority);
        /* JR-092: [::1] used to fall through — splitting an authority on the
         * first colon turns "[::1]:8080" into "[", which parses as nothing.
         * A bracketed host is parsed between the brackets instead. */
        let host_no_port = if let Some(rest) = host.strip_prefix('[') {
            match rest.find(']') {
                Some(end) => &rest[..end],
                None => rest,
            }
        } else {
            host.split(':').next().unwrap_or(host)
        };
        if host_no_port.eq_ignore_ascii_case("localhost") || host_no_port.ends_with(".localhost") {
            if loop_ok {
                return None;
            }
            return Some("fetch blocked: loopback host refused (localhost) — set SOFUU_ALLOW_LOOPBACK=1 to permit it");
        }
        if let Ok(ip) = host_no_port.parse::<std::net::IpAddr>() {
            if let Some(class) = crate::rt::policy::ip_internal_class(ip) {
                if class == "loopback" && loop_ok {
                    return None;
                }
                /* JR-090: the refusal names the class it refused, so a
                 * loopback dev server is not reported as a metadata IP. */
                return Some(match class {
                    "cloud metadata" => "fetch blocked: cloud metadata address refused (169.254.169.254)",
                    "loopback" => "fetch blocked: loopback address refused — set SOFUU_ALLOW_LOOPBACK=1 to permit it",
                    "private" => "fetch blocked: private network address refused (RFC 1918)",
                    "CGNAT" => "fetch blocked: CGNAT address refused (100.64.0.0/10)",
                    "link-local" => "fetch blocked: link-local address refused",
                    "unique-local" => "fetch blocked: unique-local IPv6 address refused (fc00::/7)",
                    "unspecified" => "fetch blocked: unspecified address refused",
                    "broadcast" => "fetch blocked: broadcast address refused",
                    _ => "fetch blocked: internal network address refused",
                });
            }
        }
    }
    None
}

/// M3.4: publish the active libcurl/TLS posture and PQC LAN build state for
/// sofuu doctor --json. The PQC-LAN route lives behind the opt-in feature;
/// the fetch TLS backend is read from libcurl itself at runtime.
pub fn tls_posture() -> serde_json::Value {
    let p = sofuu_ffi::curl::tls_posture();
    serde_json::json!({
        "libcurl": p.version,
        "ssl": p.ssl_version,
        "x25519mlkem768": p.x25519mlkem768,
        "pqc_lan_built": cfg!(feature = "pqc-lan"),
        "openssl_build": cfg!(feature = "tls-openssl"),
        "strict_require_pqc_tls": crate::rt::policy::env_truthy("SOFUU_REQUIRE_PQC_TLS"),
    })
}

/// Does the LOADED policy allow loopback? (net.allow_loopback / allowLoopback)
/// The env switch is folded in by ssrf_url_reject itself.
unsafe fn policy_loopback_ok(ctx: *mut JSContext) -> bool {
    let p = crate::rt::policy::policy_json(ctx);
    crate::rt::policy::loopback_allowed(&p)
}

/// fetch only speaks http(s) (web.js's own guard mirrors this).
fn scheme_ok(url: &str) -> bool {
    let low = url.to_ascii_lowercase();
    low.starts_with("http://") || low.starts_with("https://")
}

/// (scheme, authority, path+query without fragment) for an http(s) URL.
/// None when the URL has no scheme, a non-http scheme, or an empty
/// authority (e.g. `http:///x`).
fn url_parts(url: &str) -> Option<(&str, &str, &str)> {
    let (s, rest) = url.split_once("://")?;
    let sl = s.to_ascii_lowercase();
    if sl != "http" && sl != "https" {
        return None;
    }
    let no_frag = rest.split('#').next().unwrap_or(rest);
    match no_frag.find('/') {
        Some(i) => Some((s, &no_frag[..i], &no_frag[i..])),
        None => Some((s, no_frag, "/")),
    }
}

/// scheme://authority (lowercased, scheme included so an https→http
/// downgrade also counts as an origin change). None when the URL does not
/// parse to a non-empty authority. Over-matching (case differences) errs
/// safe: credentials get stripped one hop early.
fn origin_of(url: &str) -> Option<String> {
    let (scheme, rest) = url.split_once("://")?;
    let low = scheme.to_ascii_lowercase();
    if low != "http" && low != "https" {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return None;
    }
    Some(format!("{}://{}", low, authority.to_ascii_lowercase()))
}

/// RFC 3986 §5.2.4 remove_dot_segments over a URL path.
fn remove_dot_segments(path: &str) -> String {
    let mut segs: Vec<&str> = Vec::new();
    let mut trailing = false;
    for seg in path.split('/').skip(1) {
        match seg {
            "" | "." => trailing = true,
            ".." => {
                segs.pop();
                trailing = true;
            }
            s => {
                segs.push(s);
                trailing = false;
            }
        }
    }
    let mut out = String::new();
    for s in &segs {
        out.push('/');
        out.push_str(s);
    }
    if trailing && !out.ends_with('/') {
        out.push('/');
    }
    if out.is_empty() {
        out.push('/');
    }
    out
}

/// Resolve a Location value against the current URL (RFC 3986 §5, relative
/// reference rules). Absolute non-http(s) targets → None (net-4: no ftp://
/// or file:// redirect targets). Dot segments are normalized in the result.
fn resolve_location(cur: &str, loc_raw: &str) -> Option<String> {
    let loc = loc_raw.trim();
    let loc = loc.split('#').next().unwrap_or("");
    if loc.is_empty() {
        return None;
    }
    /* Absolute URI? ':' before any '/'. Non-http(s) absolute targets are
     * refused — anything with a scheme that is not http(s) never resolves. */
    let is_absolute = matches!(
        loc.char_indices().find(|&(_, c)| c == ':' || c == '/'),
        Some((_, ':'))
    );
    if is_absolute && !(loc.starts_with("http://") || loc.starts_with("https://")) {
        return None;
    }
    let (scheme, auth, cur_path) = url_parts(cur)?;
    let path_only = cur_path.split('?').next().unwrap_or("/");
    let merged: String = if is_absolute {
        loc.to_string()
    } else if let Some(rest) = loc.strip_prefix("//") {
        format!("{}://{}", scheme, rest)
    } else if loc.starts_with('/') {
        format!("{}://{}{}", scheme, auth, loc)
    } else if loc.starts_with('?') {
        format!("{}://{}{}{}", scheme, auth, path_only, loc)
    } else {
        let dir = match path_only.rfind('/') {
            Some(i) => &path_only[..=i],
            None => "/",
        };
        format!("{}://{}{}{}", scheme, auth, dir, loc)
    };
    /* Normalize dot segments in the final path (and only the path). */
    let (s2, a2, p2) = url_parts(&merged)?;
    if a2.is_empty() {
        return None;
    }
    let (path, query) = match p2.find('?') {
        Some(i) => (&p2[..i], &p2[i..]),
        None => (p2, ""),
    };
    Some(format!("{}://{}{}{}", s2, a2, remove_dot_segments(path), query))
}

/// Pull the Location header value out of a raw header block
/// (case-insensitive name match, first match wins, CR/LF trimmed).
fn extract_location(headers: &[u8]) -> Option<String> {
    for line in headers.split(|&b| b == b'\n') {
        let line = if line.last() == Some(&b'\r') {
            &line[..line.len() - 1]
        } else {
            line
        };
        if line.len() >= 9 && line[..9].eq_ignore_ascii_case(b"location:") {
            return Some(String::from_utf8_lossy(&line[9..]).trim().to_string());
        }
    }
    None
}

/// True when the address libcurl is about to connect to is link-local — the
/// metadata class: 169.254/16, IPv4-mapped ::ffff:169.254/16, and
/// fe80::/10. Wire-level guard: fires for EVERY connection (initial or
/// redirect hop) on the resolved sockaddr, so alternate IPv4 encodings and
/// DNS names that resolve into the range are covered with no URL parsing.
/// sockaddr layout (probe-verified): sockaddr_in.sin_addr at addr+4,
/// sockaddr_in6.sin6_addr at addr+8, both network byte order.
unsafe fn sockaddr_is_linklocal(sa: *const curl::CurlSockaddr) -> bool {
    let sa = &*sa;
    match sa.family {
        libc::AF_INET => sa.addrlen >= 6 && sa.addr[4] == 169 && sa.addr[5] == 254,
        libc::AF_INET6 => {
            /* fe80::/10 */
            if sa.addrlen >= 10 && sa.addr[8] == 0xfe && (sa.addr[9] & 0xc0) == 0x80 {
                return true;
            }
            /* IPv4-mapped ::ffff:a.b.c.d */
            sa.addrlen >= 24
                && sa.addr[8..18].iter().all(|&b| b == 0)
                && sa.addr[18] == 0xff
                && sa.addr[19] == 0xff
                && sa.addr[20] == 169
                && sa.addr[21] == 254
        }
        _ => false,
    }
}

/// The IP libcurl is about to connect to, decoded from the resolved sockaddr
/// (same probe-verified layout as sockaddr_is_linklocal).
unsafe fn sockaddr_ip(sa: *const curl::CurlSockaddr) -> Option<std::net::IpAddr> {
    let sa = &*sa;
    match sa.family {
        libc::AF_INET => {
            if sa.addrlen < 6 {
                return None;
            }
            Some(std::net::IpAddr::V4(std::net::Ipv4Addr::new(
                sa.addr[4], sa.addr[5], sa.addr[6], sa.addr[7],
            )))
        }
        libc::AF_INET6 => {
            if sa.addrlen < 24 {
                return None;
            }
            let mut o = [0u8; 16];
            o.copy_from_slice(&sa.addr[8..24]);
            Some(std::net::IpAddr::V6(std::net::Ipv6Addr::from(o)))
        }
        _ => None,
    }
}

/// H-02(b): does the request's policy refuse the address curl resolved?
/// Deliberately judged on the SOCKADDR, not on the URL host: a name that
/// resolves to a denied/private address (and a redirect to one) is caught at
/// the last moment before connect(2), with no extra DNS lookup.
unsafe fn policy_refuses_ip(req: *mut FetchReq, ip: std::net::IpAddr) -> Option<&'static str> {
    if crate::rt::policy::ip_denied(&(*req).policy_deny_ips, ip) {
        return Some("R7.1/net.deny");
    }
    if (*req).policy_ssrf != 0 && crate::rt::policy::ip_is_internal(ip) {
        /* SOFUU_ALLOW_LOOPBACK / net.allow_loopback is the documented escape
         * hatch for local fixtures, and the URL-level gate honours it
         * (policy_loopback_ok). The RESOLVED-address gate has to agree, or the
         * hatch is a no-op for every name that resolves to 127.0.0.1 — which
         * is how a memory-adapter conformance run died with E_PERMISSION_DENIED
         * even though the operator had set it. It exempts loopback only:
         * metadata, private, CGNAT and ULA stay refused. */
        let exempt = crate::rt::policy::ip_internal_class(ip) == Some("loopback")
            && policy_loopback_ok((*req).ctx);
        if !exempt {
            return Some("R7.1/net.ssrf");
        }
    }
    None
}

unsafe fn policy_refuses_address(
    req: *mut FetchReq,
    address: *mut curl::CurlSockaddr,
) -> Option<&'static str> {
    policy_refuses_ip(req, sockaddr_ip(address)?)
}

/// Split an http(s) URL authority into (host, port). Bracketed IPv6 literals
/// are accepted; credentials stay out of the returned host.
fn host_and_port(url: &str) -> Option<(String, u16)> {
    let (scheme, authority, _path) = url_parts(url)?;
    let hostport = authority.rsplit('@').next().unwrap_or(authority);
    let default = if scheme.eq_ignore_ascii_case("https") { 443 } else { 80 };
    if let Some(rest) = hostport.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        let tail = &rest[end + 1..];
        let port = tail
            .strip_prefix(':')
            .map(|p| p.parse::<u16>().ok())
            .unwrap_or(Some(default))?;
        return Some((host.to_ascii_lowercase(), port));
    }
    match hostport.rsplit_once(':') {
        Some((h, p)) if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) => {
            Some((h.to_ascii_lowercase(), p.parse::<u16>().ok()?))
        }
        _ => Some((hostport.to_ascii_lowercase(), default)),
    }
}

fn pin_entry(host: &str, port: u16, ip: std::net::IpAddr) -> String {
    match ip {
        std::net::IpAddr::V6(v6) => format!("{host}:{port}:[{v6}]"),
        std::net::IpAddr::V4(v4) => format!("{host}:{port}:{v4}"),
    }
}

/// M3.1: resolve a hostname once, validate EVERY address against the
/// request's network policy (and the metadata/link-local guard), then pin the
/// validated addresses in libcurl with CURLOPT_RESOLVE. libcurl therefore
/// never re-resolves the name during connect or redirects, closing the
/// DNS-rebinding window between policy check and socket(2). The OPENSOCKET
/// callback remains a second wire-level guard on the exact sockaddr.
unsafe fn pin_host_for_url(req: *mut FetchReq, url: &str) -> Result<(), &'static str> {
    let Some((host, port)) = host_and_port(url) else {
        return Ok(());
    };
    if host.parse::<std::net::IpAddr>().is_ok() {
        return Ok(());
    }
    use std::net::ToSocketAddrs;
    let Ok(addrs) = (host.as_str(), port).to_socket_addrs() else {
        return Err("fetch: could not resolve host");
    };
    let mut list: *mut curl::CurlSlist = ptr::null_mut();
    let mut count = 0usize;
    for sa in addrs {
        let ip = sa.ip();
        if let Some(rule) = policy_refuses_ip(req, ip) {
            (*req).refused = 1;
            (*req).policy_refused = Some(rule);
            if !list.is_null() {
                curl::curl_slist_free_all(list);
            }
            return Err("E_PERMISSION_DENIED: address refused by network policy");
        }
        if let Ok(entry) = CString::new(pin_entry(&host, port, ip)) {
            list = curl::curl_slist_append(list, entry.as_ptr());
            if list.is_null() {
                return Err("fetch: out of memory pinning host address");
            }
            count += 1;
        }
    }
    if count == 0 {
        if !list.is_null() {
            curl::curl_slist_free_all(list);
        }
        return Err("fetch: host did not resolve to a usable address");
    }
    // libcurl keeps the CURLOPT_RESOLVE pointer and reads the list at
    // pretransfer (Curl_loadhostpairs) — it does NOT copy it, so the slist
    // must stay alive until the request is freed. A redirect hop replaces
    // the previous pin: install the new list, then free the old one.
    let prev_list = (*req).resolve_list;
    (*req).resolve_list = list;
    curl::curl_easy_setopt((*req).easy, curl::CURLOPT_RESOLVE, list);
    if !prev_list.is_null() {
        curl::curl_slist_free_all(prev_list);
    }
    Ok(())
}

/// CURLOPT_OPENSOCKETFUNCTION — replaces socket(2) for every connection
/// libcurl makes (libcurl sets the fd non-blocking itself). Refusing an
/// address: returning CURL_SOCKET_BAD aborts the connection with
/// CURLE_COULDNT_CONNECT, the documented IP-block-listing mechanism.
unsafe extern "C" fn opensocket_cb(
    clientp: *mut c_void,
    _purpose: c_int,
    address: *mut curl::CurlSockaddr,
) -> c_int {
    if address.is_null() {
        return curl::CURL_SOCKET_BAD;
    }
    let req = clientp as *mut FetchReq;
    let live = !req.is_null() && (*req).magic == REQ_MAGIC;
    /* H-02(b): policy first (net.deny IPs + SSRF), then the built-in
     * metadata guard. Both abort the transfer; the flag lets the DONE path
     * word the rejection truthfully. */
    if live {
        if let Some(rule) = policy_refuses_address(req, address) {
            (*req).refused = 1;
            (*req).policy_refused = Some(rule);
            return curl::CURL_SOCKET_BAD;
        }
    }
    if sockaddr_is_linklocal(address) {
        if live {
            (*req).refused = 1;
        }
        return curl::CURL_SOCKET_BAD;
    }
    libc::socket((*address).family, (*address).socktype, (*address).protocol)
}

/// P1-2 (AUDIT-2026-10-31): an aborted transfer rejects with name
/// "AbortError" — callers branch on `err.name`, and a generic Error made a
/// cancel indistinguishable from a transport failure.
fn new_abort_error(ctx: *mut JSContext) -> JSValue {
    unsafe {
        let err = new_fetch_error(ctx, "AbortError: the operation was aborted");
        let name = CString::new("AbortError").unwrap_or_default();
        qjs::sofuu_js_set_property_str(
            ctx,
            err,
            c"name".as_ptr(),
            qjs::sofuu_js_new_string(ctx, name.as_ptr()),
        );
        err
    }
}

fn new_fetch_error(ctx: *mut JSContext, msg: &str) -> JSValue {
    unsafe {
        let err = qjs::JS_NewError(ctx);
        let mc = CString::new(msg).unwrap_or_default();
        qjs::sofuu_js_set_property_str(
            ctx,
            err,
            c"message".as_ptr(),
            qjs::sofuu_js_new_string(ctx, mc.as_ptr()),
        );
        err
    }
}

/// CURLOPT_HTTPGET = CURLOPTTYPE_LONG(0) + 80 (SDK curl.h). Setting it
/// resets the method to GET and clears POST data — used by the redirect
/// method-conversion rules.
const CURLOPT_HTTPGET: c_int = 80;

const PQC_TLS_UNAVAILABLE: &str = "E_PQC_TLS_UNAVAILABLE: libcurl could not enforce X25519MLKEM768";

unsafe fn set_pqc_tls(easy: *mut curl::Curl) -> Result<(), &'static str> {
    if !sofuu_ffi::curl::tls_posture().x25519mlkem768
        || curl::curl_easy_setopt(easy, curl::CURLOPT_SSL_EC_CURVES, c"X25519MLKEM768".as_ptr()) != 0
        || curl::curl_easy_setopt(easy, curl::CURLOPT_SSLVERSION, curl::CURL_SSLVERSION_TLSV1_3) != 0
        || curl::curl_easy_setopt(easy, curl::CURLOPT_SSL_SESSIONID_CACHE, 0 as c_long) != 0
        || curl::curl_easy_setopt(easy, curl::CURLOPT_FRESH_CONNECT, 1 as c_long) != 0
        || curl::curl_easy_setopt(easy, curl::CURLOPT_FORBID_REUSE, 1 as c_long) != 0
    {
        return Err(PQC_TLS_UNAVAILABLE);
    }
    Ok(())
}

/// Re-issue the transfer at the next redirect hop. On Err(reason) the
/// caller rejects the fetch promise with that message.
unsafe fn redirect_reissue(
    req: *mut FetchReq,
    status: c_long,
    cur_url: &str,
    next_url: &str,
) -> Result<(), &'static str> {
    let easy = (*req).easy;
    if !scheme_ok(next_url) {
        return Err("fetch blocked: redirect target must be http(s)");
    }
    if let Some(reason) = ssrf_url_reject(next_url, policy_loopback_ok((*req).ctx)) {
        return Err(reason);
    }
    if (*req).require_pqc_tls {
        if !url_parts(next_url).is_some_and(|(scheme, _, _)| scheme.eq_ignore_ascii_case("https")) {
            return Err("E_PQC_TLS_UNAVAILABLE: strict HTTPS fetch refused an HTTP redirect");
        }
        set_pqc_tls(easy)?;
    }
    /* H-02(b): the policy's host rules bind every hop, not just the URL the
     * caller asked for — otherwise `net.deny: ["*.evil.example"]` is one 302
     * away from being bypassed. (The resolved-address half of the same policy
     * runs in opensocket_cb for this hop too.) */
    let hop_host = match url_parts(next_url) {
        Some((_scheme, authority, _path)) => crate::rt::policy::norm_host(authority),
        None => crate::rt::policy::norm_host(next_url),
    };
    if crate::rt::policy::gate_net_host((*req).ctx, &hop_host).is_err() {
        return Err("E_PERMISSION_DENIED: redirect target refused by network policy");
    }
    /* Method conversion (fetch spec): 303 → GET unless HEAD; 301/302 → GET
     * when the original was POST. 307/308 keep the method and body. */
    let m = (*req)
        .method
        .as_deref()
        .unwrap_or("GET")
        .to_ascii_uppercase();
    let to_get = match status {
        303 => m != "HEAD",
        301 | 302 => m == "POST",
        _ => false,
    };
    if to_get {
        (*req).method = None;
        curl::curl_easy_setopt(easy, curl::CURLOPT_CUSTOMREQUEST, ptr::null::<c_char>());
        curl::curl_easy_setopt(easy, CURLOPT_HTTPGET, 1 as c_long);
    }
    /* net-5: never forward Authorization/Cookie to a different origin. The
     * slist is opaque in the FFI, so rebuild it from the parsed headers —
     * and set HTTPHEADER unconditionally (even a NULL pointer must replace
     * the stale one, which points at a list that was just freed). */
    if origin_of(cur_url) != origin_of(next_url) {
        if !(*req).req_headers.is_null() {
            curl::curl_slist_free_all((*req).req_headers);
            (*req).req_headers = ptr::null_mut();
        }
        for (k, v) in &(*req).headers_vec {
            if k.eq_ignore_ascii_case("authorization")
                || k.eq_ignore_ascii_case("proxy-authorization")
                || k.eq_ignore_ascii_case("cookie")
            {
                continue;
            }
            let Ok(hc) = CString::new(format!("{}: {}", k, v)) else {
                continue;
            };
            /* P3 (AUDIT-2026-09-07): append returns NULL on OOM and the old
             * code assigned it straight over the live list — the rebuilt
             * header set was lost (and the partial list leaked), so the
             * redirect hop went out headerless. Free the partial list and
             * abort the hop instead. */
            let prev = (*req).req_headers;
            (*req).req_headers = curl::curl_slist_append((*req).req_headers, hc.as_ptr());
            if (*req).req_headers.is_null() {
                if !prev.is_null() {
                    curl::curl_slist_free_all(prev);
                }
                return Err("fetch: out of memory building redirect headers");
            }
        }
        curl::curl_easy_setopt(easy, curl::CURLOPT_HTTPHEADER, (*req).req_headers);
    }
    /* Fresh per-hop state: the new response must not inherit this hop's
     * accumulated headers/body (nor a cap hit — the cap aborts the
     * transfer, so this only guards a future reissue path). */
    (*req).body.clear();
    (*req).headers_raw.clear();
    (*req).resp_cap = 0;
    (*req).cap_hit = 0;
    (*req).hops += 1;

    let next_c = match CString::new(next_url) {
        Ok(c) => c,
        Err(_) => return Err("fetch: invalid redirect Location"),
    };
    pin_host_for_url(req, next_url)?;
    curl::curl_multi_remove_handle(curl_multi(), easy);
    curl::curl_easy_setopt(easy, curl::CURLOPT_URL, next_c.as_ptr());
    /* net-12: an unchecked add failure left the transfer outside the multi
     * with nothing driving it — the promise pends forever and the FetchReq
     * leaks. On Err the caller rejects the promise and tears the request
     * down (slist + Box + easy, check_multi_info_global). */
    if curl::curl_multi_add_handle(curl_multi(), easy) != curl::CURLM_OK {
        return Err("fetch: failed to re-issue redirect transfer");
    }
    /* Re-adding does not restart socket activity by itself — kick the multi
     * so libcurl re-arms its timer/socket set (same reason the initial add
     * in js_sofuu_fetch kicks). Runs from a uv callback, never inside a
     * libcurl callback, so no CURLM_RECURSIVE_API_CALL. */
    let mut running: c_int = 0;
    curl::curl_multi_socket_action(curl_multi(), curl::CURL_SOCKET_TIMEOUT, 0, &mut running);
    Ok(())
}

// ── JS: fetch(url, options?) → Promise<Response> ─────────────────────

unsafe extern "C" fn js_sofuu_fetch(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::JS_ThrowTypeError(ctx, c"fetch requires a URL".as_ptr());
    }
    // First transfer in this process: build the multi handle + timer now.
    ensure_multi();

    /* P2-33 (AUDIT-2026-09-01): a streamed Response whose JS object was
     * GC'd mid-transfer parks itself in ORPHAN_RESP at DONE, with the
     * design comment promising "reclaiming at the NEXT fetch is the only
     * safe free point" — but this entry never called the reclaim, so a
     * process that orphans exactly one response leaked its body/headers
     * forever. Safe here: between fetches no curl callback can run and
     * every reader microtask of the previous fetch has already drained. */
    reclaim_orphan_resp();

    let url_ptr = qjs::sofuu_js_to_cstring(ctx, *argv);
    if url_ptr.is_null() {
        return qjs::sofuu_js_exception();
    }
    // SSRF guard: block cloud metadata IP outright (169.254.169.254 is
    // never a legitimate fetch target; localhost stays allowed for local
    // dev/servers/tests). Full private-IP blocking would break
    // fetch('http://127.0.0.1:…') local servers, so only the metadata
    // endpoint is denied here — the wire-level opensocket guard plus the
    // manual per-hop redirect re-issue below handle the rest (net-4).
    let url_str = CStr::from_ptr(url_ptr).to_string_lossy();
    let require_pqc_tls = crate::rt::policy::env_truthy("SOFUU_REQUIRE_PQC_TLS");
    {
        if let Some(reason) = ssrf_url_reject(&url_str, policy_loopback_ok(ctx)) {
            qjs::sofuu_js_free_cstring(ctx, url_ptr);
            /* JR-090: report the guard's own reason, not one fixed string
             * that called every refused target a metadata IP. */
            let reason_c = match std::ffi::CString::new(reason) {
                Ok(c) => c,
                Err(_) => std::ffi::CString::new("fetch blocked: internal network address refused")
                    .unwrap_or_default(),
            };
            return qjs::JS_ThrowTypeError(ctx, reason_c.as_ptr());
        }
        if !scheme_ok(&url_str) {
            qjs::sofuu_js_free_cstring(ctx, url_ptr);
            return qjs::JS_ThrowTypeError(ctx, c"fetch blocked: http(s) only".as_ptr());
        }
        if require_pqc_tls
            && !url_parts(&url_str).is_some_and(|(scheme, _, _)| scheme.eq_ignore_ascii_case("https"))
        {
            qjs::sofuu_js_free_cstring(ctx, url_ptr);
            return qjs::JS_ThrowTypeError(ctx, c"E_PQC_TLS_UNAVAILABLE: strict fetch requires HTTPS".as_ptr());
        }
        if let Some(code) = crate::rt::fault_inject::take("fetch") {
            qjs::sofuu_js_free_cstring(ctx, url_ptr);
            let msg = CString::new(format!("{code}: injected fault at fetch")).unwrap_or_default();
            return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), msg.as_ptr());
        }
        /* H-02(b) (AUDIT-2026-10-29): the policy's network rules used to be
         * advisory here — sofuu.policy.explain({'op':'net.fetch'}) answered
         * "deny" for a host while fetch() dialled it anyway. Ask the SAME
         * evaluator every other surface asks, on the host this URL will
         * actually reach, before curl is handed the URL at all. The
         * resolved-address half runs in opensocket_cb below, which covers DNS
         * answers and redirect hops. */
        let host_of_url = match url_parts(&url_str) {
            Some((_scheme, authority, _path)) => crate::rt::policy::norm_host(authority),
            None => crate::rt::policy::norm_host(&url_str),
        };
        if let Err(denied) = crate::rt::policy::gate_net_host(ctx, &host_of_url) {
            qjs::sofuu_js_free_cstring(ctx, url_ptr);
            /* typed refusal: .code / .rule survive to the JS caller */
            return crate::rt::policy::throw_denied(ctx, &denied);
        }
    }
    /* curl only delivers response headers to CURLOPT_HEADERFUNCTION when
     * CURLOPT_HEADER is set (curl >= 7.85 splits HTTP/2 pseudo-headers). */
    /* CURLOPT_HTTP_VERSION = 2 → CURL_HTTP_VERSION_1_1 (curl.h). */
    const CURLOPT_HTTP_VERSION: c_int = 84;
    const CURL_HTTP_VERSION_1_1: c_long = 2;
    const CURLOPT_ACCEPT_ENCODING: c_int = 10102;
    /* CURLOPTTYPE_OBJECTPOINT(10000) + 18 (SDK curl.h). */
    const CURLOPT_USERAGENT: c_int = 10018;

    /* Resolved once: every hop of this fetch is judged against the policy
     * that was in force when the caller asked (see FetchReq.policy_*). */
    let net_policy = crate::rt::policy::net_policy(ctx);
    let mut req = Box::new(FetchReq {
        require_pqc_tls,
        magic: REQ_MAGIC,
        ctx,
        promise: ptr::null_mut(),
        body: Vec::new(),
        headers_raw: Vec::new(),
        resp: ptr::null_mut(),
        resp_cap: 0,
        easy: curl::curl_easy_init(),
        req_headers: ptr::null_mut(),
        resolve_list: ptr::null_mut(),
        hops: 0,
        refused: 0,
        policy_ssrf: net_policy.ssrf as c_int,
        policy_deny_ips: net_policy.deny_ips,
        policy_refused: None,
        headers_vec: Vec::new(),
        method: None,
        max_body: 0,
        cap_hit: 0,
        signal: qjs::sofuu_js_undefined(),
        aborted: 0,
    });
    if req.easy.is_null() {
        // curl_easy_init OOM — fail loudly instead of NULL-deref below.
        return qjs::JS_ThrowTypeError(ctx, c"fetch: out of memory (curl init failed)".as_ptr());
    }
    if let Err(reason) = pin_host_for_url(&mut *req, &CStr::from_ptr(url_ptr).to_string_lossy()) {
        curl::curl_easy_cleanup(req.easy);
        qjs::sofuu_js_free_cstring(ctx, url_ptr);
        let reason_c = CString::new(reason).unwrap_or_default();
        return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), reason_c.as_ptr());
    }

    if require_pqc_tls {
        if let Err(reason) = set_pqc_tls(req.easy) {
            let reason = CString::new(reason).unwrap_or_default();
            curl::curl_easy_cleanup(req.easy);
            qjs::sofuu_js_free_cstring(ctx, url_ptr);
            return qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), reason.as_ptr());
        }
    }

    curl::curl_easy_setopt(req.easy, curl::CURLOPT_URL, url_ptr);
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_WRITEFUNCTION, write_body_cb as *const c_void);
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_WRITEDATA, &mut *req as *mut FetchReq as *mut c_void);
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_HEADERFUNCTION, write_header_cb as *const c_void);
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_HEADERDATA, &mut *req as *mut FetchReq as *mut c_void);
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_PRIVATE, &mut *req as *mut FetchReq as *mut c_void);
    /* net-4: redirects are re-issued manually by check_multi_info_global
     * (per-hop scheme/SSRF guards, credential stripping on origin change,
     * promise resolves only on the final response) — FOLLOWLOCATION must
     * stay OFF and libcurl's own redirect knobs are not set. */
    /* P3 (AUDIT-2026-09-07): the old CURLOPT_TIMEOUT_MS=120s default was a
     * TOTAL-TRANSFER cap — it killed legitimate long streams (SSE, big
     * downloads) mid-flight even while actively transferring. Stall
     * detection instead: 30s to connect, then abort only if the transfer
     * crawls below 1 byte/s for 60s. An explicit timeoutMs option still
     * installs a total cap (js-8, below). */
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_CONNECTTIMEOUT_MS as c_int, 30_000 as c_long);
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_LOW_SPEED_LIMIT as c_int, 1 as c_long);
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_LOW_SPEED_TIME as c_int, 60 as c_long);
    /* NOSIGNAL: never let libcurl raise SIGPIPE/SIGALRM out of DNS
     * timeouts — the process drives curl from multiple threads. */
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_NOSIGNAL as c_int, 1 as c_long);
    /* net-4 (wire level): every connection — initial or redirect hop — goes
     * through opensocket_cb, which refuses link-local/metadata targets
     * (169.254/16, fe80::/10, IPv4-mapped) on the RESOLVED sockaddr, so
     * alternate IPv4 encodings and DNS names are covered too. */
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_OPENSOCKETFUNCTION, opensocket_cb as *const c_void);
    curl::curl_easy_setopt(req.easy, curl::CURLOPT_OPENSOCKETDATA, &mut *req as *mut FetchReq as *mut c_void);
    /* NOTE: CURLOPT_HEADER stays OFF — with it on, curl ALSO feeds response
     * headers to the body callback and text()/json() get "HTTP/1.1 200 OK"
     * prepended. The header callback captures real headers separately. */
    curl::curl_easy_setopt(req.easy, CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_1_1); /* avoid HTTP/2 pseudo-header splitting */
    /* P1-4 (AUDIT-2026-10-31): "" is what ENABLES every encoding libcurl was
     * built with (gzip/deflate/zstd/br) and transparently decodes the response
     * — the old NULL sent no Accept-Encoding at all and text() handed callers
     * raw gzip bytes. A caller's own Accept-Encoding header still wins (curl
     * then stops decoding, per its own contract). */
    curl::curl_easy_setopt(req.easy, CURLOPT_ACCEPT_ENCODING, c"".as_ptr());
    /* P1-4: a default User-Agent. libcurl sends none, so hosts that require
     * one (the GitHub API answers 403) saw an anonymous client. A caller's
     * own User-Agent header replaces this value (CURLOPT_HTTPHEADER wins). */
    let default_ua = CString::new(format!("sofuu/{}", env!("CARGO_PKG_VERSION"))).unwrap_or_default();
    curl::curl_easy_setopt(req.easy, CURLOPT_USERAGENT, default_ua.as_ptr());

    qjs::sofuu_js_free_cstring(ctx, url_ptr);

    /* Parse options: { method, headers, body, signal } */
    let mut pre_aborted = false;
    if argc > 1 && qjs::is_object(*argv.add(1)) {
        /* method — net-6: must be a valid RFC 7230 token; a CR/LF (or any
         * other non-token byte) would inject a header into the request
         * line via CURLOPT_CUSTOMREQUEST. Only `easy` exists at this
         * point, so the error path is just its cleanup. */
        let method_val = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"method".as_ptr());
        if !qjs::is_undefined(method_val) {
            let method = qjs::sofuu_js_to_cstring(ctx, method_val);
            if !method.is_null() {
                let mb = CStr::from_ptr(method).to_bytes();
                let is_token = !mb.is_empty()
                    && mb.iter().all(|&c| {
                        matches!(c,
                            b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.'
                            | b'^' | b'_' | b'`' | b'|' | b'~'
                            | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z')
                    });
                if !is_token {
                    qjs::sofuu_js_free_cstring(ctx, method);
                    qjs::sofuu_js_free_value(ctx, method_val);
                    curl::curl_easy_cleanup(req.easy);
                    return qjs::JS_ThrowTypeError(ctx, c"fetch: invalid HTTP method".as_ptr());
                }
                (*req).method = Some(String::from_utf8_lossy(mb).into_owned());
                curl::curl_easy_setopt(req.easy, curl::CURLOPT_CUSTOMREQUEST, method);
                qjs::sofuu_js_free_cstring(ctx, method);
            }
        }
        qjs::sofuu_js_free_value(ctx, method_val);

        /* js-8 (AUDIT-2026-09-07): per-request deadline. The JS layer races
         * a timeout promise against the fetch, but the LOSING transfer used
         * to keep running; handing curl the caller's deadline via
         * CURLOPT_TIMEOUT_MS kills the transfer when the race rejects.
         * Clamped to 1..600000 ms; the same easy handle is re-armed across
         * redirect hops (redirect_reissue), so the deadline carries over.
         * Without the option only the stall detector above applies (P3:
         * no more blanket 120s total-transfer cap). */
        let timeout_val = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"timeoutMs".as_ptr());
        let mut explicit_timeout = false;
        if qjs::is_number(timeout_val) {
            let mut tms: f64 = 0.0;
            qjs::JS_ToFloat64(ctx, &mut tms, timeout_val);
            if tms > 0.0 && tms <= 600_000.0 {
                curl::curl_easy_setopt(req.easy, curl::CURLOPT_TIMEOUT_MS as c_int, tms as c_long);
                explicit_timeout = true;
            }
        }
        qjs::sofuu_js_free_value(ctx, timeout_val);

        /* M2.7: clamp curl connect / TTFB-idle / total timeouts to the
         * active QuickJS deadline so an armed plugin/run budget cancels the
         * in-flight transfer. A small grace lets the JS timer/AbortSignal or
         * QuickJS deadline settle with its typed E_TIMEOUT/AbortError first
         * (the signal poll aborts curl within ~10 ms) instead of surfacing
         * libcurl's generic "Timeout was reached". */
        if let Some(rem) = crate::rt::deadline::remaining_ms_for_ctx(ctx) {
            let grace = 250u64;
            let budget = rem.saturating_add(grace);
            let connect_ms = budget.clamp(1, 30_000) as c_long;
            let idle_s = (budget / 1000).clamp(1, 61) as c_long;
            curl::curl_easy_setopt(req.easy, curl::CURLOPT_CONNECTTIMEOUT_MS as c_int, connect_ms);
            curl::curl_easy_setopt(req.easy, curl::CURLOPT_LOW_SPEED_TIME as c_int, idle_s);
            if !explicit_timeout {
                curl::curl_easy_setopt(req.easy, curl::CURLOPT_TIMEOUT_MS as c_int, budget.max(1) as c_long);
            }
        }

        /* js-9: per-request body cap (0/absent = the BODY_CAP default). */
        let maxbody_val = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"maxBodyBytes".as_ptr());
        if qjs::is_number(maxbody_val) {
            let mut mb: f64 = 0.0;
            qjs::JS_ToFloat64(ctx, &mut mb, maxbody_val);
            if mb > 0.0 {
                (*req).max_body = if (mb as usize) > BODY_CAP { BODY_CAP } else { mb as usize };
            }
        }
        qjs::sofuu_js_free_value(ctx, maxbody_val);

        /* headers */
        let mut slist_failed = false;
        let headers_val = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"headers".as_ptr());
        if qjs::is_object(headers_val) {
            let mut ptab: *mut qjs::JSPropertyEnum = ptr::null_mut();
            let mut plen: u32 = 0;
            if qjs::JS_GetOwnPropertyNames(
                ctx,
                &mut ptab,
                &mut plen,
                headers_val,
                qjs::JS_GPN_STRING_MASK | qjs::JS_GPN_ENUM_ONLY,
            ) == 0
            {
                for i in 0..plen {
                    let key = qjs::JS_AtomToCString(ctx, (*ptab.add(i as usize)).atom);
                    let val = qjs::sofuu_js_get_property(ctx, headers_val, (*ptab.add(i as usize)).atom);
                    let vs = qjs::sofuu_js_to_cstring(ctx, val);
                    if !key.is_null() && !vs.is_null() {
                        /* A CR/LF inside the name or value would inject
                         * extra headers via the curl slist — skip the header
                         * entirely rather than emit a hostile one (same rule
                         * as the AI path's API-key guard). */
                        let k = CStr::from_ptr(key).to_string_lossy();
                        let v = CStr::from_ptr(vs).to_string_lossy();
                        if k.contains(['\r', '\n']) || v.contains(['\r', '\n']) {
                            qjs::sofuu_js_free_cstring(ctx, key);
                            qjs::sofuu_js_free_cstring(ctx, vs);
                            qjs::sofuu_js_free_value(ctx, val);
                            qjs::JS_FreeAtom(ctx, (*ptab.add(i as usize)).atom);
                            continue;
                        }
                        let hbuf = format!("{}: {}", k, v);
                        let hc = CString::new(hbuf).unwrap_or_default();
                        /* P3 (AUDIT-2026-09-07): append returns NULL on OOM;
                         * the old code carried an empty if and kept going —
                         * every header (auth, content-type) silently dropped
                         * and the partial list leaked. Save the head, free
                         * the partial list, fail the fetch cleanly. */
                        let prev = req.req_headers;
                        req.req_headers = curl::curl_slist_append(req.req_headers, hc.as_ptr());
                        if req.req_headers.is_null() {
                            if !prev.is_null() {
                                curl::curl_slist_free_all(prev);
                            }
                            slist_failed = true;
                            qjs::sofuu_js_free_cstring(ctx, key);
                            qjs::sofuu_js_free_cstring(ctx, vs);
                            qjs::sofuu_js_free_value(ctx, val);
                            qjs::JS_FreeAtom(ctx, (*ptab.add(i as usize)).atom);
                            break;
                        }
                        /* Keep the parsed pair for per-hop slist rebuilds
                         * (net-5 credential stripping on origin change). */
                        req.headers_vec.push((k.into_owned(), v.into_owned()));
                    }
                    if !key.is_null() {
                        qjs::sofuu_js_free_cstring(ctx, key);
                    }
                    if !vs.is_null() {
                        qjs::sofuu_js_free_cstring(ctx, vs);
                    }
                    qjs::sofuu_js_free_value(ctx, val);
                    qjs::JS_FreeAtom(ctx, (*ptab.add(i as usize)).atom);
                }
                qjs::js_free(ctx, ptab as *mut c_void);
            }
        }
        qjs::sofuu_js_free_value(ctx, headers_val);
        if slist_failed {
            /* P3 (AUDIT-2026-09-07): the header build failed — raise a clean
             * JS error instead of issuing a headerless request. Mirrors the
             * promise-alloc teardown below: the partial slist was freed in
             * the loop, so only the easy handle is live here. `req` is
             * still an owned Box at this point, so its Vec fields drop. */
            curl::curl_easy_cleanup(req.easy);
            return qjs::JS_ThrowInternalError(
                ctx,
                c"fetch: out of memory building request headers".as_ptr(),
            );
        }
        if !req.req_headers.is_null() {
            curl::curl_easy_setopt(req.easy, curl::CURLOPT_HTTPHEADER, req.req_headers);
        }

        /* body */
        let body_val = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"body".as_ptr());
        if !qjs::is_undefined(body_val) && !qjs::is_null(body_val) {
            let body = qjs::sofuu_js_to_cstring(ctx, body_val);
            if !body.is_null() {
                curl::curl_easy_setopt(req.easy, curl::CURLOPT_COPYPOSTFIELDS, body);
                qjs::sofuu_js_free_cstring(ctx, body);
            }
        }
        qjs::sofuu_js_free_value(ctx, body_val);

        /* P1-2 (AUDIT-2026-10-31): the caller's AbortSignal. Held for the
         * life of the transfer and polled by abort_poll_cb; an already-aborted
         * signal rejects below without ever starting a connection. */
        let signal_val = qjs::sofuu_js_get_property_str(ctx, *argv.add(1), c"signal".as_ptr());
        if qjs::sofuu_js_is_object(signal_val) != 0 {
            (*req).signal = qjs::sofuu_js_dup_value(ctx, signal_val);
            let ab = qjs::sofuu_js_get_property_str(ctx, signal_val, c"aborted".as_ptr());
            pre_aborted = qjs::JS_ToBool(ctx, ab) != 0;
            qjs::sofuu_js_free_value(ctx, ab);
        }
        qjs::sofuu_js_free_value(ctx, signal_val);
    }

    let mut out: *mut PromiseHandle = ptr::null_mut();
    let promise = sofuu_promise_new(ctx, &mut out);
    if qjs::is_exception(promise) || out.is_null() {
        // Promise alloc failed (OOM) — tear down instead of adding a
        // handle with a NULL promise (which would leak the Response).
        if !req.req_headers.is_null() {
            curl::curl_slist_free_all(req.req_headers);
        }
        if !req.resolve_list.is_null() {
            curl::curl_slist_free_all(req.resolve_list);
        }
        curl::curl_easy_cleanup(req.easy);
        let signal = req.signal;
        req.signal = qjs::sofuu_js_undefined();
        if !qjs::is_undefined(signal) {
            qjs::sofuu_js_free_value(ctx, signal);
        }
        return promise;
    }
    req.promise = out;

    if pre_aborted {
        /* P1-2: the signal was already aborted when fetch() was called. The
         * platform rejects instead of resolving with a response the caller
         * already cancelled — nothing is dialled. */
        if !req.req_headers.is_null() {
            curl::curl_slist_free_all(req.req_headers);
        }
        if !req.resolve_list.is_null() {
            curl::curl_slist_free_all(req.resolve_list);
        }
        curl::curl_easy_cleanup(req.easy);
        let signal = req.signal;
        req.signal = qjs::sofuu_js_undefined();
        drop(req);
        if !qjs::is_undefined(signal) {
            qjs::sofuu_js_free_value(ctx, signal);
        }
        sofuu_promise_reject(out, new_abort_error(ctx));
        sofuu_flush_jobs(ctx);
        return promise;
    }

    let req_ptr = Box::into_raw(req);
    /* net-12: if the add fails the transfer is never driven — reject the
     * promise and tear the FetchReq down instead of leaking it. The easy
     * handle was never added, so remove/cleanup is all that's needed. The
     * (rejected) promise still goes back to the caller. */
    if curl::curl_multi_add_handle(curl_multi(), (*req_ptr).easy) != curl::CURLM_OK {
        let handle = (*req_ptr).promise;
        if !(*req_ptr).req_headers.is_null() {
            curl::curl_slist_free_all((*req_ptr).req_headers);
        }
        if !(*req_ptr).resolve_list.is_null() {
            curl::curl_slist_free_all((*req_ptr).resolve_list);
        }
        curl::curl_easy_cleanup((*req_ptr).easy);
        let signal = (*req_ptr).signal;
        (*req_ptr).signal = qjs::sofuu_js_undefined();
        drop(Box::from_raw(req_ptr));
        if !qjs::is_undefined(signal) {
            qjs::sofuu_js_free_value(ctx, signal);
        }
        sofuu_promise_reject_str(handle, c"fetch: failed to start transfer".as_ptr());
        sofuu_flush_jobs(ctx);
        return promise;
    }

    register_req(req_ptr);

    let mut running_handles: c_int = 0;
    curl::curl_multi_socket_action(curl_multi(), curl::CURL_SOCKET_TIMEOUT, 0, &mut running_handles);

    promise
}

/// Create this process's curl multi handle and its libuv timer, once.
///
/// Only a transfer needs them, and `fetch` is the only entry point that starts
/// one — so this runs there. Engine boot used to pay for it (plus
/// `curl_global_init`, which loads the TLS trust store) even when a script
/// never touched the network.
unsafe fn ensure_multi() {
    if GLOBAL_INIT_DONE.with(|g| g.get()) != 0 {
        return;
    }
    sofuu_ffi::curl::ensure_global_init();
    // Bind the timeout timer lazily to whichever loop starts the first
    // transfer; `start_timeout` resolves it per active loop on every call.
    let _ = timeout_timer_for(sofuu_loop_get());

    let multi = curl::curl_multi_init();
    CURL_HANDLE.with(|c| c.set(multi));
    curl::curl_multi_setopt(multi, CURLMOPT_SOCKETFUNCTION, handle_socket as *const c_void);
    curl::curl_multi_setopt(multi, CURLMOPT_TIMERFUNCTION, start_timeout as *const c_void);
    GLOBAL_INIT_DONE.with(|g| g.set(1));
}

// ── P1-2 (AUDIT-2026-10-31): AbortSignal ────────────────────────────
//
// fetch(url, {signal}) used to ignore `signal` completely: abort() during a
// body read left the reader waiting (the process never exited), and abort()
// before the headers let the fetch resolve with 200. The signal is now polled
// — never observed through a JS callback — because the poller runs on its own
// uv_timer, outside every curl callback, which is the only place where
// removing a handle from the multi is legal. 10 ms is finer than a curl
// socket event and costs nothing while no signal is in flight (the timer is
// started on the first signalled fetch and stopped with the last one).

thread_local! {
    /// Live transfers, so the poller can validate the pointer it holds before
    /// dereferencing it (same contract as RESPONSES for responses).
    static LIVE_REQS: RefCell<Vec<*mut FetchReq>> = const { RefCell::new(Vec::new()) };
    /// Per-loop abort poller timers `(loop, timer, running)`.
    static ABORT_TIMERS: RefCell<Vec<(usize, *mut UvTimer, bool)>> = const { RefCell::new(Vec::new()) };
}

unsafe fn abort_timer_entry(lp: *mut uv::UvLoop) -> Option<*mut UvTimer> {
    if lp.is_null() {
        return None;
    }
    let key = lp as usize;
    ABORT_TIMERS.with(|cell| {
        let mut map = cell.borrow_mut();
        if let Some(entry) = map.iter_mut().find(|e| e.0 == key) {
            return Some(entry.1);
        }
        let timer = libc::malloc(uv::sofuu_uv_timer_size()) as *mut UvTimer;
        if timer.is_null() {
            return None;
        }
        uv::uv_timer_init(lp, timer);
        map.push((key, timer, false));
        Some(timer)
    })
}

unsafe fn abort_timer_start() {
    let lp = sofuu_loop_get();
    let Some(timer) = abort_timer_entry(lp) else {
        return;
    };
    let key = lp as usize;
    let already = ABORT_TIMERS.with(|cell| {
        let mut map = cell.borrow_mut();
        match map.iter_mut().find(|e| e.0 == key) {
            Some(entry) if entry.2 => true,
            Some(entry) => {
                entry.2 = true;
                false
            }
            None => false,
        }
    });
    if already {
        return;
    }
    uv::uv_timer_start(timer, Some(abort_poll_cb), 10, 10);
}

unsafe fn abort_timer_stop() {
    let key = sofuu_loop_get() as usize;
    let timer = ABORT_TIMERS.with(|cell| {
        let mut map = cell.borrow_mut();
        match map.iter_mut().find(|e| e.0 == key) {
            Some(entry) if entry.2 => {
                entry.2 = false;
                Some(entry.1)
            }
            _ => None,
        }
    });
    if let Some(timer) = timer {
        if !timer.is_null() {
            uv::uv_timer_stop(timer);
        }
    }
}

unsafe fn abort_timer_close_for_loop(lp: *mut uv::UvLoop) {
    let key = lp as usize;
    let timers: Vec<*mut UvTimer> = ABORT_TIMERS.with(|cell| {
        let mut map = cell.borrow_mut();
        let mut out = Vec::new();
        let mut i = 0;
        while i < map.len() {
            if map[i].0 == key {
                out.push(map.remove(i).1);
            } else {
                i += 1;
            }
        }
        out
    });
    for timer in timers {
        if !timer.is_null() && uv::uv_is_closing(timer as *mut UvHandle) == 0 {
            uv::uv_close(timer as *mut UvHandle, Some(free_curl_handle_cb));
        }
    }
}

/// Track a started transfer. Arms the poller when the request carries a signal.
unsafe fn register_req(req: *mut FetchReq) {
    LIVE_REQS.with(|l| l.borrow_mut().push(req));
    if !qjs::is_undefined((*req).signal) {
        abort_timer_start();
    }
}

/// Untrack a finished transfer; disarms the poller with the last signal.
unsafe fn unregister_req(req: *mut FetchReq) {
    LIVE_REQS.with(|l| {
        let mut l = l.borrow_mut();
        if let Some(i) = l.iter().position(|x| *x == req) {
            l.swap_remove(i);
        }
    });
    let any_signal = LIVE_REQS.with(|l| {
        l.borrow()
            .iter()
            .any(|&r| !qjs::is_undefined((*r).signal))
    });
    if !any_signal {
        abort_timer_stop();
    }
}

unsafe extern "C" fn abort_poll_cb(_t: *mut UvTimer) {
    poll_aborts();
}

/// Observe every live signal; abort the transfers whose signal fired.
unsafe fn poll_aborts() {
    let live = LIVE_REQS.with(|l| l.borrow().clone());
    for req in live {
        if req.is_null() || (*req).aborted != 0 || qjs::is_undefined((*req).signal) {
            continue;
        }
        let ctx = (*req).ctx;
        let ab = qjs::sofuu_js_get_property_str(ctx, (*req).signal, c"aborted".as_ptr());
        let fired = qjs::JS_ToBool(ctx, ab) != 0;
        qjs::sofuu_js_free_value(ctx, ab);
        if fired {
            abort_req(req);
        }
    }
}

/// Abort one transfer: reject whatever the caller is still awaiting, stop the
/// transfer, and release every handle it owned (so the loop can exit).
unsafe fn abort_req(req: *mut FetchReq) {
    let ctx = (*req).ctx;
    (*req).aborted = 1;
    if !(*req).resp.is_null() {
        /* Headers already delivered: the fetch promise resolved and the body
         * is streaming. End the stream errored so body readers, text(),
         * json() and arrayBuffer() all reject instead of hanging. */
        let resp = (*req).resp;
        (*resp).done = 1;
        (*resp).errored = 1;
        (*resp).aborted = 1;
        (*resp).err_msg = Some("AbortError: the operation was aborted".to_string());
        if (*resp).finalized != 0 {
            reclaim_orphan_resp();
            park_orphan_resp(resp);
            (*req).resp = ptr::null_mut();
        }
        fetch_stream_pump();
    } else {
        let err = new_abort_error(ctx);
        sofuu_promise_reject((*req).promise, err);
    }

    /* Same teardown as the DONE tail: free the slist + req, drop the easy
     * handle out of the multi (which closes its uv_poll sockets) and free the
     * signal ref. */
    unregister_req(req);
    if !(*req).req_headers.is_null() {
        curl::curl_slist_free_all((*req).req_headers);
    }
    if !(*req).resolve_list.is_null() {
        curl::curl_slist_free_all((*req).resolve_list);
    }
    let easy = (*req).easy;
    let signal = (*req).signal;
    (*req).signal = qjs::sofuu_js_undefined();
    drop(Box::from_raw(req));
    curl::curl_multi_remove_handle(curl_multi(), easy);
    curl::curl_easy_cleanup(easy);
    if !qjs::is_undefined(signal) {
        qjs::sofuu_js_free_value(ctx, signal);
    }
    sofuu_flush_jobs(ctx);
}

// ── registration (C symbol replacement for mod_http_client_register) ──

/// # Safety
/// `ctx` must be the live engine context (called once at boot).
#[no_mangle]
pub unsafe extern "C" fn mod_http_client_register(ctx: *mut JSContext) {
    /* Register Response class */
    let mut class_id: qjs::JSClassID = 0;
    qjs::JS_NewClassID(&mut class_id);
    RESPONSE_CLASS_ID.store(class_id, std::sync::atomic::Ordering::Relaxed);
    let class_def = qjs::JSClassDef {
        class_name: c"Response".as_ptr(),
        finalizer: Some(response_finalizer),
        gc_mark: ptr::null_mut(),
        call: ptr::null_mut(),
        exotic: ptr::null_mut(),
    };
    qjs::JS_NewClass(qjs::JS_GetRuntime(ctx), class_id, &class_def);

    let global = qjs::sofuu_js_get_global_object(ctx);
    let mut sofuu = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());

    if qjs::is_undefined(sofuu) {
        sofuu = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(ctx, global, c"sofuu".as_ptr(), qjs::sofuu_js_dup_value(ctx, sofuu));
    }

    qjs::sofuu_js_set_property_str(
        ctx,
        sofuu,
        c"fetch".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_sofuu_fetch, c"fetch".as_ptr(), 1),
    );

    qjs::sofuu_js_free_value(ctx, sofuu);
    qjs::sofuu_js_free_value(ctx, global);

    /* Also install as global `fetch` (mirrors browser/Deno/Bun behavior). */
    let global2 = qjs::sofuu_js_get_global_object(ctx);
    qjs::sofuu_js_set_property_str(
        ctx,
        global2,
        c"fetch".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_sofuu_fetch, c"fetch".as_ptr(), 1),
    );

    /* Response.body streaming bridges. */
    qjs::sofuu_js_set_property_str(
        ctx,
        global2,
        c"__fetch_stream_get".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_fetch_stream_get, c"__fetch_stream_get".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        global2,
        c"__fetch_stream_next".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_fetch_stream_next, c"__fetch_stream_next".as_ptr(), 1),
    );
    qjs::sofuu_js_set_property_str(
        ctx,
        global2,
        c"__fetch_stream_wait".as_ptr(),
        qjs::sofuu_js_new_cfunction(ctx, js_fetch_stream_wait, c"__fetch_stream_wait".as_ptr(), 1),
    );
    /* P3 (AUDIT-2026-09-07): compile the stream-iterator factory ONCE at
     * boot instead of re-evaluating the same JS source on every
     * Response.body access. response_body_getter falls back to an inline
     * eval if this global is missing. */
    let factory_src = CString::new(BODY_ITER_FACTORY).unwrap();
    let factory = qjs::JS_Eval(
        ctx,
        factory_src.as_ptr(),
        factory_src.as_bytes().len(),
        c"<body-iter>".as_ptr(),
        qjs::JS_EVAL_TYPE_GLOBAL,
    );
    if !qjs::is_exception(factory) {
        qjs::sofuu_js_set_property_str(
            ctx,
            global2,
            c"__fetch_body_iter_factory".as_ptr(),
            factory,
        );
    }
    /* R7 follow-up (PLAN-MODERN-NPM pillar B): the ReadableStream factory is
     * compiled at the same point — one eval for the whole process. It is only
     * used when the runtime has ReadableStream (compat.js loads it). */
    let stream_src = CString::new(BODY_STREAM_FACTORY).unwrap();
    let stream_factory = qjs::JS_Eval(
        ctx,
        stream_src.as_ptr(),
        stream_src.as_bytes().len(),
        c"<body-stream>".as_ptr(),
        qjs::JS_EVAL_TYPE_GLOBAL,
    );
    if !qjs::is_exception(stream_factory) {
        qjs::sofuu_js_set_property_str(
            ctx,
            global2,
            c"__fetch_body_stream_factory".as_ptr(),
            stream_factory,
        );
    } else {
        qjs::sofuu_js_free_value(ctx, stream_factory);
    }
    qjs::sofuu_js_free_value(ctx, global2);
}

// CURLMOPT_* — FUNCTIONPOINT(20000) + enum index (multi.h: SOCKETFUNCTION=1,
// TIMERFUNCTION=4). Verified against the system SDK headers after a wrong
// guess silently disabled the socket/timer callbacks.
const CURLMOPT_SOCKETFUNCTION: c_int = 20001;
const CURLMOPT_TIMERFUNCTION: c_int = 20004;

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ffi::qjs::{self, CtxPtr};
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    // ── pure-function unit tests (no runtime) ────────────────────────

    #[test]
    fn resolve_location_cases() {
        assert_eq!(resolve_location("http://a.com/x/y", "/z").unwrap(), "http://a.com/z");
        assert_eq!(resolve_location("http://a.com/x/y?q", "g").unwrap(), "http://a.com/x/g");
        assert_eq!(resolve_location("http://a.com/x/y", "../up").unwrap(), "http://a.com/up");
        assert_eq!(resolve_location("http://a.com/x/y", "//b.com/p").unwrap(), "http://b.com/p");
        assert_eq!(resolve_location("http://a.com/x/y", "?n=1").unwrap(), "http://a.com/x/y?n=1");
        assert_eq!(resolve_location("http://a.com/x/y", "https://b.io/p").unwrap(), "https://b.io/p");
        assert_eq!(resolve_location("http://a.com/a/b/../c", "d").unwrap(), "http://a.com/a/d");
        assert_eq!(
            resolve_location("http://a.com/x/y", "  http://B.io/p#frag  ").unwrap(),
            "http://B.io/p"
        );
        /* net-4: non-http absolute targets never resolve. */
        assert!(resolve_location("http://a.com/x", "ftp://b.io/p").is_none());
        assert!(resolve_location("http://a.com/x", "file:///etc/passwd").is_none());
        assert!(resolve_location("http://a.com/x", "").is_none());
    }

    #[test]
    fn sockaddr_linklocal_classification() {
        let mut v4 = curl::CurlSockaddr {
            family: libc::AF_INET,
            socktype: 1,
            protocol: 6,
            addrlen: 16,
            addr: [0u8; 128],
        };
        v4.addr[4] = 169;
        v4.addr[5] = 254;
        v4.addr[6] = 169;
        v4.addr[7] = 254;
        assert!(unsafe { sockaddr_is_linklocal(&v4) });
        let mut pub4 = v4.clone_addr_like();
        pub4.addr[4] = 8;
        pub4.addr[5] = 8;
        assert!(!unsafe { sockaddr_is_linklocal(&pub4) });

        let mut v6 = curl::CurlSockaddr {
            family: libc::AF_INET6,
            socktype: 1,
            protocol: 6,
            addrlen: 28,
            addr: [0u8; 128],
        };
        /* fe80::1 */
        v6.addr[8] = 0xfe;
        v6.addr[9] = 0x80;
        v6.addr[15] = 1;
        assert!(unsafe { sockaddr_is_linklocal(&v6) });
        /* fec0:: (site-local) is NOT fe80::/10 */
        let mut site = v6.clone_addr_like();
        site.addr[9] = 0xc0;
        assert!(!unsafe { sockaddr_is_linklocal(&site) });
        /* ::ffff:169.254.169.254 */
        let mut mapped = v6.clone_addr_like();
        mapped.addr[8..18].fill(0);
        mapped.addr[18] = 0xff;
        mapped.addr[19] = 0xff;
        mapped.addr[20] = 169;
        mapped.addr[21] = 254;
        assert!(unsafe { sockaddr_is_linklocal(&mapped) });
        /* ::ffff:8.8.8.8 */
        let mut mapped_pub = mapped.clone_addr_like();
        mapped_pub.addr[20] = 8;
        mapped_pub.addr[21] = 8;
        assert!(!unsafe { sockaddr_is_linklocal(&mapped_pub) });
    }

    // Tiny helper so the classification test can clone-and-tweak structs
    // (CurlSockaddr is Copy-able via its fields; this avoids derive noise).
    impl CurlSockaddrExt for curl::CurlSockaddr {
        fn clone_addr_like(&self) -> curl::CurlSockaddr {
            curl::CurlSockaddr {
                family: self.family,
                socktype: self.socktype,
                protocol: self.protocol,
                addrlen: self.addrlen,
                addr: self.addr,
            }
        }
    }
    trait CurlSockaddrExt {
        fn clone_addr_like(&self) -> curl::CurlSockaddr;
    }

    // ── live event-loop harness ──────────────────────────────────────

    struct TestServer {
        url: String,
        requests: Arc<Mutex<Vec<String>>>,
    }

    /// Scripted HTTP server: hands out `responses[i]` to the i-th connection
    /// and records every raw request. Responses must use Connection: close.
    fn spawn_server(responses: Vec<String>) -> TestServer {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let reqs = requests.clone();
        std::thread::spawn(move || {
            for (i, stream) in listener.incoming().enumerate() {
                if i >= responses.len() {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let resp = responses[i].clone();
                let reqs = reqs.clone();
                std::thread::spawn(move || {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        match stream.read(&mut chunk) {
                            Ok(0) => break,
                            Ok(n) => {
                                buf.extend_from_slice(&chunk[..n]);
                                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    reqs.lock().unwrap().push(String::from_utf8_lossy(&buf).into_owned());
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                });
            }
        });
        TestServer { url: format!("http://127.0.0.1:{}", port), requests }
    }

    fn resp_302(location: &str) -> String {
        format!(
            "HTTP/1.1 302 Found\r\nLocation: {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            location
        )
    }

    fn resp_200(body: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )
    }

    unsafe fn read_global(ctx: *mut qjs::JSContext, name: &CStr) -> String {
        let global = qjs::sofuu_js_get_global_object(ctx);
        let v = qjs::sofuu_js_get_property_str(ctx, global, name.as_ptr());
        qjs::sofuu_js_free_value(ctx, global);
        let p = qjs::sofuu_js_to_cstring(ctx, v);
        qjs::sofuu_js_free_value(ctx, v);
        let s = if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        };
        if !p.is_null() {
            qjs::sofuu_js_free_cstring(ctx, p);
        }
        s
    }

    /// Boot a fresh runtime + loop, register the fetch surface, eval the
    /// script, run the loop to completion, then hand the still-live ctx to
    /// `check` for global assertions. Err = the eval raised (script bugs /
    /// unexpected sync throws — intentional sync throws are caught by the
    /// scripts themselves into globals).
    unsafe fn with_engine(script: &str, check: impl FnOnce(*mut qjs::JSContext)) -> Result<(), String> {
        let _loop_guard = crate::rt::test_loop_lock();
        let rt = qjs::JS_NewRuntime();
        let ctx = qjs::JS_NewContext(rt);
        let _ctx_guard = CtxPtr::new(ctx);
        crate::rt::event_loop::sofuu_loop_init();
        mod_http_client_register(ctx);

        let mut eval_err: Option<String> = None;
        let script_c = CString::new(script).unwrap();
        let r = qjs::JS_Eval(
            ctx,
            script_c.as_ptr(),
            script_c.as_bytes().len(),
            c"<fetch-test>".as_ptr(),
            qjs::JS_EVAL_TYPE_GLOBAL,
        );
        if qjs::is_exception(r) {
            qjs::js_std_dump_error(ctx);
            eval_err = Some("script eval threw".into());
        } else {
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60)));
        }

        if eval_err.is_none() {
            check(ctx);
        }
        crate::rt::event_loop::sofuu_loop_close();
        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);
        eval_err.map_or(Ok(()), Err)
    }

    // A sync-throw (entry guards, net-6) AND a promise rejection must both
    // land in globalThis.err; only an unexpected resolve says RESOLVED.
    // Takes a THUNK so a fetch() that throws synchronously is still caught.
    const GUARD_SNIPPET: &str = "\
function go(f) {
  try {
    f().then(function (r) { globalThis.err = 'RESOLVED ' + r.status; },
             function (e) { globalThis.err = String(e && e.message || e); });
  } catch (e) {
    globalThis.err = String(e && e.message || e);
  }
}";

    // ── net-6: method token validation ───────────────────────────────

    #[test]
    fn method_crlf_injection_rejected() {
        unsafe { with_engine(
            &format!(
                "{snippet}
                 globalThis.err='';
                 go(function () {{ return fetch('http://127.0.0.1:9/x', {{method: 'GET\\r\\nX-Inj: 1'}}); }});",
                snippet = GUARD_SNIPPET
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                assert!(err.contains("invalid HTTP method"), "got: {err}");
            },
        )
        .unwrap();
        }
    }

    // ── net-1: NUL-containing bodies survive text()/json() ───────────
    // Negative control: against the pre-fix CString detour the text() test
    // observed codes == "" (unwrap_or_default emptied the body) and the
    // json() test RESOLVED with the silently-truncated prefix {"a":1}.

    #[test]
    fn nul_body_text_round_trips_fully() {
        let b = spawn_server(vec![resp_200("AB\u{0}CD")]);
        unsafe { with_engine(
            &format!(
                "globalThis.err='';
                 fetch('{url}/x').then(function (r) {{ return r.text(); }})
                  .then(function (t) {{
                    globalThis.codes = Array.from(t).map(function (c) {{ return c.charCodeAt(0); }}).join(',');
                  }}, function (e) {{ globalThis.err = String(e && e.message || e); }});",
                url = b.url
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                assert!(err.is_empty(), "unexpected error: {err}");
                let codes = read_global(ctx, c"codes");
                assert_eq!(codes, "65,66,0,67,68", "NUL must survive the round-trip");
            },
        )
        .unwrap();
        }
    }

    #[test]
    fn nul_body_json_rejects_instead_of_silent_prefix() {
        let b = spawn_server(vec![resp_200("{\"a\":1}\u{0}JUNK")]);
        unsafe { with_engine(
            &format!(
                "globalThis.out='';
                 fetch('{url}/x').then(function (r) {{ return r.json(); }})
                  .then(function (j) {{ globalThis.out = 'RESOLVED ' + JSON.stringify(j); }},
                        function (e) {{ globalThis.out = 'REJECTED ' + String(e && e.message || e); }});",
                url = b.url
            ),
            |ctx| {
                let out = read_global(ctx, c"out");
                assert!(
                    out.starts_with("REJECTED"),
                    "a NUL-corrupted wire body must reject, got: {out}"
                );
            },
        )
        .unwrap();
        }
    }

    #[test]
    fn json_plain_body_still_parses() {
        let b = spawn_server(vec![resp_200("{\"a\":1}")]);
        unsafe { with_engine(
            &format!(
                "globalThis.out='';
                 fetch('{url}/x').then(function (r) {{ return r.json(); }})
                  .then(function (j) {{ globalThis.out = 'RESOLVED ' + JSON.stringify(j); }},
                        function (e) {{ globalThis.out = 'REJECTED ' + String(e && e.message || e); }});",
                url = b.url
            ),
            |ctx| {
                let out = read_global(ctx, c"out");
                assert_eq!(out, "RESOLVED {\"a\":1}", "plain JSON must parse unchanged");
            },
        )
        .unwrap();
        }
    }

    // ── net-4 wire level: link-local refused via opensocket ──────────

    #[test]
    fn linklocal_v6_refused_at_wire_level() {
        unsafe { with_engine(
            &format!(
                "{snippet}
                 globalThis.err='';
                 go(function () {{ return fetch('http://[fe80::1]:1/x'); }});",
                snippet = GUARD_SNIPPET
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                assert!(err.contains("blocked"), "expected the wire-level refusal, got: {err}");
            },
        )
        .unwrap();
        }
    }

    // ── entry guard: literal metadata IP (kept from P1-15) ───────────

    #[test]
    fn metadata_ip_entry_guard() {
        unsafe { with_engine(
            &format!(
                "{snippet}
                 globalThis.err='';
                 go(function () {{ return fetch('http://169.254.169.254/latest/meta-data/'); }});",
                snippet = GUARD_SNIPPET
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                assert!(err.contains("metadata"), "got: {err}");
            },
        )
        .unwrap();
        }
    }

    // ── net-5 + P1-3: cross-origin credential strip, final status ────

    #[test]
    fn redirect_chain_strips_credentials_cross_origin() {
        let b = spawn_server(vec![resp_200("hello")]);
        let a = spawn_server(vec![
            /* hop 1: same-origin relative redirect (credentials kept) */
            resp_302("/r2"),
            /* hop 2: cross-origin redirect (credentials stripped) */
            resp_302(&format!("{}/r3", b.url)),
        ]);

        unsafe { with_engine(
            &format!(
                "globalThis.err=''; globalThis.st=''; globalThis.body=''; globalThis.furl='';
                 fetch('{a}/r1', {{headers: {{Authorization: 'Bearer s3cr3t', Cookie: 'k=v', 'X-Tag': 'keepme'}}}})
                   .then(function (r) {{
                     globalThis.st = String(r.status); globalThis.furl = String(r.url || '');
                     return r.text();
                   }})
                   .then(function (t) {{ globalThis.body = t; }})
                   .catch(function (e) {{ globalThis.err = String(e && e.message || e); }});",
                a = a.url
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                let st = read_global(ctx, c"st");
                let body = read_global(ctx, c"body");
                let furl = read_global(ctx, c"furl");
                assert!(err.is_empty(), "unexpected error: {err}");
                /* P1-3: the promise carries the FINAL response's status. */
                assert_eq!(st, "200", "status must be the final response's");
                assert_eq!(body, "hello");
                assert!(furl.starts_with(&b.url) && furl.ends_with("/r3"), "final url: {furl}");

                let a_reqs = a.requests.lock().unwrap();
                assert_eq!(a_reqs.len(), 2, "server A saw {} requests", a_reqs.len());
                for r in a_reqs.iter() {
                    assert!(
                        r.contains("Authorization: Bearer s3cr3t"),
                        "same-origin hop must keep credentials: {r}"
                    );
                    assert!(r.contains("Cookie: k=v"), "same-origin hop must keep cookies: {r}");
                }
                let b_reqs = b.requests.lock().unwrap();
                assert_eq!(b_reqs.len(), 1);
                assert!(
                    b_reqs[0].contains("X-Tag: keepme"),
                    "non-credential headers must survive: {}",
                    b_reqs[0]
                );
                assert!(
                    !b_reqs[0].contains("Authorization"),
                    "cross-origin hop must strip Authorization: {}",
                    b_reqs[0]
                );
                assert!(
                    !b_reqs[0].contains("Cookie"),
                    "cross-origin hop must strip Cookie: {}",
                    b_reqs[0]
                );
            },
        )
        .unwrap();
        }
    }

    // ── P1-3: 3xx without Location finalizes with its own status ─────

    #[test]
    fn redirect_without_location_finalizes() {
        let s = spawn_server(vec![
            "HTTP/1.1 304 Not Modified\r\nETag: \"x\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_string(),
        ]);
        unsafe { with_engine(
            &format!(
                "globalThis.err=''; globalThis.st='';
                 fetch('{u}/x')
                   .then(function (r) {{ globalThis.st = String(r.status); }})
                   .catch(function (e) {{ globalThis.err = String(e && e.message || e); }});",
                u = s.url
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                let st = read_global(ctx, c"st");
                assert!(err.is_empty(), "unexpected error: {err}");
                assert_eq!(st, "304");
            },
        )
        .unwrap();
        }
    }

    // ── net-4: non-http redirect target refused ──────────────────────

    #[test]
    fn redirect_to_ftp_refused() {
        let s = spawn_server(vec![resp_302("ftp://127.0.0.1/x")]);
        unsafe { with_engine(
            &format!(
                "globalThis.err=''; globalThis.st='';
                 fetch('{u}/x')
                   .then(function (r) {{ globalThis.st = String(r.status); }})
                   .catch(function (e) {{ globalThis.err = String(e && e.message || e); }});",
                u = s.url
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                let st = read_global(ctx, c"st");
                assert!(st.is_empty(), "must not resolve, got status {st}");
                assert!(err.contains("redirect"), "got: {err}");
            },
        )
        .unwrap();
        }
    }

    // ── P1-2: the transfer-ERROR path must park a Response whose JS object
    // was GC'd mid-transfer, exactly like the DONE path. Before the fix it
    // only set done=1/errored=1 and left the finalized ResponseData in
    // RESPONSES unreclaimed — the body buffer leaked for the process life.

    unsafe extern "C" fn js_test_gc(
        ctx: *mut qjs::JSContext,
        _this: qjs::JSValueConst,
        _argc: c_int,
        _argv: *const qjs::JSValueConst,
    ) -> qjs::JSValue {
        qjs::JS_RunGC(qjs::JS_GetRuntime(ctx));
        qjs::sofuu_js_undefined()
    }

    #[test]
    fn transfer_error_parks_gc_d_mid_transfer_response() {
        // Three-connection choreography:
        //   conn 0 (/x):      headers with Content-Length 100, send 7 bytes,
        //                     then HOLD the connection open — the transfer
        //                     is mid-flight while the fetch promise is
        //                     already resolved.
        //   conn 1 (/signal): arms the kill: abort conn 0 → curl ends it
        //                     with CURLE_PARTIAL_FILE (the ERROR path).
        //   conn 2 (/y):      plain 200; js_sofuu_fetch runs
        //                     reclaim_orphan_resp at entry.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let mut held_x: Option<std::net::TcpStream> = None;
            for (i, stream) in listener.incoming().enumerate() {
                let Ok(mut stream) = stream else { break };
                if i >= 3 { break; }
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&chunk[..n]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") { break; }
                        }
                        Err(_) => break,
                    }
                }
                match i {
                    0 => {
                        let _ = stream.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial");
                        let _ = stream.flush();
                        held_x = Some(stream); /* mid-transfer: do NOT close */
                    }
                    1 => {
                        let _ = stream.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
                        let _ = stream.flush();
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        /* EOF with 93 bytes unsent → curl error on /x. */
                        if let Some(sx) = held_x.take() {
                            let _ = sx.shutdown(std::net::Shutdown::Both);
                        }
                    }
                    _ => {
                        let _ = stream.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
                        let _ = stream.flush();
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                    }
                }
            }
        });

        let script = format!(
            "globalThis.state = '';
             fetch('{u}/x').then(function (r) {{
               // Fetch already resolved (header block) but the transfer is
               // still open. Drop the ONLY reference and force collection:
               // the finalizer runs with done==0 → finalized=1 (deferred).
               globalThis.hold = r;
               globalThis.hold = null;
               __run_gc();
               globalThis.state += 'dropped;';
               return fetch('{u}/signal');
             }}).then(function () {{
               globalThis.state += 'signalled;';
               // Entry runs reclaim_orphan_resp — with the fix the parked
               // orphan is freed here, far from any curl callback.
               return fetch('{u}/y');
             }}).then(function () {{
               globalThis.state += 'reclaimed;';
             }}).catch(function (e) {{
               globalThis.state += 'err:' + (e && e.message || e);
             }});",
            u = format!("http://127.0.0.1:{}", port)
        );

        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let _ctx_guard = CtxPtr::new(ctx);
            crate::rt::event_loop::sofuu_loop_init();
            sofuu_ffi::bridge::register_global_fn(
                ctx, "__run_gc", js_test_gc as sofuu_ffi::bridge::JSCFunction);
            mod_http_client_register(ctx);

            let script_c = CString::new(script).unwrap();
            let r = qjs::JS_Eval(ctx, script_c.as_ptr(), script_c.as_bytes().len(),
                                 c"<p1-2>".as_ptr(), qjs::JS_EVAL_TYPE_GLOBAL);
            assert!(!qjs::is_exception(r), "script eval threw");
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60)));

            let state = read_global(ctx, c"state");
            assert_eq!(
                state, "dropped;signalled;reclaimed;",
                "choreography must complete without a fetch error"
            );
            // Determinism: collect the /signal and /y Response objects —
            // their transfers completed (done==1), so their finalizers
            // unregister them; the only possible survivor is the /x orphan.
            qjs::JS_RunGC(rt);
            // The /x error may be drained one socket-action pass AFTER
            // /signal's DONE, i.e. after fetch('/y') already ran its entry
            // reclaim — the park can postdate it. Reclaiming here (loop
            // drained, far from any curl callback) mirrors production's
            // next-fetch reclaim. Pre-fix nothing is parked and the
            // finalized ResponseData still sits in RESPONSES → len 1.
            reclaim_orphan_resp();
            let leaked = RESPONSES.with(|rs| rs.borrow().len());
            assert_eq!(leaked, 0, "finalized mid-transfer response must be reclaimed");

            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    // ── net-9: reclaim_orphan_resp must settle armed waiters before free ──
    // The orphan park (done==1, finalized==1) is the post-collection state
    // of a mid-transfer response whose JS object is already gone — so this
    // test drives the struct directly, no JS Response wrapper. Both waiter
    // slots are armed exactly as response_wait_done / js_fetch_stream_wait
    // arm them. Pre-fix: reclaim freed the Box and dropped the handles —
    // both awaits hung forever (out1/out2 stay '').
    #[test]
    fn orphan_reclaim_defers_armed_waiters() {
        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let _ctx_guard = CtxPtr::new(ctx);

            // A parked-orphan-shaped ResponseData (done + finalized), and
            // registered in RESPONSES like build_response registers it.
            let r = Box::into_raw(Box::new(ResponseData {
                body: Vec::new(),
                headers_raw: Vec::new(),
                url: CString::new("http://127.0.0.1/x").unwrap(),
                status_text: CString::new("OK").unwrap(),
                chunks: VecDeque::new(),
                done: 1,
                errored: 0,
                err_msg: None,
                finalized: 1,
                parked: 0,
                aborted: 0,
                pending_next: ptr::null_mut(),
                pending_resolve: qjs::sofuu_js_undefined(),
                pending_settle: Vec::new(),
                ctx,
            }));
            RESPONSES.with(|rs| rs.borrow_mut().push(r));
            // Park it as the DONE path does for a finalized response.
            park_orphan_resp(r);

            // Arm the settle waiter (response_wait_done's pending branch).
            let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
            let promise_settle = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
            (*r).pending_settle.push(Box::into_raw(Box::new(PromiseHandle {
                ctx,
                resolve: qjs::sofuu_js_dup_value(ctx, resolvers[0]),
                reject: qjs::sofuu_js_dup_value(ctx, resolvers[1]),
                async_context: qjs::JS_GetAsyncContext(qjs::JS_GetRuntime(ctx)),
            })));
            qjs::sofuu_js_free_value(ctx, resolvers[0]);
            qjs::sofuu_js_free_value(ctx, resolvers[1]);

            // Arm the stream waiter (js_fetch_stream_wait's pending branch,
            // including the dup'd pending_resolve the fulfill path frees).
            let mut resolvers: [JSValue; 2] = [std::mem::zeroed(); 2];
            let promise_next = qjs::JS_NewPromiseCapability(ctx, resolvers.as_mut_ptr());
            (*r).pending_next = Box::into_raw(Box::new(PromiseHandle {
                ctx,
                resolve: qjs::sofuu_js_dup_value(ctx, resolvers[0]),
                reject: qjs::sofuu_js_dup_value(ctx, resolvers[1]),
                async_context: qjs::JS_GetAsyncContext(qjs::JS_GetRuntime(ctx)),
            }));
            (*r).pending_resolve = qjs::sofuu_js_dup_value(ctx, resolvers[0]);
            qjs::sofuu_js_free_value(ctx, resolvers[0]);
            qjs::sofuu_js_free_value(ctx, resolvers[1]);

            // Publish the promises (setPropertyStr transfers the ref) and
            // attach rejection observers from JS.
            let global = qjs::sofuu_js_get_global_object(ctx);
            qjs::sofuu_js_set_property_str(ctx, global, c"p1".as_ptr(), promise_settle);
            qjs::sofuu_js_set_property_str(ctx, global, c"p2".as_ptr(), promise_next);
            qjs::sofuu_js_free_value(ctx, global);
            let script = c"globalThis.out1=''; globalThis.out2='';
               globalThis.p1.then(function (v) { globalThis.out1 = 'RESOLVED ' + String(v); },
                                  function (e) { globalThis.out1 = 'REJECTED ' + (e && e.message || e); });
               globalThis.p2.then(function (v) { globalThis.out2 = 'RESOLVED ' + String(v); },
                                  function (e) { globalThis.out2 = 'REJECTED ' + (e && e.message || e); });";
            let sres = qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<net-9>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            assert!(!qjs::is_exception(sres), "observer eval threw");
            qjs::sofuu_js_free_value(ctx, sres);

            // The next fetch's entry reclaim. AUDIT-2026-10-31 P1-3: an orphan
            // with armed waiters must NOT be freed here — the pump serves them
            // first. Pre-fix this rejected both waiters ("response finalized")
            // on an ordinary concurrent fetch.
            reclaim_orphan_resp();
            crate::rt::promise::sofuu_flush_jobs(ctx);

            let out1 = read_global(ctx, c"out1");
            let out2 = read_global(ctx, c"out2");
            assert_eq!(out1, "", "armed settle waiter must stay pending, got: {out1:?}");
            assert_eq!(out2, "", "armed stream waiter must stay pending, got: {out2:?}");
            let left = RESPONSES.with(|rs| rs.borrow().len());
            assert_eq!(left, 1, "an orphan with armed waiters must stay live");
            let parked = ORPHAN_RESP.with(|o| o.borrow().len());
            assert_eq!(parked, 1, "the orphan must stay parked for a later reclaim");

            // Serve the waiters exactly as stream_check_cb does (outermost
            // uv_check_t skipped — no loop is running in this test), then let
            // the next fetch's reclaim free the body they read.
            (*r).done = 1;
            let settles = std::mem::take(&mut (*r).pending_settle);
            response_fulfill_pending(ctx, r);
            for settle in settles {
                sofuu_promise_resolve(settle, qjs::sofuu_js_undefined());
            }
            crate::rt::promise::sofuu_flush_jobs(ctx);
            let out1 = read_global(ctx, c"out1");
            let out2 = read_global(ctx, c"out2");
            assert!(out1.starts_with("RESOLVED"), "settle waiter must be served, got: {out1:?}");
            assert!(out2.starts_with("RESOLVED"), "stream waiter must be served, got: {out2:?}");
            reclaim_orphan_resp();
            let left = RESPONSES.with(|rs| rs.borrow().len());
            assert_eq!(left, 0, "a drained orphan must leave RESPONSES");

            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    // ── net-12: curl_multi_add_handle must be checked ───────────────────

    // Site 2 (js_sofuu_fetch): a failed multi add previously left the
    // FetchReq outside the multi — the promise pended forever and the req
    // leaked. The test forces the add to fail by swapping the thread-local
    // multi for a null handle (CURLM_BAD_HANDLE) after registration but
    // before the fetch eval, and proves the promise REJECTS instead.
    // Pre-fix: out stays '' (pends) and the req leaks.
    #[test]
    fn fetch_rejects_when_multi_add_fails() {
        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let _ctx_guard = CtxPtr::new(ctx);
            crate::rt::event_loop::sofuu_loop_init();
            mod_http_client_register(ctx);
            ensure_multi();

            // Force curl_multi_add_handle to fail: no multi registered.
            let saved = CURL_HANDLE.with(|c| c.replace(ptr::null_mut()));

            let script = c"globalThis.err='';
               try { fetch('http://127.0.0.1:9/x').then(
                 function (r) { globalThis.err = 'RESOLVED ' + r.status; },
                 function (e) { globalThis.err = 'REJECTED ' + (e && e.message || e); }); }
               catch (e) { globalThis.err = 'THREW ' + (e && e.message || e); }";
            let r = qjs::JS_Eval(
                ctx,
                script.as_ptr(),
                script.to_bytes().len(),
                c"<net-12>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            assert!(!qjs::is_exception(r), "eval threw");
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60)));

            CURL_HANDLE.with(|c| c.set(saved));

            let err = read_global(ctx, c"err");
            assert!(
                err.starts_with("REJECTED") && err.contains("start transfer"),
                "failed multi add must reject the promise, got: {err:?}"
            );

            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    // Site 1 (redirect_reissue): same failure mode one hop in — the caller
    // (check_multi_info_global) must reject with the reissue reason and tear
    // down. Drives redirect_reissue directly against a null multi.
    #[test]
    fn redirect_reissue_errors_when_multi_add_fails() {
        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let _ctx_guard = CtxPtr::new(ctx);
            let easy = curl::curl_easy_init();
            assert!(!easy.is_null());
            let req = Box::into_raw(Box::new(FetchReq {
                require_pqc_tls: false,
                magic: REQ_MAGIC,
                ctx,
                promise: ptr::null_mut(),
                body: Vec::new(),
                headers_raw: Vec::new(),
                resp: ptr::null_mut(),
                resp_cap: 0,
                easy,
                req_headers: ptr::null_mut(),
                resolve_list: ptr::null_mut(),
                hops: 0,
                refused: 0,
                policy_ssrf: 0,
                policy_deny_ips: Vec::new(),
                policy_refused: None,
                headers_vec: Vec::new(),
                method: None,
                signal: qjs::sofuu_js_undefined(),
                aborted: 0,
                max_body: 0,
                cap_hit: 0,
            }));

            // Force the add to fail: no multi registered at all.
            let saved = CURL_HANDLE.with(|c| c.replace(ptr::null_mut()));
            let res = redirect_reissue(req, 302, "http://127.0.0.1:1/a", "http://127.0.0.1:2/b");
            CURL_HANDLE.with(|c| c.set(saved));

            assert_eq!(
                res,
                Err("fetch: failed to re-issue redirect transfer"),
                "failed multi add must surface as Err"
            );

            drop(Box::from_raw(req));
            curl::curl_easy_cleanup(easy);
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    // ── net-7: chunk delivery must not cross the FFI per byte ───────────
    // response_next_chunk used to build Uint8Array(len) and fill it with one
    // JS_SetPropertyUint32 per byte — O(n) generic property writes on the
    // stream hot path. Now: one JS_NewArrayBufferCopy + one Uint8Array view.

    // Byte-exactness of the new delivery: all 256 byte values × 4 rounds
    // through the body iterator — NUL must be present, and 0xFF must arrive
    // as 255 (a signed view would deliver −1 and skew the sum).
    #[test]
    fn stream_chunk_bytes_exact_all_values() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut body = Vec::new();
        for _ in 0..4 {
            for b in 0..=255u8 {
                body.push(b);
            }
        }
        let want_sum: u64 = body.iter().map(|&b| b as u64).sum();
        let want_len = body.len();
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(&body);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                /* Drain the request before replying — see the note in
                 * stream_bulk_delivers_fast_ab. Closing with curl's request
                 * still unread makes Linux send RST rather than FIN. */
                let mut req = [0u8; 2048];
                let mut seen = 0usize;
                while seen < req.len() {
                    match stream.read(&mut req[seen..]) {
                        Ok(0) => break,
                        Ok(k) => {
                            seen += k;
                            if req[..seen].windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let _ = stream.write_all(&raw);
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
                break; /* exactly one connection */
            }
        });

        unsafe { with_engine(
            &format!(
                "globalThis.err=''; globalThis.count=0; globalThis.sum=0; globalThis.sawNul=0;
                 fetch('{url}/x').then(function (r) {{
                   globalThis.hold = r; /* keep the Response alive while streaming */
                   var it = r.body[Symbol.asyncIterator]();
                   function pump() {{
                     return it.next().then(function (res) {{
                       if (res.done) return;
                       for (var i = 0; i < res.value.length; i++) {{
                         globalThis.count++;
                         globalThis.sum += res.value[i];
                         if (res.value[i] === 0) globalThis.sawNul = 1;
                       }}
                       return pump();
                     }});
                   }}
                   return pump();
                 }}).then(function () {{ }},
                       function (e) {{ globalThis.err = String(e && e.message || e); }});",
                url = format!("http://127.0.0.1:{}", port)
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                assert!(err.is_empty(), "unexpected error: {err}");
                let count = read_global(ctx, c"count");
                assert_eq!(count, "1024", "byte count through the view");
                let saw_nul = read_global(ctx, c"sawNul");
                assert_eq!(saw_nul, "1", "NUL byte must survive the view");
                let sum = read_global(ctx, c"sum");
                assert_eq!(
                    sum,
                    want_sum.to_string(),
                    "byte sum must match (0xFF as 255, not −1)"
                );
                let _ = want_len;
            },
        )
        .unwrap();
        }
    }

    // Hot-path shape: bulk streaming must be fast now that the per-byte
    // property-write loop is gone. A/B measured IN ONE PROCESS — the same
    // payload streams twice, once with the legacy per-byte fill leg and once
    // with the fixed single-ArrayBuffer path — and the fixed leg must win by
    // ≥1.8×. Reverting the fix makes both legs identical (ratio ≈ 1.0), so
    // the negative control is structural: the test fails if the fix regresses.
    #[test]
    fn stream_bulk_delivers_fast_ab() {
        /* One fetch per leg below (legacy, then fixed), so the server thread
         * must serve exactly this many connections. */
        const LEG_CONNECTIONS: usize = 2;
        let n: usize = 1 << 24; /* 16 MiB per leg — per-byte crossings (~45ns)
                                 * scale linearly with bytes, transfer overhead
                                 * is shared, so the legs separate cleanly. */
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let body: Vec<u8> = (0..n).map(|i| ((i.wrapping_mul(31)).wrapping_add(7) & 0xFF) as u8).collect();
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(&body);
        std::thread::spawn(move || {
            /* Serve exactly LEG_CONNECTIONS connections — one per leg below.
             * An unbounded `for stream in listener.incoming()` was the
             * original shape and it was wrong twice over: it never
             * terminated, and it re-sent 16 MiB to EVERY connection curl
             * made. On the Linux runners that runaway detached thread starved
             * the machine, the byte-count assertion failed, and the tests
             * after this one never started. */
            let mut served = 0usize;
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                /* DRAIN THE REQUEST FIRST. curl's request bytes were sitting
                 * unread in this socket's receive queue, and closing a socket
                 * that still has unread data makes Linux send RST instead of
                 * FIN — which tore down the client mid-body and failed the
                 * byte-count assertion on the Linux runners while passing on
                 * macOS. Reading the request to its blank line is what a real
                 * HTTP server does and it makes the close clean. */
                let mut req = [0u8; 2048];
                let mut seen = 0usize;
                while seen < req.len() {
                    match stream.read(&mut req[seen..]) {
                        Ok(0) => break,
                        Ok(k) => {
                            seen += k;
                            if req[..seen].windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                /* A 16 MiB write can fail part-way if the peer stops reading;
                 * stop rather than loop on a broken socket. */
                if stream.write_all(&raw).is_err() {
                    break;
                }
                let _ = stream.flush();
                /* Half-close (Write) so the client sees a clean EOF. */
                let _ = stream.shutdown(std::net::Shutdown::Write);
                served += 1;
                if served >= LEG_CONNECTIONS {
                    break;
                }
            }
        });

        let script = |url: String| format!(
            "globalThis.err=''; globalThis.count=0; globalThis.chunks=0;
             fetch('{url}/x').then(function (r) {{
               globalThis.hold = r; /* keep the Response alive while streaming */
               var it = r.body[Symbol.asyncIterator]();
               function pump() {{
                 return it.next().then(function (res) {{
                   if (res.done) return;
                   /* O(chunks) consumer — a per-byte JS loop here would
                    * mask the native per-byte FFI cost net-7 fixes. */
                   globalThis.chunks++;
                   globalThis.count += res.value.length;
                   return pump();
                 }});
               }}
               return pump();
             }}).then(function () {{ }},
                   function (e) {{ globalThis.err = String(e && e.message || e); }});"
        );

        let mut legs: Vec<(&str, f64, u64)> = Vec::new();
        for (label, legacy) in [("legacy", true), ("fixed", false)] {
            /* Each leg on its own thread: the uv-bound engine state (curl
             * multi, timeout timer, stream check) is created once per thread
             * on the first event loop, so a second with_engine boot in the
             * same thread would stall waiters on the closed loop 1. */
            let url = format!("http://127.0.0.1:{}", port);
            let (tx, rx) = std::sync::mpsc::channel::<(f64, u64, u64, u64)>();
            let script = script(url);
            std::thread::spawn(move || {
                NET7_LEGACY_FILL.store(legacy, std::sync::atomic::Ordering::Relaxed);
                let t0 = std::time::Instant::now();
                unsafe { with_engine(
                    &script,
                    |ctx| {
                        let err = read_global(ctx, c"err");
                        assert!(err.is_empty(), "unexpected error in {label} leg: {err}");
                        let count = read_global(ctx, c"count");
                        assert_eq!(count, format!("{n}"), "{label} leg: all bytes delivered");
                        let chunks = read_global(ctx, c"chunks");
                        let fills = N7_FILL_CALLS.with(|c| c.get());
                        let legacy_fills = N7_LEGACY_CALLS.with(|c| c.get());
                        let fill_ns = N7_FILL_NS.with(|c| c.get());
                        eprintln!(
                            "net-7 leg {label}: chunks={chunks} fills={fills} legacy_fills={legacy_fills} fill_ms={:.1}",
                            fill_ns as f64 / 1e6
                        );
                        tx.send((t0.elapsed().as_secs_f64(), fills, legacy_fills, fill_ns)).unwrap();
                    },
                )
                .unwrap();
                }
            }).join().unwrap();
            let (wall, _fills, _legacy_fills, fill_ns) = rx.recv().unwrap();
            legs.push((label, wall, fill_ns));
        }
        NET7_LEGACY_FILL.store(false, std::sync::atomic::Ordering::Relaxed);

        let lookup = |want: &str| {
            legs.iter()
                .find(|(l, _, _)| *l == want)
                .map(|(_, t, f)| (*t, *f))
                .unwrap()
        };
        let (fixed, fixed_fill_ns) = lookup("fixed");
        let (legacy, legacy_fill_ns) = lookup("legacy");
        let ratio = legacy / fixed;
        let fill_ratio = legacy_fill_ns as f64 / (fixed_fill_ns.max(1) as f64);
        eprintln!(
            "net-7 A/B: fixed {fixed:.3}s, legacy {legacy:.3}s, ratio {ratio:.2}; fill ratio {fill_ratio:.1}"
        );
        /* The structural signal is the native fill-time ratio measured inside
         * response_next_chunk itself: transfer overhead and leg-position warm-up
         * cancel out (proven: reverting the fix leaves wall-ratio ~6× via
         * position asymmetry but drops fill ratio to 1.0). */
        assert!(
            fill_ratio >= 4.0,
            "per-byte fill must be ≥4× slower inside response_next_chunk than the \
             single-ArrayBuffer path (fixed {fixed:.3}s fill {fixed_fill_ns}ns, legacy \
             {legacy:.3}s fill {legacy_fill_ns}ns, fill ratio {fill_ratio:.1})"
        );
    }

    // ── net-8: a second body reader must see the FULL body ───────────────
    // The audited shape: TWO text() readers issued BACK-TO-BACK MID-STREAM.
    // response_wait_done's single pending_settle slot pre-resolved every
    // waiter after the first, so the second text() read the still-partial
    // body. Fix: a Vec of waiters; every pre-done reader arms, the DONE
    // pump settles them all. (A post-done second reader was never broken.)
    #[test]
    fn second_body_reader_gets_full_body() {
        let n: usize = 1 << 20; /* 1 MiB total */
        let first: usize = 64 << 10; /* 64 KiB written before the hold */
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        /* Printable ASCII only (32..126): one byte per char, so JS string
         * .length equals the byte count — no UTF-16 pair collapsing. */
        let body: Vec<u8> = (0..n).map(|i| (32 + (i.wrapping_mul(31) % 95)) as u8).collect();
        let mut raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        raw.extend_from_slice(&body[..first]);
        let rest = body[first..].to_vec();
        let server = std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                /* Drain the request first — see the long note in
                 * stream_bulk_delivers_fast_ab. Leaving curl's request bytes
                 * unread in the receive queue makes Linux close with RST
                 * instead of FIN, truncating the body; this leg failed on the
                 * Linux runners for that reason. */
                let mut req = [0u8; 2048];
                let mut seen = 0usize;
                while seen < req.len() {
                    match stream.read(&mut req[seen..]) {
                        Ok(0) => break,
                        Ok(k) => {
                            seen += k;
                            if req[..seen].windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let _ = stream.write_all(&raw);
                let _ = stream.flush();
                std::thread::sleep(std::time::Duration::from_millis(150));
                let _ = stream.write_all(&rest);
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
                break; /* exactly one connection */
            }
        });

        unsafe { with_engine(
            &format!(
                "globalThis.err=''; globalThis.first=0; globalThis.t1=0; globalThis.t2=0;
                 fetch('{url}/x').then(function (r) {{
                   globalThis.hold = r; /* keep the Response alive across readers */
                   return r.body[Symbol.asyncIterator]().next();
                 }}).then(function (res) {{
                   globalThis.first = res.value.length;
                   /* Both readers issued while the transfer is STILL in
                    * flight — both must arm and both must see the whole
                    * body once done. */
                   var p1 = globalThis.hold.text();
                   var p2 = globalThis.hold.text();
                   return Promise.all([p1, p2]);
                 }}).then(function (ts) {{
                   globalThis.t1 = ts[0].length;
                   globalThis.t2 = ts[1].length;
                 }}, function (e) {{ globalThis.err = String(e && e.message || e); }});",
                url = format!("http://127.0.0.1:{}", port)
            ),
            |ctx| {
                let err = read_global(ctx, c"err");
                assert!(err.is_empty(), "unexpected error: {err}");
                let first = read_global(ctx, c"first");
                let first: usize = first.parse().unwrap_or(0);
                assert!(first > 0 && first < n, "probe must consume a partial chunk (got {first})");
                let t1 = read_global(ctx, c"t1");
                assert_eq!(t1, format!("{n}"), "first mid-stream text() must see the full body");
                let t2 = read_global(ctx, c"t2");
                assert_eq!(t2, format!("{n}"), "second mid-stream text() must see the full body");
            },
        )
        .unwrap();
        }
        server.join().unwrap();
    }

    // ── P1-4: stream_check_cb must not hold the RESPONSES borrow across JS ──
    // response_fulfill_pending → response_next_chunk runs JS_CallConstructor
    // (Uint8Array). Under the OLD inline-borrow body, a GC triggered inside
    // that constructor collects a dead Response whose finalizer — the
    // transfer is already done (done==1) — borrow_mut()s the very cell the
    // callback still holds → BorrowMutError abort of the runtime.

    #[test]
    fn stream_check_gc_during_constructor_no_borrow_abort() {
        // One connection: headers flush first, then a ~150ms hold — the
        // client resolves the fetch and arms pending_next inside that window
        // — then body + EOF in one pass. Content-Length is satisfied by that
        // single write, so curl completes the transfer in the same socket
        // pass: by the time the uv_check fulfill runs, done==1 is set and
        // the finalizer takes the borrow_mut path.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buf = Vec::new();
                let mut piece = [0u8; 4096];
                loop {
                    match stream.read(&mut piece) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&piece[..n]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") { break; }
                        }
                        Err(_) => break,
                    }
                }
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\n");
                let _ = stream.flush();
                std::thread::sleep(std::time::Duration::from_millis(150));
                let _ = stream.write_all(b"chunked");
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Both);
                break; /* exactly one connection */
            }
        });

        let script = format!(
            "globalThis.state = '';
             var RealU8 = Uint8Array;
             var trapped = 0;
             globalThis.Uint8Array = function (len) {{
               if (!trapped) {{
                 trapped = 1;
                 // The ONLY reference to the Response dies here, inside the
                 // Uint8Array constructor that response_next_chunk runs
                 // while (pre-fix) stream_check_cb still holds the borrow.
                 globalThis.hold = null;
                 __run_gc();
                 globalThis.state += 'gc-in-ctor;';
               }}
               return new RealU8(len);
             }};
             fetch('{u}/x').then(function (r) {{
               globalThis.hold = r;
               return r.body[Symbol.asyncIterator]().next();
             }}).then(function (res) {{
               globalThis.state += 'chunk:' + (res && res.value ? res.value.length : -1)
                 + ';done:' + (res && res.done ? 1 : 0) + ';';
             }}).catch(function (e) {{
               globalThis.state += 'err:' + (e && e.message || e) + ';';
             }});",
            u = format!("http://127.0.0.1:{}", port)
        );

        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let _ctx_guard = CtxPtr::new(ctx);
            crate::rt::event_loop::sofuu_loop_init();
            sofuu_ffi::bridge::register_global_fn(
                ctx, "__run_gc", js_test_gc as sofuu_ffi::bridge::JSCFunction);
            mod_http_client_register(ctx);

            let script_c = CString::new(script).unwrap();
            let r = qjs::JS_Eval(ctx, script_c.as_ptr(), script_c.as_bytes().len(),
                                 c"<p1-4>".as_ptr(), qjs::JS_EVAL_TYPE_GLOBAL);
            assert!(!qjs::is_exception(r), "script eval threw");
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60)));

            let state = read_global(ctx, c"state");
            // The chunk fulfillment is the FIRST Uint8Array construction in
            // this script, so 'gc-in-ctor' proves the constructor — and the
            // GC it triggered — ran inside stream_check_cb's fulfill pass.
            assert!(
                state.contains("gc-in-ctor;"),
                "GC must run inside the Uint8Array constructor during fulfill; got: {state}"
            );
            assert_eq!(
                state, "gc-in-ctor;chunk:7;done:0;",
                "stream must still deliver the chunk after the mid-fulfill GC"
            );
            // The finalizer ran with done==1 → it removed the response from
            // RESPONSES itself. Nothing may linger (and nothing may have been
            // parked — done was already 1 at finalizer time).
            let left = RESPONSES.with(|rs| rs.borrow().len());
            assert_eq!(left, 0, "finalized response must leave RESPONSES empty");

            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }

    // ── P1-5: a mid-body transport error must REJECT stream and body
    // consumers — never surface as a clean end-of-stream or a truncated
    // body resolve (silent truncation of provider JSON/SSE bodies).

    #[test]
    fn transfer_error_rejects_stream_and_body_consumers() {
        // Same three-connection choreography as
        // transfer_error_parks_gc_d_mid_transfer_response, minus the GC drop:
        //   conn 0 (/x):      headers + Content-Length 100, 7 bytes, HOLD.
        //   conn 1 (/signal): 200 then shutdown BOTH on conn 0 → curl ends /x
        //                     with a mid-body error (the completion ERROR path).
        //   conn 2 (/y):      plain 200 control.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let mut held_x: Option<std::net::TcpStream> = None;
            for (i, stream) in listener.incoming().enumerate() {
                let Ok(mut stream) = stream else { break };
                if i >= 3 {
                    break;
                }
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(n) => {
                            buf.extend_from_slice(&chunk[..n]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                match i {
                    0 => {
                        let _ = stream.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial");
                        let _ = stream.flush();
                        held_x = Some(stream);
                    }
                    1 => {
                        let _ = stream.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
                        let _ = stream.flush();
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                        /* EOF with 93 bytes unsent → curl error on /x. */
                        if let Some(sx) = held_x.take() {
                            let _ = sx.shutdown(std::net::Shutdown::Both);
                        }
                    }
                    _ => {
                        let _ = stream.write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
                        let _ = stream.flush();
                        let _ = stream.shutdown(std::net::Shutdown::Both);
                    }
                }
            }
        });

        let script = format!(
            "globalThis.state = '';
             globalThis.errmsg = '';
             (async function () {{
               try {{
                 const r = await fetch('{u}/x');
                 globalThis.hold = r;
                 globalThis.state += 'got-resp;';
                 fetch('{u}/signal');
                 const textP = r.text();  // settle waiter armed while in flight
                 try {{
                   for await (const chunk of r.body) {{ globalThis.state += 'chunk;'; }}
                   globalThis.state += 'clean-end;';
                 }} catch (e) {{
                   globalThis.errmsg = String(e && e.message || e);
                   globalThis.state += 'stream-err;';
                 }}
                 try {{ await textP; globalThis.state += 'text-resolved;'; }}
                 catch (e) {{ globalThis.state += 'text-err;'; }}
                 try {{ await r.arrayBuffer(); globalThis.state += 'ab-resolved;'; }}
                 catch (e) {{ globalThis.state += 'ab-err;'; }}
               }} catch (e) {{
                 globalThis.state += 'outer-err:' + (e && e.message || e) + ';';
               }}
               try {{
                 const r2 = await fetch('{u}/y');
                 globalThis.state += 'ctrl:' + (await r2.text()) + ';';
               }} catch (e) {{
                 globalThis.state += 'ctrl-err:' + (e && e.message || e) + ';';
               }}
             }})();",
            u = format!("http://127.0.0.1:{}", port)
        );

        let _loop_guard = crate::rt::test_loop_lock();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let _ctx_guard = CtxPtr::new(ctx);
            crate::rt::event_loop::sofuu_loop_init();
            mod_http_client_register(ctx);

            let script_c = CString::new(script).unwrap();
            let r = qjs::JS_Eval(ctx, script_c.as_ptr(), script_c.as_bytes().len(),
                                 c"<p1-5>".as_ptr(), qjs::JS_EVAL_TYPE_GLOBAL);
            assert!(!qjs::is_exception(r), "script eval threw");
            qjs::sofuu_js_free_value(ctx, r);
            crate::rt::event_loop::sofuu_loop_run_bounded(ctx, Some(std::time::Duration::from_secs(60)));

            let state = read_global(ctx, c"state");
            let errmsg = read_global(ctx, c"errmsg");
            assert!(
                state.contains("stream-err"),
                "for-await over an errored body must reject; got: {state}"
            );
            assert!(
                !state.contains("clean-end"),
                "stream must not end cleanly: {state}"
            );
            assert!(
                !errmsg.is_empty(),
                "rejection must carry a message; got: {state}"
            );
            assert!(
                state.contains("text-err"),
                "in-flight text() must reject: {state}"
            );
            assert!(
                !state.contains("text-resolved"),
                "text() must not resolve truncated: {state}"
            );
            assert!(
                state.contains("ab-err"),
                "post-error arrayBuffer() must reject: {state}"
            );
            assert!(
                state.contains("ctrl:ok"),
                "healthy control fetch must still resolve: {state}"
            );

            crate::rt::event_loop::sofuu_loop_close();
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
        }
    }
    // ── P1-3: concurrent fetch must never reject "response finalized" ──
    // The audit's repro: N parallel fetches whose bodies arrive after the
    // headers. Response A completes while the JS Response object is already
    // collected, parks as an orphan, and the NEXT fetch entry used to reject
    // A's still-armed text()/json() waiter before the uv_check pump served it
    // — 1 failure at N=33, 6 at N=36, 10 at N=100, 39 at N=200.
    // Pre-fix this test reports err="response finalized" x (N-5).

    /// Headers first, body `delay_ms` later — the window where the Response
    /// object can be collected while a reader is still armed.
    fn spawn_slow_body_server(n: usize, delay_ms: u64, body: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for (i, stream) in listener.incoming().enumerate() {
                if i >= n {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let body = body.clone();
                std::thread::spawn(move || {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        match stream.read(&mut chunk) {
                            Ok(0) => break,
                            Ok(k) => {
                                buf.extend_from_slice(&chunk[..k]);
                                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.flush();
                    std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                    let _ = stream.write_all(body.as_bytes());
                    let _ = stream.flush();
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                });
            }
        });
        format!("http://127.0.0.1:{}", port)
    }

    #[test]
    fn concurrent_fetch_serves_every_reader() {
        let n = 60usize;
        let url = spawn_slow_body_server(n, 30, "{\"ok\":true}".to_string());
        unsafe {
            with_engine(
                &format!(
                    "globalThis.err=''; globalThis.ok=0; globalThis.done='';
                     var ps = [];
                     for (var i=0;i<{n};i++) {{
                       ps.push(fetch('{url}/x').then(function(r){{ return r.json(); }}).then(
                         function(j){{ if (j.ok) globalThis.ok++; }},
                         function(e){{ globalThis.err += String((e && e.message) || e) + ';'; }}));
                       /* allocation pressure: let the collector run mid-flight */
                       var junk = []; for (var k=0;k<3000;k++) junk.push({{a:k,b:'x'+k}});
                     }}
                     Promise.all(ps).then(function(){{ globalThis.done='1'; }},
                                         function(){{ globalThis.done='2'; }});",
                    url = url,
                    n = n
                ),
                |ctx| {
                    let err = read_global(ctx, c"err");
                    let ok = read_global(ctx, c"ok");
                    let done = read_global(ctx, c"done");
                    assert!(err.is_empty(), "every fetch must resolve, got errors: {err}");
                    assert_eq!(ok, n.to_string(), "all {n} bodies must parse");
                    assert_eq!(done, "1", "Promise.all must settle");
                },
            )
            .unwrap()
        }
    }

    // ── P1-2: AbortSignal ────────────────────────────────────────────
    // Pre-fix: fetch ignored `signal` completely — abort() before the
    // headers resolved with status 200, and abort() during a body read left
    // the reader awaiting forever (the transfer, and the process, lived on).

    /// with_engine + the real AbortController shim (rt/async_context.rs), so
    /// the tests drive the same AbortSignal the engine hands to scripts.
    unsafe fn with_engine_ac(script: &str, check: impl FnOnce(*mut qjs::JSContext)) {
        let _loop_guard = crate::rt::test_loop_lock();
        let rt = qjs::JS_NewRuntime();
        let ctx = qjs::JS_NewContext(rt);
        let _ctx_guard = CtxPtr::new(ctx);
        crate::rt::event_loop::sofuu_loop_init();
        mod_http_client_register(ctx);
        crate::rt::timer::mod_timer_register(ctx);
        crate::rt::async_context::mod_async_context_register(ctx);

        let script_c = CString::new(script).unwrap();
        let r = qjs::JS_Eval(
            ctx,
            script_c.as_ptr(),
            script_c.as_bytes().len(),
            c"<p1-2-abort>".as_ptr(),
            qjs::JS_EVAL_TYPE_GLOBAL,
        );
        if qjs::is_exception(r) {
            qjs::js_std_dump_error(ctx);
        }
        assert!(!qjs::is_exception(r), "script eval threw");
        qjs::sofuu_js_free_value(ctx, r);
        crate::rt::event_loop::sofuu_loop_run_bounded(
            ctx,
            Some(std::time::Duration::from_secs(20)),
        );
        check(ctx);
        crate::rt::event_loop::sofuu_loop_close();
        qjs::JS_FreeContext(ctx);
        qjs::JS_FreeRuntime(rt);
    }

    /// Headers only after `head_delay_ms`; body `body_delay_ms` after that.
    fn spawn_delayed_server(n: usize, head_delay_ms: u64, body_delay_ms: u64, body: String) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for (i, stream) in listener.incoming().enumerate() {
                if i >= n {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let body = body.clone();
                std::thread::spawn(move || {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    loop {
                        match stream.read(&mut chunk) {
                            Ok(0) => break,
                            Ok(k) => {
                                buf.extend_from_slice(&chunk[..k]);
                                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(head_delay_ms));
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.flush();
                    std::thread::sleep(std::time::Duration::from_millis(body_delay_ms));
                    let _ = stream.write_all(body.as_bytes());
                    let _ = stream.flush();
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                });
            }
        });
        format!("http://127.0.0.1:{}", port)
    }

    #[test]
    fn abort_before_headers_rejects_with_abort_error() {
        let url = spawn_delayed_server(1, 1_500, 0, "late".to_string());
        unsafe {
            with_engine_ac(
                &format!(
                    "globalThis.out='';
                     var ac = new AbortController();
                     setTimeout(function () {{ ac.abort('stop'); }}, 50);
                     fetch('{url}/x', {{ signal: ac.signal }}).then(
                       function (r) {{ globalThis.out = 'RESOLVED ' + r.status; }},
                       function (e) {{ globalThis.out = 'REJECTED ' + e.name + ': ' + (e.message || ''); }});",
                    url = url
                ),
                |ctx| {
                    let out = read_global(ctx, c"out");
                    assert!(
                        out.starts_with("REJECTED AbortError"),
                        "an aborted fetch must reject with AbortError, got: {out:?}"
                    );
                },
            )
        }
    }

    #[test]
    fn abort_mid_body_stops_the_reader_and_the_loop() {
        /* 40 chunks at 30 ms: without abort support the read loop keeps
         * going for the whole body and the process never exits. */
        let url = spawn_stream_server(1, 30, 40);
        unsafe {
            let started = std::time::Instant::now();
            with_engine_ac(
                &format!(
                    "globalThis.out='';
                     var ac = new AbortController();
                     fetch('{url}/x', {{ signal: ac.signal }}).then(function (r) {{
                       /* async iterator: the harness has no ReadableStream,
                        * and both surfaces share __fetch_stream_wait. */
                       var n = 0;
                       async function pump() {{
                         for await (var c of r.body) {{
                           n += c.byteLength;
                           if (n > 2) ac.abort('stop');
                         }}
                         return n;
                       }}
                       pump().then(function (m) {{ globalThis.out = 'NO-THROW n=' + m; }},
                                   function (e) {{ globalThis.out = 'ABORTED ' + e.name + ' after ' + n + ' bytes'; }});
                     }}, function (e) {{ globalThis.out = 'FETCH-REJECTED ' + e.name; }});",
                    url = url
                ),
                |ctx| {
                    let out = read_global(ctx, c"out");
                    assert!(
                        out.starts_with("ABORTED AbortError"),
                        "an aborted body read must reject with AbortError, got: {out:?}"
                    );
                },
            );
            assert!(
                started.elapsed() < std::time::Duration::from_secs(10),
                "aborting must release the loop, took {:?}",
                started.elapsed()
            );
        }
    }

    /// Chunked stream: `n` chunks, one every `gap_ms`.
    fn spawn_stream_server(n: usize, gap_ms: u64, chunks: usize) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for (i, stream) in listener.incoming().enumerate() {
                if i >= n {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                std::thread::spawn(move || {
                    let mut buf = Vec::new();
                    let mut c = [0u8; 4096];
                    loop {
                        match stream.read(&mut c) {
                            Ok(0) => break,
                            Ok(k) => {
                                buf.extend_from_slice(&c[..k]);
                                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                    );
                    let _ = stream.flush();
                    for _ in 0..chunks {
                        let payload = b"data: 1\n\n";
                        let _ = stream.write_all(format!("{:x}\r\n", payload.len()).as_bytes());
                        let _ = stream.write_all(payload);
                        let _ = stream.write_all(b"\r\n");
                        let _ = stream.flush();
                        std::thread::sleep(std::time::Duration::from_millis(gap_ms));
                    }
                    let _ = stream.write_all(b"0\r\n\r\n");
                    let _ = stream.flush();
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                });
            }
        });
        format!("http://127.0.0.1:{}", port)
    }

    // ── P1-4: Content-Encoding + default User-Agent ──────────────────
    // Pre-fix: no Accept-Encoding was sent, so a gzip/deflate response body
    // reached text() as raw compressed bytes, and the request carried no
    // User-Agent at all (GitHub API answers 403 to that).

    /// One-connection server that answers `/enc` with a compressed body and
    /// records the request headers it saw.
    fn spawn_encoding_server(body: &'static str, encoding: &'static str) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let reqs = seen.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) => break,
                        Ok(k) => {
                            buf.extend_from_slice(&chunk[..k]);
                            if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let req_head = String::from_utf8_lossy(&buf).into_owned();
                let mut reqs = reqs.lock().unwrap();
                reqs.push(req_head);
                drop(reqs);

                let body_bytes: Vec<u8> = match encoding {
                    "gzip" => {
                        use std::io::Write as _;
                        let mut enc =
                            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
                        enc.write_all(body.as_bytes()).unwrap();
                        enc.finish().unwrap()
                    }
                    _ => body.as_bytes().to_vec(),
                };
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Encoding: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    encoding,
                    body_bytes.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body_bytes);
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Both);
                break;
            }
        });
        (format!("http://127.0.0.1:{}", port), seen)
    }

    #[test]
    fn gzip_response_body_is_decoded() {
        let (url, seen) = spawn_encoding_server("gzipped-payload-gzipped-payload", "gzip");
        unsafe {
            with_engine(
                &format!(
                    "globalThis.err=''; globalThis.body='';
                     fetch('{url}/enc').then(function (r) {{ return r.text(); }})
                      .then(function (t) {{ globalThis.body = t; }},
                            function (e) {{ globalThis.err = String(e && e.message || e); }});",
                    url = url
                ),
                |ctx| {
                    let err = read_global(ctx, c"err");
                    assert!(err.is_empty(), "unexpected error: {err}");
                    let body = read_global(ctx, c"body");
                    assert_eq!(body, "gzipped-payload-gzipped-payload", "gzip body must be decoded");
                },
            )
            .unwrap()
        }
        let head = seen.lock().unwrap().first().cloned().unwrap_or_default().to_ascii_lowercase();
        assert!(head.contains("accept-encoding:"), "Accept-Encoding must be sent, saw: {head}");
        assert!(
            head.contains("user-agent: sofuu/"),
            "a default User-Agent must be sent, saw: {head}"
        );
    }


    #[test]
    fn pin_entry_formats_v4_and_bracketed_v6() {
        use std::net::IpAddr;
        assert_eq!(pin_entry("Example.COM", 443, "203.0.113.7".parse::<IpAddr>().unwrap()), "Example.COM:443:203.0.113.7");
        assert_eq!(pin_entry("example.com", 8443, "2001:db8::1".parse::<IpAddr>().unwrap()), "example.com:8443:[2001:db8::1]");
        assert_eq!(host_and_port("https://user:pw@[2001:db8::1]:9443/x"), Some(("2001:db8::1".into(), 9443)));
        assert_eq!(host_and_port("http://example.com/a"), Some(("example.com".into(), 80)));
    }

}
