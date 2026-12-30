// rlm/js_api.rs — JS-facing API for the RLM loop (PLAN-RLM R2).
//
// The engine-facing seam `sofuu_rust_register_engine_js` (called from
// engine.c under SOFUU_RUST_CORE) registers seven `__rlm_*` host functions
// on the QuickJS global object and then evals the shipped JS driver
// (src/js/rlm.js), which wraps them into the async `sofuu.rlm` API. This is
// the headless entry point: no chat/TUI code on this path.
//
// Wire protocol (all stringly-typed, matching the __chat_* precedent in
// chat.rs — these functions never throw across the FFI boundary):
//
//   __rlm_new(reqJson)            → {"id":"7"} | {"error":"..."}
//   __rlm_start(id)               → action JSON | {"error":...}
//   __rlm_step(id, reply)         → action JSON | {"error":...}
//   __rlm_feed_llm(id, answers)   → action JSON | {"error":...}
//   __rlm_free(id)                → bool
//   __rlm_route(ctxTok, winTok, question) → "rlm" | "plain"
//   __rlm_log_route(jsonLine)     → bool (silent failure)
//
// Action JSON always carries a `kind` tag:
//   {"kind":"messages","messages":[...]}
//   {"kind":"resolve_llm","prompts":[...],"messages":[...]}
//   {"kind":"done","result":{answer,calls,rounds,ms,depth_reached,stopped,trace?}}
// (`trace` is included only when the episode's opts.trace is set.)

use std::collections::HashMap;
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use serde::Deserialize;
use serde_json::Value;
use sofuu_ffi::bridge::{
    js_new_bool, js_new_string, js_to_string, register_global_fn, JSCFunction, JSContext,
    JSValue, JSValueConst,
};
use sofuu_ffi::qjs;

use super::episode::{Episode, EpisodeAction};
use super::router::{self, Route};
use super::{RlmOpts, RlmRequest, ToolSpec};

/// The shipped async driver — single source of truth is src/js/rlm.js,
/// embedded gzipped (AUDIT-2026-10-31 P1-8) and inflated on first engine
/// start. It stays the source fallback for a stale/corrupt rlm.bc.gz.
const DRIVER_JS_GZ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rlm.js.gz"));

fn driver_js() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| {
        crate::shipped::inflate_gz(DRIVER_JS_GZ, "src/js/rlm.js").unwrap_or_else(|| {
            // Loud: a torn payload must surface as a driver eval error, not
            // as an empty source that reads like "this build has no driver".
            String::from(
                "throw new Error(\"sofuu.rlm unavailable: embedded rlm.js failed to inflate\");\n",
            )
        })
    })
}

/* ── Episode registry ────────────────────────────────────────────
 * Episode owns a nested QuickJS sandbox (raw pointers, !Send), so — like
 * the sandbox-state registry in sofuu-ffi/src/qjs_rt.rs — the map stores
 * Box pointers as usize. Every callback that dereferences them runs on the
 * single QuickJS engine thread that created them. */

fn registry() -> &'static Mutex<HashMap<u64, usize>> {
    static REG: OnceLock<Mutex<HashMap<u64, usize>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Look an episode up by its JS-side id string and run `f` on it.
fn with_episode<R>(id: &str, f: impl FnOnce(&mut Episode) -> R) -> Result<R, String> {
    let id_num: u64 = id
        .trim()
        .parse()
        .map_err(|_| format!("rlm: bad episode id '{id}'"))?;
    let ptr = registry()
        .lock()
        .ok()
        .and_then(|reg| reg.get(&id_num).copied())
        .ok_or_else(|| format!("rlm: unknown episode id {id_num}"))?;
    if ptr == 0 {
        return Err(format!("rlm: unknown episode id {id_num}"));
    }
    // SAFETY: the pointer was Box::into_raw'd by js_rlm_new and is only
    // removed (and dropped) by js_rlm_free; callbacks run on the engine
    // thread, so no concurrent &mut aliases exist.
    Ok(f(unsafe { &mut *(ptr as *mut Episode) }))
}

/* ── Request deserialization ───────────────────────────────────── */

#[derive(Debug, Deserialize)]
struct RequestJson {
    context: String,
    question: String,
    #[serde(default)]
    opts: OptsJson,
}

/// camelCase on the wire (`{"maxDepth":3, ...}`); None = RlmOpts default.
/// NOTE: provider credentials (`api_key`, `base_url`) are deliberately NOT
/// fields here — the JS driver consumes them for the provider call while
/// the Rust core never sees them, so they can't leak into traces/logs (G3).
/// `tools` is schema-only (PLAN-AGENTS A4): the EXECUTORS stay JS-side
/// (`opts.execTool` in the driver) and never cross this boundary.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct OptsJson {
    provider: String,
    model: String,
    /// R-11 (RULES §1.2): the developer's system prompt, handed over by the
    /// JS driver (agent.js -> rlm.js -> here) so the episode can emit it as
    /// its first system message byte-for-byte instead of the protocol
    /// displacing it. Absent/empty = no developer prompt (pre-R-11 shape).
    system: String,
    max_depth: Option<u32>,
    max_llm_calls: Option<u32>,
    max_wall_ms: Option<u64>,
    eval_slice_ms: Option<u64>,
    max_rounds: Option<u32>,
    chunk_chars: Option<usize>,
    trace: bool,
    tools: Vec<ToolSpec>,
    max_tool_calls: Option<u32>,
}

fn apply<T: Copy>(slot: &mut T, v: Option<T>) {
    if let Some(v) = v {
        *slot = v;
    }
}

impl From<RequestJson> for RlmRequest {
    fn from(r: RequestJson) -> Self {
        let mut opts = RlmOpts {
            provider: r.opts.provider,
            model: r.opts.model,
            system: r.opts.system,
            tools: r.opts.tools,
            ..RlmOpts::default()
        };
        apply(&mut opts.max_depth, r.opts.max_depth);
        apply(&mut opts.max_llm_calls, r.opts.max_llm_calls);
        apply(&mut opts.max_wall_ms, r.opts.max_wall_ms);
        apply(&mut opts.eval_slice_ms, r.opts.eval_slice_ms);
        apply(&mut opts.max_rounds, r.opts.max_rounds);
        apply(&mut opts.chunk_chars, r.opts.chunk_chars);
        apply(&mut opts.max_tool_calls, r.opts.max_tool_calls);
        opts.trace = r.opts.trace;
        RlmRequest {
            context: r.context,
            question: r.question,
            opts,
        }
    }
}

/* ── Action serialization (MS4.2: direct QuickJS values) ─────────
 * The host functions used to return a JSON string and rlm.js immediately
 * called JSON.parse on it. Every step therefore paid serde encode + JS
 * parse (and the reverse on the way in). The action now crosses the C ABI
 * as an already-built JS object; the string helpers below are only used for
 * text fields. */

/// The `done` payload, with `trace` removed unless the episode opted in.
/// Kept as a Value so the strip rule is unit-testable without a JS context.
fn done_result_value(result: &super::RlmResult, include_trace: bool) -> Value {
    let mut r = serde_json::to_value(result)
        .unwrap_or_else(|_| serde_json::json!({ "answer": "", "calls": 0 }));
    if !include_trace {
        if let Some(o) = r.as_object_mut() {
            o.remove("trace");
        }
    }
    r
}

/// Build a QuickJS string from bytes (NUL-safe).
unsafe fn js_text(ctx: *mut JSContext, s: &str) -> JSValue {
    qjs::JS_NewStringLen(ctx, s.as_ptr() as *const c_char, s.len())
}

unsafe fn js_prop(ctx: *mut JSContext, obj: JSValue, name: &std::ffi::CStr, val: JSValue) {
    // JS_SetPropertyStr steals the value reference on success.
    qjs::sofuu_js_set_property_str(ctx, obj, name.as_ptr(), val);
}

/// Convert a serde JSON value into a QuickJS value. This is the one place a
/// `Value` DOM may still be built (the `done` result is a typed struct that
/// serde owns); no JSON text is produced or parsed.
unsafe fn json_to_js(ctx: *mut JSContext, v: &Value) -> JSValue {
    match v {
        Value::Null => qjs::sofuu_js_null(),
        Value::Bool(b) => qjs::sofuu_js_new_bool(ctx, *b as c_int),
        Value::Number(n) => qjs::sofuu_js_new_float64(ctx, n.as_f64().unwrap_or(0.0)),
        Value::String(s) => js_text(ctx, s),
        Value::Array(items) => {
            let arr = qjs::JS_NewArray(ctx);
            for (i, item) in items.iter().enumerate() {
                let val = json_to_js(ctx, item);
                qjs::JS_SetPropertyUint32(ctx, arr, i as u32, val);
            }
            arr
        }
        Value::Object(map) => {
            let obj = qjs::JS_NewObject(ctx);
            for (k, item) in map {
                let name = std::ffi::CString::new(k.as_str()).unwrap_or_default();
                let val = json_to_js(ctx, item);
                js_prop(ctx, obj, &name, val);
            }
            obj
        }
    }
}

/// M2.5: accept a real JS string array (rlm.js no longer JSON.stringify's
/// every LLM/tool result batch), with the old JSON-string shape retained as
/// a compatibility fallback for embedders and tests.
unsafe fn js_string_list_arg(ctx: *mut JSContext, v: JSValueConst) -> Result<Vec<String>, String> {
    if qjs::JS_IsArray(ctx, v) != 0 {
        let lv = qjs::sofuu_js_get_property_str(ctx, v, c"length".as_ptr());
        let mut n: i32 = 0;
        let _ = qjs::JS_ToInt32(ctx, &mut n, lv);
        qjs::sofuu_js_free_value(ctx, lv);
        let mut out = Vec::with_capacity(n.max(0) as usize);
        for i in 0..n.max(0) as u32 {
            let item = qjs::JS_GetPropertyUint32(ctx, v, i);
            let s = js_to_string(ctx, item).ok_or_else(|| format!("array item {i} is not a string"))?;
            qjs::sofuu_js_free_value(ctx, item);
            out.push(s);
        }
        return Ok(out);
    }
    let raw = js_to_string(ctx, v).ok_or_else(|| "expected a string array".to_string())?;
    serde_json::from_str::<Vec<String>>(&raw).map_err(|e| e.to_string())
}

unsafe fn messages_array(ctx: *mut JSContext, messages: &[super::Message]) -> JSValue {
    let arr = qjs::JS_NewArray(ctx);
    for (i, m) in messages.iter().enumerate() {
        let o = qjs::JS_NewObject(ctx);
        js_prop(ctx, o, c"role", js_text(ctx, &m.role));
        js_prop(ctx, o, c"content", js_text(ctx, &m.content));
        qjs::JS_SetPropertyUint32(ctx, arr, i as u32, o);
    }
    arr
}

unsafe fn strings_array(ctx: *mut JSContext, items: &[String]) -> JSValue {
    let arr = qjs::JS_NewArray(ctx);
    for (i, s) in items.iter().enumerate() {
        qjs::JS_SetPropertyUint32(ctx, arr, i as u32, js_text(ctx, s));
    }
    arr
}

unsafe fn action_value(
    ctx: *mut JSContext,
    action: &EpisodeAction,
    include_trace: bool,
) -> JSValue {
    let obj = qjs::JS_NewObject(ctx);
    match action {
        EpisodeAction::SendMessages(messages) => {
            js_prop(ctx, obj, c"kind", js_text(ctx, "messages"));
            js_prop(ctx, obj, c"messages", messages_array(ctx, messages));
        }
        EpisodeAction::ResolveLlm {
            prompts,
            pending_messages,
        } => {
            js_prop(ctx, obj, c"kind", js_text(ctx, "resolve_llm"));
            js_prop(ctx, obj, c"prompts", strings_array(ctx, prompts));
            js_prop(
                ctx,
                obj,
                c"messages",
                messages_array(ctx, pending_messages),
            );
        }
        EpisodeAction::ResolveTool {
            calls,
            pending_messages,
        } => {
            js_prop(ctx, obj, c"kind", js_text(ctx, "resolve_tools"));
            let arr = qjs::JS_NewArray(ctx);
            for (i, call) in calls.iter().enumerate() {
                let o = qjs::JS_NewObject(ctx);
                js_prop(ctx, o, c"name", js_text(ctx, &call.name));
                js_prop(ctx, o, c"args", json_to_js(ctx, &call.args));
                qjs::JS_SetPropertyUint32(ctx, arr, i as u32, o);
            }
            js_prop(ctx, obj, c"calls", arr);
            js_prop(
                ctx,
                obj,
                c"messages",
                messages_array(ctx, pending_messages),
            );
        }
        EpisodeAction::Done(result) => {
            js_prop(ctx, obj, c"kind", js_text(ctx, "done"));
            let value = done_result_value(result, include_trace);
            js_prop(ctx, obj, c"result", json_to_js(ctx, &value));
        }
    }
    obj
}

/// `{ error: "..." }` — same shape the string protocol used, so rlm.js's
/// one error check works for both.
unsafe fn error_value(ctx: *mut JSContext, msg: &str) -> JSValue {
    let obj = qjs::JS_NewObject(ctx);
    js_prop(ctx, obj, c"error", js_text(ctx, msg));
    obj
}

/* ── __rlm_* host functions ──────────────────────────────────────
 * Same shape as chat.rs's js_chat_*: no unwrap/expect on user input, no
 * panicking paths (a Rust panic across a QuickJS C frame is UB). */

/// `__rlm_new(reqJson)` → `{"id":"7"}` | `{"error":"..."}`. Depth is 0 —
/// recursive nested episodes are managed by the JS layer in a later chunk.
unsafe extern "C" fn js_rlm_new(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let arg = if argc >= 1 {
        js_to_string(ctx, *argv)
    } else {
        None
    };
    match rlm_new(arg) {
        Ok(id) => {
            let obj = qjs::JS_NewObject(ctx);
            js_prop(ctx, obj, c"id", js_text(ctx, &id.to_string()));
            obj
        }
        Err(e) => error_value(ctx, &e),
    }
}

fn rlm_new(arg: Option<String>) -> Result<u64, String> {
    let Some(raw) = arg else {
        return Err("rlm: request JSON required".into());
    };
    let reqj: RequestJson = serde_json::from_str(&raw)
        .map_err(|e| format!("rlm: bad request JSON: {e}"))?;
    let req: RlmRequest = reqj.into();
    /* R-11 (RULES §1.2 prompt sovereignty): a developer system prompt rides
     * the request here and the episode emits it as its first system message
     * byte-for-byte. Cloned out before the move so the borrow does not
     * outlive `req`; the prompt is small and this runs once per episode. */
    let dev_system = if req.opts.system.trim().is_empty() {
        None
    } else {
        Some(req.opts.system.clone())
    };
    let ep = Episode::new_with_developer_system(req, 0, dev_system.as_deref())?;
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let boxed = Box::into_raw(Box::new(ep)) as usize;
    match registry().lock() {
        Ok(mut reg) => {
            reg.insert(id, boxed);
            Ok(id)
        }
        Err(_) => {
            // SAFETY: never inserted — reclaim and drop it here.
            drop(unsafe { Box::from_raw(boxed as *mut Episode) });
            Err("rlm: registry lock poisoned".into())
        }
    }
}

/// `__rlm_start(id)` → first action (always `messages`) | `{error}`.
unsafe extern "C" fn js_rlm_start(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let id = if argc >= 1 {
        js_to_string(ctx, *argv).unwrap_or_default()
    } else {
        String::new()
    };
    match with_episode(&id, |ep| {
        let a = ep.start();
        (a, ep.wants_trace())
    }) {
        Ok((a, trace)) => action_value(ctx, &a, trace),
        Err(e) => error_value(ctx, &e),
    }
}

/// `__rlm_step(id, reply)` — feed one model reply; → next action.
unsafe extern "C" fn js_rlm_step(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let id = if argc >= 1 {
        js_to_string(ctx, *argv).unwrap_or_default()
    } else {
        String::new()
    };
    let reply = if argc >= 2 {
        js_to_string(ctx, *argv.add(1)).unwrap_or_default()
    } else {
        String::new()
    };
    match with_episode(&id, |ep| {
        let a = ep.step(&reply);
        (a, ep.wants_trace())
    }) {
        Ok((a, trace)) => action_value(ctx, &a, trace),
        Err(e) => error_value(ctx, &e),
    }
}

/// `__rlm_feed_llm(id, answersJson)` — one answer per prompt of the last
/// `resolve_llm` action, in order; → next action.
unsafe extern "C" fn js_rlm_feed_llm(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let id = if argc >= 1 {
        js_to_string(ctx, *argv).unwrap_or_default()
    } else {
        String::new()
    };
    let arg_val = if argc >= 2 { *argv.add(1) } else { qjs::sofuu_js_undefined() };
    match js_string_list_arg(ctx, arg_val) {
        Err(e) => error_value(
            ctx,
            &format!("rlm: answers must be a string array: {e}"),
        ),
        Ok(answers) => match with_episode(&id, |ep| {
            let a = ep.feed_llm_answers(answers);
            (a, ep.wants_trace())
        }) {
            Ok((a, trace)) => action_value(ctx, &a, trace),
            Err(e) => error_value(ctx, &e),
        },
    }
}

/// `__rlm_feed_tools(id, resultsJson)` — one result string per call of
/// the last `resolve_tools` action, in order; → next action. Tool results
/// are plain strings (the agent tool path's normalized output), so there
/// is no parse beyond the outer array.
unsafe extern "C" fn js_rlm_feed_tools(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let id = if argc >= 1 {
        js_to_string(ctx, *argv).unwrap_or_default()
    } else {
        String::new()
    };
    let arg_val = if argc >= 2 { *argv.add(1) } else { qjs::sofuu_js_undefined() };
    match js_string_list_arg(ctx, arg_val) {
        Err(e) => error_value(
            ctx,
            &format!("rlm: tool results must be a string array: {e}"),
        ),
        Ok(results) => match with_episode(&id, |ep| {
            let a = ep.feed_tool_results(results);
            (a, ep.wants_trace())
        }) {
            Ok((a, trace)) => action_value(ctx, &a, trace),
            Err(e) => error_value(ctx, &e),
        },
    }
}

/// `__rlm_free(id)` → drops the episode (idempotent). The JS driver calls
/// this in a `finally` — episodes never leak.
unsafe extern "C" fn js_rlm_free(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let id = if argc >= 1 {
        js_to_string(ctx, *argv).unwrap_or_default()
    } else {
        String::new()
    };
    let id_num: Option<u64> = id.trim().parse().ok();
    let ptr = id_num.and_then(|n| registry().lock().ok().and_then(|mut reg| reg.remove(&n)));
    if let Some(p) = ptr {
        if p != 0 {
            // SAFETY: the pointer came from Box::into_raw in js_rlm_new and
            // is removed from the registry above, so this is the unique
            // owning reference; dropped on the engine thread that owns it.
            drop(unsafe { Box::from_raw(p as *mut Episode) });
        }
    }
    js_new_bool(ctx, ptr.is_some())
}

/// Like `bridge::js_to_string` but coerces (JS_ToCString semantics), so
/// numeric JS args arrive as their decimal string. Used by `__rlm_route`
/// and any numeric-accepting host fn.
unsafe fn js_arg_string(ctx: *mut JSContext, v: JSValueConst) -> String {
    // SAFETY: ctx live; v from this ctx; the returned pointer is freed
    // after copying (same contract as bridge::js_to_string).
    unsafe {
        let p = sofuu_ffi::bridge::sofuu_js_to_cstring(ctx, v);
        if p.is_null() {
            return String::new();
        }
        let s = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
        sofuu_ffi::bridge::sofuu_js_free_cstring(ctx, p);
        s
    }
}

/// `__rlm_route(ctxTokens, windowTokens, question)` → "rlm" | "plain".
/// Numeric args are coerced to their decimal string, then parsed.
unsafe extern "C" fn js_rlm_route(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let arg_str = |i: c_int| -> String {
        if i < argc {
            unsafe { js_arg_string(ctx, *argv.add(i as usize)) }
        } else {
            String::new()
        }
    };
    let ctx_tokens = arg_str(0).trim().parse::<i64>().unwrap_or(0).max(0) as usize;
    let win_tokens = arg_str(1).trim().parse::<i64>().unwrap_or(0).max(0) as usize;
    let question = arg_str(2);
    let route = router::route(ctx_tokens, win_tokens, &question);
    js_new_string(ctx, route.as_str())
}

/// `__rlm_log_route(jsonLine)` — append one decision to
/// ~/.sofuu/routing_log.jsonl. Never errors out loudly: logging must not
/// break a turn (missing HOME, unwritable dir → false).
unsafe extern "C" fn js_rlm_log_route(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let ok = if argc >= 1 {
        match js_to_string(ctx, *argv) {
            Some(raw) => rlm_log_route(&raw),
            None => false,
        }
    } else {
        false
    };
    js_new_bool(ctx, ok)
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct LogLine {
    ctx_tokens: usize,
    window_tokens: usize,
    question: String,
    route: String,
    latency_ms: Option<u64>,
    rlm_calls: Option<u32>,
}

fn rlm_log_route(raw: &str) -> bool {
    /* config_dir("") honors the embedded config_root (PLAN-HEADLESS H2.4). */
    let dir = PathBuf::from(crate::embed_config::config_dir(""));
    if std::fs::create_dir_all(&dir).is_err() {
        return false;
    }
    rlm_log_route_to(&dir.join("routing_log.jsonl"), raw)
}

fn rlm_log_route_to(path: &std::path::Path, raw: &str) -> bool {
    let Ok(line) = serde_json::from_str::<LogLine>(raw) else {
        return false;
    };
    let route = match line.route.as_str() {
        "rlm" => Route::Rlm,
        _ => Route::Plain,
    };
    router::log_decision_full(
        path,
        line.ctx_tokens,
        line.window_tokens,
        &line.question,
        route,
        line.latency_ms,
        line.rlm_calls,
    )
    .is_ok()
}

/* ── Engine seam (the only symbol engine.c knows) ──────────────── */

/// Called at the end of `engine_register_builtins` (engine.c, guarded by
/// SOFUU_RUST_CORE). Registers the `__rlm_*` globals, then evals the shipped
/// driver src/js/rlm.js, which installs `sofuu.rlm`.
///
/// # Safety
/// `ctx` must be the live QuickJS context of a SofuuEngine, called on the
/// engine thread during startup.
#[no_mangle]
pub unsafe extern "C" fn sofuu_rust_register_engine_js(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let ctx = ctx as *mut JSContext;
    /* MS3 diagnostic: SOFUU_BOOT_TRACE=1 reports each eager driver's
     * inflation+eval cost on stderr, so a cold-start regression is attributed
     * to a driver instead of guessed from the total. Off by default. */
    let boot_trace = std::env::var_os("SOFUU_BOOT_TRACE").is_some();
    macro_rules! timed_eval {
        ($src:expr, $bc:expr, $label:expr) => {{
            let t0 = std::time::Instant::now();
            crate::shipped::eval_shipped_with_bytecode(
                ctx as *mut c_void,
                $src,
                Some($bc),
                $label,
            );
            if boot_trace {
                eprintln!("[boot] {:<24} {:>7.3} ms", $label, t0.elapsed().as_secs_f64() * 1e3);
            }
        }};
    }
    // SAFETY: ctx is the engine's live context; all fns are 'static.
    unsafe {
        register_global_fn(ctx, "__rlm_new", js_rlm_new as JSCFunction);
        register_global_fn(ctx, "__rlm_start", js_rlm_start as JSCFunction);
        register_global_fn(ctx, "__rlm_step", js_rlm_step as JSCFunction);
        register_global_fn(ctx, "__rlm_feed_llm", js_rlm_feed_llm as JSCFunction);
        register_global_fn(ctx, "__rlm_feed_tools", js_rlm_feed_tools as JSCFunction);
        register_global_fn(ctx, "__rlm_free", js_rlm_free as JSCFunction);
        register_global_fn(ctx, "__rlm_route", js_rlm_route as JSCFunction);
        register_global_fn(ctx, "__rlm_log_route", js_rlm_log_route as JSCFunction);

        timed_eval!(driver_js(), crate::shipped::RLM_BC, "<rlm-driver>");

        // Shipped drivers beyond RLM (PLAN-AGENTS): the agent runtime
        // (sofuu.agent.define/run/…) and web search (sofuu.web.search/open).
        // Pure JS over the registered primitives — no host functions. The
        // seam runs after memory.rs registered sofuu.agent.create/prefetch,
        // and both drivers merge into the live namespace objects.
        // MS3.2: the agent runtime is deferred like the other heavy drivers.
        // `sofuu.agent` already exists (memory.rs registers create/prefetch),
        // so the lazy seam installs accessors on that live object instead of
        // replacing it; the first `sofuu.agent.run`/`.define`/... inflates the
        // bytecode and the driver merges into the same namespace. A bare
        // `sofuu eval "1+1"` therefore pays neither the 3.8 ms eval nor the
        // driver closure's live heap.
        timed_eval!(crate::shipped::STORAGE_JS, crate::shipped::STORAGE_BC, "<storage-driver>");
        // PLAN-AUTONOMOUS-REACTIVE-RUNTIME P1: operational state. After
        // storage (the commit discipline is shared) and before triggers.js,
        // which opens a state namespace at registration time.
        timed_eval!(crate::shipped::STATE_JS, crate::shipped::STATE_BC, "<state-driver>");
        // OBSERVABILITY-SPEC §4: the "sofuu logs" renderer. Last of the
        // shipped drivers, and pure JS over the sofuu.observability host
        // functions rt/observability.rs registers with the builtins - it
        // merges cli/renderRun into that object and never replaces it, so a
        // build without the backend still defines the command (which then
        // prints "no runs yet" instead of throwing).
        // MS3.1: the remaining drivers are no longer inflated/evaluated at
        // boot. `sofuu.<namespace>` now carries a getter that asks
        // `__sofuu_driver_load` for the bytecode on first touch, so a
        // `sofuu eval "1+1"` pays for rlm/agent/tools only.
        install_lazy_drivers(ctx);
        /* PLAN-ADAPTIVE-COORDINATOR L3: a QTSQ-free build has no in-process
         * `sofuu.memory`, so the portable W_BRAIN worker is the memory
         * backend. The shim installs the same open/remember/recall shape the
         * drivers already probe; the first access spawns the child. A QTSQ
         * build installs the same shim but `install()` still defaults to the
         * native brain; `SOFUU_BRAIN_WORKER=1` forces the worker. */
        #[cfg(unix)]
        {
            crate::rt::brain_binding::install(ctx)
        };
    }
}

/// MS3.1: inflate a lazy driver (and its dependencies) on demand.
///
/// # Safety
/// `ctx` must be the live engine context.
unsafe fn load_lazy_driver(ctx: *mut JSContext, key: &str) -> bool {
    let Some(driver) = crate::shipped::lazy_driver(key) else {
        return false;
    };
    for dep in driver.deps {
        // A dependency that is already eager (rlm/agent/web/tools/state)
        // has no lazy entry: it is present, so there is nothing to load.
        if crate::shipped::lazy_driver(dep).is_some() && !unsafe { load_lazy_driver(ctx, dep) } {
            return false;
        }
    }
    // SAFETY: ctx is the engine context and the driver payload is 'static.
    unsafe {
        crate::shipped::eval_shipped_with_bytecode(
            ctx as *mut c_void,
            driver.src,
            Some(driver.bc),
            driver.label,
        )
    };
    true
}

/// `__sofuu_driver_load(name) -> bool` — the host half of the lazy getters.
unsafe extern "C" fn js_driver_load(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::sofuu_js_undefined();
    }
    // SAFETY: argv[0] is a JSValueConst supplied by QuickJS.
    let key = match unsafe { js_to_string(ctx, *argv) } {
        Some(k) => k,
        None => return qjs::sofuu_js_undefined(),
    };
    let ok = unsafe { load_lazy_driver(ctx, &key) };
    // SAFETY: pure value constructor.
    unsafe { sofuu_ffi::bridge::js_new_bool(ctx, ok) }
}

/// `__sofuu_agent_extras_load() -> bool` — MS3: evaluate the optional half
/// of the agent driver (durable execution, OTel, workflows, eval harness).
///
/// agent.js installs forwarding wrappers and only calls this when an opt-in
/// asks for one of those surfaces, so a normal turn never pays for the
/// 42 KB extras module. The module merges into the live `sofuu.agent`
/// namespace; a failure leaves the wrappers in place and returns false, so
/// the caller gets a typed `E_CAP_MISSING` instead of a half-installed API.
unsafe extern "C" fn js_agent_extras_load(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    // SAFETY: ctx is the engine context and the payload is 'static.
    let ok = unsafe {
        crate::shipped::eval_shipped_with_bytecode(
            ctx as *mut c_void,
            crate::shipped::AGENT_EXTRAS_JS,
            Some(crate::shipped::AGENT_EXTRAS_BC),
            "<agent-extras>",
        )
    };
    // SAFETY: pure value constructor.
    unsafe { sofuu_ffi::bridge::js_new_bool(ctx, ok) }
}

/// `__sofuu_native_load(name) -> bool` — the host half of the MS3.3 lazy
/// native namespaces. These are not shipped JS drivers: they are Rust
/// registration functions whose namespaces (`sofuu.memory`/`.brain`,
/// `sofuu.sfs`/`.kaze`) cost 3-5 ms of QuickJS object/class construction plus
/// a JS eval, and a plain `sofuu eval` touches none of them.
unsafe extern "C" fn js_native_load(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 || argv.is_null() {
        return qjs::sofuu_js_undefined();
    }
    // SAFETY: argv[0] is a JSValueConst supplied by QuickJS.
    let key = match unsafe { js_to_string(ctx, *argv) } {
        Some(k) => k,
        None => return qjs::sofuu_js_undefined(),
    };
    let ok = match key.as_str() {
        "memory" => {
            // SAFETY: ctx is the live engine context.
            unsafe { crate::rt::memory::mod_memory_register(ctx) };
            true
        }
        "sfs" => {
            // SAFETY: ctx is the live engine context.
            unsafe { crate::domains::kaze::register_sfs(ctx) };
            true
        }
        _ => false,
    };
    // SAFETY: pure value constructor.
    unsafe { sofuu_ffi::bridge::js_new_bool(ctx, ok) }
}

/// Install the accessor bootstrap for MS3.1. The getters are ordinary JS
/// `Object.defineProperty` accessors over a tiny host loader, so the Rust
/// seam needs no QuickJS getter ABI of its own.
///
/// # Safety
/// `ctx` must be the live engine context.
unsafe fn install_lazy_drivers(ctx: *mut JSContext) {
    // SAFETY: ctx is live; the callee only stores 'static function pointers.
    unsafe {
        register_global_fn(ctx, "__sofuu_driver_load", js_driver_load as JSCFunction);
        register_global_fn(ctx, "__sofuu_native_load", js_native_load as JSCFunction);
        register_global_fn(ctx, "__sofuu_agent_extras_load", js_agent_extras_load as JSCFunction);
    }
    let mut props = String::new();
    for d in crate::shipped::LAZY_DRIVERS {
        if d.property == "agent" {
            /* The namespace object already exists; a whole-property getter
             * would discard the native create/prefetch half. */
            props.push_str("lazyAgent(\"agent\");");
        } else {
            props.push_str(&format!(
                "lazy({:?},{:?});",
                d.property, d.key
            ));
        }
    }
    // MS3.3: only a QTSQ-bearing build may defer `sofuu.memory`. Without
    // QTSQ the eager path installs typed-refusal stubs (fail-closed); a lazy
    // getter whose loader is a compiled-out no-op would turn those refusals
    // into `undefined` and break the capability contract.
    #[cfg(has_qtsq)]
    props.push_str("lazyNative(['memory', 'brain'], 'memory');");
    let script = format!(
        r#"(function(){{
  var S = globalThis.sofuu;
  if (!S || typeof __sofuu_driver_load !== 'function') return;
  /* The toolpack driver used to define sofuu.gc(); it is lazy now, so the
   * host-exposed turn-boundary reclaimer moves here — one tiny closure on
   * the always-present namespace instead of forcing 220 KB of tools open. */
  if (typeof S.gc !== 'function' && typeof __sofuu_gc === 'function') {{
    S.gc = function () {{ __sofuu_gc(); return {{ ok: true }}; }};
  }}
  function lazy(prop, key) {{
    var loaded = false, loading = false, value;
    try {{
      Object.defineProperty(S, prop, {{
        configurable: true,
        enumerable: true,
        get: function () {{
          /* Re-entrancy guard: every driver starts with a presence check
           * (`if (sofuu.ui && sofuu.ui._loaded) return;`), which would
           * otherwise call this getter again while its own bytecode is
           * still being evaluated. */
          if (loading) return value;
          if (!loaded) {{
            loading = true;
            var ok = __sofuu_driver_load(key);
            loading = false;
            loaded = ok === true;
            try {{ value = S[prop]; }} catch (e) {{ value = undefined; }}
          }}
          return value;
        }},
        set: function (v) {{ loaded = true; loading = false; value = v; }}
      }});
    }} catch (e) {{}}
  }}
  /* MS3.2: agent merges into a live object, so defer its METHODS instead of
   * replacing the namespace. The 64 names are the driver's export surface;
   * native create/prefetch are already data properties and are skipped. */
  /* MS3.3: native namespaces (`sofuu.memory`/`.brain`, `.sfs`/`.kaze`) load
   * through the same first-touch seam, but their loader is a Rust register
   * function. The capital-S `Sofuu` convenience object copies these at boot
   * (before this seam runs), so the load mirrors them there too. */
  function lazyNative(names, key) {{
    var loaded = false, loading = false, vals = Object.create(null);
    var C = globalThis.Sofuu;
    function ensure() {{
      if (loaded || loading) return;
      loading = true;
      for (var i = 0; i < names.length; i++) {{
        try {{ delete S[names[i]]; }} catch (e) {{}}
        if (C) {{ try {{ delete C[names[i]]; }} catch (e) {{}} }}
      }}
      var ok = __sofuu_native_load(key);
      loading = false;
      loaded = ok === true;
      for (var i = 0; i < names.length; i++) {{
        var v = S[names[i]];
        vals[names[i]] = v;
        if (C && v !== undefined) {{
          try {{
            Object.defineProperty(C, names[i], {{
              configurable: true, enumerable: true, writable: true, value: v
            }});
          }} catch (e) {{}}
        }}
      }}
    }}
    for (var i = 0; i < names.length; i++) {{
      (function (prop) {{
        var d = {{
          configurable: true,
          enumerable: true,
          get: function () {{ ensure(); return vals[prop]; }},
          set: function (v) {{ loaded = true; vals[prop] = v; }}
        }};
        try {{ Object.defineProperty(S, prop, d); }} catch (e) {{}}
        /* The zerocopy bridge registers `sofuu.memory` (alloc helpers) before
         * this seam, and the capital-S object copied that stale value at boot.
         * The accessor must cover both names or `Sofuu.memory` stays a 9-key
         * allocator object while `sofuu.memory` is the real namespace. */
        if (C) {{ try {{ Object.defineProperty(C, prop, d); }} catch (e) {{}} }}
      }})(names[i]);
    }}
  }}
  lazyNative(['kaze', 'sfs'], 'sfs');
  function lazyAgent(key) {{
    var agent = S.agent;
    if (!agent || typeof agent !== 'object') {{
      /* A codec-less build has no memory.rs to create the namespace before
       * this seam; create it so the agent driver still loads and its memory
       * calls reach the worker-backed `sofuu.memory` surface. */
      agent = {{}};
      try {{ S.agent = agent; }} catch (e) {{ return; }}
    }}
    var loading = false, loaded = false;
    function ensure() {{
      if (loaded || loading) return;
      loading = true;
      var ok = __sofuu_driver_load(key);
      loading = false;
      loaded = ok === true;
    }}
    var names = ['VERSION','CORE_PROMPT','_agents_loaded','_approvalAllows','_minifyToolSchema','_schemaCacheStats','_sinkEmit',
      'approvalStats','brainFor','buildWorkingSetManifest','cancel','canonicalUsage','classifyError','computeCompactTrigger','contextWindow',
      'createTUI','current','define','describe','drainEvents','effects','evalSuite',
      'getModelConfig','getPermissions','getProviderQuirks','getTrace','guard','handoff','handoffPlan','inspectMemory',
      'inspectModel','inspectSession','inspectTool','interact',
      'isTransientProviderError','joinEndpoint','list','loadDir','mapContext','maxOutputFor','mintApproval',
      'modelCaps','obsRunPath','onErrorMode','onEvent','otel','parseRetryAfter','pauseEvents','pendingApprovals',
      'pinProjectFact','prompts','pruneRuns','recordProviderQuirk','recoverTruncatedToolArgs','redact','register','rememberGist','remove',
      'renderTrace','requireParts','resolveApproval','resume','resumeEvents','routeBustsBudget',
      'routeFallbackCodes','routePlan','run','runEvents','runInfo','runMany','runs',
      'scoreCase','setEventSinkMode','setPermissions','sinkBackpressure','sinkStats','step','synthesize','timers','tui','update',
      'validateParts','validateWireResponse','workflow'];
    for (var i = 0; i < names.length; i++) {{
      (function (name) {{
        var d = Object.getOwnPropertyDescriptor(agent, name);
        if (d && !d.get) return; /* native create/prefetch or already eager */
        Object.defineProperty(agent, name, {{
          configurable: true,
          enumerable: true,
          get: function () {{
            ensure();
            var now = Object.getOwnPropertyDescriptor(agent, name);
            return (now && 'value' in now) ? now.value : undefined;
          }},
          set: function (v) {{
            Object.defineProperty(agent, name, {{
              configurable: true, enumerable: true, writable: true, value: v
            }});
          }}
        }});
      }})(names[i]);
    }}
  }}
  {props}
  /* FX-CORE-1: sofuu.mcp is eager (rt/mcp.rs), but the JS wrappers for
   * connect, serve and loadConfig are installed by the lazy tools driver.
   * Touching any of them must inflate tools once, the same way reading
   * sofuu.tools does. Capture whatever native value exists first, and let
   * the tools driver's assignment (setter) replace it with its wrapper while
   * inflation is still running; re-entrant reads during that load see the
   * captured value instead of recursing. */
  (function() {{
    var m = S.mcp;
    if (!m || typeof m !== 'object') return;
    function gate(name) {{
      var value = m[name], loaded = false;
      try {{
        Object.defineProperty(m, name, {{
          configurable: true, enumerable: true,
          get: function () {{
            if (!loaded) {{ loaded = true; try {{ S.tools; }} catch (e) {{}} }}
            return value;
          }},
          set: function (v) {{ loaded = true; value = v; }}
        }});
      }} catch (e) {{}}
    }}
    gate('connect');
    gate('serve');
    gate('loadConfig');
  }})();
}})();"#
    );
    crate::shipped::eval_shipped(ctx as *mut c_void, &script, "<lazy-drivers>");
}

/// Register the `__rlm_*` globals on a QuickJS context.
///
/// The shipped engine seam (`sofuu_rust_register_engine_js`) registers the
/// same set plus the JS drivers; this is the bare-primitive half, used by the
/// real-model coverage in `real_model.rs` to drive an episode through the
/// wire without the shipped driver.
#[cfg(test)]
pub(crate) fn register_primitives(ctx: *mut JSContext) {
    // SAFETY: ctx is the caller's live context; all fns are 'static.
    unsafe {
        register_global_fn(ctx, "__rlm_new", js_rlm_new as JSCFunction);
        register_global_fn(ctx, "__rlm_start", js_rlm_start as JSCFunction);
        register_global_fn(ctx, "__rlm_step", js_rlm_step as JSCFunction);
        register_global_fn(ctx, "__rlm_feed_llm", js_rlm_feed_llm as JSCFunction);
        register_global_fn(ctx, "__rlm_feed_tools", js_rlm_feed_tools as JSCFunction);
        register_global_fn(ctx, "__rlm_free", js_rlm_free as JSCFunction);
    }
}

/* ── Tests ───────────────────────────────────────────────────────── */

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ffi::qjs;

    /// The tests in this module are PURE wire-protocol checks (RULES §1.9
    /// static-data rule): the episode replies are fixed INPUTS to the
    /// deterministic action machine, not a simulated model. Nothing here
    /// executes a model and nothing here claims one ran — the coverage that
    /// needs a real backend lives in `real_model.rs`, which drives the same
    /// wire with replies from the shipped inference engine.

    #[test]
    fn request_json_maps_camelcase_opts() {
        let r: RlmRequest = serde_json::from_str::<RequestJson>(
            r#"{"context":"c","question":"q","opts":{"maxDepth":5,"maxLlmCalls":7,"maxWallMs":9000,"maxRounds":4,"chunkChars":800,"trace":true,"model":"m"}}"#,
        )
        .expect("parse")
        .into();
        assert_eq!(r.opts.max_depth, 5);
        assert_eq!(r.opts.max_llm_calls, 7);
        assert_eq!(r.opts.max_wall_ms, 9000);
        assert_eq!(r.opts.max_rounds, 4);
        assert_eq!(r.opts.chunk_chars, 800);
        assert!(r.opts.trace);
        assert_eq!(r.opts.model, "m");
        // Omitted opts keep the R1 defaults.
        let r2: RlmRequest = serde_json::from_str::<RequestJson>(
            r#"{"context":"c","question":"q"}"#,
        )
        .expect("parse")
        .into();
        assert_eq!(r2.opts.max_depth, 3);
        assert_eq!(r2.opts.max_llm_calls, 24);
        assert!(!r2.opts.trace);
    }

    #[test]
    fn malformed_new_returns_error_json() {
        assert!(rlm_new(None).unwrap_err().contains("JSON required"));
        let err = rlm_new(Some("not json".to_string())).unwrap_err();
        assert!(err.contains("bad request JSON"), "{err}");
    }

    /// Registry smoke test through a REAL QuickJS context: register the
    /// __rlm_* globals on a bare JS_NewContext, then drive an episode from
    /// JS and assert the action JSON round-trips. (QjsSandbox's ctx field is
    /// private, so the test builds its own context via the qjs bindings —
    /// the __rlm_* functions only need a valid ctx, not a sandbox.) The
    /// reply fed to the episode is a fixed input to the action machine; the
    /// real-model path is covered in `real_model.rs`.
    #[test]
    fn js_roundtrip_through_quickjs() {
        // SAFETY: single-threaded test; ctx/rt torn down at the end.
        unsafe {
            let rt = qjs::JS_NewRuntime();
            assert!(!rt.is_null());
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null());
            register_global_fn(ctx, "__rlm_new", js_rlm_new as JSCFunction);
            register_global_fn(ctx, "__rlm_start", js_rlm_start as JSCFunction);
            register_global_fn(ctx, "__rlm_step", js_rlm_step as JSCFunction);
            register_global_fn(ctx, "__rlm_feed_llm", js_rlm_feed_llm as JSCFunction);
            register_global_fn(ctx, "__rlm_feed_tools", js_rlm_feed_tools as JSCFunction);
            register_global_fn(ctx, "__rlm_free", js_rlm_free as JSCFunction);
            register_global_fn(ctx, "__rlm_route", js_rlm_route as JSCFunction);

            let script = r#"
(function() {
  var bad = __rlm_new('{');
  if (!bad.error) throw new Error('malformed must error');
  var created = __rlm_new(JSON.stringify({
    context: 'alpha beta gamma delta'.repeat(20), question: 'say hi', opts: { trace: true }
  }));
  if (!created.id) throw new Error('no id: ' + JSON.stringify(created));
  var a1 = __rlm_start(created.id);
  if (a1.kind !== 'messages') throw new Error('start kind: ' + a1.kind);
  if (a1.messages.length !== 2) throw new Error('want 2 messages, got ' + a1.messages.length);
  if (a1.messages[0].role !== 'system') throw new Error('first message not system');
  var a2 = __rlm_step(created.id, '```js\nfinal("all done")\n```');
  if (a2.kind !== 'done') throw new Error('step kind: ' + a2.kind);
  if (a2.result.answer !== 'all done') throw new Error('answer: ' + a2.result.answer);
  if (a2.result.rounds !== 1) throw new Error('rounds: ' + a2.result.rounds);
  if (!Array.isArray(a2.result.trace)) throw new Error('trace missing with trace:true');
  var kinds = a2.result.trace.map(function(e) { return e.kind; });
  if (kinds.indexOf('final') < 0) throw new Error('no final event: ' + kinds);
  if (__rlm_free(created.id) !== true) throw new Error('free');
  if (__rlm_free(created.id) !== false) throw new Error('double free must be false');
  var gone = __rlm_step(created.id, 'x');
  if (!gone.error) throw new Error('freed episode must error');
  if (__rlm_route(900, 1000, 'where is X') !== 'rlm') throw new Error('route rlm');
  if (__rlm_route(100, 1000, 'where is X') !== 'plain') throw new Error('route plain');
  return 'ok';
})()
            "#;
            // QuickJS's reader peeks past input_len in places — pass a
            // NUL-terminated buffer (same discipline as qjs_rt.rs's eval;
            // a bare str::as_ptr here parses GARBAGE past the end).
            let c_script = std::ffi::CString::new(script).unwrap_or_default();
            let r = qjs::JS_Eval(
                ctx,
                c_script.as_ptr(),
                script.len(),
                c"<rlm-jsapi-test>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            if qjs::is_exception(r) {
                let exc = qjs::JS_GetException(ctx);
                let p = qjs::sofuu_js_to_cstring(ctx, exc);
                let msg = if p.is_null() {
                    String::new()
                } else {
                    std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
                };
                if !p.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, p);
                }
                qjs::sofuu_js_free_value(ctx, exc);
                qjs::sofuu_js_free_value(ctx, r);
                qjs::JS_FreeContext(ctx);
                qjs::JS_FreeRuntime(rt);
                panic!("JS driver smoke threw: {msg}");
            }
            let ctp = qjs::CtxPtr::new(ctx);
            let out = qjs::value_to_string(ctp, r);
            qjs::sofuu_js_free_value(ctx, r);
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
            assert_eq!(out.as_deref(), Some("ok"));
        }
        // The JS freed its episode; the registry must be empty of high ids
        // only indirectly observable — assert via handle behavior already
        // covered above (double-free → false).
    }

    /// A4 full form through a REAL QuickJS context: tools in the request
    /// JSON → documented in the system prompt → snippet tool() call →
    /// resolve_tools action → feed → done with tool_calls accounted. The
    /// tool result fed back is a fixed input to the action machine — the
    /// host executor lives in the JS driver, not here.
    #[test]
    fn js_tools_roundtrip_through_quickjs() {
        // SAFETY: single-threaded test; ctx/rt torn down at the end.
        unsafe {
            let rt = qjs::JS_NewRuntime();
            assert!(!rt.is_null());
            let ctx = qjs::JS_NewContext(rt);
            assert!(!ctx.is_null());
            register_global_fn(ctx, "__rlm_new", js_rlm_new as JSCFunction);
            register_global_fn(ctx, "__rlm_start", js_rlm_start as JSCFunction);
            register_global_fn(ctx, "__rlm_step", js_rlm_step as JSCFunction);
            register_global_fn(ctx, "__rlm_feed_tools", js_rlm_feed_tools as JSCFunction);
            register_global_fn(ctx, "__rlm_free", js_rlm_free as JSCFunction);

            let script = r#"
(function() {
  var created = __rlm_new(JSON.stringify({
    context: 'filler text. '.repeat(50),
    question: 'use the tool',
    opts: { trace: true, tools: [
      { name: 'echo', description: 'echoes the message',
        parameters: { type: 'object', properties: { m: { type: 'string' } } } }
    ] }
  }));
  var a1 = __rlm_start(created.id);
  if (a1.messages[0].content.indexOf('- echo — echoes the message') < 0)
    throw new Error('tool not documented in system prompt');
  var a2 = __rlm_step(created.id,
    '```js\nvar r = tool("echo", { m: "hi" }); "got " + r\n```');
  if (a2.kind !== 'resolve_tools') throw new Error('kind: ' + a2.kind);
  if (a2.calls.length !== 1 || a2.calls[0].name !== 'echo')
    throw new Error('calls: ' + JSON.stringify(a2.calls));
  if (a2.calls[0].args.m !== 'hi') throw new Error('args: ' + JSON.stringify(a2.calls[0]));
  var a3 = __rlm_feed_tools(created.id, '["ECHOED"]');
  if (a3.kind !== 'messages') throw new Error('after feed: ' + a3.kind);
  var last = a3.messages[a3.messages.length - 1].content;
  if (last.indexOf('got ECHOED') < 0) throw new Error('result not in transcript: ' + last);
  var a4 = __rlm_step(created.id, '```js\nfinal("done")\n```');
  if (a4.kind !== 'done') throw new Error('kind: ' + a4.kind);
  if (a4.result.tool_calls !== 1) throw new Error('tool_calls: ' + a4.result.tool_calls);
  if (__rlm_free(created.id) !== true) throw new Error('free');
  return 'ok';
})()
            "#;
            let c_script = std::ffi::CString::new(script).unwrap_or_default();
            let r = qjs::JS_Eval(
                ctx,
                c_script.as_ptr(),
                script.len(),
                c"<rlm-jsapi-tools-test>".as_ptr(),
                qjs::JS_EVAL_TYPE_GLOBAL,
            );
            if qjs::is_exception(r) {
                let exc = qjs::JS_GetException(ctx);
                let p = qjs::sofuu_js_to_cstring(ctx, exc);
                let msg = if p.is_null() {
                    String::new()
                } else {
                    std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
                };
                if !p.is_null() {
                    qjs::sofuu_js_free_cstring(ctx, p);
                }
                qjs::sofuu_js_free_value(ctx, exc);
                qjs::sofuu_js_free_value(ctx, r);
                qjs::JS_FreeContext(ctx);
                qjs::JS_FreeRuntime(rt);
                panic!("JS tools roundtrip threw: {msg}");
            }
            let ctp = qjs::CtxPtr::new(ctx);
            let out = qjs::value_to_string(ctp, r);
            qjs::sofuu_js_free_value(ctx, r);
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
            assert_eq!(out.as_deref(), Some("ok"));
        }
    }

    #[test]
    fn trace_stripped_unless_opted_in() {
        // Build a done-action with and without trace to check the strip.
        let res = super::super::RlmResult {
            answer: "a".into(),
            calls: 0,
            tool_calls: 0,
            depth_reached: 0,
            rounds: 1,
            ms: 3,
            trace: vec![super::super::RlmEvent {
                kind: "final".into(),
                t: 1,
                repr: "a".into(),
            }],
            dropped_events: 0,
            stopped: None,
        };
        let with = done_result_value(&res, true);
        let without = done_result_value(&res, false);
        assert!(with.get("trace").is_some());
        assert!(without.get("trace").is_none(), "{without}");
        assert_eq!(without.get("answer").and_then(Value::as_str), Some("a"));
    }

    #[test]
    fn log_route_appends_via_router() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-rlm-jsapi-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("routing_log.jsonl");
        let _ = std::fs::remove_file(&path);

        assert!(!rlm_log_route_to(&path, "not json"));
        assert!(rlm_log_route_to(
            &path,
            r#"{"ctxTokens":5000,"windowTokens":8192,"question":"summarize all","route":"rlm","latencyMs":4100,"rlmCalls":9}"#
        ));
        let text = std::fs::read_to_string(&path).expect("log written");
        let v: serde_json::Value = serde_json::from_str(text.trim()).expect("valid jsonl");
        assert_eq!(v["route"], "rlm");
        assert_eq!(v["ctx_tokens"], 5000);
        assert_eq!(v["latency_ms"], 4100);
        assert_eq!(v["rlm_calls"], 9);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// G3.10 — credentials passed to the JS provider layer must never
    /// cross into Rust-carried strings: OptsJson drops unknown fields at
    /// the door, and the result trace + router JSONL are structurally
    /// incapable of holding them. This test guards the regression where a
    /// future api_key field lands in RlmOpts and leaks.
    #[test]
    fn api_credentials_never_reach_results_or_logs() {
        let raw = r#"{
            "context": "deploy memo: region eu-west, image 3.1",
            "question": "what region is mentioned?",
            "opts": {
                "provider": "openai",
                "model": "m",
                "api_key": "sk-DECOY-123",
                "base_url": "https://decoy.example/v1",
                "trace": true
            }
        }"#;
        let req: RlmRequest = serde_json::from_str::<RequestJson>(raw).expect("parse").into();
        let opts_dbg = format!("{:?}", req.opts);
        assert!(!opts_dbg.contains("sk-DECOY-123"), "opts carry the key: {opts_dbg}");
        assert!(!opts_dbg.contains("decoy.example"), "opts carry base_url: {opts_dbg}");

        // Drive a full episode over a fixed reply and serialize the result.
        let mut ep = Episode::new(req, 0).expect("episode");
        let result = ep.run(&mut |_msgs| "```js\nfinal(\"eu-west\")\n```".to_string());
        let ser = serde_json::to_string(&result).expect("serialize");
        assert!(!ser.contains("sk-DECOY-123"), "result leaks key: {ser}");
        assert!(!ser.contains("decoy.example"), "result leaks base_url: {ser}");

        // The router JSONL line for the same turn holds only schema fields.
        let dir = std::env::temp_dir()
            .join(format!("sofuu-rlm-redact-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("routing_log.jsonl");
        router::log_decision_full(&path, 42, 8192, "what region is mentioned?", Route::Rlm, Some(7), Some(0))
            .expect("log");
        let text = std::fs::read_to_string(&path).expect("read");
        assert!(!text.contains("sk-DECOY-123"), "log leaks key: {text}");
        assert!(!text.contains("decoy.example"), "log leaks base_url: {text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// R-11 wire contract (RULES §1.2 prompt sovereignty): `opts.system` is
    /// parsed off the __rlm_new JSON and preserved byte-for-byte in
    /// RlmOpts, and an absent field means "no developer prompt". This is the
    /// seam that used to swallow the prompt — the JS driver whitelists the
    /// opts it sends, and a missing field here silently produced an episode
    /// whose system turn was the protocol instead of the developer's prompt.
    #[test]
    fn developer_system_crosses_the_wire_byte_exact() {
        let dev = "AGENT=sovereign.  Line two.\n· unicode ✓";
        let raw = format!(
            r#"{{"context":"c","question":"q","opts":{{"system":{}}}}}"#,
            serde_json::to_string(dev).expect("escape")
        );
        let req: RlmRequest = serde_json::from_str::<RequestJson>(&raw).expect("parse").into();
        assert_eq!(req.opts.system, dev, "developer prompt must survive the wire");
        /* The episode accepts it (the composition itself — developer prompt
         * as the first system segment, protocol delimited behind it — is
         * asserted in episode.rs::developer_system_is_first_and_byte_exact,
         * which can see the transcript). */
        assert!(Episode::new_with_developer_system(req, 0, Some(dev)).is_ok());

        // Absent field = the pre-R-11 shape (protocol owns the system turn).
        let raw2 = r#"{"context":"c","question":"q","opts":{}}"#;
        let req2: RlmRequest = serde_json::from_str::<RequestJson>(raw2).expect("parse").into();
        assert!(req2.opts.system.is_empty());
    }

    /// PLAN-FIX-CLI-HELP-AND-DRIVER-WIRING: `sofuu.mcp` is registered eagerly,
    /// but `loadConfig` is only installed by the lazy tools driver. First touch
    /// of `sofuu.mcp.loadConfig` (without reading `sofuu.tools`) must inflate the
    /// driver once and yield the async loader.
    #[test]
    fn mcp_load_config_first_touch_inflates_tools() {
        let _guard = crate::rt::test_loop_lock();
        let rt = sofuu_ffi::SofuuRuntime::init().expect("runtime init");
        let rc = rt.eval_string(
            r#"(function () {
  var d = Object.getOwnPropertyDescriptor(sofuu, 'tools');
  if (!d || typeof d.get !== 'function') throw new Error('tools lazy getter missing');
  var fn = sofuu.mcp.loadConfig;
  if (typeof fn !== 'function') throw new Error('mcp.loadConfig is ' + typeof fn);
  if (!sofuu.tools || sofuu.tools._loaded !== true) throw new Error('tools driver not inflated');
  globalThis.__mcpCfg = null;
  fn({ path: '/nonexistent-mcp.json' }).then(
    function (c) { globalThis.__mcpCfg = c; },
    function (e) { globalThis.__mcpCfg = { err: String(e) }; });
})();"#,
            "<mcp-loadconfig>",
        );
        assert_eq!(rc, 0, "first touch of sofuu.mcp.loadConfig must not throw");
        rt.run_jobs();
        assert_eq!(
            rt.eval_string(
                "if (!globalThis.__mcpCfg) throw new Error('loadConfig promise did not settle');\
                 if (globalThis.__mcpCfg.err) throw new Error('loadConfig rejected: ' + globalThis.__mcpCfg.err);\
                 if (globalThis.__mcpCfg.ok !== true) throw new Error('unexpected cfg: ' + JSON.stringify(globalThis.__mcpCfg));",
                "<mcp-loadconfig-check>"
            ),
            0
        );
    }

    /// FX-CORE-1: the tools driver also replaces sofuu.mcp.connect; the lazy
    /// gate must inflate the driver on first touch and hand back the wrapper,
    /// while the driver itself still sees the captured native function during
    /// inflation.
    #[test]
    fn mcp_connect_first_touch_inflates_tools() {
        let _guard = crate::rt::test_loop_lock();
        let rt = sofuu_ffi::SofuuRuntime::init().expect("runtime init");
        let rc = rt.eval_string(
            r#"(function () {
  var d = Object.getOwnPropertyDescriptor(sofuu.mcp, 'connect');
  if (!d || typeof d.get !== 'function') throw new Error('mcp.connect lazy getter missing');
  if (sofuu.mcp.__paged === true) throw new Error('mcp.connect was already wrapped before first touch');
  var connect = sofuu.mcp.connect;
  if (typeof connect !== 'function') throw new Error('mcp.connect is ' + typeof connect);
  if (!sofuu.tools || sofuu.tools._loaded !== true) throw new Error('tools driver not inflated');
  if (sofuu.mcp.__paged !== true) throw new Error('mcp.connect wrapper was not installed');
  globalThis.__mcpConnect = null;
  connect({ transport: 'http' }).then(
    function () { globalThis.__mcpConnect = { ok: true }; },
    function (e) { globalThis.__mcpConnect = { err: String((e && e.message) || e) }; });
})();"#,
            "<mcp-connect>",
        );
        assert_eq!(rc, 0, "first touch of sofuu.mcp.connect must not throw");
        rt.run_jobs();
        assert_eq!(
            rt.eval_string(
                r#"if (!globalThis.__mcpConnect) throw new Error('connect promise did not settle');
if (globalThis.__mcpConnect.ok) throw new Error('http without a url must not succeed');
if (globalThis.__mcpConnect.err.indexOf('needs a url') < 0) throw new Error('unexpected reject: ' + globalThis.__mcpConnect.err);"#,
                "<mcp-connect-check>"
            ),
            0
        );
    }

    /// FX-CORE-1: same lazy gate for sofuu.mcp.serve. The wrapper is only
    /// visible because the driver was inflated by the getter.
    #[test]
    fn mcp_serve_first_touch_inflates_tools() {
        let _guard = crate::rt::test_loop_lock();
        let rt = sofuu_ffi::SofuuRuntime::init().expect("runtime init");
        let rc = rt.eval_string(
            r#"(function () {
  var d = Object.getOwnPropertyDescriptor(sofuu.mcp, 'serve');
  if (!d || typeof d.get !== 'function') throw new Error('mcp.serve lazy getter missing');
  if (sofuu.mcp.__serveWrapped === true) throw new Error('mcp.serve was already wrapped before first touch');
  var serve = sofuu.mcp.serve;
  if (typeof serve !== 'function') throw new Error('mcp.serve is ' + typeof serve);
  if (!sofuu.tools || sofuu.tools._loaded !== true) throw new Error('tools driver not inflated');
  if (sofuu.mcp.__serveWrapped !== true) throw new Error('mcp.serve wrapper was not installed');
  var srv = serve({ name: 'lazy-serve-test' });
  if (!srv || srv._isDirectServer !== true) throw new Error('serve did not return the wrapped server');
  if (srv._name !== 'lazy-serve-test') throw new Error('serve lost the requested name: ' + srv._name);
  if (typeof srv.tool !== 'function') throw new Error('wrapped server lost tool()');
})();"#,
            "<mcp-serve>",
        );
        assert_eq!(rc, 0, "first touch of sofuu.mcp.serve must not throw");
        rt.run_jobs();
    }
}
