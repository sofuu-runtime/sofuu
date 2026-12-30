// rt/syntax.rs - Parse-only syntax gate for agent file edits.
//
// PLAN-AUTONOMOUS-AGENT-LOOP-AND-DRIVERS Phase 5. The edit tool must be
// able to validate a replacement candidate BEFORE it reaches disk:
//
//   sofuu.parse(code)                              -> classic script
//   sofuu.parse(code, { filename, module, ts })    -> same, with knobs
//
//   { ok: true,  mode: 'script' | 'module' }
//   { ok: false, mode, type: 'SyntaxError',
//     error: 'SyntaxError: unexpected token ...', line: 42 }
//
// This is QuickJS's own parser via JS_EVAL_FLAG_COMPILE_ONLY, so the
// verdict is exactly the one the runtime would reach if it later loaded
// the file - there is no second, drifting notion of "valid".
//
// Why not the obvious alternatives:
//   * eval / sofuu.sandbox.run - both EXECUTE the candidate. A gate that
//     runs the file it is validating can create files, open sockets or
//     hang on an infinite loop before it ever says no.
//   * new Function(src) - rejects legal ESM (import/export, top-level
//     await) and accepts top-level "return", i.e. wrong in both
//     directions.
//
// Modes. "module: true" compiles as an ES module; module compilation
// RESOLVES imports, so a module whose imports cannot be found fails here
// with a non-SyntaxError type. Callers MUST read "type" and treat that
// as "unverified", never as "broken" - a missing dependency is not a
// syntax error. The default classic-script mode resolves nothing and does
// no file IO. Module compilation uses a synthetic module name
// ("<sofuu-parse:...>") so a probe can never register itself in
// ctx->loaded_modules under a real specifier and shadow the file's own
// later import. The ESM loader (rt/engine.rs) recognises that prefix:
// relative imports are read from the real path the synthetic name carries
// but compiled under their synthetic name too, so the dependency check is
// real while the registry stays isolated.
//
// "ts: true" strips TypeScript type syntax first (crate::ts::strip keeps
// byte offsets and newlines, so reported line numbers stay accurate).
//
// Failure is reported as a value, never thrown: the call site is a tool
// that has to decide between "reject the edit" and "write anyway", and a
// throwing parser would make the no-verdict case indistinguishable from
// the broken-code case.

use std::ffi::{c_char, c_int, CString};

use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};

/// One compile-only attempt's outcome.
struct Attempt {
    ok: bool,
    /// Error class name (SyntaxError, ReferenceError, ...), empty on ok.
    name: String,
    /// "SyntaxError: unexpected token ..." (the value's own toString), empty on ok.
    message: String,
    /// 1-based line of the error, 0 when the parser did not report one.
    line: i32,
}

/// Read a JS value as a Rust string (empty when it is not convertible).
unsafe fn js_string(ctx: *mut JSContext, v: JSValueConst) -> String {
    let p = unsafe { qjs::sofuu_js_to_cstring(ctx, v) };
    if p.is_null() {
        return String::new();
    }
    let s = unsafe { std::ffi::CStr::from_ptr(p) }
        .to_string_lossy()
        .into_owned();
    unsafe { qjs::sofuu_js_free_cstring(ctx, p) };
    s
}

/// Read a boolean-ish property; missing/undefined reads as false.
unsafe fn opt_bool(ctx: *mut JSContext, obj: JSValueConst, key: *const c_char) -> bool {
    let v = unsafe { qjs::sofuu_js_get_property_str(ctx, obj, key) };
    let out = unsafe { qjs::JS_ToBool(ctx, v) } != 0;
    unsafe { qjs::sofuu_js_free_value(ctx, v) };
    out
}

/// Read a string property; None when absent or not a string.
unsafe fn opt_string(ctx: *mut JSContext, obj: JSValueConst, key: *const c_char) -> Option<String> {
    let v = unsafe { qjs::sofuu_js_get_property_str(ctx, obj, key) };
    let out = if unsafe { qjs::sofuu_js_is_string(v) } != 0 {
        Some(unsafe { js_string(ctx, v) })
    } else {
        None
    };
    unsafe { qjs::sofuu_js_free_value(ctx, v) };
    out
}

/// Set a string property, skipping values a C string cannot carry.
unsafe fn set_str(ctx: *mut JSContext, obj: JSValueConst, key: *const c_char, val: &str) {
    if let Ok(c_val) = CString::new(val) {
        let v = unsafe { qjs::sofuu_js_new_string(ctx, c_val.as_ptr()) };
        unsafe { qjs::sofuu_js_set_property_str(ctx, obj, key, v) };
    }
}

/// Compile "src" without executing it. Never runs a byte of user code.
unsafe fn compile_only(ctx: *mut JSContext, src: &str, filename: &str, module: bool) -> Attempt {
    let mut out = Attempt {
        ok: false,
        name: String::new(),
        message: String::new(),
        line: 0,
    };

    // The parser reports fileName/lineNumber only when it has a name, and
    // module probes are registered under it - hence the synthetic prefix.
    // The name must carry a directory: QuickJS's relative-import resolver
    // keeps only the part before the last '/', so a bare "file.js" would
    // drop the prefix from every import and send it to the npm loader.
    let label = if module {
        let rooted = if filename.contains('/') {
            filename.to_string()
        } else {
            format!("./{filename}")
        };
        format!("<sofuu-parse:{}>", rooted)
    } else {
        filename.to_string()
    };

    let (Ok(c_src), Ok(c_name)) = (CString::new(src), CString::new(label)) else {
        out.name = "Error".to_string();
        out.message = "Error: source or filename contains a NUL byte".to_string();
        return out;
    };

    let flags = if module {
        qjs::JS_EVAL_TYPE_MODULE
    } else {
        qjs::JS_EVAL_TYPE_GLOBAL
    } | qjs::JS_EVAL_FLAG_COMPILE_ONLY;

    // SAFETY: ctx is live on this thread; both CStrings outlive the call.
    let v = unsafe { qjs::JS_Eval(ctx, c_src.as_ptr(), src.len(), c_name.as_ptr(), flags) };
    if unsafe { qjs::sofuu_js_is_exception(v) } == 0 {
        // A compiled function (or module) object - drop it, we only wanted
        // the parser's verdict.
        unsafe { qjs::sofuu_js_free_value(ctx, v) };
        out.ok = true;
        return out;
    }
    unsafe { qjs::sofuu_js_free_value(ctx, v) };

    let exc = unsafe { qjs::JS_GetException(ctx) };
    out.message = unsafe { js_string(ctx, exc) };
    if let Some(n) = unsafe { opt_string(ctx, exc, c"name".as_ptr()) } {
        out.name = n;
    }
    let lv = unsafe { qjs::sofuu_js_get_property_str(ctx, exc, c"lineNumber".as_ptr()) };
    if unsafe { qjs::sofuu_js_is_number(lv) } != 0 {
        let mut line: i32 = 0;
        if unsafe { qjs::JS_ToInt32(ctx, &mut line, lv) } == 0 && line > 0 {
            out.line = line;
        }
    }
    unsafe { qjs::sofuu_js_free_value(ctx, lv) };
    unsafe { qjs::sofuu_js_free_value(ctx, exc) };

    if out.message.is_empty() {
        out.message = if out.name.is_empty() {
            "Error: parse failed".to_string()
        } else {
            format!("{}: parse failed", out.name)
        };
    }
    out
}

/// sofuu.parse(code[, opts]) - see the module header.
unsafe extern "C" fn js_parse(
    ctx: *mut JSContext,
    _this_val: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let code = if argc >= 1 && !argv.is_null() {
        unsafe { js_string(ctx, *argv) }
    } else {
        String::new()
    };

    let mut module = false;
    let mut ts = false;
    let mut filename = String::from("<parse>");
    if argc >= 2 && !argv.is_null() {
        let opts = unsafe { *argv.add(1) };
        if unsafe { qjs::sofuu_js_is_object(opts) } != 0 {
            module = unsafe { opt_bool(ctx, opts, c"module".as_ptr()) };
            ts = unsafe { opt_bool(ctx, opts, c"ts".as_ptr()) };
            if let Some(f) = unsafe { opt_string(ctx, opts, c"filename".as_ptr()) } {
                if !f.is_empty() {
                    filename = f;
                }
            }
        }
    }

    let src = if ts { crate::ts::strip(&code) } else { code };
    let verdict = unsafe { compile_only(ctx, &src, &filename, module) };

    let out = unsafe { qjs::sofuu_js_new_object(ctx) };
    unsafe {
        qjs::sofuu_js_set_property_str(
            ctx,
            out,
            c"ok".as_ptr(),
            qjs::sofuu_js_new_bool(ctx, verdict.ok as c_int),
        );
        set_str(
            ctx,
            out,
            c"mode".as_ptr(),
            if module { "module" } else { "script" },
        );
    }
    if !verdict.ok {
        unsafe {
            set_str(ctx, out, c"error".as_ptr(), &verdict.message);
            set_str(ctx, out, c"type".as_ptr(), &verdict.name);
            qjs::sofuu_js_set_property_str(
                ctx,
                out,
                c"line".as_ptr(),
                qjs::sofuu_js_new_int32(ctx, verdict.line),
            );
        }
    }
    out
}

// -- Module Registration ------------------------------------------

/// Pure-Rust lightweight symbol outline scanner (CLI-5) across Rust, JS/TS,
/// Swift, Python, Kaze, Go, and C/C++. Returns `{kind, name, line, end_line}`.
pub fn outline(src: &str, max_items: usize) -> Vec<serde_json::Value> {
    let lines: Vec<&str> = src.lines().collect();
    let mut items: Vec<(String, String, usize)> = Vec::new();
    for (idx, raw) in lines.iter().enumerate() {
        if items.len() >= max_items {
            break;
        }
        let line = raw.trim();
        if line.is_empty() || line.starts_with("//") || line.starts_with('#') || line.starts_with("/*") {
            continue;
        }
        let matched = extract_symbol(line);
        if let Some((kind, name)) = matched {
            items.push((kind.to_string(), name.to_string(), idx + 1));
        }
    }
    let mut out = Vec::with_capacity(items.len());
    for (pos, (kind, name, start)) in items.iter().enumerate() {
        let end = items
            .get(pos + 1)
            .map(|(_, _, next_start)| next_start.saturating_sub(1).max(*start))
            .unwrap_or_else(|| lines.len().max(*start));
        out.push(serde_json::json!({
            "kind": kind,
            "name": name,
            "line": start,
            "end_line": end,
        }));
    }
    out
}

fn take_ident(s: &str) -> Option<&str> {
    let s = s.trim_start();
    let end = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(s.len());
    if end == 0 {
        None
    } else {
        Some(&s[..end])
    }
}

fn extract_symbol(line: &str) -> Option<(&'static str, &str)> {
    // Strip common visibility/modifier prefixes.
    let mut s = line;
    for prefix in [
        "pub(crate) ", "pub(super) ", "pub ", "export default ", "export ",
        "async ", "default ", "static ", "unsafe ", "extern \"C\" ", "extern ",
        "private ", "public ", "internal ", "fileprivate ", "open ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
        }
    }
    for (kw, kind) in [
        ("fn ", "fn"),
        ("function* ", "fn"),
        ("function ", "fn"),
        ("func ", "fn"),
        ("def ", "fn"),
        ("action ", "action"),
        ("struct ", "struct"),
        ("enum ", "enum"),
        ("trait ", "trait"),
        ("interface ", "interface"),
        ("class ", "class"),
        ("impl ", "impl"),
        ("mod ", "mod"),
        ("type ", "type"),
        ("protocol ", "protocol"),
    ] {
        if let Some(rest) = s.strip_prefix(kw) {
            if let Some(name) = take_ident(rest) {
                if !matches!(name, "if" | "for" | "while" | "match" | "return") {
                    return Some((kind, name));
                }
            }
        }
    }
    None
}

unsafe extern "C" fn js_outline(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let src = if argc >= 1 && !argv.is_null() {
        unsafe { js_string(ctx, *argv) }
    } else {
        String::new()
    };
    let cap = 256usize;
    let items = outline(&src, cap);
    let json = serde_json::to_string(&items).unwrap_or_else(|_| "[]".into());
    match CString::new(json) {
        Ok(cs) => unsafe { qjs::sofuu_js_new_string(ctx, cs.as_ptr()) },
        Err(_) => unsafe { qjs::sofuu_js_new_string(ctx, c"[]".as_ptr()) },
    }
}

/// Install sofuu.parse on the engine's sofuu namespace.
///
/// # Safety
/// ctx must be a live QuickJS context on the engine thread.
pub unsafe fn mod_syntax_register(ctx: *mut JSContext) {
    let global = unsafe { qjs::sofuu_js_get_global_object(ctx) };
    let mut sofuu_obj = unsafe { qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr()) };
    if unsafe { qjs::is_undefined(sofuu_obj) } {
        sofuu_obj = unsafe { qjs::sofuu_js_new_object(ctx) };
        unsafe {
            qjs::sofuu_js_set_property_str(
                ctx,
                global,
                c"sofuu".as_ptr(),
                qjs::sofuu_js_dup_value(ctx, sofuu_obj),
            )
        };
    }

    let parse_fn = unsafe { qjs::sofuu_js_new_cfunction(ctx, js_parse, c"parse".as_ptr(), 2) };
    let outline_fn = unsafe { qjs::sofuu_js_new_cfunction(ctx, js_outline, c"outline".as_ptr(), 1) };
    unsafe { qjs::sofuu_js_set_property_str(ctx, parse_fn, c"outline".as_ptr(), outline_fn) };
    unsafe { qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"parse".as_ptr(), parse_fn) };

    unsafe { qjs::sofuu_js_free_value(ctx, sofuu_obj) };
    unsafe { qjs::sofuu_js_free_value(ctx, global) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outline_extracts_symbols_across_languages() {
        let src = r#"
pub async fn load_item(id: u32) {}
struct Config { a: u8 }
export function renderView() {}
def compute():
    pass
action main():
    return 1
"#;
        let out = outline(src, 32);
        let names: Vec<&str> = out.iter().filter_map(|v| v["name"].as_str()).collect();
        assert_eq!(names, vec!["load_item", "Config", "renderView", "compute", "main"]);
        assert!(out[0]["line"].as_u64().unwrap() < out[1]["line"].as_u64().unwrap());
    }
}
