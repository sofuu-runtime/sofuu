// crates/sofuu-core/src/frontend/transpile.rs
//
// Fast, streaming, zero-AST JSX and TypeScript transpiler in pure Rust.
// Converts JSX syntax:
//   `<div className="title">Hello {name}</div>`
// into standard function calls:
//   `h("div", {className: "title"}, "Hello ", (name))`
//
// Handles:
//   - Self-closing tags: `<input type="text" />` -> `h("input", {type: "text"})`
//   - Fragment tags: `<>...</>` -> `h(Fragment, null, ...)`
//   - Attribute expressions: `<button onClick={onClick} />` -> `h("button", {onClick: (onClick)})`
//   - Boolean attributes: `<button disabled />` -> `h("button", {disabled: true})`
//   - Spread attributes: `<div {...props} />` -> `h("div", {...props})`
//   - JSX inside template-literal interpolations: `` `{<B/>}` ``
//   - Statement-aware bare import rewrites (sofuu/ui, react, preact -> /_sofuu/ui.js)
//   - TypeScript type stripping via `crate::ts::strip`
//   - Structured errors (code / line / col / snippet / hint) and source map v3

use crate::ts;
use std::fmt;

/// A structured transpile failure. `line` and `col` are 1-based and point at
/// the offending token; `snippet` is the trimmed source line and `hint` says
/// what to fix. The older `transpile` API still returns a plain String, but
/// this type is available through `transpile_checked` / `transpile_with_map`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranspileError {
    pub code: String,
    pub message: String,
    pub line: usize,
    pub col: usize,
    pub snippet: String,
    pub hint: String,
}

impl fmt::Display for TranspileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} at line {}, col {}: {} (hint: {})",
            self.code, self.line, self.col, self.message, self.hint
        )
    }
}

impl std::error::Error for TranspileError {}

/// Result of `transpile_with_map`: the generated code plus a source map v3
/// JSON document (sources / sourcesContent / names / mappings) that maps
/// generated lines back to the original source.
#[derive(Debug, Clone)]
pub struct TranspileOutput {
    pub code: String,
    pub map: String,
}

/// Transpile a JSX or TSX source string into standard ES Module JavaScript.
/// Kept for backwards compatibility: errors are rendered as strings.
pub fn transpile(src: &str, is_ts: bool) -> Result<String, String> {
    transpile_checked(src, is_ts).map_err(|e| e.to_string())
}

/// Like `transpile`, but returns structured diagnostics with line / column,
/// the source snippet and a hint. This is the preferred API for tooling.
pub fn transpile_checked(src: &str, is_ts: bool) -> Result<String, TranspileError> {
    let (code, _) = transpile_pipeline(src, is_ts, false)?;
    Ok(code)
}

/// Like `transpile`, but also produces a source map v3 JSON document with
/// `sourcesContent` embedded. `source_name` is recorded in `file` / `sources`.
pub fn transpile_with_map(
    src: &str,
    is_ts: bool,
    source_name: &str,
) -> Result<TranspileOutput, TranspileError> {
    let (code, line_map) = transpile_pipeline(src, is_ts, true)?;
    let name = if source_name.is_empty() { "<input>" } else { source_name };
    Ok(TranspileOutput {
        code,
        map: source_map_json(name, src, &line_map),
    })
}

/// JSX + TypeScript only: converts JSX to `h()` calls and strips TS types
/// (when `is_ts`), but does **not** rewrite bare import specifiers and does
/// **not** inject the `/_sofuu/ui.js` runtime import. The bundler and module
/// loader use this entry point because they resolve imports themselves.
pub fn transpile_code(src: &str, is_ts: bool) -> Result<String, TranspileError> {
    check_typescript(src, is_ts)?;
    let mut t = JsxTranspiler::new(src);
    let mut code = t.transpile()?;
    if is_ts {
        code = ts::strip(&code);
    }
    Ok(code)
}

/// JSX → `h()` calls only: no bare-import rewriting and no `/_sofuu/ui.js`
/// import injection. The sandbox has no module system, so it installs its own
/// `h`/`Fragment` in the realm and evaluates the result as a script.
pub fn transpile_jsx_only(src: &str) -> Result<String, String> {
    let mut transpiler = JsxTranspiler::new(src);
    transpiler.transpile().map_err(|e| e.to_string())
}

/// Bindings introduced by static imports, as a tiny token walk. Used only to
/// avoid injecting duplicate `h`/`Fragment` imports when the source already
/// imports them (e.g. the ai-chat-app page imports `h` from sofuu/ui).
fn imported_jsx_helpers(src: &str) -> (bool, bool) {
    let b = src.as_bytes();
    let mut has_h = false;
    let mut has_fragment = false;
    let mut i = 0usize;
    while i < b.len() {
        // Skip comments, strings, templates and regex literals while looking
        // for the `import` keyword (rewrite_imports uses the same walk).
        if b[i] == b'\'' || b[i] == b'"' {
            i = skip_js_string(b, i);
            continue;
        }
        if b[i] == b'`' {
            i = skip_js_template(b, i);
            continue;
        }
        if b[i] == b'/' && i + 1 < b.len() {
            if b[i + 1] == b'/' {
                i += 2;
                while i < b.len() && b[i] != b'\n' { i += 1; }
                continue;
            }
            if b[i + 1] == b'*' {
                i = skip_block_comment(b, i);
                continue;
            }
            if regex_literal_start(b, i) {
                i = crate::bundler::skip_regex(b, i, b.len());
                continue;
            }
        }
        if i == 0 || !is_ident_byte(b[i - 1]) {
            if b[i..].starts_with(b"import") && (i + 6 == b.len() || !is_ident_byte(b[i + 6])) {
                if let Some((cs, ce)) = find_specifier_span(b, i + 6) {
                    let clause = src[i + 6..cs].trim();
                    if !clause.starts_with('\'') && !clause.starts_with('"') {
                        // Walk identifiers in the clause; a binding is the
                        // local name after `as` (or the bare name / default).
                        let cb = clause.as_bytes();
                        let mut j = 0usize;
                        let mut toks: Vec<&str> = Vec::new();
                        while j < cb.len() {
                            if cb[j] == b'{' || cb[j] == b'}' || cb[j] == b',' || cb[j] == b'*' {
                                toks.push(&clause[j..j + 1]);
                                j += 1;
                            } else if cb[j] == b'/' && j + 1 < cb.len() && cb[j + 1] == b'/' {
                                j += 2;
                                while j < cb.len() && cb[j] != b'\n' { j += 1; }
                            } else if cb[j] == b'/' && j + 1 < cb.len() && cb[j + 1] == b'*' {
                                j = skip_block_comment(cb, j).min(cb.len());
                            } else if is_ident_byte(cb[j]) && !cb[j].is_ascii_digit() {
                                let st = j;
                                while j < cb.len() && is_ident_byte(cb[j]) { j += 1; }
                                toks.push(&clause[st..j]);
                            } else {
                                j += 1;
                            }
                        }
                        // `import type` bindings disappear in TS stripping and
                        // do not supply a runtime helper.
                        let type_only = toks.first() == Some(&"type")
                            && toks.get(1).map(|t| *t != "as" && *t != ",").unwrap_or(false);
                        if !type_only {
                            let mut k = 0usize;
                            let mut in_braces = false;
                            let mut expect_local = false;
                            let mut default_seen = false;
                            while k < toks.len() {
                                let t = toks[k];
                                if t == "{" { in_braces = true; k += 1; continue; }
                                if t == "}" { in_braces = false; k += 1; continue; }
                                if t == "," { expect_local = false; k += 1; continue; }
                                if t == "*" { expect_local = true; k += 1; continue; }
                                if t == "as" { expect_local = true; k += 1; continue; }
                                if in_braces {
                                    // Each comma-delimited specifier binds its
                                    // last identifier (handles `a as b`).
                                    if k + 1 < toks.len() && toks[k + 1] == "as" && k + 2 < toks.len() {
                                        let local = toks[k + 2];
                                        if local == "h" { has_h = true; }
                                        if local == "Fragment" { has_fragment = true; }
                                        k += 3;
                                        continue;
                                    }
                                    if t == "type" { k += 1; continue; }
                                    if t == "h" { has_h = true; }
                                    if t == "Fragment" { has_fragment = true; }
                                    k += 1;
                                } else if expect_local {
                                    if t == "h" { has_h = true; }
                                    if t == "Fragment" { has_fragment = true; }
                                    expect_local = false;
                                    k += 1;
                                } else if !default_seen && t != "type" {
                                    if t == "h" { has_h = true; }
                                    if t == "Fragment" { has_fragment = true; }
                                    default_seen = true;
                                    k += 1;
                                } else {
                                    k += 1;
                                }
                            }
                        }
                    }
                    i = ce + 1;
                    continue;
                }
            }
        }
        let ch = src[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }
    (has_h, has_fragment)
}

/// Prepend the missing JSX runtime helper imports (`h`, `Fragment`) for the
/// module loader / bundler paths that resolve `sofuu/ui` themselves. Does not
/// duplicate bindings already imported by the source (e.g. the example page
/// imports `h` from sofuu/ui, so only `Fragment` is added when needed).
pub fn ensure_jsx_helpers(src: &str, specifier: &str) -> String {
    let (has_h, has_fragment) = imported_jsx_helpers(src);
    if has_h && has_fragment {
        return src.to_string();
    }
    let mut names = String::new();
    if !has_h { names.push_str("h"); }
    if !has_fragment {
        if !names.is_empty() { names.push_str(", "); }
        names.push_str("Fragment");
    }
    let mut out = String::with_capacity(src.len() + names.len() + specifier.len() + 30);
    out.push_str("import { ");
    out.push_str(&names);
    out.push_str(" } from \"");
    out.push_str(specifier);
    out.push_str("\";\n");
    out.push_str(src);
    out
}

/// Shared pipeline: statement-aware import rewrite → JSX → TS strip → h import
/// injection. When `want_map` is set, also returns a per-output-line source
/// line map (0-based line numbers in the input source; `None` = unmapped).
fn check_typescript(src: &str, enabled: bool) -> Result<(), TranspileError> {
    if enabled {
        if let Some((what, line, col)) = ts::unsupported_construct(src) {
            return Err(TranspileError {
                code: "E_INVALID".into(),
                message: format!("unsupported TypeScript {what}"),
                line,
                col,
                snippet: src.lines().nth(line - 1).unwrap_or_default().into(),
                hint: ts::UNSUPPORTED_HINT.into(),
            });
        }
    }
    Ok(())
}

fn transpile_pipeline(
    src: &str,
    is_ts: bool,
    want_map: bool,
) -> Result<(String, Vec<Option<u32>>), TranspileError> {
    check_typescript(src, is_ts)?;
    let rewritten = rewrite_imports(src);
    let mut transpiler = JsxTranspiler::new(&rewritten);
    transpiler.map = want_map;
    let mut code = transpiler.transpile()?;
    let marks = std::mem::take(&mut transpiler.marks);
    let has_jsx = transpiler.has_jsx;
    let mut line_map = if want_map {
        build_line_map(&code, &marks, &rewritten)
    } else {
        Vec::new()
    };

    if is_ts {
        let before = code.split('\n').count();
        code = ts::strip(&code);
        if want_map {
            let after = code.split('\n').count();
            if after != before {
                line_map.resize(after, None);
            }
        }
    }

    if has_jsx {
        let old_len = code.len();
        code = ensure_jsx_helpers(&code, "/_sofuu/ui.js");
        if want_map && code.len() != old_len {
            line_map.insert(0, None);
        }
    }

    Ok((code, line_map))
}

// ── Import rewriting ────────────────────────────────────────────────
//
// The old implementation used 24 blind String::replace calls, so an
// occurrence of "react" in a comment, an ordinary string or a template
// literal was rewritten too. This scanner only edits the specifier of
// import / export-from statements and literal dynamic imports.

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'$'
}

fn ui_import_alias(spec: &str) -> Option<&'static str> {
    match spec {
        "sofuu/ui" | "sofuu/ai" | "sofuu/router" | "sofuu/store" | "react" | "react-dom"
        | "react-dom/client" | "react/jsx-runtime" | "react/jsx-dev-runtime" | "preact"
        | "preact/hooks" | "swr" => Some("/_sofuu/ui.js"),
        _ => None,
    }
}

fn rewrite_imports(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c == b'\'' || c == b'"' {
            let e = skip_js_string(b, i);
            out.push_str(&src[i..e]);
            i = e;
            continue;
        }
        if c == b'`' {
            let e = skip_js_template(b, i);
            out.push_str(&src[i..e]);
            i = e;
            continue;
        }
        if c == b'/' && i + 1 < b.len() {
            if b[i + 1] == b'/' {
                let mut e = i + 2;
                while e < b.len() && b[e] != b'\n' {
                    e += 1;
                }
                out.push_str(&src[i..e]);
                i = e;
                continue;
            }
            if b[i + 1] == b'*' {
                let e = skip_block_comment(b, i);
                out.push_str(&src[i..e]);
                i = e;
                continue;
            }
            if regex_literal_start(b, i) {
                let e = crate::bundler::skip_regex(b, i, b.len());
                out.push_str(&src[i..e]);
                i = e;
                continue;
            }
        }

        let is_keyword = (i == 0 || !is_ident_byte(b[i - 1]))
            && ((b[i..].starts_with(b"import") && (i + 6 == b.len() || !is_ident_byte(b[i + 6])))
                || (b[i..].starts_with(b"export") && (i + 6 == b.len() || !is_ident_byte(b[i + 6]))));
        if is_keyword {
            let kw_end = i + 6;
            let mut p = kw_end;
            while p < b.len() && b[p].is_ascii_whitespace() {
                p += 1;
            }
            // Dynamic import("react") (quoted literal only).
            if b[i] == b'i'
                && p < b.len()
                && b[p] == b'('
            {
                let mut q = p + 1;
                while q < b.len() && b[q].is_ascii_whitespace() {
                    q += 1;
                }
                if q < b.len() && (b[q] == b'\'' || b[q] == b'"') {
                    let e = skip_js_string(b, q);
                    if e > q + 1 {
                        if let Some(rep) = ui_import_alias(&src[q + 1..e - 1]) {
                            out.push_str(&src[i..q + 1]);
                            out.push_str(rep);
                            out.push_str(&src[e - 1..e]);
                            i = e;
                            continue;
                        }
                    }
                }
            }
            if let Some((cs, ce)) = find_specifier_span(b, kw_end) {
                if let Some(rep) = ui_import_alias(&src[cs..ce]) {
                    out.push_str(&src[i..cs]);
                    out.push_str(rep);
                    out.push_str(&src[ce..ce + 1]);
                    i = ce + 1;
                    continue;
                }
            }
        }

        // Copy one UTF-8 character verbatim.
        let ch = src[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Starting just after `import` / `export`, locate the module specifier of a
/// static declaration: either an immediate string (side-effect import), or
/// the string after a top-level `from` keyword. Returns the byte range of the
/// content *inside* the quotes (without the quotes).
fn find_specifier_span(b: &[u8], mut p: usize) -> Option<(usize, usize)> {
    while p < b.len() && b[p].is_ascii_whitespace() {
        p += 1;
    }
    if p < b.len() && (b[p] == b'\'' || b[p] == b'"') {
        let e = skip_js_string(b, p);
        return if e > p + 1 { Some((p + 1, e - 1)) } else { None };
    }
    let mut depth = 0i32;
    while p < b.len() {
        let c = b[p];
        if c == b'\'' || c == b'"' {
            p = skip_js_string(b, p);
            continue;
        }
        if c == b'`' {
            p = skip_js_template(b, p);
            continue;
        }
        if c == b'/' && p + 1 < b.len() {
            if b[p + 1] == b'/' {
                p += 2;
                while p < b.len() && b[p] != b'\n' {
                    p += 1;
                }
                continue;
            }
            if b[p + 1] == b'*' {
                p = skip_block_comment(b, p);
                continue;
            }
            if regex_literal_start(b, p) {
                p = crate::bundler::skip_regex(b, p, b.len());
                continue;
            }
        }
        if c == b'{' || c == b'(' || c == b'[' {
            depth += 1;
            p += 1;
            continue;
        }
        if c == b'}' || c == b')' || c == b']' {
            depth -= 1;
            p += 1;
            continue;
        }
        if c == b';' && depth <= 0 {
            return None;
        }
        if depth == 0
            && c == b'f'
            && b[p..].starts_with(b"from")
            && (p == 0 || !is_ident_byte(b[p - 1]))
            && (p + 4 == b.len() || !is_ident_byte(b[p + 4]))
        {
            let mut q = p + 4;
            while q < b.len() && b[q].is_ascii_whitespace() {
                q += 1;
            }
            if q < b.len() && (b[q] == b'\'' || b[q] == b'"') {
                let e = skip_js_string(b, q);
                if e > q + 1 {
                    return Some((q + 1, e - 1));
                }
            }
            p += 4;
            continue;
        }
        p += 1;
    }
    None
}

// ── Shared JS scanning helpers ───────────────────────────────────────

/// True when §/§ at §i§ starts a regex literal. A §<§ immediately before the
/// slash is a JSX closing tag (</div>), never a regex, so those are excluded.
fn regex_literal_start(b: &[u8], i: usize) -> bool {
    !(i > 0 && b[i - 1] == b'<') && crate::bundler::is_regex_start(b, i, b.len())
}

fn skip_js_string(b: &[u8], mut i: usize) -> usize {
    let quote = b[i];
    i += 1;
    while i < b.len() {
        if b[i] == b'\\' {
            i += 2;
        } else if b[i] == quote {
            return i + 1;
        } else {
            i += 1;
        }
    }
    b.len()
}

fn skip_block_comment(b: &[u8], mut i: usize) -> usize {
    i += 2;
    while i + 1 < b.len() {
        if b[i] == b'*' && b[i + 1] == b'/' {
            return i + 2;
        }
        i += 1;
    }
    b.len()
}

/// Skip a template literal starting at the backtick, including nested ``{...}``
/// expressions whose braces may contain strings, comments, regexes or more
/// template literals.
fn skip_js_template(b: &[u8], mut i: usize) -> usize {
    i += 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'`' => return i + 1,
            b'$' if i + 1 < b.len() && b[i + 1] == b'{' => match scan_brace_block(b, i + 2) {
                Some(close) => i = close + 1,
                None => return b.len(),
            },
            _ => i += 1,
        }
    }
    b.len()
}

/// `i` is the byte just after an opening `{`. Returns the index of the matching
/// `}`, skipping strings, nested templates, comments and regex literals.
fn scan_brace_block(b: &[u8], mut i: usize) -> Option<usize> {
    let mut depth = 1usize;
    while i < b.len() {
        let c = b[i];
        if c == b'\'' || c == b'"' {
            i = skip_js_string(b, i);
            continue;
        }
        if c == b'`' {
            i = skip_js_template(b, i);
            continue;
        }
        if c == b'/' && i + 1 < b.len() {
            if b[i + 1] == b'/' {
                i += 2;
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b[i + 1] == b'*' {
                i = skip_block_comment(b, i);
                continue;
            }
            if regex_literal_start(b, i) {
                i = crate::bundler::skip_regex(b, i, b.len());
                continue;
            }
        }
        if c == b'{' {
            depth += 1;
        } else if c == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

// ── Source map helpers (v3, base64 VLQ) ─────────────────────────────

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn vlq(value: i64, out: &mut String) {
    let mut v = if value < 0 { ((-value) << 1) | 1 } else { value << 1 };
    loop {
        let mut digit = (v & 31) as u8;
        v >>= 5;
        if v > 0 {
            digit |= 32;
        }
        out.push(B64[digit as usize] as char);
        if v == 0 {
            break;
        }
    }
}

#[derive(Clone, Copy)]
struct Mark {
    out_start: usize,
    out_end: usize,
    src_start: usize,
    verbatim: bool,
}

/// One mapping segment per generated line at column 0, pointing at the source
/// line of the first source-derived mark that overlaps that line.
fn build_line_map(out: &str, marks: &[Mark], src: &str) -> Vec<Option<u32>> {
    let b = out.as_bytes();
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    loop {
        let mut end = start;
        while end < b.len() && b[end] != b'\n' {
            end += 1;
        }
        ranges.push((start, end));
        if end >= b.len() {
            break;
        }
        start = end + 1;
    }

    let mut line_ids = vec![0u32; src.len() + 1];
    let mut line = 0u32;
    for i in 0..src.len() {
        line_ids[i] = line;
        if src.as_bytes()[i] == b'\n' {
            line += 1;
        }
    }
    line_ids[src.len()] = line;

    let mut result = Vec::with_capacity(ranges.len());
    let mut mi = 0usize;
    for (s, e) in ranges {
        while mi < marks.len() && marks[mi].out_end <= s {
            mi += 1;
        }
        let limit = if e > s { e } else { s + 1 };
        let mut found = None;
        let mut k = mi;
        while k < marks.len() && marks[k].out_start < limit {
            let m = marks[k];
            if m.out_end > s {
                let src_off = if m.verbatim {
                    let within = if s > m.out_start { s - m.out_start } else { 0 };
                    (m.src_start + within).min(src.len())
                } else {
                    m.src_start.min(src.len())
                };
                found = Some(line_ids[src_off]);
                break;
            }
            k += 1;
        }
        result.push(found);
    }
    result
}

fn source_map_json(file: &str, src: &str, lines: &[Option<u32>]) -> String {
    let mut mappings = String::new();
    let mut prev_line: i64 = 0;
    for (i, entry) in lines.iter().enumerate() {
        if i > 0 {
            mappings.push(';');
        }
        if let Some(line) = entry {
            vlq(0, &mut mappings); // generated column
            vlq(0, &mut mappings); // source index
            vlq(*line as i64 - prev_line, &mut mappings);
            vlq(0, &mut mappings); // original column
            prev_line = *line as i64;
        }
    }
    let esc = |s: &str| serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    format!(
        "{{\"version\":3,\"file\":{},\"sources\":[{}],\"sourcesContent\":[{}],\"names\":[],\"mappings\":\"{}\"}}",
        esc(file),
        esc(file),
        esc(src),
        mappings
    )
}

fn transpile_error(
    origin: &str,
    at: usize,
    code: &str,
    message: impl Into<String>,
    hint: impl Into<String>,
) -> TranspileError {
    let mut at = at.min(origin.len());
    while at > 0 && !origin.is_char_boundary(at) {
        at -= 1;
    }
    let before = &origin.as_bytes()[..at];
    let line = before.iter().filter(|&&c| c == b'\n').count() + 1;
    let line_start = before.iter().rposition(|&c| c == b'\n').map(|p| p + 1).unwrap_or(0);
    let col = origin[line_start..at].chars().count() + 1;
    let snippet: String = origin
        .lines()
        .nth(line - 1)
        .unwrap_or("")
        .trim()
        .chars()
        .take(200)
        .collect();
    TranspileError {
        code: code.to_string(),
        message: message.into(),
        line,
        col,
        snippet,
        hint: hint.into(),
    }
}

fn attr_display(tag_repr: &str) -> String {
    if tag_repr == "Fragment" {
        "<>".to_string()
    } else if tag_repr.starts_with('"') {
        format!("<{}>", tag_repr.trim_matches('"'))
    } else {
        format!("<{}>", tag_repr)
    }
}

// ── JSX → h() transpiler ─────────────────────────────────────────────

struct JsxTranspiler<'a> {
    src: &'a str,
    origin: &'a str,
    origin_base: usize,
    bytes: &'a [u8],
    len: usize,
    pos: usize,
    has_jsx: bool,
    marks: Vec<Mark>,
    map: bool,
}

impl<'a> JsxTranspiler<'a> {
    fn new(src: &'a str) -> Self {
        Self::with_origin(src, src, 0)
    }

    fn with_origin(src: &'a str, origin: &'a str, origin_base: usize) -> Self {
        Self {
            src,
            origin,
            origin_base,
            bytes: src.as_bytes(),
            len: src.len(),
            pos: 0,
            has_jsx: false,
            marks: Vec::new(),
            map: false,
        }
    }

    fn err_at(
        &self,
        local: usize,
        code: &str,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> TranspileError {
        transpile_error(self.origin, self.origin_base + local, code, message, hint)
    }

    fn err_here(
        &self,
        code: &str,
        message: impl Into<String>,
        hint: impl Into<String>,
    ) -> TranspileError {
        self.err_at(self.pos, code, message, hint)
    }

    fn push_src(&mut self, out: &mut String, start: usize, end: usize) {
        if self.map && end > start {
            let len = end - start;
            if let Some(last) = self.marks.last_mut() {
                if last.verbatim
                    && last.out_end == out.len()
                    && last.src_start + (last.out_end - last.out_start) == start
                {
                    last.out_end += len;
                } else {
                    self.marks.push(Mark {
                        out_start: out.len(),
                        out_end: out.len() + len,
                        src_start: start,
                        verbatim: true,
                    });
                }
            } else {
                self.marks.push(Mark {
                    out_start: out.len(),
                    out_end: out.len() + len,
                    src_start: start,
                    verbatim: true,
                });
            }
        }
        out.push_str(self.slice_str(start, end));
    }

    fn push_generated(&mut self, out: &mut String, text: &str, src_start: usize) {
        if self.map && !text.is_empty() {
            self.marks.push(Mark {
                out_start: out.len(),
                out_end: out.len() + text.len(),
                src_start,
                verbatim: false,
            });
        }
        out.push_str(text);
    }

    fn transpile(&mut self) -> Result<String, TranspileError> {
        let mut out = String::with_capacity(self.len + 128);
        let mut last_sig = false;

        while self.pos < self.len {
            let c = self.bytes[self.pos];

            // ── Comments ──
            if c == b'/' && self.pos + 1 < self.len && self.bytes[self.pos + 1] == b'/' {
                let start = self.pos;
                self.pos += 2;
                while self.pos < self.len && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
                self.push_src(&mut out, start, self.pos);
                continue;
            }
            if c == b'/' && self.pos + 1 < self.len && self.bytes[self.pos + 1] == b'*' {
                let start = self.pos;
                self.pos = skip_block_comment(self.bytes, self.pos);
                self.push_src(&mut out, start, self.pos);
                continue;
            }

            // ── Strings ──
            if c == b'\'' || c == b'"' {
                let start = self.pos;
                self.pos = skip_js_string(self.bytes, self.pos);
                self.push_src(&mut out, start, self.pos);
                last_sig = true;
                continue;
            }

            // ── Template literals: transpile JSX inside ``{...}`` ──
            if c == b'`' {
                self.transpile_template(&mut out)?;
                last_sig = true;
                continue;
            }

            // ── Potential JSX Element or Fragment: `<` ──
            if c == b'<' && (!last_sig || self.is_jsx_context(&out)) {
                let next = if self.pos + 1 < self.len { self.bytes[self.pos + 1] } else { 0 };
                if next != b'<' && next != b'=' && next != b'!' {
                    let el_start = self.pos;
                    let jsx_out = self.parse_element()?;
                    self.push_generated(&mut out, &jsx_out, el_start);
                    self.has_jsx = true;
                    last_sig = true;
                    continue;
                }
            }

            // Whitespace runs are copied with a source mark for line mapping.
            if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
                let start = self.pos;
                while self.pos < self.len
                    && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
                {
                    self.pos += 1;
                }
                self.push_src(&mut out, start, self.pos);
                continue;
            }

            if c == b'(' || c == b'[' || c == b'{' || c == b'=' || c == b':' || c == b','
                || c == b';' || c == b'?' || c == b'&' || c == b'|'
            {
                last_sig = false;
            } else {
                last_sig = true;
            }

            if c < 128 {
                out.push(c as char);
                self.pos += 1;
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap_or(' ');
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }

        Ok(out)
    }

    /// Transpile a template literal, recursively transpiling JSX inside its
    /// ``{...}`` expressions while leaving all literal text untouched.
    fn transpile_template(&mut self, out: &mut String) -> Result<(), TranspileError> {
        out.push('`');
        self.pos += 1;
        let mut chunk = self.pos;
        while self.pos < self.len {
            let c = self.bytes[self.pos];
            if c == b'\\' {
                self.pos = (self.pos + 2).min(self.len);
                continue;
            }
            if c == b'`' {
                out.push_str(self.slice_str(chunk, self.pos + 1));
                self.pos += 1;
                return Ok(());
            }
            if c == b'$' && self.pos + 1 < self.len && self.bytes[self.pos + 1] == b'{' {
                out.push_str(self.slice_str(chunk, self.pos + 2));
                let expr_start = self.pos + 2;
                self.pos = expr_start;
                let expr = self.parse_balanced()?;
                let trimmed = expr.trim();
                if !trimmed.is_empty() {
                    let lead = expr.len() - expr.trim_start().len();
                    let mut child = JsxTranspiler::with_origin(
                        trimmed,
                        self.origin,
                        self.origin_base + expr_start + lead,
                    );
                    let jsx = child.transpile()?;
                    if child.has_jsx {
                        self.has_jsx = true;
                    }
                    out.push_str(&jsx);
                }
                out.push('}');
                chunk = self.pos;
                continue;
            }
            self.pos += 1;
        }
        out.push_str(self.slice_str(chunk, self.pos));
        Ok(())
    }

    fn is_jsx_context(&self, current_out: &str) -> bool {
        let trimmed = current_out.trim_end();
        if trimmed.is_empty() {
            return true;
        }
        let last_word = trimmed
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| !s.is_empty())
            .last()
            .unwrap_or("");
        matches!(last_word, "return" | "yield" | "default" | "case")
            || trimmed.ends_with('(')
            || trimmed.ends_with('[')
            || trimmed.ends_with('{')
            || trimmed.ends_with('=')
            || trimmed.ends_with('>') // e.g. `=>`
            || trimmed.ends_with(':')
            || trimmed.ends_with('?')
            || trimmed.ends_with('&')
            || trimmed.ends_with('|')
            || trimmed.ends_with(',')
            || trimmed.ends_with(';')
    }

    fn parse_element(&mut self) -> Result<String, TranspileError> {
        let el_start = self.pos;
        self.expect(b'<')?;
        self.skip_whitespace();

        // ── 1. Tag Name or Fragment ──
        let (tag_repr, is_fragment, tag_name_clean) =
            if self.pos < self.len && self.bytes[self.pos] == b'>' {
                self.pos += 1;
                ("Fragment".to_string(), true, String::new())
            } else {
                let tag_name = self.parse_tag_name()?;
                let repr = if tag_name.starts_with(|c: char| c.is_ascii_uppercase())
                    || tag_name.contains('.')
                {
                    tag_name.clone()
                } else {
                    format!("\"{}\"", tag_name)
                };
                (repr, false, tag_name)
            };
        let open_display = attr_display(&tag_repr);

        // ── 2. Attributes (if not fragment) ──
        let mut is_self_closing = false;
        let mut tag_closed = is_fragment;
        let attrs_obj = if !is_fragment {
            self.skip_whitespace();
            let mut attrs = Vec::new();

            while self.pos < self.len {
                if self.bytes[self.pos] == b'/'
                    && self.pos + 1 < self.len
                    && self.bytes[self.pos + 1] == b'>'
                {
                    self.pos += 2;
                    is_self_closing = true;
                    tag_closed = true;
                    break;
                }
                if self.bytes[self.pos] == b'>' {
                    self.pos += 1;
                    tag_closed = true;
                    break;
                }

                // Spread attribute: `{...props}`
                if self.bytes[self.pos] == b'{' {
                    self.pos += 1;
                    self.skip_whitespace();
                    if self.pos + 3 <= self.len && &self.bytes[self.pos..self.pos + 3] == b"..." {
                        self.pos += 3;
                        let expr = self.parse_balanced()?;
                        attrs.push(format!("...{}", expr.trim()));
                        self.skip_whitespace();
                        continue;
                    }
                }

                // Regular attribute: `name="val"` or `name={expr}` or boolean `name`
                let attr_name = self.parse_attr_name()?;
                self.skip_whitespace();
                let key_repr = format_attr_key(&attr_name);

                if self.pos < self.len && self.bytes[self.pos] == b'=' {
                    self.pos += 1;
                    self.skip_whitespace();
                    if self.pos < self.len
                        && (self.bytes[self.pos] == b'"' || self.bytes[self.pos] == b'\'')
                    {
                        let quote = self.bytes[self.pos];
                        self.pos += 1;
                        let val_start = self.pos;
                        while self.pos < self.len && self.bytes[self.pos] != quote {
                            if self.bytes[self.pos] == b'\\' {
                                self.pos += 2;
                                continue;
                            }
                            self.pos += 1;
                        }
                        let val = self.slice_str(val_start, self.pos);
                        if self.pos < self.len {
                            self.pos += 1;
                        }
                        attrs.push(format!("{}: \"{}\"", key_repr, escape_str(val)));
                    } else if self.pos < self.len && self.bytes[self.pos] == b'{' {
                        self.pos += 1;
                        let expr_start = self.pos;
                        let expr = self.parse_balanced()?;
                        let trimmed = expr.trim();
                        let lead = expr.len() - expr.trim_start().len();
                        let mut child = JsxTranspiler::with_origin(
                            trimmed,
                            self.origin,
                            self.origin_base + expr_start + lead,
                        );
                        let transpiled = child.transpile()?;
                        if child.has_jsx {
                            self.has_jsx = true;
                        }
                        attrs.push(format!("{}: ({})", key_repr, transpiled));
                    } else {
                        let found = if self.pos < self.len {
                            format!("'{}'", self.bytes[self.pos] as char)
                        } else {
                            "end of input".to_string()
                        };
                        return Err(self.err_here(
                            "E_JSX_ATTR_VALUE",
                            format!("unexpected {} in JSX attribute value", found),
                            "quote the value (attr=\"text\") or wrap a JS expression in braces (attr={expr})",
                        ));
                    }
                } else {
                    // Boolean attribute: `<button disabled />`
                    attrs.push(format!("{}: true", key_repr));
                }

                self.skip_whitespace();
            }

            if attrs.is_empty() {
                "null".to_string()
            } else {
                format!("{{{}}}", attrs.join(", "))
            }
        } else {
            "null".to_string()
        };

        if !tag_closed {
            return Err(self.err_at(
                el_start,
                "E_JSX_UNCLOSED",
                format!("unclosed JSX opening tag {}", open_display),
                "expected '>' or '/>' to finish the tag",
            ));
        }

        if is_self_closing {
            return Ok(format!("h({}, {})", tag_repr, attrs_obj));
        }

        // ── 3. Children ──
        let mut children = Vec::new();
        let mut closed = false;

        while self.pos < self.len {
            // Closing tag `</...>`
            if self.pos + 2 <= self.len && &self.bytes[self.pos..self.pos + 2] == b"</" {
                let close_start = self.pos;
                self.pos += 2;
                self.skip_whitespace();
                let close_name = if self.pos < self.len && self.bytes[self.pos] == b'>' {
                    self.pos += 1;
                    String::new()
                } else {
                    let name = self.parse_tag_name()?;
                    self.skip_whitespace();
                    if self.pos < self.len && self.bytes[self.pos] == b'>' {
                        self.pos += 1;
                    } else {
                        return Err(self.err_here(
                            "E_JSX_CLOSE",
                            "expected '>' to finish the JSX closing tag",
                            "close the tag text with '>'",
                        ));
                    }
                    name
                };

                if (is_fragment && close_name.is_empty())
                    || (!is_fragment && close_name == tag_name_clean)
                {
                    closed = true;
                    break;
                }

                let close_display = if close_name.is_empty() {
                    "</>".to_string()
                } else {
                    format!("</{}>", close_name)
                };
                let hint = if is_fragment {
                    "close the fragment with </>".to_string()
                } else {
                    format!(
                        "add </{}> before {} or remove the extra closing tag",
                        tag_name_clean, close_display
                    )
                };
                return Err(self.err_at(
                    close_start,
                    "E_JSX_MISMATCH",
                    format!(
                        "closing tag {} does not match opening {}",
                        close_display, open_display
                    ),
                    hint,
                ));
            }

            // Child JSX element
            if self.bytes[self.pos] == b'<' {
                let child = self.parse_element()?;
                children.push(child);
                continue;
            }

            // Child Expression container: `{expr}`
            if self.bytes[self.pos] == b'{' {
                self.pos += 1;
                let expr_start = self.pos;
                let expr = self.parse_balanced()?;
                let trimmed = expr.trim();
                if !trimmed.is_empty() {
                    // Ignore JSX comments like `{/* ... */}` or `{// ...}`
                    if (trimmed.starts_with("/*") && trimmed.ends_with("*/"))
                        || (trimmed.starts_with("//") && !trimmed.contains('\n'))
                    {
                        continue;
                    }
                    let lead = expr.len() - expr.trim_start().len();
                    let mut child = JsxTranspiler::with_origin(
                        trimmed,
                        self.origin,
                        self.origin_base + expr_start + lead,
                    );
                    let transpiled = child.transpile()?;
                    if child.has_jsx {
                        self.has_jsx = true;
                    }
                    let clean = transpiled.trim();
                    if !clean.is_empty() && clean != "()" {
                        children.push(format!("({})", clean));
                    }
                }
                continue;
            }

            // Child Text
            let text_start = self.pos;
            while self.pos < self.len
                && self.bytes[self.pos] != b'<'
                && self.bytes[self.pos] != b'{'
            {
                self.pos += 1;
            }
            let raw_text = self.slice_str(text_start, self.pos);
            let trimmed = raw_text.trim();
            if !trimmed.is_empty() {
                children.push(format!("\"{}\"", escape_str(trimmed)));
            }
        }

        if !closed {
            return Err(self.err_at(
                el_start,
                "E_JSX_UNCLOSED",
                format!(
                    "unclosed JSX element {}: missing closing tag",
                    open_display
                ),
                if is_fragment {
                    "add </> to close the fragment".to_string()
                } else {
                    format!("add </{}> to close this element", tag_name_clean)
                },
            ));
        }

        if children.is_empty() {
            Ok(format!("h({}, {})", tag_repr, attrs_obj))
        } else {
            Ok(format!("h({}, {}, {})", tag_repr, attrs_obj, children.join(", ")))
        }
    }

    fn slice_str(&self, start: usize, end: usize) -> &'a str {
        if start <= end && end <= self.len {
            std::str::from_utf8(&self.bytes[start..end]).unwrap_or("")
        } else {
            ""
        }
    }

    fn parse_tag_name(&mut self) -> Result<String, TranspileError> {
        let start = self.pos;
        while self.pos < self.len {
            let c = self.bytes[self.pos];
            if c.is_ascii_alphanumeric() || c == b'_' || c == b'$' || c == b'.' || c == b'-' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err_at(
                start,
                "E_JSX_TAG",
                "expected a JSX tag name or fragment",
                "use a tag like <div>, a component like <Card>, or a fragment <>...</>",
            ));
        }
        Ok(self.slice_str(start, self.pos).to_string())
    }

    fn parse_attr_name(&mut self) -> Result<String, TranspileError> {
        let start = self.pos;
        while self.pos < self.len {
            let c = self.bytes[self.pos];
            if c.is_ascii_alphanumeric()
                || c == b'_'
                || c == b'$'
                || c == b'-'
                || c == b':'
            {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err_at(
                start,
                "E_JSX_ATTR",
                "expected a JSX attribute name",
                "expected an attribute name, {…spread}, '>' or '/>' to finish the tag",
            ));
        }
        Ok(self.slice_str(start, self.pos).to_string())
    }

    /// `self.pos` must be just after the opening `{`. Returns the inner source
    /// text and leaves `self.pos` just after the matching `}`.
    fn parse_balanced(&mut self) -> Result<&'a str, TranspileError> {
        let start = self.pos;
        match scan_brace_block(self.bytes, self.pos) {
            Some(close) => {
                let text = self.slice_str(start, close);
                self.pos = close + 1;
                Ok(text)
            }
            None => Err(self.err_at(
                start,
                "E_JSX_EXPR",
                "unterminated JSX expression: missing closing '}'",
                "add the closing brace for this {…} expression",
            )),
        }
    }

    fn skip_whitespace(&mut self) {
        while self.pos < self.len {
            let c = self.bytes[self.pos];
            if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), TranspileError> {
        if self.pos < self.len && self.bytes[self.pos] == expected {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err_here(
                "E_JSX_SYNTAX",
                format!("expected '{}'", expected as char),
                "the JSX syntax is incomplete here",
            ))
        }
    }
}

fn escape_str(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn format_attr_key(name: &str) -> String {
    if name.contains('-') || name.contains(':') || name.contains('.') {
        format!("\"{}\"", name)
    } else {
        name.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transpile_simple_jsx() {
        let input = r#"
            export default function App() {
                return <div className="card"><h1>Hello world</h1></div>;
            }
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains(r#"h("div", {className: "card"}, h("h1", null, "Hello world"))"#));
        assert!(output.contains(r#"import { h, Fragment } from "/_sofuu/ui.js";"#));
    }

    #[test]
    fn test_transpile_multibyte_utf8_emoji() {
        let input = r#"
            export default function App() {
                return <h1>⚡ Sofuu In-Process AI Chat 🚀</h1>;
            }
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains(r#"h("h1", null, "⚡ Sofuu In-Process AI Chat 🚀")"#));
    }

    #[test]
    fn test_transpile_self_closing_and_expressions() {
        let input = r#"
            const el = <input type="text" value={name} disabled />;
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains(r#"h("input", {type: "text", value: (name), disabled: true})"#));
    }

    #[test]
    fn test_transpile_component_and_fragment() {
        let input = r#"
            return (
                <>
                    <Header title="AI Chat" />
                    <span>Welcome</span>
                </>
            );
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains("h(Fragment, null"));
        assert!(output.contains(r#"h(Header, {title: "AI Chat"})"#));
        assert!(output.contains(r#"h("span", null, "Welcome")"#));
    }

    #[test]
    fn test_transpile_typescript_stripping() {
        let input = r#"
            interface UserProps {
                name: string;
                age: number;
            }
            export function UserCard({ name, age }: UserProps) {
                return <div>{name}: {age}</div>;
            }
        "#;
        let output = transpile(input, true).unwrap();
        assert!(!output.contains("interface UserProps"));
        assert!(!output.contains(": UserProps"));
        assert!(output.contains(r#"h("div", null, (name), ":", (age))"#));
    }

    #[test]
    fn test_transpile_nested_jsx_in_expressions() {
        let input = r#"
            return (
                <main>
                    {items.length === 0 && (
                        <div className="empty">No items</div>
                    )}
                    {items.map(item => (
                        <div key={item.id}>
                            <strong>{item.title}</strong>
                        </div>
                    ))}
                </main>
            );
        "#;
        let output = transpile(input, false).unwrap();
        assert!(!output.contains("<div"));
        assert!(!output.contains("<strong"));
        assert!(output.contains(r#"h("main", null"#));
        assert!(output.contains(r#"h("div", {className: "empty"}, "No items")"#));
        assert!(output.contains(r#"h("strong", null, (item.title))"#));
    }

    #[test]
    fn test_rewrite_bare_imports() {
        let input = r#"
            import React, { useState, useQuery } from "react";
            import ReactDOM from "react-dom";
            import { createRoot } from "react-dom/client";
            import { useChat, ThinkingBlock } from "sofuu/ai";
            import { Link, useRouter } from "sofuu/router";
            import { createStore } from "sofuu/store";
            export default function Chat() { return <Link href="/"><div /></Link>; }
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains(r#"from "/_sofuu/ui.js""#));
        assert!(!output.contains(r#"from "react""#));
        assert!(!output.contains(r#"from "react-dom""#));
        assert!(!output.contains(r#"from "react-dom/client""#));
        assert!(!output.contains(r#"from "sofuu/ui""#));
        assert!(!output.contains(r#"from "sofuu/ai""#));
        assert!(!output.contains(r#"from "sofuu/router""#));
        assert!(!output.contains(r#"from "sofuu/store""#));
    }

    #[test]
    fn test_rewrite_multiline_imports() {
        let input = r#"
            import {
                useState,
                useEffect,
                useRef
            } from "sofuu/ui";
            export default function App() { return <div />; }
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains(r#"from "/_sofuu/ui.js""#));
        assert!(!output.contains(r#"from "sofuu/ui""#));
    }

    #[test]
    fn test_transpile_jsx_comment() {
        let input = r#"
            return (
                <div>
                    {/* This is a comment */}
                    <span>Hello</span>
                </div>
            );
        "#;
        let output = transpile(input, false).unwrap();
        assert!(!output.contains("()"));
        assert!(output.contains(r#"h("div", null, h("span", null, "Hello"))"#));
    }

    #[test]
    fn test_transpile_hyphenated_and_namespaced_attributes() {
        let input = r#"
            const el = <button data-testid="chat-btn" aria-label="Send" stroke-width="2" disabled />;
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains(r#""data-testid": "chat-btn""#));
        assert!(output.contains(r#""aria-label": "Send""#));
        assert!(output.contains(r#""stroke-width": "2""#));
        assert!(output.contains("disabled: true"));
    }

    // ── v2 regression tests ─────────────────────────────────────────

    #[test]
    fn test_template_literal_jsx_interpolation() {
        let input = "const msg = `Hello `{<b>{name}</b>} and `{other}`;";
        let output = transpile(input, false).unwrap();
        assert!(
            output.contains("`Hello `{h(\"b\", null, (name))} and `{other}`"),
            "{output}"
        );
        assert!(output.contains(r#"import { h, Fragment } from "/_sofuu/ui.js";"#));
    }

    #[test]
    fn test_template_literal_text_untouched() {
        let input = "const t = `<not-jsx> `{1 + 2}`;";
        let output = transpile(input, false).unwrap();
        assert!(output.contains("`<not-jsx> `{1 + 2}`"), "{output}");
        assert!(!output.contains("import { h, Fragment }"), "{output}");
    }

    #[test]
    fn test_import_rewrite_ignores_comments_and_strings() {
        let input = r#"
            // import x from "react";
            const a = "import x from 'react'";
            const b = 'from "sofuu/ui"';
            const c = `import { x } from "react"`;
            import { useState } from 'sofuu/ui';
            export { default as X } from "react-dom";
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains("// import x from \"react\";"), "{output}");
        assert!(output.contains(r#"const a = "import x from 'react'";"#), "{output}");
        assert!(output.contains(r#"const b = 'from "sofuu/ui"';"#), "{output}");
        assert!(output.contains("`import { x } from \"react\"`"), "{output}");
        assert!(output.contains("from '/_sofuu/ui.js'"), "{output}");
        assert!(output.contains(r#"export { default as X } from "/_sofuu/ui.js""#), "{output}");
    }

    #[test]
    fn test_import_rewrite_dynamic_and_supported_specifiers() {
        let input = r#"
            const a = import("react");
            const b = import("./local");
            import "sofuu/ui";
            import "./styles.css";
            export * from "@scope/pkg";
        "#;
        let output = transpile(input, false).unwrap();
        assert!(output.contains(r#"import("/_sofuu/ui.js")"#), "{output}");
        assert!(output.contains(r#"import("./local")"#), "{output}");
        assert!(output.contains(r#"import "/_sofuu/ui.js";"#), "{output}");
        assert!(output.contains(r#"import "./styles.css";"#), "{output}");
        assert!(output.contains(r#"export * from "@scope/pkg";"#), "{output}");
    }

    #[test]
    fn test_malformed_jsx_mismatch_structured_error() {
        let err = transpile_checked("const x = <div><span></div>;", false).unwrap_err();
        assert_eq!(err.code, "E_JSX_MISMATCH");
        assert_eq!(err.line, 1);
        assert_eq!(err.col, 22);
        assert!(err.message.contains("does not match"), "{}", err.message);
        assert!(err.hint.contains("</span>"), "{}", err.hint);
        assert!(err.snippet.contains("<div><span></div>"), "{}", err.snippet);
        assert!(err.to_string().contains("line 1"));
        assert!(err.to_string().contains("E_JSX_MISMATCH"));
    }

    #[test]
    fn test_unclosed_jsx_returns_error() {
        let err = transpile_checked("const x = <div>hello;", false).unwrap_err();
        assert_eq!(err.code, "E_JSX_UNCLOSED");
        assert!(err.message.contains("<div>"), "{}", err.message);
        assert!(!err.hint.is_empty());
        assert_eq!(err.line, 1);
    }

    #[test]
    fn test_unclosed_jsx_expression_returns_error() {
        let err = transpile_checked("const x = <div>{count</div>;", false).unwrap_err();
        assert_eq!(err.code, "E_JSX_EXPR");
        assert!(err.line >= 1);
    }

    #[test]
    fn test_jsx_error_reports_actual_line() {
        let src = "const a = 1;\nconst b = 2;\nreturn <div><span></div>;";
        let err = transpile_checked(src, false).unwrap_err();
        assert_eq!(err.code, "E_JSX_MISMATCH");
        assert_eq!(err.line, 3);
        assert!(err.snippet.starts_with("return <div>"), "{}", err.snippet);
    }

    #[test]
    fn test_transpile_code_has_no_import_rewrite_or_injection() {
        let src = "import { x } from 'react';\nexport default () => <div>{x}</div>;";
        let out = transpile_code(src, false).unwrap();
        assert!(out.contains("from 'react'"), "{out}");
        assert!(!out.contains("/_sofuu/ui.js"), "{out}");
        assert!(out.contains(r#"h("div", null, (x))"#), "{out}");
    }

    #[test]
    fn test_transpile_code_tsx() {
        let src = "interface P { x: number }\nconst A = (p: P) => <div>{p.x}</div>;";
        let out = transpile_code(src, true).unwrap();
        assert!(!out.contains("interface P"), "{out}");
        assert!(!out.contains(": P"), "{out}");
        assert!(out.contains(r#"h("div", null, (p.x))"#), "{out}");
    }

    #[test]
    fn test_source_map_v3() {
        let input = "const n = 1;\nexport default function App() {\n  return <div>Hi</div>;\n}\n";
        let out = transpile_with_map(input, false, "app.jsx").unwrap();
        let map: serde_json::Value = serde_json::from_str(&out.map).unwrap();
        assert_eq!(map["version"], 3);
        assert_eq!(map["sources"][0], "app.jsx");
        assert_eq!(map["sourcesContent"][0], input);
        assert_eq!(map["names"].as_array().unwrap().len(), 0);
        let code_lines: Vec<&str> = out.code.split('\n').collect();
        let idx = code_lines
            .iter()
            .position(|l| l.contains("h(\"div\""))
            .unwrap();
        let mapped = mapped_source_lines(map["mappings"].as_str().unwrap());
        assert_eq!(mapped.len(), code_lines.len());
        assert_eq!(mapped[idx], Some(2), "return <div> should map to input line 3");
        for line in &mapped {
            if let Some(l) = line {
                assert!(*l < 4, "mapped source line {l} is out of range");
            }
        }
    }

    #[test]
    fn test_source_map_multiline_jsx() {
        let input = "const a = 1;\nconst el = (\n  <section>\n    <h1>Hi</h1>\n  </section>\n);\n";
        let out = transpile_with_map(input, false, "src.jsx").unwrap();
        let map: serde_json::Value = serde_json::from_str(&out.map).unwrap();
        let code_lines: Vec<&str> = out.code.split('\n').collect();
        let idx = code_lines.iter().position(|l| l.contains("h(\"section\"")).unwrap();
        let mapped = mapped_source_lines(map["mappings"].as_str().unwrap());
        assert_eq!(mapped[idx], Some(2));
    }

    #[test]
    fn test_template_literal_with_nested_braces_and_strings() {
        let input = "const t = `x `{<div title={a ? \"}\" : b}>{(x) => <i>{x}</i>}</div>} y`;";
        let output = transpile(input, false).unwrap();
        assert!(output.contains("h(\"div\", {title: (a ? \"}\" : b)}, ((x) => h(\"i\", null, (x))))"), "{output}");
    }

    fn decode_vlq(s: &str) -> Vec<i64> {
        const B: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = Vec::new();
        let mut value: i64 = 0;
        let mut shift = 0;
        for &c in s.as_bytes() {
            let d = B.iter().position(|&b| b == c).unwrap() as i64;
            value |= (d & 31) << shift;
            if d & 32 != 0 {
                shift += 5;
            } else {
                let neg = (value & 1) == 1;
                out.push(if neg { -(value >> 1) } else { value >> 1 });
                value = 0;
                shift = 0;
            }
        }
        out
    }

    fn mapped_source_lines(map: &str) -> Vec<Option<i64>> {
        let mut prev_line = 0i64;
        let mut res = Vec::new();
        for line in map.split(';') {
            let mut got = None;
            for seg in line.split(',').filter(|s| !s.is_empty()) {
                let v = decode_vlq(seg);
                assert_eq!(v.len(), 4, "expected a 4-field segment, got {seg:?}");
                prev_line += v[2];
                if got.is_none() {
                    got = Some(prev_line);
                }
            }
            res.push(got);
        }
        res
    }

    #[test]
    fn test_jsx_helper_imports_do_not_duplicate_existing_bindings() {
        let src = "import { h, useState } from 'sofuu/ui';\nconst A = () => <div>{useState(1)}</div>;";
        let out = transpile(src, false).unwrap();
        assert!(out.contains("import { Fragment } from \"/_sofuu/ui.js\";"), "{out}");
        assert_eq!(out.matches("import { h,").count(), 1, "{out}");
        let both = "import { h, Fragment } from 'sofuu/ui';\nconst A = () => <><div/></>;";
        let out_both = transpile(both, false).unwrap();
        assert!(!out_both.contains("import { h, Fragment } from \"/_sofuu/ui.js\";\nimport"), "{out_both}");
        assert!(!out_both.starts_with("import { Fragment }"), "{out_both}");
        let only_state = "import { useState } from 'sofuu/ui';\nconst A = () => <div/>;";
        let out_state = transpile(only_state, false).unwrap();
        assert!(out_state.contains("import { h, Fragment } from \"/_sofuu/ui.js\";"), "{out_state}");
    }

    #[test]
    fn test_jsx_helper_detection_ignores_aliases_and_type_imports() {
        let aliased = "import { h as hh } from 'x';\nconst A = () => <div/>;";
        let out = ensure_jsx_helpers(aliased, "sofuu/ui");
        assert!(out.contains("import { h, Fragment } from \"sofuu/ui\";"), "{out}");
        let typed = "import type { h, Fragment } from 'x';\nconst A = () => <div/>;";
        let out_t = ensure_jsx_helpers(typed, "sofuu/ui");
        assert!(out_t.contains("import { h, Fragment } from \"sofuu/ui\";"), "{out_t}");
        let imports = "import { h as local_h, Fragment } from 'x';\n";
        let out_i = ensure_jsx_helpers(imports, "sofuu/ui");
        assert!(out_i.contains("import { h } from \"sofuu/ui\";"), "{out_i}");
        assert!(!out_i.contains("Fragment } from \"sofuu/ui\""), "{out_i}");
    }
}
