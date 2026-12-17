//! Source transform: core transpile + specifier rewriting to absolute URLs,
//! plus a URL -> module provider used by dev SSR, API routes and build.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::config::LoadedConfig;
use crate::router::{self, ActionEntry, PageRoute, RouteTable};
use crate::util;

#[derive(Debug, Clone)]
pub struct TransformError {
    pub code: String,
    pub message: String,
}

impl TransformError {
    pub fn new(code: &str, message: impl Into<String>) -> Self {
        TransformError {
            code: code.to_string(),
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModuleResponse {
    pub code: String,
    pub content_type: String,
    pub is_js: bool,
    pub imports: Vec<String>,
}

const JS_CT: &str = "text/javascript; charset=utf-8";

/// Transform context: client modules (served to the browser / static build)
/// replace "use server" modules with RPC stubs; server modules (SSR, API
/// routes, middleware, action execution) keep the real implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModuleEnv {
    Client,
    Server,
}

fn is_id_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c == b'$'
}
fn is_id_cont(c: u8) -> bool {
    is_id_start(c) || c.is_ascii_digit()
}

fn skip_string(src: &[u8], mut pos: usize, len: usize) -> usize {
    let q = src[pos];
    pos += 1;
    while pos < len && src[pos] != q {
        if src[pos] == b'\\' {
            pos += 1;
        }
        pos += 1;
    }
    if pos < len {
        pos += 1;
    }
    pos
}

fn skip_template(src: &[u8], mut pos: usize, len: usize) -> usize {
    pos += 1;
    while pos < len && src[pos] != b'\x60' {
        if src[pos] == b'\\' {
            pos += 2;
            continue;
        }
        pos += 1;
    }
    if pos < len {
        pos += 1;
    }
    pos
}

fn skip_line_comment(src: &[u8], mut pos: usize, len: usize) -> usize {
    while pos < len && src[pos] != b'\n' {
        pos += 1;
    }
    pos
}

fn skip_block_comment(src: &[u8], mut pos: usize, len: usize) -> usize {
    pos += 2;
    while pos + 1 < len && !(src[pos] == b'*' && src[pos + 1] == b'/') {
        pos += 1;
    }
    if pos + 1 < len {
        pos += 2;
    }
    pos
}

fn is_regex_start(src: &[u8], pos: usize, len: usize) -> bool {
    if pos >= len || src[pos] != b'/' {
        return false;
    }
    if pos + 1 < len && (src[pos + 1] == b'/' || src[pos + 1] == b'*' || src[pos + 1] == b'=') {
        return false;
    }
    let mut k = pos;
    while k > 0 && (src[k - 1] == b' ' || src[k - 1] == b'\t') {
        k -= 1;
    }
    if k == 0 {
        return true;
    }
    let prev = src[k - 1];
    if matches!(
        prev,
        b'=' | b':'
            | b'('
            | b'['
            | b'{'
            | b','
            | b';'
            | b'!'
            | b'&'
            | b'|'
            | b'?'
            | b'+'
            | b'-'
            | b'*'
            | b'%'
            | b'^'
            | b'~'
            | b'<'
            | b'>'
            | b'\n'
            | b'\r'
    ) {
        return true;
    }
    let word_end = k;
    while k > 0 && is_id_cont(src[k - 1]) {
        k -= 1;
    }
    let word = &src[k..word_end];
    matches!(
        word,
        b"return"
            | b"throw"
            | b"case"
            | b"typeof"
            | b"void"
            | b"delete"
            | b"in"
            | b"of"
            | b"await"
            | b"yield"
            | b"else"
    )
}

fn skip_regex(src: &[u8], mut pos: usize, len: usize) -> usize {
    pos += 1;
    let mut in_class = false;
    while pos < len {
        let b = src[pos];
        if b == b'\\' {
            pos += if pos + 1 < len { 2 } else { 1 };
            continue;
        }
        if b == b'\n' || b == b'\r' {
            return pos;
        }
        if b == b'[' {
            in_class = true;
        } else if b == b']' && in_class {
            in_class = false;
        } else if b == b'/' && !in_class {
            pos += 1;
            while pos < len && src[pos].is_ascii_alphabetic() {
                pos += 1;
            }
            return pos;
        }
        pos += 1;
    }
    pos
}

fn skip_wsn(src: &[u8], mut pos: usize, len: usize) -> usize {
    while pos < len && (src[pos] as char).is_whitespace() {
        pos += 1;
    }
    pos
}

#[derive(Debug, Clone)]
pub struct SpecSpan {
    pub start: usize,
    pub end: usize,
    pub value: String,
}

fn decode_js_string(raw: &str) -> String {
    let mut out = String::new();
    let mut it = raw.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some('\'') => out.push('\''),
                Some('"') => out.push('"'),
                Some('0') => out.push('\0'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Find the span (including quotes) of a string literal starting at or after pos.
fn string_at(src: &[u8], pos: usize, len: usize) -> Option<SpecSpan> {
    if pos >= len {
        return None;
    }
    let q = src[pos];
    if q != b'"' && q != b'\'' {
        return None;
    }
    let end = skip_string(src, pos, len);
    if end <= pos + 1 {
        return None;
    }
    let raw = String::from_utf8_lossy(&src[pos + 1..end.saturating_sub(1)]).into_owned();
    Some(SpecSpan {
        start: pos,
        end,
        value: decode_js_string(&raw),
    })
}

fn scan_from_string(src: &[u8], mut pos: usize, len: usize) -> Option<SpecSpan> {
    while pos < len {
        let c = src[pos];
        if c == b'"' || c == b'\'' {
            return string_at(src, pos, len);
        }
        if c == b';' || c == b'=' {
            return None;
        }
        if c == b'/' && pos + 1 < len && src[pos + 1] == b'/' {
            pos = skip_line_comment(src, pos, len);
            continue;
        }
        if c == b'/' && pos + 1 < len && src[pos + 1] == b'*' {
            pos = skip_block_comment(src, pos, len);
            continue;
        }
        if is_id_start(c) {
            let start = pos;
            while pos < len && is_id_cont(src[pos]) {
                pos += 1;
            }
            if &src[start..pos] == b"from" {
                let after = skip_wsn(src, pos, len);
                if after < len && (src[after] == b'"' || src[after] == b'\'') {
                    return string_at(src, after, len);
                }
            }
            continue;
        }
        pos += 1;
    }
    None
}

/// Collect all static/dynamic import specifier spans in JS source.
pub fn scan_specifiers(src: &str) -> Vec<SpecSpan> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < len {
        let c = bytes[i];
        if c == b'"' || c == b'\'' {
            i = skip_string(bytes, i, len);
            continue;
        }
        if c == b'\x60' {
            i = skip_template(bytes, i, len);
            continue;
        }
        if c == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i = skip_line_comment(bytes, i, len);
            continue;
        }
        if c == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i = skip_block_comment(bytes, i, len);
            continue;
        }
        if c == b'/' && is_regex_start(bytes, i, len) {
            i = skip_regex(bytes, i, len);
            continue;
        }
        if is_id_start(c) && (i == 0 || !is_id_cont(bytes[i - 1])) {
            let start = i;
            while i < len && is_id_cont(bytes[i]) {
                i += 1;
            }
            let word = &bytes[start..i];
            if word == b"import" {
                let j = skip_wsn(bytes, i, len);
                if j < len && bytes[j] == b'(' {
                    let k = skip_wsn(bytes, j + 1, len);
                    if let Some(sp) = string_at(bytes, k, len) {
                        out.push(sp);
                        i = k;
                    }
                } else if j < len && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    if let Some(sp) = string_at(bytes, j, len) {
                        out.push(sp);
                        i = j;
                    }
                } else if j < len && bytes[j] != b'.' {
                    if let Some(sp) = scan_from_string(bytes, j, len) {
                        let st = sp.start;
                        out.push(sp);
                        i = st;
                    }
                }
            } else if word == b"export" {
                let j = skip_wsn(bytes, i, len);
                if j < len && (bytes[j] == b'*' || bytes[j] == b'{') {
                    if let Some(sp) = scan_from_string(bytes, j, len) {
                        let st = sp.start;
                        out.push(sp);
                        i = st;
                    }
                } else if j < len && bytes[j] == b'"' {
                    if let Some(sp) = string_at(bytes, j, len) {
                        out.push(sp);
                        i = j;
                    }
                }
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Specifier strings (decoded) of the source, in source order.
pub fn scan_import_specifiers(src: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for sp in scan_specifiers(src) {
        if seen.insert(sp.value.clone()) {
            out.push(sp.value);
        }
    }
    out
}

fn split_query(spec: &str) -> (&str, Option<&str>) {
    match spec.find('?') {
        Some(i) => (&spec[..i], Some(&spec[i + 1..])),
        None => (spec, None),
    }
}

fn is_asset_ext(ext: &str) -> bool {
    matches!(
        ext,
        "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "svg"
            | "ico"
            | "bmp"
            | "avif"
            | "mp4"
            | "webm"
            | "mp3"
            | "wav"
            | "ogg"
            | "woff"
            | "woff2"
            | "ttf"
            | "otf"
            | "eot"
            | "wasm"
            | "pdf"
    )
}

fn ext_of(path: &str) -> String {
    Path::new(path)
        .extension()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default()
}

fn try_resolve_file(root: &Path, url_path: &str) -> Option<PathBuf> {
    let rel = url_path.trim_start_matches('/');
    if rel.is_empty() || rel.contains("..") {
        return None;
    }
    let base = root.join(rel);
    if base.is_file() {
        return Some(base);
    }
    if base.is_dir() {
        for cand in [
            "index.tsx",
            "index.ts",
            "index.jsx",
            "index.js",
            "index.mjs",
            "index.json",
            "index.css",
        ] {
            let p = base.join(cand);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    if Path::new(rel).extension().is_none() {
        for ext in ["tsx", "ts", "jsx", "js", "mjs", "json", "css"] {
            let mut p = base.clone().into_os_string();
            p.push(".");
            p.push(ext);
            let p = PathBuf::from(p);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Append the query implied by an import kind (css/json/asset) when the user did
/// not specify one explicitly. Returns full URL (path + optional query).
fn with_import_query(path_url: &str, query: Option<&str>) -> String {
    if let Some(q) = query {
        if !q.is_empty() {
            return format!("{}?{}", path_url, q);
        }
    }
    let ext = ext_of(path_url);
    if ext == "css" || ext == "json" {
        format!("{}?import", path_url)
    } else if is_asset_ext(&ext) {
        format!("{}?url", path_url)
    } else {
        path_url.to_string()
    }
}

pub fn missing_url(spec: &str, from: &str) -> String {
    format!(
        "/_sofuu/missing?spec={}&from={}",
        crate::util::percent_encode_path(spec),
        crate::util::percent_encode_path(from)
    )
}

fn resolve_specifier(cfg: &LoadedConfig, importer_url: &str, spec: &str) -> String {
    let (raw_path, query) = split_query(spec);
    if raw_path.starts_with("/_sofuu/") {
        return spec.to_string();
    }
    if raw_path.is_empty() {
        return missing_url(spec, importer_url);
    }
    // Alias first (tsconfig paths / config aliases).
    if let Some(alias_path) = cfg.resolve_alias(raw_path) {
        let norm = util::normalize_url_path(&alias_path);
        if let Some(file) = try_resolve_file(&cfg.root, &norm) {
            if let Some(u) = cfg.relative_url(&file) {
                return with_import_query(&u, query);
            }
        }
        return missing_url(spec, importer_url);
    }
    let is_relative = raw_path.starts_with("./")
        || raw_path.starts_with("../")
        || raw_path == "."
        || raw_path == "..";
    if is_relative || raw_path.starts_with('/') {
        let combined = if raw_path.starts_with('/') {
            raw_path.to_string()
        } else {
            let importer_path = importer_url.split('?').next().unwrap_or("/");
            let dir = match importer_path.rfind('/') {
                Some(i) => &importer_path[..i],
                None => "/",
            };
            format!("{}/{}", dir, raw_path)
        };
        let norm = util::normalize_url_path(&combined);
        if let Some(file) = try_resolve_file(&cfg.root, &norm) {
            if let Some(u) = cfg.relative_url(&file) {
                return with_import_query(&u, query);
            }
        }
        return missing_url(spec, importer_url);
    }
    // Bare specifier: built-in UI libraries are already rewritten by core transpile,
    // but alias them defensively; everything else is prebundled on demand.
    if matches!(
        raw_path,
        "react"
            | "react-dom"
            | "react-dom/client"
            | "react/jsx-runtime"
            | "react/jsx-dev-runtime"
            | "preact"
            | "preact/hooks"
            | "preact/compat"
            | "swr"
            | "sofuu"
            | "sofuu/ui"
            | "sofuu/react"
            | "sofuu/ai"
            | "sofuu/router"
            | "sofuu/store"
    ) {
        return "/_sofuu/ui.js".to_string();
    }
    if raw_path.starts_with("node:")
        || matches!(
            raw_path,
            "fs" | "path"
                | "os"
                | "crypto"
                | "url"
                | "http"
                | "https"
                | "stream"
                | "buffer"
                | "events"
                | "util"
                | "zlib"
                | "child_process"
        )
    {
        return format!(
            "/_sofuu/builtin/{}.js",
            raw_path.replace(':', "~").replace('/', "~")
        );
    }
    crate::deps::dep_url_for(cfg, raw_path)
}

pub fn rewrite_specifiers(
    cfg: &LoadedConfig,
    importer_url: &str,
    code: &str,
) -> (String, Vec<String>) {
    let spans = scan_specifiers(code);
    if spans.is_empty() {
        return (code.to_string(), Vec::new());
    }
    let mut out = String::with_capacity(code.len() + 64);
    let mut last = 0usize;
    let mut imports = Vec::new();
    let mut seen = HashSet::new();
    for sp in spans {
        if sp.start < last {
            continue;
        }
        out.push_str(&code[last..sp.start]);
        let resolved = resolve_specifier(cfg, importer_url, &sp.value);
        if seen.insert(resolved.clone()) {
            imports.push(resolved.clone());
        }
        out.push_str(&util::js_string_literal(&resolved));
        last = sp.end;
    }
    out.push_str(&code[last..]);
    (out, imports)
}

/// Client-facing stub for a top-level "use server" module: no server code
/// or secrets reach the browser; named exports become POST RPC calls.
fn server_action_stub(url: &str, src: &str) -> ModuleResponse {
    let mut code = String::from("// Generated client RPC stubs for a \"use server\" module.\nimport { serverAction as __sofuuServerAction } from \"/_sofuu/ui.js\";\n");
    let names = router::exported_names(src);
    for name in &names {
        let id = router::action_id(url, name);
        code.push_str(&format!(
            "export const {} = __sofuuServerAction({});\n",
            name,
            util::js_string_literal(&id)
        ));
    }
    if names.is_empty() {
        code.push_str("export {};\n");
    }
    ModuleResponse {
        code,
        content_type: JS_CT.to_string(),
        is_js: true,
        imports: vec!["/_sofuu/ui.js".to_string()],
    }
}

/// Transform one JS/TS source file (already read) into a browser/SSR module.
pub fn transform_source(
    cfg: &LoadedConfig,
    url: &str,
    file: &Path,
    src: &str,
) -> Result<ModuleResponse, TransformError> {
    transform_source_env(cfg, url, file, src, ModuleEnv::Client)
}

pub fn transform_source_env(
    cfg: &LoadedConfig,
    url: &str,
    file: &Path,
    src: &str,
    env: ModuleEnv,
) -> Result<ModuleResponse, TransformError> {
    if env == ModuleEnv::Client && router::has_use_server_directive(src) {
        return Ok(server_action_stub(url, src));
    }
    let ext = file
        .extension()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let is_ts = matches!(ext.as_str(), "ts" | "tsx" | "mts" | "cts");
    let out =
        sofuu_core::frontend::transpile::transpile_with_map(src, is_ts, url).map_err(|e| {
            TransformError::new(
                &e.code,
                format!(
                    "{} ({}:{}:{}){}{}",
                    e.message,
                    url,
                    e.line,
                    e.col,
                    if e.hint.is_empty() {
                        String::new()
                    } else {
                        format!(" hint: {}", e.hint)
                    },
                    if e.snippet.is_empty() {
                        String::new()
                    } else {
                        format!("\n{}", e.snippet)
                    },
                ),
            )
        })?;
    let (mut code, imports) = rewrite_specifiers(cfg, url, &out.code);
    // V3 source map: inline data URL so the browser maps transpiled JSX/TS
    // errors and stack frames back to the original source lines in dev and
    // build chunks (line-level mappings + embedded sourcesContent).
    if !out.map.is_empty() {
        code.push_str("\n//# sourceMappingURL=data:application/json;base64,");
        code.push_str(&util::base64_encode(out.map.as_bytes()));
        code.push('\n');
    }
    Ok(ModuleResponse {
        code,
        content_type: JS_CT.to_string(),
        is_js: true,
        imports,
    })
}

fn css_module_rewrite(css: &str, url: &str) -> (String, BTreeMap<String, String>) {
    let bytes = css.as_bytes();
    let mut names: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i = skip_block_comment(bytes, i, bytes.len());
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            i = skip_string(bytes, i, bytes.len());
            continue;
        }
        if bytes[i] == b'.'
            && i + 1 < bytes.len()
            && is_id_start(bytes[i + 1])
            && (i == 0 || !is_id_cont(bytes[i - 1]))
        {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && (is_id_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            let name = &css[start..j];
            if !name.is_empty() && !names.iter().any(|n| n == name) {
                names.push(name.to_string());
            }
            i = j;
            continue;
        }
        i += 1;
    }
    let mut map = BTreeMap::new();
    for n in &names {
        let h = util::short_hash(&format!("{}:{}", url, n));
        map.insert(n.clone(), format!("{}_{}", n, &h[..6]));
    }
    // Replace .name occurrences with .hashed.
    let mut out = String::with_capacity(css.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            let e = skip_block_comment(bytes, i, bytes.len());
            out.push_str(&css[i..e]);
            i = e;
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let e = skip_string(bytes, i, bytes.len());
            out.push_str(&css[i..e]);
            i = e;
            continue;
        }
        if bytes[i] == b'.' && i + 1 < bytes.len() && is_id_start(bytes[i + 1]) {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && (is_id_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            let name = &css[start..j];
            if let Some(hashed) = map.get(name) {
                out.push('.');
                out.push_str(hashed);
            } else {
                out.push('.');
                out.push_str(name);
            }
            i = j;
            continue;
        }
        let ch_len = css[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        out.push_str(&css[i..i + ch_len]);
        i += ch_len;
    }
    (out, map)
}

fn css_import_module(url: &str, css: &str, is_module: bool) -> (String, BTreeMap<String, String>) {
    let id = util::short_hash(url);
    let mut map = BTreeMap::new();
    let mut processed = css.to_string();
    if is_module {
        let (c, m) = css_module_rewrite(css, url);
        processed = c;
        map = m;
    }
    let mut code = String::new();
    code.push_str("import { __sofuu_css } from \"/_sofuu/ui.js\";\n");
    code.push_str("const __css = ");
    code.push_str(&util::js_string_literal(&processed));
    code.push_str(";\n");
    code.push_str(&format!(
        "__sofuu_css({}, __css);\n",
        util::js_string_literal(&format!("css-{}", id))
    ));
    code.push_str("export default __css;\n");
    if is_module {
        let mut obj = String::from("{");
        for (k, v) in &map {
            obj.push_str(&format!(
                "{}: {}, ",
                util::js_string_literal(k),
                util::js_string_literal(v)
            ));
        }
        obj.push('}');
        code.push_str(&format!("export const __classes = {};\n", obj));
        for k in map.keys() {
            code.push_str(&format!(
                "export const {} = __classes[{}];\n",
                sanitize_js_ident(k),
                util::js_string_literal(k)
            ));
        }
    }
    (code, map)
}

fn sanitize_js_ident(name: &str) -> String {
    let mut out = String::new();
    for (i, c) in name.chars().enumerate() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '$' {
            if i == 0 && c.is_ascii_digit() {
                out.push('_');
            }
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push('_');
    }
    out
}

fn json_import_module(json_src: &str) -> Result<String, TransformError> {
    let v: Value = serde_json::from_str(json_src)
        .map_err(|e| TransformError::new("E_JSON", format!("Invalid JSON: {}", e)))?;
    let mut code = String::new();
    code.push_str("const __default = ");
    code.push_str(&serde_json::to_string(&v).unwrap_or_else(|_| "null".to_string()));
    code.push_str(";\nexport default __default;\n");
    if let Value::Object(map) = &v {
        for (k, _) in map {
            if !k.is_empty()
                && k.chars()
                    .next()
                    .map(|c| c.is_ascii_alphabetic() || c == '_' || c == '$')
                    .unwrap_or(false)
                && k.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
            {
                code.push_str(&format!(
                    "export const {} = __default[{}];\n",
                    k,
                    util::js_string_literal(k)
                ));
            }
        }
    }
    Ok(code)
}

/* ----------------------- generated virtual modules ------------------------ */

/// Synthetic route used to render the project's not-found page for unmatched URLs.
pub fn notfound_route(routes: &RouteTable) -> Option<PageRoute> {
    let nf = routes.not_found.clone()?;
    if let Some(mut base) = routes.pages.iter().find(|r| r.origin == "app").cloned() {
        base.id = "__notfound".to_string();
        base.pattern = "/404".to_string();
        base.page = nf;
        base.loading = None;
        base.error = None;
        return Some(base);
    }
    Some(PageRoute {
        id: "__notfound".to_string(),
        pattern: "/404".to_string(),
        page: nf,
        layouts: vec![],
        loading: None,
        error: None,
        not_found: None,
        origin: "app".to_string(),
    })
}

pub fn entry_code(route: &PageRoute, table: &RouteTable) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut mods: Vec<(String, String)> = Vec::new(); // (alias, url)
    mods.push(("__page".to_string(), route.page.clone()));
    for (i, l) in route.layouts.iter().enumerate() {
        mods.push((format!("__layout{}", i), l.clone()));
    }
    let mut loading_alias: Option<String> = None;
    if let Some(l) = &route.loading {
        loading_alias = Some("__loading".to_string());
        mods.push(("__loading".to_string(), l.clone()));
    }
    let mut error_alias: Option<String> = None;
    if let Some(e) = &route.error {
        error_alias = Some("__error".to_string());
        mods.push(("__error".to_string(), e.clone()));
    }
    let not_found_url = route.not_found.clone().or_else(|| table.not_found.clone());
    let mut nf_alias: Option<String> = None;
    if let Some(n) = &not_found_url {
        nf_alias = Some("__notFound".to_string());
        mods.push(("__notFound".to_string(), n.clone()));
    }
    for (alias, url) in &mods {
        lines.push(format!(
            "import * as {} from {};",
            alias,
            util::js_string_literal(url)
        ));
    }
    lines.push("export const page = __page.default || __page.Page || null;".to_string());
    let layouts: Vec<String> = (0..route.layouts.len())
        .map(|i| format!("(__layout{}.default || null)", i))
        .collect();
    lines.push(format!(
        "export const layouts = [{}].filter(Boolean);",
        layouts.join(", ")
    ));
    match &loading_alias {
        Some(a) => lines.push(format!("export const loading = {}.default || null;", a)),
        None => lines.push("export const loading = null;".to_string()),
    }
    match &error_alias {
        Some(a) => lines.push(format!("export const error = {}.default || null;", a)),
        None => lines.push("export const error = null;".to_string()),
    }
    match &nf_alias {
        Some(a) => lines.push(format!("export const notFound = {}.default || null;", a)),
        None => lines.push("export const notFound = null;".to_string()),
    }
    // metadata merge (layouts outer -> inner -> page).
    let mut metas: Vec<String> = Vec::new();
    for i in 0..route.layouts.len() {
        metas.push(format!("(__layout{}.metadata || {{}})", i));
    }
    metas.push("(__page.metadata || {})".to_string());
    lines.push(format!(
        "export const metadata = Object.assign({{}}, {});",
        metas.join(", ")
    ));
    let meta_mods: Vec<String> = (0..route.layouts.len())
        .map(|i| format!("__layout{}", i))
        .chain(std::iter::once("__page".to_string()))
        .collect();
    lines.push(format!(
        "export async function generateMetadata(ctx) {{ let m = Object.assign({{}}, {}); const mods = [{}]; for (let i = 0; i < mods.length; i++) {{ const mod = mods[i]; if (mod && typeof mod.generateMetadata === 'function') {{ const g = await mod.generateMetadata(ctx); if (g && typeof g === 'object') m = Object.assign(m, g); }} }} return m; }}",
        metas.join(", "),
        meta_mods.join(", ")
    ));
    lines.join("\n") + "\n"
}

pub fn routes_manifest(routes: &RouteTable) -> Value {
    let pages: Vec<Value> = routes
        .pages
        .iter()
        .map(|p| {
            serde_json::json!({
                "id": p.id,
                "pattern": p.pattern,
                "page": p.page,
                "layouts": p.layouts,
                "loading": p.loading,
                "error": p.error,
                "notFound": p.not_found,
                "origin": p.origin,
            })
        })
        .collect();
    let apis: Vec<Value> = routes
        .apis
        .iter()
        .map(|a| {
            serde_json::json!({
                "id": a.id,
                "pattern": a.pattern,
                "module": a.module,
                "methods": a.methods,
                "origin": a.origin,
                "pagesStyle": a.pages_style,
            })
        })
        .collect();
    serde_json::json!({
        "pages": pages,
        "apis": apis,
        "middleware": routes.middleware,
        "notFound": routes.not_found,
    })
}

pub fn actions_manifest(actions: &[ActionEntry]) -> Value {
    let list: Vec<Value> = actions
        .iter()
        .map(|a| serde_json::json!({ "id": a.id, "module": a.module, "export": a.export }))
        .collect();
    serde_json::json!({ "actions": list })
}

/// Resolve a request URL (path + query) to a module for dev serving / SSR loading.
pub fn module_for_url(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    url: &str,
) -> Result<ModuleResponse, TransformError> {
    module_for_url_env(cfg, routes, url, ModuleEnv::Client)
}

/// Server-context module loading (SSR, API routes, middleware, action calls):
/// "use server" modules keep their real implementation.
pub fn module_for_url_server(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    url: &str,
) -> Result<ModuleResponse, TransformError> {
    module_for_url_env(cfg, routes, url, ModuleEnv::Server)
}

fn module_for_url_env(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    url: &str,
    env: ModuleEnv,
) -> Result<ModuleResponse, TransformError> {
    let (path, query) = split_query(url);
    let qmap: BTreeMap<String, String> = query
        .map(|q| {
            q.split('&')
                .filter(|s| !s.is_empty())
                .filter_map(|kv| {
                    let (k, v) = match kv.find('=') {
                        Some(i) => (&kv[..i], &kv[i + 1..]),
                        None => (kv, ""),
                    };
                    Some((util::percent_decode(k), util::percent_decode(v)))
                })
                .collect()
        })
        .unwrap_or_default();
    let qget = |k: &str| qmap.get(k).cloned().unwrap_or_default();
    let has_q = |k: &str| qmap.contains_key(k);

    if path == "/_sofuu/ui.js" {
        let code = crate::ui_runtime::ui_js();
        let imports = scan_import_specifiers(&code);
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports,
        });
    }
    if path == "/_sofuu/web.js" {
        return Ok(ModuleResponse {
            code: include_str!("assets/web_shim.js").to_string(),
            content_type: JS_CT.to_string(),
            is_js: true,
            imports: vec![],
        });
    }
    if path == "/_sofuu/client.js" {
        let code = include_str!("assets/client.js").to_string();
        let imports = scan_import_specifiers(&code);
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports,
        });
    }
    if path == "/_sofuu/ssr-bootstrap.js" {
        let code = include_str!("assets/ssr_bootstrap.js").to_string();
        let imports = scan_import_specifiers(&code);
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports,
        });
    }
    if path == "/_sofuu/api-bootstrap.js" {
        let code = include_str!("assets/api_bootstrap.js").to_string();
        let imports = scan_import_specifiers(&code);
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports,
        });
    }
    if path == "/_sofuu/entry.js" {
        let id = qget("route");
        let code = if id == "__notfound" {
            let route = notfound_route(routes).ok_or_else(|| {
                TransformError::new(
                    "E_ROUTE",
                    "No not-found page is configured for this project".to_string(),
                )
            })?;
            entry_code(&route, routes)
        } else {
            let route = routes.page_by_id(&id).map(|(_, r)| r).ok_or_else(|| {
                TransformError::new("E_ROUTE", format!("Unknown route id: {}", id))
            })?;
            entry_code(route, routes)
        };
        let imports = scan_import_specifiers(&code);
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports,
        });
    }
    if let Some(rest) = path.strip_prefix("/_sofuu/deps/") {
        let enc = rest.strip_suffix(".js").unwrap_or(rest);
        let spec = enc.replace('~', "/");
        let code = crate::deps::build_dep_module(cfg, &spec)
            .map_err(|e| TransformError::new("E_DEP", e))?;
        let imports = scan_import_specifiers(&code);
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports,
        });
    }
    if path == "/_sofuu/missing" {
        let spec = qget("spec");
        let from = qget("from");
        let msg = format!(
            "sofuu-web: cannot resolve import \"{}\" from \"{}\"",
            spec, from
        );
        let code = format!("throw new Error({});\n", util::js_string_literal(&msg));
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports: vec![],
        });
    }
    if path == "/_sofuu/routes.json" {
        return Ok(ModuleResponse {
            code: serde_json::to_string(&routes_manifest(routes)).unwrap_or_else(|_| "{}".into()),
            content_type: "application/json; charset=utf-8".into(),
            is_js: false,
            imports: vec![],
        });
    }
    if path == "/_sofuu/actions.json" {
        let actions = router::scan_actions(cfg);
        return Ok(ModuleResponse {
            code: serde_json::to_string(&actions_manifest(&actions))
                .unwrap_or_else(|_| "{}".into()),
            content_type: "application/json; charset=utf-8".into(),
            is_js: false,
            imports: vec![],
        });
    }
    if let Some(rest) = path.strip_prefix("/_sofuu/builtin/") {
        let name = rest.strip_suffix(".js").unwrap_or(rest).replace('~', "/");
        let code = format!(
            "const __name = {}; function __missing() {{ throw new Error('sofuu-web: Node builtin \"' + __name + '\" is not available in browser/SSR modules. Use an API route for server-side work.'); }}\nconst __p = new Proxy({{}}, {{ get: function() {{ __missing(); }} }});\nexport default __p;\n",
            util::js_string_literal(&name)
        );
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports: vec![],
        });
    }

    // Regular project files.
    if path.contains("..") {
        return Err(TransformError::new(
            "E_PATH",
            "Invalid module path".to_string(),
        ));
    }
    let rel = path.trim_start_matches('/');
    let file = cfg.root.join(rel);
    if !file.is_file() {
        // fall through with lookup for extensionless URLs
        match try_resolve_file(&cfg.root, &path) {
            Some(f) => {
                if let Some(u) = cfg.relative_url(&f) {
                    let real_url = with_import_query(&u, query);
                    if real_url != url {
                        return module_for_url_env(cfg, routes, &real_url, env);
                    }
                }
            }
            None => {
                return Err(TransformError::new(
                    "E_NOT_FOUND",
                    format!("Module not found: {}", path),
                ))
            }
        }
    }
    let ext = ext_of(&path);
    let raw_text = || {
        fs::read_to_string(&file)
            .map_err(|e| TransformError::new("E_READ", format!("Cannot read {}: {}", path, e)))
    };

    if has_q("raw") {
        let bytes = fs::read(&file)
            .map_err(|e| TransformError::new("E_READ", format!("Cannot read {}: {}", path, e)))?;
        let text = String::from_utf8_lossy(&bytes);
        let code = format!("export default {};\n", util::js_string_literal(&text));
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports: vec![],
        });
    }
    if has_q("url") {
        let code = format!("export default {};\n", util::js_string_literal(path));
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports: vec![],
        });
    }
    if ext == "css" && (has_q("import") || url.contains('?')) {
        let src = raw_text()?;
        let is_module = path.ends_with(".module.css");
        let (code, _map) = css_import_module(path, &src, is_module);
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports: vec!["/_sofuu/ui.js".to_string()],
        });
    }
    if ext == "json" && (has_q("import") || url.contains('?')) {
        let src = raw_text()?;
        let code = json_import_module(&src)?;
        return Ok(ModuleResponse {
            code,
            content_type: JS_CT.to_string(),
            is_js: true,
            imports: vec![],
        });
    }
    if matches!(
        ext.as_str(),
        "js" | "jsx" | "ts" | "tsx" | "mjs" | "mts" | "cjs" | "cts"
    ) {
        let src = raw_text()?;
        return transform_source_env(cfg, path, &file, &src, env);
    }
    // Non-JS asset served verbatim.
    let bytes = fs::read(&file)
        .map_err(|e| TransformError::new("E_READ", format!("Cannot read {}: {}", path, e)))?;
    Ok(ModuleResponse {
        code: String::from_utf8_lossy(&bytes).into_owned(),
        content_type: util::mime_for_path(&path).to_string(),
        is_js: false,
        imports: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_imports() {
        let src = r#"import x from "./a"; import { y } from "../b.ts"; export { z } from "./c.css"; const d = import("./d"); import("./e?raw");"#;
        let specs: Vec<String> = scan_import_specifiers(src).into_iter().collect();
        assert_eq!(specs, vec!["./a", "../b.ts", "./c.css", "./d", "./e?raw"]);
    }

    #[test]
    fn ignores_strings_and_comments() {
        let src = "const s = 'import x from \"./no\"'; // import y from \"./no2\"\nconst t = String.fromCharCode(96) + 'import(\"./no3\")';";
        assert!(scan_import_specifiers(src).is_empty());
    }

    #[test]
    fn css_module_hashes_classes() {
        let (css, map) = css_module_rewrite(
            ".title { color: red; } .title:hover { color: blue; }",
            "/app/page.module.css",
        );
        assert!(map.contains_key("title"));
        assert!(css.contains(".title_"));
        assert!(css.contains(":hover"));
        let scoped = &map["title"];
        let hex = scoped.strip_prefix("title_").unwrap();
        assert_eq!(
            hex.len(),
            6,
            "CSS module suffix must be 6 hex chars: {}",
            scoped
        );
        assert!(hex.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn missing_and_dep_urls() {
        let dir = std::env::temp_dir().join(format!("sofuu-web-depurl-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let cfg = LoadedConfig::load(&dir);
        let a = crate::deps::dep_url_for(&cfg, "lucide-react");
        let b = crate::deps::dep_url_for(&cfg, "@scope/pkg/sub");
        assert!(a.starts_with("/_sofuu/deps/lucide-react.js?v="), "{}", a);
        assert!(b.starts_with("/_sofuu/deps/@scope~pkg~sub.js?v="), "{}", b);
        assert!(a.len() > "/_sofuu/deps/lucide-react.js?v=".len());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn source_maps_are_inline_and_valid() {
        let dir = std::env::temp_dir().join(format!("sofuu-web-sm-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let file = dir.join("page.tsx");
        let src = "export default function Page() {\n  const x: number = 1;\n  return <div>{x}</div>;\n}\n";
        fs::write(&file, src).unwrap();
        let cfg = LoadedConfig::load(&dir);
        let mr = transform_source(&cfg, "/page.tsx", &file, src).unwrap();
        let marker = "//# sourceMappingURL=data:application/json;base64,";
        let idx = mr
            .code
            .find(marker)
            .expect("inline sourceMappingURL missing");
        let b64 = mr.code[idx + marker.len()..].lines().next().unwrap();
        let json = String::from_utf8(util::base64_decode(b64).unwrap()).unwrap();
        let v: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["version"], 3);
        assert_eq!(v["sources"][0], "/page.tsx");
        assert!(v["sourcesContent"][0]
            .as_str()
            .unwrap()
            .contains("const x: number"));
        assert!(!v["mappings"].as_str().unwrap().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn use_server_module_is_a_client_rpc_stub() {
        let dir = std::env::temp_dir().join(format!("sofuu-web-us-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let file = dir.join("actions.ts");
        let src = "\"use server\";\n\nexport async function add(a: number, b: number) {\n  return a + b + \"TOPSECRET\";\n}\n";
        fs::write(&file, src).unwrap();
        let cfg = LoadedConfig::load(&dir);
        let client = transform_source(&cfg, "/app/actions.ts", &file, src).unwrap();
        assert!(
            !client.code.contains("TOPSECRET"),
            "server body leaked: {}",
            client.code
        );
        assert!(client.code.contains("export const add"));
        assert!(client.code.contains("serverAction"));
        assert!(client
            .code
            .contains(&router::action_id("/app/actions.ts", "add")));
        assert!(client.imports.contains(&"/_sofuu/ui.js".to_string()));
        let server =
            transform_source_env(&cfg, "/app/actions.ts", &file, src, ModuleEnv::Server).unwrap();
        assert!(server.code.contains("TOPSECRET"));
        let _ = fs::remove_dir_all(&dir);
    }
}
