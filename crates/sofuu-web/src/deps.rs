//! On-demand npm dependency prebundling.
//!
//! Bare imports in page code are rewritten to /_sofuu/deps/<spec>.js. That URL
//! is served by running the core bundler over the resolved package entry and
//! wrapping the emitted IIFE in an ES module. Nested bare imports are served
//! the same way and registered in globalThis.__sofuu_node_modules so the core
//! bundle preamble's require() fallback finds them.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use sofuu_core::bundler::{build_graph, collect_specifiers, emit_bundle_with, transform_module};
use sofuu_core::npm::{npm_resolve, npm_resolve_cjs};

use crate::config::LoadedConfig;
use crate::util;

fn is_builtin(spec: &str) -> bool {
    if spec.starts_with("node:") {
        return true;
    }
    matches!(
        spec.split('/').next().unwrap_or(""),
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
            | "assert"
            | "querystring"
            | "worker_threads"
            | "vm"
            | "module"
            | "net"
            | "tls"
            | "dns"
            | "timers"
            | "process"
            | "readline"
            | "perf_hooks"
    )
}

fn is_ui_alias(spec: &str) -> bool {
    matches!(
        spec,
        "react"
            | "react-dom"
            | "react-dom/client"
            | "react/jsx-runtime"
            | "react/jsx-dev-runtime"
            | "preact"
            | "preact/hooks"
            | "preact/compat"
            | "sofuu"
            | "sofuu/ui"
            | "sofuu/react"
            | "sofuu/ai"
            | "sofuu/router"
            | "sofuu/store"
    )
}

fn is_bare(spec: &str) -> bool {
    !spec.starts_with("./")
        && !spec.starts_with("../")
        && !spec.starts_with('/')
        && !spec.starts_with("node:")
}

/// URL for a prebundled dependency. `?v=<fingerprint>` changes whenever the
/// package's source files (or lockfile state) change, so browsers invalidate
/// cached copies instead of serving a stale bundle.
pub fn dep_url_for(cfg: &LoadedConfig, spec: &str) -> String {
    let enc = spec.replace('/', "~");
    format!("/_sofuu/deps/{}.js?v={}", enc, dep_fingerprint(cfg, spec))
}

fn js_keywords() -> &'static [&'static str] {
    &[
        "default",
        "class",
        "function",
        "return",
        "const",
        "let",
        "var",
        "if",
        "else",
        "for",
        "while",
        "do",
        "switch",
        "case",
        "break",
        "continue",
        "new",
        "delete",
        "typeof",
        "void",
        "in",
        "instanceof",
        "this",
        "super",
        "import",
        "export",
        "from",
        "as",
        "async",
        "await",
        "try",
        "catch",
        "finally",
        "throw",
        "false",
        "true",
        "null",
        "undefined",
        "yield",
        "extends",
        "static",
        "get",
        "set",
        "of",
        "with",
        "debugger",
    ]
}

fn is_valid_ident(s: &str) -> bool {
    if s.is_empty() || js_keywords().contains(&s) {
        return false;
    }
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == '$' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

fn collect_export_names(source: &str) -> Vec<String> {
    let b = source.as_bytes();
    let n = b.len();
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let add = |name: &str, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if is_valid_ident(name) && seen.insert(name.to_string()) {
            out.push(name.to_string());
        }
    };
    let at_word = |i: usize| {
        i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'$')
    };
    let mut i = 0usize;
    while i < n {
        let c = b[i];
        if c == b'"' || c == b'\'' {
            // skip strings
            let q = c;
            i += 1;
            while i < n && b[i] != q {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
            continue;
        }
        if c == b'/' && i + 1 < n && b[i + 1] == b'/' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && i + 1 < n && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(b[i] == b'*' && b[i + 1] == b'/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        let is_word = c.is_ascii_alphabetic() || c == b'_' || c == b'$';
        if is_word && at_word(i) {
            let start = i;
            while i < n && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'$') {
                i += 1;
            }
            let word = &source[start..i];
            if word == "export" {
                let mut j = i;
                while j < n && (b[j] as char).is_whitespace() {
                    j += 1;
                }
                if j >= n {
                    break;
                }
                if b[j] == b'{' {
                    // export { a, b as c } [from "..."]
                    j += 1;
                    let mut expect_name = true;
                    let mut pending: Vec<String> = Vec::new();
                    while j < n && b[j] != b'}' {
                        let ch = b[j];
                        if ch == b',' {
                            pending.clear();
                            expect_name = true;
                            j += 1;
                            continue;
                        }
                        if ch.is_ascii_whitespace() {
                            j += 1;
                            continue;
                        }
                        if ch.is_ascii_alphabetic() || ch == b'_' || ch == b'$' {
                            let s2 = j;
                            while j < n
                                && (b[j].is_ascii_alphanumeric() || b[j] == b'_' || b[j] == b'$')
                            {
                                j += 1;
                            }
                            let w = &source[s2..j];
                            pending.push(w.to_string());
                            continue;
                        }
                        if ch == b'*' || ch == b'"' || ch == b'\'' {
                            j += 1;
                            continue;
                        }
                        j += 1;
                    }
                    if !pending.is_empty() {
                        // If the list has "a as b", export name is the last name.
                        let last = pending.last().unwrap().clone();
                        let _ = expect_name;
                        add(&last, &mut out, &mut seen);
                    }
                    // A single export list can hold several entries; rescan properly below.
                    let list_start = i;
                    let mut k = list_start;
                    while k < n && b[k] != b'}' {
                        k += 1;
                    }
                    let inner = &source[list_start..k];
                    for part in inner.split(',') {
                        let toks: Vec<&str> =
                            part.split_whitespace().filter(|s| !s.is_empty()).collect();
                        if toks.is_empty() {
                            continue;
                        }
                        let mut name = toks[0];
                        if name == "type" && toks.len() > 1 {
                            name = toks[1];
                        }
                        if let Some(p) = toks.iter().position(|t| *t == "as") {
                            if p + 1 < toks.len() {
                                name = toks[p + 1];
                            }
                        }
                        let cleaned = name.trim_matches(|c: char| {
                            !(c.is_ascii_alphanumeric() || c == '_' || c == '$')
                        });
                        add(cleaned, &mut out, &mut seen);
                    }
                    i = j;
                    continue;
                }
                if j + 1 < n && b[j] == b'*' {
                    continue;
                }
                if source[j..].starts_with("default") {
                    continue;
                }
                // export [async] function|class|const|let|var Name
                if source[j..].starts_with("async") {
                    j += 5;
                    while j < n && (b[j] as char).is_whitespace() {
                        j += 1;
                    }
                }
                for kw in [
                    "function",
                    "class",
                    "const",
                    "let",
                    "var",
                    "type",
                    "interface",
                    "enum",
                ] {
                    if source[j..].starts_with(kw) {
                        let mut k = j + kw.len();
                        while k < n && (b[k] as char).is_whitespace() {
                            k += 1;
                        }
                        if kw == "const" || kw == "let" || kw == "var" {
                            if k < n && b[k] == b'{' {
                                // destructuring export: collect identifiers inside braces
                                let mut depth = 0usize;
                                while k < n {
                                    if b[k] == b'{' {
                                        depth += 1;
                                    } else if b[k] == b'}' {
                                        depth -= 1;
                                        if depth == 0 {
                                            break;
                                        }
                                    } else if depth == 1
                                        && (b[k].is_ascii_alphabetic()
                                            || b[k] == b'_'
                                            || b[k] == b'$')
                                    {
                                        let s2 = k;
                                        while k < n
                                            && (b[k].is_ascii_alphanumeric()
                                                || b[k] == b'_'
                                                || b[k] == b'$')
                                        {
                                            k += 1;
                                        }
                                        add(&source[s2..k], &mut out, &mut seen);
                                        continue;
                                    }
                                    k += 1;
                                }
                            }
                        }
                        if k < n && (b[k].is_ascii_alphabetic() || b[k] == b'_' || b[k] == b'$') {
                            let s2 = k;
                            while k < n
                                && (b[k].is_ascii_alphanumeric() || b[k] == b'_' || b[k] == b'$')
                            {
                                k += 1;
                            }
                            add(&source[s2..k], &mut out, &mut seen);
                        }
                        break;
                    }
                }
            } else if word == "exports" {
                // exports.NAME = ... / exports["NAME"] = ...
                let mut j = i;
                while j < n && (b[j] as char).is_whitespace() {
                    j += 1;
                }
                if j < n && b[j] == b'.' {
                    j += 1;
                    while j < n && (b[j] as char).is_whitespace() {
                        j += 1;
                    }
                    if j < n && (b[j].is_ascii_alphabetic() || b[j] == b'_' || b[j] == b'$') {
                        let s2 = j;
                        while j < n
                            && (b[j].is_ascii_alphanumeric() || b[j] == b'_' || b[j] == b'$')
                        {
                            j += 1;
                        }
                        add(&source[s2..j], &mut out, &mut seen);
                    }
                }
            } else if word == "module" {
                // module.exports.NAME
                let rest = &source[i..];
                if rest.starts_with(".exports.") {
                    let mut j = i + 9;
                    if j < n && (b[j].is_ascii_alphabetic() || b[j] == b'_' || b[j] == b'$') {
                        let s2 = j;
                        while j < n
                            && (b[j].is_ascii_alphanumeric()
                                || b[j] == b'_'
                                || b[j] == b'_'
                                || b[j] == b'$')
                        {
                            j += 1;
                        }
                        add(&source[s2..j], &mut out, &mut seen);
                    }
                }
            }
            continue;
        }
        i += 1;
    }
    out
}

fn resolve_pkg(cfg: &LoadedConfig, spec: &str) -> Option<PathBuf> {
    npm_resolve(&cfg.root, spec).or_else(|| npm_resolve_cjs(&cfg.root, spec))
}

fn resolver(dir: &Path, spec: &str) -> Option<PathBuf> {
    npm_resolve(dir, spec).or_else(|| npm_resolve_cjs(dir, spec))
}

/// Nearest ancestor directory containing package.json = the dependency package.
fn package_root(entry: &Path) -> Option<PathBuf> {
    let mut dir = entry.parent()?;
    loop {
        if dir.join("package.json").is_file() {
            return Some(dir.to_path_buf());
        }
        dir = dir.parent()?;
    }
}

fn push_meta(out: &mut Vec<String>, path: &Path, rel: &str) {
    if let Ok(md) = std::fs::metadata(path) {
        let mtime = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        out.push(format!("{}:{}:{}", rel, md.len(), mtime));
    }
}

fn collect_dep_meta(dir: &Path, base: &Path, out: &mut Vec<String>, budget: &mut usize) {
    if *budget == 0 {
        return;
    }
    let rd = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return,
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        if *budget == 0 {
            return;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        if name == "node_modules" || name == ".git" || name.starts_with('.') {
            continue;
        }
        let p = e.path();
        let ft = match e.file_type() {
            Ok(f) => f,
            Err(_) => continue,
        };
        if ft.is_dir() {
            collect_dep_meta(&p, base, out, budget);
        } else if ft.is_file() {
            let ext = p
                .extension()
                .and_then(|x| x.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(
                ext.as_str(),
                "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "json" | "css"
            ) {
                let rel = p
                    .strip_prefix(base)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                push_meta(out, &p, &rel);
                *budget = budget.saturating_sub(1);
            }
        }
    }
}

/// Fingerprint of a dependency's resolved package tree plus lockfile state.
/// Used for `?v=` cache busting and as the on-disk prebundle cache key.
pub fn dep_fingerprint(cfg: &LoadedConfig, spec: &str) -> String {
    let mut h = String::new();
    h.push_str(spec);
    h.push('|');
    if let Some(entry) = resolve_pkg(cfg, spec) {
        let canon = entry.canonicalize().unwrap_or(entry);
        h.push_str(&canon.to_string_lossy());
        let root = package_root(&canon)
            .unwrap_or_else(|| canon.parent().map(|p| p.to_path_buf()).unwrap_or_default());
        let mut meta = Vec::new();
        let mut budget = 4000usize;
        collect_dep_meta(&root, &root, &mut meta, &mut budget);
        meta.sort();
        for m in meta {
            h.push_str(&m);
            h.push(';');
        }
    }
    for rel in [
        "package.json",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "bun.lockb",
        "bun.lock",
    ] {
        let mut m = Vec::new();
        push_meta(&mut m, &cfg.root.join(rel), rel);
        for x in m {
            h.push_str(&x);
            h.push(';');
        }
    }
    util::short_hash(&h)
}

/// On-disk prebundle cache: `<root>/.sofuu/web-cache/deps/<spec>.<hash>.js`.
pub fn dep_cache_dir(cfg: &LoadedConfig) -> PathBuf {
    cfg.root.join(".sofuu").join("web-cache").join("deps")
}

pub fn dep_cache_path(cfg: &LoadedConfig, spec: &str, fp: &str) -> PathBuf {
    dep_cache_dir(cfg).join(format!("{}.{}.js", spec.replace('/', "~"), fp))
}

/// Build an ES module that exposes a bundled npm dependency.
pub fn build_dep_module(cfg: &LoadedConfig, spec: &str) -> Result<String, String> {
    let fp = dep_fingerprint(cfg, spec);
    let cache = dep_cache_path(cfg, spec, &fp);
    if let Ok(code) = std::fs::read_to_string(&cache) {
        if !code.is_empty() {
            return Ok(code);
        }
    }
    let code = build_dep_module_uncached(cfg, spec)?;
    let dir = dep_cache_dir(cfg);
    if std::fs::create_dir_all(&dir).is_ok() {
        let _ = std::fs::write(&cache, &code);
        // Drop stale versions of the same spec so the cache stays bounded.
        let prefix = format!("{}.", spec.replace('/', "~"));
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with(&prefix) && e.path() != cache {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
    }
    Ok(code)
}

fn build_dep_module_uncached(cfg: &LoadedConfig, spec: &str) -> Result<String, String> {
    let entry = resolve_pkg(cfg, spec).ok_or_else(|| {
        format!(
            "sofuu-web: cannot resolve dependency \"{}\" from {}. Install it with your package manager (npm/pnpm/bun).",
            spec,
            cfg.root.display()
        )
    })?;
    let entry_canon = entry.canonicalize().unwrap_or(entry.clone());
    let mut graph = build_graph(&entry, &resolver)
        .map_err(|e| format!("sofuu-web: failed to bundle dependency \"{}\": {}", spec, e))?;

    let mut nested: Vec<String> = Vec::new();
    let mut nested_seen: HashSet<String> = HashSet::new();
    let mut entry_source = String::new();
    for i in 0..graph.mods.len() {
        let path = graph.mods[i].abs_path.clone();
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();
        let source = if matches!(ext.as_str(), "ts" | "tsx" | "mts" | "cts") {
            let with_helpers = if matches!(ext.as_str(), "tsx" | "cts") {
                sofuu_core::frontend::transpile::ensure_jsx_helpers(&src, "sofuu/ui")
            } else {
                src.clone()
            };
            sofuu_core::frontend::transpile::transpile_code(&with_helpers, true).map_err(|e| {
                format!(
                    "sofuu-web: cannot transpile dependency module {}: {}",
                    path.display(),
                    e.message
                )
            })?
        } else {
            src.clone()
        };
        if path == entry_canon {
            entry_source = source.clone();
        }
        for s in collect_specifiers(&source) {
            let sp = s.spec;
            if is_bare(&sp)
                && !is_builtin(&sp)
                && !is_ui_alias(&sp)
                && nested_seen.insert(sp.clone())
            {
                nested.push(sp);
            }
        }
        let m = graph.mods[i].clone();
        let transformed = transform_module(&graph, &m, &source, &resolver);
        graph.mods[i].transformed = Some(transformed);
    }
    if entry_source.is_empty() {
        if let Some(m) = graph.mods.iter().find(|m| m.abs_path == entry_canon) {
            entry_source = std::fs::read_to_string(&m.abs_path).unwrap_or_default();
        }
    }

    let mut bundle = emit_bundle_with(&graph, false);
    let key = format!(
        "__SOFUU_DEP_EXPORTS_{}__",
        util::short_hash(&format!("{}:{}", cfg.root.display(), spec))
    );
    let needle = "if(typeof __entry==='function')__entry();\n})();\n";
    let replacement = format!(
        "var __sofuuExp=__entry;\nif(typeof __entry==='function'){{var __sofuuR=__entry();if(__sofuuR!==undefined)__sofuuExp=__sofuuR;}}\nglobalThis[{}]=__sofuuExp||{{}};\n}})();\n",
        util::js_string_literal(&key)
    );
    if let Some(pos) = bundle.rfind(needle) {
        bundle.replace_range(pos..pos + needle.len(), &replacement);
    } else {
        return Err("sofuu-web: unexpected bundle output shape from core bundler".to_string());
    }

    let names = collect_export_names(&entry_source);
    let mut code = String::new();
    code.push_str("import * as __sofuuUI from \"/_sofuu/ui.js\";\n");
    for (i, ns) in nested.iter().enumerate() {
        code.push_str(&format!(
            "import __sofuuDep{} from {};\n",
            i,
            util::js_string_literal(&dep_url_for(cfg, ns))
        ));
    }
    code.push_str("var __sofuuG = globalThis;\n");
    code.push_str("if (!__sofuuG.__sofuu_node_modules) __sofuuG.__sofuu_node_modules = {};\n");
    // React-compatible shim backed by the sofuu UI runtime.
    code.push_str(
        "var __sofuuReact = {}; for (var __k in __sofuuUI) __sofuuReact[__k] = __sofuuUI[__k];\n",
    );
    code.push_str("__sofuuReact.createElement = __sofuuUI.h; __sofuuReact.Fragment = __sofuuUI.Fragment; __sofuuReact.default = __sofuuReact;\n");
    code.push_str("__sofuuReact.jsx = function (type, p, k) { var c = p ? p.children : undefined; var q = {}; if (p) { for (var kk in p) { if (kk !== 'children') q[kk] = p[kk]; } } return __sofuuUI.h(type, q, c); };\n");
    code.push_str(
        "__sofuuReact.jsxs = __sofuuReact.jsx; __sofuuReact.jsxDEV = __sofuuReact.jsx;\n",
    );
    code.push_str("var __sofuuReactDom = { render: function(){}, hydrate: function(){}, createRoot: function(){ return { render: function(){}, unmount: function(){} }; }, hydrateRoot: function(){ return { render: function(){}, unmount: function(){} }; }, createPortal: function(c){ return c; } };\n");
    code.push_str("__sofuuG.__sofuu_node_modules['react'] = __sofuuG.__sofuu_node_modules['react'] || __sofuuReact;\n");
    code.push_str("__sofuuG.__sofuu_node_modules['react/jsx-runtime'] = __sofuuG.__sofuu_node_modules['react/jsx-runtime'] || __sofuuReact;\n");
    code.push_str("__sofuuG.__sofuu_node_modules['react/jsx-dev-runtime'] = __sofuuG.__sofuu_node_modules['react/jsx-dev-runtime'] || __sofuuReact;\n");
    code.push_str("__sofuuG.__sofuu_node_modules['react-dom'] = __sofuuG.__sofuu_node_modules['react-dom'] || __sofuuReactDom;\n");
    code.push_str("__sofuuG.__sofuu_node_modules['react-dom/client'] = __sofuuG.__sofuu_node_modules['react-dom/client'] || __sofuuReactDom;\n");
    for (i, ns) in nested.iter().enumerate() {
        code.push_str(&format!(
            "__sofuuG.__sofuu_node_modules[{}] = __sofuuDep{};\n",
            util::js_string_literal(ns),
            i
        ));
    }
    code.push('\n');
    code.push_str(&bundle);
    code.push('\n');
    let short = util::short_hash(&format!("{}:{}", cfg.root.display(), spec));
    code.push_str(&format!(
        "var __sofuuExp_{} = globalThis[{}] || {{}};\n",
        short,
        util::js_string_literal(&key)
    ));
    code.push_str(&format!(
        "export default (__sofuuExp_{}.default !== undefined ? __sofuuExp_{}.default : __sofuuExp_{});\n",
        short, short, short
    ));
    for name in &names {
        if name == "default" || name == "__esModule" {
            continue;
        }
        code.push_str(&format!(
            "export const {} = __sofuuExp_{}[{}];\n",
            name,
            short,
            util::js_string_literal(name)
        ));
    }
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_names_from_esm_and_cjs() {
        let src = "export function foo(){} export const bar = 1, baz = 2; export { a, b as c }; exports.qux = 3; module.exports.zed = 4;";
        let names = collect_export_names(src);
        for want in ["foo", "bar", "c", "qux", "zed"] {
            assert!(
                names.iter().any(|n| n == want),
                "missing {} in {:?}",
                want,
                names
            );
        }
        assert!(!names.iter().any(|n| n == "default"));
    }

    #[test]
    fn builtin_and_bare_classification() {
        assert!(is_bare("clsx"));
        assert!(!is_bare("./a"));
        assert!(is_builtin("node:fs"));
        assert!(is_builtin("path"));
        assert!(!is_builtin("path-to-regexp"));
    }
}
