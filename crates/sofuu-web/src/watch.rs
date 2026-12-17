//! Native file watching + the HMR module graph for the dev server.
//!
//! Backends: kqueue (`EVFILT_VNODE`) on macOS, inotify on Linux, and a small
//! polling fallback elsewhere. Every backend feeds the same debounced change
//! pipeline, which classifies the changed files, invalidates the relative
//! module graph, and broadcasts HMR messages on the shared [`HmrHub`].
//!
//! Message shapes (JSON, one per hub broadcast):
//!   {"type":"js-update","path":"app/page.tsx","modules":["/app/page.tsx"],"version":3}
//!   {"type":"css-update","path":"app/globals.css","url":"/app/globals.css?import",
//!    "id":"css-ab12cd34","css":"...","version":4}
//!   {"type":"full-reload","path":"..."}   fallback for files outside the page graph
//!   {"type":"error","message":"..."} / {"type":"clear-error"}
//!   {"type":"server-update"}                 API-only change (nothing for the browser to do)
//!
//! `apply_import_versions` implements the cache-busting half of the protocol:
//! the dev server calls it on every transformed module so an import of a
//! stale module becomes `/app/page.tsx?t=7` and a dynamic `import()` from the
//! HMR client loads the new graph without a full page reload.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::config::LoadedConfig;
use crate::router::{self, RouteTable};
use crate::transform;
use crate::util;
use crate::ws::HmrHub;

/// Coalesce window after the first native event: wait this long for quiet.
pub const DEBOUNCE_MS: u64 = 30;
/// Upper bound for one coalescing window even under continuous writes.
const MAX_COALESCE_MS: u64 = 400;
const MAX_FILES: usize = 8000;
/// Canonical path of the per-request page entry module (all `?route=`
/// variants collapse to this node in the module graph).
const ENTRY_MODULE: &str = "/_sofuu/entry.js";
/// Interval of the safety-net snapshot rescan on native backends.
const SAFETY_SCAN_MS: u64 = 750;
/// Poll interval when there is no native backend for this platform.
const FALLBACK_POLL_MS: u64 = 60;

/// Native watcher backend compiled for this platform.
pub fn backend_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "kqueue"
    } else if cfg!(target_os = "linux") {
        "inotify"
    } else {
        "poll"
    }
}

// ---------------------------------------------------------------------------
// Module graph + version map
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Graph {
    /// module path -> imported module paths (canonical, query stripped)
    imports: HashMap<String, Vec<String>>,
    /// imported path -> all importers
    importers: HashMap<String, Vec<String>>,
}

fn graph() -> &'static Mutex<Graph> {
    static G: OnceLock<Mutex<Graph>> = OnceLock::new();
    G.get_or_init(|| Mutex::new(Graph::default()))
}

fn versions() -> &'static Mutex<HashMap<String, u64>> {
    static V: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();
    V.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Strip the query/fragment from a module URL: `/app/page.tsx?t=2` -> `/app/page.tsx`.
/// Versions and graph edges are keyed by this canonical path so a query
/// cache-buster never creates a second logical module.
pub fn canonical_module(url: &str) -> String {
    let no_frag = url.split('#').next().unwrap_or(url);
    no_frag.split('?').next().unwrap_or(no_frag).to_string()
}

/// Record the import edges of one successfully transformed module.
/// Called by the dev server for every `virtual_response` and by the SSR
/// module-map builder, so the graph is seeded on the first page render.
pub fn record_module_imports(importer: &str, imports: &[String]) {
    let key = canonical_module(importer);
    let mut uniq: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for i in imports {
        let c = canonical_module(i);
        if seen.insert(c.clone()) {
            uniq.push(c);
        }
    }
    let mut g = graph().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = g.imports.insert(key.clone(), uniq.clone()) {
        for o in old {
            if let Some(list) = g.importers.get_mut(&o) {
                list.retain(|x| x != &key);
                if list.is_empty() {
                    g.importers.remove(&o);
                }
            }
        }
    }
    for i in &uniq {
        let list = g.importers.entry(i.clone()).or_default();
        if !list.contains(&key) {
            list.push(key.clone());
        }
    }
}

/// The changed module plus every transitive importer, breadth-first.
pub fn affected_modules(start: &str) -> Vec<String> {
    let start = canonical_module(start);
    let g = graph().lock().unwrap_or_else(|e| e.into_inner());
    let mut out: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    out.insert(start.clone());
    queue.push_back(start);
    while let Some(cur) = queue.pop_front() {
        if let Some(imps) = g.importers.get(&cur) {
            for im in imps {
                if out.insert(im.clone()) {
                    queue.push_back(im.clone());
                }
            }
        }
    }
    out.into_iter().collect()
}

/// Bump the version of every given module path to the next global epoch.
/// Returns the epoch (0 when the set is empty).
pub fn bump_versions(paths: &[String]) -> u64 {
    if paths.is_empty() {
        return 0;
    }
    let mut v = versions().lock().unwrap_or_else(|e| e.into_inner());
    let next = v.values().copied().max().unwrap_or(0) + 1;
    for p in paths {
        v.insert(canonical_module(p), next);
    }
    next
}

/// Current version for a module path, if it was ever invalidated.
pub fn version_for_path(path: &str) -> Option<u64> {
    versions()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&canonical_module(path))
        .copied()
}

/// Append `t=<version>` to a module URL, preserving existing query params.
pub fn versioned_import_url(url: &str, version: u64) -> String {
    if url.contains('?') {
        format!("{}&t={}", url, version)
    } else {
        format!("{}?t={}", url, version)
    }
}

/// Rewrite the import URL literals in transformed module code to their
/// versioned form (`/app/page.tsx` -> `/app/page.tsx?t=7`). Only imports whose
/// path was invalidated are touched; with no invalidations the code is
/// returned verbatim (the common fast path).
pub fn apply_import_versions(code: &str, imports: &[String]) -> String {
    let mut out = code.to_string();
    let v = versions().lock().unwrap_or_else(|e| e.into_inner());
    for imp in imports {
        let Some(ver) = v.get(&canonical_module(imp)) else {
            continue;
        };
        let new_url = versioned_import_url(imp, *ver);
        // The transformer emits import specifiers as plain string literals.
        for (open, close) in [('"', '"'), ('\'', '\''), ('`', '`')] {
            let needle = format!("{}{}{}", open, imp, close);
            if out.contains(&needle) {
                let repl = format!("{}{}{}", open, new_url, close);
                out = out.replace(&needle, &repl);
            }
        }
    }
    out
}

/// Clear all graph/version state (tests + config reload).
pub fn reset_hmr_state() {
    *graph().lock().unwrap_or_else(|e| e.into_inner()) = Graph::default();
    versions().lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// (modules, edges) sizes — handy for diagnostics/tests.
pub fn graph_stats() -> (usize, usize) {
    let g = graph().lock().unwrap_or_else(|e| e.into_inner());
    (g.imports.len(), g.importers.len())
}

// ---------------------------------------------------------------------------
// Broadcast helpers (shared with dev.rs error reporting)
// ---------------------------------------------------------------------------

/// Broadcast a build error to every HMR client: `{"type":"error","message":...}`.
pub fn broadcast_error(hub: &Arc<HmrHub>, message: &str) {
    hub.broadcast(&serde_json::json!({ "type": "error", "message": message }).to_string());
}

/// Clear a previously shown build error overlay: `{"type":"clear-error"}`.
pub fn broadcast_clear_error(hub: &Arc<HmrHub>) {
    hub.broadcast("{\"type\":\"clear-error\"}");
}

// ---------------------------------------------------------------------------
// File snapshot (mtime + size) and classification
// ---------------------------------------------------------------------------

type Stamp = (u64, u64); // (mtime ms, len)

fn skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git" | "node_modules" | "target" | "dist" | ".sofuu" | ".next" | ".turbo" | ".cache"
    )
}

fn skip_name(name: &str) -> bool {
    skip_dir(name) || name.starts_with('.')
}

fn stamp_of(md: &std::fs::Metadata) -> Stamp {
    let mtime = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs() * 1_000 + d.subsec_millis() as u64)
        .unwrap_or(0);
    (mtime, md.len())
}

fn snapshot(root: &Path, out_dir: Option<&Path>) -> HashMap<PathBuf, Stamp> {
    let mut map = HashMap::new();
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(r) => r,
            Err(_) => continue,
        };
        for e in rd.flatten() {
            let p = e.path();
            if let Some(od) = out_dir {
                if p == od || p.starts_with(od) {
                    continue;
                }
            }
            let ft = match e.file_type() {
                Ok(t) => t,
                Err(_) => continue,
            };
            if ft.is_dir() {
                let name = e.file_name().to_string_lossy().to_string();
                if !skip_name(&name) {
                    stack.push(p);
                }
            } else if ft.is_file() {
                if map.len() >= MAX_FILES {
                    return map;
                }
                let md = match e.metadata() {
                    Ok(m) => m,
                    Err(_) => continue,
                };
                map.insert(p, stamp_of(&md));
            }
        }
    }
    map
}

fn diff_snapshots(prev: &HashMap<PathBuf, Stamp>, cur: &HashMap<PathBuf, Stamp>) -> Vec<PathBuf> {
    let mut changed = Vec::new();
    for (p, m) in cur {
        if prev.get(p) != Some(m) {
            changed.push(p.clone());
        }
    }
    for p in prev.keys() {
        if !cur.contains_key(p) {
            changed.push(p.clone());
        }
    }
    changed.sort();
    changed
}

fn is_config_file(rel: &str) -> bool {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    matches!(
        base,
        "sofuu.config.json"
            | "sofuu.web.json"
            | "sofuu.config.ts"
            | "sofuu.config.js"
            | "next.config.js"
            | "tsconfig.json"
            | "package.json"
    )
}

fn ext_of(rel: &str) -> &str {
    rel.rsplit('.').next().unwrap_or("")
}

fn is_jsish(rel: &str) -> bool {
    matches!(
        ext_of(rel),
        "js" | "jsx" | "ts" | "tsx" | "mjs" | "mts" | "cjs" | "cts" | "json" | "mdx"
    )
}

fn is_css(rel: &str) -> bool {
    rel.ends_with(".css") && !rel.ends_with(".module.css")
}

fn is_css_module(rel: &str) -> bool {
    rel.ends_with(".module.css")
}

fn module_url_for_rel(rel: &str) -> String {
    if is_css_module(rel) {
        format!("/{}?import", rel)
    } else {
        format!("/{}", rel)
    }
}

// ---------------------------------------------------------------------------
// Change pipeline
// ---------------------------------------------------------------------------

fn emit(hub: &HmrHub, log: &Mutex<Vec<String>>, msg: String) {
    hub.broadcast(&msg);
    log.lock().unwrap_or_else(|e| e.into_inner()).push(msg);
}

/// Process one coalesced batch of changed files and return the JSON messages
/// that must be broadcast (also used directly by unit tests).
pub fn process_changes(
    changed: &[PathBuf],
    root: &Path,
    cfg: &LoadedConfig,
    routes: &RouteTable,
    had_error: &mut bool,
) -> Vec<String> {
    let rels: Vec<String> = changed
        .iter()
        .map(|p| {
            p.strip_prefix(root)
                .unwrap_or(p)
                .to_string_lossy()
                .replace('\\', "/")
        })
        .collect();
    if rels.is_empty() {
        return Vec::new();
    }

    // A config edit can change routing/aliases/SSR flags -> restart-equivalent.
    if let Some(rel) = rels.iter().find(|r| is_config_file(r)) {
        *had_error = false;
        return vec![
            serde_json::json!({ "type": "full-reload", "path": rel, "reason": "config" })
                .to_string(),
        ];
    }

    let mut js: Vec<String> = Vec::new();
    let mut css: Vec<String> = Vec::new();
    let mut other: Vec<String> = Vec::new();
    for rel in &rels {
        if is_jsish(rel) || is_css_module(rel) {
            js.push(rel.clone());
        } else if is_css(rel) {
            css.push(rel.clone());
        } else {
            other.push(rel.clone());
        }
    }

    // Compile the changed JS-like modules now: a syntax error becomes a
    // broadcast error overlay instead of a silent 500 on next navigation.
    let mut errors: Vec<String> = Vec::new();
    for rel in &js {
        let url = module_url_for_rel(rel);
        match transform::module_for_url(cfg, routes, &url) {
            Ok(mr) => record_module_imports(&url, &mr.imports),
            Err(e) => errors.push(format!(
                "[{}] {} (while compiling /{})",
                e.code, e.message, rel
            )),
        }
    }
    if !errors.is_empty() {
        *had_error = true;
        return vec![serde_json::json!({ "type": "error", "message": format!("Build error:\n{}", errors.join("\n\n")) }).to_string()];
    }

    let mut out: Vec<String> = Vec::new();
    if *had_error {
        *had_error = false;
        out.push("{\"type\":\"clear-error\"}".to_string());
    }

    if !js.is_empty() {
        let mut affected: BTreeSet<String> = BTreeSet::new();
        for rel in &js {
            for m in affected_modules(&module_url_for_rel(rel)) {
                affected.insert(m);
            }
        }
        let affected_vec: Vec<String> = affected.into_iter().collect();
        let epoch = bump_versions(&affected_vec);
        if affected_vec.iter().any(|m| m == ENTRY_MODULE) {
            out.push(
                serde_json::json!({
                    "type": "js-update",
                    "path": js.join(","),
                    "modules": affected_vec,
                    "version": epoch
                })
                .to_string(),
            );
        } else if js.iter().all(|r| r.contains("/api/")) {
            out.push(serde_json::json!({ "type": "server-update", "path": js.join(","), "version": epoch }).to_string());
        } else {
            out.push(serde_json::json!({ "type": "full-reload", "path": js[0] }).to_string());
        }
    }

    for rel in &css {
        let path = format!("/{}", rel);
        let epoch = bump_versions(std::slice::from_ref(&path));
        let text = std::fs::read_to_string(root.join(rel)).unwrap_or_default();
        let id = format!("css-{}", util::short_hash(&path));
        out.push(
            serde_json::json!({
                "type": "css-update",
                "path": rel,
                "url": format!("{}?import", path),
                "id": id,
                "css": text,
                "version": epoch
            })
            .to_string(),
        );
    }

    if !other.is_empty() && js.is_empty() && css.is_empty() {
        out.push(serde_json::json!({ "type": "full-reload", "path": other[0] }).to_string());
    }
    out
}

// ---------------------------------------------------------------------------
// Native backends
// ---------------------------------------------------------------------------

/// Portable polling fallback for platforms without kqueue/inotify.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
struct Backend;

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
impl Backend {
    fn new(_root: &Path, _out_dir: Option<&Path>) -> Self {
        Backend
    }
    fn refresh(&mut self, _root: &Path, _out_dir: Option<&Path>) {}
    fn wait(&mut self, timeout_ms: u64) -> bool {
        thread::sleep(Duration::from_millis(timeout_ms));
        true
    }
}

#[cfg(target_os = "macos")]
mod native {
    use super::*;
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    pub struct Backend {
        kq: i32,
        fds: Vec<i32>,
    }

    fn watch_mask() -> u32 {
        (libc::NOTE_WRITE
            | libc::NOTE_EXTEND
            | libc::NOTE_ATTRIB
            | libc::NOTE_RENAME
            | libc::NOTE_DELETE
            | libc::NOTE_REVOKE) as u32
    }

    impl Backend {
        pub fn new(_root: &Path, _out_dir: Option<&Path>) -> Self {
            let kq = unsafe { libc::kqueue() };
            Backend {
                kq,
                fds: Vec::new(),
            }
        }

        fn add_fd(&mut self, path: &Path) {
            if self.kq < 0 {
                return;
            }
            let c = match CString::new(path.as_os_str().as_bytes()) {
                Ok(c) => c,
                Err(_) => return,
            };
            let fd = unsafe { libc::open(c.as_ptr(), libc::O_EVTONLY | libc::O_CLOEXEC) };
            if fd < 0 {
                return;
            }
            let change = libc::kevent {
                ident: fd as libc::uintptr_t,
                filter: libc::EVFILT_VNODE,
                flags: (libc::EV_ADD | libc::EV_CLEAR | libc::EV_ENABLE) as u16,
                fflags: watch_mask(),
                data: 0,
                udata: std::ptr::null_mut(),
            };
            let rc = unsafe {
                libc::kevent(
                    self.kq,
                    &change,
                    1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            };
            if rc < 0 {
                unsafe { libc::close(fd) };
            } else {
                self.fds.push(fd);
            }
        }

        pub fn refresh(&mut self, root: &Path, out_dir: Option<&Path>) {
            for fd in self.fds.drain(..) {
                unsafe { libc::close(fd) };
            }
            let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
            let mut n = 0usize;
            while let Some(dir) = stack.pop() {
                self.add_fd(&dir);
                n += 1;
                if n > MAX_FILES {
                    break;
                }
                let rd = match std::fs::read_dir(&dir) {
                    Ok(r) => r,
                    Err(_) => continue,
                };
                for e in rd.flatten() {
                    let p = e.path();
                    if let Some(od) = out_dir {
                        if p == od || p.starts_with(od) {
                            continue;
                        }
                    }
                    let ft = match e.file_type() {
                        Ok(t) => t,
                        Err(_) => continue,
                    };
                    if ft.is_dir() {
                        let name = e.file_name().to_string_lossy().to_string();
                        if !skip_name(&name) {
                            stack.push(p);
                        }
                    } else if ft.is_file() {
                        // Directory vnodes cover create/delete/rename; file
                        // vnodes are needed to see in-place content edits.
                        self.add_fd(&p);
                        n += 1;
                        if n >= MAX_FILES {
                            break;
                        }
                    }
                }
            }
        }

        pub fn wait(&mut self, timeout_ms: u64) -> bool {
            if self.kq < 0 {
                thread::sleep(Duration::from_millis(timeout_ms));
                return false;
            }
            let ts = libc::timespec {
                tv_sec: (timeout_ms / 1000) as libc::time_t,
                tv_nsec: ((timeout_ms % 1000) * 1_000_000) as libc::c_long,
            };
            let mut ev: libc::kevent = unsafe { std::mem::zeroed() };
            let n = unsafe { libc::kevent(self.kq, std::ptr::null(), 0, &mut ev, 1, &ts) };
            if n <= 0 {
                return false;
            }
            // Drain any other pending events without blocking.
            let zero = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            loop {
                let m = unsafe { libc::kevent(self.kq, std::ptr::null(), 0, &mut ev, 1, &zero) };
                if m <= 0 {
                    break;
                }
            }
            true
        }
    }

    impl Drop for Backend {
        fn drop(&mut self) {
            for fd in self.fds.drain(..) {
                unsafe { libc::close(fd) };
            }
            if self.kq >= 0 {
                unsafe { libc::close(self.kq) };
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod native {
    use super::*;
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    pub struct Backend {
        fd: i32,
        watched: HashMap<PathBuf, i32>,
        buf: Vec<u8>,
    }

    impl Backend {
        pub fn new(_root: &Path, _out_dir: Option<&Path>) -> Self {
            let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
            Backend {
                fd,
                watched: HashMap::new(),
                buf: vec![0u8; 8192],
            }
        }

        fn add_watch(&mut self, path: &Path) {
            if self.fd < 0 {
                return;
            }
            let c = match CString::new(path.as_os_str().as_bytes()) {
                Ok(c) => c,
                Err(_) => return,
            };
            let mask = libc::IN_CREATE
                | libc::IN_MODIFY
                | libc::IN_CLOSE_WRITE
                | libc::IN_DELETE
                | libc::IN_MOVED_FROM
                | libc::IN_MOVED_TO
                | libc::IN_ATTRIB
                | libc::IN_DELETE_SELF
                | libc::IN_MOVE_SELF;
            let wd = unsafe { libc::inotify_add_watch(self.fd, c.as_ptr(), mask) };
            if wd >= 0 {
                self.watched.insert(path.to_path_buf(), wd);
            }
        }

        pub fn refresh(&mut self, root: &Path, out_dir: Option<&Path>) {
            // Drop watches for directories that no longer exist.
            let mut gone: Vec<PathBuf> = Vec::new();
            for p in self.watched.keys() {
                if !p.is_dir() {
                    gone.push(p.clone());
                }
            }
            for p in gone {
                if let Some(wd) = self.watched.remove(&p) {
                    unsafe { libc::inotify_rm_watch(self.fd, wd) };
                }
            }
            let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
            while let Some(dir) = stack.pop() {
                if !self.watched.contains_key(&dir) {
                    self.add_watch(&dir);
                }
                let rd = match std::fs::read_dir(&dir) {
                    Ok(r) => r,
                    Err(_) => continue,
                };
                for e in rd.flatten() {
                    let p = e.path();
                    if let Some(od) = out_dir {
                        if p == od || p.starts_with(od) {
                            continue;
                        }
                    }
                    let ft = match e.file_type() {
                        Ok(t) => t,
                        Err(_) => continue,
                    };
                    if ft.is_dir() {
                        let name = e.file_name().to_string_lossy().to_string();
                        if !skip_name(&name) {
                            stack.push(p);
                        }
                    }
                }
            }
        }

        pub fn wait(&mut self, timeout_ms: u64) -> bool {
            if self.fd < 0 {
                thread::sleep(Duration::from_millis(timeout_ms));
                return false;
            }
            let mut pfd = libc::pollfd {
                fd: self.fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms as libc::c_int) };
            if rc <= 0 {
                return false;
            }
            let mut got = false;
            loop {
                let n = unsafe {
                    libc::read(
                        self.fd,
                        self.buf.as_mut_ptr() as *mut libc::c_void,
                        self.buf.len(),
                    )
                };
                if n <= 0 {
                    break;
                }
                got = true;
            }
            got
        }
    }

    impl Drop for Backend {
        fn drop(&mut self) {
            if self.fd >= 0 {
                unsafe { libc::close(self.fd) };
            }
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
use native::Backend;

// ---------------------------------------------------------------------------
// Watcher handle
// ---------------------------------------------------------------------------

pub struct Watcher {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    messages: Arc<Mutex<Vec<String>>>,
}

impl Watcher {
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    /// Every JSON message this watcher broadcast, in order (tests/diagnostics).
    pub fn messages(&self) -> Vec<String> {
        self.messages
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn is_running(&self) -> bool {
        self.handle.is_some()
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Start the native watcher thread for `root`.
///
/// `out_dir` is skipped when walking (defaults to the configured outDir).
/// Respects `LoadedConfig::hmr_enabled()`: with `"hmr": false` no backend is
/// started and no messages are emitted.
pub fn start_watcher(root: &Path, hub: Arc<HmrHub>, out_dir: Option<PathBuf>) -> Watcher {
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let root2 = root.to_path_buf();
    let messages = Arc::new(Mutex::new(Vec::new()));
    let messages2 = messages.clone();
    let handle = thread::Builder::new()
        .name("sofuu-web-watch".into())
        .spawn(move || {
            let cfg = LoadedConfig::load(&root2);
            if !cfg.hmr_enabled() {
                return;
            }
            let routes = router::scan_routes(&cfg);
            let out_dir = out_dir.or_else(|| Some(cfg.out_dir.clone()));
            let out_ref = out_dir.as_deref();
            let mut backend = Backend::new(&root2, out_ref);
            let mut prev = snapshot(&root2, out_ref);
            let mut had_error = false;
            let mut last_scan = Instant::now();
            let safety_ms = if backend_name() == "poll" {
                FALLBACK_POLL_MS
            } else {
                SAFETY_SCAN_MS
            };
            loop {
                if stop2.load(Ordering::SeqCst) {
                    break;
                }
                let got = backend.wait(120);
                if !got {
                    if last_scan.elapsed() >= Duration::from_millis(safety_ms) {
                        let cur = snapshot(&root2, out_ref);
                        let changed = diff_snapshots(&prev, &cur);
                        prev = cur;
                        last_scan = Instant::now();
                        if !changed.is_empty() {
                            for m in
                                process_changes(&changed, &root2, &cfg, &routes, &mut had_error)
                            {
                                emit(&hub, &messages2, m);
                            }
                            backend.refresh(&root2, out_ref);
                        }
                    }
                    continue;
                }
                // Debounce: wait for a quiet DEBOUNCE_MS window (bounded).
                let start = Instant::now();
                loop {
                    if stop2.load(Ordering::SeqCst) {
                        break;
                    }
                    if !backend.wait(8) && start.elapsed() >= Duration::from_millis(DEBOUNCE_MS) {
                        break;
                    }
                    if start.elapsed() >= Duration::from_millis(MAX_COALESCE_MS) {
                        break;
                    }
                }
                if stop2.load(Ordering::SeqCst) {
                    break;
                }
                let cur = snapshot(&root2, out_ref);
                let changed = diff_snapshots(&prev, &cur);
                prev = cur;
                last_scan = Instant::now();
                if !changed.is_empty() {
                    for m in process_changes(&changed, &root2, &cfg, &routes, &mut had_error) {
                        emit(&hub, &messages2, m);
                    }
                }
                backend.refresh(&root2, out_ref);
            }
        })
        .ok();
    Watcher {
        stop,
        handle,
        messages,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn tmp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "sofuu-watch-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(p.join("app")).unwrap();
        p
    }

    #[test]
    fn graph_transitive_invalidation_and_versioned_imports() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_hmr_state();
        record_module_imports("/_sofuu/entry.js?route=/", &["/app/page.tsx".into()]);
        record_module_imports(
            "/app/page.tsx",
            &["/app/Counter.tsx".into(), "/app/styles.css?import".into()],
        );
        record_module_imports("/app/Counter.tsx", &[]);
        let aff = affected_modules("/app/Counter.tsx");
        assert_eq!(
            aff,
            vec!["/_sofuu/entry.js", "/app/Counter.tsx", "/app/page.tsx"]
        );
        let epoch = bump_versions(&aff);
        assert!(epoch >= 1);
        assert_eq!(version_for_path("/app/Counter.tsx"), Some(epoch));
        let code = "import C from \"/app/Counter.tsx\";\nimport s from \"/app/styles.css?import\";\nexport default function P(){return C}";
        let imports = vec![
            "/app/Counter.tsx".to_string(),
            "/app/styles.css?import".to_string(),
        ];
        let out = apply_import_versions(code, &imports);
        assert!(out.contains("\"/app/Counter.tsx?t="), "{}", out);
        assert!(
            out.contains("\"/app/styles.css?import\""),
            "unchanged import must not be rewritten: {}",
            out
        );
        assert_eq!(
            versioned_import_url("/a.css?import", 3),
            "/a.css?import&t=3"
        );
        assert_eq!(versioned_import_url("/a.js", 3), "/a.js?t=3");
        // re-recording replaces old outgoing edges
        record_module_imports("/app/Counter.tsx", &["/app/other.ts".into()]);
        record_module_imports("/app/other.ts", &[]);
        assert_eq!(
            affected_modules("/app/other.ts"),
            vec![
                "/_sofuu/entry.js",
                "/app/Counter.tsx",
                "/app/other.ts",
                "/app/page.tsx"
            ]
        );
        // Replacing page's imports must drop the old Counter -> page edge.
        record_module_imports("/app/page.tsx", &[]);
        assert_eq!(
            affected_modules("/app/Counter.tsx"),
            vec!["/app/Counter.tsx"]
        );
        reset_hmr_state();
        assert_eq!(graph_stats(), (0, 0));
    }

    #[test]
    fn native_backend_reports_js_and_css_changes() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_hmr_state();
        let root = tmp("watch");
        fs::write(
            root.join("app/page.tsx"),
            "export default function P(){return null}",
        )
        .unwrap();
        fs::write(root.join("app/globals.css"), "body{color:red}").unwrap();
        let hub = HmrHub::new();
        let mut w = start_watcher(&root, hub.clone(), None);
        thread::sleep(Duration::from_millis(120));

        // Seed the graph as an SSR render of / would.
        record_module_imports("/_sofuu/entry.js", &["/app/page.tsx".into()]);
        record_module_imports("/app/page.tsx", &[]);

        // Content edit in place -> js-update mentioning the affected graph.
        let before = hub.version.load(Ordering::SeqCst);
        fs::write(
            root.join("app/page.tsx"),
            "export default function P(){return \"hi\"}",
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(4);
        while hub.version.load(Ordering::SeqCst) == before && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        let msgs = w.messages();
        let js_msg = msgs
            .iter()
            .find(|m| m.contains("\"js-update\""))
            .cloned()
            .unwrap_or_else(|| panic!("no js-update in {:?}", msgs));
        let v: serde_json::Value = serde_json::from_str(&js_msg).unwrap();
        assert_eq!(v["type"], "js-update");
        assert_eq!(v["path"], "app/page.tsx");
        let mods: Vec<String> = v["modules"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        assert!(mods.contains(&"/app/page.tsx".to_string()));
        assert!(mods.contains(&"/_sofuu/entry.js".to_string()));

        // CSS edit -> css-update carrying the new text and the transform's style id.
        let before_css = w.messages().len();
        fs::write(root.join("app/globals.css"), "body{color:blue}").unwrap();
        let deadline = Instant::now() + Duration::from_secs(4);
        while w.messages().len() <= before_css && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        let msgs = w.messages();
        let css_msg = msgs
            .iter()
            .find(|m| m.contains("\"css-update\""))
            .cloned()
            .unwrap_or_else(|| panic!("no css-update in {:?}", msgs));
        let v: serde_json::Value = serde_json::from_str(&css_msg).unwrap();
        assert_eq!(v["type"], "css-update");
        assert_eq!(v["path"], "app/globals.css");
        assert!(v["css"].as_str().unwrap().contains("color:blue"));
        assert_eq!(
            v["id"],
            format!("css-{}", util::short_hash("/app/globals.css"))
        );
        assert_eq!(
            backend_name(),
            if cfg!(target_os = "macos") {
                "kqueue"
            } else if cfg!(target_os = "linux") {
                "inotify"
            } else {
                "poll"
            }
        );
        w.stop();
        let _ = fs::remove_dir_all(&root);
        reset_hmr_state();
    }

    #[test]
    fn hmr_false_disables_watcher() {
        let root = tmp("hmr-off");
        fs::write(root.join("sofuu.web.json"), "{\"hmr\":false}").unwrap();
        fs::write(
            root.join("app/page.tsx"),
            "export default function P(){return null}",
        )
        .unwrap();
        let hub = HmrHub::new();
        let mut w = start_watcher(&root, hub.clone(), None);
        thread::sleep(Duration::from_millis(150));
        fs::write(
            root.join("app/page.tsx"),
            "export default function P(){return 1}",
        )
        .unwrap();
        thread::sleep(Duration::from_millis(400));
        assert!(w.messages().is_empty());
        assert_eq!(hub.version.load(Ordering::SeqCst), 1);
        w.stop();
        let _ = fs::remove_dir_all(&root);
    }
}
