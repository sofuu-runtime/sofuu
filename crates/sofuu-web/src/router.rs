// sofuu-web — filesystem router (App Router + Pages Router + API routes).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::config::LoadedConfig;
use crate::util::short_hash;

pub const PAGE_EXTS: &[&str] = &["tsx", "jsx", "ts", "js"];
pub const API_EXTS: &[&str] = &["ts", "tsx", "js", "jsx"];

#[derive(Debug, Clone, Serialize)]
pub struct PageRoute {
    pub id: String,
    pub pattern: String,
    /// URL path of the page module relative to the project root.
    pub page: String,
    /// Layout URLs from root layout to the nearest layout (outermost first).
    pub layouts: Vec<String>,
    pub loading: Option<String>,
    pub error: Option<String>,
    pub not_found: Option<String>,
    /// "app" or "pages"
    pub origin: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApiRoute {
    pub id: String,
    pub pattern: String,
    pub module: String,
    pub methods: Vec<String>,
    /// "app" (route.ts method exports) or "pages" (default export)
    pub origin: String,
    /// True for a Next-style pages/api default export(req, res).
    pub pages_style: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct RouteTable {
    pub pages: Vec<PageRoute>,
    pub apis: Vec<ApiRoute>,
    pub middleware: Option<String>,
    pub not_found: Option<String>,
}

#[derive(Debug, Clone)]
pub struct MatchResult {
    pub index: usize,
    pub params: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SegKind {
    Static,
    Dynamic,
    CatchAll,
    OptionalCatchAll,
}

fn parse_seg(seg: &str) -> SegKind {
    if seg.starts_with("[[...") && seg.ends_with("]]") {
        SegKind::OptionalCatchAll
    } else if seg.starts_with("[...") && seg.ends_with(']') {
        SegKind::CatchAll
    } else if seg.starts_with('[') && seg.ends_with(']') {
        SegKind::Dynamic
    } else {
        SegKind::Static
    }
}

fn param_name(seg: &str) -> String {
    seg.trim_start_matches('[')
        .trim_end_matches(']')
        .trim_start_matches('.')
        .to_string()
}

fn split_url(p: &str) -> Vec<&str> {
    p.split('/').filter(|s| !s.is_empty()).collect()
}

fn kinds(pattern: &str) -> Vec<SegKind> {
    split_url(pattern).iter().map(|s| parse_seg(s)).collect()
}

/// Higher is better: more static segments, then non-catchall, then more
/// segments. Ties keep app routes ahead of pages routes.
fn route_rank(pattern: &str, origin: &str) -> (usize, usize, usize, usize) {
    let ks = kinds(pattern);
    let static_count = ks.iter().filter(|k| **k == SegKind::Static).count();
    let catchall =
        ks.iter()
            .any(|k| matches!(k, SegKind::CatchAll | SegKind::OptionalCatchAll)) as usize;
    let dynamic_count = ks.iter().filter(|k| **k == SegKind::Dynamic).count();
    // Higher tuple = higher priority: app/ router wins ties over pages/.
    let origin_rank = if origin == "app" { 1 } else { 0 };
    (
        static_count,
        1 - catchall,
        100usize.saturating_sub(dynamic_count),
        ks.len().saturating_mul(2) + origin_rank,
    )
}

pub(crate) fn match_segments(
    pattern: &str,
    path: &str,
) -> Option<BTreeMap<String, serde_json::Value>> {
    let psegs = split_url(pattern);
    let usegs = split_url(path);
    let mut params = BTreeMap::new();
    let mut i = 0usize;
    for (pi, seg) in psegs.iter().enumerate() {
        let kind = parse_seg(seg);
        match kind {
            SegKind::Static => {
                if usegs.get(i).map(|s| *s) != Some(*seg) {
                    return None;
                }
                i += 1;
            }
            SegKind::Dynamic => {
                let Some(u) = usegs.get(i) else { return None };
                params.insert(param_name(seg), serde_json::Value::String((*u).to_string()));
                i += 1;
            }
            SegKind::CatchAll => {
                if i >= usegs.len() || pi + 1 != psegs.len() {
                    return None;
                }
                let rest: Vec<serde_json::Value> = usegs[i..]
                    .iter()
                    .map(|s| serde_json::Value::String((*s).to_string()))
                    .collect();
                params.insert(param_name(seg), serde_json::Value::Array(rest));
                i = usegs.len();
            }
            SegKind::OptionalCatchAll => {
                if pi + 1 != psegs.len() {
                    return None;
                }
                if i < usegs.len() {
                    let rest: Vec<serde_json::Value> = usegs[i..]
                        .iter()
                        .map(|s| serde_json::Value::String((*s).to_string()))
                        .collect();
                    params.insert(param_name(seg), serde_json::Value::Array(rest));
                }
                i = usegs.len();
            }
        }
    }
    if i == usegs.len() {
        Some(params)
    } else {
        None
    }
}

impl RouteTable {
    pub fn match_page(&self, path: &str) -> Option<MatchResult> {
        for (i, r) in self.pages.iter().enumerate() {
            if let Some(params) = match_segments(&r.pattern, path) {
                return Some(MatchResult { index: i, params });
            }
        }
        None
    }

    pub fn match_api(&self, path: &str) -> Option<MatchResult> {
        for (i, r) in self.apis.iter().enumerate() {
            if let Some(params) = match_segments(&r.pattern, path) {
                return Some(MatchResult { index: i, params });
            }
        }
        None
    }

    pub fn page_by_id(&self, id: &str) -> Option<(usize, &PageRoute)> {
        self.pages.iter().enumerate().find(|(_, r)| r.id == id)
    }
}

fn find_special(dir: &Path, stem: &str, exts: &[&str]) -> Option<PathBuf> {
    for e in exts {
        let p = dir.join(format!("{stem}.{e}"));
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

#[derive(Clone)]
struct AppCtx {
    url_segs: Vec<String>,
    layouts: Vec<String>,
    loading: Option<String>,
    error: Option<String>,
    not_found: Option<String>,
}

fn url_of(cfg: &LoadedConfig, p: &Path) -> String {
    cfg.relative_url(p)
        .unwrap_or_else(|| format!("/{}", p.to_string_lossy()))
}

fn list_dir_sorted(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
        .unwrap_or_default();
    v.sort();
    v
}

fn scan_app(cfg: &LoadedConfig, dir: &Path, ctx: &AppCtx, out: &mut RouteTable) {
    let mut ctx = AppCtx {
        url_segs: ctx.url_segs.clone(),
        layouts: ctx.layouts.clone(),
        loading: ctx.loading.clone(),
        error: ctx.error.clone(),
        not_found: ctx.not_found.clone(),
    };
    if let Some(p) = find_special(dir, "layout", PAGE_EXTS) {
        ctx.layouts.push(url_of(cfg, &p));
    }
    if let Some(p) = find_special(dir, "loading", PAGE_EXTS) {
        ctx.loading = Some(url_of(cfg, &p));
    }
    if let Some(p) = find_special(dir, "error", PAGE_EXTS) {
        ctx.error = Some(url_of(cfg, &p));
    }
    if let Some(p) = find_special(dir, "not-found", PAGE_EXTS) {
        ctx.not_found = Some(url_of(cfg, &p));
    }
    if let Some(p) = find_special(dir, "page", PAGE_EXTS) {
        let pattern = if ctx.url_segs.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", ctx.url_segs.join("/"))
        };
        out.pages.push(PageRoute {
            id: format!("r-{}", short_hash(&pattern)),
            pattern,
            page: url_of(cfg, &p),
            layouts: ctx.layouts.clone(),
            loading: ctx.loading.clone(),
            error: ctx.error.clone(),
            not_found: ctx.not_found.clone(),
            origin: "app".into(),
        });
    }
    if let Some(p) = find_special(dir, "route", API_EXTS) {
        let pattern = if ctx.url_segs.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", ctx.url_segs.join("/"))
        };
        let src = fs::read_to_string(&p).unwrap_or_default();
        let methods = exported_methods(&src);
        out.apis.push(ApiRoute {
            id: format!("a-{}", short_hash(&pattern)),
            pattern,
            module: url_of(cfg, &p),
            methods,
            origin: "app".into(),
            pages_style: false,
        });
    }
    for entry in list_dir_sorted(dir) {
        if !entry.is_dir() {
            continue;
        }
        let name = match entry.file_name().and_then(|s| s.to_str()) {
            Some(n) => n.to_string(),
            None => continue,
        };
        if name.starts_with('.') || name.starts_with('_') || name == "node_modules" {
            continue;
        }
        let mut next = ctx.clone();
        let is_group = name.starts_with('(') && name.ends_with(')');
        if !is_group {
            next.url_segs.push(name);
        }
        scan_app(cfg, &entry, &next, out);
    }
}

fn scan_pages(cfg: &LoadedConfig, dir: &Path, prefix: &[String], out: &mut RouteTable) {
    for entry in list_dir_sorted(dir) {
        let name = match entry.file_name().and_then(|s| s.to_str()) {
            Some(n) => n.to_string(),
            None => continue,
        };
        if name.starts_with('.') || name.starts_with('_') {
            continue;
        }
        if entry.is_dir() {
            let mut next = prefix.to_vec();
            next.push(name);
            scan_pages(cfg, &entry, &next, out);
            continue;
        }
        let stem = match name.split_once('.') {
            Some((s, e)) if PAGE_EXTS.contains(&e) => s.to_string(),
            _ => continue,
        };
        if stem == "_app" || stem == "_document" || stem == "_error" {
            continue;
        }
        let url = url_of(cfg, &entry);
        let is_api = prefix.first().map(|s| s == "api").unwrap_or(false)
            || (prefix.is_empty() && stem == "api");
        if is_api {
            let mut segs = prefix.to_vec();
            if !segs.is_empty() && segs[0] == "api" {
                segs.remove(0);
            }
            if stem != "index" {
                segs.push(stem);
            }
            let pattern = if segs.is_empty() {
                "/api".to_string()
            } else {
                format!("/api/{}", segs.join("/"))
            };
            out.apis.push(ApiRoute {
                id: format!("a-{}", short_hash(&pattern)),
                pattern,
                module: url,
                // Pages API routes own method dispatch (default handler); allow the
                // standard HTTP verbs instead of rejecting everything but GET.
                methods: vec![
                    "GET".into(),
                    "POST".into(),
                    "PUT".into(),
                    "PATCH".into(),
                    "DELETE".into(),
                    "OPTIONS".into(),
                    "HEAD".into(),
                ],
                origin: "pages".into(),
                pages_style: true,
            });
            continue;
        }
        let mut segs = prefix.to_vec();
        if stem == "index" {
            // /index -> /
        } else if stem == "404" {
            if out.not_found.is_none() {
                out.not_found = Some(url);
            }
            continue;
        } else {
            segs.push(stem);
        }
        let pattern = if segs.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", segs.join("/"))
        };
        out.pages.push(PageRoute {
            id: format!("r-{}", short_hash(&pattern)),
            pattern,
            page: url,
            layouts: vec![],
            loading: None,
            error: None,
            not_found: None,
            origin: "pages".into(),
        });
    }
}

fn exported_methods(src: &str) -> Vec<String> {
    let methods = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"];
    let mut out = Vec::new();
    for m in methods {
        let pats = [
            format!("export async function {m}"),
            format!("export function {m}"),
            format!("export const {m}"),
            format!("export let {m}"),
            format!("export {{ {m}"),
            format!("exports.{m}"),
        ];
        if pats.iter().any(|p| src.contains(p.as_str())) {
            out.push(m.to_string());
        }
    }
    out
}

fn scan_standalone(cfg: &LoadedConfig, out: &mut RouteTable) {
    for ext in ["ts", "tsx", "js", "jsx", "mjs"] {
        let p = cfg.root.join(format!("middleware.{ext}"));
        if p.is_file() {
            out.middleware = Some(url_of(cfg, &p));
            break;
        }
        let p = cfg.root.join("src").join(format!("middleware.{ext}"));
        if p.is_file() {
            out.middleware = Some(url_of(cfg, &p));
            break;
        }
    }
}

/// Scan the project and return routes ordered by specificity.
pub fn scan_routes(cfg: &LoadedConfig) -> RouteTable {
    let mut out = RouteTable::default();
    if cfg.app_dir.is_dir() {
        let ctx = AppCtx {
            url_segs: vec![],
            layouts: vec![],
            loading: None,
            error: None,
            not_found: None,
        };
        scan_app(cfg, &cfg.app_dir, &ctx, &mut out);
        if let Some(p) = find_special(&cfg.app_dir, "not-found", PAGE_EXTS) {
            out.not_found = Some(url_of(cfg, &p));
        }
    }
    if cfg.pages_dir.is_dir() {
        scan_pages(cfg, &cfg.pages_dir, &[], &mut out);
    }
    scan_standalone(cfg, &mut out);
    // Dedupe by pattern: app routes win, then sort by specificity.
    out.pages
        .sort_by(|a, b| route_rank(&b.pattern, &b.origin).cmp(&route_rank(&a.pattern, &a.origin)));
    let mut seen = HashSet::new();
    out.pages.retain(|r| seen.insert(r.pattern.clone()));
    out.apis
        .sort_by(|a, b| route_rank(&b.pattern, &b.origin).cmp(&route_rank(&a.pattern, &a.origin)));
    let mut seen_api = HashSet::new();
    out.apis.retain(|r| seen_api.insert(r.pattern.clone()));
    out
}

/// All files that participate in server actions: modules with a top-level
/// "use server" directive. Returns (id, module_url, export_name).
pub fn scan_actions(cfg: &LoadedConfig) -> Vec<ActionEntry> {
    let mut out = Vec::new();
    let mut roots = vec![
        cfg.app_dir.clone(),
        cfg.pages_dir.clone(),
        cfg.root.join("src"),
    ];
    roots.retain(|p| p.is_dir());
    let mut seen = HashSet::new();
    let mut stack = roots;
    while let Some(dir) = stack.pop() {
        for e in list_dir_sorted(&dir) {
            if e.is_dir() {
                let n = e.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if n.starts_with('.')
                    || n == "node_modules"
                    || n == "target"
                    || n == "dist"
                    || n == "public"
                {
                    continue;
                }
                stack.push(e);
            } else if e.is_file() {
                let ext = e.extension().and_then(|s| s.to_str()).unwrap_or("");
                if !matches!(ext, "ts" | "tsx" | "js" | "jsx") {
                    continue;
                }
                let src = fs::read_to_string(&e).unwrap_or_default();
                if !has_use_server_directive(&src) {
                    continue;
                }
                let url = match url_of(cfg, &e) {
                    u if seen.insert(u.clone()) => u,
                    _ => continue,
                };
                for name in exported_names(&src) {
                    let id = action_id(&url, &name);
                    out.push(ActionEntry {
                        id,
                        module: url.clone(),
                        export: name,
                    });
                }
            }
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct ActionEntry {
    pub id: String,
    pub module: String,
    pub export: String,
}

pub fn action_id(module: &str, export: &str) -> String {
    short_hash(&format!("{module}#{export}"))
}

pub fn has_use_server_directive(src: &str) -> bool {
    has_directive(src, "use server")
}

/// True when one of the module's leading directives is `"use client"`.
pub fn has_use_client_directive(src: &str) -> bool {
    has_directive(src, "use client")
}

/// Inspect the directive prologue (string literals before the first real
/// statement, skipping comments and shebang lines).
fn has_directive(src: &str, directive: &str) -> bool {
    let mut rest = src.trim_start();
    loop {
        let r = rest.trim_start();
        if let Some(x) = r.strip_prefix("//") {
            rest = x.split_once('\n').map(|(_, b)| b).unwrap_or("");
        } else if let Some(x) = r.strip_prefix("/*") {
            rest = x.split_once("*/").map(|(_, b)| b).unwrap_or("");
        } else {
            rest = r;
            break;
        }
    }
    let rest = rest
        .strip_prefix("#!")
        .map(|x| x.split_once('\n').map(|(_, b)| b).unwrap_or(""))
        .unwrap_or(rest);
    for quote in ['\"', '\''] {
        let open = format!("{}{}{}", quote, directive, quote);
        if let Some(after) = rest.strip_prefix(&open) {
            let next = after.chars().next();
            if matches!(
                next,
                None | Some(';') | Some('\n') | Some('\r') | Some(' ') | Some('\t')
            ) {
                return true;
            }
        }
    }
    false
}

/// Read the on-disk source for a page route module.
pub fn route_source(cfg: &LoadedConfig, route: &PageRoute) -> Option<String> {
    fs::read_to_string(cfg.root.join(route.page.trim_start_matches('/'))).ok()
}

/// Value of a top-level `export const <name> = true|false` declaration.
pub fn exported_bool(src: &str, name: &str) -> Option<bool> {
    for line in src.lines() {
        let l = line.trim();
        let rest = if let Some(r) = l.strip_prefix("export const ") {
            r
        } else if let Some(r) = l.strip_prefix("export let ") {
            r
        } else if let Some(r) = l.strip_prefix("export var ") {
            r
        } else {
            continue;
        };
        let (lhs, rhs) = match rest.split_once('=') {
            Some(pair) => pair,
            None => continue,
        };
        if lhs.trim() != name {
            continue;
        }
        let v = rhs.trim_start();
        let tail = |s: &str| {
            s.chars()
                .next()
                .map(|c| !(c.is_ascii_alphanumeric() || c == '_' || c == '$'))
                .unwrap_or(true)
        };
        if let Some(after) = v.strip_prefix("false") {
            if tail(after) {
                return Some(false);
            }
        } else if let Some(after) = v.strip_prefix("true") {
            if tail(after) {
                return Some(true);
            }
        }
    }
    None
}

/// True when page source opts out of server rendering: `export const ssr = false`
/// or a leading `"use client"` directive (browser-only page -> fallback shell).
fn source_disables_ssr(src: &str) -> bool {
    exported_bool(src, "ssr") == Some(false) || has_use_client_directive(src)
}

/// Per-route `export const ssr = false` / `"use client"`: render a client-only
/// shell instead of server-rendering this page (hydration renders it on the client).
pub fn route_ssr_disabled(cfg: &LoadedConfig, route: &PageRoute) -> bool {
    route_source(cfg, route)
        .map(|src| source_disables_ssr(&src))
        .unwrap_or(false)
}

pub fn exported_names(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in src.lines() {
        let l = line.trim();
        let rest = if let Some(r) = l.strip_prefix("export async function ") {
            Some(r)
        } else if let Some(r) = l.strip_prefix("export function ") {
            Some(r)
        } else if let Some(r) = l.strip_prefix("export const ") {
            Some(r)
        } else if let Some(r) = l.strip_prefix("export let ") {
            Some(r)
        } else if let Some(r) = l.strip_prefix("export var ") {
            Some(r)
        } else {
            None
        };
        if let Some(r) = rest {
            let name: String = r
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '$')
                .collect();
            if !name.is_empty() && !name.starts_with("_") && !out.contains(&name) {
                out.push(name);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_dynamic_and_catchall() {
        let r = PageRoute {
            id: "x".into(),
            pattern: "/blog/[slug]".into(),
            page: "/app/blog/[slug]/page.tsx".into(),
            layouts: vec![],
            loading: None,
            error: None,
            not_found: None,
            origin: "app".into(),
        };
        let t = RouteTable {
            pages: vec![r],
            ..Default::default()
        };
        let m = t.match_page("/blog/hello").unwrap();
        assert_eq!(m.params["slug"], "hello");
        assert!(t.match_page("/blog").is_none());
        assert!(t.match_page("/blog/a/b").is_none());
    }

    #[test]
    fn catchall_params_are_arrays() {
        let r = PageRoute {
            id: "x".into(),
            pattern: "/docs/[...slug]".into(),
            page: "/app/docs/[...slug]/page.tsx".into(),
            layouts: vec![],
            loading: None,
            error: None,
            not_found: None,
            origin: "app".into(),
        };
        let t = RouteTable {
            pages: vec![r],
            ..Default::default()
        };
        let m = t.match_page("/docs/a/b").unwrap();
        assert_eq!(m.params["slug"], serde_json::json!(["a", "b"]));
    }

    #[test]
    fn route_rank_prefers_static() {
        assert!(route_rank("/blog/featured", "app") > route_rank("/blog/[slug]", "app"));
        assert!(route_rank("/[id]", "app") > route_rank("/[...slug]", "app"));
        assert!(route_rank("/about", "app") > route_rank("/about", "pages"));
    }

    #[test]
    fn use_server_directive() {
        assert!(has_use_server_directive(
            "\"use server\";\nexport async function act() {}"
        ));
        assert!(has_use_server_directive(
            "// comment\n'use server'\nexport const x = 1"
        ));
        assert!(!has_use_server_directive("export const x = 1"));
    }

    #[test]
    fn use_client_directive_and_route_flags() {
        assert!(has_use_client_directive(
            "\"use client\";\nexport default function C() {}"
        ));
        assert!(has_use_client_directive(
            "/* head */\n'use client'\nimport x from './x'"
        ));
        assert!(!has_use_client_directive("export const x = 1"));
        assert_eq!(
            exported_bool(
                "export const ssr = false;\nexport default function P() {}",
                "ssr"
            ),
            Some(false)
        );
        assert_eq!(exported_bool("export const ssr = true", "ssr"), Some(true));
        assert_eq!(exported_bool("export const ssr = falsehood", "ssr"), None);
        assert_eq!(exported_bool("export const flag = false", "ssr"), None);
        assert!(source_disables_ssr(
            "export const ssr = false;\nexport default function P() {}"
        ));
        assert!(source_disables_ssr(
            "\"use client\";\nexport default function P() {}"
        ));
        assert!(!source_disables_ssr(
            "export const ssr = true;\nexport default function P() {}"
        ));
        assert!(!source_disables_ssr("export default function P() {}"));
    }
}
