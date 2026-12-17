//! Static build: SSR-render every static page to out/<path>/index.html.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde_json::{json, Map};

use crate::config::LoadedConfig;
use crate::dev;
use crate::http::Request;
use crate::router::{scan_routes, PageRoute, RouteTable};
use crate::ssr;
use crate::transform;
use crate::util;

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub root: PathBuf,
    pub out: Option<PathBuf>,
}

#[derive(Debug, Clone, Default)]
pub struct BuildReport {
    pub out_dir: PathBuf,
    pub pages: usize,
    pub assets: usize,
    pub skipped_dynamic: usize,
    pub pages_built: Vec<String>,
}

fn normalize_lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn is_dynamic_pattern(pattern: &str) -> bool {
    pattern.contains('[') || pattern.contains('*') || pattern.contains(':')
}

/// Public URL of a module in the static build. Query-less module URLs keep
/// their dev URL (so dist/_sofuu/ui.js exists as Plan 1's FE-3 requires);
/// query-bearing URLs, notably each route's entry.js?route=..., get a chunk
/// path with an eight-character hash so one path can carry many routes.
pub fn static_module_url(url: &str) -> String {
    if !url.contains('?') {
        return url.to_string();
    }
    let path = url.split('?').next().unwrap_or("module");
    let base = path
        .rsplit('/')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("module");
    let mut stem: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    for ext in [".jsx", ".tsx", ".mts", ".js", ".ts", ".css", ".json"] {
        if stem.ends_with(ext) {
            stem.truncate(stem.len() - ext.len());
            break;
        }
    }
    if stem.is_empty() {
        stem.push_str("module");
    }
    format!("/_sofuu/chunks/{}.{}.js", stem, util::short_hash(url))
}

/// Walk the browser module graph from the hydration client and every route
/// entry, rewriting query URLs to their hashed chunk URLs, and write each
/// transformed module under out/. Returns the number of modules written.
fn export_static_modules(
    cfg: &LoadedConfig,
    routes: &crate::router::RouteTable,
    out: &Path,
) -> Result<usize, String> {
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back("/_sofuu/client.js".to_string());
    for route in &routes.pages {
        queue.push_back(ssr::entry_url(route));
    }
    if let Some(nf) = transform::notfound_route(routes) {
        queue.push_back(ssr::entry_url(&nf));
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut modules: Vec<(String, transform::ModuleResponse)> = Vec::new();
    while let Some(url) = queue.pop_front() {
        if !seen.insert(url.clone()) {
            continue;
        }
        if modules.len() >= 700 {
            return Err("build module graph exceeds 700 modules (check for an import cycle or runaway dependency)".into());
        }
        let mr = transform::module_for_url(cfg, routes, &url)
            .map_err(|e| format!("[{}] {} (while exporting {})", e.code, e.message, url))?;
        for imp in &mr.imports {
            if !seen.contains(imp) {
                queue.push_back(imp.clone());
            }
        }
        if mr.is_js {
            modules.push((url, mr));
        }
    }
    let chunks = out.join("_sofuu").join("chunks");
    if chunks.is_dir() {
        fs::remove_dir_all(&chunks)
            .map_err(|e| format!("cannot clear {}: {}", chunks.display(), e))?;
    }
    let mut written = 0usize;
    for (url, mr) in modules {
        let public = static_module_url(&url);
        if public.contains("..") {
            return Err(format!("unsafe module URL in build graph: {}", url));
        }
        let mut code = mr.code;
        let mut rewrites: Vec<(String, String)> = mr
            .imports
            .iter()
            .map(|imp| (imp.clone(), static_module_url(imp)))
            .filter(|(from, to)| from != to)
            .collect();
        rewrites.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        for (from, to) in rewrites {
            code = code.replace(&from, &to);
        }
        let dest = out.join(public.trim_start_matches('/'));
        if let Some(p) = dest.parent() {
            fs::create_dir_all(p).map_err(|e| format!("cannot create {}: {}", p.display(), e))?;
        }
        fs::write(&dest, code.as_bytes())
            .map_err(|e| format!("cannot write {}: {}", dest.display(), e))?;
        written += 1;
    }
    Ok(written)
}
fn copy_dir(src: &Path, dst: &Path, count: &mut usize) -> Result<(), String> {
    if !src.is_dir() {
        return Ok(());
    }
    fs::create_dir_all(dst).map_err(|e| format!("cannot create {}: {}", dst.display(), e))?;
    let entries = fs::read_dir(src).map_err(|e| format!("cannot read {}: {}", src.display(), e))?;
    for e in entries.flatten() {
        let p = e.path();
        let name = e.file_name();
        let target = dst.join(&name);
        if p.is_dir() {
            copy_dir(&p, &target, count)?;
        } else if p.is_file() {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            fs::copy(&p, &target).map_err(|e| format!("cannot copy {}: {}", p.display(), e))?;
            *count += 1;
        }
    }
    Ok(())
}

fn build_request(path: &str) -> Request {
    Request {
        method: "GET".to_string(),
        target: path.to_string(),
        path: path.to_string(),
        query: HashMap::new(),
        headers: vec![("host".to_string(), "localhost".to_string())],
        body: Vec::new(),
        version: "HTTP/1.1".to_string(),
    }
}

fn out_file_for(pattern: &str) -> PathBuf {
    let p = pattern.trim_matches('/');
    if p.is_empty() {
        PathBuf::from("index.html")
    } else {
        PathBuf::from(p).join("index.html")
    }
}

fn value_segment(v: &serde_json::Value) -> Option<String> {
    match v {
        serde_json::Value::String(s) if !s.is_empty() && !s.contains('/') => Some(s.clone()),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Substitute a route pattern's dynamic segments with generated params.
/// Returns None when a required param is missing or a value is unusable.
fn fill_dynamic_pattern(
    pattern: &str,
    params: &BTreeMap<String, serde_json::Value>,
) -> Option<String> {
    let mut segs: Vec<String> = Vec::new();
    for seg in pattern.split('/').filter(|s| !s.is_empty()) {
        if seg.starts_with("[[...") && seg.ends_with("]]") {
            let name = &seg[5..seg.len() - 2];
            match params.get(name) {
                Some(serde_json::Value::Array(items)) => {
                    for it in items {
                        segs.push(value_segment(it)?);
                    }
                }
                Some(serde_json::Value::String(s)) => {
                    segs.extend(
                        s.split('/')
                            .filter(|x| !x.is_empty())
                            .map(|x| x.to_string()),
                    );
                }
                Some(_) => return None,
                None => {}
            }
        } else if seg.starts_with("[...") && seg.ends_with(']') {
            let name = &seg[4..seg.len() - 1];
            match params.get(name) {
                Some(serde_json::Value::Array(items)) => {
                    if items.is_empty() {
                        return None;
                    }
                    for it in items {
                        segs.push(value_segment(it)?);
                    }
                }
                Some(serde_json::Value::String(s)) => {
                    let parts: Vec<&str> = s.split('/').filter(|x| !x.is_empty()).collect();
                    if parts.is_empty() {
                        return None;
                    }
                    segs.extend(parts.into_iter().map(|x| x.to_string()));
                }
                _ => return None,
            }
        } else if seg.starts_with('[') && seg.ends_with(']') {
            let name = &seg[1..seg.len() - 1];
            segs.push(value_segment(params.get(name)?)?);
        } else {
            segs.push(seg.to_string());
        }
    }
    Some(format!("/{}", segs.join("/")))
}

/// Execute a dynamic page's `generateStaticParams()` in QuickJS and return the
/// generated param objects. Returns Ok(None) when the page does not export it.
fn collect_static_params(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    route: &PageRoute,
) -> Result<Option<Vec<BTreeMap<String, serde_json::Value>>>, String> {
    let src = crate::router::route_source(cfg, route).unwrap_or_default();
    if !src.contains("generateStaticParams") {
        return Ok(None);
    }
    let map = ssr::build_module_map(cfg, routes, &route.page)?;
    crate::qjs::install_modules(map);
    let mut engine = crate::qjs::Qjs::new();
    let script = [
        "import * as __page from ".to_string() + &util::js_string_literal(&route.page) + ";",
        "try {".to_string(),
        "  var __fn = __page.generateStaticParams;".to_string(),
        "  if (typeof __fn === 'function') {".to_string(),
        "    var __out = await __fn();".to_string(),
        "    globalThis.__SOFUU_GSP_RESULT__ = JSON.stringify({ ok: true, params: __out === undefined ? [] : __out });".to_string(),
        "  } else {".to_string(),
        "    globalThis.__SOFUU_GSP_RESULT__ = JSON.stringify({ ok: true, params: [] });".to_string(),
        "  }".to_string(),
        "} catch (e) {".to_string(),
        "  globalThis.__SOFUU_GSP_RESULT__ = JSON.stringify({ ok: false, error: String((e && e.stack) || e) });".to_string(),
        "}".to_string(),
    ].join("\n");
    let result = (|| -> Result<String, String> {
        engine.eval_module(&script, "sofuu-generate-static-params.js")?;
        engine
            .drain_until_global("__SOFUU_GSP_RESULT__", 15000)?
            .ok_or_else(|| "generateStaticParams() did not resolve".to_string())
    })();
    drop(engine);
    crate::qjs::clear_modules();
    let raw = result?;
    let parsed: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("generateStaticParams returned invalid JSON: {}", e))?;
    if parsed.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Err(parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("generateStaticParams failed")
            .to_string());
    }
    let arr = parsed
        .get("params")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    for item in arr {
        let obj = item
            .as_object()
            .ok_or_else(|| "generateStaticParams must return an array of objects".to_string())?;
        let mut params = BTreeMap::new();
        for (k, v) in obj {
            params.insert(k.clone(), v.clone());
        }
        out.push(params);
    }
    Ok(Some(out))
}

pub fn run_build(opts: &BuildOptions) -> Result<BuildReport, String> {
    let mut cfg = LoadedConfig::load(&opts.root);
    if let Some(o) = &opts.out {
        cfg.out_dir = if o.is_absolute() {
            o.clone()
        } else {
            cfg.root.join(o)
        };
    }
    let root_canon = cfg.root.canonicalize().unwrap_or_else(|_| cfg.root.clone());
    let out_abs = if cfg.out_dir.is_absolute() {
        cfg.out_dir.clone()
    } else {
        root_canon.join(&cfg.out_dir)
    };
    let out_norm = normalize_lexical(&out_abs);

    if out_norm == root_canon || out_norm == PathBuf::from("/") || root_canon.starts_with(&out_norm)
    {
        return Err(format!(
            "refusing to use unsafe output directory: {}",
            out_norm.display()
        ));
    }
    for src in [
        &cfg.app_dir,
        &cfg.pages_dir,
        &cfg.public_dir,
        &root_canon.join("src"),
    ] {
        let sn = normalize_lexical(&src.canonicalize().unwrap_or_else(|_| src.clone()));
        if out_norm == sn || out_norm.starts_with(&sn) {
            return Err(format!(
                "refusing to write build output inside a source directory: {}",
                out_norm.display()
            ));
        }
    }

    fs::create_dir_all(&out_norm).map_err(|e| {
        format!(
            "cannot create output directory {}: {}",
            out_norm.display(),
            e
        )
    })?;
    let routes = scan_routes(&cfg);

    let mut report = BuildReport {
        out_dir: out_norm.clone(),
        ..Default::default()
    };

    // Copy public/ verbatim first (HTML build output can override index files).
    copy_dir(&cfg.public_dir, &out_norm, &mut report.assets)?;

    let mut errors: Vec<String> = Vec::new();
    for route in &routes.pages {
        let variants: Vec<(String, BTreeMap<String, serde_json::Value>)> = if is_dynamic_pattern(
            &route.pattern,
        ) {
            match collect_static_params(&cfg, &routes, route) {
                Err(e) => {
                    errors.push(format!("{}: generateStaticParams: {}", route.pattern, e));
                    continue;
                }
                Ok(None) => {
                    report.skipped_dynamic += 1;
                    continue;
                }
                Ok(Some(param_sets)) => {
                    let mut out: Vec<(String, BTreeMap<String, serde_json::Value>)> = Vec::new();
                    for params in param_sets {
                        match fill_dynamic_pattern(&route.pattern, &params) {
                            Some(path) => {
                                if !out.iter().any(|(p, _)| p == &path) {
                                    out.push((path, params));
                                }
                            }
                            None => errors.push(format!(
                                "{}: generateStaticParams entry {:?} does not supply the dynamic params for this route",
                                route.pattern, params
                            )),
                        }
                    }
                    if out.is_empty() {
                        report.skipped_dynamic += 1;
                        continue;
                    }
                    out
                }
            }
        } else {
            let path = if route.pattern.is_empty() {
                "/".to_string()
            } else {
                route.pattern.clone()
            };
            vec![(path, BTreeMap::new())]
        };
        for (path, params) in variants {
            let req = build_request(&path);
            let entry = ssr::entry_url(route);
            let ssr_on = cfg.ssr_enabled() && !crate::router::route_ssr_disabled(&cfg, route);
            let outcome = if ssr_on {
                ssr::render_page(&cfg, &routes, route, &req, &params)
            } else {
                ssr::SsrOutcome {
                    status: 200,
                    ..Default::default()
                }
            };
            if let Some(err) = &outcome.error {
                errors.push(format!(
                    "{}: [{}] {}",
                    path,
                    outcome.error_code.as_deref().unwrap_or("E_SSR"),
                    err
                ));
                continue;
            }
            if let Some(loc) = &outcome.redirect {
                let html = format!(
                    "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><meta http-equiv=\"refresh\" content=\"0;url={}\"><link rel=\"canonical\" href=\"{}\"></head><body>Redirecting to <a href=\"{}\">{}</a></body></html>",
                    util::html_escape(loc), util::html_escape(loc), util::html_escape(loc), util::html_escape(loc)
                );
                let f = out_norm.join(out_file_for(&path));
                if let Some(p) = f.parent() {
                    fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                fs::write(&f, html).map_err(|e| format!("cannot write {}: {}", f.display(), e))?;
                report.pages += 1;
                report.pages_built.push(path.clone());
                continue;
            }
            let params_json: Map<String, serde_json::Value> =
                params.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            let entry_public = static_module_url(&entry);
            let data = dev::page_data(&cfg, &req, &outcome, &entry_public, &params_json, false);
            let doc = ssr::render_document(&cfg, &outcome, &data, false);
            let f = out_norm.join(out_file_for(&path));
            if let Some(p) = f.parent() {
                fs::create_dir_all(p)
                    .map_err(|e| format!("cannot create {}: {}", p.display(), e))?;
            }
            fs::write(&f, doc.as_bytes())
                .map_err(|e| format!("cannot write {}: {}", f.display(), e))?;
            report.pages += 1;
            report.pages_built.push(path.clone());
        }
    }
    // Optional static 404 next to the pre-rendered pages. Preview serves it
    // (with its normal no-cache policy) when no route matches.
    if let Some(nf) = transform::notfound_route(&routes) {
        let req = build_request("/404");
        let params = BTreeMap::new();
        let outcome = if cfg.ssr_enabled() && !crate::router::route_ssr_disabled(&cfg, &nf) {
            ssr::render_page(&cfg, &routes, &nf, &req, &params)
        } else {
            ssr::SsrOutcome {
                status: 404,
                ..Default::default()
            }
        };
        if let Some(err) = &outcome.error {
            errors.push(format!(
                "/404: [{}] {}",
                outcome.error_code.as_deref().unwrap_or("E_SSR"),
                err
            ));
        } else {
            let entry = ssr::entry_url(&nf);
            let empty_params = Map::new();
            let data = dev::page_data(
                &cfg,
                &req,
                &outcome,
                &static_module_url(&entry),
                &empty_params,
                false,
            );
            let doc = ssr::render_document(&cfg, &outcome, &data, false);
            let f = out_norm.join("404.html");
            fs::write(&f, doc.as_bytes())
                .map_err(|e| format!("cannot write {}: {}", f.display(), e))?;
        }
    }
    if !errors.is_empty() {
        return Err(format!(
            "build failed for {} page(s):\n{}",
            errors.len(),
            errors.join("\n")
        ));
    }

    let module_count = export_static_modules(&cfg, &routes, &out_norm)?;

    // Manifests.
    let sofuu_dir = out_norm.join("_sofuu");
    fs::create_dir_all(&sofuu_dir).map_err(|e| e.to_string())?;
    let routes_json = serde_json::to_string_pretty(&transform::routes_manifest(&routes))
        .unwrap_or_else(|_| "[]".into());
    fs::write(sofuu_dir.join("routes.json"), routes_json).map_err(|e| e.to_string())?;
    let actions = crate::router::scan_actions(&cfg);
    let actions_json = serde_json::to_string_pretty(&transform::actions_manifest(&actions))
        .unwrap_or_else(|_| "[]".into());
    fs::write(sofuu_dir.join("actions.json"), actions_json).map_err(|e| e.to_string())?;
    let manifest = json!({
        "generator": "sofuu-web",
        "builtAt": util::now_ms(),
        "outDir": out_norm.to_string_lossy(),
        "pages": report.pages_built,
        "skippedDynamic": report.skipped_dynamic,
        "apiRoutes": routes.apis.len(),
        "modules": module_count,
    });
    fs::write(
        sofuu_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap_or_else(|_| "{}".into()),
    )
    .map_err(|e| e.to_string())?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_dynamic_patterns_from_generated_params() {
        let mut p = BTreeMap::new();
        p.insert("slug".to_string(), serde_json::json!("hello"));
        assert_eq!(
            fill_dynamic_pattern("/blog/[slug]", &p).as_deref(),
            Some("/blog/hello")
        );
        let mut c = BTreeMap::new();
        c.insert("slug".to_string(), serde_json::json!(["a", "b"]));
        assert_eq!(
            fill_dynamic_pattern("/docs/[...slug]", &c).as_deref(),
            Some("/docs/a/b")
        );
        let mut o = BTreeMap::new();
        o.insert("slug".to_string(), serde_json::json!(["x"]));
        assert_eq!(
            fill_dynamic_pattern("/docs/[[...slug]]", &o).as_deref(),
            Some("/docs/x")
        );
        assert_eq!(
            fill_dynamic_pattern("/blog/[[...slug]]", &BTreeMap::new()).as_deref(),
            Some("/blog")
        );
        assert_eq!(fill_dynamic_pattern("/blog/[slug]", &BTreeMap::new()), None);
        let mut n = BTreeMap::new();
        n.insert("slug".to_string(), serde_json::json!(42));
        assert_eq!(
            fill_dynamic_pattern("/blog/[slug]", &n).as_deref(),
            Some("/blog/42")
        );
    }
}
