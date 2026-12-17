//! Request-time AOT SSR for the `compile --web` launcher.
//!
//! `sofuu-web compile --web` emits, for every page route, a manifest entry and
//! the QuickJS bytecode of the complete SSR module graph. The standalone
//! launcher extracts that build and serves page requests by matching
//! `_sofuu/aot/manifest.json` and evaluating the precompiled modules with no
//! source tree and no HTML snapshot. Everything else (static assets,
//! `_sofuu/*`, API/middleware fallback, 404 handling) goes through the normal
//! `preview::handle_preview_request` path.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::net::TcpListener;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};

use crate::config::LoadedConfig;
use crate::dev;
use crate::http::{self, Request, Response};
use crate::preview;
use crate::qjs::{self, Qjs};
use crate::router::{self, RouteTable};
use crate::ssr::{self, SsrOutcome};

/// One page route compiled into the AOT manifest.
#[derive(Debug, Clone)]
pub struct AotPage {
    pub pattern: String,
    /// SSR entry module URL, e.g. `/_sofuu/entry.js?route=r-...`.
    pub entry: String,
    /// Relative path (under the aot dir) of the entry module's bytecode file.
    pub bytecode: String,
    /// False when the page opts out of SSR (per-route config, captured at compile time).
    pub ssr: bool,
}

/// Parsed `<out>/_sofuu/aot/manifest.json`.
#[derive(Debug, Clone)]
pub struct AotManifest {
    pub pages: Vec<AotPage>,
    /// Module URL -> bytecode path relative to the aot directory.
    pub modules: BTreeMap<String, String>,
}

fn safe_join(base: &Path, rel: &str) -> Option<PathBuf> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return None;
    }
    if p.components().any(|c| {
        matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return None;
    }
    Some(base.join(p))
}

/// Read and validate `<root>/_sofuu/aot/manifest.json`.
pub fn load_manifest(aot_dir: &Path) -> Result<AotManifest, String> {
    let path = aot_dir.join("manifest.json");
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("cannot read AOT manifest {}: {}", path.display(), e))?;
    let v: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid AOT manifest {}: {}", path.display(), e))?;
    if v.get("format").and_then(Value::as_str) != Some("sofuu-web-aot/1") {
        return Err(format!(
            "unsupported AOT manifest format in {}",
            path.display()
        ));
    }
    let mut pages = Vec::new();
    if let Some(arr) = v.get("pages").and_then(Value::as_array) {
        for p in arr {
            let pattern = p
                .get("pattern")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let entry = p
                .get("entry")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let bytecode = p
                .get("bytecode")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if pattern.is_empty() || entry.is_empty() {
                return Err(format!("AOT manifest page entry is incomplete: {}", p));
            }
            let ssr = p.get("ssr").and_then(Value::as_bool).unwrap_or(true);
            pages.push(AotPage {
                pattern,
                entry,
                bytecode,
                ssr,
            });
        }
    }
    let mut modules = BTreeMap::new();
    if let Some(obj) = v.get("modules").and_then(Value::as_object) {
        for (url, rel) in obj {
            if let Some(r) = rel.as_str() {
                modules.insert(url.clone(), r.to_string());
            }
        }
    }
    if pages.is_empty() {
        return Err("AOT manifest has no page routes".to_string());
    }
    if !modules.contains_key(ssr::SSR_BOOTSTRAP_URL) {
        return Err(format!(
            "AOT manifest is missing the SSR bootstrap module ({})",
            ssr::SSR_BOOTSTRAP_URL
        ));
    }
    for page in &pages {
        match modules.get(&page.entry) {
            Some(rel) if *rel == page.bytecode => {}
            _ => {
                return Err(format!(
                    "AOT manifest page {} does not point at its entry bytecode ({})",
                    page.pattern, page.entry
                ))
            }
        }
    }
    Ok(AotManifest { pages, modules })
}

/// Read every compiled module in the manifest once at startup.
fn load_bytecodes(
    aot_dir: &Path,
    manifest: &AotManifest,
) -> Result<HashMap<String, Vec<u8>>, String> {
    let mut out = HashMap::with_capacity(manifest.modules.len());
    for (url, rel) in &manifest.modules {
        let path = safe_join(aot_dir, rel)
            .ok_or_else(|| format!("invalid AOT bytecode path {} for {}", rel, url))?;
        let bytes = fs::read(&path)
            .map_err(|e| format!("cannot read AOT bytecode {}: {}", path.display(), e))?;
        out.insert(url.clone(), bytes);
    }
    Ok(out)
}

/// Serve the standalone extracted build: AOT bytecode SSR for manifest page
/// routes, normal preview handling for everything else.
pub fn serve(root: &Path, host: &str, port: u16) -> Result<(), String> {
    let root = root.to_path_buf();
    let aot_dir = root.join("_sofuu").join("aot");
    let manifest = load_manifest(&aot_dir)?;
    let bytecodes = load_bytecodes(&aot_dir, &manifest)?;
    let mut cfg = LoadedConfig::load(&root);
    cfg.out_dir = root.clone();
    let routes = router::scan_routes(&cfg);

    let host = if host.trim().is_empty() {
        cfg.host().to_string()
    } else {
        host.to_string()
    };
    let port = if port != 0 { port } else { cfg.port() };
    let listener = TcpListener::bind((host.as_str(), port))
        .map_err(|e| format!("cannot bind {}:{}: {}", host, port, e))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    println!("Sofuu web AOT server: http://{}:{}", host, addr.port());
    println!("  out: {}", root.display());
    println!(
        "  aot: {} page route(s), {} bytecode module(s)",
        manifest.pages.len(),
        bytecodes.len()
    );

    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
        let req = match http::read_request(&mut stream) {
            Ok(Some(r)) => r,
            _ => continue,
        };
        let resp = handle_request(&cfg, &routes, &manifest, &bytecodes, &req);
        let head_only = req.method.eq_ignore_ascii_case("HEAD");
        let _ = resp.write_to(&mut stream, head_only);
    }
    Ok(())
}

fn handle_request(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    manifest: &AotManifest,
    bytecodes: &HashMap<String, Vec<u8>>,
    req: &Request,
) -> Response {
    let method = req.method.to_ascii_uppercase();
    if method == "GET" || method == "HEAD" {
        if let Some((page, params)) = match_page(manifest, &req.path) {
            return render_aot_page(cfg, page, bytecodes, req, &params);
        }
    }
    preview::handle_preview_request(cfg, routes, req)
}

/// Pattern priority, mirroring router::route_rank: more static segments is
/// better, then non-catch-all, then fewer dynamic segments, then longer paths.
fn pattern_score(pattern: &str) -> (usize, usize, usize, usize) {
    let segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty()).collect();
    let static_count = segs.iter().filter(|s| !s.starts_with('[')).count();
    let catch_all = segs
        .iter()
        .any(|s| s.starts_with("[...") || s.starts_with("[[..."));
    let dynamic_count = segs
        .iter()
        .filter(|s| s.starts_with('[') && !s.starts_with("[...") && !s.starts_with("[[..."))
        .count();
    (
        static_count,
        if catch_all { 0 } else { 1 },
        100usize.saturating_sub(dynamic_count),
        segs.len(),
    )
}

fn match_page<'a>(
    manifest: &'a AotManifest,
    path: &str,
) -> Option<(&'a AotPage, BTreeMap<String, Value>)> {
    let mut best: Option<(
        &AotPage,
        BTreeMap<String, Value>,
        (usize, usize, usize, usize),
    )> = None;
    for page in &manifest.pages {
        let Some(params) = router::match_segments(&page.pattern, path) else {
            continue;
        };
        let score = pattern_score(&page.pattern);
        if best.as_ref().map_or(true, |(_, _, b)| score > *b) {
            best = Some((page, params, score));
        }
    }
    best.map(|(page, params, _)| (page, params))
}

fn render_aot_page(
    cfg: &LoadedConfig,
    page: &AotPage,
    bytecodes: &HashMap<String, Vec<u8>>,
    req: &Request,
    params: &BTreeMap<String, Value>,
) -> Response {
    let eu = crate::build::static_module_url(&page.entry);
    let params_map: serde_json::Map<String, Value> = params.clone().into_iter().collect();
    if !cfg.ssr_enabled() || !page.ssr {
        // Same client-only shell as dev/preview's route_ssr_disabled path.
        let out = SsrOutcome {
            status: 200,
            ..Default::default()
        };
        let data = dev::page_data(cfg, req, &out, &eu, &params_map, false);
        let doc = ssr::render_document(cfg, &out, &data, false);
        let mut r = Response::html(200, doc);
        r.set_header("cache-control", "no-store");
        return r;
    }
    let search = match req.target.find('?') {
        Some(i) => format!("?{}", &req.target[i + 1..]),
        None => String::new(),
    };
    let search_params: Value = serde_json::to_value(&req.query).unwrap_or_else(|_| json!({}));
    let input = json!({
        "path": req.path,
        "search": search,
        "entry": page.entry,
        "data": {
            "params": Value::Object(params_map.clone()),
            "searchParams": search_params,
        }
    });
    let outcome = aot_render(&input.to_string(), bytecodes);
    if let Some(loc) = &outcome.redirect {
        let status = if (300..400).contains(&outcome.status) {
            outcome.status
        } else {
            307
        };
        let mut r = Response::redirect(loc, status);
        r.set_header("cache-control", "no-store");
        return r;
    }
    if let Some(err) = &outcome.error {
        let doc = ssr::error_document(
            500,
            &format!(
                "[{}] {}",
                outcome.error_code.as_deref().unwrap_or("E_SSR"),
                err
            ),
            false,
        );
        let mut r = Response::html(500, doc);
        r.set_header("cache-control", "no-store");
        return r;
    }
    let data = dev::page_data(cfg, req, &outcome, &eu, &params_map, false);
    let doc = ssr::render_document(cfg, &outcome, &data, false);
    let status = if outcome.status == 0 {
        200
    } else {
        outcome.status
    };
    let mut r = Response::html(status, doc);
    r.set_header("cache-control", "no-store");
    r
}

/// Evaluate the compiled SSR module graph for one request.
fn aot_render(input_text: &str, bytecodes: &HashMap<String, Vec<u8>>) -> SsrOutcome {
    let bootstrap = match bytecodes.get(ssr::SSR_BOOTSTRAP_URL) {
        Some(b) => b.clone(),
        None => {
            return SsrOutcome {
                status: 500,
                error: Some("missing SSR bootstrap bytecode".into()),
                error_code: Some("E_SSR_BOOT".into()),
                ..Default::default()
            }
        }
    };
    qjs::install_bytecode_modules(bytecodes.clone());
    let mut engine = Qjs::new();
    let result: Result<Option<String>, String> = (|| {
        engine.set_global_json("__SOFUU_SSR_INPUT__", input_text)?;
        engine.eval_module_bc(&bootstrap, ssr::SSR_BOOTSTRAP_URL)?;
        engine.drain_until_global("__SOFUU_SSR_RESULT__", ssr::SSR_TIMEOUT_MS)
    })();
    drop(engine);
    qjs::clear_bytecode_modules();
    match result {
        Ok(Some(text)) => ssr::outcome_from_result_text(&text),
        Ok(None) => SsrOutcome {
            status: 500,
            error: Some("sofuu-web AOT SSR finished without producing a result".into()),
            error_code: Some("E_SSR_EMPTY".into()),
            ..Default::default()
        },
        Err(e) => SsrOutcome {
            status: 500,
            error: Some(e),
            error_code: Some("E_SSR_EVAL".into()),
            ..Default::default()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(pages: &[(&str, &str)]) -> AotManifest {
        AotManifest {
            pages: pages
                .iter()
                .map(|(pattern, entry)| AotPage {
                    pattern: pattern.to_string(),
                    entry: entry.to_string(),
                    bytecode: format!("modules/{}.bc", pattern.trim_matches('/').replace('/', "_")),
                    ssr: true,
                })
                .collect(),
            modules: BTreeMap::new(),
        }
    }

    #[test]
    fn static_routes_win_over_dynamic_and_catch_all_routes() {
        let m = manifest(&[
            ("/posts/[slug]", "/e/1"),
            ("/posts/new", "/e/2"),
            ("/docs/[...rest]", "/e/3"),
            ("/", "/e/4"),
        ]);
        let (page, params) = match_page(&m, "/posts/new").unwrap();
        assert_eq!(page.entry, "/e/2");
        assert!(params.is_empty());
        let (page, params) = match_page(&m, "/posts/hello").unwrap();
        assert_eq!(page.entry, "/e/1");
        assert_eq!(params["slug"], "hello");
        let (page, params) = match_page(&m, "/docs/a/b").unwrap();
        assert_eq!(page.entry, "/e/3");
        assert_eq!(params["rest"], json!(["a", "b"]));
        let (page, _) = match_page(&m, "/").unwrap();
        assert_eq!(page.entry, "/e/4");
        assert!(match_page(&m, "/missing").is_none());
    }

    #[test]
    fn manifest_load_rejects_path_traversal_bytecode_paths() {
        let dir =
            std::env::temp_dir().join(format!("sofuu-aot-manifest-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let manifest = json!({
            "format": "sofuu-web-aot/1",
            "pages": [{"pattern": "/", "entry": "/e", "bytecode": "modules/x.bc"}],
            "modules": {"/_sofuu/ssr-bootstrap.js": "../escape.bc", "/e": "modules/x.bc"},
        });
        fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
        let loaded = load_manifest(&dir).unwrap();
        assert!(load_bytecodes(&dir, &loaded).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
