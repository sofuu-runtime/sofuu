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
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_stop_signal(_sig: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

/// Install SIGINT/SIGTERM handlers that break the accept loops cleanly so the
/// launcher's ExtractGuard removes its temp directory on exit. No SA_RESTART:
/// `accept` returns EINTR and the loop observes `stopping()`.
pub(crate) fn install_stop_handler() {
    #[cfg(unix)]
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        let fp: extern "C" fn(libc::c_int) = handle_stop_signal;
        sa.sa_sigaction = fp as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = 0;
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
}

pub(crate) fn stopping() -> bool {
    STOP.load(Ordering::SeqCst)
}

/// Wait for one connection on a nonblocking listener while remaining
/// interruptible by SIGINT/SIGTERM (returns None when a stop is requested).
pub(crate) fn next_connection(listener: &TcpListener) -> Option<std::net::TcpStream> {
    use std::io::ErrorKind;
    loop {
        if stopping() {
            return None;
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                return Some(stream);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

use serde_json::{json, Value};

use crate::api;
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
    /// True when the page graph uses `Suspense` (streaming SSR via renderToStream).
    pub stream: bool,
}

/// One API route compiled into the AOT manifest.
#[derive(Debug, Clone)]
pub struct AotApi {
    pub pattern: String,
    pub module: String,
    pub methods: Vec<String>,
}

/// One server action compiled into the AOT manifest.
#[derive(Debug, Clone)]
pub struct AotAction {
    pub id: String,
    pub module: String,
    pub export: String,
}

/// Parsed `<out>/_sofuu/aot/manifest.json`.
#[derive(Debug, Clone)]
pub struct AotManifest {
    pub pages: Vec<AotPage>,
    pub apis: Vec<AotApi>,
    pub actions: Vec<AotAction>,
    pub middleware: Option<String>,
    /// Module URL -> bytecode path relative to the aot directory.
    pub modules: BTreeMap<String, String>,
    /// Embedded brain path relative to the aot directory (from --embed-brain).
    pub brain: Option<String>,
    /// Build-time R7 policy document (sofuu.web.json policyFile), if any.
    pub policy: Option<Value>,
    /// Build-time document title.
    pub title: Option<String>,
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
    if !matches!(
        v.get("format").and_then(Value::as_str),
        Some("sofuu-web-aot/1") | Some("sofuu-web-aot/2")
    ) {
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
            let stream = p.get("stream").and_then(Value::as_bool).unwrap_or(false);
            pages.push(AotPage {
                pattern,
                entry,
                bytecode,
                ssr,
                stream,
            });
        }
    }
    let mut apis = Vec::new();
    if let Some(arr) = v.get("apis").and_then(Value::as_array) {
        for a in arr {
            let pattern = a.get("pattern").and_then(Value::as_str).unwrap_or("").to_string();
            let module = a.get("module").and_then(Value::as_str).unwrap_or("").to_string();
            if pattern.is_empty() || module.is_empty() {
                return Err(format!("AOT manifest API entry is incomplete: {}", a));
            }
            let methods = a
                .get("methods")
                .and_then(Value::as_array)
                .map(|xs| {
                    xs.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            apis.push(AotApi { pattern, module, methods });
        }
    }
    let mut actions = Vec::new();
    if let Some(arr) = v.get("actions").and_then(Value::as_array) {
        for a in arr {
            let id = a.get("id").and_then(Value::as_str).unwrap_or("").to_string();
            let module = a.get("module").and_then(Value::as_str).unwrap_or("").to_string();
            let export = a.get("export").and_then(Value::as_str).unwrap_or("").to_string();
            if id.is_empty() || module.is_empty() || export.is_empty() {
                return Err(format!("AOT manifest action entry is incomplete: {}", a));
            }
            actions.push(AotAction { id, module, export });
        }
    }
    let middleware = v
        .get("middleware")
        .and_then(Value::as_str)
        .map(|s| s.to_string());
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
    let brain = v.get("brain").and_then(Value::as_str).map(|s| s.to_string());
    let policy = v.get("policy").cloned().filter(|p| !p.is_null());
    let title = v.get("title").and_then(Value::as_str).map(|s| s.to_string());
    Ok(AotManifest {
        pages,
        apis,
        actions,
        middleware,
        modules,
        brain,
        policy,
        title,
    })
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
pub fn serve(root: &Path, host: &str, port: Option<u16>) -> Result<(), String> {
    let root = root.to_path_buf();
    let aot_dir = root.join("_sofuu").join("aot");
    let manifest = load_manifest(&aot_dir)?;
    let bytecodes = load_bytecodes(&aot_dir, &manifest)?;
    let mut cfg = LoadedConfig::load(&root);
    cfg.out_dir = root.clone();
    if let Some(title) = &manifest.title {
        cfg.title = title.clone();
    }
    match &manifest.policy {
        Some(doc) => crate::qjs::configure_policy_document(Some(doc.clone()))?,
        None => {
            crate::qjs::configure_policy_file(cfg.policy_file_path())?;
        }
    }
    let embedded_brain = configure_embedded_brain(&aot_dir, &manifest)?;
    let routes = router::scan_routes(&cfg);

    let host = if host.trim().is_empty() {
        cfg.host().to_string()
    } else {
        host.to_string()
    };
    let port = match port {
        Some(p) => p,
        None => cfg.port(),
    };
    let listener = TcpListener::bind((host.as_str(), port))
        .map_err(|e| format!("cannot bind {}:{}: {}", host, port, e))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    println!("Sofuu web AOT server: http://{}:{}", host, addr.port());
    println!("  out: {}", root.display());
    println!(
        "  aot: {} page route(s), {} API route(s), {} action(s){}, {} bytecode module(s)",
        manifest.pages.len(),
        manifest.apis.len(),
        manifest.actions.len(),
        if manifest.middleware.is_some() {
            ", middleware"
        } else {
            ""
        },
        bytecodes.len()
    );
    if let Some(b) = &embedded_brain {
        println!("  brain: {}", b.display());
    }

    install_stop_handler();
    let _ = listener.set_nonblocking(true);
    while let Some(mut stream) = next_connection(&listener) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
        let req = match http::read_request(&mut stream) {
            Ok(Some(r)) => r,
            _ => continue,
        };
        match handle_aot_request(&cfg, &routes, &manifest, &bytecodes, &req, &mut stream) {
            AotReply::Streamed => {}
            AotReply::Response(resp) => {
                let head_only = req.method.eq_ignore_ascii_case("HEAD");
                let _ = resp.write_to(&mut stream, head_only);
            }
        }
    }
    Ok(())
}

enum AotReply {
    Response(Response),
    Streamed,
}

/// Verify the embedded `.qtsq` brain at startup (fail closed on corruption)
/// and expose its path to every worker (`globalThis.__SOFUU_EMBED_BRAIN__`,
/// `SOFUU_BRAIN_PATH`).
fn configure_embedded_brain(
    aot_dir: &Path,
    manifest: &AotManifest,
) -> Result<Option<PathBuf>, String> {
    let Some(rel) = &manifest.brain else {
        return Ok(None);
    };
    let path = safe_join(aot_dir, rel)
        .ok_or_else(|| format!("invalid embedded brain path {}", rel))?;
    if !path.is_file() {
        return Err(format!("embedded brain {} is missing", path.display()));
    }
    let p = path.to_string_lossy().to_string();
    let lit = crate::util::js_string_literal(&p);
    let script = format!(
        "(function(){{ var p = {lit}; var info = JSON.parse(sofuu.memory.inspect(p)); if (!info || info.ok !== true) throw new Error(info && info.error ? info.error : 'inspect failed'); var args = [p, info.dimension || 768]; if (info.id) args.push(info.id); var h = sofuu.memory.open.apply(null, args); if (!h) throw new Error('open returned no handle'); try {{ if (typeof h.close === 'function') h.close(); }} catch (e) {{}} }})();"
    );
    let mut engine = Qjs::new();
    engine.eval_global(&script).map_err(|e| {
        format!(
            "embedded brain {} failed to load: {}",
            path.display(),
            e
        )
    })?;
    drop(engine);
    crate::qjs::configure_embed_brain(Some(path.clone()));
    std::env::set_var("SOFUU_BRAIN_PATH", &p);
    Ok(Some(path))
}

fn search_of(req: &Request) -> String {
    req.target
        .find('?')
        .map(|i| format!("?{}", &req.target[i + 1..]))
        .unwrap_or_default()
}

fn handle_aot_request(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    manifest: &AotManifest,
    bytecodes: &HashMap<String, Vec<u8>>,
    req: &Request,
    stream: &mut std::net::TcpStream,
) -> AotReply {
    let method = req.method.to_ascii_uppercase();
    // Middleware composes with both page/API dispatch and streaming SSR.
    let mut eff = req.clone();
    if !req.path.starts_with("/_sofuu/") {
        if let Some(mw) = &manifest.middleware {
            match run_middleware_aot(bytecodes, mw, req) {
                Ok(api::MiddlewareOutcome::Next) => {}
                Ok(api::MiddlewareOutcome::Rewrite(url)) => {
                    eff = dev::rewrite_request(req, &url);
                }
                Ok(api::MiddlewareOutcome::Response(out)) => {
                    return AotReply::Response(dev::api_outcome_response(out));
                }
                Err(e) => {
                    return AotReply::Response(Response::json_error(
                        500,
                        "E_MIDDLEWARE_RUNTIME",
                        &e,
                    ));
                }
            }
        }
    }
    if eff.path.starts_with("/_sofuu/action/") {
        return AotReply::Response(handle_action_aot(manifest, bytecodes, &eff));
    }
    if method == "OPTIONS" && eff.path.starts_with("/api/") {
        let mut r = Response::new(204);
        r.set_header("access-control-allow-origin", "*");
        r.set_header("access-control-allow-methods", "GET, POST, OPTIONS");
        r.set_header("access-control-allow-headers", "Content-Type, Authorization");
        return AotReply::Response(r);
    }
    if let Some((api_route, params)) = match_api(manifest, &eff.path) {
        let allowed = api_route.methods.is_empty()
            || api_route
                .methods
                .iter()
                .any(|x| x.eq_ignore_ascii_case(&method))
            || (method == "HEAD"
                && api_route.methods.iter().any(|x| x.eq_ignore_ascii_case("GET")));
        if !allowed {
            let allow = api_route.methods.join(", ");
            let mut r = Response::json_error(
                405,
                "E_API_METHOD",
                &format!("Method {} is not allowed for {}", method, eff.path),
            );
            r.set_header("allow", allow);
            return AotReply::Response(r);
        }
        return AotReply::Response(run_api_aot(manifest, bytecodes, api_route, &eff, &params));
    }
    if eff.path.starts_with("/api/") {
        return AotReply::Response(Response::json_error(
            404,
            "E_API_404",
            &format!("No API route matches {}", eff.path),
        ));
    }
    if method == "GET" || method == "HEAD" {
        if let Some((page, params)) = match_page(manifest, &eff.path) {
            if method == "GET"
                && page.ssr
                && cfg.ssr_enabled()
                && page.stream
                && crate::ssr_stream::try_handle_streaming_aot(
                    stream,
                    cfg,
                    &eff,
                    &page.entry,
                    &params,
                    bytecodes.clone(),
                )
            {
                return AotReply::Streamed;
            }
            return AotReply::Response(render_aot_page(cfg, page, bytecodes, &eff, &params));
        }
    }
    AotReply::Response(preview::handle_preview_request(cfg, routes, &eff))
}

fn run_api_aot(
    manifest: &AotManifest,
    bytecodes: &HashMap<String, Vec<u8>>,
    route: &AotApi,
    req: &Request,
    params: &BTreeMap<String, Value>,
) -> Response {
    let _ = manifest;
    let body_text = String::from_utf8_lossy(&req.body).into_owned();
    let is_read = req.method.eq_ignore_ascii_case("GET") || req.method.eq_ignore_ascii_case("HEAD");
    let input = json!({
        "kind": "api",
        "method": req.method,
        "url": api::req_url(req),
        "path": req.path,
        "search": search_of(req),
        "query": req.query,
        "params": Value::Object(params.clone().into_iter().collect()),
        "headers": api::req_headers(req),
        "body": if is_read { Value::Null } else { Value::String(body_text) },
        "module": route.module,
    });
    let out = match api::run_bootstrap_bytecode(bytecodes, api::API_BOOTSTRAP_URL, &input) {
        Ok(result) => api::api_result_outcome(&result),
        Err(e) => api::ApiOutcome::error(500, "E_API_RUNTIME", &e),
    };
    dev::api_outcome_response(out)
}

fn run_middleware_aot(
    bytecodes: &HashMap<String, Vec<u8>>,
    mw: &str,
    req: &Request,
) -> Result<api::MiddlewareOutcome, String> {
    let body_text = String::from_utf8_lossy(&req.body).into_owned();
    let is_read = req.method.eq_ignore_ascii_case("GET") || req.method.eq_ignore_ascii_case("HEAD");
    let input = json!({
        "kind": "api",
        "method": req.method,
        "url": api::req_url(req),
        "path": req.path,
        "search": search_of(req),
        "query": req.query,
        "params": {},
        "headers": api::req_headers(req),
        "body": if is_read { Value::Null } else { Value::String(body_text) },
        "module": mw,
        "middleware": true,
    });
    let result = api::run_bootstrap_bytecode(bytecodes, api::API_BOOTSTRAP_URL, &input)?;
    Ok(api::middleware_result_outcome(&result))
}

fn handle_action_aot(
    manifest: &AotManifest,
    bytecodes: &HashMap<String, Vec<u8>>,
    req: &Request,
) -> Response {
    let method = req.method.to_ascii_uppercase();
    if method != "POST" {
        return Response::json_error(405, "E_ACTION_METHOD", "Server actions require POST");
    }
    if !api::action_origin_allowed(req) {
        return Response::json_error(
            403,
            "E_ACTION_CSRF",
            "Cross-origin server action request rejected (Origin/Host mismatch)",
        );
    }
    let id = &req.path["/_sofuu/action/".len()..];
    let action = match manifest.actions.iter().find(|a| a.id == id) {
        Some(a) => a.clone(),
        None => {
            return Response::json_error(
                404,
                "E_ACTION_NOT_FOUND",
                &format!("Unknown server action: {}", id),
            );
        }
    };
    let body: Value = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(_) => {
            return Response::json_error(
                400,
                "E_ACTION_BAD_JSON",
                "Server action body must be valid JSON",
            );
        }
    };
    let args = body
        .get("args")
        .and_then(|a| a.as_array())
        .cloned()
        .unwrap_or_default();
    let input = json!({
        "kind": "action",
        "module": action.module,
        "export": action.export,
        "args": args,
    });
    let result = match api::run_bootstrap_bytecode(bytecodes, api::API_BOOTSTRAP_URL, &input) {
        Ok(v) => v,
        Err(e) => {
            return dev::api_outcome_response(api::ApiOutcome::json(
                500,
                &json!({ "ok": false, "error": { "code": "E_ACTION_RUNTIME", "message": e } }),
            ));
        }
    };
    if result["ok"].as_bool() != Some(true) {
        let code = result["code"].as_str().unwrap_or("E_ACTION_FAILED").to_string();
        let message = result["message"].as_str().unwrap_or("Server action failed").to_string();
        return dev::api_outcome_response(api::ApiOutcome::json(
            500,
            &json!({ "ok": false, "error": { "code": code, "message": message } }),
        ));
    }
    let mut v = json!({ "ok": true });
    if let Some(r) = result.get("result") {
        v["result"] = r.clone();
    }
    dev::api_outcome_response(api::ApiOutcome::json(200, &v))
}

fn match_api<'a>(
    manifest: &'a AotManifest,
    path: &str,
) -> Option<(&'a AotApi, BTreeMap<String, Value>)> {
    let mut best: Option<(&AotApi, BTreeMap<String, Value>, (usize, usize, usize, usize))> = None;
    for api_route in &manifest.apis {
        let Some(params) = router::match_segments(&api_route.pattern, path) else {
            continue;
        };
        let score = pattern_score(&api_route.pattern);
        if best.as_ref().map_or(true, |(_, _, b)| score > *b) {
            best = Some((api_route, params, score));
        }
    }
    best.map(|(a, params, _)| (a, params))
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
                    stream: false,
                })
                .collect(),
            apis: Vec::new(),
            actions: Vec::new(),
            middleware: None,
            modules: BTreeMap::new(),
            brain: None,
            policy: None,
            title: None,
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
