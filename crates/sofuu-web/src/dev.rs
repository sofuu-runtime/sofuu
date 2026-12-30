//! Sofuu web dev server: SSR pages, API routes, server actions, HMR, AI routes.

use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use serde_json::{json, Value};

use sofuu_core::frontend::ai_worker::{ai_configured, AiError, AiWorker, StreamEvent};

use crate::api::{self, ApiOutcome};
use crate::config::LoadedConfig;
use crate::http::{self, Request, Response};
use crate::router::{self, scan_routes, RouteTable};
use crate::ssr::{self, SsrOutcome};
use crate::transform;
use crate::util;
use crate::watch;
use crate::ws::{self, HmrHub};

pub const NO_MODEL_MSG: &str = "No AI model or provider is configured. Pass --model <path>, configure a provider via models.json, sofuu.web.json ai, or provider API-key env, or pass --mock for a labelled mock stream.";

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub root: PathBuf,
    /// `Some(0)` asks the OS for an ephemeral port; `None` uses sofuu.web.json.
    pub port: Option<u16>,
    pub host: String,
    pub mock: bool,
    pub model: Option<PathBuf>,
    pub open: bool,
}

pub fn search_string(req: &Request) -> String {
    match req.target.find('?') {
        Some(i) => format!("?{}", &req.target[i + 1..]),
        None => String::new(),
    }
}

pub fn open_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", url])
        .spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
}

pub fn api_outcome_response(out: ApiOutcome) -> Response {
    let mut resp = Response::new(out.status);
    resp.body = out.body;
    let mut has_ct = false;
    for (k, v) in out.headers.iter() {
        if k.eq_ignore_ascii_case("content-type") {
            has_ct = true;
        }
        resp.set_header(k, v);
    }
    if !has_ct && !resp.body.is_empty() {
        resp.set_header("content-type", "application/json; charset=utf-8");
    }
    resp
}

/// Serve a file from public/ (always) or the project root (only safe asset types).
pub fn try_static_asset(cfg: &LoadedConfig, path: &str) -> Option<Response> {
    let decoded = util::percent_decode(path);
    if decoded.contains("..") || decoded.contains('\0') {
        return None;
    }
    let rel = decoded.trim_start_matches('/');
    if rel.is_empty() {
        return None;
    }
    let public_candidate = cfg.public_dir.join(rel);
    if public_candidate.is_file() && util::is_within(&cfg.public_dir, &public_candidate) {
        return read_asset_response(&public_candidate, &decoded, "public, max-age=0");
    }
    let root_candidate = cfg.root.join(rel);
    if root_candidate.is_file() && util::is_within(&cfg.root, &root_candidate) {
        let ct = util::mime_for_path(rel);
        let allowed = ct.starts_with("image/")
            || ct.starts_with("font/")
            || ct.starts_with("audio/")
            || ct.starts_with("video/")
            || ct == "application/octet-stream"
            || ct == "application/wasm";
        if allowed {
            return read_asset_response(&root_candidate, rel, "no-cache");
        }
    }
    None
}

pub fn read_asset_response(
    file: &std::path::Path,
    url_path: &str,
    cache: &str,
) -> Option<Response> {
    let bytes = std::fs::read(file).ok()?;
    let mut r = Response::bytes(200, util::mime_for_path(url_path), bytes);
    r.set_header("cache-control", cache);
    Some(r)
}

pub fn virtual_response(cfg: &LoadedConfig, routes: &RouteTable, target: &str) -> Response {
    virtual_response_with_hub(cfg, routes, target, None)
}

/// Transform one module URL and feed the HMR module graph. `hub` is present in
/// the dev server so transform failures can reach the browser error overlay.
pub fn virtual_response_with_hub(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    target: &str,
    hub: Option<&Arc<HmrHub>>,
) -> Response {
    match transform::module_for_url(cfg, routes, target) {
        Ok(mut mr) => {
            watch::record_module_imports(target, &mr.imports);
            mr.code = watch::apply_import_versions(&mr.code, &mr.imports);
            if let Some(h) = hub {
                watch::broadcast_clear_error(h);
            }
            let mut r = Response::bytes(200, &mr.content_type, mr.code.into_bytes());
            r.set_header("cache-control", "no-store");
            r
        }
        Err(e) => {
            if let Some(h) = hub {
                watch::broadcast_error(h, &format!("[{}] {}", e.code, e.message));
            }
            if e.code == "E_NOT_FOUND" || e.code == "E_DEP" || e.code == "E_PATH" {
                let code = format!(
                    "throw new Error({});\n",
                    util::js_string_literal(&e.message)
                );
                let mut r = Response::bytes(
                    200,
                    "application/javascript; charset=utf-8",
                    code.into_bytes(),
                );
                r.set_header("cache-control", "no-store");
                r
            } else {
                let code = format!(
                    "throw new Error({});\n",
                    util::js_string_literal(&format!("[{}] {}", e.code, e.message))
                );
                Response::bytes(
                    200,
                    "application/javascript; charset=utf-8",
                    code.into_bytes(),
                )
            }
        }
    }
}

pub fn not_found_response(cfg: &LoadedConfig, routes: &RouteTable, req: &Request) -> Response {
    if routes.not_found.is_some() && cfg.ssr_enabled() {
        if let Some(out) = ssr::render_not_found(cfg, routes, req) {
            if out.error.is_none() {
                let data = page_data(cfg, req, &out, "__notfound", &serde_json::Map::new(), true);
                let doc = ssr::render_document(cfg, &out, &data, true);
                let mut r = Response::html(404, doc);
                r.set_header("cache-control", "no-store");
                return r;
            }
        }
    }
    let mut r = Response::html(404, ssr::error_document(404, "Not Found", true));
    r.set_header("cache-control", "no-store");
    r
}

pub fn page_data(
    cfg: &LoadedConfig,
    req: &Request,
    out: &SsrOutcome,
    entry: &str,
    params: &serde_json::Map<String, Value>,
    dev: bool,
) -> Value {
    let _ = cfg;
    let _ = out;
    let search_params: Value = serde_json::to_value(&req.query).unwrap_or_else(|_| json!({}));
    json!({
        "path": req.path,
        "search": search_string(req),
        "params": Value::Object(params.clone()),
        "searchParams": search_params,
        "entry": entry,
        "dev": dev,
    })
}

pub fn render_page_response(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    route: &router::PageRoute,
    req: &Request,
    params: &std::collections::BTreeMap<String, Value>,
    dev: bool,
) -> Response {
    let entry = ssr::entry_url(route);
    // Production preview must hydrate from the hashed entry chunk emitted by
    // build; dev keeps the live query-addressed entry module.
    let eu = if dev {
        entry
    } else {
        crate::build::static_module_url(&entry)
    };
    // Per-route `export const ssr = false` opts into a client-only shell.
    if !cfg.ssr_enabled() || crate::router::route_ssr_disabled(cfg, route) {
        let out = SsrOutcome {
            status: 200,
            ..Default::default()
        };
        let data = page_data(
            cfg,
            req,
            &out,
            &eu,
            &params.clone().into_iter().collect(),
            dev,
        );
        let doc = ssr::render_document(cfg, &out, &data, dev);
        let mut r = Response::html(200, doc);
        r.set_header("cache-control", "no-store");
        return r;
    }
    let out = ssr::render_page(cfg, routes, route, req, params);
    if let Some(loc) = &out.redirect {
        let status = if (300..400).contains(&out.status) {
            out.status
        } else {
            307
        };
        let mut r = Response::redirect(loc, status);
        r.set_header("cache-control", "no-store");
        return r;
    }
    if let Some(err) = &out.error {
        let doc = ssr::error_document(
            500,
            &format!("[{}] {}", out.error_code.as_deref().unwrap_or("E_SSR"), err),
            dev,
        );
        let mut r = Response::html(500, doc);
        r.set_header("cache-control", "no-store");
        return r;
    }
    let data = page_data(
        cfg,
        req,
        &out,
        &eu,
        &params.clone().into_iter().collect(),
        dev,
    );
    let doc = ssr::render_document(cfg, &out, &data, dev);
    let status = if out.status == 0 { 200 } else { out.status };
    let mut r = Response::html(status, doc);
    r.set_header("cache-control", "no-store");
    r
}

/// Server actions: POST /_sofuu/action/<id> with same-origin CSRF checks.
pub fn handle_action_request(cfg: &LoadedConfig, routes: &RouteTable, req: &Request) -> Response {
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
    let path = req.path.clone();
    let id = &path["/_sofuu/action/".len()..];
    let body: Value = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(_) => {
            return Response::json_error(
                400,
                "E_ACTION_BAD_JSON",
                "Server action body must be valid JSON",
            )
        }
    };
    let args = body
        .get("args")
        .and_then(|a| a.as_array())
        .cloned()
        .unwrap_or_default();
    let out = api::run_action(cfg, routes, id, args);
    api_outcome_response(out)
}

/// Turn a middleware rewrite URL (absolute or path-relative) into a Request.
pub(crate) fn rewrite_request(req: &Request, url: &str) -> Request {
    let mut target = url.trim().to_string();
    if let Some(pos) = target.find("://") {
        let after = &target[pos + 3..];
        target = match after.find('/') {
            Some(i) => after[i..].to_string(),
            None => "/".to_string(),
        };
    }
    if !target.starts_with('/') {
        target = format!("/{}", target);
    }
    let (path, query) = http::parse_target(&target);
    let mut r = req.clone();
    r.target = target;
    r.path = path;
    r.query = query;
    r
}

/// Core dev request dispatch (everything except websocket, SSE and AI streaming).
pub fn handle_dev_request(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    req: &Request,
    hub: Option<&Arc<HmrHub>>,
) -> Response {
    dispatch_dev_request(cfg, routes, req, hub, true)
}

pub(crate) fn dispatch_dev_request(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    req: &Request,
    hub: Option<&Arc<HmrHub>>,
    allow_middleware: bool,
) -> Response {
    let method = req.method.to_ascii_uppercase();
    let path = req.path.clone();

    // middleware.{ts,js}: runs before page/API/static dispatch except for
    // framework-internal module requests. A rewrite re-dispatches once without
    // re-running middleware, so a rewrite can never loop.
    if allow_middleware && (!path.starts_with("/_sofuu/") || path.starts_with("/_sofuu/action/")) {
        match api::run_middleware(cfg, routes, req) {
            api::MiddlewareOutcome::Next => {}
            api::MiddlewareOutcome::Response(out) => return api_outcome_response(out),
            api::MiddlewareOutcome::Rewrite(url) => {
                let rewritten = rewrite_request(req, &url);
                return dispatch_dev_request(cfg, routes, &rewritten, hub, false);
            }
        }
    }

    if let Some(r) = crate::proxy::try_proxy(cfg, req) {
        return r;
    }

    if method == "OPTIONS" && path.starts_with("/api/") {
        let mut r = Response::new(204);
        r.set_header("access-control-allow-origin", "*");
        r.set_header("access-control-allow-methods", "GET, POST, OPTIONS");
        r.set_header(
            "access-control-allow-headers",
            "Content-Type, Authorization",
        );
        return r;
    }

    // Server actions: POST /_sofuu/action/<id> (same-origin CSRF checked).
    if path.starts_with("/_sofuu/action/") {
        return handle_action_request(cfg, routes, req);
    }

    // Virtual modules, manifests, HMR endpoints.
    if path.starts_with("/_sofuu/") {
        if path == "/_sofuu/ws" || path == "/_sofuu/live" {
            return Response::json_error(
                426,
                "E_UPGRADE",
                "This endpoint requires a websocket / event-stream connection",
            );
        }
        return virtual_response_with_hub(cfg, routes, &req.target, hub);
    }

    // API routes (filesystem routes take precedence; AI routes handled in the accept loop).
    if let Some(m) = routes.match_api(&path) {
        let a = &routes.apis[m.index];
        let allowed = a.methods.is_empty()
            || a.methods.iter().any(|x| x.eq_ignore_ascii_case(&method))
            || method == "HEAD" && a.methods.iter().any(|x| x.eq_ignore_ascii_case("GET"));
        if !allowed {
            let allow = a.methods.join(", ");
            let mut r = Response::json_error(
                405,
                "E_API_METHOD",
                &format!(
                    "Method {} is not allowed for {} (allowed: {})",
                    method, path, allow
                ),
            );
            r.set_header("allow", allow);
            return r;
        }
        let out = api::run_api(cfg, routes, a, req, &m.params);
        return api_outcome_response(out);
    }
    if path.starts_with("/api/") {
        return Response::json_error(404, "E_API_404", &format!("No API route matches {}", path));
    }

    // Page routes.
    if method == "GET" || method == "HEAD" {
        if let Some(m) = routes.match_page(&path) {
            let route = &routes.pages[m.index];
            return render_page_response(cfg, routes, route, req, &m.params, true);
        }
    }

    // Public/static files.
    if method == "GET" || method == "HEAD" {
        if let Some(r) = try_static_asset(cfg, &path) {
            return r;
        }
    }

    // Direct module requests (e.g. a browser or test fetching /app/page.tsx, /app/globals.css).
    if method == "GET" || method == "HEAD" {
        let looks_like_module = path.contains('.') || req.target.contains('?');
        if looks_like_module {
            match transform::module_for_url(cfg, routes, &req.target) {
                Ok(mut mr) => {
                    watch::record_module_imports(&req.target, &mr.imports);
                    mr.code = watch::apply_import_versions(&mr.code, &mr.imports);
                    if let Some(h) = hub {
                        watch::broadcast_clear_error(h);
                    }
                    let mut r = Response::bytes(200, &mr.content_type, mr.code.into_bytes());
                    r.set_header("cache-control", "no-store");
                    return r;
                }
                Err(e) if e.code != "E_NOT_FOUND" => {
                    return virtual_response_with_hub(cfg, routes, &req.target, hub);
                }
                Err(_) => {}
            }
        }
        return not_found_response(cfg, routes, req);
    }

    Response::json_error(
        405,
        "E_METHOD",
        &format!("Method {} is not supported", method),
    )
}

// ---- AI streaming routes --------------------------------------------------------------------

fn json_error_to_stream(stream: &mut TcpStream, status: u16, code: &str, message: &str) -> bool {
    let r = Response::json_error(status, code, message);
    let _ = r.write_to(stream, false);
    true
}

fn last_user_text(json: &Value) -> Option<String> {
    let msgs = json.get("messages")?.as_array()?;
    for m in msgs.iter().rev() {
        if m.get("role").and_then(|r| r.as_str()) == Some("user") {
            let c = m.get("content")?;
            if let Some(s) = c.as_str() {
                return Some(s.to_string());
            }
            if let Some(arr) = c.as_array() {
                let mut out = String::new();
                for part in arr {
                    if let Some(t) = part.get("text").and_then(|t| t.as_str()) {
                        out.push_str(t);
                    }
                }
                if !out.is_empty() {
                    return Some(out);
                }
            }
        }
    }
    None
}

fn write_sse_headers(stream: &mut TcpStream, mock: bool) -> std::io::Result<()> {
    let mut h = String::from("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n");
    if mock {
        h.push_str("X-Sofuu-Mock: 1\r\n");
    }
    h.push_str("\r\n");
    stream.write_all(h.as_bytes())?;
    stream.flush()
}

fn write_mock_stream(stream: &mut TcpStream, prompt: &str, kind: &str) -> bool {
    if write_sse_headers(stream, true).is_err() {
        return true;
    }
    let clipped: String = prompt.chars().take(240).collect();
    let text = format!(
        "[mock:{}] Sofuu's opt-in mock stream received: {}",
        kind, clipped
    );
    for word in text.split(' ') {
        let payload = serde_json::json!({ "delta": format!("{} ", word), "mock": true });
        if write!(stream, "data: {}\n\n", payload).is_err() {
            return true;
        }
        let _ = stream.flush();
    }
    let _ = stream.write_all(b"data: [DONE]\n\n");
    let _ = stream.flush();
    true
}

fn ai_http_status(e: &AiError) -> u16 {
    match e.code.as_str() {
        "E_DEV_NO_MODEL" => 503,
        "E_DEV_AI_TIMEOUT" => 504,
        _ => 502,
    }
}

/// Handle POST /api/chat and /api/completion with true SSE streaming. Returns true if handled.
pub fn try_handle_ai_stream(
    stream: &mut TcpStream,
    req: &Request,
    routes: &RouteTable,
    ai: &Option<AiWorker>,
    mock: bool,
) -> bool {
    if req.method != "POST" {
        return false;
    }
    let path = req.path.as_str();
    if path != "/api/chat" && path != "/api/completion" {
        return false;
    }
    if routes.match_api(path).is_some() {
        return false;
    }
    let json: Value = match serde_json::from_slice(&req.body) {
        Ok(v) => v,
        Err(e) => {
            return json_error_to_stream(
                stream,
                400,
                "E_DEV_BAD_JSON",
                &format!("invalid JSON body: {}", e),
            )
        }
    };
    if path == "/api/chat" {
        let messages = match json.get("messages").and_then(|m| m.as_array()) {
            Some(m) => m.clone(),
            None => {
                return json_error_to_stream(
                    stream,
                    400,
                    "E_DEV_BAD_REQUEST",
                    "messages must be an array",
                )
            }
        };
        let schema = json.get("schema").filter(|s| !s.is_null()).cloned();
        if mock {
            if schema.is_some() {
                return json_error_to_stream(stream, 400, "E_DEV_AI_SCHEMA_MOCK", "Schema-validated useObject streaming needs a configured model; --mock cannot satisfy a schema.");
            }
            let prompt = last_user_text(&json).unwrap_or_else(|| "Hello".to_string());
            return write_mock_stream(stream, &prompt, "chat");
        }
        let worker = match ai.as_ref() {
            Some(w) => w,
            None => return json_error_to_stream(stream, 503, "E_DEV_NO_MODEL", NO_MODEL_MSG),
        };
        let rx = match schema {
            Some(schema) => worker.chat_stream_object(&messages, schema),
            None => worker.chat_stream(&messages),
        };
        let first = match rx.recv_timeout(Duration::from_secs(300)) {
            Ok(v) => v,
            Err(_) => {
                return json_error_to_stream(
                    stream,
                    504,
                    "E_DEV_AI_TIMEOUT",
                    "AI worker did not answer in time",
                )
            }
        };
        let first = match first {
            Ok(ev) => ev,
            Err(e) => return json_error_to_stream(stream, ai_http_status(&e), &e.code, &e.message),
        };
        if write_sse_headers(stream, false).is_err() {
            return true;
        }
        let mut next = Some(Ok(first));
        loop {
            let ev = match next.take() {
                Some(e) => e,
                None => match rx.recv() {
                    Ok(e) => e,
                    Err(_) => break,
                },
            };
            match ev {
                Ok(StreamEvent::Delta(text)) => {
                    let payload = serde_json::json!({ "delta": text });
                    if write!(stream, "data: {}\n\n", payload).is_err() {
                        return true;
                    }
                    let _ = stream.flush();
                }
                Ok(StreamEvent::Done { usage }) => {
                    if let Some(u) = usage {
                        let payload = serde_json::json!({ "done": true, "usage": u });
                        let _ = write!(stream, "data: {}\n\n", payload);
                    }
                    break;
                }
                Err(e) => {
                    let payload = serde_json::json!({ "ok": false, "error": { "code": e.code, "message": e.message } });
                    let _ = write!(stream, "data: {}\n\n", payload);
                    let _ = stream.flush();
                    break;
                }
            }
        }
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
        return true;
    }
    // /api/completion
    let prompt = json
        .get("prompt")
        .and_then(|p| p.as_str())
        .unwrap_or("")
        .to_string();
    if prompt.is_empty() {
        return json_error_to_stream(
            stream,
            400,
            "E_DEV_BAD_REQUEST",
            "prompt must be a non-empty string",
        );
    }
    if mock {
        return write_mock_stream(stream, &prompt, "completion");
    }
    let worker = match ai.as_ref() {
        Some(w) => w,
        None => return json_error_to_stream(stream, 503, "E_DEV_NO_MODEL", NO_MODEL_MSG),
    };
    let messages = match json.get("messages").and_then(|m| m.as_array()) {
        Some(m) => m.clone(),
        None => vec![serde_json::json!({ "role": "user", "content": prompt })],
    };
    match worker.complete(&messages) {
        Ok(text) => {
            if write_sse_headers(stream, false).is_err() {
                return true;
            }
            let payload = serde_json::json!({ "delta": text });
            let _ = write!(stream, "data: {}\n\n", payload);
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
            true
        }
        Err(e) => json_error_to_stream(stream, ai_http_status(&e), &e.code, &e.message),
    }
}

// ---- server loop ----------------------------------------------------------------------------

pub fn serve_dev(opts: &ServeOptions) -> Result<(), String> {
    let cfg = LoadedConfig::load(&opts.root);
    // Fail closed on an unreadable/invalid sofuu.web.json policyFile before
    // any worker or socket exists.
    crate::qjs::configure_policy_file(cfg.policy_file_path())?;
    let routes = scan_routes(&cfg);
    let host = if opts.host.trim().is_empty() {
        cfg.host().to_string()
    } else {
        opts.host.clone()
    };
    let port = match opts.port {
        Some(p) => p,
        None => cfg.port(),
    };
    let listener = TcpListener::bind((host.as_str(), port))
        .map_err(|e| format!("sofuu-web: cannot bind {}:{}: {}", host, port, e))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let url = format!("http://{}:{}", host, addr.port());
    println!("Sofuu web dev server: {}", url);
    println!("  root: {}", cfg.root.display());
    println!(
        "  routes: {} page(s), {} API route(s)",
        routes.pages.len(),
        routes.apis.len()
    );
    if opts.mock {
        println!("  AI: opt-in mock stream (--mock)");
    } else if ai_configured(opts.model.as_deref(), &cfg.root) {
        println!("  AI: configured");
    } else {
        println!("  AI: no model configured (use --model or --mock)");
    }
    if opts.open {
        open_browser(&url);
    }

    let hub = HmrHub::new();
    let mut watcher = if cfg.hmr_enabled() {
        Some(watch::start_watcher(
            &cfg.root,
            hub.clone(),
            Some(cfg.out_dir.clone()),
        ))
    } else {
        None
    };

    let mut ai: Option<AiWorker> = if opts.mock {
        None
    } else if ai_configured(opts.model.as_deref(), &cfg.root) {
        match AiWorker::spawn(opts.model.as_deref(), &cfg.root) {
            Ok(w) => Some(w),
            Err(e) => {
                eprintln!(
                    "sofuu-web: AI worker not started: [{}] {}",
                    e.code, e.message
                );
                None
            }
        }
    } else {
        None
    };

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
        if req.path == "/_sofuu/ws" {
            let hub2 = hub.clone();
            let _ = thread::Builder::new()
                .name("sofuu-web-ws".into())
                .spawn(move || {
                    ws::handle_ws(stream, &req, hub2);
                });
            continue;
        }
        if req.path == "/_sofuu/live" {
            let hub2 = hub.clone();
            let _ = thread::Builder::new()
                .name("sofuu-web-sse".into())
                .spawn(move || {
                    ws::handle_sse(stream, hub2);
                });
            continue;
        }
        if try_handle_ai_stream(&mut stream, &req, &routes, &ai, opts.mock) {
            continue;
        }
        // Streaming SSR composes with middleware: run middleware first (auth,
        // redirects, rewrites). On Next or Rewrite, the page route (possibly
        // rewritten) may still stream a Suspense graph; a Response short-circuits.
        if req.method.eq_ignore_ascii_case("GET")
            && routes.middleware.is_some()
            && !req.path.starts_with("/_sofuu/")
        {
            match api::run_middleware(&cfg, &routes, &req) {
                api::MiddlewareOutcome::Next => {
                    if crate::ssr_stream::try_handle_streaming(&mut stream, &cfg, &routes, &req) {
                        continue;
                    }
                    let resp = dispatch_dev_request(&cfg, &routes, &req, Some(&hub), false);
                    let _ = resp.write_to(&mut stream, false);
                    continue;
                }
                api::MiddlewareOutcome::Rewrite(url) => {
                    let rewritten = rewrite_request(&req, &url);
                    if crate::ssr_stream::try_handle_streaming(
                        &mut stream,
                        &cfg,
                        &routes,
                        &rewritten,
                    ) {
                        continue;
                    }
                    let resp =
                        dispatch_dev_request(&cfg, &routes, &rewritten, Some(&hub), false);
                    let _ = resp.write_to(&mut stream, false);
                    continue;
                }
                api::MiddlewareOutcome::Response(out) => {
                    let resp = api_outcome_response(out);
                    let _ = resp.write_to(&mut stream, false);
                    continue;
                }
            }
        }
        if crate::ssr_stream::try_handle_streaming(&mut stream, &cfg, &routes, &req) {
            continue;
        }
        let resp = handle_dev_request(&cfg, &routes, &req, Some(&hub));
        let head_only = req.method.eq_ignore_ascii_case("HEAD");
        let _ = resp.write_to(&mut stream, head_only);
    }
    if let Some(w) = &mut watcher {
        w.stop();
    }
    if let Some(mut w) = ai.take() {
        w.shutdown();
    }
    Ok(())
}
