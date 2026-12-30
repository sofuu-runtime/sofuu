//! API route, server action and middleware execution through QuickJS.

use std::collections::{BTreeMap, HashMap, VecDeque};

use serde_json::{json, Value};

use crate::config::LoadedConfig;
use crate::http::Request;
use crate::qjs::{self, Qjs};
use crate::router::{self, ApiRoute, RouteTable};
use crate::transform;

pub(crate) const API_BOOTSTRAP_URL: &str = "/_sofuu/api-bootstrap.js";
const API_TIMEOUT_MS: u64 = 12_000;

#[derive(Debug, Clone)]
pub struct ApiOutcome {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl ApiOutcome {
    pub fn json(status: u16, v: &Value) -> Self {
        ApiOutcome {
            status,
            headers: vec![(
                "content-type".to_string(),
                "application/json; charset=utf-8".to_string(),
            )],
            body: v.to_string().into_bytes(),
        }
    }
    pub fn error(status: u16, code: &str, message: &str) -> Self {
        let outcome = if code.contains("OUTCOME_UNKNOWN") {
            "outcome_unknown"
        } else if matches!(status, 401 | 403) {
            "denied"
        } else if matches!(status, 408 | 499) {
            "cancelled"
        } else if matches!(status, 429 | 503 | 504) {
            "transient"
        } else if status == 502 {
            "outcome_unknown"
        } else if status >= 500 {
            "fatal"
        } else if status >= 400 {
            "invalid"
        } else {
            "ok"
        };
        let mut err = json!({
            "code": code,
            "message": message,
            "outcome": outcome,
            "retryable": outcome == "transient",
            "degraded": false,
        });
        if outcome == "outcome_unknown" {
            err["outcome_unknown"] = json!(true);
        }
        ApiOutcome::json(status, &json!({ "ok": false, "error": err }))
    }
}

pub fn build_api_module_map(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    root_module: &str,
) -> Result<HashMap<String, String>, String> {
    let mut map: HashMap<String, String> = HashMap::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(API_BOOTSTRAP_URL.to_string());
    queue.push_back(root_module.to_string());
    while let Some(url) = queue.pop_front() {
        if map.contains_key(&url) {
            continue;
        }
        if map.len() >= 500 {
            return Err("sofuu-web: API module graph exceeds 500 modules".to_string());
        }
        let mr = transform::module_for_url_server(cfg, routes, &url)
            .map_err(|e| format!("[{}] {} (while loading {})", e.code, e.message, url))?;
        if !mr.is_js {
            continue;
        }
        crate::watch::record_module_imports(&url, &mr.imports);
        for imp in &mr.imports {
            if !map.contains_key(imp) {
                queue.push_back(imp.clone());
            }
        }
        map.insert(url, mr.code);
    }
    Ok(map)
}

fn run_bootstrap(map: HashMap<String, String>, input: &Value) -> Result<Value, String> {
    let bootstrap = map
        .get(API_BOOTSTRAP_URL)
        .cloned()
        .ok_or_else(|| "missing API bootstrap".to_string())?;
    let input_text = input.to_string();
    qjs::install_modules(map);
    let mut engine = Qjs::new();
    let out = (|| {
        engine.set_global_json("__SOFUU_API_INPUT__", &input_text)?;
        engine.eval_module(&bootstrap, API_BOOTSTRAP_URL)?;
        engine.drain_until_global("__SOFUU_API_RESULT__", API_TIMEOUT_MS)
    })();
    drop(engine);
    qjs::clear_modules();
    match out? {
        Some(text) => serde_json::from_str(&text).map_err(|e| {
            format!(
                "Invalid API result JSON: {} ({})",
                e,
                &text[..text.len().min(200)]
            )
        }),
        None => Err("sofuu-web API runtime produced no result".to_string()),
    }
}

pub(crate) fn req_url(req: &Request) -> String {
    format!("http://{}{}", req.host(), req.target)
}

pub(crate) fn req_headers(req: &Request) -> Vec<Vec<String>> {
    req.headers
        .iter()
        .map(|(k, v)| vec![k.clone(), v.clone()])
        .collect()
}

/// Run the API/action/middleware bootstrap from AOT bytecode (no source tree).
pub(crate) fn run_bootstrap_bytecode(
    bytecodes: &HashMap<String, Vec<u8>>,
    bootstrap_name: &str,
    input: &Value,
) -> Result<Value, String> {
    let bootstrap = bytecodes
        .get(bootstrap_name)
        .cloned()
        .ok_or_else(|| format!("missing compiled bootstrap module ({})", bootstrap_name))?;
    let input_text = input.to_string();
    qjs::install_bytecode_modules(bytecodes.clone());
    let mut engine = Qjs::new();
    let out = (|| {
        engine.set_global_json("__SOFUU_API_INPUT__", &input_text)?;
        engine.eval_module_bc(&bootstrap, bootstrap_name)?;
        engine.drain_until_global("__SOFUU_API_RESULT__", API_TIMEOUT_MS)
    })();
    drop(engine);
    qjs::clear_bytecode_modules();
    match out? {
        Some(text) => serde_json::from_str(&text).map_err(|e| {
            format!(
                "Invalid API result JSON: {} ({})",
                e,
                &text[..text.len().min(200)]
            )
        }),
        None => Err("sofuu-web API runtime produced no result".to_string()),
    }
}

/// True when the request may dispatch to an API route handler.
pub(crate) fn api_result_outcome(result: &Value) -> ApiOutcome {
    if result["ok"].as_bool() != Some(true) {
        let code = result["code"]
            .as_str()
            .unwrap_or("E_API_HANDLER")
            .to_string();
        let message = result["message"]
            .as_str()
            .unwrap_or("API route failed")
            .to_string();
        return ApiOutcome::json(
            500,
            &json!({ "ok": false, "error": { "code": code, "message": message } }),
        );
    }
    let status = result["status"].as_u64().unwrap_or(200) as u16;
    let mut headers: Vec<(String, String)> = Vec::new();
    if let Some(arr) = result["headers"].as_array() {
        for pair in arr {
            if let Some(p) = pair.as_array() {
                if p.len() >= 2 {
                    headers.push((
                        p[0].as_str().unwrap_or("").to_string(),
                        p[1].as_str().unwrap_or("").to_string(),
                    ));
                }
            }
        }
    }
    ApiOutcome {
        status,
        headers,
        body: result["body"].as_str().unwrap_or("").as_bytes().to_vec(),
    }
}

/// Interpret a middleware bootstrap result (next / rewrite / response).
pub(crate) fn middleware_result_outcome(result: &Value) -> MiddlewareOutcome {
    if result["ok"].as_bool() != Some(true) {
        let code = result["code"]
            .as_str()
            .unwrap_or("E_MIDDLEWARE_FAILED")
            .to_string();
        let message = result["message"]
            .as_str()
            .unwrap_or("Middleware failed")
            .to_string();
        return MiddlewareOutcome::Response(ApiOutcome::error(500, &code, &message));
    }
    match result["kind"].as_str().unwrap_or("") {
        "next" => return MiddlewareOutcome::Next,
        "rewrite" => {
            let url = result["url"].as_str().unwrap_or("").trim().to_string();
            if url.is_empty() {
                return MiddlewareOutcome::Next;
            }
            return MiddlewareOutcome::Rewrite(url);
        }
        "response" => return MiddlewareOutcome::Response(api_outcome_from_result(result)),
        _ => {}
    }
    let status = result["status"].as_u64().unwrap_or(200) as u16;
    let body_empty = result["body"]
        .as_str()
        .map(|s| s.is_empty())
        .unwrap_or(true);
    if (status == 200 || status == 0) && body_empty {
        return MiddlewareOutcome::Next;
    }
    MiddlewareOutcome::Response(api_outcome_from_result(result))
}

/// Execute an API route handler.
pub fn run_api(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    api: &ApiRoute,
    req: &Request,
    params: &BTreeMap<String, Value>,
) -> ApiOutcome {
    let map = match build_api_module_map(cfg, routes, &api.module) {
        Ok(m) => m,
        Err(e) => return ApiOutcome::error(500, "E_API_BUILD", &e),
    };
    let body_text = String::from_utf8_lossy(&req.body).into_owned();
    let input = json!({
        "kind": "api",
        "method": req.method,
        "url": req_url(req),
        "path": req.path,
        "search": req.target.find('?').map(|i| format!("?{}", &req.target[i + 1..])).unwrap_or_default(),
        "query": req.query,
        "params": Value::Object(params.clone().into_iter().collect()),
        "headers": req_headers(req),
        "body": if req.method == "GET" || req.method == "HEAD" { Value::Null } else { Value::String(body_text) },
        "module": api.module,
    });
    let result = match run_bootstrap(map, &input) {
        Ok(v) => v,
        Err(e) => return ApiOutcome::error(500, "E_API_RUNTIME", &e),
    };
    if result["ok"].as_bool() != Some(true) {
        let code = result["code"]
            .as_str()
            .unwrap_or("E_API_HANDLER")
            .to_string();
        let message = result["message"]
            .as_str()
            .unwrap_or("API route failed")
            .to_string();
        // Surface the error text so dev overlays/logs show a real stack.
        return ApiOutcome::json(
            500,
            &json!({ "ok": false, "error": { "code": code, "message": message } }),
        );
    }
    let status = result["status"].as_u64().unwrap_or(200) as u16;
    let mut headers: Vec<(String, String)> = Vec::new();
    if let Some(arr) = result["headers"].as_array() {
        for pair in arr {
            if let Some(p) = pair.as_array() {
                if p.len() >= 2 {
                    headers.push((
                        p[0].as_str().unwrap_or("").to_string(),
                        p[1].as_str().unwrap_or("").to_string(),
                    ));
                }
            }
        }
    }
    let body = result["body"].as_str().unwrap_or("").as_bytes().to_vec();
    ApiOutcome {
        status,
        headers,
        body,
    }
}

/// Execute a server action by id. Returns the JSON body to hand to the caller.
pub fn run_action(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    action_id: &str,
    args: Vec<Value>,
) -> ApiOutcome {
    let actions = router::scan_actions(cfg);
    let action = match actions.iter().find(|a| a.id == action_id) {
        Some(a) => a.clone(),
        None => {
            return ApiOutcome::json(
                404,
                &json!({ "ok": false, "error": { "code": "E_ACTION_NOT_FOUND", "message": format!("Unknown server action: {}", action_id) } }),
            )
        }
    };
    let map = match build_api_module_map(cfg, routes, &action.module) {
        Ok(m) => m,
        Err(e) => {
            return ApiOutcome::json(
                500,
                &json!({ "ok": false, "error": { "code": "E_ACTION_BUILD", "message": e } }),
            )
        }
    };
    let input = json!({
        "kind": "action",
        "module": action.module,
        "export": action.export,
        "args": args,
    });
    let result = match run_bootstrap(map, &input) {
        Ok(v) => v,
        Err(e) => {
            return ApiOutcome::json(
                500,
                &json!({ "ok": false, "error": { "code": "E_ACTION_RUNTIME", "message": e } }),
            )
        }
    };
    if result["ok"].as_bool() != Some(true) {
        let code = result["code"]
            .as_str()
            .unwrap_or("E_ACTION_FAILED")
            .to_string();
        let message = result["message"]
            .as_str()
            .unwrap_or("Server action failed")
            .to_string();
        return ApiOutcome::json(
            500,
            &json!({ "ok": false, "error": { "code": code, "message": message } }),
        );
    }
    let mut v = json!({ "ok": true });
    if let Some(r) = result.get("result") {
        v["result"] = r.clone();
    }
    ApiOutcome::json(200, &v)
}

/// Strict-ish same-origin CSRF check for server action POSTs.
/// A present Origin must match the request Host authority; a cross-site
/// Sec-Fetch-Site is always rejected. Requests with neither header (CLI/curl
/// and native clients) are allowed; all browsers send Origin on cross-site POSTs.
pub fn action_origin_allowed(req: &Request) -> bool {
    if let Some(origin) = req.header("origin") {
        if !same_origin_authority(origin, &req.host()) {
            return false;
        }
    }
    if let Some(site) = req.header("sec-fetch-site") {
        if site.trim().eq_ignore_ascii_case("cross-site") {
            return false;
        }
    }
    true
}

fn same_origin_authority(origin: &str, host: &str) -> bool {
    let Some((scheme, rest)) = origin.split_once("://") else {
        return false;
    };
    let authority = rest.trim_end_matches('/');
    if authority.eq_ignore_ascii_case(host) {
        return true;
    }
    let default_port = if scheme.eq_ignore_ascii_case("https") {
        ":443"
    } else {
        ":80"
    };
    if let Some(h) = host.strip_suffix(default_port) {
        if authority.eq_ignore_ascii_case(h) {
            return true;
        }
    }
    if let Some(a) = authority.strip_suffix(default_port) {
        if a.eq_ignore_ascii_case(host) {
            return true;
        }
    }
    false
}

/// Result of running the project middleware for a request.
#[derive(Debug, Clone)]
pub enum MiddlewareOutcome {
    /// Continue to the normal route pipeline.
    Next,
    /// Rewrite the request URL (path + optional query) and dispatch again.
    Rewrite(String),
    /// Short-circuit with this response (redirects, auth failures, custom responses).
    Response(ApiOutcome),
}

fn api_outcome_from_result(result: &Value) -> ApiOutcome {
    let status = result["status"].as_u64().unwrap_or(200) as u16;
    let mut headers: Vec<(String, String)> = Vec::new();
    if let Some(arr) = result["headers"].as_array() {
        for pair in arr {
            if let Some(p) = pair.as_array() {
                if p.len() >= 2 {
                    headers.push((
                        p[0].as_str().unwrap_or("").to_string(),
                        p[1].as_str().unwrap_or("").to_string(),
                    ));
                }
            }
        }
    }
    ApiOutcome {
        status,
        headers,
        body: result["body"].as_str().unwrap_or("").as_bytes().to_vec(),
    }
}

/// Run middleware (middleware.ts / middleware.js).
pub fn run_middleware(cfg: &LoadedConfig, routes: &RouteTable, req: &Request) -> MiddlewareOutcome {
    let mw = match routes.middleware.clone() {
        Some(m) => m,
        None => return MiddlewareOutcome::Next,
    };
    let map = match build_api_module_map(cfg, routes, &mw) {
        Ok(m) => m,
        Err(e) => {
            return MiddlewareOutcome::Response(ApiOutcome::error(500, "E_MIDDLEWARE_BUILD", &e))
        }
    };
    let input = json!({
        "kind": "api",
        "method": req.method,
        "url": req_url(req),
        "path": req.path,
        "search": req.target.find('?').map(|i| format!("?{}", &req.target[i + 1..])).unwrap_or_default(),
        "query": req.query,
        "params": {},
        "headers": req_headers(req),
        "body": if req.method == "GET" || req.method == "HEAD" { Value::Null } else { Value::String(String::from_utf8_lossy(&req.body).into_owned()) },
        "module": mw,
        "middleware": true,
    });
    let result = match run_bootstrap(map, &input) {
        Ok(v) => v,
        Err(e) => {
            return MiddlewareOutcome::Response(ApiOutcome::error(500, "E_MIDDLEWARE_RUNTIME", &e))
        }
    };
    if result["ok"].as_bool() != Some(true) {
        let code = result["code"]
            .as_str()
            .unwrap_or("E_MIDDLEWARE_FAILED")
            .to_string();
        let message = result["message"]
            .as_str()
            .unwrap_or("Middleware failed")
            .to_string();
        return MiddlewareOutcome::Response(ApiOutcome::error(500, &code, &message));
    }
    match result["kind"].as_str().unwrap_or("") {
        "next" => return MiddlewareOutcome::Next,
        "rewrite" => {
            let url = result["url"].as_str().unwrap_or("").trim().to_string();
            if url.is_empty() {
                return MiddlewareOutcome::Next;
            }
            return MiddlewareOutcome::Rewrite(url);
        }
        "response" => return MiddlewareOutcome::Response(api_outcome_from_result(&result)),
        _ => {}
    }
    // Loose compatibility shape: a 200 response with an empty body means next().
    let status = result["status"].as_u64().unwrap_or(200) as u16;
    let body_empty = result["body"]
        .as_str()
        .map(|s| s.is_empty())
        .unwrap_or(true);
    if (status == 200 || status == 0) && body_empty {
        return MiddlewareOutcome::Next;
    }
    MiddlewareOutcome::Response(api_outcome_from_result(&result))
}
