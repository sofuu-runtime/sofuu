//! Server-side rendering through QuickJS.
//!
//! Builds a module map (URL -> transformed JS) by BFS from the SSR bootstrap
//! and the route entry module, then evaluates the bootstrap in a fresh QuickJS
//! runtime whose module loader resolves URLs from that map.

use std::collections::{BTreeMap, HashMap, VecDeque};

use serde_json::{json, Value};

use crate::config::LoadedConfig;
use crate::http::Request;
use crate::qjs::{self, Qjs};
use crate::router::{PageRoute, RouteTable};
use crate::transform;
use crate::util;

#[derive(Debug, Clone, Default)]
pub struct SsrOutcome {
    pub status: u16,
    pub html: String,
    pub metadata: Value,
    pub css: Vec<(String, String)>,
    pub redirect: Option<String>,
    pub error: Option<String>,
    pub error_code: Option<String>,
}

impl SsrOutcome {
    pub fn is_error(&self) -> bool {
        self.error.is_some()
    }
}

pub(crate) const SSR_BOOTSTRAP_URL: &str = "/_sofuu/ssr-bootstrap.js";
const MAX_MODULES: usize = 700;
pub(crate) const SSR_TIMEOUT_MS: u64 = 12_000;

/// Build URL -> module source for the SSR module loader.
pub fn build_module_map(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    entry_url: &str,
) -> Result<HashMap<String, String>, String> {
    let mut map: HashMap<String, String> = HashMap::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(SSR_BOOTSTRAP_URL.to_string());
    queue.push_back(entry_url.to_string());
    while let Some(url) = queue.pop_front() {
        if map.contains_key(&url) {
            continue;
        }
        if map.len() >= MAX_MODULES {
            return Err(format!("sofuu-web: SSR module graph exceeds {} modules (check for an import cycle or runaway dependency)", MAX_MODULES));
        }
        let mr = transform::module_for_url_server(cfg, routes, &url)
            .map_err(|e| format!("[{}] {} (while loading {})", e.code, e.message, url))?;
        // Seed the dev HMR dependency graph from the SSR module walk too.
        crate::watch::record_module_imports(&url, &mr.imports);
        if !mr.is_js {
            continue;
        }
        for imp in &mr.imports {
            if !map.contains_key(imp) {
                queue.push_back(imp.clone());
            }
        }
        map.insert(url, mr.code);
    }
    Ok(map)
}

pub fn entry_url(route: &PageRoute) -> String {
    format!("/_sofuu/entry.js?route={}", route.id)
}

/// Render a page route for a request. Never panics: errors come back as SsrOutcome.
pub fn render_page(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    route: &PageRoute,
    req: &Request,
    params: &BTreeMap<String, Value>,
) -> SsrOutcome {
    let eu = entry_url(route);
    let map = match build_module_map(cfg, routes, &eu) {
        Ok(m) => m,
        Err(e) => {
            return SsrOutcome {
                status: 500,
                error: Some(e.clone()),
                error_code: Some("E_SSR_BUILD".to_string()),
                ..Default::default()
            }
        }
    };
    let search = match req.target.find('?') {
        Some(i) => format!("?{}", &req.target[i + 1..]),
        None => String::new(),
    };
    let search_params: Value = serde_json::to_value(&req.query).unwrap_or_else(|_| json!({}));
    let input = json!({
        "path": req.path,
        "search": search,
        "entry": eu,
        "data": {
            "params": Value::Object(params.clone().into_iter().collect()),
            "searchParams": search_params,
        }
    });
    let input_text = input.to_string();
    let bootstrap = match map.get(SSR_BOOTSTRAP_URL) {
        Some(b) => b.clone(),
        None => {
            return SsrOutcome {
                status: 500,
                error: Some("missing SSR bootstrap".into()),
                error_code: Some("E_SSR_BOOT".into()),
                ..Default::default()
            }
        }
    };

    qjs::install_modules(map);
    let mut engine = Qjs::new();
    let result: Result<Option<String>, String> = (|| {
        engine.set_global_json("__SOFUU_SSR_INPUT__", &input_text)?;
        engine.eval_module(&bootstrap, SSR_BOOTSTRAP_URL)?;
        engine.drain_until_global("__SOFUU_SSR_RESULT__", SSR_TIMEOUT_MS)
    })();
    drop(engine);
    qjs::clear_modules();

    let text = match result {
        Ok(Some(t)) => t,
        Ok(None) => {
            return SsrOutcome {
                status: 500,
                error: Some("sofuu-web SSR finished without producing a result".into()),
                error_code: Some("E_SSR_EMPTY".into()),
                ..Default::default()
            }
        }
        Err(e) => {
            return SsrOutcome {
                status: 500,
                error: Some(e),
                error_code: Some("E_SSR_EVAL".into()),
                ..Default::default()
            }
        }
    };
    outcome_from_result_text(&text)
}

/// Turn the JSON text left in `__SOFUU_SSR_RESULT__` into an outcome. Shared
/// by source SSR and the AOT bytecode server so both interpret the
/// bootstrap's result identically.
pub(crate) fn outcome_from_result_text(text: &str) -> SsrOutcome {
    let v: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            return SsrOutcome {
                status: 500,
                error: Some(format!(
                    "Invalid SSR result JSON: {} ({})",
                    e,
                    &text[..text.len().min(300)]
                )),
                error_code: Some("E_SSR_RESULT".into()),
                ..Default::default()
            }
        }
    };
    if v["ok"].as_bool() != Some(true) {
        return SsrOutcome {
            status: 500,
            error: Some(
                v["message"]
                    .as_str()
                    .unwrap_or("SSR render failed")
                    .to_string(),
            ),
            error_code: Some(v["code"].as_str().unwrap_or("E_SSR_RENDER").to_string()),
            ..Default::default()
        };
    }
    let mut css: Vec<(String, String)> = Vec::new();
    if let Some(obj) = v["css"].as_object() {
        let mut keys: Vec<&String> = obj.keys().collect();
        keys.sort();
        for k in keys {
            css.push((k.clone(), obj[k].as_str().unwrap_or("").to_string()));
        }
    }
    let status = v["status"].as_u64().unwrap_or(200) as u16;
    SsrOutcome {
        status,
        html: v["html"].as_str().unwrap_or("").to_string(),
        metadata: v.get("metadata").cloned().unwrap_or(json!({})),
        css,
        redirect: v["redirect"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string()),
        error: None,
        error_code: None,
    }
}

/// Render the project's not-found page (if one exists) for an unmatched URL.
pub fn render_not_found(
    cfg: &LoadedConfig,
    routes: &RouteTable,
    req: &Request,
) -> Option<SsrOutcome> {
    let route = transform::notfound_route(routes)?;
    Some(render_page(cfg, routes, &route, req, &BTreeMap::new()))
}

/// Build the full HTML document around an SSR outcome.
pub fn render_document(
    cfg: &LoadedConfig,
    outcome: &SsrOutcome,
    data: &Value,
    dev: bool,
) -> String {
    let title = outcome
        .metadata
        .get("title")
        .and_then(|t| t.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| cfg.title.as_str());
    let description = outcome
        .metadata
        .get("description")
        .and_then(|d| d.as_str())
        .unwrap_or("");
    let lang = outcome
        .metadata
        .get("lang")
        .and_then(|d| d.as_str())
        .unwrap_or("en");
    let mut s = String::new();
    s.push_str("<!DOCTYPE html>\n<html lang=\"");
    s.push_str(&util::html_escape(lang));
    s.push_str("\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>");
    s.push_str(&util::html_escape(title));
    s.push_str("</title>\n");
    if !description.is_empty() {
        s.push_str("<meta name=\"description\" content=\"");
        s.push_str(&util::html_escape(description));
        s.push_str("\">\n");
    }
    if let Some(robots) = outcome.metadata.get("robots").and_then(|d| d.as_str()) {
        s.push_str("<meta name=\"robots\" content=\"");
        s.push_str(&util::html_escape(robots));
        s.push_str("\">\n");
    }
    if let Some(canonical) = outcome.metadata.get("canonical").and_then(|d| d.as_str()) {
        s.push_str("<link rel=\"canonical\" href=\"");
        s.push_str(&util::html_escape(canonical));
        s.push_str("\">\n");
    }
    for (id, css) in &outcome.css {
        s.push_str("<style data-sofuu-css=\"");
        s.push_str(&util::html_escape(id));
        s.push_str("\">");
        s.push_str(&css.replace("</style", "<\\/style"));
        s.push_str("</style>\n");
    }
    s.push_str("</head>\n<body>\n<div id=\"root\">");
    s.push_str(&outcome.html);
    s.push_str("</div>\n<script id=\"__SOFUU_DATA__\" type=\"application/json\">");
    s.push_str(&util::json_for_script(data));
    s.push_str("</script>\n");
    if dev {
        s.push_str("<script>window.__SOFUU_DEV__=true;</script>\n");
    }
    s.push_str("<script type=\"module\" src=\"/_sofuu/client.js\"></script>\n</body>\n</html>\n");
    s
}

pub fn error_document(status: u16, message: &str, dev: bool) -> String {
    let title = format!("{} {}", status, crate::http::reason(status));
    let detail = if dev {
        message.to_string()
    } else {
        "The server could not render this page.".to_string()
    };
    let mut s = String::new();
    s.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>");
    s.push_str(&util::html_escape(&title));
    s.push_str("</title>\n<style>body{font-family:system-ui,sans-serif;margin:2rem;color:#222}pre{background:#f4f4f5;padding:1rem;border-radius:6px;overflow:auto;white-space:pre-wrap}</style>\n</head>\n<body>\n<h1>");
    s.push_str(&util::html_escape(&title));
    s.push_str("</h1>\n");
    if dev {
        s.push_str("<pre>");
        s.push_str(&util::html_escape(&detail));
        s.push_str("</pre>\n");
    } else {
        s.push_str("<p>The server could not render this page.</p>\n");
    }
    s.push_str("</body>\n</html>\n");
    s
}
