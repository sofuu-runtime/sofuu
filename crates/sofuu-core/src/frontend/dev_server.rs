// crates/sofuu-core/src/frontend/dev_server.rs
//
// AI-Native Frontend Dev Server & File Router in Rust.
// Serves unbundled ESM, transpiles JSX/TSX on-the-fly in RAM, and handles
// AI token streaming directly over HTTP/1.1 without external daemons.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use super::build::app_title;
use super::runtime::{get_ui_js, render_html_shell};
use super::transpile::transpile;
use super::ai_worker::{ai_configured, AiError, AiWorker, StreamEvent};

static RELOAD_EPOCH: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
pub struct DevServerConfig {
    pub root_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub model_path: Option<PathBuf>,
    /// Opt-in labelled mock stream for the AI routes. Never enabled by default.
    pub mock: bool,
    /// Best-effort: open the local URL in the desktop browser after binding.
    pub open: bool,
}

#[derive(Clone, Debug)]
pub struct PreviewConfig {
    pub root_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub model_path: Option<PathBuf>,
    pub mock: bool,
}

pub fn start_dev_server(config: DevServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind(format!("{}:{}", config.host, config.port))?;
    serve_dev_listener(listener, config, true)
}

/// Bind an existing listener (used by the integration tests and the `sofuu-web`
/// companion). Returns only on a fatal accept error.
pub fn serve_dev_listener(listener: TcpListener, config: DevServerConfig, watch: bool) -> Result<(), Box<dyn std::error::Error>> {
    let addr = listener.local_addr()?;
    let cfg = Arc::new(config);
    let ai: Option<Arc<AiWorker>> = if cfg.mock {
        None
    } else {
        match AiWorker::spawn(cfg.model_path.as_deref(), &cfg.root_dir) {
            Ok(w) => Some(Arc::new(w)),
            Err(e) => {
                if ai_configured(cfg.model_path.as_deref(), &cfg.root_dir) {
                    eprintln!("[sofuu:dev_server] AI unavailable: {e}");
                }
                None
            }
        }
    };
    let print_host = if cfg.host == "0.0.0.0" { "127.0.0.1" } else { &cfg.host };
    println!("\x1b[1;36m  Sofuu dev server\x1b[0m  http://{}:{}", print_host, addr.port());
    println!("  root: {}   mode: {}", cfg.root_dir.display(), if cfg.mock { "mock AI (labelled)" } else { "native ESM + live reload" });
    if cfg.open { open_browser(&format!("http://{}:{}", print_host, addr.port())); }

    if watch {
        let watch_dir = cfg.root_dir.clone();
        thread::spawn(move || {
            let mut last_max_mtime = scan_dir_latest_mtime(&watch_dir);
            loop {
                thread::sleep(std::time::Duration::from_millis(250));
                let current_max = scan_dir_latest_mtime(&watch_dir);
                if current_max > last_max_mtime {
                    last_max_mtime = current_max;
                    RELOAD_EPOCH.fetch_add(1, Ordering::Relaxed);
                }
            }
        });
    }

    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let cfg_clone = Arc::clone(&cfg);
                let ai_clone = ai.clone();
                thread::spawn(move || {
                    if let Err(e) = handle_connection(stream, &cfg_clone, ai_clone.as_deref()) {
                        eprintln!("[sofuu:dev_server] connection error: {}", e);
                    }
                });
            }
            Err(e) => eprintln!("[sofuu:dev_server] accept error: {}", e),
        }
    }
    Ok(())
}

fn open_browser(url: &str) {
    let url = url.to_string();
    thread::spawn(move || {
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("open").arg(&url).status();
        #[cfg(all(unix, not(target_os = "macos")))]
        let _ = std::process::Command::new("xdg-open").arg(&url).status();
    });
}

fn scan_dir_latest_mtime(dir: &Path) -> std::time::SystemTime {
    let mut latest = std::time::SystemTime::UNIX_EPOCH;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.starts_with('.') || name == "node_modules" || name == "target" || name == "dist" {
                continue;
            }
            if path.is_dir() {
                let sub_latest = scan_dir_latest_mtime(&path);
                if sub_latest > latest { latest = sub_latest; }
            } else if let Ok(meta) = entry.metadata() {
                if let Ok(mtime) = meta.modified() {
                    if mtime > latest { latest = mtime; }
                }
            }
        }
    }
    latest
}

struct HttpRequest {
    method: String,
    path: String,
    _query: String,
    _headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_http_request(stream: &TcpStream) -> std::io::Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 { return Ok(None); }
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 2 { return Ok(None); }
    let method = parts[0].to_string();
    let raw_target = parts[1];
    let (path, query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (raw_target.to_string(), String::new()),
    };
    let mut headers = Vec::new();
    let mut content_length = 0usize;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 { break; }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() { break; }
        if let Some((k, v)) = trimmed.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim().to_string();
            if k == "content-length" { content_length = v.parse().unwrap_or(0); }
            headers.push((k, v));
        }
    }
    if content_length > 32 * 1024 * 1024 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "request body too large"));
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 { reader.read_exact(&mut body)?; }
    Ok(Some(HttpRequest { method, path, _query: query, _headers: headers, body }))
}

fn handle_connection(mut stream: TcpStream, cfg: &DevServerConfig, ai: Option<&AiWorker>) -> Result<(), Box<dyn std::error::Error>> {
    let req = match read_http_request(&stream) { Ok(Some(r)) => r, _ => return Ok(()) };
    let method = req.method.as_str();
    let path = req.path.as_str();

    if method == "OPTIONS" {
        let headers = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(headers.as_bytes())?;
        return Ok(());
    }

    if path == "/_sofuu/ui.js" || path == "/_sofuu/router.js" || path == "/_sofuu/ai.js" || path == "/_sofuu/store.js" {
        let ui = get_ui_js();
        return send_response(&mut stream, 200, "application/javascript; charset=utf-8", ui.as_bytes());
    }

    if path == "/_sofuu/live" {
        return handle_live_reload(&mut stream);
    }

    if method == "POST" && path == "/api/chat" {
        return handle_ai_stream(&mut stream, &req.body, cfg.mock, ai);
    }
    if method == "POST" && path == "/api/completion" {
        return handle_ai_completion(&mut stream, &req.body, cfg.mock, ai);
    }

    let clean_path = path.trim_start_matches('/');
    if (method == "GET" || method == "HEAD") && (path == "/" || (!clean_path.contains('.') && !cfg.root_dir.join(clean_path).is_file())) {
        let entry_route = detect_entry_route_for_path(&cfg.root_dir, clean_path);
        let html = render_html_shell(&entry_route, &app_title(&cfg.root_dir));
        return send_response(&mut stream, 200, "text/html; charset=utf-8", html.as_bytes());
    }

    if let Some(target_file) = resolve_file_candidate(&cfg.root_dir, clean_path) {
        let ext = target_file.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext == "jsx" || ext == "tsx" || ext == "ts" || ext == "js" || ext == "mjs" {
            let src = fs::read_to_string(&target_file)?;
            let is_ts = ext == "ts" || ext == "tsx";
            match transpile(&src, is_ts) {
                Ok(transpiled) => return send_response(&mut stream, 200, "application/javascript; charset=utf-8", transpiled.as_bytes()),
                Err(err) => {
                    let msg = serde_json::to_string(&err).unwrap_or_else(|_| "\"Transpile error\"".to_string());
                    let err_js = format!("console.error('Sofuu Transpile Error: ' + {}); throw new Error({});", msg, msg);
                    return send_response(&mut stream, 500, "application/javascript; charset=utf-8", err_js.as_bytes());
                }
            }
        }
        let mime = get_mime_type(ext);
        let bytes = fs::read(&target_file)?;
        return send_response(&mut stream, 200, mime, &bytes);
    }

    if let Some(public_file) = safe_public_file(&cfg.root_dir, clean_path) {
        let ext = public_file.extension().and_then(|s| s.to_str()).unwrap_or("");
        let bytes = fs::read(&public_file)?;
        return send_response(&mut stream, 200, get_mime_type(ext), &bytes);
    }

    if path.starts_with("/api/") {
        return send_json_error(&mut stream, 404, "E_DEV_NOT_FOUND", "API route not found");
    }
    send_response(&mut stream, 404, "text/plain; charset=utf-8", b"404 Not Found")
}

fn handle_live_reload(stream: &mut TcpStream) -> Result<(), Box<dyn std::error::Error>> {
    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()?;
    let mut current_epoch = RELOAD_EPOCH.load(Ordering::Relaxed);
    loop {
        thread::sleep(std::time::Duration::from_millis(200));
        let latest = RELOAD_EPOCH.load(Ordering::Relaxed);
        if latest > current_epoch {
            current_epoch = latest;
            if stream.write_all(b"data: reload\n\n").is_err() || stream.flush().is_err() { break; }
        } else if stream.write_all(b": ping\n\n").is_err() || stream.flush().is_err() {
            break;
        }
    }
    Ok(())
}

fn valid_clean_path(clean_path: &str) -> bool {
    if clean_path.contains('\\') || clean_path.contains('\0') { return false; }
    for comp in Path::new(clean_path).components() {
        match comp {
            Component::Normal(_) => {}
            Component::CurDir => {}
            _ => return false,
        }
    }
    true
}

fn safe_join(root: &Path, clean_path: &str) -> Option<PathBuf> {
    if !valid_clean_path(clean_path) { return None; }
    let root_canon = root.canonicalize().ok()?;
    let p = root.join(clean_path);
    let c = p.canonicalize().ok()?;
    if c.starts_with(&root_canon) && c.is_file() { Some(c) } else { None }
}

fn safe_public_file(root: &Path, clean_path: &str) -> Option<PathBuf> {
    safe_join(&root.join("public"), clean_path)
}

pub(crate) fn resolve_file_candidate(root: &Path, clean_path: &str) -> Option<PathBuf> {
    if let Some(p) = safe_join(root, clean_path) { return Some(p); }
    if !valid_clean_path(clean_path) { return None; }
    let exts = ["jsx", "tsx", "js", "ts", "mjs", "mts", "json", "css", "svg"];
    for ext in exts {
        let c = format!("{}.{}", clean_path, ext);
        if let Some(p) = safe_join(root, &c) { return Some(p); }
    }
    let index_exts = ["index.jsx", "index.tsx", "index.js", "index.ts", "index.mjs", "index.mts"];
    for ix in index_exts {
        let c = format!("{}/{}", clean_path.trim_end_matches('/'), ix);
        if let Some(p) = safe_join(root, &c) { return Some(p); }
    }
    None
}

pub(crate) fn detect_entry_route_for_path(root: &Path, clean_path: &str) -> String {
    if !clean_path.is_empty() {
        let candidates = [
            format!("app/{}/page.jsx", clean_path),
            format!("app/{}/page.tsx", clean_path),
            format!("app/{}/page.js", clean_path),
            format!("pages/{}.jsx", clean_path),
            format!("pages/{}.tsx", clean_path),
            format!("pages/{}.js", clean_path),
        ];
        for c in &candidates {
            if root.join(c).exists() { return format!("/{}", c); }
        }
    }
    detect_entry_route(root)
}

pub(crate) fn detect_entry_route(root: &Path) -> String {
    let candidates = [
        "app/page.jsx", "app/page.tsx", "app/page.js",
        "pages/index.jsx", "pages/index.tsx", "pages/index.js",
        "src/App.jsx", "src/App.tsx",
    ];
    for c in &candidates {
        if root.join(c).exists() { return format!("/{}", c); }
    }
    "/app/page.jsx".to_string()
}

fn last_user_text(json: &serde_json::Value) -> Option<String> {
    let messages = json.get("messages")?.as_array()?;
    for m in messages.iter().rev() {
        if m.get("role").and_then(|r| r.as_str()).map(|r| r == "user").unwrap_or(false) {
            match m.get("content") {
                Some(serde_json::Value::String(s)) => return Some(s.clone()),
                Some(serde_json::Value::Array(parts)) => {
                    let mut out = String::new();
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(|t| t.as_str()) { out.push_str(t); }
                    }
                    if !out.is_empty() { return Some(out); }
                }
                _ => {}
            }
        }
    }
    messages.last().and_then(|m| m.get("content")).and_then(|c| c.as_str()).map(str::to_string)
}

fn ai_error_payload(code: &str, message: &str) -> serde_json::Value {
    serde_json::json!({ "ok": false, "error": { "code": code, "message": message } })
}

fn send_json(stream: &mut TcpStream, status: u16, value: &serde_json::Value) -> Result<(), Box<dyn std::error::Error>> {
    let body = serde_json::to_vec(value)?;
    send_response(stream, status, "application/json; charset=utf-8", &body)
}

fn send_json_error(stream: &mut TcpStream, status: u16, code: &str, message: &str) -> Result<(), Box<dyn std::error::Error>> {
    send_json(stream, status, &ai_error_payload(code, message))
}

fn mock_stream(stream: &mut TcpStream, prompt: &str, kind: &str) -> Result<(), Box<dyn std::error::Error>> {
    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nX-Sofuu-Mock: 1\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()?;
    let clipped: String = prompt.chars().take(240).collect();
    let text = format!("[mock:{kind}] Sofuu's opt-in mock stream received: {clipped}");
    for word in text.split(' ') {
        let payload = serde_json::json!({ "delta": format!("{} ", word), "mock": true });
        stream.write_all(format!("data: {}\n\n", payload).as_bytes())?;
        stream.flush()?;
    }
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()?;
    Ok(())
}

const NO_MODEL_MSG: &str = "No AI model or provider is configured. Pass --model <path>, configure a provider via models.json, sofuu.web.json ai, or provider API-key env, or pass --mock for a labelled mock stream.";

fn write_sse_headers(stream: &mut TcpStream) -> Result<(), Box<dyn std::error::Error>> {
    let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
    stream.write_all(headers.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn ai_http_status(e: &AiError) -> u16 {
    match e.code.as_str() {
        "E_DEV_NO_MODEL" => 503,
        "E_DEV_AI_TIMEOUT" => 504,
        _ => 502,
    }
}

fn handle_ai_stream(stream: &mut TcpStream, body: &[u8], mock: bool, worker: Option<&AiWorker>) -> Result<(), Box<dyn std::error::Error>> {
    let json: serde_json::Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return send_json_error(stream, 400, "E_DEV_BAD_JSON", &format!("invalid JSON body: {e}")),
    };
    let messages = match json.get("messages").and_then(|m| m.as_array()) {
        Some(m) => m.clone(),
        None => return send_json_error(stream, 400, "E_DEV_BAD_REQUEST", "`messages` must be an array"),
    };
    if mock {
        return mock_stream(stream, &last_user_text(&json).unwrap_or_else(|| "Hello".into()), "chat");
    }
    let worker = match worker {
        Some(w) => w,
        None => return send_json_error(stream, 503, "E_DEV_NO_MODEL", NO_MODEL_MSG),
    };
    let rx = worker.chat_stream(&messages);
    let first = match rx.recv_timeout(std::time::Duration::from_secs(300)) {
        Ok(v) => v,
        Err(_) => return send_json_error(stream, 504, "E_DEV_AI_TIMEOUT", "AI worker did not answer in time"),
    };
    let first = match first {
        Ok(ev) => ev,
        Err(e) => return send_json_error(stream, ai_http_status(&e), &e.code, &e.message),
    };
    write_sse_headers(stream)?;
    let mut next: Option<Result<StreamEvent, AiError>> = Some(Ok(first));
    loop {
        let ev = match next.take() {
            Some(e) => e,
            None => match rx.recv() { Ok(e) => e, Err(_) => break },
        };
        match ev {
            Ok(StreamEvent::Delta(text)) => {
                let payload = serde_json::json!({ "delta": text });
                stream.write_all(format!("data: {}\n\n", payload).as_bytes())?;
                stream.flush()?;
            }
            Ok(StreamEvent::Done { usage }) => {
                if let Some(u) = usage {
                    let payload = serde_json::json!({ "done": true, "usage": u });
                    stream.write_all(format!("data: {}\n\n", payload).as_bytes())?;
                }
                break;
            }
            Err(e) => {
                let payload = ai_error_payload(&e.code, &e.message);
                stream.write_all(format!("data: {}\n\n", payload).as_bytes())?;
                stream.flush()?;
                break;
            }
        }
    }
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()?;
    Ok(())
}

fn handle_ai_completion(stream: &mut TcpStream, body: &[u8], mock: bool, worker: Option<&AiWorker>) -> Result<(), Box<dyn std::error::Error>> {
    let json: serde_json::Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return send_json_error(stream, 400, "E_DEV_BAD_JSON", &format!("invalid JSON body: {e}")),
    };
    let prompt = json.get("prompt").and_then(|p| p.as_str()).unwrap_or("").to_string();
    if prompt.is_empty() {
        return send_json_error(stream, 400, "E_DEV_BAD_REQUEST", "`prompt` must be a non-empty string");
    }
    if mock { return mock_stream(stream, &prompt, "completion"); }
    let worker = match worker {
        Some(w) => w,
        None => return send_json_error(stream, 503, "E_DEV_NO_MODEL", NO_MODEL_MSG),
    };
    let messages = match json.get("messages").and_then(|m| m.as_array()) {
        Some(m) => m.clone(),
        None => vec![serde_json::json!({ "role": "user", "content": prompt })],
    };
    match worker.complete(&messages) {
        Ok(text) => {
            write_sse_headers(stream)?;
            let payload = serde_json::json!({ "delta": text });
            stream.write_all(format!("data: {}\n\n", payload).as_bytes())?;
            stream.write_all(b"data: [DONE]\n\n")?;
            stream.flush()?;
            Ok(())
        }
        Err(e) => send_json_error(stream, ai_http_status(&e), &e.code, &e.message),
    }
}


fn status_text(status: u16) -> &'static str {
    match status {
        200 => "200 OK",
        204 => "204 No Content",
        400 => "400 Bad Request",
        404 => "404 Not Found",
        405 => "405 Method Not Allowed",
        500 => "500 Internal Server Error",
        502 => "502 Bad Gateway",
        503 => "503 Service Unavailable",
        504 => "504 Gateway Timeout",
        _ => "200 OK",
    }
}

fn send_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let headers = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        status_text(status), content_type, body.len()
    );
    stream.write_all(headers.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

pub(crate) fn get_mime_type(ext: &str) -> &'static str {
    match ext {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "wasm" => "application/wasm",
        _ => "application/octet-stream",
    }
}

/// Serve a production `dist/` without any file watcher.
pub fn start_preview_server(config: PreviewConfig) -> Result<(), Box<dyn std::error::Error>> {
    let root = config.root_dir.canonicalize().unwrap_or(config.root_dir.clone());
    let dist = if root.join("dist").is_dir() { root.join("dist") } else if root.join("index.html").is_file() { root.clone() } else {
        return Err(format!("no built app in {} (run `sofuu build` first)", root.display()).into());
    };
    let listener = TcpListener::bind(format!("{}:{}", config.host, config.port))?;
    let addr = listener.local_addr()?;
    let cfg = Arc::new(config);
    let print_host = if cfg.host == "0.0.0.0" { "127.0.0.1" } else { &cfg.host };
    println!("\x1b[1;36m  Sofuu preview\x1b[0m  http://{}:{}", print_host, addr.port());
    println!("  serving {}   mode: {}", dist.display(), if cfg.mock { "mock AI (labelled)" } else { "static + AI" });
    let ai: Option<Arc<AiWorker>> = if cfg.mock {
        None
    } else {
        match AiWorker::spawn(cfg.model_path.as_deref(), &root) {
            Ok(w) => Some(Arc::new(w)),
            Err(e) => {
                if ai_configured(cfg.model_path.as_deref(), &root) {
                    eprintln!("[sofuu:preview] AI unavailable: {e}");
                }
                None
            }
        }
    };
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let cfg = Arc::clone(&cfg);
                let dist = dist.clone();
                let ai = ai.clone();
                thread::spawn(move || {
                    if let Err(e) = handle_preview_connection(stream, &dist, &cfg, ai.as_deref()) {
                        eprintln!("[sofuu:preview] connection error: {}", e);
                    }
                });
            }
            Err(e) => eprintln!("[sofuu:preview] accept error: {}", e),
        }
    }
    Ok(())
}

fn handle_preview_connection(mut stream: TcpStream, dist: &Path, cfg: &PreviewConfig, ai: Option<&AiWorker>) -> Result<(), Box<dyn std::error::Error>> {
    let req = match read_http_request(&stream) { Ok(Some(r)) => r, _ => return Ok(()) };
    let method = req.method.as_str();
    let path = req.path.as_str();
    if method == "OPTIONS" {
        let headers = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        stream.write_all(headers.as_bytes())?;
        return Ok(());
    }
    if method == "POST" && path == "/api/chat" {
        return handle_ai_stream(&mut stream, &req.body, cfg.mock, ai);
    }
    if method == "POST" && path == "/api/completion" {
        return handle_ai_completion(&mut stream, &req.body, cfg.mock, ai);
    }
    if method != "GET" && method != "HEAD" {
        return send_json_error(&mut stream, 405, "E_DEV_METHOD", "method not allowed");
    }
    if let Some((mime, bytes)) = super::build::read_dist_file(dist, path) {
        return send_response(&mut stream, 200, &mime, &bytes);
    }
    if !path.trim_start_matches('/').contains('.') {
        if let Some((mime, bytes)) = super::build::read_dist_file(dist, "/index.html") {
            return send_response(&mut stream, 200, &mime, &bytes);
        }
    }
    if path.starts_with("/api/") {
        return send_json_error(&mut stream, 404, "E_DEV_NOT_FOUND", "API route not found");
    }
    send_response(&mut stream, 404, "text/plain; charset=utf-8", b"404 Not Found")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::SocketAddr;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(1);

    fn app_dir(files: &[(&str, &str)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-frontend-test-{}-{}",
            std::process::id(),
            NEXT_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        for (rel, content) in files {
            let p = dir.join(rel);
            if let Some(parent) = p.parent() { fs::create_dir_all(parent).unwrap(); }
            fs::write(p, content).unwrap();
        }
        dir
    }

    fn start(root: &Path, mock: bool) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = DevServerConfig {
            root_dir: root.to_path_buf(),
            host: "127.0.0.1".into(),
            port: 0,
            model_path: None,
            mock,
            open: false,
        };
        thread::spawn(move || { let _ = serve_dev_listener(listener, cfg, false); });
        addr
    }

    fn http(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let body = body.unwrap_or("");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
        let status = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|s| s.parse().ok()).unwrap_or(0);
        (status, head.to_string(), body.to_string())
    }

    #[test]
    fn html_shell_has_configurable_title_and_never_chatgpt() {
        let root = app_dir(&[("app/page.jsx", "export default function Page() { return <h1>Hello</h1>; }\n")]);
        let addr = start(&root, false);
        let (status, _, body) = http(addr, "GET", "/", None);
        assert_eq!(status, 200);
        assert!(body.contains("<title>Sofuu App</title>"), "body: {body}");
        assert!(!body.contains("ChatGPT"), "the shell must not hardcode the old title");
        assert!(body.contains("/app/page.jsx"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn ai_chat_fails_closed_503_without_model_provider() {
        let root = app_dir(&[("app/page.jsx", "export default function Page() { return <div/>; }\n")]);
        let addr = start(&root, false);
        for path in ["/api/chat", "/api/completion"] {
            let body = r#"{"messages":[{"role":"user","content":"hello"}],"prompt":"hello"}"#;
            let (status, _, resp_body) = http(addr, "POST", path, Some(body));
            assert_eq!(status, 503, "{path}: {resp_body}");
            let v: serde_json::Value = serde_json::from_str(&resp_body).unwrap_or_else(|e| panic!("{path}: {e}: {resp_body}"));
            assert_eq!(v["ok"], serde_json::json!(false));
            assert_eq!(v["error"]["code"], "E_DEV_NO_MODEL");
            assert!(v["error"]["message"].as_str().unwrap_or("").contains("No AI model"));
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn mock_ai_stream_is_explicitly_opt_in_and_labelled() {
        let root = app_dir(&[("app/page.jsx", "export default function Page() { return <div/>; }\n")]);
        let addr = start(&root, true);
        let body = r#"{"messages":[{"role":"user","content":"hi there"}]}"#;
        let (status, head, resp) = http(addr, "POST", "/api/chat", Some(body));
        assert_eq!(status, 200, "{resp}");
        assert!(head.to_ascii_lowercase().contains("x-sofuu-mock: 1"));
        assert!(resp.contains("[mock:chat]"), "{resp}");
        assert!(resp.contains("\"mock\":true"));
        assert!(resp.contains("data: [DONE]"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn source_requests_reject_traversal() {
        let root = app_dir(&[("app/page.jsx", "export default function Page() { return <div/>; }\n"), ("secret.txt", "nope")]);
        let addr = start(&root, false);
        let (status, _, _) = http(addr, "GET", "/../secret.txt", None);
        assert_ne!(status, 200);
        let (status, _, _) = http(addr, "GET", "/app/page.jsx", None);
        assert_eq!(status, 200);
        let _ = fs::remove_dir_all(&root);
    }
}
