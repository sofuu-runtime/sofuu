//! End-to-end integration tests for the sofuu-web CLI + dev/preview servers.
//! Every test drives the real binary over raw TCP (no test-only hooks).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("app")
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_sofuu-web")
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn start(args: Vec<String>, port: u16) -> Server {
    let mut child = Command::new(bin())
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|e| panic!("cannot spawn {}: {}", bin(), e));
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(Some(st)) = child.try_wait() {
            panic!("server exited before listening ({:?}): {:?}", st, args);
        }
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Server { child, port };
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!(
                "server did not listen on port {} within 30s: {:?}",
                port, args
            );
        }
        thread::sleep(Duration::from_millis(40));
    }
}

fn start_dev(extra: &[&str]) -> Server {
    start_dev_at(&fixture_root(), extra)
}

fn start_dev_at(root: &Path, extra: &[&str]) -> Server {
    let port = free_port();
    let mut args: Vec<String> = vec![
        "dev".into(),
        root.to_string_lossy().into_owned(),
        "--port".into(),
        port.to_string(),
        "--host".into(),
        "127.0.0.1".into(),
    ];
    for e in extra {
        args.push((*e).to_string());
    }
    start(args, port)
}

#[derive(Debug, Clone)]
struct Resp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Resp {
    fn header(&self, name: &str) -> Option<&str> {
        let n = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| *k == n)
            .map(|(_, v)| v.as_str())
    }
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn parse_resp(raw: &[u8]) -> Resp {
    let split = find_sub(raw, b"\r\n\r\n").unwrap_or_else(|| {
        panic!(
            "no HTTP header terminator in {:?}",
            String::from_utf8_lossy(&raw[..raw.len().min(400)])
        )
    });
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or_else(|| panic!("bad status line: {}", status_line));
    let mut headers = Vec::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    Resp {
        status,
        headers,
        body: raw[split + 4..].to_vec(),
    }
}

fn request(
    port: u16,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> Resp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    s.set_write_timeout(Some(Duration::from_secs(30))).unwrap();
    let mut req = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n",
        method, path, port
    );
    for (k, v) in headers {
        req.push_str(&format!("{}: {}\r\n", k, v));
    }
    if let Some(b) = body {
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).unwrap();
    if let Some(b) = body {
        s.write_all(b).unwrap();
    }
    s.flush().unwrap();
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    assert!(!raw.is_empty(), "empty response for {} {}", method, path);
    parse_resp(&raw)
}

fn get(port: u16, path: &str) -> Resp {
    request(port, "GET", path, &[], None)
}

fn post_json(port: u16, path: &str, body: &str) -> Resp {
    request(
        port,
        "POST",
        path,
        &[("Content-Type", "application/json")],
        Some(body.as_bytes()),
    )
}

fn sse_deltas(body: &str) -> String {
    let mut out = String::new();
    for line in body.lines() {
        let Some(rest) = line.strip_prefix("data: ") else {
            continue;
        };
        if rest.trim() == "[DONE]" {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(rest) {
            if let Some(d) = v.get("delta").and_then(|d| d.as_str()) {
                out.push_str(d);
            }
        }
    }
    out
}

fn assert_contains(text: &str, needle: &str) {
    assert!(
        text.contains(needle),
        "expected to find {:?} in:\n{}",
        needle,
        &text[..text.len().min(3000)]
    );
}

#[test]
fn help_and_version() {
    let out = Command::new(bin()).arg("--help").output().unwrap();
    assert!(out.status.success(), "--help should exit 0");
    let s = String::from_utf8_lossy(&out.stdout);
    assert_contains(&s, "sofuu-web dev");
    assert_contains(&s, "sofuu-web build");
    assert_contains(&s, "sofuu-web preview");

    let out = Command::new(bin()).arg("--version").output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert_contains(&s, "sofuu-web ");
    assert_contains(&s, env!("CARGO_PKG_VERSION"));

    let out = Command::new(bin()).arg("bogus-command").output().unwrap();
    assert!(!out.status.success());
}

#[test]
fn dev_ssr_pages_metadata_layout_redirect_and_404() {
    let srv = start_dev(&[]);
    let p = srv.port;

    // Home: SSR HTML, metadata, layout + CSS, hydration data and dev flag.
    let r = get(p, "/");
    assert_eq!(r.status, 200, "home body: {}", r.text());
    assert!(r.header("content-type").unwrap_or("").contains("text/html"));
    let t = r.text();
    assert_contains(&t, "<h1>Hello Sofuu</h1>");
    assert_contains(&t, "<title>Sofuu Test Home</title>");
    assert_contains(
        &t,
        "name=\"description\" content=\"Hello from the sofuu-web fixture\"",
    );
    assert_contains(&t, "sofuu-web fixture");
    assert_contains(&t, "class=\"shell\"");
    assert_contains(&t, "<style data-sofuu-css");
    assert_contains(&t, "window.__SOFUU_DEV__=true");
    assert_contains(&t, "id=\"__SOFUU_DATA__\"");
    assert_contains(&t, "/_sofuu/client.js");

    // About page.
    let r = get(p, "/about");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "About this fixture");
    assert_contains(&r.text(), "sofuu-web fixture");

    // Dynamic route with route params and query string.
    let r = get(p, "/posts/hello-world?q=abc");
    assert_eq!(r.status, 200, "post body: {}", r.text());
    assert_contains(&r.text(), "Post: hello-world");
    assert_contains(&r.text(), "query: abc");
    assert_contains(&r.text(), "<title>Post</title>");

    // Redirect page.
    let r = get(p, "/redirect");
    assert!(
        r.status == 307 || r.status == 302,
        "redirect status {}",
        r.status
    );
    assert_eq!(r.header("location"), Some("/about"));

    // Unknown page -> custom not-found page.
    let r = get(p, "/definitely-missing");
    assert_eq!(r.status, 404);
    assert_contains(&r.text(), "Custom 404");
    assert_contains(&r.text(), "This page does not exist");

    // Public files.
    let r = get(p, "/robots.txt");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "User-agent");
    assert!(r
        .header("content-type")
        .unwrap_or("")
        .contains("text/plain"));
    let r = get(p, "/hello.txt");
    assert_eq!(r.status, 200);
    assert_eq!(r.text().trim(), "hello from public");

    // HEAD must not include a body.
    let r = request(p, "HEAD", "/", &[], None);
    assert_eq!(r.status, 200);
    assert!(r.body.is_empty());
    assert!(r.header("content-length").is_some());
}

#[test]
fn dev_ssr_thrown_error_renders_500() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("boomapp");
    let srv = start_dev_at(&root, &[]);
    let r = get(srv.port, "/boom");
    assert_eq!(r.status, 500);
    assert_contains(&r.text(), "fixture boom");
}

#[test]
fn dev_api_routes_actions_and_manifests() {
    let srv = start_dev(&[]);
    let p = srv.port;

    let r = get(p, "/api/hello");
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(r
        .header("content-type")
        .unwrap_or("")
        .contains("application/json"));
    assert_contains(&r.text(), "\"hello\":\"world\"");
    assert_contains(&r.text(), "\"path\":\"/api/hello\"");

    let r = post_json(p, "/api/hello", "{\"name\":\"sofuu\"}");
    assert_eq!(r.status, 201, "{}", r.text());
    assert_contains(&r.text(), "\"echo\":{\"name\":\"sofuu\"}");

    let r = get(p, "/api/items/abc?q=z");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "\"id\":\"abc\"");
    assert_contains(&r.text(), "\"q\":\"z\"");

    let r = get(p, "/api/plain");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "\"plain\":true");

    let r = request(p, "PATCH", "/api/hello", &[], None);
    assert_eq!(r.status, 405);
    assert!(r.header("allow").unwrap_or("").contains("GET"));
    assert_contains(&r.text(), "\"ok\":false");

    let r = get(p, "/api/definitely-not-a-route");
    assert_eq!(r.status, 404);
    assert_contains(&r.text(), "\"ok\":false");

    // Server actions manifest -> POST call.
    let r = get(p, "/_sofuu/actions.json");
    assert_eq!(r.status, 200);
    assert!(r
        .header("content-type")
        .unwrap_or("")
        .contains("application/json"));
    let actions: serde_json::Value = serde_json::from_str(&r.text()).unwrap();
    let list = actions
        .get("actions")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let add = list
        .iter()
        .find(|a| a.get("export").and_then(|e| e.as_str()) == Some("add"))
        .cloned()
        .unwrap_or_else(|| panic!("no add action in {}", r.text()));
    let id = add.get("id").and_then(|v| v.as_str()).unwrap().to_string();

    let r = post_json(p, &format!("/_sofuu/action/{}", id), "{\"args\":[2,3]}");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "\"result\":5");

    let r = post_json(p, "/_sofuu/action/nope", "{\"args\":[]}");
    assert_eq!(r.status, 404);

    // Routes manifest + module endpoints.
    let r = get(p, "/_sofuu/routes.json");
    assert_eq!(r.status, 200);
    let routes: serde_json::Value = serde_json::from_str(&r.text()).unwrap();
    assert_contains(&r.text(), "/posts/[slug]");
    let pages = routes
        .get("pages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let home = pages
        .iter()
        .find(|p| p.get("pattern").and_then(|v| v.as_str()) == Some("/"))
        .cloned()
        .unwrap_or_else(|| panic!("no home route in {}", r.text()));
    let id = home.get("id").and_then(|v| v.as_str()).unwrap().to_string();

    let r = get(p, &format!("/_sofuu/entry.js?route={}", id));
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "export const page");
    assert!(r
        .header("content-type")
        .unwrap_or("")
        .contains("javascript"));

    let r = get(p, "/_sofuu/ui.js");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "__sofuu_compose");
    assert_contains(&r.text(), "renderToString");

    let r = get(p, "/_sofuu/client.js");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "__sofuuClientMain");

    let r = get(p, "/app/page.tsx");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "Hello Sofuu");
    assert!(
        !r.text().contains("<h1>"),
        "JSX must be compiled for browser modules"
    );

    // OPTIONS on an API route returns CORS preflight.
    let r = request(p, "OPTIONS", "/api/hello", &[], None);
    assert_eq!(r.status, 204);
    assert_eq!(r.header("access-control-allow-origin"), Some("*"));
}

#[test]
fn dev_ai_fail_closed_and_validation() {
    let srv = start_dev(&[]);
    let p = srv.port;

    let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    let r = post_json(p, "/api/chat", body);
    assert_eq!(r.status, 503, "{}", r.text());
    assert_contains(&r.text(), "E_DEV_NO_MODEL");
    assert_contains(&r.text(), "No AI model or provider is configured");

    let r = post_json(p, "/api/completion", "{}");
    assert_eq!(r.status, 400);
    assert_contains(&r.text(), "E_DEV_BAD_REQUEST");

    let r = post_json(p, "/api/chat", "not-json");
    assert_eq!(r.status, 400);
    assert_contains(&r.text(), "E_DEV_BAD_JSON");

    let r = post_json(p, "/api/chat", "{\"messages\":\"nope\"}");
    assert_eq!(r.status, 400);
    assert_contains(&r.text(), "messages must be an array");

    // Fail closed: no 200 SSE stream without a model or --mock.
    assert!(!r.text().contains("text/event-stream"));

    let r = request(p, "OPTIONS", "/api/chat", &[], None);
    assert_eq!(r.status, 204);
    assert_eq!(r.header("access-control-allow-origin"), Some("*"));
}

#[test]
fn dev_ai_mock_stream() {
    let srv = start_dev(&["--mock"]);
    let p = srv.port;

    let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hello mock world\"}]}";
    let r = post_json(p, "/api/chat", body);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("x-sofuu-mock"), Some("1"));
    assert!(r
        .header("content-type")
        .unwrap_or("")
        .contains("text/event-stream"));
    let t = r.text();
    assert_contains(&t, "\"mock\":true");
    assert!(
        t.ends_with("data: [DONE]\n\n"),
        "stream must end with [DONE]: {:?}",
        &t[t.len().saturating_sub(80)..]
    );
    let joined = sse_deltas(&t);
    assert_contains(&joined, "[mock:chat]");
    assert_contains(&joined, "hello mock world");

    let r = post_json(p, "/api/completion", "{\"prompt\":\"complete me\"}");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("x-sofuu-mock"), Some("1"));
    let t = r.text();
    assert!(t.ends_with("data: [DONE]\n\n"));
    let joined = sse_deltas(&t);
    assert_contains(&joined, "[mock:completion]");
    assert_contains(&joined, "complete me");
}

fn ws_handshake(port: u16) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let req = "GET /_sofuu/ws HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n";
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    loop {
        match s.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if find_sub(&buf, b"\r\n\r\n").is_some() {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let _ = s.shutdown(std::net::Shutdown::Both);
    String::from_utf8_lossy(&buf).into_owned()
}

#[test]
fn dev_hmr_websocket_handshake() {
    let srv = start_dev(&[]);
    let head = ws_handshake(srv.port);
    assert_contains(&head, "101 Switching Protocols");
    assert_contains(&head, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    let head_lower = head.to_ascii_lowercase();
    assert_contains(&head_lower, "upgrade: websocket");
    assert_contains(&head_lower, "connection: upgrade");

    // The SSE / HMR fallback endpoint should also accept a live connection.
    let mut s = TcpStream::connect(("127.0.0.1", srv.port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(
        b"GET /_sofuu/live HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: text/event-stream\r\n\r\n",
    )
    .unwrap();
    s.flush().unwrap();
    let mut buf = [0u8; 512];
    let n = s.read(&mut buf).unwrap_or(0);
    let got = String::from_utf8_lossy(&buf[..n]).into_owned();
    assert_contains(&got, "text/event-stream");
}

fn unix_nanos() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

#[test]
fn build_then_preview_serves_static_dynamic_api_and_conditional_gets() {
    let root = fixture_root();
    let out = std::env::temp_dir().join(format!(
        "sofuu-web-build-test-{}-{}",
        std::process::id(),
        unix_nanos()
    ));
    let _ = std::fs::remove_dir_all(&out);

    let output = Command::new(bin())
        .args(["build", root.to_str().unwrap(), "-o", out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_contains(&stdout, "build complete");

    let index_html = std::fs::read_to_string(out.join("index.html")).unwrap();
    assert_contains(&index_html, "<h1>Hello Sofuu</h1>");
    assert_contains(&index_html, "<title>Sofuu Test Home</title>");
    assert!(!index_html.contains("__SOFUU_DEV__"));
    assert!(out.join("about").join("index.html").is_file());
    assert_contains(
        &std::fs::read_to_string(out.join("about").join("index.html")).unwrap(),
        "About this fixture",
    );
    assert_contains(
        &std::fs::read_to_string(out.join("robots.txt")).unwrap(),
        "User-agent",
    );
    assert!(out.join("_sofuu").join("routes.json").is_file());
    assert!(out.join("_sofuu").join("manifest.json").is_file());
    assert!(out.join("_sofuu").join("ui.js").is_file());
    assert!(out.join("_sofuu").join("chunks").is_dir());
    assert!(out.join("app").join("page.tsx").is_file());
    assert!(out.join("404.html").is_file());
    assert_contains(&index_html, "/_sofuu/chunks/");
    let entry_marker = "\"entry\":\"";
    let entry_start = index_html
        .find(entry_marker)
        .expect("entry URL in built HTML")
        + entry_marker.len();
    let entry_end = entry_start + index_html[entry_start..].find('"').unwrap();
    let entry_url = &index_html[entry_start..entry_end];
    assert!(
        entry_url.starts_with("/_sofuu/chunks/"),
        "entry URL: {}",
        entry_url
    );
    assert!(out.join(entry_url.trim_start_matches('/')).is_file());

    let port = free_port();
    let srv = start(
        vec![
            "preview".to_string(),
            root.to_string_lossy().into_owned(),
            "--port".to_string(),
            port.to_string(),
            "--out".to_string(),
            out.to_string_lossy().into_owned(),
        ],
        port,
    );

    // Static page with ETag.
    let r = get(port, "/");
    assert_eq!(r.status, 200);
    assert_eq!(r.text(), index_html);
    let etag = r.header("etag").expect("etag header").to_string();
    assert!(etag.starts_with('"') && etag.ends_with('"'));
    assert_eq!(r.header("cache-control"), Some("no-cache"));

    // Conditional GET -> 304 with no body.
    let r304 = request(port, "GET", "/", &[("If-None-Match", etag.as_str())], None);
    assert_eq!(r304.status, 304);
    assert!(r304.body.is_empty());
    assert_eq!(r304.header("etag"), Some(etag.as_str()));

    // gzip negotiated + roundtrip.
    let rg = request(port, "GET", "/", &[("Accept-Encoding", "gzip")], None);
    assert_eq!(rg.status, 200);
    assert_eq!(rg.header("content-encoding"), Some("gzip"));
    let mut decoder = flate2::read::GzDecoder::new(&rg.body[..]);
    let mut decoded = String::new();
    decoder.read_to_string(&mut decoded).unwrap();
    assert_eq!(decoded, index_html);

    // Range requests: inclusive 206 slice, suffix range, and 416 for out-of-bounds.
    let rr = request(port, "GET", "/", &[("Range", "bytes=0-9")], None);
    assert_eq!(rr.status, 206, "{}", rr.text());
    let want_cr = format!("bytes 0-9/{}", index_html.len());
    assert_eq!(rr.header("content-range"), Some(want_cr.as_str()));
    assert_eq!(rr.body, index_html.as_bytes()[..10].to_vec());
    assert_eq!(rr.header("accept-ranges"), Some("bytes"));
    let rr = request(port, "GET", "/", &[("Range", "bytes=-16")], None);
    assert_eq!(rr.status, 206);
    assert_eq!(
        rr.body,
        index_html.as_bytes()[index_html.len() - 16..].to_vec()
    );
    let rr = request(port, "GET", "/", &[("Range", "bytes=999999-")], None);
    assert_eq!(rr.status, 416);
    let want_416 = format!("bytes */{}", index_html.len());
    assert_eq!(rr.header("content-range"), Some(want_416.as_str()));

    // Other built pages + public asset.
    let r = get(port, "/about");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "About this fixture");
    let r = get(port, "/robots.txt");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "User-agent");

    // Dynamic route is SSR-rendered on demand by the preview server.
    let r = get(port, "/posts/preview-slug?q=qq");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "Post: preview-slug");
    assert_contains(&r.text(), "query: qq");
    assert!(!r.text().contains("__SOFUU_DEV__"));
    let dyn_html = r.text();
    let dyn_start = dyn_html.find(entry_marker).expect("dynamic entry URL") + entry_marker.len();
    let dyn_end = dyn_start + dyn_html[dyn_start..].find('"').unwrap();
    let dyn_entry = &dyn_html[dyn_start..dyn_end];
    assert!(
        dyn_entry.starts_with("/_sofuu/chunks/"),
        "dynamic entry URL: {}",
        dyn_entry
    );
    assert!(out.join(dyn_entry.trim_start_matches('/')).is_file());
    let r = get(port, dyn_entry);
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "export const page");

    // API routes still work in preview.
    let r = get(port, "/api/hello");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "\"hello\":\"world\"");
    let r = post_json(port, "/api/hello", "{\"k\":1}");
    assert_eq!(r.status, 201);
    assert_contains(&r.text(), "\"echo\":{\"k\":1}");

    // Server actions run through preview too: manifest, POST, CSRF guard.
    let acts: serde_json::Value =
        serde_json::from_str(&get(port, "/_sofuu/actions.json").text()).unwrap();
    let aid = acts["actions"]
        .as_array()
        .and_then(|a| a.iter().find(|e| e["export"] == "add"))
        .and_then(|e| e["id"].as_str())
        .unwrap_or("")
        .to_string();
    assert!(!aid.is_empty(), "preview actions manifest: {}", acts);
    let r = post_json(port, &format!("/_sofuu/action/{}", aid), "{\"args\":[4,5]}");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "9");
    let r = request(
        port,
        "POST",
        &format!("/_sofuu/action/{}", aid),
        &[
            ("Content-Type", "application/json"),
            ("Origin", "http://evil.example"),
        ],
        Some(b"{\"args\":[1,1]}"),
    );
    assert_eq!(r.status, 403, "{}", r.text());
    assert_contains(&r.text(), "E_ACTION_CSRF");

    // Virtual modules work in preview too.
    let r = get(port, "/_sofuu/routes.json");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "/posts/[slug]");

    // The static export's hashed entry chunk and transformed source modules
    // are served by preview from disk (not only by the virtual dev handler).
    let r = get(port, entry_url);
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "export const page");
    let r = get(port, "/app/page.tsx");
    assert_eq!(r.status, 200);
    assert_contains(&r.text(), "export default function Home");

    let r = get(port, "/no-such-page");
    assert_eq!(r.status, 404);
    assert_contains(&r.text(), "Custom 404");

    drop(srv);
    let _ = std::fs::remove_dir_all(&out);
}

// ── FX-WEB-3 / gate coverage: temp fixture helpers + new integration tests ──

fn temp_app(tag: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sofuu-web-{}-{}-{}",
        tag,
        std::process::id(),
        unix_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    for (rel, content) in files {
        let p = dir.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, content).unwrap();
    }
    dir
}

#[test]
fn dev_use_server_client_stub_and_csrf() {
    let srv = start_dev(&[]);
    let p = srv.port;

    // The browser module graph only gets RPC stubs for a "use server" module:
    // no implementation body, no secrets.
    let r = get(p, "/app/actions.ts");
    assert_eq!(r.status, 200, "{}", r.text());
    let stub = r.text();
    assert_contains(&stub, "serverAction");
    assert_contains(&stub, "/_sofuu/ui.js");
    assert_contains(&stub, "export const add =");
    assert_contains(&stub, "export const greet =");
    assert!(
        !stub.contains("a + b"),
        "server action body leaked to the client: {}",
        stub
    );
    assert!(
        !stub.contains("Hello, "),
        "server action body leaked to the client: {}",
        stub
    );

    let actions: serde_json::Value =
        serde_json::from_str(&get(p, "/_sofuu/actions.json").text()).unwrap();
    let list = actions
        .get("actions")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let add = list
        .iter()
        .find(|a| a.get("export").and_then(|v| v.as_str()) == Some("add"))
        .cloned()
        .expect("add action in manifest");
    let id = add.get("id").and_then(|v| v.as_str()).unwrap().to_string();
    let path = format!("/_sofuu/action/{}", id);
    let body = "{\"args\":[2,3]}";

    // A foreign Origin is rejected before the action runs.
    let r = request(
        p,
        "POST",
        &path,
        &[
            ("Content-Type", "application/json"),
            ("Origin", "http://evil.example"),
        ],
        Some(body.as_bytes()),
    );
    assert_eq!(r.status, 403, "{}", r.text());
    assert_contains(&r.text(), "E_ACTION_CSRF");
    assert!(!r.text().contains("\"result\":5"));

    // Sec-Fetch-Site: cross-site is rejected even without Origin.
    let r = request(
        p,
        "POST",
        &path,
        &[
            ("Content-Type", "application/json"),
            ("Sec-Fetch-Site", "cross-site"),
        ],
        Some(body.as_bytes()),
    );
    assert_eq!(r.status, 403, "{}", r.text());
    assert_contains(&r.text(), "E_ACTION_CSRF");

    // Same-origin Origin is accepted.
    let origin = format!("http://127.0.0.1:{}", p);
    let r = request(
        p,
        "POST",
        &path,
        &[
            ("Content-Type", "application/json"),
            ("Origin", origin.as_str()),
        ],
        Some(body.as_bytes()),
    );
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "\"result\":5");

    // GET does not execute an action.
    let r = get(p, &path);
    assert_eq!(r.status, 405, "{}", r.text());
}

#[test]
fn dev_middleware_short_circuit_rewrite_and_redirect() {
    let mw = r#"export function middleware(req) {
  const url = new URL(req.url);
  const p = url.pathname;
  if (p === "/blocked") {
    return new Response("blocked by middleware", {
      status: 403,
      headers: { "content-type": "text/plain; charset=utf-8", "x-middleware-hit": "yes" },
    });
  }
  if (p === "/rewrite-me") return NextResponse.rewrite(new URL("/about", req.url));
  if (p === "/redirect-me") return NextResponse.redirect(new URL("/about", req.url));
  return NextResponse.next();
}
"#;
    let files: Vec<(&str, &str)> = vec![
        (
            "app/page.tsx",
            "export default function Home() { return <h1>MW Home</h1>; }",
        ),
        (
            "app/about/page.tsx",
            "export default function About() { return <h1>MW About</h1>; }",
        ),
        ("middleware.js", mw),
    ];
    let root = temp_app("middleware", &files);
    let srv = start_dev_at(&root, &[]);
    let p = srv.port;

    let r = get(p, "/");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "MW Home");

    // Middleware short-circuits before the page route runs.
    let r = get(p, "/blocked");
    assert_eq!(r.status, 403, "{}", r.text());
    assert_contains(&r.text(), "blocked by middleware");
    assert_eq!(r.header("x-middleware-hit"), Some("yes"));

    // Rewrite dispatches the target route.
    let r = get(p, "/rewrite-me");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "MW About");

    // Redirect short-circuits with a Location header.
    let r = get(p, "/redirect-me");
    assert!(r.status == 307 || r.status == 302, "status {}", r.status);
    assert!(
        r.header("location").unwrap_or("").ends_with("/about"),
        "location: {:?}",
        r.header("location")
    );

    let r = get(p, "/about");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "MW About");

    drop(srv);

    // Preview runs the same middleware pipeline from the built app.
    let mw_out = std::env::temp_dir().join(format!(
        "sofuu-web-mw-out-{}-{}",
        std::process::id(),
        unix_nanos()
    ));
    let _ = std::fs::remove_dir_all(&mw_out);
    let output = Command::new(bin())
        .args([
            "build",
            root.to_str().unwrap(),
            "-o",
            mw_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "middleware build failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let p = free_port();
    let srv = start(
        vec![
            "preview".to_string(),
            root.to_string_lossy().into_owned(),
            "--port".to_string(),
            p.to_string(),
            "--out".to_string(),
            mw_out.to_string_lossy().into_owned(),
        ],
        p,
    );
    let r = get(p, "/blocked");
    assert_eq!(r.status, 403, "{}", r.text());
    assert_eq!(r.header("x-middleware-hit"), Some("yes"));
    let r = get(p, "/rewrite-me");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "MW About");
    let r = get(p, "/redirect-me");
    assert!(r.status == 307 || r.status == 302, "status {}", r.status);
    assert!(r.header("location").unwrap_or("").ends_with("/about"));
    drop(srv);
    let _ = std::fs::remove_dir_all(&mw_out);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dev_proxy_forwards_matching_prefix_to_upstream() {
    let upstream = TcpListener::bind("127.0.0.1:0").unwrap();
    let up_port = upstream.local_addr().unwrap().port();
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let handle = thread::spawn(move || {
        let (mut s, _) = upstream.accept().unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut raw = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match s.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(i) = find_sub(&raw, b"\r\n\r\n") {
                        let need = String::from_utf8_lossy(&raw[..i]).to_ascii_lowercase();
                        let cl = need
                            .lines()
                            .find_map(|l| {
                                l.strip_prefix("content-length:")
                                    .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                            })
                            .unwrap_or(0);
                        if raw.len() >= i + 4 + cl {
                            break;
                        }
                    }
                }
                Err(_) => break,
            }
        }
        let _ = tx.send(String::from_utf8_lossy(&raw).into_owned());
        let _ = s.write_all(b"HTTP/1.1 201 Created\r\nContent-Type: text/plain\r\nX-Upstream: yes\r\nContent-Length: 4\r\nConnection: close\r\n\r\npong");
        let _ = s.flush();
    });

    let cfg = format!(
        "{{\"proxy\":{{\"/backend\":\"http://127.0.0.1:{}\"}}}}",
        up_port
    );
    let files: Vec<(&str, &str)> = vec![
        (
            "app/page.tsx",
            "export default function Home() { return <h1>Proxy Home</h1>; }",
        ),
        ("sofuu.web.json", cfg.as_str()),
    ];
    let root = temp_app("proxy", &files);
    let srv = start_dev_at(&root, &[]);
    let p = srv.port;

    let r = request(
        p,
        "POST",
        "/backend/ping?x=1",
        &[("X-Test", "probe"), ("Content-Type", "text/plain")],
        Some(b"hi"),
    );
    assert_eq!(r.status, 201, "{}", r.text());
    assert_eq!(r.text(), "pong");
    assert_eq!(r.header("x-upstream"), Some("yes"));

    let captured = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let first = captured.lines().next().unwrap_or("").to_string();
    assert_eq!(
        first, "POST /ping?x=1 HTTP/1.1",
        "upstream request: {}",
        captured
    );
    assert!(
        captured.to_ascii_lowercase().contains("x-test: probe"),
        "upstream request: {}",
        captured
    );
    assert!(
        captured.ends_with("hi"),
        "upstream body missing: {}",
        captured
    );
    handle.join().unwrap();

    // Non-matching paths still go through normal dev routing.
    let r = get(p, "/");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "Proxy Home");

    drop(srv);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dev_dependency_prebundle_cache_and_versioned_urls() {
    let files: Vec<(&str, &str)> = vec![
        ("package.json", r#"{"name":"deps-fixture","private":true,"dependencies":{"tiny-lib":"1.0.0"}}"#),
        ("node_modules/tiny-lib/package.json", r#"{"name":"tiny-lib","version":"1.0.0","type":"module","main":"index.js"}"#),
        ("node_modules/tiny-lib/index.js", "export function greet(name) { return \"hi \" + name; }\n"),
        ("app/page.tsx", "import { greet } from \"tiny-lib\";\nexport default function Home() { return <h1>{greet(\"dep\")}</h1>; }"),
    ];
    let root = temp_app("deps", &files);
    let srv = start_dev_at(&root, &[]);
    let p = srv.port;

    // SSR resolves the dependency through the prebundled module URL.
    let r = get(p, "/");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "hi dep");

    let r = get(p, "/app/page.tsx");
    assert_eq!(r.status, 200, "{}", r.text());
    let code = r.text();
    // Inline V3 source map on a transformed page module.
    assert_contains(&code, "//# sourceMappingURL=data:application/json;base64,");
    let sm = "//# sourceMappingURL=data:application/json;base64,";
    let s_idx = code.find(sm).unwrap() + sm.len();
    let b64 = code[s_idx..].lines().next().unwrap();
    let map_json = String::from_utf8(sofuu_web::util::base64_decode(b64).unwrap()).unwrap();
    let map: serde_json::Value = serde_json::from_str(&map_json).unwrap();
    assert_eq!(map["version"], 3);
    let marker = "\"/_sofuu/deps/tiny-lib.js?v=";
    let start = code.find(marker).expect("versioned dep URL") + 1;
    let end = start + code[start..].find('"').unwrap();
    let url1 = code[start..end].to_string();
    let hash1 = url1.split("?v=").nth(1).unwrap().to_string();

    let r = get(p, &url1);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "export const greet");
    assert_contains(&r.text(), "hi ");

    let cache_dir = root.join(".sofuu").join("web-cache").join("deps");
    assert!(
        cache_dir.is_dir(),
        "missing .sofuu/web-cache/deps at {}",
        cache_dir.display()
    );
    let entries = |dir: &Path| -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect()
    };
    let cached = entries(&cache_dir);
    assert!(
        cached
            .iter()
            .any(|n| n == &format!("tiny-lib.{}.js", hash1)),
        "cache entries: {:?}",
        cached
    );

    // Editing the dependency source changes the fingerprint (new ?v= URL) and
    // the rebuilt bundle reflects the new code.
    let dep_file = root.join("node_modules").join("tiny-lib").join("index.js");
    std::fs::write(
        &dep_file,
        "export function greet(name) { return \"yo \" + name; }\nexport const extra = 1;\n",
    )
    .unwrap();
    let r = get(p, "/app/page.tsx");
    assert_eq!(r.status, 200, "{}", r.text());
    let code2 = r.text();
    let start2 = code2.find(marker).expect("versioned dep URL after edit") + 1;
    let end2 = start2 + code2[start2..].find('"').unwrap();
    let url2 = code2[start2..end2].to_string();
    assert_ne!(
        url1, url2,
        "dep URL must change after editing the dependency source"
    );
    let r = get(p, &url2);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "yo ");
    assert_contains(&r.text(), "export const extra");

    // SSR picks up the new dependency source via the new versioned URL.
    let r = get(p, "/");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "yo dep");

    // Stale cache entries for the same spec are pruned.
    let cached = entries(&cache_dir);
    assert_eq!(
        cached.iter().filter(|n| n.starts_with("tiny-lib.")).count(),
        1,
        "cache entries: {:?}",
        cached
    );

    drop(srv);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn build_generate_static_params_and_per_route_ssr_false() {
    let gsp_page = [
        "export function generateStaticParams() { return [{ slug: \"one\" }, { slug: \"two\" }]; }",
        "export default function Post(props: any) { return <h1>Static: {props.params.slug}</h1>; }",
    ]
    .join("\n");
    let client_only = [
        "export const ssr = false;",
        "export default function ClientOnly() {",
        "  if (typeof window === \"undefined\") throw new Error(\"ssr must not run for ssr=false pages\");",
        "  return <h1>Client rendered</h1>;",
        "}",
    ].join("\n");
    let use_client = [
        "'use client';",
        "export default function ClientDirective() {",
        "  if (typeof window === \"undefined\") throw new Error(\"use client must not SSR\");",
        "  return <h1>Client directive</h1>;",
        "}",
    ]
    .join("\n");
    let files: Vec<(&str, &str)> = vec![
        ("package.json", r#"{"name":"gsp-fixture","private":true}"#),
        (
            "app/page.tsx",
            "export default function Home() { return <h1>GSP home</h1>; }",
        ),
        ("app/blog/[slug]/page.tsx", gsp_page.as_str()),
        ("app/client-only/page.tsx", client_only.as_str()),
        ("app/use-client/page.tsx", use_client.as_str()),
    ];
    let root = temp_app("gsp", &files);
    let out = std::env::temp_dir().join(format!(
        "sofuu-web-gsp-out-{}-{}",
        std::process::id(),
        unix_nanos()
    ));
    let _ = std::fs::remove_dir_all(&out);

    let output = Command::new(bin())
        .args(["build", root.to_str().unwrap(), "-o", out.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "build failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_contains(&String::from_utf8_lossy(&output.stdout), "build complete");

    // generateStaticParams materialized both dynamic route instances.
    let one = std::fs::read_to_string(out.join("blog").join("one").join("index.html"))
        .expect("blog/one/index.html");
    assert_contains(&one, "Static:");
    assert_contains(&one, "\"slug\":\"one\"");
    let two = std::fs::read_to_string(out.join("blog").join("two").join("index.html"))
        .expect("blog/two/index.html");
    assert_contains(&two, "Static:");
    assert_contains(&two, "\"slug\":\"two\"");

    // ssr = false produced a client-only shell: no SSR body, no SSR throw.
    let co = std::fs::read_to_string(out.join("client-only").join("index.html"))
        .expect("client-only/index.html");
    assert!(
        !co.contains("Client rendered"),
        "ssr=false page must not be server-rendered: {}",
        co
    );
    assert!(!co.contains("ssr must not run"));
    assert_contains(&co, "__SOFUU_DATA__");

    // A leading "use client" directive also opts the page into a client shell.
    let uc = std::fs::read_to_string(out.join("use-client").join("index.html"))
        .expect("use-client/index.html");
    assert!(
        !uc.contains("Client directive"),
        "use client page must be a client shell: {}",
        uc
    );
    assert_contains(&uc, "__SOFUU_DATA__");

    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("_sofuu").join("manifest.json")).unwrap(),
    )
    .unwrap();
    let pages: Vec<String> = manifest["pages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap_or("").to_string())
        .collect();
    for want in ["/blog/one", "/blog/two", "/client-only", "/use-client"] {
        assert!(
            pages.iter().any(|x| x == want),
            "manifest pages {:?} missing {}",
            pages,
            want
        );
    }
    assert_eq!(manifest["skippedDynamic"], 0, "manifest: {}", manifest);

    // Dev server honors export const ssr = false too (no SSR error 500).
    let srv = start_dev_at(&root, &[]);
    let r = get(srv.port, "/client-only");
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(
        !r.text().contains("Client rendered"),
        "dev ssr=false page must be a client shell"
    );
    assert_contains(&r.text(), "__SOFUU_DATA__");
    let r = get(srv.port, "/use-client");
    assert_eq!(r.status, 200, "{}", r.text());
    assert!(
        !r.text().contains("Client directive"),
        "dev use client page must be a client shell"
    );
    let r = get(srv.port, "/blog/one");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_contains(&r.text(), "Static:");
    assert_contains(&r.text(), "\"slug\":\"one\"");
    drop(srv);

    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&out);
}
