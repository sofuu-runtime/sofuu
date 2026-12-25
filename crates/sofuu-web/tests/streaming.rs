//! Streaming SSR integration tests (Suspense boundaries, chunked HTTP).
//!
//! These drive the real sofuu-web binary over raw TCP so chunk framing can
//! be inspected: the shell (with Suspense fallback) must be one chunk and the
//! resolved boundary patch must arrive as a later chunk.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

mod common;
use common::Server;

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("app")
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_sofuu-web")
}

fn start_dev() -> Server {
    let mut cmd = Command::new(bin());
    cmd.args([
        "dev",
        fixture_root().to_str().unwrap(),
        "--port",
        "0",
        "--host",
        "127.0.0.1",
    ]);
    common::spawn_server(cmd, Duration::from_secs(30))
}

struct RawResp {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl RawResp {
    fn header(&self, name: &str) -> Option<&str> {
        let n = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| *k == n)
            .map(|(_, v)| v.as_str())
    }
}

fn raw_request(port: u16, method: &str, path: &str) -> RawResp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let req =
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    assert!(!raw.is_empty(), "empty response");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("no header terminator");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
    let mut headers = Vec::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    RawResp {
        status,
        headers,
        body: raw[split + 4..].to_vec(),
    }
}

/// Decode an HTTP/1.1 chunked body into its individual chunks.
fn decode_chunks(mut body: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    loop {
        let line_end = body
            .windows(2)
            .position(|w| w == b"\r\n")
            .expect("chunk size line");
        let line = std::str::from_utf8(&body[..line_end]).unwrap().trim();
        let size =
            usize::from_str_radix(line.split(';').next().unwrap(), 16).expect("hex chunk size");
        body = &body[line_end + 2..];
        if size == 0 {
            break;
        }
        out.push(String::from_utf8_lossy(&body[..size]).into_owned());
        assert_eq!(&body[size..size + 2], b"\r\n", "chunk must end with CRLF");
        body = &body[size + 2..];
    }
    assert!(
        body.starts_with(b"\r\n") || body.is_empty(),
        "trailer after terminal chunk"
    );
    out
}

#[test]
fn streaming_suspense_page_flushes_shell_then_boundary_patch() {
    let srv = start_dev();
    let r = raw_request(srv.port, "GET", "/stream");
    assert_eq!(r.status, 200);
    assert_eq!(
        r.header("transfer-encoding"),
        Some("chunked"),
        "Suspense page must stream chunked"
    );
    assert_eq!(r.header("x-sofuu-stream"), Some("1"));
    assert_eq!(r.header("content-type"), Some("text/html; charset=utf-8"));
    assert!(
        r.header("content-length").is_none(),
        "chunked responses must not also carry content-length"
    );

    let chunks = decode_chunks(&r.body);
    assert!(
        chunks.len() >= 4,
        "expected prefix+shell+patch+suffix chunks, got {}: {:?}",
        chunks.len(),
        chunks.iter().map(|c| c.len()).collect::<Vec<_>>()
    );
    let all: String = chunks.concat();
    assert!(all.contains("<!DOCTYPE html>"), "prefix chunk");
    assert!(
        all.contains("window.__sofuuStreamResolve"),
        "inline resolver script must ship in the document"
    );
    assert!(
        all.contains("data-testid=\"after\""),
        "content after boundary must be in the shell"
    );
    assert!(
        all.contains("stream resolved content"),
        "boundary content must arrive in the stream"
    );
    assert!(
        all.contains("sofuu:suspense:patch:b0"),
        "boundary patch marker missing"
    );

    let fallback_chunk = chunks
        .iter()
        .position(|c| c.contains("data-testid=\"fallback\""))
        .expect("fallback chunk missing");
    let resolved_chunk = chunks
        .iter()
        .position(|c| c.contains("stream resolved content"))
        .expect("resolved chunk missing");
    assert!(
        fallback_chunk < resolved_chunk,
        "fallback must be flushed before the resolved boundary content"
    );
    assert!(
        !chunks[fallback_chunk].contains("stream resolved content"),
        "shell must not block on the async component"
    );
    let patch = &chunks[resolved_chunk];
    assert!(
        patch.contains("__sofuuStreamResolve(\"b0\""),
        "patch must call the boundary resolver: {patch}"
    );
    assert!(
        patch.contains("<\\/script>") || patch.contains("</script>"),
        "patch must be a script tag"
    );
    assert!(
        chunks.last().unwrap().contains("__SOFUU_DATA__"),
        "suffix must close the document with the data script"
    );
    assert!(
        chunks.last().unwrap().contains("/_sofuu/client.js"),
        "suffix must include the client module"
    );
}

#[test]
fn non_suspense_page_keeps_buffered_ssr() {
    let srv = start_dev();
    let r = raw_request(srv.port, "GET", "/");
    assert_eq!(r.status, 200);
    assert!(
        r.header("content-length").is_some(),
        "non-Suspense page should use buffered SSR with content-length"
    );
    assert!(
        r.header("x-sofuu-stream").is_none(),
        "non-Suspense page must not take the streaming path"
    );
}

#[test]
fn head_on_suspense_page_falls_back_to_buffered_ssr() {
    let srv = start_dev();
    let r = raw_request(srv.port, "HEAD", "/stream");
    assert_eq!(r.status, 200);
    assert!(
        r.header("x-sofuu-stream").is_none(),
        "HEAD must not use the streaming body path (it stays a normal buffered response)"
    );
    assert!(r.body.is_empty(), "HEAD response has no body");
}

#[test]
fn streaming_page_is_repeatable_and_pool_is_reused() {
    let srv = start_dev();
    for _ in 0..3 {
        let r = raw_request(srv.port, "GET", "/stream");
        assert_eq!(r.status, 200);
        let chunks = decode_chunks(&r.body);
        let all = chunks.concat();
        assert!(all.contains("stream resolved content"));
        assert!(all.contains("loading boundary"));
        assert_eq!(
            all.matches("<!--sofuu:suspense:patch:").count(),
            1,
            "exactly one boundary patch comment per render"
        );
    }
    // A buffered SSR page right after must still render (worker class/fingerprint switch).
    let about = raw_request(srv.port, "GET", "/about");
    assert_eq!(about.status, 200);
    assert!(String::from_utf8_lossy(&about.body).contains("About"));
}

#[test]
fn streaming_suspense_page_composes_with_middleware_next_and_rewrite() {
    let root = std::env::temp_dir().join(format!(
        "sofuu-web-stream-mw-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&root);
    let files: Vec<(&str, &str)> = vec![
        (
            "app/page.tsx",
            "export default function Home() { return <h1>Stream MW Home</h1>; }",
        ),
        (
            "app/stream/page.tsx",
            r#"import { Suspense } from "sofuu/ui";
async function Deferred() { await Promise.resolve(); return <p data-testid="streamed">stream resolved content</p>; }
export default function StreamingPage() {
  return <main><h1>Streaming page</h1><Suspense fallback={<p>loading boundary</p>}><Deferred /></Suspense></main>;
}
"#,
        ),
        (
            "middleware.js",
            r#"export function middleware(req) {
  const p = new URL(req.url).pathname;
  if (p === "/blocked") {
    return new Response("blocked by middleware", { status: 403, headers: { "x-middleware-hit": "yes" } });
  }
  if (p === "/stream-via-rewrite") return NextResponse.rewrite(new URL("/stream", req.url));
  return NextResponse.next();
}
"#,
        ),
    ];
    for (rel, content) in &files {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, content).unwrap();
    }
    let mut cmd = Command::new(bin());
    cmd.args([
        "dev",
        root.to_str().unwrap(),
        "--port",
        "0",
        "--host",
        "127.0.0.1",
    ]);
    let srv = common::spawn_server(cmd, Duration::from_secs(30));

    // Middleware Next → the Suspense page still streams.
    let r = raw_request(srv.port, "GET", "/stream");
    assert_eq!(r.status, 200);
    assert_eq!(
        r.header("x-sofuu-stream"),
        Some("1"),
        "Suspense page behind middleware Next must stream: {:?}",
        r.header("content-type")
    );
    let chunks = decode_chunks(&r.body);
    let all = chunks.concat();
    assert!(all.contains("stream resolved content"), "patch missing");
    assert!(all.contains("loading boundary"), "shell fallback missing");

    // Middleware Rewrite → the rewritten Suspense page streams too.
    let r = raw_request(srv.port, "GET", "/stream-via-rewrite");
    assert_eq!(r.status, 200);
    assert_eq!(
        r.header("x-sofuu-stream"),
        Some("1"),
        "rewritten Suspense page must stream"
    );
    let all = decode_chunks(&r.body).concat();
    assert!(all.contains("stream resolved content"), "rewritten patch missing");

    // Middleware Response short-circuits before any page rendering.
    let r = raw_request(srv.port, "GET", "/blocked");
    assert_eq!(r.status, 403);
    assert_eq!(r.header("x-middleware-hit"), Some("yes"));
    assert!(String::from_utf8_lossy(&r.body).contains("blocked by middleware"));

    // Non-Suspense page behind middleware remains a normal buffered render.
    let r = raw_request(srv.port, "GET", "/");
    assert_eq!(r.status, 200);
    assert!(r.header("x-sofuu-stream").is_none());
    assert!(String::from_utf8_lossy(&r.body).contains("Stream MW Home"));

    drop(srv);
    let _ = std::fs::remove_dir_all(&root);
}
