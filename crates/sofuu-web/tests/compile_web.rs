//! End-to-end: sofuu-web compile --web <dir> -o <out> produces the static
//! build, AOT module bytecode + manifest, and a runnable standalone launcher.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

mod common;
use common::parse_port_from_line;

struct Kill(Child);
impl Drop for Kill {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_sofuu-web"))
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/app")
}

fn wait_for_port(port: u16, timeout: Duration) -> bool {
    let start = std::time::Instant::now();
    while start.elapsed() < timeout {
        if TcpStream::connect_timeout(
            &format!("127.0.0.1:{}", port).parse().unwrap(),
            Duration::from_millis(200),
        )
        .is_ok()
        {
            return true;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    false
}

/// Spawn the AOT launcher with `--port 0` and parse its printed URL. Stdout is
/// drained so the launcher never blocks writing startup output.
fn start_launcher(launcher: &std::path::Path, cwd: &std::path::Path) -> common::Server {
    let mut cmd = Command::new(launcher);
    cmd.args(["--port", "0", "--host", "127.0.0.1"]).current_dir(cwd);
    common::spawn_server(cmd, Duration::from_secs(20))
}

fn temp_aot_app(tag: &str, files: &[(&str, &str)]) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "sofuu-aot-{}-{}-{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&root);
    for (rel, content) in files {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, content).unwrap();
    }
    root
}

/// Raw HTTP request returning (status line + headers, body bytes).
fn http_full(
    port: u16,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&str>,
) -> (String, Vec<u8>) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n"
    );
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(b) = body {
        req.push_str(&format!("content-length: {}\r\n", b.len()));
    }
    req.push_str("\r\n");
    if let Some(b) = body {
        req.push_str(b);
    }
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("no header terminator");
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    (head, raw[split + 4..].to_vec())
}

fn compile_web_bin(dir: &PathBuf, out: &PathBuf, extra: &[&str]) -> bool {
    let mut cmd = Command::new(bin());
    cmd.args(["compile", "--web"])
        .arg(dir)
        .arg("-o")
        .arg(out);
    for e in extra {
        cmd.arg(e);
    }
    cmd.stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .status()
        .expect("spawn compile")
        .success()
}

#[test]
fn compile_web_serves_api_actions_middleware_streaming_and_policy() {
    let app = temp_aot_app(
        "full",
        &[
            (
                "app/page.tsx",
                "export default function Home() { return <h1>AOT Home</h1>; }",
            ),
            (
                "app/stream/page.tsx",
                r#"import { Suspense } from "sofuu/ui";
async function Deferred() { await Promise.resolve(); return <p>stream resolved content</p>; }
export default function StreamPage() {
  return <main><h1>Streaming AOT</h1><Suspense fallback={<p>loading boundary</p>}><Deferred /></Suspense></main>;
}
"#,
            ),
            (
                "app/api/hello/route.ts",
                r#"export async function GET() { return Response.json({ ok: true, hello: "aot" }); }
export async function POST(request: Request) { const b = await request.json(); return Response.json({ ok: true, echo: b }, { status: 201 }); }
"#,
            ),
            (
                "app/api/read/route.ts",
                r#"export async function GET() {
  try { const t = await sofuu.fs.readFile("/etc/hosts"); return Response.json({ ok: true, len: String(t).length }); }
  catch (e) { return Response.json({ ok: false, code: (e && e.code) || "ERR" }, { status: 403 }); }
}
"#,
            ),
            (
                "app/actions.ts",
                r#""use server";
export async function add(a: number, b: number) { return a + b; }
"#,
            ),
            (
                "middleware.js",
                r#"export function middleware(req) {
  const p = new URL(req.url).pathname;
  if (p === "/blocked") return new Response("blocked", { status: 403, headers: { "x-middleware-hit": "yes" } });
  if (p === "/stream-via-rewrite") return NextResponse.rewrite(new URL("/stream", req.url));
  return NextResponse.next();
}
"#,
            ),
            ("sofuu.web.json", r#"{"policyFile":"policy.json"}"#),
            ("policy.json", r#"{"fs":{"read":"off"}}"#),
        ],
    );
    let out = std::env::temp_dir().join(format!(
        "sofuu-aot-full-out-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&out);
    assert!(compile_web_bin(&app, &out, &[]), "compile --web must exit 0");

    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out.join("_sofuu").join("aot").join("manifest.json")).unwrap(),
    )
    .unwrap();
    let actions = manifest["actions"].as_array().expect("actions manifest");
    assert!(!actions.is_empty(), "actions must be compiled: {manifest}");
    let action_id = actions[0]["id"].as_str().unwrap().to_string();
    assert!(manifest["apis"].as_array().map(|a| a.len()).unwrap_or(0) >= 2);
    assert!(manifest["middleware"].is_string(), "middleware must be compiled");
    assert!(manifest["policy"].is_object(), "policy must be baked into the manifest");

    let launcher = out.join("sofuu-web-server");
    let srv = start_launcher(&launcher, &std::env::temp_dir());
    let port = srv.port;

    // API route GET + POST.
    let (head, body) = http_full(port, "GET", "/api/hello", &[], None);
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["hello"], "aot", "{j}");
    let (head, body) = http_full(
        port,
        "POST",
        "/api/hello",
        &[("content-type", "application/json")],
        Some(r#"{"n":7}"#),
    );
    assert!(head.starts_with("HTTP/1.1 201"), "{head}");
    let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["echo"]["n"], 7, "{j}");

    // Server action POST.
    let (head, body) = http_full(
        port,
        "POST",
        &format!("/_sofuu/action/{action_id}"),
        &[("content-type", "application/json")],
        Some(r#"{"args":[2,3]}"#),
    );
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["result"], 5, "{j}");

    // Middleware: Response short-circuit, Next and Rewrite → streaming SSR.
    let (head, body) = http_full(port, "GET", "/blocked", &[], None);
    assert!(head.starts_with("HTTP/1.1 403"), "{head}");
    assert!(head.to_ascii_lowercase().contains("x-middleware-hit: yes"), "{head}");
    assert!(String::from_utf8_lossy(&body).contains("blocked"));

    let (head, body) = http_full(port, "GET", "/stream", &[], None);
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    assert!(
        head.to_ascii_lowercase().contains("x-sofuu-stream: 1"),
        "AOT streaming header missing: {head}"
    );
    let text = String::from_utf8_lossy(&body);
    assert!(text.contains("loading boundary"), "shell missing: {text}");
    assert!(text.contains("stream resolved content"), "patch missing: {text}");

    let (head, body) = http_full(port, "GET", "/stream-via-rewrite", &[], None);
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    assert!(
        head.to_ascii_lowercase().contains("x-sofuu-stream: 1"),
        "rewritten streaming page must stream: {head}"
    );
    assert!(String::from_utf8_lossy(&body).contains("stream resolved content"));

    // Policy baked into the launcher denies fs.read inside API routes.
    let (head, body) = http_full(port, "GET", "/api/read", &[], None);
    assert!(head.starts_with("HTTP/1.1 403"), "{head}");
    let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["code"], "E_PERMISSION_DENIED", "{j}");

    drop(srv);
    let _ = fs::remove_dir_all(&app);
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn compile_web_launcher_loads_embedded_brain_in_api_routes() {
    // Build a real small .qtsq brain with the runtime itself.
    let brain = std::env::temp_dir().join(format!(
        "sofuu-aot-brain-{}-{}.qtsq",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_file(&brain);
    let script = format!(
        "var h = sofuu.memory.open({path}, 768); h.remember(sofuu.ai.embedLocal('hello'), 'world'); h.flush(); if (typeof h.close === 'function') h.close();",
        path = serde_json::to_string(&brain.to_string_lossy().to_string()).unwrap()
    );
    let mut engine = sofuu_web::qjs::Qjs::new();
    engine
        .eval_global(&script)
        .expect("create embedded brain fixture");
    drop(engine);

    let app = temp_aot_app(
        "brain",
        &[
            (
                "app/page.tsx",
                "export default function Home() { return <h1>Brain App</h1>; }",
            ),
            (
                "app/api/brain/route.ts",
                r#"export async function GET() {
  const p = String(globalThis.__SOFUU_EMBED_BRAIN__ || "");
  if (!p) return Response.json({ ok: false, error: "no embedded brain" }, { status: 500 });
  const h = sofuu.memory.open(p, 768);
  const n = h.count();
  try { if (typeof h.close === "function") h.close(); } catch (e) {}
  const envPath = (typeof process !== "undefined" && process.env) ? String(process.env.SOFUU_BRAIN_PATH || "") : "";
  return Response.json({ ok: true, count: n, path: p, envPath: envPath });
}
"#,
            ),
        ],
    );
    let out = std::env::temp_dir().join(format!(
        "sofuu-aot-brain-out-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&out);
    assert!(compile_web_bin(
        &app,
        &out,
        &["--embed-brain", brain.to_str().unwrap()]
    ));
    let launcher = out.join("sofuu-web-server");
    let srv = start_launcher(&launcher, &std::env::temp_dir());
    let (head, body) = http_full(srv.port, "GET", "/api/brain", &[], None);
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["ok"], true, "embedded brain route failed: {j}");
    assert!(j["count"].as_u64().unwrap_or(0) >= 1, "brain records missing: {j}");
    assert!(
        j["path"].as_str().unwrap_or("").contains("sofuu-web-aot-"),
        "brain path should point at the extracted store: {j}"
    );
    assert_eq!(j["envPath"], j["path"], "SOFUU_BRAIN_PATH should match: {j}");
    drop(srv);
    let _ = fs::remove_file(&brain);
    let _ = fs::remove_dir_all(&app);
    let _ = fs::remove_dir_all(&out);
}

#[test]
fn launcher_rejects_tampered_payload_and_cleans_temp_dir_on_sigint() {
    let out = std::env::temp_dir().join(format!(
        "sofuu-aot-tamper-out-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&out);
    assert!(compile_web_bin(&fixture(), &out, &[]));
    let launcher = out.join("sofuu-web-server");
    let data = fs::read(&launcher).unwrap();
    assert!(
        data.ends_with(b"SFUUWEB2") || data.windows(8).any(|w| w == b"SFUUWEB2"),
        "launcher must carry an SFUUWEB2 trailer"
    );

    // Tamper with one archive byte (just before the 40-byte trailer + padding).
    let mut bad = data.clone();
    let magic_pos = bad.windows(8).rposition(|w| w == b"SFUUWEB2").expect("magic");
    let payload_byte = magic_pos - 40 - 24;
    bad[payload_byte] ^= 0xff;
    let bad_launcher = out.join("tampered-launcher");
    fs::write(&bad_launcher, &bad).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&bad_launcher, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let output = Command::new(&bad_launcher)
        .args(["--port", "0"])
        .current_dir(std::env::temp_dir())
        .output()
        .expect("spawn tampered launcher");
    assert!(!output.status.success(), "tampered launcher must fail closed");
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(
        err.contains("ERR_WEB_INTEGRITY"),
        "expected checksum error, got: {err}"
    );

    // Cleanup on SIGINT: the extracted temp dir disappears when the server stops.
    let mut child = Command::new(&launcher)
        .args(["--port", "0", "--host", "127.0.0.1"])
        .current_dir(std::env::temp_dir())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn launcher");
    let stderr = child.stderr.take().unwrap();
    let mut reader = BufReader::new(stderr);
    let mut extracted: Option<PathBuf> = None;
    let mut log = String::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read launcher stderr");
        if n == 0 {
            break;
        }
        log.push_str(&line);
        if let Some(rest) = line.trim_end().strip_prefix("sofuu-web-server: extracted ") {
            if let Some((_, dir)) = rest.split_once(" to ") {
                extracted = Some(PathBuf::from(dir));
                break;
            }
        }
    }
    let dir = extracted.unwrap_or_else(|| panic!("no extraction line; stderr:\n{log}"));
    assert!(dir.is_dir(), "extracted dir should exist while serving");
    #[cfg(unix)]
    unsafe {
        libc::kill(child.id() as i32, libc::SIGINT);
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut exited = false;
    while std::time::Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            exited = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    if !exited {
        let _ = child.kill();
        let _ = child.wait();
    }
    assert!(exited, "launcher did not exit after SIGINT");
    assert!(
        !dir.exists(),
        "extracted temp dir must be removed on exit: {}",
        dir.display()
    );
    let _ = fs::remove_dir_all(&out);
}

fn http_get(port: u16, path: &str) -> (String, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        path
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf).unwrap();
    let text = String::from_utf8_lossy(&buf).to_string();
    let (head, body) = match text.split_once("\r\n\r\n") {
        Some(x) => x,
        None => (text.as_str(), ""),
    };
    (
        head.lines().next().unwrap_or("").to_string(),
        body.to_string(),
    )
}

#[test]
fn compile_web_emits_aot_bytecode_and_a_runnable_launcher() {
    let out = std::env::temp_dir().join(format!("sofuu-compile-web-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out);

    let status = Command::new(bin())
        .args(["compile", "--web"])
        .arg(fixture())
        .arg("-o")
        .arg(&out)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .expect("spawn compile");
    assert!(status.success(), "compile --web must exit 0");

    // static build
    assert!(out.join("index.html").is_file(), "index.html missing");
    assert!(
        out.join("about").join("index.html").is_file(),
        "about page missing"
    );

    // AOT manifest + bytecode
    let manifest_path = out.join("_sofuu").join("aot").join("manifest.json");
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["format"], "sofuu-web-aot/1");
    let pages = manifest["pages"].as_array().expect("pages array");
    assert!(
        pages.len() >= 3,
        "expected page routes in manifest, got {}",
        pages.len()
    );
    let modules = manifest["modules"].as_object().expect("modules object");
    assert!(modules.len() >= 2, "expected compiled modules");
    assert!(manifest["bytecode_bytes"].as_u64().unwrap() > 0);
    for (url, rel) in modules {
        let p = out.join("_sofuu").join("aot").join(rel.as_str().unwrap());
        let meta = fs::metadata(&p)
            .unwrap_or_else(|_| panic!("missing bytecode for {url}: {}", p.display()));
        assert!(meta.len() > 8, "empty bytecode for {url}");
    }
    for page in pages {
        assert!(
            page["bytecode"].is_string(),
            "page without bytecode: {page}"
        );
    }

    // launcher exists and is executable
    let launcher = out.join("sofuu-web-server");
    assert!(launcher.is_file(), "launcher missing");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert!(fs::metadata(&launcher).unwrap().permissions().mode() & 0o111 != 0);
    }

    // Run the launcher from an unrelated cwd: it must serve its embedded build.
    let srv = start_launcher(&launcher, &std::env::temp_dir());
    let port = srv.port;
    assert!(
        wait_for_port(port, Duration::from_secs(15)),
        "launcher did not start listening on {port}"
    );

    let (status_line, body) = http_get(port, "/");
    assert!(status_line.contains(" 200"), "GET / -> {status_line}");
    assert!(body.contains("Sofuu"), "unexpected index body");
    let (status_line, about) = http_get(port, "/about");
    assert!(
        status_line.contains(" 200"),
        "GET /about -> {status_line}: {about:?}"
    );
    let (status_line, _) = http_get(port, "/_sofuu/aot/manifest.json");
    assert!(
        status_line.contains(" 200"),
        "embedded manifest should be served: {status_line}"
    );

    let _ = fs::remove_dir_all(&out);
}

/// Stronger proof that the launcher really evaluates AOT bytecode at request
/// time: after the payload is extracted, delete the prebuilt page HTML and the
/// transformed route modules (out/app/*.tsx, written by export_static_modules)
/// that the source-based preview would otherwise read, then request the
/// routes. Only the compiled module graph can answer.
#[test]
fn compile_web_launcher_serves_pages_from_aot_bytecode_without_html_or_sources() {
    use std::io::{BufRead, BufReader};

    let out =
        std::env::temp_dir().join(format!("sofuu-compile-web-aot-only-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out);
    let status = Command::new(bin())
        .args(["compile", "--web"])
        .arg(fixture())
        .arg("-o")
        .arg(&out)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .status()
        .expect("spawn compile");
    assert!(status.success(), "compile --web must exit 0");

    let launcher = out.join("sofuu-web-server");
    assert!(launcher.is_file(), "launcher missing");
    let mut child = Command::new(&launcher)
        .args(["--port", "0", "--host", "127.0.0.1"])
        .current_dir(std::env::temp_dir())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn launcher");
    let stderr = child.stderr.take().expect("launcher stderr");
    let stdout = child.stdout.take().expect("launcher stdout");
    let mut reader = BufReader::new(stderr);
    let mut out_reader = BufReader::new(stdout);
    let _guard = Kill(child);

    // The launcher reports the extraction directory on stderr. Wait for that
    // line, then remove the static HTML and the page sources before the first
    // request.
    let mut extracted: Option<PathBuf> = None;
    let mut stderr_log = String::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read launcher stderr");
        if n == 0 {
            break;
        }
        stderr_log.push_str(&line);
        if let Some(rest) = line.trim_end().strip_prefix("sofuu-web-server: extracted ") {
            if let Some((_, dir)) = rest.split_once(" to ") {
                extracted = Some(PathBuf::from(dir));
                break;
            }
        }
    }
    let extracted = extracted.unwrap_or_else(|| {
        panic!("launcher did not report its extraction dir; stderr:\n{stderr_log}")
    });
    let mut port: Option<u16> = None;
    let mut stdout_log = String::new();
    loop {
        let mut line = String::new();
        let n = out_reader.read_line(&mut line).expect("read launcher stdout");
        if n == 0 {
            break;
        }
        stdout_log.push_str(&line);
        if let Some(p) = parse_port_from_line(&line) {
            port = Some(p);
            break;
        }
    }
    let port = port.unwrap_or_else(|| {
        panic!("launcher did not print its URL; stdout:\n{stdout_log}")
    });
    assert!(
        extracted.join("index.html").is_file(),
        "expected index.html in extracted build: {}",
        extracted.display()
    );
    assert!(
        extracted.join("about").join("index.html").is_file(),
        "expected about/index.html in extracted build"
    );
    assert!(
        extracted.join("redirect").join("index.html").is_file(),
        "expected redirect/index.html in extracted build"
    );
    assert!(
        extracted.join("stream").join("index.html").is_file(),
        "expected stream/index.html in extracted build"
    );

    // build::export_static_modules writes every transformed route module at
    // its URL path (out/app/page.tsx etc., with inline sourcesContent), so the
    // source-based preview would still be able to render from them. Remove
    // them as well. This is not an assertion on the payload shape: if a build
    // stops emitting these mirrors, deleting is simply a no-op.
    let app_dir = extracted.join("app");
    if app_dir.is_dir() {
        fs::remove_dir_all(&app_dir).unwrap();
    }
    assert!(
        !app_dir.exists(),
        "could not remove source-based preview modules"
    );
    for rel in [
        "index.html",
        "about/index.html",
        "redirect/index.html",
        "stream/index.html",
    ] {
        fs::remove_file(extracted.join(rel)).unwrap();
        assert!(!extracted.join(rel).exists());
    }

    assert!(
        wait_for_port(port, Duration::from_secs(15)),
        "launcher did not start listening on {port}\n{stderr_log}"
    );

    // "/" used to come from index.html / app/page.tsx: now only AOT bytecode.
    let (status_line, body) = http_get(port, "/");
    assert!(status_line.contains(" 200"), "GET / -> {status_line}");
    assert!(
        body.contains("Hello Sofuu"),
        "GET / was not rendered from AOT bytecode: {body:?}"
    );
    assert!(
        body.contains("SSR from sofuu-web"),
        "GET / is missing the SSR marker: {body:?}"
    );

    let (status_line, about) = http_get(port, "/about");
    assert!(status_line.contains(" 200"), "GET /about -> {status_line}");
    assert!(
        about.contains("About this fixture"),
        "GET /about was not rendered from AOT bytecode: {about:?}"
    );

    // These two also had prebuilt HTML; with it gone they must be AOT too.
    let (status_line, _) = http_get(port, "/redirect");
    assert!(
        status_line.contains(" 307"),
        "GET /redirect -> {status_line}"
    );
    let (status_line, stream) = http_get(port, "/stream");
    assert!(status_line.contains(" 200"), "GET /stream -> {status_line}");
    assert!(
        stream.contains("Streaming page"),
        "GET /stream was not rendered from AOT bytecode: {stream:?}"
    );

    // Dynamic params + searchParams from the request must reach the page.
    let (status_line, post) = http_get(port, "/posts/hello-world?q=hello");
    assert!(
        status_line.contains(" 200"),
        "GET /posts/hello-world?q=hello -> {status_line}"
    );
    assert!(
        post.contains("Post: hello-world"),
        "dynamic params missing: {post:?}"
    );
    assert!(
        post.contains("query: hello"),
        "searchParams missing: {post:?}"
    );

    // A second request exercises the pooled/reused SSR worker.
    let (status_line, again) = http_get(port, "/about");
    assert!(
        status_line.contains(" 200"),
        "second GET /about -> {status_line}"
    );
    assert!(again.contains("About this fixture"));

    // Static assets and the manifest still come from the preview fallback.
    let (status_line, hello) = http_get(port, "/hello.txt");
    assert!(
        status_line.contains(" 200"),
        "GET /hello.txt -> {status_line}"
    );
    assert!(
        hello.contains("hello from public"),
        "static asset missing: {hello:?}"
    );
    let (status_line, manifest_body) = http_get(port, "/_sofuu/aot/manifest.json");
    assert!(status_line.contains(" 200"), "manifest -> {status_line}");
    assert!(
        manifest_body.contains("sofuu-web-aot/1"),
        "manifest body unexpected: {manifest_body:?}"
    );
    let (status_line, _) = http_get(port, "/nope");
    assert!(status_line.contains(" 404"), "GET /nope -> {status_line}");

    drop(reader);
    let _ = fs::remove_dir_all(&out);
    let _ = fs::remove_dir_all(&extracted);
}

#[test]
fn compile_web_embeds_a_brain_file() {
    let out = std::env::temp_dir().join(format!("sofuu-compile-web-brain-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out);
    let brain = std::env::temp_dir().join(format!("sofuu-brain-{}.qtsq", std::process::id()));
    fs::write(&brain, b"fake-brain-bytes").unwrap();
    let status = Command::new(bin())
        .args(["compile", "--web"])
        .arg(fixture())
        .arg("-o")
        .arg(&out)
        .arg("--embed-brain")
        .arg(&brain)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .status()
        .expect("spawn compile");
    assert!(status.success());
    assert_eq!(
        fs::read(out.join("_sofuu").join("aot").join("brain.qtsq")).unwrap(),
        b"fake-brain-bytes"
    );
    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(out.join("_sofuu").join("aot").join("manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["brain"], "brain.qtsq");
    let _ = fs::remove_file(&brain);
    let _ = fs::remove_dir_all(&out);
}
