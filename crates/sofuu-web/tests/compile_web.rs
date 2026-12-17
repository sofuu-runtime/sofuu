//! End-to-end: sofuu-web compile --web <dir> -o <out> produces the static
//! build, AOT module bytecode + manifest, and a runnable standalone launcher.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_sofuu-web"))
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/app")
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn wait_for_port(port: u16, timeout: Duration) -> bool {
    let start = Instant::now();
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

struct Kill(Child);
impl Drop for Kill {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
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
    let port = free_port();
    let child = Command::new(&launcher)
        .args(["--port", &port.to_string(), "--host", "127.0.0.1"])
        .current_dir(std::env::temp_dir())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn launcher");
    let _guard = Kill(child);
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
    let port = free_port();
    let mut child = Command::new(&launcher)
        .args(["--port", &port.to_string(), "--host", "127.0.0.1"])
        .current_dir(std::env::temp_dir())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn launcher");
    let stderr = child.stderr.take().expect("launcher stderr");
    let mut reader = BufReader::new(stderr);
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
