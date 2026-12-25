//! M5.1: sofuu.web.json `policyFile` is validated at startup and installed
//! into pooled QuickJS workers before any API route or SSR evaluation runs.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

mod common;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_sofuu-web")
}

fn temp_app(tag: &str, files: &[(&str, &str)]) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "sofuu-web-{}-{}-{}",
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

fn http_get(port: u16, path: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((text.as_str(), ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, body.to_string())
}

const READ_ROUTE: &str = r#"export async function GET() {
  const target = String((globalThis.process && globalThis.process.env) ? (globalThis.process.env.SOFUU_TEST_READ_PATH || "") : "");
  try {
    const text = await sofuu.fs.readFile(target || "/etc/hosts");
    return Response.json({ ok: true, text: String(text).slice(0, 40) });
  } catch (e) {
    return Response.json({ ok: false, code: (e && e.code) || "ERR", message: String((e && e.message) || e) }, { status: 403 });
  }
}
"#;

#[test]
fn policy_file_denies_api_route_file_reads() {
    let allowed = temp_app(
        "policy-allow",
        &[
            ("app/api/read/route.ts", READ_ROUTE),
            ("allow.txt", "allowed-content"),
        ],
    );
    let allowed_file = allowed.join("allow.txt").to_string_lossy().to_string();

    // No policyFile: the default policy allows fs.read anywhere.
    let mut cmd = Command::new(bin());
    cmd.args([
        "dev",
        allowed.to_str().unwrap(),
        "--port",
        "0",
        "--host",
        "127.0.0.1",
    ])
    .env("SOFUU_TEST_READ_PATH", &allowed_file);
    let srv = common::spawn_server(cmd, Duration::from_secs(30));
    let (status, body) = http_get(srv.port, "/api/read");
    assert_eq!(status, 200, "default policy should allow the read: {body}");
    assert!(body.contains("allowed-content"), "read body: {body}");
    drop(srv);

    // policyFile with fs.read off → the worker refuses at the policy boundary.
    let denied = temp_app(
        "policy-deny",
        &[
            ("app/api/read/route.ts", READ_ROUTE),
            ("allow.txt", "secret-content"),
            ("sofuu.web.json", r#"{"policyFile":"policy.json"}"#),
            ("policy.json", r#"{"fs":{"read":"off"}}"#),
        ],
    );
    let denied_file = denied.join("allow.txt").to_string_lossy().to_string();
    let mut cmd = Command::new(bin());
    cmd.args([
        "dev",
        denied.to_str().unwrap(),
        "--port",
        "0",
        "--host",
        "127.0.0.1",
    ])
    .env("SOFUU_TEST_READ_PATH", &denied_file);
    let srv = common::spawn_server(cmd, Duration::from_secs(30));
    let (status, body) = http_get(srv.port, "/api/read");
    assert_eq!(status, 403, "policyFile must deny fs.read: {body}");
    assert!(
        body.contains("E_PERMISSION_DENIED"),
        "expected typed policy denial, got: {body}"
    );
    drop(srv);

    let _ = fs::remove_dir_all(&allowed);
    let _ = fs::remove_dir_all(&denied);
}

#[test]
fn invalid_policy_file_fails_closed_at_startup() {
    let root = temp_app(
        "policy-invalid",
        &[
            ("app/page.tsx", "export default function Page() { return <h1>ok</h1>; }"),
            ("sofuu.web.json", r#"{"policyFile":"policy.json"}"#),
            // fs.read must be a string/bool/list — a number is rejected by the validator.
            ("policy.json", r#"{"fs":{"read":123}}"#),
        ],
    );
    let mut child = Command::new(bin())
        .args([
            "dev",
            root.to_str().unwrap(),
            "--port",
            "0",
            "--host",
            "127.0.0.1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn dev");
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut status = None;
    while Instant::now() < deadline {
        if let Ok(Some(st)) = child.try_wait() {
            status = Some(st);
            break;
        }
        thread::sleep(Duration::from_millis(30));
    }
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    let st = status.expect("dev server started despite an invalid policyFile");
    assert!(!st.success(), "invalid policyFile must exit non-zero");
    let mut err = String::new();
    if let Some(mut e) = child.stderr.take() {
        let _ = e.read_to_string(&mut err);
    }
    assert!(
        err.contains("policyFile"),
        "startup error should name the policyFile: {err}"
    );
    let _ = fs::remove_dir_all(&root);
}
