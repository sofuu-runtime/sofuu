//! fetch() bridge proof: an API route awaiting a real HTTP fetch must settle
//! because the engine's libuv loop is pumped while the event loop is alive.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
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

fn start_dev_with_env() -> Server {
    let port = free_port();
    let child = Command::new(bin())
        .args([
            "dev",
            fixture_root().to_str().unwrap(),
            "--port",
            &port.to_string(),
            "--host",
            "127.0.0.1",
        ])
        .env("SOFUU_ALLOW_LOOPBACK", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn sofuu-web dev");
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Server { child, port };
        }
        if Instant::now() > deadline {
            panic!("dev server did not listen on {port}");
        }
        thread::sleep(Duration::from_millis(40));
    }
}

fn get_json(port: u16, path: &str) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("no header terminator");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let status = head
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u16>()
        .unwrap();
    (
        status,
        String::from_utf8_lossy(&raw[split + 4..]).into_owned(),
    )
}

#[test]
fn api_route_await_fetch_settles_through_engine_loop() {
    // Tiny upstream server that answers one HTTP request.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let upstream = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            let body = b"bridge-ok";
            let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes());
            let _ = s.write_all(body);
            let _ = s.flush();
        }
    });
    let srv = start_dev_with_env();
    let target = format!("http%3A%2F%2F127.0.0.1%3A{upstream}%2F");
    let started = Instant::now();
    let (status, body) = get_json(srv.port, &format!("/api/fetch?u={target}"));
    assert_eq!(status, 200, "fetch route response: {body}");
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "fetch should settle, not time out"
    );
    let v: serde_json::Value = serde_json::from_str(&body).expect("JSON from /api/fetch");
    assert_eq!(
        v.get("ok").and_then(|x| x.as_bool()),
        Some(true),
        "body: {body}"
    );
    assert_eq!(
        v.get("text").and_then(|x| x.as_str()),
        Some("bridge-ok"),
        "body: {body}"
    );
    assert_eq!(v.get("status").and_then(|x| x.as_u64()), Some(200));

    // A plain synchronous API route still works in the same server process.
    let (s2, b2) = get_json(srv.port, "/api/hello");
    assert_eq!(s2, 200);
    assert!(b2.contains("\"hello\":\"world\""), "body: {b2}");
}
