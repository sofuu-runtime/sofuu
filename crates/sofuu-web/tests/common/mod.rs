//! Shared test harness for sofuu-web integration tests.
//!
//! Servers are always launched with `--port 0` (OS-assigned ephemeral port)
//! and their startup URL line is parsed to learn the actual port. This
//! eliminates the `free_port()` bind-then-drop race where two parallel tests
//! can observe the same free port before either server binds it.

#![allow(dead_code)]

use std::io::{BufRead, BufReader};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

pub struct Server {
    pub child: Child,
    pub port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Extract the port from the first `http://host:port` URL in a line.
pub fn parse_port_from_line(line: &str) -> Option<u16> {
    let i = line.find("http://")?;
    let rest = &line[i + 7..];
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '/' || c == '"' || c == '\'')
        .unwrap_or(rest.len());
    let authority = &rest[..end];
    let (_, port) = authority.rsplit_once(':')?;
    port.parse::<u16>().ok()
}

/// Spawn `cmd` (which must be configured with `--port 0`) and wait for it to
/// print its listening URL. The returned `Server` owns the child; stdout is
/// drained on a background thread so the server never blocks on a full pipe.
pub fn spawn_server(mut cmd: Command, timeout: Duration) -> Server {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut child = cmd.spawn().expect("spawn server");
    let stdout = child.stdout.take().expect("piped stdout");
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut sent = false;
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if !sent {
                        if let Some(p) = parse_port_from_line(&line) {
                            let _ = tx.send(p);
                            sent = true;
                        }
                    }
                }
            }
        }
    });
    let port = match rx.recv_timeout(timeout) {
        Ok(p) => p,
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            panic!("server did not print its URL within {:?}", timeout);
        }
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Server { child, port };
        }
        if let Ok(Some(st)) = child.try_wait() {
            panic!("server exited before listening ({:?})", st);
        }
        thread::sleep(Duration::from_millis(10));
    }
    let _ = child.kill();
    let _ = child.wait();
    panic!("server printed port {} but is not accepting connections", port);
}
