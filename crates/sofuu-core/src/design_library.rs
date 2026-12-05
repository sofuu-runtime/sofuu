//! Emulator-owned `sofuu-library` child process (D2).
//!
//! The library is a separate GPU window process speaking private JSON-lines
//! over stdio. This module locates/spawns it, keeps the pipe alive, and
//! forwards `pick` events to the frame-serialised design command route. It
//! never listens on a network socket and never reads app files.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::ui_bridge;

/// Protocol version shared with `sofuu-library`.
pub const LIBRARY_PROTOCOL_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub enum LibraryEvent {
    Ready {
        entries: u64,
    },
    Pick {
        entry: String,
        source: Option<Value>,
    },
    Closed,
    Error(String),
}

/// Parse one library → emulator protocol line. Unknown events/fields are
/// ignored so a newer library cannot break an older emulator.
pub fn parse_event(line: &str) -> Option<LibraryEvent> {
    let value: Value = serde_json::from_str(line.trim()).ok()?;
    match value.get("event").and_then(Value::as_str)? {
        "ready" => Some(LibraryEvent::Ready {
            entries: value.get("entries").and_then(Value::as_u64).unwrap_or(0),
        }),
        "pick" => {
            let entry = value.get("entry").and_then(Value::as_str)?.to_string();
            Some(LibraryEvent::Pick {
                entry,
                source: value.get("source").filter(|v| !v.is_null()).cloned(),
            })
        }
        "closed" => Some(LibraryEvent::Closed),
        other => Some(LibraryEvent::Error(format!(
            "unknown library event '{other}'"
        ))),
    }
}

/// Locate `sofuu-library`: `SOFUU_LIBRARY_BIN`, next to the current executable,
/// the workspace `target/{debug,release}`, then `PATH`.
pub fn locate_binary() -> Result<PathBuf, String> {
    if let Ok(path) = std::env::var("SOFUU_LIBRARY_BIN") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!(
            "SOFUU_LIBRARY_BIN does not point at a file: {}",
            path.display()
        ));
    }
    let name = if cfg!(windows) {
        "sofuu-library.exe"
    } else {
        "sofuu-library"
    };
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(name));
            candidates.push(dir.join("lib").join(name));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join("release").join(name));
                candidates.push(parent.join("debug").join(name));
            }
        }
    }
    candidates.push(PathBuf::from("target/release").join(name));
    candidates.push(PathBuf::from("target/debug").join(name));
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            candidates.push(dir.join(name));
        }
    }
    for candidate in candidates {
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "cannot find `{name}`; build it with `cargo build -p sofuu-gpu --bin sofuu-library`, \
         put it next to `sofuu`, or set SOFUU_LIBRARY_BIN"
    ))
}

/// A live library child process.
pub struct LibraryProcess {
    child: Child,
    stdin: ChildStdin,
    events: Receiver<LibraryEvent>,
    pid: u32,
    closed: bool,
}

impl LibraryProcess {
    pub fn spawn(theme: &str, size: (u32, u32)) -> Result<Self, String> {
        let bin = locate_binary()?;
        let mut command = Command::new(&bin);
        command
            .arg("--stdio")
            .arg("--theme")
            .arg(theme)
            .arg("--size")
            .arg(format!("{}x{}", size.0, size.1));
        /* Engine-native CI smoke: the child emits one pick and exits after
         * its first settled frame. Never set in normal runs. */
        if let Ok(entry) = std::env::var("SOFUU_LIBRARY_AUTOPICK") {
            if !entry.trim().is_empty() {
                command.arg("--auto-pick").arg(entry);
            }
        }
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", bin.display()))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "library stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "library stdout unavailable".to_string())?;
        let pid = child.id();
        let (tx, events) = mpsc::channel();
        std::thread::Builder::new()
            .name("sofuu-library-reader".to_string())
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    let Ok(line) = line else { break };
                    if line.trim().is_empty() {
                        continue;
                    }
                    let event = parse_event(&line)
                        .unwrap_or_else(|| LibraryEvent::Error(format!("bad line: {line}")));
                    /* Picks are applied on this thread, not the emulator
                     * pump: the worker may be parked in a journey wait while
                     * the user clicks the library. The design command route is
                     * frame-serialised and thread-safe. */
                    if let LibraryEvent::Pick { entry, source } = &event {
                        eprintln!("\x1b[90m  library pick {entry}\x1b[0m");
                        if let Err(error) = forward_pick(entry, source.as_ref()) {
                            eprintln!("\x1b[31mError:\x1b[0m library pick: {error}");
                        }
                    }
                    let stop = matches!(event, LibraryEvent::Closed);
                    if tx.send(event).is_err() || stop {
                        break;
                    }
                }
                let _ = tx.send(LibraryEvent::Closed);
            })
            .map_err(|e| format!("library reader thread: {e}"))?;
        let mut process = Self {
            child,
            stdin,
            events,
            pid,
            closed: false,
        };
        process.send(json!({
            "cmd": "hello",
            "version": LIBRARY_PROTOCOL_VERSION,
            "theme": theme,
        }))?;
        Ok(process)
    }

    fn send(&mut self, value: Value) -> Result<(), String> {
        if self.closed {
            return Err("library process is closed".to_string());
        }
        let line = value.to_string();
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("library write: {e}"))
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn is_running(&mut self) -> bool {
        if self.closed {
            return false;
        }
        match self.child.try_wait() {
            Ok(Some(_)) => {
                self.closed = true;
                false
            }
            Ok(None) => true,
            Err(_) => false,
        }
    }

    pub fn raise(&mut self) -> Result<(), String> {
        self.send(json!({ "cmd": "raise" }))
    }

    pub fn set_theme(&mut self, theme: &str) -> Result<(), String> {
        self.send(json!({ "cmd": "theme", "theme": theme }))
    }

    pub fn try_recv(&self) -> Option<LibraryEvent> {
        self.events.try_recv().ok()
    }

    pub fn events(&self) -> &Receiver<LibraryEvent> {
        &self.events
    }

    /// Graceful shutdown: protocol line, 500 ms wait, then kill.
    pub fn shutdown(&mut self) {
        if self.closed {
            return;
        }
        let _ = self.send(json!({ "cmd": "shutdown" }));
        self.closed = true;
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
                Err(_) => break,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LibraryProcess {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Forward a library pick to the live emulator exactly like `EmuDriver`:
/// enter Design editing, arm the placement ghost, then raise the emulator.
pub fn forward_pick(entry: &str, source: Option<&Value>) -> Result<Value, String> {
    let mut pick = json!({
        "cmd": "design",
        "action": "library_pick",
        "entry": entry,
        "place": true,
    });
    if let Some(source) = source {
        pick["source"] = source.clone();
    }
    // A pick while Preview is active must still place, so make editing
    // explicit rather than failing the command.
    let _ = ui_bridge::command_raw(
        &json!({ "cmd": "design", "action": "enable", "on": true }).to_string(),
    );
    let _ = ui_bridge::command_raw(
        &json!({ "cmd": "design", "action": "preview", "on": false }).to_string(),
    );
    let raw = ui_bridge::command_raw(&pick.to_string())
        .map_err(|code| format!("library pick command unavailable (code {code})"))?;
    let reply: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
    if reply.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(reply
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("library pick rejected")
            .to_string());
    }
    let _ = ui_bridge::command_raw(&json!({ "cmd": "activate" }).to_string());
    Ok(reply)
}

/// Report library running/pid state to the design session/strip.
pub fn report_status(process: Option<&mut LibraryProcess>) {
    let (running, pid) = match process {
        Some(process) => (process.is_running(), Some(process.pid())),
        None => (false, None),
    };
    let _ = ui_bridge::command_raw(
        &json!({
            "cmd": "design",
            "action": "library_status",
            "running": running,
            "pid": pid,
        })
        .to_string(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ready_pick_and_closed() {
        assert_eq!(
            parse_event(r#"{"event":"ready","version":1,"entries":63}"#),
            Some(LibraryEvent::Ready { entries: 63 })
        );
        let pick = parse_event(
            r#"{"event":"pick","entry":"kit:card","source":{"kind":"kit","widget":"card"}}"#,
        )
        .unwrap();
        match pick {
            LibraryEvent::Pick { entry, source } => {
                assert_eq!(entry, "kit:card");
                assert_eq!(source.unwrap()["widget"], "card");
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(
            parse_event(r#"{"event":"closed"}"#),
            Some(LibraryEvent::Closed)
        );
        assert!(parse_event("not json").is_none());
        assert!(parse_event(r#"{"event":"nope"}"#)
            .unwrap()
            .to_string()
            .contains("unknown"));
    }

    #[test]
    fn pick_line_is_design_serialized() {
        let value = json!({
            "cmd": "design",
            "action": "library_pick",
            "entry": "kit:card",
            "place": true,
        });
        assert_eq!(value["action"], "library_pick");
        assert_eq!(value["place"], true);
    }
}

impl std::fmt::Display for LibraryEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LibraryEvent::Ready { entries } => write!(f, "ready({entries})"),
            LibraryEvent::Pick { entry, .. } => write!(f, "pick({entry})"),
            LibraryEvent::Closed => write!(f, "closed"),
            LibraryEvent::Error(error) => write!(f, "error({error})"),
        }
    }
}
