//! Opt-in local control transport for the live emulator (E9.5).
//!
//! JSON-lines request/response over a Unix socket (`--control`) or stdin/stdout
//! (`--control-stdio`). Off by default, local-only and never a network
//! listener; every request executes through [`EmuDriver`].

use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use serde_json::{json, Value};

use crate::emu_driver::EmuDriver;

/// One JSON-line request may carry a large screenshot path or a policy object,
/// but never an unbounded stream. The cap bounds memory on a stalled/malicious
/// local client.
const MAX_CONTROL_LINE: usize = 64 * 1024;

/// Execute one control request. Recognised commands are the driver surface
/// plus raw `state`/`anchor`/`wait`/`capture`/`gesture` passthroughs.
pub fn handle_request(driver: &EmuDriver, req: &Value) -> Value {
    let cmd = req.get("cmd").and_then(Value::as_str).unwrap_or("");
    let result = (|| -> Result<Value, String> {
        match cmd {
            "state" => driver.state(),
            "anchor" => {
                let id = req
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or("anchor needs an id")?;
                Ok(json!({ "rect": driver.anchor(id)? }))
            }
            "tap" => {
                if let Some(id) = req.get("id").and_then(Value::as_str) {
                    driver.tap(id)
                } else {
                    let (x, y) = xy(req)?;
                    driver.tap_at(x, y)
                }
            }
            "tap_at" => {
                let (x, y) = xy(req)?;
                driver.tap_at(x, y)
            }
            "pointer" => {
                let action = req.get("action").and_then(Value::as_str).unwrap_or("move");
                let button = req.get("button").and_then(Value::as_u64).unwrap_or(0) as u8;
                let modifiers = req.get("modifiers").and_then(Value::as_u64).unwrap_or(0) as u32;
                if let Some(id) = req.get("id").and_then(Value::as_str) {
                    driver.pointer_at(id, action, button, modifiers)
                } else {
                    let (x, y) = xy(req)?;
                    driver.pointer(action, x, y, button, modifiers)
                }
            }
            "drag" | "swipe" => {
                let from = pair(req.get("from")).ok_or("drag needs from [x,y]")?;
                let to = pair(req.get("to")).ok_or("drag needs to [x,y]")?;
                let steps = req.get("steps").and_then(Value::as_u64).unwrap_or(12) as usize;
                let ms = req.get("duration_ms").and_then(Value::as_f64).unwrap_or(240.0);
                driver.drag(from, to, steps, ms)
            }
            "scroll" => {
                let id = req.get("id").and_then(Value::as_str);
                let point = pair(req.get("point"));
                let dx = req.get("dx").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                let dy = req.get("dy").and_then(Value::as_f64).unwrap_or(0.0) as f32;
                driver.scroll(id, point, dx, dy)
            }
            "key" => {
                let key = req.get("key").and_then(Value::as_str).ok_or("key needs a key")?;
                let mods = req.get("modifiers").and_then(Value::as_u64).unwrap_or(0) as u32;
                driver.key(key, mods)
            }
            "text" => {
                let text = req.get("text").and_then(Value::as_str).ok_or("text needs text")?;
                driver.text(text)
            }
            "paste" => {
                let text = req.get("text").and_then(Value::as_str).ok_or("paste needs text")?;
                driver.paste(text)
            }
            "back" => driver.back(),
            "action" => {
                let action = req
                    .get("action")
                    .and_then(Value::as_str)
                    .ok_or("action needs a name")?;
                driver.action(action)
            }
            "keyboard" => driver.action("keyboard"),
            "wait" => {
                if req.get("settled").and_then(Value::as_bool) == Some(true) {
                    let timeout = req.get("timeout_ms").and_then(Value::as_u64).unwrap_or(10_000);
                    driver.wait_settled(timeout)
                } else {
                    let ms = req.get("ms").and_then(Value::as_f64).unwrap_or(16.0);
                    driver.wait_ms(ms)
                }
            }
            "set_env" => {
                let theme = req.get("theme").and_then(Value::as_str).ok_or("set_env needs theme")?;
                driver.set_theme(theme)
            }
            "assert" => {
                driver.assert(req.get("assert").unwrap_or(req))?;
                Ok(json!({ "passed": true }))
            }
            "host" => {
                if let Some(fault) = req.get("fault").and_then(Value::as_str) {
                    crate::emu_host::set_fault(fault)
                } else if let Some(fault) = req.get("clear_fault").and_then(Value::as_str) {
                    crate::emu_host::clear_fault(fault)
                } else if let Some(action) = req.get("action").and_then(Value::as_str) {
                    Ok(crate::emu_host::invoke(
                        action,
                        req.get("args").unwrap_or(&Value::Null),
                        None,
                    ))
                } else {
                    Ok(crate::emu_host::snapshot())
                }
            }
            "design" => {
                let action = req
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("state");
                driver.design(action, req.clone())
            }
            "strip_action" => {
                let action = req
                    .get("action")
                    .and_then(Value::as_str)
                    .ok_or("strip_action needs an action")?;
                driver.strip_action(action)
            }
            "screenshot" => {
                let path = req
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("screenshot needs a path")?;
                let annotated = req.get("mode").and_then(Value::as_str) == Some("annotated");
                let audit = req.get("audit").and_then(Value::as_bool).unwrap_or(true);
                let overlay = req.get("overlay").and_then(Value::as_bool).unwrap_or(false);
                let rules = req.get("rules").cloned().unwrap_or_else(|| json!({}));
                driver.screenshot_with(Path::new(path), annotated, audit, &rules, overlay)
            }
            "shutdown" => {
                driver.command(json!({ "cmd": "shutdown" }))?;
                Ok(json!({ "shutdown": true }))
            }
            other => Err(format!("unknown control command '{other}'")),
        }
    })();

    let mut response = match result {
        Ok(value) => json!({ "ok": true, "session": "sofuu-emu", "result": value }),
        Err(error) => json!({ "ok": false, "session": "sofuu-emu", "error": error }),
    };
    /* Echo the caller's correlation id (`request_id`; plain `id` is a node
     * target) so multiplexed stdio clients can match replies even if stdout
     * carries other JSON lines. */
    if let (Some(id), Some(obj)) = (req.get("request_id"), response.as_object_mut()) {
        obj.insert("request_id".to_string(), id.clone());
    }
    response
}

fn xy(req: &Value) -> Result<(f32, f32), String> {
    let x = req.get("x").and_then(Value::as_f64).ok_or("missing x")? as f32;
    let y = req.get("y").and_then(Value::as_f64).ok_or("missing y")? as f32;
    Ok((x, y))
}

fn pair(value: Option<&Value>) -> Option<[f32; 2]> {
    let arr = value?.as_array()?;
    Some([
        arr.first()?.as_f64()? as f32,
        arr.get(1)?.as_f64()? as f32,
    ])
}

/// Read one bounded UTF-8 line. `Ok(None)` is EOF; an overlong line is
/// drained to its newline and reported so the caller can answer and continue
/// instead of desynchronising the stream.
fn read_control_line(reader: &mut impl BufRead) -> std::io::Result<Option<Result<String, String>>> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if buf.len() + pos > MAX_CONTROL_LINE {
                reader.consume(pos + 1);
                return Ok(Some(Err(format!(
                    "control line exceeds {MAX_CONTROL_LINE} bytes"
                ))));
            }
            buf.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            break;
        }
        if buf.len() + available.len() > MAX_CONTROL_LINE {
            let take = available.len();
            reader.consume(take);
            // Drain the rest of this oversized line without allocating it.
            loop {
                let more = reader.fill_buf()?;
                if more.is_empty() {
                    break;
                }
                match more.iter().position(|&b| b == b'\n') {
                    Some(pos) => {
                        reader.consume(pos + 1);
                        break;
                    }
                    None => {
                        let n = more.len();
                        reader.consume(n);
                    }
                }
            }
            return Ok(Some(Err(format!(
                "control line exceeds {MAX_CONTROL_LINE} bytes"
            ))));
        }
        let n = available.len();
        buf.extend_from_slice(available);
        reader.consume(n);
    }
    match String::from_utf8(buf) {
        Ok(line) => Ok(Some(Ok(line))),
        Err(_) => Ok(Some(Err("control line is not valid UTF-8".to_string()))),
    }
}

/// The socket must live in an owner-only directory so another local user
/// cannot connect or replace it. `/tmp` (mode 1777) is rejected by design.
#[cfg(unix)]
fn validate_socket_dir(path: &str) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let parent = Path::new(path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let meta = std::fs::metadata(parent)
        .map_err(|e| format!("control socket directory {}: {e}", parent.display()))?;
    if !meta.is_dir() {
        return Err(format!(
            "control socket parent {} is not a directory",
            parent.display()
        ));
    }
    let mode = meta.permissions().mode() & 0o777;
    if mode & 0o077 != 0 {
        return Err(format!(
            "control socket directory {} must be owner-only (0700); mode is {:o}",
            parent.display(),
            mode
        ));
    }
    Ok(())
}

#[cfg(unix)]
pub fn serve_socket(path: &str, driver: EmuDriver) -> Result<(), String> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    use std::os::unix::net::UnixListener;

    validate_socket_dir(path)?;
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_socket() => {
            std::fs::remove_file(path)
                .map_err(|e| format!("remove stale control socket {path}: {e}"))?;
        }
        Ok(_) => {
            return Err(format!(
                "refusing to replace {path}: it exists and is not a Unix socket"
            ))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("inspect control socket {path}: {e}")),
    }
    let listener = UnixListener::bind(path).map_err(|e| format!("bind {path}: {e}"))?;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    eprintln!("\x1b[90m  control: {path} (local JSON-lines; off when the window closes)\x1b[0m");
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let driver = driver.clone();
        std::thread::spawn(move || {
            let reader = BufReader::new(match stream.try_clone() {
                Ok(s) => s,
                Err(_) => return,
            });
            let mut writer = stream;
            let mut reader = reader;
            loop {
                let line = match read_control_line(&mut reader) {
                    Ok(Some(Ok(line))) => line,
                    Ok(Some(Err(error))) => {
                        let response = json!({ "ok": false, "error": error });
                        let _ = writeln!(writer, "{response}");
                        let _ = writer.flush();
                        continue;
                    }
                    Ok(None) => break,
                    Err(_) => break,
                };
                if line.trim().is_empty() {
                    continue;
                }
                let response = match serde_json::from_str::<Value>(&line) {
                    Ok(request) => handle_request(&driver, &request),
                    Err(e) => json!({ "ok": false, "error": format!("invalid JSON: {e}") }),
                };
                let shutdown = response
                    .get("result")
                    .and_then(|r| r.get("shutdown"))
                    .and_then(Value::as_bool)
                    == Some(true);
                if writeln!(writer, "{response}").is_err() || writer.flush().is_err() {
                    break;
                }
                if shutdown {
                    break;
                }
            }
        });
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn serve_socket(_path: &str, _driver: EmuDriver) -> Result<(), String> {
    Err("--control is implemented for Unix sockets; use --control-stdio".to_string())
}

pub fn serve_stdio(driver: EmuDriver) -> Result<(), String> {
    eprintln!("\x1b[90m  control: stdio JSON-lines\x1b[0m");
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    loop {
        let line = match read_control_line(&mut reader) {
            Ok(Some(Ok(line))) => line,
            Ok(Some(Err(error))) => {
                let response = json!({ "ok": false, "error": error });
                writeln!(stdout, "{response}").map_err(|e| e.to_string())?;
                stdout.flush().map_err(|e| e.to_string())?;
                continue;
            }
            Ok(None) => break,
            Err(e) => return Err(e.to_string()),
        };
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(&line) {
            Ok(request) => handle_request(&driver, &request),
            Err(e) => json!({ "ok": false, "error": format!("invalid JSON: {e}") }),
        };
        let shutdown = response
            .get("result")
            .and_then(|r| r.get("shutdown"))
            .and_then(Value::as_bool)
            == Some(true);
        writeln!(stdout, "{response}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        if shutdown {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn bounded_reader_accepts_normal_lines_and_rejects_oversized_ones() {
        let mut ok = Cursor::new(b"{\"cmd\":\"state\"}\n{\"cmd\":\"host\"}\n".to_vec());
        let first = read_control_line(&mut ok).unwrap().unwrap().unwrap();
        assert!(first.contains("state"));
        let second = read_control_line(&mut ok).unwrap().unwrap().unwrap();
        assert!(second.contains("host"));
        assert!(read_control_line(&mut ok).unwrap().is_none());

        let mut huge = Cursor::new(vec![b'x'; MAX_CONTROL_LINE + 10]);
        let err = read_control_line(&mut huge).unwrap().unwrap().unwrap_err();
        assert!(err.contains("exceeds"), "{err}");
        // The oversized line was drained; the next call is clean EOF.
        assert!(read_control_line(&mut huge).unwrap().is_none());
    }

    #[cfg(unix)]
    #[test]
    fn control_socket_directory_must_be_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "sofuu-ctl-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let sock = dir.join("control.sock");
        assert!(validate_socket_dir(&sock.to_string_lossy()).is_ok());

        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let err = validate_socket_dir(&sock.to_string_lossy()).unwrap_err();
        assert!(err.contains("0700"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
