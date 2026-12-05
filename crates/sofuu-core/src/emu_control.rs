//! Opt-in local control transport for the live emulator (E9.5).
//!
//! JSON-lines request/response over a Unix socket (`--control`) or stdin/stdout
//! (`--control-stdio`). Off by default, local-only and never a network
//! listener; every request executes through [`EmuDriver`].

use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use serde_json::{json, Value};

use crate::emu_driver::EmuDriver;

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
                let (x, y) = xy(req)?;
                let action = req.get("action").and_then(Value::as_str).unwrap_or("move");
                let button = req.get("button").and_then(Value::as_u64).unwrap_or(0) as u8;
                let modifiers = req.get("modifiers").and_then(Value::as_u64).unwrap_or(0) as u32;
                driver.pointer(action, x, y, button, modifiers)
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

#[cfg(unix)]
pub fn serve_socket(path: &str, driver: EmuDriver) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;

    if Path::new(path).exists() {
        let _ = std::fs::remove_file(path);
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
            for line in reader.lines() {
                let Ok(line) = line else { break };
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
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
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
