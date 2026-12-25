//! Desktop side of the shared v2 host-action ABI.
//!
//! `v2_ui/bridge.js` installs the polled queue whenever the shell seeds
//! `__v2.hostBridge = "queue"`. The desktop prelude does that before the
//! bundle runs, so screens can call the same `SofuuHost.request(...)` the
//! Apple and Android hosts service. Every answer is a typed envelope; an
//! unsupported action is `E_HOST_UNKNOWN`, never a fabricated success
//! (RULES.md §1.9).
//!
//! `http.request` / `lan.request` evaluate the live R7 policy through the
//! runtime first (the same `net.fetch` request `sofuu-core::emu_host` builds)
//! and only then invoke the system curl. `lan.request` additionally refuses
//! public addresses so it cannot become an internet proxy.

use std::io::{BufRead, BufReader, Write};
use std::net::{IpAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use sofuu_ffi::SofuuRuntime;

const MAX_BODY: usize = 2 * 1024 * 1024;
const TAKE: &str = "(function(){var g=globalThis;try{var f=g.__sofuu_host_take;\
                    return JSON.stringify(f?JSON.parse(f()):[]);}catch(e){return '[]';}})()";

/// Drain the host queue and resolve every entry. Called from the UI pump so
/// the runtime thread is the only thread that touches QuickJS.
pub fn poll(rt: &SofuuRuntime, width: f32, height: f32) {
    // Followers from `host.reconnect` park their frames here; forward them
    // before servicing the queue so a live replay lands ahead of new asks.
    pump_live_events(rt);
    // A handler can enqueue another request; bound the per-tick work.
    for _ in 0..8 {
        let Some(raw) = rt.eval_string_value(TAKE) else {
            break;
        };
        let Ok(items) = serde_json::from_str::<Vec<Value>>(&raw) else {
            break;
        };
        if items.is_empty() {
            break;
        }
        for item in items {
            let Some(id) = item.get("id").and_then(Value::as_str) else {
                continue;
            };
            if id.is_empty() {
                continue;
            }
            let action = item
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let args = item
                .get("args")
                .and_then(Value::as_str)
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({}));
            if let Some(envelope) = handle(rt, id, action, &args, width, height) {
                resolve(rt, id, &envelope);
            }
        }
    }
}

fn resolve(rt: &SofuuRuntime, id: &str, envelope: &Value) {
    let id_json = Value::String(id.to_string()).to_string();
    let envelope_text = serde_json::to_string(envelope).unwrap_or_else(|_| "{}".to_string());
    let envelope_json = Value::String(envelope_text).to_string();
    let script = format!(
        "(function(){{var g=globalThis;if(g.__sofuu_host_resolve)\
         g.__sofuu_host_resolve({id_json},{envelope_json});}})()"
    );
    let _ = rt.eval_string(&script, "<desktop-host-resolve>");
}

fn host_name() -> &'static str {
    std::env::consts::OS
}

fn ok(action: &str) -> Value {
    json!({ "ok": true, "action": action, "host": host_name() })
}

fn error(action: &str, code: &str, message: &str) -> Value {
    json!({
        "ok": false,
        "action": action,
        "host": host_name(),
        "code": code,
        "message": message,
    })
}

fn handle(
    rt: &SofuuRuntime,
    id: &str,
    action: &str,
    args: &Value,
    width: f32,
    height: f32,
) -> Option<Value> {
    if action.trim().eq_ignore_ascii_case("chat.send") {
        return chat_send(rt, id, action, args);
    }
    Some(handle_sync(rt, action, args, width, height))
}

fn handle_sync(rt: &SofuuRuntime, action: &str, args: &Value, width: f32, height: f32) -> Value {
    match action.trim().to_ascii_lowercase().as_str() {
        "clipboard.read" | "clipboard.get" | "device.readclipboard" => match read_clipboard() {
            Ok(text) => {
                let mut out = ok(action);
                out["text"] = Value::String(text);
                out
            }
            Err(message) => error(action, "E_CLIPBOARD", &message),
        },
        "clipboard.write" | "clipboard.set" | "device.copyclipboard" => {
            let text = args.get("text").and_then(Value::as_str).unwrap_or("");
            match write_clipboard(text) {
                Ok(()) => {
                    let mut out = ok(action);
                    out["bytes"] = json!(text.len());
                    out
                }
                Err(message) => error(action, "E_CLIPBOARD", &message),
            }
        }
        "file.save" => save_file(action, args),
        "file.pick" => file_pick(action, args),
        "notify" => notify(action, args),
        "models.listlocal" => models_list_local(action),
        "models.selectprofile" => models_select_profile(action, args),
        "memory.status" => memory_status(action),
        "chat.state" => chat_eval(rt, action, "sofuu.chat.state()"),
        "chat.cancel" => chat_eval(rt, action, "sofuu.chat.cancel()"),
        "chat.pendingapprovals" => chat_eval(rt, action, "sofuu.chat.pendingApprovals()"),
        "chat.sessions" | "chat.listsessions" => chat_eval(rt, action, "sofuu.chat.sessions()"),
        "chat.approve" | "chat.resolveapproval" => chat_approve(rt, action, args),
        "chat.loadsession" | "chat.resume" => chat_load_session(rt, action, args),
        "chat.newsession" => chat_eval(rt, action, "sofuu.chat.newSession()"),
        "mic.start" | "device.startvoice" => microphone_unsupported(action),
        "mic.stop" | "device.stopvoice" => microphone_unsupported(action),
        "host.status" => host_status(action),
        "host.pair" => host_pair(action, args),
        "host.reconnect" => host_reconnect(action),
        "host.disconnect" => host_disconnect(action),
        "settings.get" => settings_get(action),
        "settings.set" => settings_set(action, args),
        "device.info" => device_info(action, width, height),
        "http.request" => http(rt, action, args, false),
        "lan.request" => http(rt, action, args, true),
        other => error(
            action,
            "E_HOST_UNKNOWN",
            &format!("unknown host action: {other}"),
        ),
    }
}

// ── clipboard ───────────────────────────────────────────────────────

#[cfg(target_os = "macos")]
fn read_clipboard() -> Result<String, String> {
    let out = Command::new("pbpaste")
        .output()
        .map_err(|e| format!("pbpaste: {e}"))?;
    if !out.status.success() {
        return Err("pbpaste failed".to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(target_os = "macos")]
fn write_clipboard(text: &str) -> Result<(), String> {
    run_with_stdin("pbcopy", &[], text).map(|_| ())
}

#[cfg(target_os = "windows")]
fn read_clipboard() -> Result<String, String> {
    let out = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-Clipboard -Raw",
        ])
        .output()
        .map_err(|e| format!("powershell: {e}"))?;
    if !out.status.success() {
        return Err("Get-Clipboard failed".to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .trim_end_matches("\r\n")
        .to_string())
}

#[cfg(target_os = "windows")]
fn write_clipboard(text: &str) -> Result<(), String> {
    run_with_stdin(
        "powershell.exe",
        &[
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$t=[Console]::In.ReadToEnd(); Set-Clipboard -Value $t",
        ],
        text,
    )
    .map(|_| ())
}

#[cfg(all(unix, not(target_os = "macos")))]
fn read_clipboard() -> Result<String, String> {
    if let Ok(text) = command_output("wl-paste", &["--no-newline"]) {
        return Ok(text);
    }
    command_output("xclip", &["-selection", "clipboard", "-o"])
        .map_err(|e| format!("no Wayland/X11 clipboard: {e}"))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn write_clipboard(text: &str) -> Result<(), String> {
    if run_with_stdin("wl-copy", &[], text).is_ok() {
        return Ok(());
    }
    run_with_stdin("xclip", &["-selection", "clipboard", "-i"], text).map(|_| ())
}

#[cfg(not(any(target_os = "macos", target_os = "windows", unix)))]
fn read_clipboard() -> Result<String, String> {
    Err("clipboard is not implemented for this target".to_string())
}

#[cfg(not(any(target_os = "macos", target_os = "windows", unix)))]
fn write_clipboard(_text: &str) -> Result<(), String> {
    Err("clipboard is not implemented for this target".to_string())
}

fn run_with_stdin(program: &str, args: &[&str], text: &str) -> Result<String, String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{program}: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(text.as_bytes())
            .map_err(|e| format!("{program} stdin: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("{program}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("{program} failed: {}", stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn command_output(program: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(program)
        .args(args)
        .output()
        .map_err(|e| format!("{program}: {e}"))?;
    if !out.status.success() {
        return Err(format!("{program} failed"));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ── file.save ───────────────────────────────────────────────────────

fn save_file(action: &str, args: &Value) -> Value {
    let raw_name = args
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("sofuu.txt");
    let name = Path::new(raw_name)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("sofuu.txt");
    let text = args.get("text").and_then(Value::as_str).unwrap_or("");
    let explicit = args
        .get("path")
        .and_then(Value::as_str)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from);

    let target = match explicit {
        Some(path) if path.is_absolute() => Some(path),
        Some(path) => Some(downloads_dir().join(path)),
        None => match choose_save_path(name) {
            Ok(path) => path,
            Err(message) => return error(action, "E_FILE_WRITE", &message),
        },
    };
    let Some(target) = target else {
        let mut out = ok(action);
        out["cancelled"] = json!(true);
        out["name"] = json!(name);
        return out;
    };
    if let Some(parent) = target.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            return error(
                action,
                "E_FILE_WRITE",
                &format!("{}: {e}", parent.display()),
            );
        }
    }
    if let Err(e) = std::fs::write(&target, text.as_bytes()) {
        return error(
            action,
            "E_FILE_WRITE",
            &format!("{}: {e}", target.display()),
        );
    }
    let mut out = ok(action);
    out["path"] = json!(target.display().to_string());
    out["name"] = json!(target.file_name().and_then(|s| s.to_str()).unwrap_or(name));
    out["cancelled"] = json!(false);
    out
}

fn downloads_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join("Downloads");
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        return PathBuf::from(profile).join("Downloads");
    }
    std::env::temp_dir()
}

#[cfg(target_os = "macos")]
fn choose_save_path(name: &str) -> Result<Option<PathBuf>, String> {
    let escaped = name.replace('\\', "\\\\").replace('"', "\\\"");
    let script = format!(
        "POSIX path of (choose file name with prompt \"Save file\" default name \"{escaped}\")"
    );
    let out = Command::new("osascript")
        .args(["-e", &script])
        .output()
        .map_err(|e| format!("osascript: {e}"))?;
    if !out.status.success() {
        // The only expected failure is the user cancelling (-128).
        return Ok(None);
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Ok(if path.is_empty() {
        None
    } else {
        Some(PathBuf::from(path))
    })
}

#[cfg(target_os = "windows")]
fn choose_save_path(name: &str) -> Result<Option<PathBuf>, String> {
    let escaped = name.replace('\'', "''");
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; \
         $d=New-Object System.Windows.Forms.SaveFileDialog; \
         $d.FileName='{escaped}'; \
         if($d.ShowDialog() -eq 'OK'){{[Console]::Out.Write($d.FileName)}}"
    );
    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-STA", "-Command", &script])
        .output()
        .map_err(|e| format!("powershell: {e}"))?;
    if !out.status.success() {
        return Ok(None);
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Ok(if path.is_empty() {
        None
    } else {
        Some(PathBuf::from(path))
    })
}

#[cfg(all(unix, not(target_os = "macos")))]
fn choose_save_path(name: &str) -> Result<Option<PathBuf>, String> {
    let default = downloads_dir().join(name);
    let default_text = default.display().to_string();
    if let Ok(out) = Command::new("zenity")
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            &format!("--filename={default_text}"),
        ])
        .output()
    {
        if !out.status.success() {
            return Ok(None);
        }
        let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
        return Ok(if path.is_empty() {
            None
        } else {
            Some(PathBuf::from(path))
        });
    }
    if let Ok(out) = Command::new("kdialog")
        .args(["--getsavefilename", &default_text])
        .output()
    {
        if !out.status.success() {
            return Ok(None);
        }
        let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
        return Ok(if path.is_empty() {
            None
        } else {
            Some(PathBuf::from(path))
        });
    }
    // Headless Linux has no dialog service; saving into Downloads is the
    // honest fallback (the envelope always reports the real path).
    Ok(Some(default))
}

#[cfg(not(any(target_os = "macos", target_os = "windows", unix)))]
fn choose_save_path(name: &str) -> Result<Option<PathBuf>, String> {
    Ok(Some(downloads_dir().join(name)))
}

// ── settings ───────────────────────────────────────────────────────

fn settings_path() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var("HOME").ok()?;
        Some(PathBuf::from(home).join("Library/Application Support/Sofuu/desktop-settings.json"))
    }
    #[cfg(target_os = "windows")]
    {
        let appdata = std::env::var("APPDATA").ok()?;
        Some(PathBuf::from(appdata).join("Sofuu/desktop-settings.json"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(config) = std::env::var("XDG_CONFIG_HOME") {
            if !config.is_empty() {
                return Some(PathBuf::from(config).join("sofuu/desktop-settings.json"));
            }
        }
        let home = std::env::var("HOME").ok()?;
        Some(PathBuf::from(home).join(".config/sofuu/desktop-settings.json"))
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        None
    }
}

fn load_settings() -> Map<String, Value> {
    settings_path()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default()
}

fn is_secret_key(key: &str) -> bool {
    let lowered = key.to_ascii_lowercase();
    [
        "secret",
        "token",
        "password",
        "passwd",
        "api_key",
        "apikey",
        "private_key",
        "credential",
    ]
    .iter()
    .any(|needle| lowered.contains(needle))
}

fn settings_get(action: &str) -> Value {
    let mut out = ok(action);
    out["settings"] = Value::Object(load_settings());
    out
}

fn settings_set(action: &str, args: &Value) -> Value {
    let mut incoming = Map::new();
    if let Some(values) = args.get("settings").and_then(Value::as_object) {
        for (key, value) in values {
            incoming.insert(key.clone(), value.clone());
        }
    }
    if let Some(key) = args
        .get("key")
        .and_then(Value::as_str)
        .filter(|k| !k.is_empty())
    {
        incoming.insert(
            key.to_string(),
            args.get("value")
                .cloned()
                .unwrap_or(Value::String(String::new())),
        );
    }
    if let Some(secret) = incoming.keys().find(|key| is_secret_key(key)) {
        return error(
            action,
            "E_SETTINGS_SECRET",
            &format!("{secret} is a secret; use the Keychain/credential store"),
        );
    }
    let mut merged = load_settings();
    for (key, value) in &incoming {
        merged.insert(key.clone(), value.clone());
    }
    let Some(path) = settings_path() else {
        return error(action, "E_SETTINGS", "no settings directory on this host");
    };
    if let Some(parent) = path.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            return error(action, "E_SETTINGS", &format!("{}: {e}", parent.display()));
        }
    }
    let text = serde_json::to_string_pretty(&Value::Object(merged)).unwrap_or_else(|_| "{}".into());
    if let Err(e) = std::fs::write(&path, text) {
        return error(action, "E_SETTINGS", &format!("{}: {e}", path.display()));
    }
    let mut out = ok(action);
    out["count"] = json!(incoming.len());
    out
}

// ── device.info ────────────────────────────────────────────────────

fn device_info(action: &str, width: f32, height: f32) -> Value {
    let mut out = ok(action);
    out["model"] = json!(hostname());
    out["os"] = json!(std::env::consts::OS);
    out["osVersion"] = json!(os_version());
    out["arch"] = json!(std::env::consts::ARCH);
    out["scale"] = json!(1.0);
    out["width"] = json!(width);
    out["height"] = json!(height);
    out
}

fn hostname() -> String {
    for key in ["HOSTNAME", "COMPUTERNAME"] {
        if let Ok(value) = std::env::var(key) {
            if !value.is_empty() {
                return value;
            }
        }
    }
    command_output("uname", &["-n"])
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "desktop".to_string())
}

fn os_version() -> String {
    #[cfg(target_os = "macos")]
    {
        command_output("sw_vers", &["-productVersion"])
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|text| {
                text.lines()
                    .find(|line| line.starts_with("PRETTY_NAME="))
                    .map(|line| {
                        line.trim_start_matches("PRETTY_NAME=")
                            .trim_matches('"')
                            .to_string()
                    })
            })
            .or_else(|| {
                command_output("uname", &["-r"])
                    .ok()
                    .map(|s| s.trim().to_string())
            })
            .unwrap_or_default()
    }
    #[cfg(target_os = "windows")]
    {
        command_output("cmd", &["/C", "ver"])
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        String::new()
    }
}

// ── http.request / lan.request ─────────────────────────────────────

fn http(rt: &SofuuRuntime, action: &str, args: &Value, lan_only: bool) -> Value {
    let Some(raw) = args.get("url").and_then(Value::as_str) else {
        return error(action, "E_INVALID_ARG", "http.request needs an http(s) url");
    };
    let Some((scheme, rest)) = raw.split_once("://") else {
        return error(action, "E_INVALID_ARG", "only http(s) URLs are allowed");
    };
    let scheme = scheme.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return error(action, "E_INVALID_ARG", "only http(s) URLs are allowed");
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.contains('@') {
        return error(action, "E_CAP_DENIED", "userinfo in URLs is not allowed");
    }
    let host = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .map(|h| h.trim_start_matches('['))
            .unwrap_or_default()
    } else {
        authority.split(':').next().unwrap_or_default()
    };
    if host.is_empty() {
        return error(action, "E_INVALID_ARG", "URL has no host");
    }
    if lan_only && !is_private_lan_host(host) {
        return error(
            action,
            "E_CAP_DENIED",
            "lan.request only reaches private/LAN addresses",
        );
    }
    let request = json!({ "op": "net.fetch", "host": host, "url": raw });
    let policy_script = format!(
        "(function(){{try{{var r=sofuu.policy.evaluate({request});\
         if(typeof r==='string')r=JSON.parse(r);\
         if(r&&String(r.decision)==='deny'){{return JSON.stringify({{deny:true,reason:String(r.reason||'denied by policy')}});}}\
         return JSON.stringify({{deny:false}});}}catch(e){{\
         return JSON.stringify({{deny:true,reason:String((e&&e.message)||e)}});}}}})()"
    );
    let decision_text = rt
        .eval_string_value(&policy_script)
        .unwrap_or_else(|| "{\"deny\":true,\"reason\":\"policy evaluation failed\"}".to_string());
    let decision: Value = serde_json::from_str(&decision_text)
        .unwrap_or_else(|_| json!({ "deny": true, "reason": "policy evaluation failed" }));
    if decision.get("deny").and_then(Value::as_bool) == Some(true) {
        let reason = decision
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("denied by policy");
        return error(action, "E_POLICY_DENIED", reason);
    }
    match curl(raw, args) {
        Ok(mut envelope) => {
            envelope["action"] = json!(action);
            envelope["host"] = json!(host_name());
            envelope
        }
        Err(message) => error(action, "E_NETWORK", &message),
    }
}

fn is_private_lan_host(host: &str) -> bool {
    let lowered = host.to_ascii_lowercase();
    if lowered == "localhost" || lowered.ends_with(".local") {
        return true;
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return is_private_ip(ip);
    }
    (host, 80u16)
        .to_socket_addrs()
        .map(|addrs| {
            let mut any = false;
            for addr in addrs {
                any = true;
                if !is_private_ip(addr.ip()) {
                    return false;
                }
            }
            any
        })
        .unwrap_or(false)
}

fn is_private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback() || v4.is_private() || v4.is_link_local() || v4.is_unspecified()
        }
        IpAddr::V6(v6) => {
            if v6.is_loopback() || v6.is_unspecified() {
                return true;
            }
            let segments = v6.segments();
            (segments[0] & 0xfe00) == 0xfc00 || (segments[0] & 0xffc0) == 0xfe80
        }
    }
}

fn curl(url: &str, args: &Value) -> Result<Value, String> {
    let method = args
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("GET")
        .to_ascii_uppercase();
    let timeout_ms = args
        .get("timeoutMs")
        .and_then(Value::as_i64)
        .unwrap_or(10_000)
        .clamp(1_000, 120_000);
    let mut command = Command::new("curl");
    command
        .arg("-sS")
        .arg("--max-time")
        .arg((timeout_ms / 1000).to_string())
        .arg("-X")
        .arg(&method);
    if let Some(headers) = args.get("headers").and_then(Value::as_object) {
        for (key, value) in headers {
            if let Some(text) = value.as_str() {
                command.arg("-H").arg(format!("{key}: {text}"));
            }
        }
    }
    let body = if let Some(json_body) = args.get("json") {
        Some(serde_json::to_string(json_body).unwrap_or_else(|_| "null".to_string()))
    } else {
        args.get("body").and_then(Value::as_str).map(str::to_string)
    };
    if let Some(body) = body {
        command.arg("--data-binary").arg("@-").stdin(Stdio::piped());
        // Keep the body for the spawn below.
        let mut child = command
            .arg("-w")
            .arg("\n__SOFUU_META__%{http_code}\t%{content_type}")
            .arg("--")
            .arg(url)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("curl: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(body.as_bytes())
                .map_err(|e| format!("curl stdin: {e}"))?;
        }
        let out = child.wait_with_output().map_err(|e| format!("curl: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "curl failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        parse_curl(&String::from_utf8_lossy(&out.stdout), url)
    } else {
        let out = command
            .arg("-w")
            .arg("\n__SOFUU_META__%{http_code}\t%{content_type}")
            .arg("--")
            .arg(url)
            .output()
            .map_err(|e| format!("curl: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "curl failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        parse_curl(&String::from_utf8_lossy(&out.stdout), url)
    }
}

fn parse_curl(stdout: &str, url: &str) -> Result<Value, String> {
    let Some((body, meta)) = stdout.rsplit_once("\n__SOFUU_META__") else {
        return Err("curl returned no status".to_string());
    };
    let mut parts = meta.splitn(2, '\t');
    let status = parts
        .next()
        .and_then(|text| text.trim().parse::<u16>().ok())
        .unwrap_or(0);
    let content_type = parts.next().unwrap_or("").trim();
    let body = body.get(..MAX_BODY).unwrap_or(body);
    let ok_status = (200..300).contains(&status);
    let mut envelope = json!({
        "ok": ok_status,
        "status": status,
        "url": url,
        "body": body,
        "headers": { "content-type": content_type },
    });
    if !ok_status {
        envelope["code"] = json!(format!("E_HTTP_{status}"));
    }
    Ok(envelope)
}


// ── file.pick ───────────────────────────────────────────────────────

fn file_pick(action: &str, args: &Value) -> Value {
    match pick_file(args) {
        Ok(Some(path)) => {
            let mut out = ok(action);
            out["path"] = json!(path.display().to_string());
            out["name"] = json!(path.file_name().and_then(|s| s.to_str()).unwrap_or_default());
            out["cancelled"] = json!(false);
            out
        }
        Ok(None) => {
            let mut out = ok(action);
            out["cancelled"] = json!(true);
            out
        }
        Err(message) => error(action, "E_HOST_UNAVAILABLE", &message),
    }
}

#[cfg(target_os = "macos")]
fn pick_file(_args: &Value) -> Result<Option<PathBuf>, String> {
    let out = Command::new("osascript")
        .args(["-e", "POSIX path of (choose file with prompt \"Choose a file\")"])
        .output()
        .map_err(|e| format!("osascript: {e}"))?;
    if !out.status.success() {
        return Ok(None);
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Ok(if path.is_empty() {
        None
    } else {
        Some(PathBuf::from(path))
    })
}

#[cfg(target_os = "windows")]
fn pick_file(_args: &Value) -> Result<Option<PathBuf>, String> {
    let script = "Add-Type -AssemblyName System.Windows.Forms; $d=New-Object System.Windows.Forms.OpenFileDialog; if($d.ShowDialog() -eq 'OK'){[Console]::Out.Write($d.FileName)}";
    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-STA", "-Command", script])
        .output()
        .map_err(|e| format!("powershell: {e}"))?;
    if !out.status.success() {
        return Ok(None);
    }
    let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
    Ok(if path.is_empty() {
        None
    } else {
        Some(PathBuf::from(path))
    })
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_file(_args: &Value) -> Result<Option<PathBuf>, String> {
    if let Ok(out) = Command::new("zenity").arg("--file-selection").output() {
        if !out.status.success() {
            return Ok(None);
        }
        let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
        return Ok(if path.is_empty() { None } else { Some(PathBuf::from(path)) });
    }
    match Command::new("kdialog").args(["--getopenfilename", "."]).output() {
        Ok(out) => {
            if !out.status.success() {
                return Ok(None);
            }
            let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
            Ok(if path.is_empty() { None } else { Some(PathBuf::from(path)) })
        }
        Err(_) => Err("zenity or kdialog is not installed".to_string()),
    }
}

#[cfg(not(any(unix, target_os = "windows")))]
fn pick_file(_args: &Value) -> Result<Option<PathBuf>, String> {
    Err("file picker is not implemented for this target".to_string())
}

// ── notify ──────────────────────────────────────────────────────────

fn notify(action: &str, args: &Value) -> Value {
    let title = args.get("title").and_then(Value::as_str).unwrap_or("Sofuu");
    let body = args.get("body").and_then(Value::as_str).unwrap_or("");
    match send_notification(title, body) {
        Ok(()) => {
            let mut out = ok(action);
            out["delivered"] = json!(true);
            out
        }
        Err(message) => error(action, "E_HOST_UNAVAILABLE", &message),
    }
}

#[cfg(target_os = "macos")]
fn apple_script_string(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('\"', "\\\""))
}

#[cfg(target_os = "macos")]
fn send_notification(title: &str, body: &str) -> Result<(), String> {
    let script = format!(
        "display notification {} with title {}",
        apple_script_string(body),
        apple_script_string(title)
    );
    command_output("osascript", &["-e", &script]).map(|_| ())
}

#[cfg(all(unix, not(target_os = "macos")))]
fn send_notification(title: &str, body: &str) -> Result<(), String> {
    command_output("notify-send", &["--", title, body]).map(|_| ())
}

#[cfg(target_os = "windows")]
fn send_notification(title: &str, body: &str) -> Result<(), String> {
    let t = title.replace('\'', "''");
    let b = body.replace('\'', "''");
    let script = format!(
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null; \
         $template=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); \
         $nodes=$template.GetElementsByTagName('text'); \
         $nodes.Item(0).AppendChild($template.CreateTextNode('{t}')) | Out-Null; \
         $nodes.Item(1).AppendChild($template.CreateTextNode('{b}')) | Out-Null; \
         $toast=[Windows.UI.Notifications.ToastNotification]::new($template); \
         [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Sofuu').Show($toast)"
    );
    command_output("powershell.exe", &["-NoProfile", "-Command", &script]).map(|_| ())
}

#[cfg(not(any(unix, target_os = "windows")))]
fn send_notification(_title: &str, _body: &str) -> Result<(), String> {
    Err("notifications are not implemented for this target".to_string())
}

// ── memory.status ──────────────────────────────────────────────────

fn memory_status(action: &str) -> Value {
    match memory_bytes() {
        Some((avail, total)) => {
            let low = total > 0 && avail.saturating_mul(10) < total;
            let mut out = ok(action);
            out["lowMemory"] = json!(low);
            out["availMem"] = json!(avail);
            out["totalMem"] = json!(total);
            out["threshold"] = json!(total / 10);
            out
        }
        None => error(action, "E_HOST_UNAVAILABLE", "memory statistics unavailable"),
    }
}

#[cfg(target_os = "macos")]
fn memory_bytes() -> Option<(u64, u64)> {
    let total = command_output("sysctl", &["-n", "hw.memsize"])
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()?;
    let page = command_output("sysctl", &["-n", "hw.pagesize"])
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(16384);
    let vm = command_output("vm_stat", &[]).ok()?;
    let mut pages = 0u64;
    for line in vm.lines() {
        let Some((name, rest)) = line.split_once(':') else { continue };
        if matches!(name.trim(), "Pages free" | "Pages inactive" | "Pages speculative" | "Pages purgeable") {
            if let Ok(count) = rest.trim().trim_end_matches('.').parse::<u64>() {
                pages = pages.saturating_add(count);
            }
        }
    }
    Some((pages.saturating_mul(page), total))
}

#[cfg(target_os = "linux")]
fn memory_bytes() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next()?.parse().ok()?;
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next()?.parse().ok()?;
        }
    }
    if total_kb == 0 {
        return None;
    }
    Some((avail_kb.saturating_mul(1024), total_kb.saturating_mul(1024)))
}

#[cfg(target_os = "windows")]
fn memory_bytes() -> Option<(u64, u64)> {
    let script = "$o=Get-CimInstance Win32_OperatingSystem; Write-Output ($o.TotalVisibleMemorySize.ToString()+' '+$o.FreePhysicalMemory.ToString())";
    let out = command_output("powershell.exe", &["-NoProfile", "-Command", script]).ok()?;
    let mut parts = out.split_whitespace();
    let total_kb = parts.next()?.parse::<u64>().ok()?;
    let free_kb = parts.next()?.parse::<u64>().ok()?;
    Some((free_kb.saturating_mul(1024), total_kb.saturating_mul(1024)))
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
fn memory_bytes() -> Option<(u64, u64)> {
    None
}

// ── models.listlocal ───────────────────────────────────────────────

fn model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(dir) = std::env::var("SOFUU_MODELS_DIR") {
        if !dir.is_empty() {
            dirs.push(PathBuf::from(dir));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let home = PathBuf::from(home);
        dirs.push(home.join(".sofuu/models"));
        dirs.push(home.join(".local/share/sofuu/models"));
        dirs.push(home.join("Library/Application Support/Sofuu/models"));
        dirs.push(home.join("Downloads"));
    }
    if let Ok(appdata) = std::env::var("APPDATA") {
        dirs.push(PathBuf::from(appdata).join("Sofuu/models"));
    }
    dirs
}

fn is_model_file(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str(),
        "gguf" | "safetensors" | "bin"
    )
}

fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

fn models_list_local(action: &str) -> Value {
    let mut items: Vec<Value> = Vec::new();
    let mut dirs: Vec<String> = Vec::new();
    for dir in model_dirs() {
        if items.len() >= 40 || !dir.is_dir() {
            continue;
        }
        dirs.push(dir.display().to_string());
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            if items.len() >= 40 {
                break;
            }
            let path = entry.path();
            if !path.is_file() || !is_model_file(&path) {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            items.push(json!({
                "name": path.file_name().and_then(|s| s.to_str()).unwrap_or(""),
                "path": path.display().to_string(),
                "size": size,
                "sizeText": human_size(size),
                "ctx": "—",
            }));
        }
    }
    let mut out = ok(action);
    out["items"] = Value::Array(items);
    out["dirs"] = json!(dirs);
    out
}

/// Persist the profile picked in `v2_ui/screens/models.js` and echo it in the
/// documented answer shape. The settings file is the durable home for the
/// choice (the screen reads `settings.get` → `models.profile` on return).
fn models_select_profile(action: &str, args: &Value) -> Value {
    let Some(path) = settings_path() else {
        return error(action, "E_SETTINGS", "no settings directory on this host");
    };
    let out = models_select_profile_at(action, args, &path);
    if out.get("ok").and_then(Value::as_bool) != Some(true) {
        return out;
    }
    let Some(config) = sofuu_config_path() else {
        return error(action, "E_SETTINGS", "no ~/.sofuu config directory on this host");
    };
    let profile = out.get("profile").and_then(Value::as_str).unwrap_or("");
    let model = out.get("model").and_then(Value::as_str);
    if let Err(e) = persist_models_profile_config_at(profile, model, &config) {
        return error(action, "E_SETTINGS", &e);
    }
    out
}

/// The shared CLI/desktop config file: ~/.sofuu/config.json.
fn sofuu_config_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))?;
    Some(PathBuf::from(home).join(".sofuu").join("config.json"))
}

/// Persist the selected profile/model into ~/.sofuu/config.json (M7.2) in
/// addition to the desktop UI settings file. Preserves unrelated keys and
/// writes atomically via a temp file in the same directory.
fn persist_models_profile_config_at(
    profile: &str,
    model: Option<&str>,
    path: &Path,
) -> Result<(), String> {
    let mut doc = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    let mut models = doc
        .get("models")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    models.insert("profile".to_string(), json!(profile));
    if let Some(m) = model {
        models.insert("model".to_string(), json!(m));
    }
    doc.insert("models".to_string(), Value::Object(models));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(&Value::Object(doc))
        .map_err(|e| format!("cannot serialize {}: {e}", path.display()))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

fn models_select_profile_at(action: &str, args: &Value, path: &Path) -> Value {
    let profile = ["profile", "profileId", "id", "name"]
        .iter()
        .filter_map(|key| args.get(*key).and_then(Value::as_str))
        .map(str::trim)
        .find(|value| !value.is_empty());
    let model = args
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let Some(profile) = profile else {
        return error(
            action,
            "E_INVALID_ARG",
            "models.selectprofile needs a profile id",
        );
    };
    let mut settings = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default();
    settings.insert("models.profile".to_string(), json!(profile));
    if let Some(model) = model {
        settings.insert("models.model".to_string(), json!(model));
    }
    if let Some(parent) = path.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            return error(action, "E_SETTINGS", &format!("{}: {e}", parent.display()));
        }
    }
    let text =
        serde_json::to_string_pretty(&Value::Object(settings)).unwrap_or_else(|_| "{}".to_string());
    if let Err(e) = std::fs::write(path, text) {
        return error(action, "E_SETTINGS", &format!("{}: {e}", path.display()));
    }
    let mut out = ok(action);
    out["profile"] = json!(profile);
    out["activeProfile"] = json!(profile);
    if let Some(model) = model {
        out["model"] = json!(model);
    }
    out
}


// ── chat.* (live sofuu.chat on the runtime's thread 1) ─────────────

/// Make sure `sofuu.chat` has a project attached before a chat.* action uses
/// it. A fresh runtime answers `chat.state` with `project:null` and
/// `chat.sessions()` with `[]` until `chat.init` runs — and `submit`'s own
/// lazy init would pick the embedded/auto defaults instead of this host's
/// prompt-approval contract. Initialised once per runtime; later actions and
/// an engine that was already initialised elsewhere are left alone.
const CHAT_ENSURE_JS: &str = "(function(){try{\
var g=globalThis;if(!g.sofuu||!g.sofuu.chat)return JSON.stringify({__err:'sofuu.chat is not loaded'});\
var c=g.sofuu.chat;\
var st=null;try{st=c.state?c.state():null;}catch(e){}\
if(g.__sofuu_host_chat_ready===true||(st&&st.project)){g.__sofuu_host_chat_ready=true;return JSON.stringify({ok:true,ready:true});}\
if(typeof c.init!=='function')return JSON.stringify({__err:'sofuu.chat.init is not available'});\
var r=c.init({host:'desktop',permissions:'prompt',toolTimeoutMs:3600000,pastTurns:40});\
if(r&&r.ok===false)return JSON.stringify({__err:String(r.error||r.message||'chat.init failed')});\
g.__sofuu_host_chat_ready=true;\
return JSON.stringify({ok:true,ready:true,initialized:true,project:(r&&r.project)||null,sessionId:(r&&r.sessionId)||null});\
}catch(e){return JSON.stringify({__err:String((e&&e.message)||e)});}})()";

fn ensure_chat_initialized(rt: &SofuuRuntime, action: &str) -> Option<Value> {
    let raw = rt.eval_string_value(CHAT_ENSURE_JS).unwrap_or_default();
    let value: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
    if let Some(err) = value.get("__err").and_then(Value::as_str) {
        return Some(error(action, "E_CHAT", err));
    }
    if value.get("ok").and_then(Value::as_bool) != Some(true) {
        return Some(error(action, "E_CHAT", "sofuu.chat could not be initialized"));
    }
    None
}

fn chat_eval(rt: &SofuuRuntime, action: &str, expr: &str) -> Value {
    if let Some(failure) = ensure_chat_initialized(rt, action) {
        return failure;
    }
    let script = format!(
        "(function(){{try{{var g=globalThis;if(!g.sofuu||!g.sofuu.chat)return JSON.stringify({{__err:'sofuu.chat is not loaded'}});return JSON.stringify({expr});}}catch(e){{return JSON.stringify({{__err:String((e&&e.message)||e)}});}}}})()"
    );
    let raw = rt.eval_string_value(&script).unwrap_or_default();
    let value: Value = serde_json::from_str(&raw).unwrap_or(Value::Null);
    if let Some(err) = value.get("__err").and_then(Value::as_str) {
        return error(action, "E_CHAT", err);
    }
    let mut out = ok(action);
    match value {
        Value::Object(map) => {
            for (key, val) in map {
                if key != "ok" {
                    out[key] = val;
                }
            }
        }
        Value::Null => return error(action, "E_CHAT", "sofuu.chat returned no result"),
        other => out["value"] = other,
    }
    out
}

fn chat_approve(rt: &SofuuRuntime, action: &str, args: &Value) -> Value {
    let id = args.get("id").and_then(Value::as_str).unwrap_or("");
    if id.is_empty() {
        return error(action, "E_INVALID_ARG", "chat.approve needs an approval id");
    }
    let allow = args
        .get("allow")
        .and_then(Value::as_bool)
        .or_else(|| args.get("approved").and_then(Value::as_bool))
        .unwrap_or(false);
    let always = args.get("always").and_then(Value::as_bool).unwrap_or(false);
    let id_json = serde_json::to_string(id).unwrap_or_else(|_| "\"\"".to_string());
    chat_eval(
        rt,
        action,
        &format!("sofuu.chat.resolveApproval({id_json}, {allow}, {always})"),
    )
}

fn chat_send(rt: &SofuuRuntime, id: &str, action: &str, args: &Value) -> Option<Value> {
    let text = args
        .get("text")
        .or_else(|| args.get("prompt"))
        .or_else(|| args.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if text.trim().is_empty() {
        return Some(error(action, "E_INVALID_ARG", "chat.send needs text"));
    }
    if let Some(failure) = ensure_chat_initialized(rt, action) {
        return Some(failure);
    }
    let ready = rt.eval_string_value(
        "(function(){return String(!!(globalThis.sofuu&&globalThis.sofuu.chat&&globalThis.sofuu.chat.submit))})()",
    );
    if ready.as_deref() != Some("true") {
        return Some(error(action, "E_CHAT", "sofuu.chat is not loaded"));
    }
    let id_json = serde_json::to_string(id).unwrap_or_else(|_| "\"\"".to_string());
    let text_json = serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_string());
    let action_json = serde_json::to_string(action).unwrap_or_else(|_| "\"\"".to_string());
    let host_json = serde_json::to_string(host_name()).unwrap_or_else(|_| "\"\"".to_string());
    let no_tools = args.get("noTools").and_then(Value::as_bool).unwrap_or(false);
    let script = format!(
        "(function(){{var g=globalThis,id={id_json};var done=function(env){{if(g.__sofuu_host_resolve)try{{g.__sofuu_host_resolve(id,JSON.stringify(env));}}catch(e){{}}}};try{{g.sofuu.chat.submit({text_json},{{noTools:{no_tools},onEvent:function(ev){{if(g.__sofuu_host_event)try{{g.__sofuu_host_event('chat.event',JSON.stringify(ev||{{}}));}}catch(e){{}}}}}}).then(function(r){{r=r||{{}};done({{ok:true,action:{action_json},host:{host_json},answer:String(r.answer||''),usage:r.usage||null,stopped:!!r.stopped}});}},function(e){{done({{ok:false,action:{action_json},host:{host_json},code:'E_CHAT',message:String((e&&e.message)||e)}});}});}}catch(e){{done({{ok:false,action:{action_json},host:{host_json},code:'E_CHAT',message:String((e&&e.message)||e)}});}}}})()"
    );
    match rt.eval_string(&script, "<desktop-chat-send>") {
        0 => None,
        _ => Some(error(action, "E_CHAT", "chat.send could not start")),
    }
}

fn chat_load_session(rt: &SofuuRuntime, action: &str, args: &Value) -> Value {
    let sid = ["id", "sessionId", "session"]
        .iter()
        .filter_map(|key| args.get(*key).and_then(Value::as_str))
        .map(str::trim)
        .find(|value| !value.is_empty());
    let Some(sid) = sid else {
        return error(
            action,
            "E_INVALID_ARG",
            "chat.loadsession needs a session id",
        );
    };
    let sid_json = serde_json::to_string(sid).unwrap_or_else(|_| "\"\"".to_string());
    chat_eval(rt, action, &format!("sofuu.chat.resume({sid_json})"))
}

/// The shared v2 composer still offers mic controls; this shell has no
/// capture path, and pretending otherwise would strand the recording state.
fn microphone_unsupported(action: &str) -> Value {
    error(
        action,
        "E_HOST_UNSUPPORTED",
        "audio capture is not available on the desktop shell; type the message instead",
    )
}

// ── host.* (pairing against a `sofuu host` server) ─────────────────

fn host_state_path() -> Option<PathBuf> {
    // Harness/test hook: keep paired-host state out of the user's real
    // profile when a caller supplies its own file.
    if let Ok(explicit) = std::env::var("SOFUU_DESKTOP_HOST_STATE") {
        if !explicit.is_empty() {
            return Some(PathBuf::from(explicit));
        }
    }
    settings_path().map(|path| path.with_file_name("desktop-host.json"))
}

fn load_host_state() -> Option<Value> {
    let path = host_state_path()?;
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<Value>(&text)
        .ok()
        .filter(|value| value.is_object())
}

fn save_host_state(state: &Value) -> Result<(), String> {
    let path = host_state_path().ok_or_else(|| "no state directory on this host".to_string())?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let text = serde_json::to_string_pretty(state).unwrap_or_else(|_| "{}".to_string());
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn host_url(address: &str, path: &str) -> String {
    let base = address.trim().trim_end_matches('/');
    let base = if base.contains("://") {
        base.to_string()
    } else {
        format!("http://{base}")
    };
    format!("{base}{path}")
}

fn host_address(args: &Value) -> Option<String> {
    if let Some(address) = args.get("address").and_then(Value::as_str) {
        if !address.trim().is_empty() {
            return Some(address.trim().to_string());
        }
    }
    if let Some(address) = args.get("url").and_then(Value::as_str) {
        if !address.trim().is_empty() {
            return Some(address.trim().to_string());
        }
    }
    args.get("ip")
        .and_then(Value::as_str)
        .filter(|ip| !ip.trim().is_empty())
        .map(|ip| format!("{}:8787", ip.trim()))
}

fn host_request(method: &str, url: &str, token: Option<&str>, body: Option<Value>) -> Value {
    let mut args = json!({
        "method": method,
        "timeoutMs": 8000,
        "headers": {},
    });
    if let Some(token) = token {
        args["headers"]["authorization"] = json!(format!("Bearer {token}"));
    }
    if let Some(body) = body {
        args["json"] = body;
    }
    match curl(url, &args) {
        Ok(envelope) => envelope,
        Err(message) => error("host", "E_NETWORK", &message),
    }
}

fn host_body(envelope: &Value) -> Value {
    envelope
        .get("body")
        .and_then(Value::as_str)
        .and_then(|text| serde_json::from_str::<Value>(text).ok())
        .unwrap_or(Value::Null)
}

fn host_failure(action: &str, envelope: &Value) -> Value {
    let status = envelope.get("status").and_then(Value::as_u64).unwrap_or(0);
    let body = host_body(envelope);
    let message = body
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("host request failed");
    error(action, &format!("E_HOST_{status}"), message)
}

fn host_status(action: &str) -> Value {
    let Some(state) = load_host_state() else {
        let mut out = ok(action);
        out["paired"] = json!(false);
        out["connected"] = json!(false);
        return out;
    };
    let address = state.get("address").and_then(Value::as_str).unwrap_or("");
    let token = state.get("token").and_then(Value::as_str).unwrap_or("");
    let envelope = host_request("GET", &host_url(address, "/v1/host"), Some(token), None);
    let body = host_body(&envelope);
    if envelope.get("ok").and_then(Value::as_bool) == Some(true) && body.is_object() {
        let mut out = ok(action);
        out["paired"] = json!(true);
        out["connected"] = json!(true);
        out["address"] = json!(address);
        out["hostName"] = body.get("name").cloned().unwrap_or(Value::Null);
        out["model"] = body.get("model").cloned().unwrap_or(Value::Null);
        out["streaming"] = body.get("streaming").cloned().unwrap_or(json!(false));
        out["cursor"] = state.get("cursor").cloned().unwrap_or(json!(0));
        out["epoch"] = state.get("epoch").cloned().unwrap_or(json!(""));
        out["replay"] = state.get("replay").cloned().unwrap_or(json!(0));
        return out;
    }
    let mut out = ok(action);
    out["paired"] = json!(true);
    out["connected"] = json!(false);
    out["address"] = json!(address);
    out["code"] = json!(format!(
        "E_HOST_{}",
        envelope.get("status").and_then(Value::as_u64).unwrap_or(0)
    ));
    out["message"] = json!(host_body(&envelope)
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("host unreachable"));
    out
}

fn host_pair(action: &str, args: &Value) -> Value {
    let Some(address) = host_address(args) else {
        return error(action, "E_INVALID_ARG", "host.pair needs an address");
    };
    let pin = args.get("pin").and_then(Value::as_str).unwrap_or("");
    if pin.is_empty() {
        return error(action, "E_INVALID_ARG", "host.pair needs a PIN");
    }
    let name = args
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(hostname);
    let body = json!({ "pin": pin, "name": name, "platform": host_name() });
    let envelope = host_request("POST", &host_url(&address, "/v1/pair"), None, Some(body));
    if envelope.get("ok").and_then(Value::as_bool) != Some(true) {
        return host_failure(action, &envelope);
    }
    let body = host_body(&envelope);
    let Some(token) = body
        .get("token")
        .and_then(Value::as_str)
        .filter(|token| !token.is_empty())
    else {
        return error(action, "E_HOST_PAIR", "pair response carried no token");
    };
    let host_display = body
        .pointer("/host/name")
        .and_then(Value::as_str)
        .unwrap_or("host");
    let device = body.pointer("/device/id").and_then(Value::as_str).unwrap_or("");
    let state = json!({
        "address": address,
        "token": token,
        "hostName": host_display,
        "deviceId": device,
        "cursor": 0,
        "epoch": "",
        "replay": 0,
    });
    if let Err(message) = save_host_state(&state) {
        return error(action, "E_HOST_STATE", &message);
    }
    stop_live_stream();
    let mut out = ok(action);
    out["paired"] = json!(true);
    out["connected"] = json!(true);
    out["address"] = json!(address);
    out["hostName"] = json!(host_display);
    out["deviceId"] = json!(device);
    out["cursor"] = json!(0);
    out["replay"] = json!(0);
    out
}

fn host_reconnect(action: &str) -> Value {
    let Some(mut state) = load_host_state() else {
        return error(action, "E_HOST_NOT_PAIRED", "no paired host");
    };
    let address = state
        .get("address")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let token = state
        .get("token")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let sessions_env = host_request(
        "GET",
        &host_url(&address, "/v1/sessions"),
        Some(&token),
        None,
    );
    if sessions_env.get("ok").and_then(Value::as_bool) != Some(true) {
        return host_failure(action, &sessions_env);
    }
    let sessions_body = host_body(&sessions_env);
    let prior_cursor = state.get("cursor").and_then(Value::as_u64).unwrap_or(0);
    let prior_epoch = state
        .get("epoch")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut cursor = prior_cursor;
    let mut epoch = prior_epoch.clone();
    let mut after_seq = prior_cursor;
    let mut replay = 0u64;
    let mut session_id: Option<String> = None;
    let mut model: Option<String> = None;
    let mut streaming = false;
    if let Some(first) = sessions_body
        .get("sessions")
        .and_then(Value::as_array)
        .and_then(|list| list.first())
    {
        session_id = first.get("id").and_then(Value::as_str).map(str::to_string);
        model = first.get("model").and_then(Value::as_str).map(str::to_string);
        if let Some(sid) = session_id.as_deref() {
            let path = format!("/v1/sessions/{sid}/snapshot");
            let snap_env = host_request("GET", &host_url(&address, &path), Some(&token), None);
            if snap_env.get("ok").and_then(Value::as_bool) != Some(true) {
                return host_failure(action, &snap_env);
            }
            let snap = host_body(&snap_env);
            let latest = snap.get("latestSeq").and_then(Value::as_u64).unwrap_or(0);
            streaming = snap.get("streaming").and_then(Value::as_bool).unwrap_or(false);
            if let Some(snap_epoch) = snap.get("epoch").and_then(Value::as_str) {
                epoch = snap_epoch.to_string();
            }
            let same_epoch = prior_epoch.is_empty() || epoch.is_empty() || prior_epoch == epoch;
            replay = if same_epoch { latest.saturating_sub(prior_cursor) } else { latest };
            if !same_epoch {
                after_seq = 0;
            }
            cursor = latest;
        }
    }
    let Some(sid) = session_id.clone() else {
        return error(action, "E_HOST_NO_SESSION", "the paired host has no sessions yet");
    };
    state["cursor"] = json!(cursor);
    state["epoch"] = json!(epoch);
    state["replay"] = json!(replay);
    if let Some(sid) = session_id.as_deref() {
        state["sessionId"] = json!(sid);
    }
    let _ = save_host_state(&state);
    let mut out = ok(action);
    out["paired"] = json!(true);
    out["connected"] = json!(true);
    out["address"] = json!(address);
    out["cursor"] = json!(cursor);
    out["epoch"] = json!(epoch);
    out["replay"] = json!(replay);
    out["streaming"] = json!(streaming);
    out["sessionId"] = json!(sid);
    if let Some(model) = model {
        out["model"] = json!(model);
    }
    /* The snapshot is caught up through `cursor`; the follow stream then
     * replays anything appended since that seq and stays open for live
     * replay/approvals. Require the first sync frame before answering so
     * "connected" means the stream is actually answering. */
    match start_live_stream(&token, &address, &sid, after_seq, &epoch) {
        Ok(rx) => match rx.recv_timeout(Duration::from_millis(4000)) {
            Ok(frame) if frame.get("kind").and_then(Value::as_str) == Some("sync") => {
                out["transport"] = json!("sse");
                out["live"] = json!(true);
            }
            Ok(frame) => {
                stop_live_stream();
                let msg = frame
                    .get("__sse_error")
                    .and_then(Value::as_str)
                    .unwrap_or("host event stream did not start with a sync frame");
                return error(action, "E_SSE_DROP", msg);
            }
            Err(_) => {
                stop_live_stream();
                return error(
                    action,
                    "E_SSE_DROP",
                    "host event stream did not answer within 4s",
                );
            }
        },
        Err(message) => return error(action, "E_SSE_DROP", &message),
    }
    out
}

fn host_disconnect(action: &str) -> Value {
    stop_live_stream();
    if let Some(path) = host_state_path() {
        let _ = std::fs::remove_file(path);
    }
    let mut out = ok(action);
    out["paired"] = json!(false);
    out["connected"] = json!(false);
    out
}

// ── host.* live SSE follower ──────────────────────────────────────
//
// `sofuu host` writes one JSON frame per SSE `data:` line on
// `GET /v1/sessions/:id/events?after_seq=&epoch=&follow=1`. A follower
// thread owns the curl child; frames park in `pending` until the UI pump
// (the only thread allowed to touch QuickJS) evaluates them as
// `__sofuu_host_event('host.event', …)`. Host state is only written from
// the pump, so the follower never races the pairing file.

/// Pure SSE framing: `data:` lines accumulate until a blank line. Heartbeat
/// comments (`: ping`) and the SSE field names (`id:`, `event:`, `retry:`)
/// are legal but add nothing — every JSON frame carries its own kind/seq.
#[derive(Default)]
struct SseParser {
    data: Vec<String>,
}

impl SseParser {
    fn push_line(&mut self, line: &str) -> Option<Value> {
        // read_line keeps the trailing newline; CRLF streams leave "\r\n".
        let line = line.trim_end_matches(|c| c == '\r' || c == '\n');
        if line.is_empty() {
            let payload = std::mem::take(&mut self.data).join("\n");
            return serde_json::from_str::<Value>(&payload).ok();
        }
        if line.starts_with(':') {
            return None;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            self.data
                .push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
        None
    }
}

fn url_encode_component(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.as_bytes() {
        let ch = *byte as char;
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '~') {
            out.push(ch);
        } else {
            out.push_str(&format!("%{:02X}", byte));
        }
    }
    out
}

type ChildSlot = Arc<Mutex<Option<Child>>>;

#[derive(Default)]
struct LiveStreamState {
    generation: u64,
    child: Option<ChildSlot>,
    pending: Vec<Value>,
    cursor: u64,
    epoch: String,
    persisted_at: Option<Instant>,
}

fn live_state() -> &'static Mutex<LiveStreamState> {
    static LIVE: OnceLock<Mutex<LiveStreamState>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(LiveStreamState::default()))
}

fn lock_live() -> std::sync::MutexGuard<'static, LiveStreamState> {
    live_state()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn stop_live_stream() {
    let mut live = lock_live();
    live.generation = live.generation.wrapping_add(1);
    live.pending.clear();
    live.persisted_at = None;
    if let Some(slot) = live.child.take() {
        if let Ok(mut guard) = slot.lock() {
            if let Some(child) = guard.as_mut() {
                let _ = child.kill();
            }
        }
    }
}

fn cleanup_live_child(slot: &ChildSlot) {
    if let Ok(mut guard) = slot.lock() {
        if let Some(mut child) = guard.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn fail_live_stream(owner: u64, message: &str) {
    let mut live = lock_live();
    if live.generation != owner {
        return;
    }
    live.pending.push(json!({
        "kind": "stream",
        "payload": { "type": "drop", "code": "E_SSE_DROP", "message": message }
    }));
}

fn start_live_stream(
    token: &str,
    address: &str,
    session_id: &str,
    cursor: u64,
    epoch: &str,
) -> Result<mpsc::Receiver<Value>, String> {
    stop_live_stream();
    let (ready_tx, ready_rx) = mpsc::channel::<Value>();
    let slot: ChildSlot = Arc::new(Mutex::new(None));
    let generation = {
        let mut live = lock_live();
        live.generation = live.generation.wrapping_add(1);
        live.cursor = cursor;
        live.epoch = epoch.to_string();
        live.child = Some(slot.clone());
        live.pending.clear();
        live.persisted_at = None;
        live.generation
    };
    let path = format!(
        "/v1/sessions/{}/events?after_seq={cursor}&epoch={}&follow=1",
        url_encode_component(session_id),
        url_encode_component(epoch)
    );
    let url = host_url(address, &path);
    let token = token.to_string();
    let spawned = thread::Builder::new()
        .name("sofuu-host-sse".to_string())
        .spawn(move || sse_follower(generation, token, url, slot, ready_tx));
    if let Err(err) = spawned {
        stop_live_stream();
        return Err(format!("could not start the SSE follower thread: {err}"));
    }
    Ok(ready_rx)
}

fn sse_follower(
    owner: u64,
    token: String,
    url: String,
    slot: ChildSlot,
    ready_tx: mpsc::Sender<Value>,
) {
    let mut command = Command::new("curl");
    command
        .arg("-N")
        .arg("-sS")
        .arg("--max-time")
        .arg("3600")
        .arg("-H")
        .arg("Accept: text/event-stream")
        .arg("-H")
        .arg(format!("Authorization: Bearer {token}"))
        .arg("--")
        .arg(&url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(err) => {
            let message = format!("could not start curl for the host event stream: {err}");
            let _ = ready_tx.send(json!({ "__sse_error": message }));
            fail_live_stream(owner, &message);
            return;
        }
    };
    let Some(stdout) = child.stdout.take() else {
        let message = "curl stdout was not captured".to_string();
        let _ = ready_tx.send(json!({ "__sse_error": message }));
        fail_live_stream(owner, &message);
        return;
    };
    if let Ok(mut guard) = slot.lock() {
        *guard = Some(child);
    }

    let mut parser = SseParser::default();
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let mut sync_sent = false;
    let why: String = loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break "host event stream closed".to_string(),
            Ok(_) => {}
            Err(err) => break format!("host event stream read failed: {err}"),
        }
        let Some(frame) = parser.push_line(&line) else {
            continue;
        };
        let mut live = lock_live();
        if live.generation != owner {
            drop(live);
            cleanup_live_child(&slot);
            return;
        }
        let is_sync = frame.get("kind").and_then(Value::as_str) == Some("sync");
        if is_sync {
            if let Some(payload) = frame.get("payload") {
                if let Some(epoch) = payload.get("epoch").and_then(Value::as_str) {
                    live.epoch = epoch.to_string();
                }
                if let Some(latest) = payload.get("latestSeq").and_then(Value::as_u64) {
                    if payload.get("type").and_then(Value::as_str) == Some("reset") {
                        live.cursor = latest;
                    } else {
                        live.cursor = live.cursor.max(latest);
                    }
                }
            }
        } else if let Some(seq) = frame.get("seq").and_then(Value::as_u64) {
            live.cursor = live.cursor.max(seq);
        }
        live.pending.push(frame.clone());
        let first_sync = is_sync && !sync_sent;
        if first_sync {
            sync_sent = true;
        }
        drop(live);
        if first_sync {
            let _ = ready_tx.send(frame);
        }
    };

    let detail = {
        let taken = slot.lock().ok().and_then(|mut guard| guard.take());
        match taken {
            Some(child) => match child.wait_with_output() {
                Ok(output) => {
                    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                    if stderr.is_empty() {
                        format!("curl exit status {}", output.status.code().unwrap_or(-1))
                    } else {
                        stderr
                    }
                }
                Err(err) => format!("could not reap the SSE follower: {err}"),
            },
            None => "the SSE follower was stopped".to_string(),
        }
    };
    let message = format!("{why} ({detail})");
    let current = lock_live().generation == owner;
    if current {
        if !sync_sent {
            let _ = ready_tx.send(json!({ "__sse_error": message }));
        }
        fail_live_stream(owner, &message);
    }
}

fn persist_live_cursor(cursor: u64, epoch: &str) {
    let Some(mut state) = load_host_state() else {
        return;
    };
    let stored = state.get("cursor").and_then(Value::as_u64).unwrap_or(0);
    if cursor <= stored && (epoch.is_empty() || epoch == state.get("epoch").and_then(Value::as_str).unwrap_or("")) {
        return;
    }
    state["cursor"] = json!(cursor.max(stored));
    if !epoch.is_empty() {
        state["epoch"] = json!(epoch);
    }
    let _ = save_host_state(&state);
}

/// Forward parked follower frames to `v2_ui` on the runtime thread, then
/// persist the cursor (throttled for delta bursts; every other frame is a
/// durable milestone).
fn pump_live_events(rt: &SofuuRuntime) {
    let (batch, cursor, epoch, persist) = {
        let mut live = lock_live();
        if live.pending.is_empty() {
            return;
        }
        let take = live.pending.len().min(64);
        let batch: Vec<Value> = live.pending.drain(..take).collect();
        let now = Instant::now();
        let milestone =
            batch.iter().any(|frame| frame.get("kind").and_then(Value::as_str) != Some("answer_delta"));
        let due = live
            .persisted_at
            .map(|at| now.duration_since(at) >= Duration::from_millis(750))
            .unwrap_or(true);
        if milestone || due {
            live.persisted_at = Some(now);
        }
        (batch, live.cursor, live.epoch.clone(), milestone || due)
    };
    for frame in &batch {
        let text = serde_json::to_string(frame).unwrap_or_else(|_| "null".to_string());
        let text_json = Value::String(text).to_string();
        let script = format!(
            "(function(){{var g=globalThis;if(g.__sofuu_host_event)try{{g.__sofuu_host_event('host.event',{text_json});}}catch(e){{}}}})()"
        );
        let _ = rt.eval_string(&script, "<desktop-host-event>");
    }
    if persist {
        persist_live_cursor(cursor, &epoch);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_file_honours_an_explicit_absolute_path() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-desktop-save-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let path = dir.join("note.txt");
        let args = json!({ "name": "note.txt", "text": "hello", "path": path });
        let envelope = save_file("file.save", &args);
        assert_eq!(envelope["ok"], true);
        assert_eq!(envelope["cancelled"], false);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn save_file_strips_directory_components_from_the_name() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-desktop-name-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let target = dir.join("safe.txt");
        let args = json!({ "name": "../../escape.txt", "text": "x", "path": target });
        let envelope = save_file("file.save", &args);
        assert_eq!(envelope["ok"], true);
        assert_eq!(envelope["name"], "safe.txt");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn lan_gate_rejects_public_addresses_and_accepts_private_ones() {
        assert!(is_private_lan_host("127.0.0.1"));
        assert!(is_private_lan_host("10.1.2.3"));
        assert!(is_private_lan_host("192.168.1.20"));
        assert!(is_private_lan_host("localhost"));
        assert!(is_private_lan_host("printer.local"));
        assert!(!is_private_lan_host("8.8.8.8"));
        assert!(!is_private_lan_host("example.com"));
    }

    #[test]
    fn settings_refuse_secret_keys() {
        assert!(is_secret_key("api_token"));
        assert!(is_secret_key("host.password"));
        assert!(!is_secret_key("theme"));
        let envelope = settings_set("settings.set", &json!({ "key": "apiToken", "value": "x" }));
        assert_eq!(envelope["ok"], false);
        assert_eq!(envelope["code"], "E_SETTINGS_SECRET");
    }

    #[test]
    fn http_request_honours_r7_denial_before_any_network_call() {
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        let rc = rt.eval_string(
            "sofuu.policy.set({net:{deny:['example.test']}})",
            "<desktop-host-policy>",
        );
        assert_eq!(rc, 0, "policy.set failed");
        let envelope = http(
            &rt,
            "http.request",
            &json!({ "url": "https://example.test/state" }),
            false,
        );
        assert_eq!(envelope["ok"], false);
        assert_eq!(envelope["code"], "E_POLICY_DENIED");
    }

    #[test]
    fn lan_request_refuses_a_public_literal_before_policy() {
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        let envelope = http(
            &rt,
            "lan.request",
            &json!({ "url": "http://8.8.8.8/state" }),
            true,
        );
        assert_eq!(envelope["ok"], false);
        assert_eq!(envelope["code"], "E_CAP_DENIED");
    }

    #[test]
    fn curl_meta_splits_status_and_content_type() {
        let envelope = parse_curl(
            "{\"ok\":true}\n__SOFUU_META__200\tapplication/json",
            "https://example.test/state",
        )
        .unwrap();
        assert_eq!(envelope["ok"], true);
        assert_eq!(envelope["status"], 200);
        assert_eq!(envelope["headers"]["content-type"], "application/json");

        let denied = parse_curl("nope\n__SOFUU_META__404\ttext/plain", "https://x.test").unwrap();
        assert_eq!(denied["ok"], false);
        assert_eq!(denied["code"], "E_HTTP_404");
    }

    #[test]
    fn model_helpers_filter_size_and_normalize_host_urls() {
        assert!(is_model_file(Path::new("/tmp/a.gguf")));
        assert!(is_model_file(Path::new("/tmp/a.GGUF")));
        assert!(is_model_file(Path::new("/tmp/a.safetensors")));
        assert!(!is_model_file(Path::new("/tmp/a.txt")));
        assert_eq!(human_size(1536), "1.5 KB");
        assert_eq!(
            host_url("192.168.1.4:8787", "/v1/host"),
            "http://192.168.1.4:8787/v1/host"
        );
        assert_eq!(host_url("http://x:1/", "/v1/host"), "http://x:1/v1/host");
        assert_eq!(
            host_address(&json!({"ip": "10.0.0.2"})).as_deref(),
            Some("10.0.0.2:8787")
        );
    }

    #[test]
    fn memory_status_reads_this_host() {
        let envelope = memory_status("memory.status");
        assert_eq!(envelope["ok"], true);
        assert!(envelope["totalMem"].as_u64().unwrap_or(0) > 0);
        assert!(envelope["lowMemory"].is_boolean());
    }

    /// Tests that touch the host state file serialize against each other: the
    /// file location is a process-wide env hook for the SSE test.
    static HOST_STATE_LOCK: Mutex<()> = Mutex::new(());

    fn install_stub_chat(rt: &SofuuRuntime, project: Option<&str>) {
        let project_json = serde_json::to_string(&project).unwrap();
        let script = format!(
            r#"(function(){{
var p = {project_json};
var calls = globalThis.__testChat = {{init:0, resume:0, newsession:0, cancel:0, resumed:[], opts:null}};
globalThis.sofuu.chat = {{
  state: function(){{ return {{ok:true, project:p, sessionId:p ? 's1' : null, host:'embedded', model:'m'}}; }},
  init: function(opts){{ calls.init++; calls.opts = opts; return {{ok:true, sessionId:'s1', project:'/tmp/proj'}}; }},
  sessions: function(){{ return {{sessions:[{{id:'s1', title:'one'}}]}}; }},
  resume: function(id){{ calls.resume++; calls.resumed.push(id); return {{ok:true, sessionId:id, turns:[]}}; }},
  newSession: function(){{ calls.newsession++; return {{ok:true, sessionId:'s2'}}; }},
  cancel: function(){{ calls.cancel++; return {{ok:true}}; }},
  pendingApprovals: function(){{ return []; }},
  resolveApproval: function(id, allow, always){{ return {{ok:true, id:id, allow:allow, always:always}}; }}
}};
}})()"#
        );
        assert_eq!(rt.eval_string(&script, "<stub-chat>"), 0);
    }

    fn test_chat_calls(rt: &SofuuRuntime) -> Value {
        serde_json::from_str(
            &rt.eval_string_value("JSON.stringify(globalThis.__testChat)")
                .unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn chat_actions_initialize_the_host_engine_once_and_round_trip() {
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        install_stub_chat(&rt, None);

        let state = handle(&rt, "h1", "chat.state", &json!({}), 800.0, 600.0).unwrap();
        assert_eq!(state["ok"], true);
        let calls = test_chat_calls(&rt);
        assert_eq!(calls["init"], 1);
        assert_eq!(calls["opts"]["host"], "desktop");
        assert_eq!(calls["opts"]["permissions"], "prompt");
        assert_eq!(calls["opts"]["toolTimeoutMs"], 3600000);
        assert_eq!(calls["opts"]["pastTurns"], 40);

        let sessions = handle(&rt, "h2", "chat.sessions", &json!({}), 800.0, 600.0).unwrap();
        assert_eq!(sessions["ok"], true);
        assert_eq!(sessions["sessions"][0]["id"], "s1");
        assert_eq!(test_chat_calls(&rt)["init"], 1, "chat.sessions must not re-init");

        let newsession = handle(&rt, "h3", "chat.newsession", &json!({}), 800.0, 600.0).unwrap();
        assert_eq!(newsession["ok"], true);
        assert_eq!(newsession["sessionId"], "s2");

        let missing = handle(&rt, "h4", "chat.loadsession", &json!({}), 800.0, 600.0).unwrap();
        assert_eq!(missing["ok"], false);
        assert_eq!(missing["code"], "E_INVALID_ARG");
        assert!(missing["message"].as_str().unwrap().contains("session id"));

        let loaded = handle(&rt, "h5", "chat.loadsession", &json!({"id": "s1"}), 800.0, 600.0).unwrap();
        assert_eq!(loaded["ok"], true);
        assert_eq!(loaded["sessionId"], "s1");

        let calls = test_chat_calls(&rt);
        assert_eq!(calls["init"], 1);
        assert_eq!(calls["newsession"], 1);
        assert_eq!(calls["resume"], 1);
        assert_eq!(calls["resumed"][0], "s1");
    }

    #[test]
    fn chat_ensure_skips_init_when_the_engine_already_has_a_project() {
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        install_stub_chat(&rt, Some("/tmp/proj"));
        let state = handle(&rt, "h1", "chat.state", &json!({}), 800.0, 600.0).unwrap();
        assert_eq!(state["ok"], true);
        assert_eq!(test_chat_calls(&rt)["init"], 0);
    }

    #[test]
    fn chat_init_failure_is_a_typed_chat_error_and_arg_errors_come_first() {
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        assert_eq!(
            rt.eval_string(
                "globalThis.sofuu.chat={state:function(){return {ok:true,project:null};},init:function(){return {ok:false,error:'no model configured'};}};",
                "<stub-chat>",
            ),
            0
        );
        let out = handle(&rt, "h1", "chat.state", &json!({}), 800.0, 600.0).unwrap();
        assert_eq!(out["ok"], false);
        assert_eq!(out["code"], "E_CHAT");
        assert!(out["message"].as_str().unwrap().contains("no model configured"));

        let missing = handle(&rt, "h2", "chat.loadsession", &json!({}), 800.0, 600.0).unwrap();
        assert_eq!(missing["code"], "E_INVALID_ARG");
    }

    #[test]
    fn chat_send_checks_text_then_initializes_before_submit_readiness() {
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        install_stub_chat(&rt, None);
        let blank = handle(&rt, "h1", "chat.send", &json!({"text": "  "}), 800.0, 600.0).unwrap();
        assert_eq!(blank["code"], "E_INVALID_ARG");
        assert_eq!(test_chat_calls(&rt)["init"], 0);

        let ready = handle(&rt, "h2", "chat.send", &json!({"text": "hello"}), 800.0, 600.0).unwrap();
        assert_eq!(ready["ok"], false);
        assert_eq!(ready["code"], "E_CHAT");
        assert_eq!(test_chat_calls(&rt)["init"], 1);
    }

    #[test]
    fn mic_actions_are_explicit_host_unsupported_not_unknown() {
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        for action in ["mic.start", "mic.stop", "device.startvoice", "device.stopvoice"] {
            let out = handle(&rt, "m1", action, &json!({}), 800.0, 600.0).unwrap();
            assert_eq!(out["ok"], false, "{action}");
            assert_eq!(out["code"], "E_HOST_UNSUPPORTED", "{action}");
        }
    }

    #[test]
    fn models_select_profile_persists_and_validates() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-desktop-models-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("desktop-settings.json");
        std::fs::write(&path, r#"{"theme":"dark"}"#).unwrap();

        let missing = models_select_profile_at("models.selectprofile", &json!({}), &path);
        assert_eq!(missing["ok"], false);
        assert_eq!(missing["code"], "E_INVALID_ARG");
        assert!(missing["message"].as_str().unwrap().contains("profile"));

        let picked = models_select_profile_at(
            "models.selectprofile",
            &json!({"profile": "local:Llama-3.2-1B", "model": "Llama-3.2-1B"}),
            &path,
        );
        assert_eq!(picked["ok"], true);
        assert_eq!(picked["profile"], "local:Llama-3.2-1B");
        assert_eq!(picked["activeProfile"], "local:Llama-3.2-1B");
        assert_eq!(picked["model"], "Llama-3.2-1B");

        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved["models.profile"], "local:Llama-3.2-1B");
        assert_eq!(saved["models.model"], "Llama-3.2-1B");
        assert_eq!(saved["theme"], "dark", "unrelated settings must survive");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn models_select_profile_also_persists_to_sofuu_config_json_shape() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-desktop-config-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("config.json");
        std::fs::write(&cfg_path, r#"{"provider":"local","theme":"dark"}"#).unwrap();
        persist_models_profile_config_at(
            "local:Llama-3.2-1B",
            Some("Llama-3.2-1B"),
            &cfg_path,
        )
        .unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(saved["models"]["profile"], "local:Llama-3.2-1B");
        assert_eq!(saved["models"]["model"], "Llama-3.2-1B");
        assert_eq!(saved["provider"], "local");
        assert_eq!(saved["theme"], "dark");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn sse_parser_accumulates_data_until_a_blank_line() {
        let mut parser = SseParser::default();
        assert!(parser.push_line(": ping 1700000000000").is_none());
        assert!(parser.push_line("event: message").is_none());
        assert!(parser.push_line("id: 7").is_none());
        assert!(parser.push_line("data: {\"kind\":\"sync\",").is_none());
        assert!(parser.push_line("data: \"payload\":{\"type\":\"ready\"}}").is_none());
        let frame = parser.push_line("").unwrap();
        assert_eq!(frame["kind"], "sync");
        assert_eq!(frame["payload"]["type"], "ready");

        assert!(parser.push_line("data:{\"kind\":\"answer_delta\",\"seq\":2}\r\n").is_none());
        assert_eq!(parser.push_line("\r\n").unwrap()["seq"], 2);

        assert!(parser.push_line("data: nope").is_none());
        assert!(parser.push_line("").is_none(), "malformed JSON is dropped");
        assert!(parser.push_line("data: {\"kind\":\"done\"}").is_none());
        assert_eq!(parser.push_line("").unwrap()["kind"], "done");
    }

    #[test]
    fn sse_query_component_escapes_reserved_characters() {
        assert_eq!(url_encode_component("s-1_a.b~"), "s-1_a.b~");
        assert_eq!(url_encode_component("e 1/x?y"), "e%201%2Fx%3Fy");
    }

    #[test]
    fn host_follower_streams_frames_and_a_clean_drop_into_the_js_seam() {
        let _guard = HOST_STATE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(String::new()));
        let seen_server = seen.clone();
        let server = thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = socket.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                request.extend_from_slice(&buf[..n]);
            }
            *seen_server.lock().unwrap() = String::from_utf8_lossy(&request).to_string();
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            let body = concat!(
                ": ping 1\n\n",
                "data: {\"kind\":\"sync\",\"sid\":\"s1\",\"seq\":2,\"payload\":{\"type\":\"ready\",\"epoch\":\"e1\",\"latestSeq\":2}}\n\n",
                "data: {\"kind\":\"answer_delta\",\"sid\":\"s1\",\"seq\":3,\"payload\":{\"text\":\"hel\"}}\n\n",
            );
            let _ = socket.write_all(head.as_bytes());
            let _ = socket.write_all(body.as_bytes());
            let _ = socket.flush();
        });

        let dir = std::env::temp_dir().join(format!(
            "sofuu-desktop-sse-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let state_path = dir.join("desktop-host.json");
        std::fs::write(
            &state_path,
            json!({"address": format!("127.0.0.1:{port}"), "token": "tok", "cursor": 0, "epoch": "e1"}).to_string(),
        )
        .unwrap();
        std::env::set_var("SOFUU_DESKTOP_HOST_STATE", &state_path);
        assert_eq!(
            rt.eval_string(
                "globalThis.__got=[];globalThis.__sofuu_host_event=function(name,payload){globalThis.__got.push([name,JSON.parse(payload)]);};",
                "<test-events>",
            ),
            0
        );

        let rx = start_live_stream("tok", &format!("127.0.0.1:{port}"), "s1", 2, "e1").unwrap();
        let sync = rx.recv_timeout(Duration::from_secs(5)).expect("first sync frame");
        assert_eq!(sync["kind"], "sync");
        let mut saw_drop = false;
        for _ in 0..200 {
            if lock_live()
                .pending
                .iter()
                .any(|f| f.get("kind").and_then(Value::as_str) == Some("stream"))
            {
                saw_drop = true;
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(saw_drop, "follower should park a typed drop frame on EOF");

        pump_live_events(&rt);
        let got: Value = serde_json::from_str(
            &rt.eval_string_value("JSON.stringify(globalThis.__got)").unwrap(),
        )
        .unwrap();
        let entries = got.as_array().unwrap();
        assert!(entries.iter().any(|e| e[0] == "host.event" && e[1]["kind"] == "sync"));
        assert!(entries.iter().any(|e| e[0] == "host.event" && e[1]["kind"] == "answer_delta"));
        let drop = entries
            .iter()
            .find(|e| e[1]["kind"] == "stream")
            .expect("drop event reaches JS");
        assert_eq!(drop[1]["payload"]["type"], "drop");
        assert_eq!(drop[1]["payload"]["code"], "E_SSE_DROP");

        let persisted: Value =
            serde_json::from_str(&std::fs::read_to_string(&state_path).unwrap()).unwrap();
        assert_eq!(persisted["cursor"], 3, "milestone frame persists the cursor");

        let request = seen.lock().unwrap().clone();
        assert!(
            request.starts_with("GET /v1/sessions/s1/events?after_seq=2&epoch=e1&follow=1 "),
            "request line was: {request}"
        );
        assert!(request.contains("Authorization: Bearer tok"));
        assert!(request.contains("Accept: text/event-stream"));

        stop_live_stream();
        std::env::remove_var("SOFUU_DESKTOP_HOST_STATE");
        let _ = std::fs::remove_dir_all(dir);
        server.join().unwrap();
    }

    #[test]
    fn host_status_and_device_info_round_trip_through_the_queue_seam() {
        let _guard = HOST_STATE_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        let host = handle(&rt, "h1", "host.status", &json!({}), 800.0, 600.0).unwrap();
        assert!(host["ok"].is_boolean());
        assert!(host["paired"].is_boolean());
        let info = handle(&rt, "h2", "device.info", &json!({}), 800.0, 600.0).unwrap();
        assert_eq!(info["ok"], true);
    }

}
