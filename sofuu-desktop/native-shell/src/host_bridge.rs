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

use std::io::Write;
use std::net::{IpAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::{json, Map, Value};
use sofuu_ffi::SofuuRuntime;

const MAX_BODY: usize = 2 * 1024 * 1024;
const TAKE: &str = "(function(){var g=globalThis;try{var f=g.__sofuu_host_take;\
                    return JSON.stringify(f?JSON.parse(f()):[]);}catch(e){return '[]';}})()";

/// Drain the host queue and resolve every entry. Called from the UI pump so
/// the runtime thread is the only thread that touches QuickJS.
pub fn poll(rt: &SofuuRuntime, width: f32, height: f32) {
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
            let envelope = handle(rt, action, &args, width, height);
            resolve(rt, id, &envelope);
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

fn handle(rt: &SofuuRuntime, action: &str, args: &Value, width: f32, height: f32) -> Value {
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
}
