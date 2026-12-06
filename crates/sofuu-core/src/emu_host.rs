//! Deterministic OS-service bridge for the full-backend emulator (U4).
//!
//! The Android v2 shell calls `__sofuu_android_invoke(action, argsJson)` from
//! `v2_ui/bridge.js`. On a device that global is installed by Kotlin; inside
//! `sofuu ui emu` it is installed by [`crate::ui_bridge`] only when the
//! operator opted in with `--host-bridge`. Calls then run through this module,
//! which enforces three independent gates:
//!
//! 1. the action must be on the bridge allowlist (`--host-allow`, default all
//!    known services);
//! 2. the live R7 policy must allow the mapped capability (`tool.run
//!    host.<action>` / `net.fetch <host>` / `fs.*`) — denial is fail-closed;
//! 3. deterministic faults configured by `--host-fault` or a journey/control
//!    `host` step (`mic_denied`, `offline`, `http_401`, …).
//!
//! No host automation is involved. Clipboard, mic PCM, file choices and HTTP
//! replies are deterministic emulator values so CI runs are reproducible; the
//! same envelopes are what a real native adapter would return.

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Mutex, OnceLock};

use serde_json::{json, Value};

/// Deterministic faults understood by `--host-fault` and `host` steps.
pub const FAULTS: &[&str] = &[
    "mic_denied",
    "storage_denied",
    "offline",
    "http_401",
    "sse_drop",
    "ime_resize",
    "low_memory",
];

/// Host services the bridge can answer.
pub const ACTIONS: &[&str] = &[
    "clipboard.read",
    "clipboard.write",
    "file.pick",
    "file.save",
    "mic.start",
    "mic.stop",
    "notify",
    "http.request",
    "lan.request",
    "ime.show",
    "ime.hide",
    "ime.resize",
    "memory.status",
    "device.info",
];

const JOURNAL_LIMIT: usize = 256;

#[derive(Clone, Debug)]
struct HostConfig {
    enabled: bool,
    allow: BTreeSet<String>,
    faults: BTreeSet<String>,
    ime_height: f32,
    pick_path: String,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            allow: ACTIONS.iter().map(|s| s.to_string()).collect(),
            faults: BTreeSet::new(),
            ime_height: 300.0,
            pick_path: std::env::temp_dir()
                .join("sofuu-emu-picked.txt")
                .to_string_lossy()
                .into_owned(),
        }
    }
}

#[derive(Debug)]
struct HostState {
    config: HostConfig,
    clipboard: String,
    notifications: Vec<Value>,
    journal: VecDeque<Value>,
    sequence: u64,
}

impl Default for HostState {
    fn default() -> Self {
        Self {
            config: HostConfig::default(),
            clipboard: String::new(),
            notifications: Vec::new(),
            journal: VecDeque::new(),
            sequence: 0,
        }
    }
}

fn state() -> &'static Mutex<HostState> {
    static HOST: OnceLock<Mutex<HostState>> = OnceLock::new();
    HOST.get_or_init(|| Mutex::new(HostState::default()))
}

fn lock() -> std::sync::MutexGuard<'static, HostState> {
    state().lock().unwrap_or_else(|e| e.into_inner())
}

/// Install the bridge for this emulator session.
///
/// `faults` and `allow` are validated here so a typo fails before the app
/// runs rather than silently changing the test to a happy path.
pub fn configure(
    enabled: bool,
    faults: &[String],
    allow: &[String],
) -> Result<(), String> {
    for fault in faults {
        if !FAULTS.contains(&fault.as_str()) {
            return Err(format!(
                "unknown host fault `{fault}` (expected one of {})",
                FAULTS.join(", ")
            ));
        }
    }
    let mut allowed: BTreeSet<String> = if allow.is_empty() {
        ACTIONS.iter().map(|s| s.to_string()).collect()
    } else {
        BTreeSet::new()
    };
    for action in allow {
        let action = action.trim();
        if action.is_empty() {
            continue;
        }
        if !ACTIONS.contains(&action) {
            return Err(format!(
                "unknown host action `{action}` (expected one of {})",
                ACTIONS.join(", ")
            ));
        }
        allowed.insert(action.to_string());
    }
    let mut guard = lock();
    guard.config = HostConfig {
        enabled,
        allow: allowed,
        faults: faults.iter().cloned().collect(),
        ..HostConfig::default()
    };
    guard.clipboard.clear();
    guard.notifications.clear();
    guard.journal.clear();
    guard.sequence = 0;
    Ok(())
}

/// Enable the bridge with defaults (used by direct unit tests).
#[cfg(test)]
pub fn configure_for_test(faults: &[&str]) -> Result<(), String> {
    configure(
        true,
        &faults.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        &[],
    )
}

pub fn enabled() -> bool {
    lock().config.enabled
}

pub fn faults() -> Vec<String> {
    lock().config.faults.iter().cloned().collect()
}

pub fn allowed_actions() -> Vec<String> {
    lock().config.allow.iter().cloned().collect()
}

/// Add one deterministic fault (journey/control `host` step).
pub fn set_fault(name: &str) -> Result<Value, String> {
    if !FAULTS.contains(&name) {
        return Err(format!(
            "unknown host fault `{name}` (expected one of {})",
            FAULTS.join(", ")
        ));
    }
    let mut guard = lock();
    if !guard.config.enabled {
        return Err("host bridge is disabled (pass --host-bridge)".to_string());
    }
    guard.config.faults.insert(name.to_string());
    Ok(json!({ "fault": name, "faults": guard.config.faults }))
}

/// Remove one deterministic fault.
pub fn clear_fault(name: &str) -> Result<Value, String> {
    let mut guard = lock();
    if !guard.config.enabled {
        return Err("host bridge is disabled (pass --host-bridge)".to_string());
    }
    guard.config.faults.remove(name);
    Ok(json!({ "cleared": name, "faults": guard.config.faults }))
}

/// Current bridge state for control/report surfaces. Never includes clipboard
/// contents (a secure artifact could be pasted there).
pub fn snapshot() -> Value {
    let guard = lock();
    json!({
        "enabled": guard.config.enabled,
        "actions": guard.config.allow,
        "faults": guard.config.faults,
        "ime_height": guard.config.ime_height,
        "notifications": guard.notifications.len(),
        "journal": guard.journal.len(),
    })
}

/// Recent envelopes, oldest first.
pub fn journal() -> Vec<Value> {
    lock().journal.iter().cloned().collect()
}

fn envelope(action: &str, ok: bool, code: Option<&str>, extra: Value) -> Value {
    let mut out = json!({
        "ok": ok,
        "action": action,
        "emulator": "sofuu-emu",
    });
    if let Some(code) = code {
        out["code"] = json!(code);
    }
    if let Some(obj) = extra.as_object() {
        for (k, v) in obj {
            out[k] = v.clone();
        }
    }
    out
}

fn denied(action: &str, code: &str, message: &str) -> Value {
    envelope(
        action,
        false,
        Some(code),
        json!({ "message": message }),
    )
}

fn host_of(url: &str) -> String {
    let rest = url
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(url);
    rest.split(['/', '?', '#'])
        .next()
        .unwrap_or(rest)
        .split('@')
        .next_back()
        .unwrap_or(rest)
        .split(':')
        .next()
        .unwrap_or(rest)
        .to_string()
}

/// Evaluate the live policy for a host capability.
///
/// The bridge maps onto the evaluator R7 already ships: tool capabilities
/// (`host.clipboard.read` …), `net.fetch` for HTTP, and `fs.read`/`fs.write`
/// for file pickers. An evaluator answer other than `deny` is allowed; the
/// default policy is an empty allow document.
fn policy_denial(action: &str, args: &Value, policy: &Value) -> Option<String> {
    use crate::rt::policy;
    let req = match action {
        "http.request" | "lan.request" => {
            let url = args
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or_default();
            json!({ "op": "net.fetch", "host": host_of(url), "url": url })
        }
        "file.pick" => json!({
            "op": "fs.read",
            "path": args.get("path").and_then(Value::as_str).unwrap_or("/"),
        }),
        "file.save" => json!({
            "op": "fs.write",
            "path": args.get("path").and_then(Value::as_str).unwrap_or("/"),
        }),
        "memory.status" | "device.info" => return None,
        other => json!({ "op": "tool.run", "tool": format!("host.{other}") }),
    };
    let out = policy::evaluate(&req, policy);
    if out.get("decision").and_then(Value::as_str) == Some("deny") {
        Some(
            out.get("reason")
                .and_then(Value::as_str)
                .unwrap_or("denied by policy")
                .to_string(),
        )
    } else {
        None
    }
}

/// Invoke one host action. `policy` is the live runtime policy document;
/// direct journey/control calls pass `None` and rely on the allowlist+faults.
pub fn invoke(action: &str, args: &Value, policy: Option<&Value>) -> Value {
    let action = action.trim().to_ascii_lowercase();
    let args = if args.is_object() { args.clone() } else { json!({}) };
    let mut guard = lock();
    guard.sequence = guard.sequence.wrapping_add(1);
    let seq = guard.sequence;
    let mut result = invoke_locked(&mut guard, &action, &args, policy);
    if guard.config.faults.contains("low_memory")
        && result.get("ok").and_then(Value::as_bool) == Some(true)
        && result.get("warning").is_none()
    {
        result["warning"] = json!("low_memory");
    }
    let mut entry = json!({
        "seq": seq,
        "action": action,
        "ok": result.get("ok").and_then(Value::as_bool).unwrap_or(false),
    });
    if let Some(code) = result.get("code").and_then(Value::as_str) {
        entry["code"] = json!(code);
    }
    guard.journal.push_back(entry);
    while guard.journal.len() > JOURNAL_LIMIT {
        guard.journal.pop_front();
    }
    result
}

fn invoke_locked(
    guard: &mut HostState,
    action: &str,
    args: &Value,
    policy: Option<&Value>,
) -> Value {
    if !guard.config.enabled {
        return denied(
            action,
            "E_HOST_UNAVAILABLE",
            "emulator host bridge is disabled (pass --host-bridge)",
        );
    }
    if !guard.config.allow.contains(action) {
        return denied(
            action,
            "E_CAP_DENIED",
            &format!("host action `{action}` is not in --host-allow"),
        );
    }
    if let Some(policy) = policy {
        if let Some(reason) = policy_denial(action, args, policy) {
            return denied(action, "E_CAP_DENIED", &reason);
        }
    }

    let faults = &guard.config.faults;
    let has = |f: &str| faults.contains(f);
    let mut warning = None;
    if has("low_memory") {
        warning = Some("low_memory");
    }

    match action {
        "clipboard.read" => {
            let mut out = envelope(
                action,
                true,
                None,
                json!({ "text": guard.clipboard.clone(), "sequence": guard.sequence }),
            );
            if let Some(w) = warning {
                out["warning"] = json!(w);
            }
            out
        }
        "clipboard.write" => {
            let text = args
                .get("text")
                .or_else(|| args.get("value"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            guard.clipboard = text.to_string();
            let mut out = envelope(
                action,
                true,
                None,
                json!({ "bytes": text.len(), "sequence": guard.sequence }),
            );
            if let Some(w) = warning {
                out["warning"] = json!(w);
            }
            out
        }
        "file.pick" | "file.save" => {
            if has("storage_denied") {
                return denied(action, "E_STORAGE_DENIED", "storage permission denied");
            }
            let path = args
                .get("suggestedName")
                .and_then(Value::as_str)
                .map(|name| {
                    std::env::temp_dir()
                        .join(name)
                        .to_string_lossy()
                        .into_owned()
                })
                .unwrap_or_else(|| guard.config.pick_path.clone());
            let name = std::path::Path::new(&path)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "picked.txt".to_string());
            let mut out = envelope(
                action,
                true,
                None,
                json!({ "path": path, "name": name, "cancelled": false }),
            );
            if let Some(w) = warning {
                out["warning"] = json!(w);
            }
            out
        }
        "mic.start" => {
            if has("mic_denied") {
                return denied(action, "E_MIC_DENIED", "microphone permission denied");
            }
            let mut out = envelope(
                action,
                true,
                None,
                json!({
                    "format": "s16le",
                    "sampleRate": 16_000,
                    "channels": 1,
                    "pcmBase64": "",
                    "synthetic": true,
                }),
            );
            if let Some(w) = warning {
                out["warning"] = json!(w);
            }
            out
        }
        "mic.stop" => envelope(action, true, None, json!({ "stopped": true })),
        "notify" => {
            let title = args
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("Sofuu");
            let body = args.get("body").and_then(Value::as_str).unwrap_or("");
            guard.notifications.push(json!({
                "id": guard.sequence,
                "title": title,
                "body": body,
            }));
            if guard.notifications.len() > 64 {
                guard.notifications.remove(0);
            }
            envelope(
                action,
                true,
                None,
                json!({ "delivered": true, "id": guard.sequence }),
            )
        }
        "http.request" | "lan.request" => {
            if has("offline") {
                return denied(action, "E_EMU_OFFLINE", "network is offline (fault)");
            }
            if has("http_401") {
                return envelope(
                    action,
                    false,
                    Some("E_HTTP_401"),
                    json!({ "status": 401, "message": "unauthorized (fault)" }),
                );
            }
            if has("sse_drop") && args.get("stream").and_then(Value::as_bool) == Some(true) {
                return envelope(
                    action,
                    false,
                    Some("E_SSE_DROP"),
                    json!({ "status": 200, "delivered": 0, "message": "stream dropped (fault)" }),
                );
            }
            let url = args.get("url").and_then(Value::as_str).unwrap_or("");
            let body = args.get("json").cloned().unwrap_or_else(|| {
                json!({
                    "ok": true,
                    "url": url,
                    "items": [],
                    "emulator": "sofuu-emu",
                })
            });
            let text = serde_json::to_string(&body).unwrap_or_else(|_| "{}".to_string());
            let mut out = envelope(
                action,
                true,
                None,
                json!({
                    "status": 200,
                    "url": url,
                    "body": text,
                    "headers": { "content-type": "application/json" },
                }),
            );
            if let Some(w) = warning {
                out["warning"] = json!(w);
            }
            out
        }
        "ime.show" | "ime.resize" => {
            let height = if has("ime_resize") {
                360.0
            } else {
                guard.config.ime_height
            };
            envelope(
                action,
                true,
                None,
                json!({ "height": height, "resized": has("ime_resize"), "visible": true }),
            )
        }
        "ime.hide" => envelope(
            action,
            true,
            None,
            json!({ "height": 0.0, "resized": has("ime_resize"), "visible": false }),
        ),
        "memory.status" => envelope(
            action,
            true,
            None,
            json!({ "lowMemory": has("low_memory") }),
        ),
        "device.info" => envelope(
            action,
            true,
            None,
            json!({ "platform": "emulator", "abi": "host-bridge-v1" }),
        ),
        _ => denied(
            action,
            "E_HOST_UNSUPPORTED",
            &format!("unsupported host action `{action}`"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn disabled_bridge_fails_closed() {
        let _g = serial();
        configure(false, &[], &[]).unwrap();
        let out = invoke("clipboard.read", &json!({}), None);
        assert_eq!(out["ok"], false);
        assert_eq!(out["code"], "E_HOST_UNAVAILABLE");
    }

    #[test]
    fn allowlist_policy_and_faults_are_independent_gates() {
        let _g = serial();
        configure(true, &[], &["clipboard.read".into()]).unwrap();
        assert_eq!(invoke("notify", &json!({}), None)["code"], "E_CAP_DENIED");

        let deny = json!({ "tools": { "deny": ["host.clipboard.read"] } });
        let out = invoke("clipboard.read", &json!({}), Some(&deny));
        assert_eq!(out["code"], "E_CAP_DENIED");
        assert!(out["message"]
            .as_str()
            .unwrap_or_default()
            .contains("host.clipboard.read"));

        configure(true, &["mic_denied".into()], &[]).unwrap();
        let out = invoke("mic.start", &json!({}), None);
        assert_eq!(out["code"], "E_MIC_DENIED");
        assert_eq!(invoke("mic.stop", &json!({}), None)["ok"], true);
    }

    #[test]
    fn clipboard_mic_file_and_http_are_deterministic() {
        let _g = serial();
        configure(true, &[], &[]).unwrap();
        let wrote = invoke("clipboard.write", &json!({ "text": "hello" }), None);
        assert_eq!(wrote["bytes"], 5);
        let read = invoke("clipboard.read", &json!({}), None);
        assert_eq!(read["text"], "hello");

        let file = invoke("file.pick", &json!({ "suggestedName": "note.txt" }), None);
        assert_eq!(file["ok"], true);
        assert!(file["path"].as_str().unwrap_or("").ends_with("note.txt"));

        let http = invoke("http.request", &json!({ "url": "https://example.test/state" }), None);
        assert_eq!(http["status"], 200);
        assert_eq!(http["url"], "https://example.test/state");
    }

    #[test]
    fn network_faults_are_ordered_and_distinct() {
        let _g = serial();
        configure(true, &["offline".into()], &[]).unwrap();
        assert_eq!(
            invoke("http.request", &json!({ "url": "https://x.test" }), None)["code"],
            "E_EMU_OFFLINE"
        );
        configure(true, &["http_401".into()], &[]).unwrap();
        assert_eq!(
            invoke("http.request", &json!({ "url": "https://x.test" }), None)["code"],
            "E_HTTP_401"
        );
        configure(true, &["sse_drop".into()], &[]).unwrap();
        assert_eq!(
            invoke(
                "http.request",
                &json!({ "url": "https://x.test/sse", "stream": true }),
                None
            )["code"],
            "E_SSE_DROP"
        );
    }

    #[test]
    fn ime_and_low_memory_faults_are_visible() {
        let _g = serial();
        configure(true, &["ime_resize".into(), "low_memory".into()], &[]).unwrap();
        let ime = invoke("ime.show", &json!({}), None);
        assert_eq!(ime["height"], 360.0);
        let mem = invoke("memory.status", &json!({}), None);
        assert_eq!(mem["lowMemory"], true);
        let notify = invoke("notify", &json!({ "title": "x" }), None);
        assert_eq!(notify["warning"], "low_memory");
    }
}
