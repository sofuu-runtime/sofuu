// rt/policy.rs — one policy evaluator for tools, shell, files, network and
// MCP servers (S4, 2026-10-23; SPEC-RUNTIME-CONTRACT R7).
//
// The evaluator is deliberately a PURE function over two JSON documents:
//
//   evaluate(request, policy) -> {"decision":"allow"|"deny"|"ask",
//                                 "rule":"R7.6/shell.enabled","reason":"…"}
//
// The policy lives in the runtime's global (`__sofuu_policy_json`), so two
// engines on one thread cannot see each other's policy. JS surfaces:
//
//   sofuu.policy.set(json)        validate + install (invalid leaves the old)
//   sofuu.policy.get()            the effective policy as JSON
//   sofuu.policy.evaluate(req)    one decision (req object or JSON string)
//   sofuu.policy.load()           merge ~/.sofuu/policy.json and
//                                 <cwd>/.sofuu/policy.json (project wins;
//                                 every "deny" array is unioned)
//   sofuu.policy.clear()
//
// Caller-level policy (agent def netPolicy/shell/approve) stays in the JS
// drivers; this is the floor every surface shares. Deny wins over allow at
// every level. A request that cannot be parsed is denied (fail closed).

use std::ffi::CString;
use std::net::{IpAddr, Ipv4Addr};
use std::os::raw::c_int;
use std::path::{Path, PathBuf};

use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};

fn json_str(v: &str) -> CString {
    CString::new(v).unwrap_or_default()
}

fn get_path<'a>(v: &'a serde_json::Value, path: &[&str]) -> Option<&'a serde_json::Value> {
    let mut cur = v;
    for key in path {
        cur = cur.get(*key)?;
    }
    Some(cur)
}

fn str_at<'a>(v: &'a serde_json::Value, path: &[&str]) -> Option<&'a str> {
    get_path(v, path).and_then(|x| x.as_str())
}

fn bool_at(v: &serde_json::Value, path: &[&str]) -> Option<bool> {
    get_path(v, path).and_then(|x| x.as_bool())
}

fn list_at(v: &serde_json::Value, path: &[&str]) -> Vec<String> {
    get_path(v, path)
        .and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|s| s.as_str())
                .map(|s| s.to_string())
                .collect()
        })
        .unwrap_or_default()
}

/* ── schema check (AUDIT-2026-10-31 P1-15) ─────────────────────────────
 * The R7 contract (SECURITY.md / docs/SPEC-RUNTIME-CONTRACT.md §8) for policy
 * JSON: "Policy JSON
 * | --policy, .sofuu/policy.json, sofuu.policy.set | schema-checked; invalid
 * leaves the previous policy; fail closed". Only the "is it a JSON object"
 * half existed, so a typo installed cleanly and then allowed everything it
 * was supposed to refuse: {"net":{"denny":["x"]}} (misspelt key),
 * {"net":{"deny":"x"}} (a string where a list belongs) and
 * {"shell":{"enabled":"false"}} (a string that is not Some(false)) all read
 * as "no rule". The checker below refuses those, and the caller keeps the
 * policy it already had. */

#[derive(Clone, Copy)]
enum Ty {
    Bool,
    Num,
    Str,
    /// A list of strings. `single` also accepts one bare string, which the
    /// filesystem resolver reads as a one-entry list (fs.roots).
    StrList { single: bool },
    /// fs.read / fs.write: a mode string, a boolean, or an inline allowlist.
    /// Every spelling below reaches the ONE resolver in `fs_mode_and_roots`,
    /// so nothing here can widen a box.
    FsMode,
    /// One of a fixed set; compared case-insensitively.
    OneOf(&'static [&'static str]),
    /// A nested section of the shape { <key>: Ty }.
    Section(&'static [(&'static str, Ty)]),
    /// `hardware.devices.allow`: a list of `{ path, class?, baud? }` entries.
    /// `path` is REQUIRED — an entry without one is a typo that would otherwise
    /// silently disappear from the allowlist instead of refusing the policy.
    DeviceList,
    /// An object of arbitrary keys with string values (`mavlink.rateLimits`,
    /// e.g. `{ "COMMAND_*": "10Hz" }`).
    StrMap,
}

const FS_MODES: &[&str] = &[
    "", "any", "all", "on", "off", "none", "deny", "workspace", "allowlist", "allow-list",
    "explicit", "roots",
];

const POLICY_SCHEMA: &[(&str, Ty)] = &[
    (
        "tools",
        Ty::Section(&[
            ("allow", Ty::StrList { single: false }),
            ("deny", Ty::StrList { single: false }),
        ]),
    ),
    (
        "shell",
        Ty::Section(&[
            ("enabled", Ty::Bool),
            ("allow", Ty::StrList { single: false }),
            ("deny", Ty::StrList { single: false }),
            ("spawn_strict", Ty::Bool),
            ("spawnStrict", Ty::Bool),
        ]),
    ),
    (
        "fs",
        Ty::Section(&[
            ("write", Ty::FsMode),
            ("read", Ty::FsMode),
            ("roots", Ty::StrList { single: true }),
        ]),
    ),
    (
        "net",
        Ty::Section(&[
            ("enabled", Ty::Bool),
            ("allow", Ty::StrList { single: false }),
            ("deny", Ty::StrList { single: false }),
            ("ssrf", Ty::Bool),
            ("allow_private", Ty::Bool),
            ("allowPrivate", Ty::Bool),
        ]),
    ),
    (
        "http",
        Ty::Section(&[
            ("deny", Ty::StrList { single: false }),
            ("auth", Ty::OneOf(&["none", "bearer"])),
            ("sessions", Ty::OneOf(&["allow", "deny"])),
            ("tools", Ty::OneOf(&["allow", "deny"])),
            ("approvals", Ty::OneOf(&["allow", "deny"])),
            ("strictScopes", Ty::Bool),
        ]),
    ),
    (
        "mcp",
        Ty::Section(&[
            ("servers", Ty::Section(&[("allow", Ty::StrList { single: false })])),
            ("callTimeoutMs", Ty::Num),
        ]),
    ),
    (
        "approval",
        Ty::Section(&[
            ("mode", Ty::OneOf(&["never", "per-run", "always"])),
            ("cache", Ty::Bool),
        ]),
    ),
    (
        "secrets",
        Ty::Section(&[
            ("source", Ty::OneOf(&["env", "file", "keychain", "host"])),
            ("file", Ty::Str),
        ]),
    ),
    /* M0.8: process.env is not the full host environment unless the policy
     * says so. `env.deny` wins over `env.allow`; glob patterns follow the
     * same matcher as tools/shell/net. */
    (
        "env",
        Ty::Section(&[
            ("allow", Ty::StrList { single: false }),
            ("deny", Ty::StrList { single: false }),
        ]),
    ),
    ("memory", Ty::Section(&[("write", Ty::OneOf(&["on", "off"]))])),
    /* PLAN-MULTI-AGENT-COLLAB-PLUGIN §5: coordination knobs read by the
     * `collab` service. The section is optional; when absent the plugin's
     * own defaults apply. Every key is coordination-policy only — no
     * project/domain vocabulary belongs here. */
    (
        "collab",
        Ty::Section(&[
            ("enabled", Ty::Bool),
            (
                "enforcement",
                Ty::OneOf(&["strict_lease", "auto_claim", "advisory", "off"]),
            ),
            ("max_lease_ttl_ms", Ty::Num),
            ("maxLeaseTtlMs", Ty::Num),
            ("default_lease_ttl_ms", Ty::Num),
            ("defaultLeaseTtlMs", Ty::Num),
            ("auto_claim_ttl_ms", Ty::Num),
            ("autoClaimTtlMs", Ty::Num),
            ("inject_max_bytes", Ty::Num),
            ("injectMaxBytes", Ty::Num),
            ("inject_sub_agents", Ty::Bool),
            ("injectSubAgents", Ty::Bool),
            ("board_max_bytes", Ty::Num),
            ("boardMaxBytes", Ty::Num),
            ("auto_publish", Ty::Bool),
            ("autoPublish", Ty::Bool),
            ("allow_worktrees", Ty::Bool),
            ("allowWorktrees", Ty::Bool),
        ]),
    ),
    /* PLAN-GENERALIZED-CHANNELS §3.2: the messaging surface. `allow` is the
     * transport allowlist checked before any adapter runs; `inbound` carries
     * the fail-closed sender/loopback/rate rules enforced by channels.js. */
    (
        "channels",
        Ty::Section(&[
            ("allow", Ty::StrList { single: false }),
            (
                "inbound",
                Ty::Section(&[
                    ("require_allowlist", Ty::Bool),
                    ("requireAllowlist", Ty::Bool),
                    ("allow_anonymous", Ty::Bool),
                    ("allowAnonymous", Ty::Bool),
                    ("bind", Ty::Str),
                    ("allow_public_bind", Ty::Bool),
                    ("allowPublicBind", Ty::Bool),
                    ("max_msgs_per_minute", Ty::Num),
                    ("maxMsgsPerMinute", Ty::Num),
                ]),
            ),
        ]),
    ),
    /* PLAN-DRONES-MAVLINK §4.3: the tenth section. Absent or `enabled:false`
     * means the `sofuu.mavlink` surface is never registered — no door beats a
     * locked door. Enforcement lives in `rt/mavlink_gate.rs`; this is the
     * schema that makes a typo refuse the whole policy instead of quietly
     * widening it. */
    (
        "hardware",
        Ty::Section(&[
            ("enabled", Ty::Bool),
            (
                "devices",
                Ty::Section(&[
                    ("mode", Ty::OneOf(&["off", "allowlist", "allow-list", "allow"])),
                    ("allow", Ty::DeviceList),
                ]),
            ),
            (
                "mavlink",
                Ty::Section(&[
                    ("mode", Ty::OneOf(&["off", "observe", "allowlist", "allow-list", "allow"])),
                    ("send", Ty::StrList { single: false }),
                    ("deny", Ty::StrList { single: false }),
                    ("rateLimits", Ty::StrMap),
                ]),
            ),
            (
                "bounds",
                Ty::Section(&[
                    ("maxSpeedMs", Ty::Num),
                    ("maxAltRelM", Ty::Num),
                    ("maxYawRateDs", Ty::Num),
                    ("geofenceRadiusM", Ty::Num),
                ]),
            ),
            ("approval", Ty::OneOf(&["off", "every", "once-per-run", "onceperrun"])),
        ]),
    ),
];

fn describe(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

fn want_text(ty: Ty) -> String {
    match ty {
        Ty::Bool => "a boolean".into(),
        Ty::Num => "a number".into(),
        Ty::Str => "a string".into(),
        Ty::StrList { single: true } => "an array of strings (or one string)".into(),
        Ty::StrList { single: false } => "an array of strings".into(),
        Ty::FsMode => "off|workspace|allowlist|any, a boolean, or an array of roots".into(),
        Ty::OneOf(vals) => format!("one of {}", vals.join("|")),
        Ty::Section(_) => "an object".into(),
        Ty::DeviceList => "an array of {path, class?, baud?} objects".into(),
        Ty::StrMap => "an object of string values".into(),
    }
}

fn check_ty(path: &str, ty: Ty, v: &serde_json::Value, errs: &mut Vec<String>) {
    let ok = match ty {
        Ty::Bool => v.is_boolean(),
        Ty::Num => v.is_number(),
        Ty::Str => v.is_string(),
        Ty::StrList { single } => {
            if v.is_array() {
                v.as_array().map(|a| a.iter().all(|x| x.is_string())).unwrap_or(false)
            } else {
                single && v.is_string()
            }
        }
        Ty::FsMode => {
            if v.is_array() {
                v.as_array().map(|a| a.iter().all(|x| x.is_string())).unwrap_or(false)
            } else if let Some(s) = v.as_str() {
                FS_MODES.contains(&s.trim().to_ascii_lowercase().as_str())
            } else {
                v.is_boolean()
            }
        }
        Ty::OneOf(vals) => v
            .as_str()
            .map(|s| vals.contains(&s.trim().to_ascii_lowercase().as_str()))
            .unwrap_or(false),
        Ty::Section(schema) => {
            if let Some(obj) = v.as_object() {
                for (k, inner) in schema {
                    if let Some(child) = obj.get(*k) {
                        check_ty(&format!("{path}.{k}"), *inner, child, errs);
                    }
                }
                for k in obj.keys() {
                    if !schema.iter().any(|(known, _)| known == k) {
                        errs.push(format!(
                            "{path}.{k}: unknown key (known: {})",
                            schema.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
                        ));
                    }
                }
                true
            } else {
                false
            }
        }
        Ty::DeviceList => {
            let ok = v
                .as_array()
                .map(|a| {
                    a.iter().enumerate().all(|(i, entry)| {
                        let at = format!("{path}[{i}]");
                        let Some(obj) = entry.as_object() else {
                            errs.push(format!("{at}: expected an object, got {}", describe(entry)));
                            return false;
                        };
                        let mut good = true;
                        match entry.get("path") {
                            Some(p) if p.is_string() => {}
                            Some(p) => {
                                errs.push(format!("{at}.path: expected a string, got {}", describe(p)));
                                good = false;
                            }
                            None => {
                                errs.push(format!(
                                    "{at}.path: required (an allowlist entry without a device path \
                                     would silently vanish)"
                                ));
                                good = false;
                            }
                        }
                        if let Some(c) = obj.get("class") {
                            if !c.is_string() {
                                errs.push(format!("{at}.class: expected a string, got {}", describe(c)));
                                good = false;
                            }
                        }
                        if let Some(b) = obj.get("baud") {
                            if !b.is_number() {
                                errs.push(format!("{at}.baud: expected a number, got {}", describe(b)));
                                good = false;
                            }
                        }
                        for k in obj.keys() {
                            if !matches!(k.as_str(), "path" | "class" | "baud") {
                                errs.push(format!("{at}.{k}: unknown key (known: path, class, baud)"));
                                good = false;
                            }
                        }
                        good
                    })
                })
                .unwrap_or(false);
            ok
        }
        Ty::StrMap => v
            .as_object()
            .map(|o| o.values().all(|x| x.is_string()))
            .unwrap_or(false),
    };
    if !ok {
        errs.push(format!(
            "{path}: expected {}, got {}",
            want_text(ty),
            describe(v)
        ));
    }
}

/// Refuse a policy that is not the documented R7 shape. An unknown section or
/// key is an error, not a no-op — that is the whole point of the check.
pub(crate) fn validate_policy(v: &serde_json::Value) -> Result<(), String> {
    let Some(obj) = v.as_object() else {
        return Err("policy must be a JSON object".into());
    };
    let mut errs: Vec<String> = Vec::new();
    for (k, ty) in POLICY_SCHEMA {
        if let Some(child) = obj.get(*k) {
            check_ty(k, *ty, child, &mut errs);
        }
    }
    for k in obj.keys() {
        /* A leading underscore is the file's own comment channel: the
         * `sofuu policy init` profiles ship `_notes` so a human reading
         * .sofuu/policy.json sees what each line is for. Nothing consumes it,
         * so it is allowed and not checked. */
        if k.starts_with('_') {
            continue;
        }
        if !POLICY_SCHEMA.iter().any(|(known, _)| known == k) {
            errs.push(format!(
                "{k}: unknown policy section (known: {})",
                POLICY_SCHEMA.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
            ));
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs.join("; "))
    }
}

/// Parse policy documents without accepting duplicate keys at any depth.
/// Otherwise a later duplicate can silently discard an earlier deny rule.
pub(crate) fn parse_policy_strict(text: &str) -> Result<serde_json::Value, String> {
    use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
    use std::fmt;

    struct Unique(serde_json::Value);
    impl<'de> Deserialize<'de> for Unique {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = Unique;
                fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str("a JSON value with unique object keys") }
                fn visit_bool<E: Error>(self, v: bool) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_i64<E: Error>(self, v: i64) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_u64<E: Error>(self, v: u64) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_f64<E: Error>(self, v: f64) -> Result<Unique, E> {
                    serde_json::Number::from_f64(v).map(|n| Unique(n.into())).ok_or_else(|| E::custom("invalid number"))
                }
                fn visit_str<E: Error>(self, v: &str) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_string<E: Error>(self, v: String) -> Result<Unique, E> { Ok(Unique(v.into())) }
                fn visit_none<E: Error>(self) -> Result<Unique, E> { Ok(Unique(serde_json::Value::Null)) }
                fn visit_unit<E: Error>(self) -> Result<Unique, E> { Ok(Unique(serde_json::Value::Null)) }
                fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Unique, A::Error> {
                    let mut out = Vec::new();
                    while let Some(Unique(value)) = seq.next_element()? { out.push(value); }
                    Ok(Unique(out.into()))
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Unique, A::Error> {
                    let mut out = serde_json::Map::new();
                    while let Some((key, Unique(value))) = map.next_entry::<String, Unique>()? {
                        if out.contains_key(&key) { return Err(A::Error::custom(format!("duplicate policy key '{}'", key))); }
                        out.insert(key, value);
                    }
                    Ok(Unique(out.into()))
                }
            }
            d.deserialize_any(V)
        }
    }
    serde_json::from_str::<Unique>(text).map(|v| v.0).map_err(|e| e.to_string())
}

/// The fs.<key> mode and the roots it is bounded by — ONE resolver, shared by
/// the pure evaluator and `gate_fs`, so an introspection answer and an actual
/// read/write can never disagree (AUDIT-2026-10-31 P1-6: `evaluate` honoured
/// only the literal string "off", while the gate also read `false`, `true`,
/// inline arrays and unknown modes).
///
/// `workspace` adds the process cwd to the roots (the gate confines to it), so
/// the evaluator has to see it too.
fn fs_mode_and_roots(policy: &serde_json::Value, key: &str) -> (String, Vec<String>) {
    let mut roots = list_at(policy, &["fs", "roots"]);
    /* A scalar root ("fs":{"roots":"/x"}) is a plausible spelling of the same
     * intent; reading it as "no roots" would silently disable the box. */
    if roots.is_empty() {
        if let Some(single) = str_at(policy, &["fs", "roots"]) {
            if !single.trim().is_empty() {
                roots.push(single.trim().to_string());
            }
        }
    }
    let (mode, inline) = match get_path(policy, &["fs", key]) {
        /* `fs.write: false` is the shortest way to write "off", and a boolean
         * must never be read as "unset" (that would widen the policy). */
        Some(serde_json::Value::Bool(false)) => ("off".to_string(), Vec::new()),
        Some(serde_json::Value::Bool(true)) => ("any".to_string(), Vec::new()),
        Some(serde_json::Value::String(s)) => (s.trim().to_ascii_lowercase(), Vec::new()),
        Some(serde_json::Value::Array(a)) => (
            "allowlist".to_string(),
            a.iter()
                .filter_map(|v| v.as_str())
                .map(|s| s.to_string())
                .collect::<Vec<String>>(),
        ),
        _ => (
            if roots.is_empty() { "any".to_string() } else { "allowlist".to_string() },
            Vec::new(),
        ),
    };
    for r in inline {
        if !roots.contains(&r) {
            roots.push(r);
        }
    }
    (mode, roots)
}

/// Glob match with `*` (any run, including empty) and `?` (one char).
/// Boundary-anchored command prefix match: requires exact equality or a
/// whitespace argument separator so `/usr/bin/mcp` never allows
/// `/usr/bin/mcp-evil` or `/usr/bin/mcp;curl`.
fn cmd_prefix_matches(command: &str, allowed: &str) -> bool {
    let command = command.trim();
    let allowed = allowed.trim();
    if allowed.is_empty() {
        return false;
    }
    command == allowed
        || command
            .strip_prefix(allowed)
            .is_some_and(|rest| rest.starts_with(char::is_whitespace))
}

/// Normalize an HTTP request path for policy prefix checks: percent-decode
/// (two passes for double-encoding), drop query/fragment, collapse `//` and
/// `.`/`..` segments.
fn normalize_http_path(raw: &str) -> String {
    fn pct_decode(s: &str) -> String {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' && i + 2 < b.len() {
                if let (Some(hi), Some(lo)) = (hex_val(b[i + 1]), hex_val(b[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                    continue;
                }
            }
            out.push(b[i]);
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }
    fn hex_val(c: u8) -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    }
    if raw.is_empty() {
        return String::new();
    }
    let decoded = pct_decode(&pct_decode(raw));
    let no_q = decoded.split(['?', '#']).next().unwrap_or("");
    let mut segs: Vec<&str> = Vec::new();
    for seg in no_q.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                segs.pop();
            }
            s => segs.push(s),
        }
    }
    if segs.is_empty() {
        "/".to_string()
    } else {
        format!("/{}", segs.join("/"))
    }
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star: Option<usize> = None;
    let mut mark = 0usize;
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            pi += 1;
            mark = ti;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// The one matcher, exported for the hardware gate's `send`/`deny` lists, the
/// same way `norm_host` is exported for the fetch path. A policy rule must not
/// mean one thing to `evaluate` and another to the gate that enforces it —
/// a spelling difference would be an allow the evaluator reports as a deny.
#[cfg(feature = "robotics")]
pub(crate) fn glob_matches(pattern: &str, text: &str) -> bool {
    glob_match(pattern, text)
}

/// May JS see host environment variable `name` under this policy?
///
/// Deny wins over allow. An empty `env.allow` means "all not denied"; when
/// `env.allow` is non-empty only matching names are exposed. Patterns accept
/// the same `*` / `?` wildcards as the other R7 lists; on Windows names are
/// compared ASCII-case-insensitively.
#[inline(never)]
fn env_pattern_matches(pattern: &str, name: &str) -> bool {
    if cfg!(windows) {
        glob_match(&pattern.to_ascii_uppercase(), &name.to_ascii_uppercase())
    } else {
        glob_match(pattern, name)
    }
}

pub(crate) fn env_name_allowed(policy: &serde_json::Value, name: &str) -> bool {
    let deny = list_at(policy, &["env", "deny"]);
    if deny.iter().any(|p| env_pattern_matches(p, name)) {
        return false;
    }
    let allow = list_at(policy, &["env", "allow"]);
    allow.is_empty() || allow.iter().any(|p| env_pattern_matches(p, name))
}

/// Normalize a host/authority before any rule sees it — the SAME
/// normalization the evaluator applies, exported so the fetch path asks the
/// policy about the host it will actually dial (`http_client`).
pub(crate) fn norm_host(h: &str) -> String {
    // R7.1: `:port`, `user@`, a scheme:// prefix, a path suffix, and an
    // RFC-3986 [v6] literal all normalize BEFORE the suffix match — the
    // agent's JS netPolicy already did this (hostOf), so the evaluator must
    // not answer differently on a URL-shaped host.
    let mut s = h.trim().to_ascii_lowercase();
    if let Some(i) = s.find("://") {
        s = s[i + 3..].to_string();
    }
    if let Some(i) = s.find('/') {
        s.truncate(i);
    }
    if let Some(i) = s.rfind('@') {
        s = s[i + 1..].to_string();
    }
    if s.starts_with('[') {
        // [v6] literal: everything up to ']' is the host (a trailing :port
        // after the bracket is cut with it).
        if let Some(end) = s.find(']') {
            s = s[1..end].to_string();
        }
    } else if let Some(colon) = s.rfind(':') {
        // Bare-host name/port: strip the port only when the tail is digits
        // (a name may itself contain no ':', so this is safe either way).
        let tail = &s[colon + 1..];
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) {
            s.truncate(colon);
        }
    }
    if s.ends_with('.') {
        s.pop();
    }
    s
}

fn host_matches(pattern: &str, host: &str) -> bool {
    let pat = norm_host(pattern);
    let h = norm_host(host);
    if pat.is_empty() || h.is_empty() {
        return false;
    }
    /* Suffix-anchored semantics shared with the agent's netPolicy:
     * "*.example.com" matches example.com and a.example.com, never
     * a.example.com.attacker.io; a bare domain matches itself and its
     * subdomains. */
    if let Some(rest) = pat.strip_prefix("*.") {
        h == rest || h.ends_with(&format!(".{rest}"))
    } else if pat.contains('*') || pat.contains('?') {
        glob_match(&pat, &h)
    } else {
        h == pat || h.ends_with(&format!(".{pat}"))
    }
}

fn path_under(path: &str, root: &str) -> bool {
    let p = path.trim_end_matches('/');
    let r = root.trim_end_matches('/');
    if r.is_empty() {
        return path.starts_with('/');
    }
    p == r || (p.starts_with(r) && p.as_bytes().get(r.len()) == Some(&b'/'))
}

fn decision(kind: &str, rule: &str, reason: &str) -> serde_json::Value {
    serde_json::json!({
        "decision": kind,
        "rule": rule,
        "reason": reason,
    })
}

/// Non-throwing boundary wrapper over `evaluate()` (Choke Point 2).
/// `deny` -> `Outcome::Denied`, `ask` without receipt -> `Outcome::Denied`
/// with `escalation_required: true`, `allow` -> `Outcome::Ok`.
/// Unknown/unparseable decisions fail closed to `Outcome::Denied`.
pub fn evaluate_boundary(
    req: &serde_json::Value,
    policy: &serde_json::Value,
    side_effect: crate::rt::boundary::SideEffectClass,
    has_receipt: bool,
) -> crate::rt::boundary::BoundaryEnvelope {
    use crate::rt::boundary::{BoundaryEnvelope, Outcome, RecoveryAction};
    let d = evaluate(req, policy);
    let decision_str = d.get("decision").and_then(|v| v.as_str()).unwrap_or("deny");
    let rule = d.get("rule").and_then(|v| v.as_str()).unwrap_or("R7/unknown");
    let reason = d.get("reason").and_then(|v| v.as_str()).unwrap_or("denied by policy");
    match decision_str {
        "allow" => BoundaryEnvelope::ok(side_effect, Some(d)),
        "ask" if has_receipt => BoundaryEnvelope::ok(side_effect, Some(d)),
        "ask" => {
            let mut env = BoundaryEnvelope::error(
                Outcome::Denied,
                side_effect,
                "E_POLICY_DENIED",
                reason,
            );
            env.escalation_required = true;
            env.recovery = RecoveryAction::Escalate;
            env.rule = Some(rule.to_string());
            env
        }
        _ => {
            let mut env = BoundaryEnvelope::error(
                Outcome::Denied,
                side_effect,
                "E_POLICY_DENIED",
                reason,
            );
            env.rule = Some(rule.to_string());
            env
        }
    }
}

/// The evaluator. `req.op` is one of tool.run | shell.run | fs.read |
/// fs.write | net.fetch | mcp.connect. Unknown ops are allowed (the
/// evaluator is a floor, not a gate on unmodeled operations).
pub fn evaluate(req: &serde_json::Value, policy: &serde_json::Value) -> serde_json::Value {
    let op = req.get("op").and_then(|v| v.as_str()).unwrap_or("");
    let tool = req.get("tool").and_then(|v| v.as_str()).unwrap_or("");
    let path = req.get("path").and_then(|v| v.as_str()).unwrap_or("");
    let command = req.get("command").and_then(|v| v.as_str()).unwrap_or("");
    let host = req.get("host").and_then(|v| v.as_str()).unwrap_or("");
    let server = req.get("server").and_then(|v| v.as_str()).unwrap_or("");
    /* Set when a rule that can only be judged per call was skipped because
     * the caller asked a tool-level question (an inventory row, H-01). */
    let mut conditional = false;

    /* ── HTTP management scopes (M4.5): explicit R7 gates for the session,
     * tool and approval management routes. `http.<scope>: "allow"|"deny"`;
     * with `http.strictScopes: true` an absent key fails closed. ── */
    if op == "http.sessions" || op == "http.tools" || op == "http.approvals" {
        let key = op.trim_start_matches("http.");
        let strict = bool_at(policy, &["http", "strictScopes"]) == Some(true);
        match str_at(policy, &["http", key]) {
            Some("allow") => {
                return decision("allow", "R7.6/http.scope", &format!("{op} is allowed by policy"))
            }
            Some("deny") => {
                return decision("deny", "R7.6/http.scope", &format!("{op} is denied by policy"))
            }
            _ => {
                if strict {
                    return decision(
                        "deny",
                        "R7.6/http.scope",
                        &format!("{op} is fail-closed (set http.{key}: \"allow\")"),
                    );
                }
                return decision(
                    "allow",
                    "R7.6/http.scope",
                    &format!("{op} uses the legacy default (set http.strictScopes: true to fail closed)"),
                );
            }
        }
    }

    /* ── tools ─────────────────────────────────────────────────── */
    if op == "tool.run" && !tool.is_empty() {
        let deny = list_at(policy, &["tools", "deny"]);
        if deny.iter().any(|d| d == tool || glob_match(d, tool)) {
            return decision(
                "deny",
                "R7.6/tools.deny",
                &format!("tool '{tool}' is denied by policy"),
            );
        }
        let allow = list_at(policy, &["tools", "allow"]);
        if !allow.is_empty() && !allow.iter().any(|a| a == tool || glob_match(a, tool)) {
            return decision(
                "deny",
                "R7.6/tools.allow",
                &format!("tool '{tool}' is not in tools.allow"),
            );
        }
    }

    /* ── environment (M0.8: process.env reads) ─────────────────── */
    if op == "env.read" {
        let name = req
            .get("name")
            .or_else(|| req.get("key"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !name.is_empty() {
            let deny = list_at(policy, &["env", "deny"]);
            if deny.iter().any(|p| env_pattern_matches(p, name)) {
                return decision(
                    "deny",
                    "R7.6/env.deny",
                    &format!("environment variable '{name}' is denied by policy"),
                );
            }
            let allow = list_at(policy, &["env", "allow"]);
            if !allow.is_empty() && !allow.iter().any(|p| env_pattern_matches(p, name)) {
                return decision(
                    "deny",
                    "R7.6/env.allow",
                    &format!("environment variable '{name}' is not in env.allow"),
                );
            }
        }
    }

    /* ── shell (also reached through the bash tool) ─────────────── */
    if op == "shell.run" || (op == "tool.run" && tool == "bash") {
        if bool_at(policy, &["shell", "enabled"]) == Some(false) {
            return decision(
                "deny",
                "R7.6/shell.enabled",
                "shell execution is disabled by policy",
            );
        }
        /* R7.6/shell.deny (R7.P3): the default profile's destructive-command
         * list. Full-command globs; allow is consulted only after deny, so a
         * deny cannot be re-enabled by a broader allow. Best-effort by
         * design — a pattern matches the command STRING, not a parsed shell,
         * which is why shell.enabled is the real switch. */
        let deny = list_at(policy, &["shell", "deny"]);
        if !deny.is_empty() {
            let inventory = op == "tool.run" && command.trim().is_empty();
            if !inventory && deny.iter().any(|p| glob_match(p, command)) {
                return decision(
                    "deny",
                    "R7.6/shell.deny",
                    &format!("command matches a shell.deny pattern: {command}"),
                );
            }
            if inventory {
                conditional = true;
            }
        }
        let allow = list_at(policy, &["shell", "allow"]);
        if !allow.is_empty() {
            /* `tool.run` for bash with NO command is the inventory question
             * sofuu.tools.list() asks (H-01: the listing and the executor
             * must consult one evaluator and never disagree). A command-
             * scoped rule cannot be answered for a command the caller never
             * supplied, so the row is reported conditional instead of denying
             * a command that may never run. shell.run — and every real
             * execution — always carries the command, so the rule is never
             * skipped on a call. */
            let inventory = op == "tool.run" && command.trim().is_empty();
            let ok = inventory || allow.iter().any(|p| glob_match(p, command));
            if !ok {
                return decision(
                    "deny",
                    "R7.6/shell.allow",
                    "command does not match shell.allow",
                );
            }
            if inventory {
                conditional = true;
            }
        }
    }

    /* ── filesystem ────────────────────────────────────────────── */
    /* AUDIT-2026-10-31 P1-6: the mode comes from the SAME resolver the
     * filesystem gate uses, so `evaluate` cannot answer "allow" for a
     * `fs.write: false` (or an inline allowlist, or a misspelt mode) that
     * `gate_fs` refuses. */
    if op == "fs.read" || op == "fs.write" {
        let key = if op == "fs.write" { "write" } else { "read" };
        let rule = if op == "fs.write" { "R7.6/fs.write" } else { "R7.6/fs.read" };
        let (mode, mut roots) = fs_mode_and_roots(policy, key);
        match mode.as_str() {
            "" | "any" | "all" | "on" => {}
            "off" | "none" | "deny" => {
                return decision(
                    "deny",
                    rule,
                    &format!("filesystem {key}s are disabled by policy"),
                )
            }
            "workspace" => {
                /* The gate confines to fs.roots OR the process cwd. */
                if let Ok(cwd) = std::env::current_dir() {
                    let c = std::fs::canonicalize(&cwd).unwrap_or(cwd);
                    let c = c.to_string_lossy().to_string();
                    if !roots.contains(&c) {
                        roots.push(c);
                    }
                }
            }
            "allowlist" | "allow-list" | "explicit" | "roots" => {}
            /* Fail closed: a typo in a security setting must never widen it
             * (the same reading `gate_fs` takes). */
            other => {
                return decision(
                    "deny",
                    rule,
                    &format!(
                        "unknown fs.{key} mode '{other}' (expected off|workspace|allowlist|any)"
                    ),
                )
            }
        }
        if !roots.is_empty() {
            let inside = !path.is_empty() && roots.iter().any(|r| path_under(path, r));
            if !inside {
                return decision(
                    "deny",
                    "R7.6/fs.roots",
                    "path is outside every fs.roots entry",
                );
            }
        }
    }

    /* ── inbound HTTP (serve routes; H1) ───────────────────────── */
    let norm_path = normalize_http_path(path);
    if op == "http.request" && !norm_path.is_empty() {
        let deny = list_at(policy, &["http", "deny"]);
        if deny.iter().any(|p| {
            let dp = normalize_http_path(p.as_str());
            norm_path.starts_with(dp.as_str())
        }) {
            return decision(
                "deny",
                "R7.6/http.deny",
                &format!("route '{path}' is denied by policy"),
            );
        }
    }

    /* ── network ───────────────────────────────────────────────── */
    /* R7.1/net.enabled (R7.P3): the `--no-net` switch and the offline
     * profile. Checked before allow/deny so `net.allow` cannot widen it —
     * a policy that says "no network" means no network. */
    if op == "net.fetch" && bool_at(policy, &["net", "enabled"]) == Some(false) {
        return decision(
            "deny",
            "R7.1/net.enabled",
            "outbound network is disabled by policy",
        );
    }
    /* AUDIT-2026-10-31 P1-6: the two rules below decide by host, so a
     * net.fetch request that carries NO host used to fall through to
     * R7/default and answer "allow". The audit's
     * `{op:'net.fetch', target:'example.com'}` (a field the evaluator never
     * reads) therefore reported allow while the real fetch was denied. When
     * the policy actually has network rules, an unanswerable request is
     * refused instead of waved through. */
    if op == "net.fetch" && host.is_empty() && has_net_rules(policy) {
        return decision(
            "deny",
            "R7.1/net.host-required",
            "net.fetch needs a 'host' to be judged against net.allow/net.deny; \
             the request supplied none, so it cannot be allowed",
        );
    }
    /* net.ssrf / net.allow_private refuse internal targets by RESOLVED
     * address at fetch time. The evaluator is pure, but an IP literal (or a
     * loopback alias) needs no resolver, and that is exactly the question
     * `{host:'169.254.169.254'}` asks. */
    if op == "net.fetch" && !host.is_empty() && net_ssrf(policy) {
        if let Some(ip) = parse_ip_literal(host) {
            if let Some(class) = ip_internal_class(ip) {
                /* JR-090: name the class, and let net.allow_loopback exempt
                 * loopback ONLY — a metadata endpoint stays refused. */
                let loopback = class == "loopback";
                if !(loopback && loopback_allowed(policy)) {
                    return decision(
                        "deny",
                        "R7.1/net.ssrf",
                        &format!("host '{host}' is a {class} address and net.ssrf is on"),
                    );
                }
            }
        }
    }
    if op == "net.fetch" && !host.is_empty() {
        let deny = list_at(policy, &["net", "deny"]);
        if deny.iter().any(|p| host_matches(p, host)) {
            return decision(
                "deny",
                "R7.1/net.deny",
                &format!("host '{host}' is denied by policy"),
            );
        }
        let allow = list_at(policy, &["net", "allow"]);
        if !allow.is_empty() && !allow.iter().any(|p| host_matches(p, host)) {
            return decision(
                "deny",
                "R7.1/net.allow",
                &format!("host '{host}' is not in net.allow"),
            );
        }
    }

    /* ── MCP trust boundary ────────────────────────────────────── */
    if op == "mcp.connect" {
        let allow_arr = policy
            .get("mcp")
            .and_then(|v| v.get("servers"))
            .and_then(|v| v.get("allow"))
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        if !allow_arr.is_empty() {
            let requested = if !server.is_empty() { server } else { command };
            let ok = allow_arr.iter().any(|entry| {
                if let Some(a) = entry.as_str() {
                    return a == requested
                        || glob_match(a, requested)
                        || (!command.is_empty() && cmd_prefix_matches(command, a));
                }
                if let Some(obj) = entry.as_object() {
                    if let Some(name) = obj.get("name").and_then(|v| v.as_str()) {
                        if name != server {
                            return false;
                        }
                    }
                    if let Some(path) = obj.get("path").and_then(|v| v.as_str()) {
                        if resolve_mcp_binary(command.split_whitespace().next().unwrap_or(""))
                            .is_none_or(|p| p.to_string_lossy() != path)
                        {
                            return false;
                        }
                    }
                    if let Some(hash) = obj.get("sha256").and_then(|v| v.as_str()) {
                        if !hash.is_empty() {
                            let got = resolve_mcp_binary(command.split_whitespace().next().unwrap_or(""))
                                .and_then(|p| crate::rt::wal::sha256_file(&p.to_string_lossy()));
                            if !got.is_some_and(|h| h.eq_ignore_ascii_case(hash)) {
                                return false;
                            }
                        }
                    }
                    return true;
                }
                false
            });
            if !ok {
                return decision(
                    "deny",
                    "R7.7/mcp.allow",
                    "MCP server is not in mcp.servers.allow",
                );
            }
        }
    }

    /* Approval mode (S5, 2026-10-23): 'always' asks for every tool call;
     * 'never' runs without prompting (denies above still win);
     * 'per-run' is the default gate the drivers already implement. */
    if op == "tool.run" {
        match str_at(policy, &["approval", "mode"]) {
            Some("always") => {
                return decision("ask", "R7.4/approval.mode", "approval.mode is 'always'")
            }
            Some("never") => {
                return decision(
                    "allow",
                    "R7.4/approval.mode",
                    "approval.mode is 'never'",
                )
            }
            _ => {}
        }
    }

    /* ── hardware (PLAN-DRONES-MAVLINK §4.3) ────────────────────────
     * evaluate/enforcement parity, the P1-6 lesson applied to a wire: the
     * SAME resolver (`mavlink_gate::gate_send`) answers this question and
     * judges the frame on the send path. Time-dependent rules (GPS freshness,
     * rate limits, approvals) answer as they would on a link that has received
     * no telemetry yet — pass `state` in the request to ask about a specific
     * live situation instead of guessing at one. */
    if op == "hardware.send" {
        #[cfg(not(feature = "robotics"))]
        {
            let _ = (policy, req);
            return decision(
                "deny",
                "E_CAPABILITY",
                "preview robotics module is not compiled into this build; rebuild with --features robotics",
            );
        }
        #[cfg(feature = "robotics")]
        {
            let hp = crate::rt::mavlink_gate::HardwarePolicy::from_policy(policy);
            let device = req.get("device").and_then(|v| v.as_str()).unwrap_or("");
            let mut core = crate::rt::mavlink_link::LinkCore::new(device, hp);
            if let Some(st) = req.get("state") {
                if let Some(fix) = st.get("gps_fix_type").and_then(|v| v.as_u64()) {
                    core.state.gps_fix_type = fix as u8;
                }
                if let Some(hdop) = st.get("gps_hdop").and_then(|v| v.as_f64()) {
                    core.state.gps_hdop = Some(hdop as f32);
                }
                if st.get("gps_age_ms").and_then(|v| v.as_u64()).is_some() {
                    core.state.last_gps_ms = Some(0);
                }
                if let Some(home) = st.get("home").and_then(|v| v.as_array()) {
                    if home.len() == 2 {
                        if let (Some(la), Some(lo)) = (home[0].as_f64(), home[1].as_f64()) {
                            core.state.home = Some((la, lo));
                        }
                    }
                }
            }
            let built = if let Some(msg) = req.get("message").and_then(|v| v.as_str()) {
                let mut obj = req.clone();
                if let Some(o) = obj.as_object_mut() {
                    o.insert("type".into(), serde_json::Value::String(msg.to_string()));
                }
                crate::rt::mavlink_link::frame_from_json(&core, &obj)
            } else {
                Err("hardware.send needs a `message`".to_string())
            };
            return match built {
                Ok(frame) => {
                    let v = crate::rt::mavlink_gate::gate_send(
                        &core.policy,
                        &mut core.state,
                        &crate::rt::mavlink_gate::SendRequest { device, frame: &frame },
                        0,
                        req.get("approved").and_then(|x| x.as_bool()).unwrap_or(false),
                    );
                    let reason: &str = if v.allowed {
                        "the hardware gate allows this frame"
                    } else {
                        v.reason.as_str()
                    };
                    decision(if v.allowed { "allow" } else { "deny" }, v.rule, reason)
                }
                Err(e) => decision("deny", "R-HW/badRequest", &e),
            };
        }
    }

    let mut out = decision("allow", "R7/default", "no policy rule denies this operation");
    if conditional {
        if let Some(obj) = out.as_object_mut() {
            obj.insert("conditional".into(), serde_json::Value::Bool(true));
        }
    }
    out
}

/// Merge `src` over `dst`: objects recurse, every `deny` array unions, and
/// any other leaf is replaced by the higher layer (project over user).
fn merge(dst: &mut serde_json::Value, src: &serde_json::Value) {
    match (dst, src) {
        (serde_json::Value::Object(d), serde_json::Value::Object(s)) => {
            for (k, v) in s {
                if k == "deny" {
                    if let Some(existing) = d.get_mut(k) {
                        if let Some(existing) = existing.as_array_mut() {
                            if let Some(new) = v.as_array() {
                                for item in new {
                                    if !existing.contains(item) {
                                        existing.push(item.clone());
                                    }
                                }
                            }
                            continue;
                        }
                    }
                }
                match d.get_mut(k) {
                    Some(slot) if slot.is_object() && v.is_object() => merge(slot, v),
                    Some(slot) => *slot = v.clone(),
                    None => {
                        d.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (d, s) => *d = s.clone(),
    }
}

fn merge_layers(layers: &[serde_json::Value]) -> serde_json::Value {
    let mut out = serde_json::json!({});
    for layer in layers {
        merge(&mut out, layer);
    }
    out
}

/// Validate one policy document against the runtime's schema without a live
/// runtime (hosts use this to fail closed at startup, before any worker is
/// created). Same validator `sofuu.policy.set` runs.
pub fn validate_policy_document(v: &serde_json::Value) -> Result<(), String> {
    validate_policy(v)
}

/// Install an already-validated policy document into a runtime through the
/// same `sofuu.policy.set` validator every CLI command uses.
pub fn install_document(
    rt: &sofuu_ffi::SofuuRuntime,
    doc: &serde_json::Value,
) -> Result<(), String> {
    if !doc.is_object() {
        return Err("policy must be a JSON object".to_string());
    }
    /* The interactive emulator creates its JS runtime on the GPU worker
     * thread, after the CLI installed the policy on the main thread's
     * runtime. Remember the document so the worker installs the same floor. */
    if let Ok(mut slot) = remembered().lock() {
        *slot = Some(doc.clone());
    }
    let json = serde_json::to_string(doc).map_err(|e| e.to_string())?;
    let code = format!(
        "var __p = sofuu.policy.set({json}); var __o = JSON.parse(__p); if (!__o.ok) throw new Error(__o.error || 'invalid policy');"
    );
    if rt.eval_string(&code, "<policy>") != 0 {
        return Err("policy rejected by the runtime parser".to_string());
    }
    Ok(())
}

fn remembered() -> &'static std::sync::Mutex<Option<serde_json::Value>> {
    static REMEMBERED: std::sync::OnceLock<std::sync::Mutex<Option<serde_json::Value>>> =
        std::sync::OnceLock::new();
    REMEMBERED.get_or_init(|| std::sync::Mutex::new(None))
}

/// Install the policy document most recently installed in this process.
/// The interactive emulator's worker runtime calls this before evaluating the
/// app so `--policy` / `SOFUU_POLICY` / layered disk policy covers host tools
/// and `fetch`, not just the main thread.
pub fn install_remembered(rt: &sofuu_ffi::SofuuRuntime) -> Result<(), String> {
    let doc = remembered()
        .lock()
        .ok()
        .and_then(|slot| slot.clone());
    if let Some(doc) = doc {
        install_document(rt, &doc)?;
    }
    Ok(())
}

/// Read and validate one policy file, then install it. Fail closed.
pub fn install_file(rt: &sofuu_ffi::SofuuRuntime, path: &str) -> Result<(), String> {
    let doc = read_policy_file(Path::new(path))?;
    install_document(rt, &doc).map_err(|e| format!("[E_POLICY_DENIED] --policy {path}: {e}"))
}

const MAX_POLICY_BYTES: u64 = 1024 * 1024;

pub fn read_policy_file(path: &Path) -> Result<serde_json::Value, String> {
    read_policy_layer(path, false, false)?
        .ok_or_else(|| format!("[E_POLICY_DENIED] {}: policy missing", path.display()))
}

fn read_policy_layer(
    path: &Path,
    optional: bool,
    strict: bool,
) -> Result<Option<serde_json::Value>, String> {
    use std::io::{ErrorKind, Read};
    let denied = |reason: &str| format!("[E_POLICY_DENIED] {}: {reason}", path.display());
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // A path can be replaced between lookup and open. Opening a FIFO
        // must not wait for a writer even in that case.
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = match options.open(path) {
        Ok(file) => file,
        Err(e) if optional && e.kind() == ErrorKind::NotFound => {
            match std::fs::symlink_metadata(path) {
                Err(probe) if probe.kind() == ErrorKind::NotFound => return Ok(None),
                _ => return Err(denied(&e.to_string())),
            }
        }
        Err(e) => return Err(denied(&e.to_string())),
    };
    let meta = file.metadata().map_err(|e| denied(&e.to_string()))?;
    if !meta.is_file() {
        return Err(denied("policy must be a regular file"));
    }
    if let Some(fault) = crate::rt::fault_inject::take_boundary("policy.corrupt") {
        return Err(denied(&fault.message));
    }
    let too_large = || denied(&format!("policy exceeds {MAX_POLICY_BYTES} bytes"));
    if meta.len() > MAX_POLICY_BYTES {
        return Err(too_large());
    }
    let mut raw = Vec::new();
    file.take(MAX_POLICY_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|e| denied(&e.to_string()))?;
    if raw.len() as u64 > MAX_POLICY_BYTES {
        return Err(too_large());
    }
    let text = std::str::from_utf8(&raw).map_err(|e| denied(&format!("not valid UTF-8: {e}")))?;
    let doc: serde_json::Value = if strict {
        parse_policy_strict(text)
    } else {
        serde_json::from_str(text).map_err(|e| e.to_string())
    }
    .map_err(|e| denied(&format!("not valid JSON: {e}")))?;
    if !doc.is_object() {
        return Err(denied("policy must be a JSON object"));
    }
    validate_policy(&doc).map_err(|e| denied(&e))?;
    Ok(Some(doc))
}

/// The layered policy from disk — `~/.sofuu/policy.json`, then
/// `<cwd>/.sofuu/policy.json` (project wins; deny arrays union) — WITHOUT
/// installing it. The CLI audit needs the effective document without a live
/// JS context; `sofuu.policy.load()` is the runtime counterpart and uses the
/// same merge.
///
/// An invalid file is an ERROR, not a skipped layer: a policy the operator
/// thinks they wrote but that silently does not apply is worse than a hard
/// stop.
pub fn layered_policy_from_disk() -> Result<serde_json::Value, String> {
    let user = std::env::var("HOME")
        .ok()
        .map(|home| std::path::PathBuf::from(home).join(".sofuu/policy.json"));
    let project = std::env::current_dir()
        .ok()
        .map(|cwd| cwd.join(".sofuu/policy.json"));
    layered_policy_from_paths(user, project)
}

/// Kaze additionally rejects duplicate keys before merging policy layers.
pub(crate) fn layered_kaze_policy_from_disk() -> Result<serde_json::Value, String> {
    let user = std::env::var("HOME").ok().map(|home| PathBuf::from(home).join(".sofuu/policy.json"));
    let project = std::env::current_dir().ok().map(|cwd| cwd.join(".sofuu/policy.json"));
    layered_policy_from_paths_inner(user, project, true)
}

/// The testable half of layered_policy_from_disk: merge the layers found at the
/// given paths, in user-then-project order.
///
/// A file that exists but cannot be parsed is an error naming the file and the
/// reason, never a silently skipped layer (AUDIT-2026-11-08 KZ-051/KZ-052).
pub fn layered_policy_from_paths(
    user: Option<std::path::PathBuf>,
    project: Option<std::path::PathBuf>,
) -> Result<serde_json::Value, String> {
    layered_policy_from_paths_inner(user, project, false)
}

fn layered_policy_from_paths_inner(
    user: Option<std::path::PathBuf>,
    project: Option<std::path::PathBuf>,
    strict: bool,
) -> Result<serde_json::Value, String> {
    let mut layers: Vec<serde_json::Value> = Vec::new();
    let mut paths: Vec<(&str, std::path::PathBuf)> = Vec::new();
    if let Some(p) = user {
        paths.push(("user", p));
    }
    if let Some(p) = project {
        paths.push(("project", p));
    }
    for (label, path) in paths {
        if let Some(v) = read_policy_layer(&path, true, strict)
            .map_err(|e| format!("{label} policy: {e}"))?
        {
            layers.push(v);
        }
    }
    Ok(merge_layers(&layers))
}

/* ── JS surface ────────────────────────────────────────────────────── */

unsafe fn read_json_arg(ctx: *mut JSContext, argc: c_int, argv: *const JSValueConst) -> Option<String> {
    read_json_arg_at(ctx, 0, argc, argv)
}

unsafe fn read_json_arg_at(
    ctx: *mut JSContext,
    idx: usize,
    argc: c_int,
    argv: *const JSValueConst,
) -> Option<String> {
    // argv is only valid for argc elements. A JS caller may pass nothing, so
    // reading argv[0] when argc is 0 would read whatever the frame happens to
    // hold and hand it to the parser as if it were the caller's argument.
    if argc < 1 || argv.is_null() || (idx as c_int) >= argc {
        return None;
    }
    let arg = *argv.add(idx);
    let v = arg;
    if qjs::is_object(v) {
        let js = qjs::JS_JSONStringify(ctx, v, qjs::sofuu_js_undefined(), qjs::sofuu_js_undefined());
        if qjs::is_exception(js) || qjs::is_undefined(js) {
            qjs::sofuu_js_free_value(ctx, js);
            return None;
        }
        let p = qjs::sofuu_js_to_cstring(ctx, js);
        let out = if p.is_null() {
            None
        } else {
            let s = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, p);
            Some(s)
        };
        qjs::sofuu_js_free_value(ctx, js);
        out
    } else {
        let p = qjs::sofuu_js_to_cstring(ctx, v);
        if p.is_null() {
            return None;
        }
        let s = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
        qjs::sofuu_js_free_cstring(ctx, p);
        Some(s)
    }
}

/// The effective policy document (per runtime, stored on the global).
pub(crate) unsafe fn policy_json(ctx: *mut JSContext) -> serde_json::Value {
    let global = qjs::sofuu_js_get_global_object(ctx);
    let v = qjs::sofuu_js_get_property_str(ctx, global, c"__sofuu_policy_json".as_ptr());
    let mut out = serde_json::json!({});
    if qjs::sofuu_js_is_string(v) != 0 {
        let p = qjs::sofuu_js_to_cstring(ctx, v);
        if !p.is_null() {
            let s = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
            qjs::sofuu_js_free_cstring(ctx, p);
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&s) {
                if parsed.is_object() {
                    out = parsed;
                }
            }
        }
    }
    qjs::sofuu_js_free_value(ctx, v);
    qjs::sofuu_js_free_value(ctx, global);
    out
}

unsafe fn install_policy(ctx: *mut JSContext, policy: &serde_json::Value) {
    let text = serde_json::to_string(policy).unwrap_or_else(|_| "{}".into());
    let cs = json_str(&text);
    let val = qjs::sofuu_js_new_string(ctx, cs.as_ptr());
    let global = qjs::sofuu_js_get_global_object(ctx);
    qjs::sofuu_js_set_property_str(ctx, global, c"__sofuu_policy_json".as_ptr(), val);
    qjs::sofuu_js_free_value(ctx, global);
    /* M0.8: process.env is a policy-filtered snapshot of the host env; any
     * policy install/clear/load refreshes it before JS can read it again. */
    crate::modules::process::refresh_process_env(ctx);
}

unsafe extern "C" fn js_policy_set(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::JS_ThrowTypeError(ctx, c"policy.set: policy object or JSON required".as_ptr());
    }
    let Some(raw) = read_json_arg(ctx, argc, argv) else {
        let msg = qjs::sofuu_js_new_string(ctx, c"{\"ok\":false,\"error\":\"policy is not serializable\"}".as_ptr());
        return msg;
    };
    match serde_json::from_str::<serde_json::Value>(&raw) {
        Ok(v) if v.is_object() => match validate_policy(&v) {
            Ok(()) => {
                install_policy(ctx, &v);
                qjs::sofuu_js_new_string(ctx, c"{\"ok\":true}".as_ptr())
            }
            /* AUDIT-2026-10-31 P1-15: a schema error is a refusal, not a
             * no-op — the previous policy stays installed and the caller is
             * told why (the R7 contract: "invalid leaves the previous
             * policy; fail closed"). */
            Err(e) => policy_error(ctx, &e),
        },
        Ok(_) => qjs::sofuu_js_new_string(ctx, c"{\"ok\":false,\"error\":\"policy must be a JSON object\"}".as_ptr()),
        Err(e) => policy_error(ctx, &e.to_string()),
    }
}

unsafe fn policy_error(ctx: *mut JSContext, msg: &str) -> JSValue {
    let payload = serde_json::json!({ "ok": false, "error": msg });
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{\"ok\":false}".into());
    let cs = json_str(&text);
    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
}

unsafe extern "C" fn js_policy_get(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let text = serde_json::to_string(&policy_json(ctx)).unwrap_or_else(|_| "{}".into());
    let cs = json_str(&text);
    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
}

unsafe extern "C" fn js_policy_clear(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    install_policy(ctx, &serde_json::json!({}));
    qjs::sofuu_js_undefined()
}

/// `policy.explain(request)` — the same decision as `evaluate`, plus a
/// one-line human explanation. For debugging denials without guessing which
/// rule fired.
unsafe extern "C" fn js_policy_explain(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let result = js_policy_evaluate(ctx, _this, argc, argv);
    if qjs::sofuu_js_is_string(result) == 0 {
        return result;
    }
    let p = qjs::sofuu_js_to_cstring(ctx, result);
    if p.is_null() {
        return result;
    }
    let raw = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, p);
    qjs::sofuu_js_free_value(ctx, result);
    let mut v: serde_json::Value = serde_json::from_str(&raw)
        .unwrap_or_else(|_| serde_json::json!({"decision":"deny","rule":"R7/invalid-request"}));
    let decision = v.get("decision").and_then(|x| x.as_str()).unwrap_or("deny");
    let rule = v.get("rule").and_then(|x| x.as_str()).unwrap_or("R7/unknown");
    let reason = v.get("reason").and_then(|x| x.as_str()).unwrap_or("");
    let explanation = format!("{decision} [{rule}] {reason}");
    if let Some(obj) = v.as_object_mut() {
        obj.insert(
            "explanation".into(),
            serde_json::Value::String(explanation),
        );
    }
    let text = serde_json::to_string(&v).unwrap_or_else(|_| "{}".into());
    let cs = json_str(&text);
    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
}

/// Resolve one secret name against the effective policy.
///
/// `Ok(Some(v))` — the value. `Ok(None)` — the source answered and the name
/// is not set. `Err(denied)` — the SOURCE could not be consulted at all: an
/// unsupported source, a missing/unreadable/malformed secrets file. Those
/// are different failures and a caller must be able to tell them apart: the
/// old path answered "not set" for all of them, so an operator chasing a
/// missing key was pointed at the wrong cause.
fn resolve_secret(policy: &serde_json::Value, name: &str) -> Result<Option<String>, PolicyDenied> {
    let source = str_at(policy, &["secrets", "source"]).unwrap_or("env");
    match source {
        "env" => Ok(std::env::var(name).ok()),
        "file" => {
            let path = str_at(policy, &["secrets", "file"]).unwrap_or("");
            if path.is_empty() {
                return Err(PolicyDenied::new(
                    "E_CONFIG",
                    "R7.5/secrets.file",
                    "secrets.source is 'file' but secrets.file is not set".to_string(),
                ));
            }
            let raw = std::fs::read_to_string(path).map_err(|e| {
                PolicyDenied::new(
                    "E_IO",
                    "R7.5/secrets.file",
                    format!("cannot read secrets.file '{path}': {e}"),
                )
            })?;
            let v: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
                PolicyDenied::new(
                    "E_CONFIG",
                    "R7.5/secrets.file",
                    format!("secrets.file '{path}' is not valid JSON: {e}"),
                )
            })?;
            Ok(v.get(name).and_then(|x| x.as_str()).map(|s| s.to_string()))
        }
        other => Err(PolicyDenied::new(
            "E_CAP_MISSING",
            "R7.5/secrets.source",
            format!(
                "secrets.source '{other}' is not available in this runtime (supported: env, file)"
            ),
        )),
    }
}

/// `policy.secret(name)` — resolve a secret at CALL time (R7.5).
///
/// Sources (`policy.secrets.source`):
///   * `env`  (default) — the process environment
///   * `file` — a JSON object at `policy.secrets.file`, re-read per call so a
///     rotated file is picked up without restarting
///
/// The return value is a plain JS string the caller passes to the consumer
/// (e.g. an MCP child's env). Nothing here logs it, and configs carry only
/// the NAME, never the value.
unsafe extern "C" fn js_policy_secret(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        return qjs::JS_ThrowTypeError(ctx, c"policy.secret: name required".as_ptr());
    }
    let p = qjs::sofuu_js_to_cstring(ctx, *argv);
    if p.is_null() {
        return qjs::sofuu_js_exception();
    }
    let name = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, p);
    if name.trim().is_empty() {
        return qjs::JS_ThrowTypeError(ctx, c"policy.secret: name is empty".as_ptr());
    }
    let policy = policy_json(ctx);
    let source = str_at(&policy, &["secrets", "source"]).unwrap_or("env");
    match resolve_secret(&policy, &name) {
        Ok(Some(v)) => {
            let cs = CString::new(v).unwrap_or_default();
            qjs::sofuu_js_new_string(ctx, cs.as_ptr())
        }
        /* The secret really is absent — the documented "not set" refusal. */
        Ok(None) => {
            let msg = format!("policy.secret: '{name}' is not set (secrets.source={source})");
            let cm = json_str(&msg);
            qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), cm.as_ptr())
        }
        Err(denied) => throw_denied(ctx, &denied),
    }
}

/// `fs.roots` from the active policy (used for MCP `roots/list`).
pub(crate) unsafe fn fs_roots(ctx: *mut JSContext) -> Vec<String> {
    list_at(&policy_json(ctx), &["fs", "roots"])
}

unsafe extern "C" fn js_policy_evaluate(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    if argc < 1 {
        let cs = json_str("{\"decision\":\"deny\",\"rule\":\"R7/invalid-request\",\"reason\":\"no request\"}");
        return qjs::sofuu_js_new_string(ctx, cs.as_ptr());
    }
    let Some(raw) = read_json_arg(ctx, argc, argv) else {
        let cs = json_str("{\"decision\":\"deny\",\"rule\":\"R7/invalid-request\",\"reason\":\"request is not serializable\"}");
        return qjs::sofuu_js_new_string(ctx, cs.as_ptr());
    };
    let req = match serde_json::from_str::<serde_json::Value>(&raw) {
        Ok(v) if v.is_object() => v,
        _ => {
            let cs = json_str("{\"decision\":\"deny\",\"rule\":\"R7/invalid-request\",\"reason\":\"request must be a JSON object\"}");
            return qjs::sofuu_js_new_string(ctx, cs.as_ptr());
        }
    };
    /* An optional second argument evaluates `req` against a caller-supplied
     * policy document instead of the runtime's installed one (per-tenant
     * policies). An unparseable override fails closed. */
    let policy = if argc >= 2 {
        match read_json_arg_at(ctx, 1, argc, argv)
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        {
            Some(v) if v.is_object() => v,
            _ => {
                let cs = json_str("{\"decision\":\"deny\",\"rule\":\"R7/bad-policy\",\"reason\":\"policy override is not a JSON object\"}");
                return qjs::sofuu_js_new_string(ctx, cs.as_ptr());
            }
        }
    } else {
        policy_json(ctx)
    };
    let result = evaluate(&req, &policy);
    let text = serde_json::to_string(&result).unwrap_or_else(|_| "{\"decision\":\"deny\",\"rule\":\"R7/internal\"}".into());
    let cs = json_str(&text);
    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
}

unsafe extern "C" fn js_policy_load(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let mut layers: Vec<serde_json::Value> = Vec::new();
    let mut sources: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    /* The already-installed document is the base layer. A host may set its
     * R7 policy at create time (`sofuu_rt_new({policy})`), and the shipped
     * drivers install themselves lazily — so `tools.js` calling `load()`
     * after that set must layer the disk files ON TOP of the host's floor,
     * never replace it with an empty merge. The base keys survive unless a
     * file explicitly overrides them; a file can tighten the floor further. */
    let installed = policy_json(ctx);
    let installed_is_empty = installed
        .as_object()
        .map(|o| o.is_empty())
        .unwrap_or(true);
    if !installed_is_empty {
        layers.push(installed);
    }

    let mut paths: Vec<(String, std::path::PathBuf)> = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        paths.push(("user".into(), std::path::PathBuf::from(home).join(".sofuu/policy.json")));
    }
    if let Ok(cwd) = std::env::current_dir() {
        paths.push(("project".into(), cwd.join(".sofuu/policy.json")));
    }
    for (label, path) in paths {
        match read_policy_layer(&path, true, false) {
            Ok(Some(v)) => {
                layers.push(v);
                sources.push(label);
            }
            Ok(None) => {}
            Err(e) => errors.push(format!("{label}: {e}")),
        }
    }

    if !errors.is_empty() {
        let payload = serde_json::json!({
            "ok": false, "code": "E_POLICY_DENIED", "error": errors.join("; "), "sources": sources
        });
        let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{\"ok\":false}".into());
        let cs = json_str(&text);
        return qjs::sofuu_js_new_string(ctx, cs.as_ptr());
    }

    let merged = merge_layers(&layers);
    install_policy(ctx, &merged);
    let payload = serde_json::json!({ "ok": true, "sources": sources, "policy": merged });
    let text = serde_json::to_string(&payload).unwrap_or_else(|_| "{\"ok\":true}".into());
    let cs = json_str(&text);
    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
}

/// Register `sofuu.policy.*`. Called from engine_register_builtins before
/// the shipped drivers load, so tools.js/agent.js can consult it.
///
/// # Safety
/// `ctx` must be a live `JSContext` on this thread.
unsafe extern "C" fn js_policy_evaluate_boundary(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    use crate::rt::boundary::{BoundaryEnvelope, Outcome, SideEffectClass};
    let deny = |msg: &str| {
        let env = BoundaryEnvelope::error(
            Outcome::Denied,
            SideEffectClass::IrreversibleExternal,
            "E_POLICY_DENIED",
            msg,
        );
        let cs = json_str(&env.to_json().to_string());
        qjs::sofuu_js_new_string(ctx, cs.as_ptr())
    };
    let Some(raw) = read_json_arg(ctx, argc, argv) else {
        return deny("request is not serializable");
    };
    let Ok(req) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return deny("request must be a JSON object");
    };
    if !req.is_object() {
        return deny("request must be a JSON object");
    }
    let policy = if argc >= 2 {
        match read_json_arg_at(ctx, 1, argc, argv)
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        {
            Some(v) if v.is_object() => v,
            _ => return deny("policy override is invalid"),
        }
    } else {
        policy_json(ctx)
    };
    let se = req
        .get("side_effect")
        .and_then(|v| v.as_str())
        .and_then(SideEffectClass::parse)
        .unwrap_or_default();
    let has_receipt = req
        .get("has_receipt")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let env = evaluate_boundary(&req, &policy, se, has_receipt);
    let cs = json_str(&env.to_json().to_string());
    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
}

pub unsafe fn mod_policy_register(ctx: *mut JSContext) {
    let global = qjs::sofuu_js_get_global_object(ctx);
    let mut sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());
    if qjs::is_undefined(sofuu_obj) {
        sofuu_obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(ctx, global, c"sofuu".as_ptr(), qjs::sofuu_js_dup_value(ctx, sofuu_obj));
    }

    let policy = qjs::sofuu_js_new_object(ctx);
    let funcs: [(&std::ffi::CStr, unsafe extern "C" fn(*mut JSContext, JSValueConst, c_int, *const JSValueConst) -> JSValue); 8] = [
        (c"set", js_policy_set),
        (c"get", js_policy_get),
        (c"evaluate", js_policy_evaluate),
        (c"evaluateBoundary", js_policy_evaluate_boundary),
        (c"explain", js_policy_explain),
        (c"secret", js_policy_secret),
        (c"load", js_policy_load),
        (c"clear", js_policy_clear),
    ];
    for (name, f) in funcs {
        qjs::sofuu_js_set_property_str(
            ctx,
            policy,
            name.as_ptr(),
            qjs::sofuu_js_new_cfunction(ctx, f, name.as_ptr(), 1),
        );
    }
    qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"policy".as_ptr(), policy);
    qjs::sofuu_js_free_value(ctx, sofuu_obj);
    qjs::sofuu_js_free_value(ctx, global);
}

/* ── Host-bridge gates (H-02, R-24; 2026-10-29) ─────────────────────
 *
 * The evaluator above answers a pure question about two JSON documents. The
 * host bridges — process_spawn, fs, http_client — additionally have to touch
 * the real world: the operator's env kill switch, the filesystem, and the
 * address libcurl is about to dial. This is that half of the contract, and it
 * lives here so every bridge asks the SAME code for the SAME policy.
 *
 * Every gate reads the policy through policy_json(ctx) — the runtime's own
 * global — and never from process-wide state. That is what keeps a harness
 * that installs its own policy, a second engine on the same thread, and a
 * child process that loaded its own --policy / .sofuu/policy.json from
 * leaking decisions into each other.
 */

/// Shell interpreters whose execution `shell.enabled: false` must stop.
///
/// The audit's H-02(a) bypass was `sofuu.spawn({command:'/bin/sh', args:['-c',
/// ...]})` under `shell.enabled: false`: the gate only bound tool-originated
/// spawns, so a host script could still run arbitrary shell. "Shell execution
/// is disabled" has to mean shell *interpreters*, whoever starts them, while
/// plain host plumbing (`curl`, `mkdir`, `sofuu serve`) stays available for
/// harnesses such as t72 that install the policy and then drive the binary.
pub(crate) fn program_is_shell(cmdline: &str) -> bool {
    let prog = cmdline.split_whitespace().next().unwrap_or("");
    let base = prog.rsplit(['/', '\\']).next().unwrap_or(prog);
    matches!(
        base,
        "sh" | "bash" | "zsh" | "dash" | "ksh" | "mksh" | "ash" | "csh" | "tcsh" | "fish" | "busybox"
    ) || base.starts_with("sh") && base.len() > 2 && base.ends_with("sh")
}

/// A typed refusal from a host bridge.
#[derive(Debug, Clone)]
pub(crate) struct PolicyDenied {
    /// R2-style typed prefix (`E_PERMISSION_DENIED`, `E_PATH_OUTSIDE`).
    pub code: &'static str,
    /// The R7 rule id that fired (R7.3: every refusal names its rule).
    pub rule: String,
    /// What was refused — always names the offending path/host/command.
    pub message: String,
}

impl PolicyDenied {
    pub(crate) fn new(code: &'static str, rule: &str, message: String) -> Self {
        Self { code, rule: rule.to_string(), message }
    }

    /// `CODE: message` — the typed shape the audit names. Used by the spawn
    /// bridge, whose refusal text is part of the contract
    /// (`E_PERMISSION_DENIED: Process execution disabled by policy`).
    pub(crate) fn text(&self) -> String {
        format!("{}: {}", self.code, self.message)
    }

    /// `CODE: message (rule)` — for bridges whose only channel to JS is a
    /// rejection string, so the rule id is never lost (R7.3).
    pub(crate) fn text_rule(&self) -> String {
        if self.rule.is_empty() {
            self.text()
        } else {
            format!("{}: {} ({})", self.code, self.message, self.rule)
        }
    }
}

/// Throw a policy refusal as a real `Error` carrying `.code` and `.rule`.
///
/// The bridges used `JS_ThrowTypeError(ctx, "%s", text)`, so a caller could
/// only string-match `e.message`: the audit's "typed refusal" requirement
/// (R2/R7.3) was satisfied in the text and not in the value. Every bridge now
/// throws through here, so `catch (e) { if (e.code === 'E_PATH_OUTSIDE') ... }`
/// works and `e.rule` still names the R7 rule that fired.
///
/// # Safety
/// `ctx` must be live and on the runtime thread.
pub(crate) unsafe fn throw_denied(
    ctx: *mut JSContext,
    denied: &PolicyDenied,
) -> qjs::JSValue {
    use std::ffi::CString;
    let m = CString::new(denied.text_rule()).unwrap_or_default();
    /* Build the exception first (TypeError gives a stack), then stamp the
     * machine-readable fields on it and re-throw the same object. */
    let _ = qjs::JS_ThrowTypeError(ctx, c"%s".as_ptr(), m.as_ptr());
    let exc = qjs::JS_GetException(ctx);
    if !qjs::is_exception(exc) {
        if let Ok(c) = CString::new(denied.code) {
            let v = qjs::JS_NewString(ctx, c.as_ptr());
            qjs::JS_SetPropertyStr(ctx, exc, c"code".as_ptr(), v);
        }
        if let Ok(r) = CString::new(denied.rule.as_str()) {
            let v = qjs::JS_NewString(ctx, r.as_ptr());
            qjs::JS_SetPropertyStr(ctx, exc, c"rule".as_ptr(), v);
        }
    }
    qjs::JS_Throw(ctx, exc)
}

/// True when this runtime carries no policy at all. Every gate checks it
/// first: an unconfigured runtime pays one property read, not a JSON parse —
/// and the fetch path consequently never resolves a name for a policy that
/// does not exist.
pub(crate) unsafe fn policy_is_empty(ctx: *mut JSContext) -> bool {
    let global = qjs::sofuu_js_get_global_object(ctx);
    let v = qjs::sofuu_js_get_property_str(ctx, global, c"__sofuu_policy_json".as_ptr());
    let mut empty = true;
    if qjs::sofuu_js_is_string(v) != 0 {
        let p = qjs::sofuu_js_to_cstring(ctx, v);
        if !p.is_null() {
            let s = std::ffi::CStr::from_ptr(p).to_string_lossy();
            let t = s.trim();
            empty = t.is_empty() || t == "{}" || t == "null";
            qjs::sofuu_js_free_cstring(ctx, p);
        }
    }
    qjs::sofuu_js_free_value(ctx, v);
    qjs::sofuu_js_free_value(ctx, global);
    empty
}

/// Fold `.`/`..` lexically without touching the filesystem (shared with
/// fs.rs's native-root resolver, so the two jail layers agree on what `..`
/// means).
pub(crate) fn lexical_clean(p: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Canonicalise `p` WITHOUT creating anything: `..` is folded lexically, the
/// deepest EXISTING ancestor is canonicalised (which resolves symlinks), and
/// the missing tail is re-attached. A write to a brand-new file is therefore
/// still judged by the real directory it will land in, and a symlink pointing
/// out of the roots is caught by the canonical prefix, not by its spelling.
fn canonical_nearest(p: &Path) -> Option<PathBuf> {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(p)
    };
    let clean = lexical_clean(&abs);
    if let Ok(c) = std::fs::canonicalize(&clean) {
        return Some(c);
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut probe = clean;
    /* Bounded: a path can only be this deep by accident. */
    for _ in 0..64 {
        let parent = probe.parent()?;
        let name = probe.file_name()?.to_os_string();
        tail.push(name);
        match std::fs::canonicalize(parent) {
            Ok(mut c) => {
                for part in tail.iter().rev() {
                    c.push(part);
                }
                return Some(c);
            }
            Err(_) => probe = parent.to_path_buf(),
        }
    }
    None
}

/// Which filesystem operation is asking. Reads and writes have separate
/// policy keys (`fs.read` / `fs.write`) and separate rule ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FsKind {
    Read,
    Write,
}

impl FsKind {
    fn key(self) -> &'static str {
        match self {
            FsKind::Read => "read",
            FsKind::Write => "write",
        }
    }
    fn rule(self) -> &'static str {
        match self {
            FsKind::Read => "R7.6/fs.read",
            FsKind::Write => "R7.6/fs.write",
        }
    }
    fn verb(self) -> &'static str {
        match self {
            FsKind::Read => "read",
            FsKind::Write => "write",
        }
    }
}

/// H-02(c) / R-24 — the one filesystem-confinement resolver.
///
/// Modes, per kind (`fs.read` / `fs.write`):
///   `off`        deny every operation of that kind
///   `workspace`  the target must canonicalise INSIDE `fs.roots` or the
///                process cwd (`..` that climbs out and symlinks that point
///                out are rejected by the canonical comparison)
///   `allowlist`  the target must canonicalise inside an explicit `fs.roots`
///                entry; cwd is NOT implied. An inline array
///                (`fs.write: ["/a", "/b"]`) is this mode with its own roots.
///   `any`        no confinement (the host's explicit choice)
///
/// An absent key means `allowlist` when `fs.roots` is configured — the policy
/// author drew a box, and the fs API must not ignore it — and `any`
/// otherwise. That last case is deliberate: the runtime's own drivers write
/// run logs, tool-result spills and plugin scaffolds outside the workspace,
/// so a *host with no fs policy* keeps its previous reach. A policy that says
/// `workspace` gets a workspace.
///
/// Returns the canonical path the caller should use, so "check then open"
/// cannot be aimed at a different file than the one that was vetted.
pub(crate) unsafe fn gate_fs(
    ctx: *mut JSContext,
    kind: FsKind,
    path: &str,
) -> Result<PathBuf, PolicyDenied> {
    for (point, code) in [
        ("policy.deny", "E_POLICY_DENIED"),
        ("policy.ask", "E_POLICY_DENIED"),
        ("fs.symlink_escape", "E_PATH_OUTSIDE"),
    ] {
        if let Some(fault) = crate::rt::fault_inject::take_boundary(point) {
            return Err(PolicyDenied::new(code, kind.rule(), fault.message));
        }
    }
    let given = PathBuf::from(path);
    if policy_is_empty(ctx) {
        return Ok(given);
    }
    let policy = policy_json(ctx);
    /* AUDIT-2026-10-31 P1-6: the mode/roots resolution lives in ONE helper so
     * `sofuu.policy.evaluate` answers what this gate enforces. */
    let key = kind.key();
    let (mode, roots) = fs_mode_and_roots(&policy, key);

    let confine_to_cwd = match mode.as_str() {
        "" | "any" | "all" | "on" => return Ok(given),
        "off" | "none" | "deny" => {
            return Err(PolicyDenied::new(
                "E_PERMISSION_DENIED",
                kind.rule(),
                format!("filesystem {}s are disabled by policy; refusing '{path}'", kind.verb()),
            ))
        }
        "workspace" => true,
        "allowlist" | "allow-list" | "explicit" | "roots" => false,
        other => {
            /* Fail closed: a typo in a security setting must never widen it. */
            return Err(PolicyDenied::new(
                "E_PERMISSION_DENIED",
                kind.rule(),
                format!(
                    "unknown fs.{key} mode '{other}' (expected off|workspace|allowlist|any); refusing '{path}'"
                ),
            ));
        }
    };

    let mut allowed: Vec<PathBuf> = Vec::new();
    for r in &roots {
        if let Some(c) = canonical_nearest(Path::new(r)) {
            if !allowed.contains(&c) {
                allowed.push(c);
            }
        }
    }
    if confine_to_cwd {
        if let Ok(cwd) = std::env::current_dir() {
            let c = std::fs::canonicalize(&cwd).unwrap_or(cwd);
            if !allowed.contains(&c) {
                allowed.push(c);
            }
        }
    }
    if allowed.is_empty() {
        return Err(PolicyDenied::new(
            "E_PATH_OUTSIDE",
            "R7.6/fs.roots",
            format!("no fs.roots entry resolved to a real directory; refusing '{path}'"),
        ));
    }
    let Some(target) = canonical_nearest(&given) else {
        return Err(PolicyDenied::new(
            "E_PATH_OUTSIDE",
            kind.rule(),
            format!("cannot resolve '{path}' to a real path; refusing it"),
        ));
    };
    if allowed.iter().any(|r| target.starts_with(r)) {
        return Ok(target);
    }
    let roots_txt = allowed
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<String>>()
        .join(", ");
    Err(PolicyDenied::new(
        "E_PATH_OUTSIDE",
        if confine_to_cwd { "R7.6/fs.workspace" } else { "R7.6/fs.roots" },
        format!(
            "'{path}' resolves to '{}', outside the allowed roots [{roots_txt}]",
            target.display()
        ),
    ))
}

/// Result of a confined open request: None = this runtime has no
/// confinement mode for the operation (caller uses its normal path); Some(fd)
/// = an already-open descriptor reached through openat(2) from a held
/// workspace root directory with O_NOFOLLOW on every component.
pub(crate) enum OpenError {
    Denied(PolicyDenied),
    Io(i32),
}

/// M3.2: TOCTOU-safe confined open. gate_fs canonicalises and checks the
/// target, but a symlink swapped in between canonicalise and open could still
/// redirect the syscall. When policy confines the operation we re-open the
/// vetted target relative to the canonical allowed root using openat(2) and
/// O_NOFOLLOW at every path component, so neither final-component nor
/// intermediate-directory symlink swaps can escape. The returned fd is
/// O_CLOEXEC.
///
/// # Safety
/// ctx must be a live QuickJS context on this thread.
pub(crate) unsafe fn open_confined_fd(
    ctx: *mut JSContext,
    kind: FsKind,
    path: &str,
    flags: c_int,
    mode: c_int,
) -> Result<Option<c_int>, OpenError> {
    if policy_is_empty(ctx) {
        return Ok(None);
    }
    let policy = policy_json(ctx);
    let key = kind.key();
    let (mode_pol, roots) = fs_mode_and_roots(&policy, key);
    if matches!(mode_pol.as_str(), "" | "any" | "all" | "on") {
        return Ok(None);
    }
    let target = gate_fs(ctx, kind, path).map_err(OpenError::Denied)?;
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let mut allowed: Vec<PathBuf> = Vec::new();
        for r in &roots {
            if let Some(c) = canonical_nearest(Path::new(r)) {
                if !allowed.contains(&c) {
                    allowed.push(c);
                }
            }
        }
        if mode_pol == "workspace" {
            if let Ok(cwd) = std::env::current_dir() {
                let c = std::fs::canonicalize(&cwd).unwrap_or(cwd);
                if !allowed.contains(&c) {
                    allowed.push(c);
                }
            }
        }
        let Some(root) = allowed
            .iter()
            .filter(|r| target.starts_with(r))
            .max_by_key(|r| r.as_os_str().len())
        else {
            return Err(OpenError::Denied(PolicyDenied::new(
                "E_PATH_OUTSIDE",
                kind.rule(),
                format!("'{path}' is outside the confined roots"),
            )));
        };
        let root_c = CString::new(root.as_os_str().as_bytes()).map_err(|_| OpenError::Io(libc::EINVAL))?;
        let root_fd = libc::open(
            root_c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        );
        if root_fd < 0 {
            return Err(OpenError::Io(std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO)));
        }
        let rel = target.strip_prefix(root).map_err(|_| {
            libc::close(root_fd);
            OpenError::Denied(PolicyDenied::new(
                "E_PATH_OUTSIDE",
                kind.rule(),
                format!("'{path}' is outside the confined roots"),
            ))
        })?;
        let comps: Vec<&std::ffi::OsStr> = rel
            .components()
            .filter_map(|c| match c {
                std::path::Component::Normal(n) => Some(n),
                _ => None,
            })
            .collect();
        let mut dir_fd = root_fd;
        let mut final_fd = -1;
        let mut fail_errno = 0;
        for (i, comp) in comps.iter().enumerate() {
            let comp_c = match CString::new(comp.as_bytes()) {
                Ok(c) => c,
                Err(_) => {
                    fail_errno = libc::EINVAL;
                    break;
                }
            };
            let last = i + 1 == comps.len();
            let rc = if last {
                libc::openat(
                    dir_fd,
                    comp_c.as_ptr(),
                    flags | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                    mode,
                )
            } else {
                libc::openat(
                    dir_fd,
                    comp_c.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if rc < 0 {
                fail_errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO);
                break;
            }
            if last {
                final_fd = rc;
            } else {
                if dir_fd != root_fd {
                    libc::close(dir_fd);
                }
                dir_fd = rc;
            }
        }
        if dir_fd != root_fd {
            libc::close(dir_fd);
        } else {
            libc::close(root_fd);
        }
        if final_fd >= 0 {
            Ok(Some(final_fd))
        } else if fail_errno == libc::ELOOP {
            Err(OpenError::Denied(PolicyDenied::new(
                "E_PATH_OUTSIDE",
                kind.rule(),
                format!("'{path}' contains a symlink that escapes confinement"),
            )))
        } else {
            Err(OpenError::Io(fail_errno.max(1)))
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (flags, mode, target);
        Ok(None)
    }
}

/* ── process spawning (H-02a) ─────────────────────────────────────── */

/// tools.js raises this integer depth while a policy-governed tool dispatch
/// is in flight — H-01's single enforcement point. It is how the spawn bridge
/// tells "the runtime is acting for a model or a served HTTP caller" (the
/// only way a model can reach a process: built-in tools are policied and
/// code_eval is hermetic) from "a host script is running its own plumbing".
const TOOL_ACTIVE_GLOBAL: &std::ffi::CStr = c"__sofuu_tool_active";

unsafe fn tool_dispatch_active(ctx: *mut JSContext) -> bool {
    let global = qjs::sofuu_js_get_global_object(ctx);
    let v = qjs::sofuu_js_get_property_str(ctx, global, TOOL_ACTIVE_GLOBAL.as_ptr());
    let mut depth: i32 = 0;
    if qjs::sofuu_js_is_number(v) != 0 {
        let _ = qjs::JS_ToInt32(ctx, &mut depth, v);
    }
    qjs::sofuu_js_free_value(ctx, v);
    qjs::sofuu_js_free_value(ctx, global);
    depth > 0
}

/// M3.3: canonicalize an MCP server executable. A bare name is looked up on
/// PATH; a path is canonicalized directly. Returns None when no regular file
/// resolves, so pinned allow entries fail closed.
pub(crate) fn resolve_mcp_binary(arg0: &str) -> Option<PathBuf> {
    let p = Path::new(arg0);
    if arg0.contains('/') || arg0.contains('\\') {
        let c = std::fs::canonicalize(p).ok()?;
        return c.is_file().then_some(c);
    }
    let path_env = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_env) {
        let cand = dir.join(arg0);
        if let Ok(c) = std::fs::canonicalize(&cand) {
            if c.is_file() {
                return Some(c);
            }
        }
    }
    None
}

/// M3.3: pin an MCP server binary against the policy's mcp.servers.allow
/// entries. String entries keep the legacy name/glob match. Object entries
/// pin a canonical binary path and/or SHA-256 hash:
///   { "name": "files", "path": "/usr/local/bin/mcp-files", "sha256": "..." }
/// If any object entry is present, the resolved binary must match one object
/// entry (name when supplied, canonical path when supplied, hash when supplied)
/// AND a matching string/name entry if the server is named. Fails closed.
///
/// # Safety
/// ctx must be a live QuickJS context on this thread.
pub(crate) unsafe fn gate_mcp_server(
    ctx: *mut JSContext,
    server_name: &str,
    args: &[String],
) -> Result<(), PolicyDenied> {
    if policy_is_empty(ctx) || args.is_empty() {
        return Ok(());
    }
    let policy = policy_json(ctx);
    let Some(allow) = policy
        .get("mcp")
        .and_then(|v| v.get("servers"))
        .and_then(|v| v.get("allow"))
        .and_then(|v| v.as_array())
    else {
        return Ok(());
    };
    if allow.is_empty() {
        return Ok(());
    }
    let requested = if !server_name.is_empty() { server_name } else { args[0].as_str() };
    let command = args.join(" ");
    let resolved = resolve_mcp_binary(&args[0]);
    let hash = resolved
        .as_ref()
        .and_then(|p| crate::rt::wal::sha256_file(&p.to_string_lossy()));
    let mut saw_object = false;
    let mut matched = false;
    for entry in allow {
        if let Some(s) = entry.as_str() {
            if s == requested
                || glob_match(s, requested)
                || cmd_prefix_matches(&command, s)
                || resolved
                    .as_ref()
                    .is_some_and(|p| p.to_string_lossy() == s)
            {
                matched = true;
            }
            continue;
        }
        let Some(obj) = entry.as_object() else { continue };
        saw_object = true;
        if let Some(name) = obj.get("name").and_then(|v| v.as_str()) {
            if name.is_empty() || name != server_name {
                continue;
            }
        }
        if let Some(want_path) = obj.get("path").and_then(|v| v.as_str()) {
            let Some(got) = resolved.as_ref() else { continue };
            let want = std::fs::canonicalize(want_path).unwrap_or_else(|_| PathBuf::from(want_path));
            if got != &want && got.to_string_lossy() != want_path {
                continue;
            }
        }
        if let Some(want_hash) = obj.get("sha256").and_then(|v| v.as_str()) {
            if !want_hash.is_empty()
                && !hash
                    .as_deref()
                    .is_some_and(|h| h.eq_ignore_ascii_case(want_hash))
            {
                continue;
            }
        }
        // An object with none of path/hash/name would match everything:
        // refuse it unless it also carries a matching name (handled above).
        if !obj.contains_key("path") && !obj.contains_key("sha256") && !obj.contains_key("name") {
            continue;
        }
        matched = true;
    }
    if matched {
        return Ok(());
    }
    Err(PolicyDenied::new(
        "E_PERMISSION_DENIED",
        if saw_object { "R7.7/mcp.pin" } else { "R7.7/mcp.allow" },
        if saw_object {
            format!(
                "MCP server '{}' binary does not match any pinned path/hash entry in mcp.servers.allow",
                args[0]
            )
        } else {
            "MCP server is not in mcp.servers.allow".to_string()
        },
    ))
}

/// H-02(a): may this runtime start a process at all?
///
/// * `SOFUU_NO_SHELL` is the operator's kill switch and binds EVERY caller,
///   host scripts included (R7.6: strip execution everywhere).
/// * `shell.enabled == false` binds every spawn the runtime makes on behalf
///   of a policy-governed dispatch, and every spawn when the policy asks for
///   `shell.spawn_strict: true`. A top-level host script is the policy's
///   OWNER — it can call sofuu.policy.set('{}') at any point — so sandboxing
///   its own plumbing would be theatre, and the contract harnesses depend on
///   that (t72/t75 install shell.enabled:false and then spawn curl and the
///   CLI to exercise the other surfaces). The strict mode is there for
///   embedders that want the R7.2 reading unconditionally.
/// * `shell.allow` binds the command line in EVERY context: it is an
///   explicit, command-scoped allow-list, so a non-matching spawn is a
///   denial even for host plumbing.
pub(crate) unsafe fn gate_process_spawn(
    ctx: *mut JSContext,
    command_lines: &[String],
) -> Result<(), PolicyDenied> {
    let disabled = || {
        PolicyDenied::new(
            "E_PERMISSION_DENIED",
            "R7.6/shell.enabled",
            "Process execution disabled by policy".to_string(),
        )
    };
    if std::env::var_os("SOFUU_NO_SHELL").is_some() {
        return Err(disabled());
    }
    if policy_is_empty(ctx) {
        return Ok(());
    }
    let policy = policy_json(ctx);
    if bool_at(&policy, &["shell", "enabled"]) == Some(false) {
        /* H-02(a) (AUDIT-2026-10-29): a shell INTERPRETER is refused
         * unconditionally — that is the very thing `shell.enabled: false`
         * says is off, and the audit bypassed it with a plain
         * `sofuu.spawn({command: '/bin/sh', args: ['-c', ...]})`. */
        if command_lines.iter().any(|l| program_is_shell(l)) {
            return Err(disabled());
        }
        /* Everything else: only tool-originated dispatch (or an explicit
         * `shell.spawn_strict`) is bound, so a harness that installs this
         * policy and then drives the binary keeps working. */
        let strict = bool_at(&policy, &["shell", "spawn_strict"]) == Some(true)
            || bool_at(&policy, &["shell", "spawnStrict"]) == Some(true)
            || tool_dispatch_active(ctx);
        if strict {
            return Err(disabled());
        }
    }
    let allow = list_at(&policy, &["shell", "allow"]);
    if !allow.is_empty() {
        /* A spawn offers several spellings of the same command (see
         * process_spawn::policy_command_lines): the argv join, the same with
         * argv[0] reduced to its basename, and — for `sh -c <payload>` — the
         * payload. Any match allows. That is what makes `shell.allow:
         * ["git *"]` mean the same thing whether the work arrives through the
         * bash tool (a `tool.run` request carrying the command string) or
         * through sofuu.spawn (an argv of `/bin/sh -c git status`). Judging
         * the bare argv alone denied a command the policy had just allowed,
         * and `shell.allow` must not be narrower than the tool it governs. */
        let ok = command_lines.iter().any(|line| {
            let first = line.split(' ').next().unwrap_or("");
            let rest = line.get(first.len()..).unwrap_or("");
            let short = format!("{}{}", first.rsplit('/').next().unwrap_or(first), rest);
            allow
                .iter()
                .any(|p| glob_match(p, line) || glob_match(p, &short))
        });
        if !ok {
            let shown = command_lines
                .first()
                .cloned()
                .unwrap_or_else(|| "(empty command line)".to_string());
            return Err(PolicyDenied::new(
                "E_PERMISSION_DENIED",
                "R7.6/shell.allow",
                format!("command '{shown}' does not match shell.allow"),
            ));
        }
    }
    Ok(())
}

/* ── network egress (H-02b) ───────────────────────────────────────── */

/// The network half of the effective policy, resolved once per fetch.
pub(crate) struct NetPolicy {
    /// `net.ssrf: true` (or `net.allow_private: false`): refuse
    /// loopback / link-local / private / ULA targets by RESOLVED address.
    pub ssrf: bool,
    /// `net.deny` entries that are IP literals, matched against the RESOLVED
    /// address as well, so `net.deny: ["127.0.0.1"]` also stops `localhost`
    /// and any DNS name that resolves there.
    pub deny_ips: Vec<IpAddr>,
}

fn parse_ip_literal(s: &str) -> Option<IpAddr> {
    let h = norm_host(s);
    let h = h.trim_start_matches('[').trim_end_matches(']');
    h.parse::<IpAddr>().ok()
}

pub(crate) unsafe fn net_policy(ctx: *mut JSContext) -> NetPolicy {
    if policy_is_empty(ctx) {
        return NetPolicy { ssrf: false, deny_ips: Vec::new() };
    }
    let policy = policy_json(ctx);
    let ssrf = net_ssrf(&policy);
    let deny_ips = list_at(&policy, &["net", "deny"])
        .iter()
        .filter_map(|p| parse_ip_literal(p))
        .collect();
    NetPolicy { ssrf, deny_ips }
}

/// AG-110 (AUDIT-2026-11-08, JR-090/JR-092): WHAT KIND of internal address
/// this is. The audit found every refusal reported the same cloud-metadata
/// wording, so an operator could not tell a loopback dev server from the
/// EC2 metadata endpoint, and [::1] was not classified at all.
pub(crate) fn ip_internal_class(ip: IpAddr) -> Option<&'static str> {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            if o == [169, 254, 169, 254] {
                return Some("cloud metadata");
            }
            if v4.is_loopback() {
                return Some("loopback");
            }
            if o[0] == 100 && (o[1] & 0xc0) == 64 {
                return Some("CGNAT");
            }
            if v4.is_link_local() {
                return Some("link-local");
            }
            if v4.is_private() {
                return Some("private");
            }
            if v4.is_unspecified() {
                return Some("unspecified");
            }
            if v4.is_broadcast() {
                return Some("broadcast");
            }
            if o[0] == 192 && o[1] == 0 && o[2] == 0 {
                return Some("IETF-reserved");
            }
            None
        }
        IpAddr::V6(v6) => {
            /* IPv4-mapped ::ffff:a.b.c.d — judged as the IPv4 it reaches.
             * Written out rather than via to_ipv4_mapped() so the check does
             * not depend on a newer std than the toolchain pins. */
            let o = v6.octets();
            if o[..10].iter().all(|&b| b == 0) && o[10] == 0xff && o[11] == 0xff {
                return ip_internal_class(IpAddr::V4(Ipv4Addr::new(o[12], o[13], o[14], o[15])));
            }
            if v6.is_loopback() {
                return Some("loopback");
            }
            if v6.is_unspecified() {
                return Some("unspecified");
            }
            if (u16::from_be_bytes([o[0], o[1]]) & 0xfe00) == 0xfc00 {
                return Some("unique-local");
            }
            if (u16::from_be_bytes([o[0], o[1]]) & 0xffc0) == 0xfe80 {
                return Some("link-local");
            }
            None
        }
    }
}

/// Is this address one SSRF protection refuses (loopback, private, CGNAT,
/// link-local, unique-local, unspecified/broadcast)? One predicate, one
/// classifier: the two can never disagree.
pub(crate) fn ip_is_internal(ip: IpAddr) -> bool {
    ip_internal_class(ip).is_some()
}


/// net.ssrf / net.allow_private (`allowPrivate`), shared by `net_policy`
/// and the pure evaluator so the two read the same switch.
fn net_ssrf(policy: &serde_json::Value) -> bool {
    if bool_at(policy, &["net", "ssrf"]) == Some(true)
        || bool_at(policy, &["net", "allow_private"]) == Some(false)
        || bool_at(policy, &["net", "allowPrivate"]) == Some(false)
    {
        return true;
    }
    /* JR-092 (AUDIT-2026-11-08): SOFUU_ALLOW_LOOPBACK=0 used to DISABLE the
     * guard — testing var_os(..).is_some() cannot tell "0" from "1". Only an
     * explicitly truthy value may relax SSRF. */
    /* SOFUU_ALLOW_LOOPBACK is handled per address (loopback_allowed): it
     * must never excuse a metadata endpoint, so it cannot disable SSRF
     * wholesale here. SOFUU_WEB_ALLOW_INTERNAL keeps its historical meaning
     * (the host says this deployment has no untrusted network). */
    if env_truthy("SOFUU_WEB_ALLOW_INTERNAL") {
        return false;
    }
    if bool_at(policy, &["net", "allow_private"]) == Some(true)
        || bool_at(policy, &["net", "allowPrivate"]) == Some(true)
        || bool_at(policy, &["net", "ssrf"]) == Some(false)
    {
        return false;
    }
    true
}

/// SOFUU_ALLOW_LOOPBACK=1|true|yes|on — anything else (including "0")
/// leaves the guard on. Absent and empty are the same: off.
pub(crate) fn env_truthy(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let v = v.trim().to_ascii_lowercase();
            !matches!(v.as_str(), "" | "0" | "false" | "no" | "off")
        }
        Err(_) => false,
    }
}

/// net.allow_loopback: true (or allowLoopback) or the env switch: the
/// operator accepts loopback targets while keeping SSRF on for every other
/// internal address. Read by the pure evaluator AND the fetch/MCP gates.
pub(crate) fn loopback_allowed(policy: &serde_json::Value) -> bool {
    bool_at(policy, &["net", "allow_loopback"]) == Some(true)
        || bool_at(policy, &["net", "allowLoopback"]) == Some(true)
        || env_truthy("SOFUU_ALLOW_LOOPBACK")

}

/// Does this policy contain any rule that only a host can satisfy?
fn has_net_rules(policy: &serde_json::Value) -> bool {
    !list_at(policy, &["net", "deny"]).is_empty()
        || !list_at(policy, &["net", "allow"]).is_empty()
        || net_ssrf(policy)
}

/// Does a `net.deny` IP entry cover this resolved address? Loopback is one
/// trust zone: denying either loopback family denies both, so
/// `net.deny: ["127.0.0.1"]` cannot be side-stepped with `localhost` → `::1`.
pub(crate) fn ip_denied(deny: &[IpAddr], ip: IpAddr) -> bool {
    deny.iter()
        .any(|d| *d == ip || (d.is_loopback() && ip.is_loopback()))
}

/// H-02(b): the fetch-level host gate. Consults the SAME evaluator every
/// other surface uses (`op: "net.fetch"`), so `net.deny` / `net.allow` decide
/// before curl is handed the URL. Loopback aliases are probed too: a deny of
/// `127.0.0.1` must also catch `localhost`, `[::1]` and friends.
pub(crate) unsafe fn gate_net_host(ctx: *mut JSContext, host: &str) -> Result<(), PolicyDenied> {
    if policy_is_empty(ctx) {
        return Ok(());
    }
    let policy = policy_json(ctx);
    let h = norm_host(host);
    let mut candidates: Vec<String> = vec![host.to_string()];
    if h == "localhost"
        || h.ends_with(".localhost")
        || h == "127.0.0.1"
        || h == "::1"
        || h == "0.0.0.0"
        || h == "::"
        || parse_ip_literal(&h).is_some_and(|ip| ip.is_loopback())
    {
        candidates.push("127.0.0.1".to_string());
        candidates.push("[::1]".to_string());
    }
    for cand in candidates {
        let req = serde_json::json!({ "op": "net.fetch", "host": cand });
        let d = evaluate(&req, &policy);
        if d.get("decision").and_then(|v| v.as_str()) == Some("deny") {
            let rule = d.get("rule").and_then(|v| v.as_str()).unwrap_or("R7.1/net.deny");
            let reason = d
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("host is denied by policy");
            return Err(PolicyDenied::new(
                "E_PERMISSION_DENIED",
                rule,
                format!("{reason}; refusing '{host}'"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval(req: serde_json::Value, policy: serde_json::Value) -> String {
        evaluate(&req, &policy)
            .get("decision")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    }
    fn rule(req: serde_json::Value, policy: serde_json::Value) -> String {
        evaluate(&req, &policy)
            .get("rule")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    }

    /* R7.P3: shell.deny — the default profile's destructive-command list. */
    #[test]
    fn shell_deny_blocks_listed_commands_and_wins_over_allow() {
        let p = serde_json::json!({
            "shell": {
                "deny": ["rm -rf *", "mkfs*"],
                "allow": ["rm *", "echo *"]
            }
        });
        let deny = serde_json::json!({"op":"shell.run","command":"rm -rf /"});
        assert_eq!(eval(deny.clone(), p.clone()), "deny");
        assert_eq!(rule(deny, p.clone()), "R7.6/shell.deny");
        /* The same command through the bash tool is the same gate. */
        let via_tool = serde_json::json!({"op":"tool.run","tool":"bash","command":"mkfs.ext4 /dev/sda"});
        assert_eq!(eval(via_tool, p.clone()), "deny");
        /* A command that only the broad allow matches still runs. */
        let ok = serde_json::json!({"op":"shell.run","command":"echo hi"});
        assert_eq!(eval(ok, p.clone()), "allow");
        /* An unlisted command hits the allowlist, not the deny list. */
        let unlisted = serde_json::json!({"op":"shell.run","command":"ls -la"});
        assert_eq!(eval(unlisted.clone(), p.clone()), "deny");
        assert_eq!(rule(unlisted, p), "R7.6/shell.allow");
    }

    #[test]
    fn shell_deny_inventory_is_conditional_not_denied() {
        let p = serde_json::json!({"shell":{"deny":["rm -rf *"]}});
        let d = evaluate(
            &serde_json::json!({"op":"tool.run","tool":"bash"}),
            &p,
        );
        assert_eq!(d.get("decision").and_then(|v| v.as_str()), Some("allow"));
        assert_eq!(d.get("conditional").and_then(|v| v.as_bool()), Some(true));
    }

    /* R7.P3: net.enabled — `--no-net` and the offline profile. */
    #[test]
    fn net_enabled_false_denies_every_host_and_cannot_be_widened() {
        let p = serde_json::json!({"net":{"enabled":false,"allow":["api.example.com"]}});
        for host in ["api.example.com", "localhost", "127.0.0.1", "evil.test"] {
            let req = serde_json::json!({"op":"net.fetch","host":host});
            assert_eq!(eval(req.clone(), p.clone()), "deny", "host {host}");
            assert_eq!(rule(req, p.clone()), "R7.1/net.enabled");
        }
        /* No host on the request is still a network question. */
        assert_eq!(
            eval(serde_json::json!({"op":"net.fetch"}), p.clone()),
            "deny"
        );
        /* Unset / true keeps the normal allow/deny semantics. */
        let plain = serde_json::json!({"net":{"allow":["api.example.com"]}});
        assert_eq!(
            eval(serde_json::json!({"op":"net.fetch","host":"api.example.com"}), plain.clone()),
            "allow"
        );
        assert_eq!(
            eval(serde_json::json!({"op":"net.fetch","host":"other.test"}), plain),
            "deny"
        );
    }

    #[test]
    fn approval_mode_always_and_never() {
        let always = serde_json::json!({"approval":{"mode":"always"}});
        assert_eq!(
            eval(serde_json::json!({"op":"tool.run","tool":"read_file"}), always.clone()),
            "ask"
        );
        assert_eq!(
            rule(serde_json::json!({"op":"tool.run","tool":"read_file"}), always),
            "R7.4/approval.mode"
        );
        let never = serde_json::json!({"approval":{"mode":"never"}});
        assert_eq!(
            eval(serde_json::json!({"op":"tool.run","tool":"bash","command":"ls"}), never.clone()),
            "allow"
        );
        assert_eq!(
            rule(serde_json::json!({"op":"tool.run","tool":"bash"}), never),
            "R7.4/approval.mode"
        );
        /* A deny still wins over 'never'. */
        let both = serde_json::json!({"approval":{"mode":"never"},"tools":{"deny":["bash"]}});
        assert_eq!(
            eval(serde_json::json!({"op":"tool.run","tool":"bash"}), both),
            "deny"
        );
    }

    #[test]
    fn http_route_deny_prefix() {
        let p = serde_json::json!({"http":{"deny":["/v1/tools"]}});
        assert_eq!(
            eval(serde_json::json!({"op":"http.request","path":"/v1/tools/read_file/call"}), p.clone()),
            "deny"
        );
        assert_eq!(
            rule(serde_json::json!({"op":"http.request","path":"/v1/tools"}), p.clone()),
            "R7.6/http.deny"
        );
        assert_eq!(
            eval(serde_json::json!({"op":"http.request","path":"/v1/chat/completions"}), p.clone()),
            "allow"
        );
        assert_eq!(
            eval(serde_json::json!({"op":"http.request","path":"/v1/foo/../tools/bash"}), p.clone()),
            "deny"
        );
        assert_eq!(
            eval(serde_json::json!({"op":"http.request","path":"//v1/%2e%2e/v1/tools"}), p),
            "deny"
        );
    }

    #[test]
    fn mcp_connect_prefix_requires_token_boundary() {
        assert!(cmd_prefix_matches("/usr/local/bin/my-mcp", "/usr/local/bin/my-mcp"));
        assert!(cmd_prefix_matches("/usr/local/bin/my-mcp --stdio", "/usr/local/bin/my-mcp"));
        assert!(!cmd_prefix_matches("/usr/local/bin/my-mcp-evil", "/usr/local/bin/my-mcp"));
        assert!(!cmd_prefix_matches("npx @safe/mcp; curl evil", "npx @safe/mcp"));
        assert!(!cmd_prefix_matches("/usr/bin/anything", ""));
    }

    #[test]
    fn empty_policy_allows() {        assert_eq!(eval(serde_json::json!({"op":"tool.run","tool":"read_file"}), serde_json::json!({})), "allow");
    }

    #[test]
    fn tool_deny_wins_over_allow() {
        let p = serde_json::json!({"tools":{"allow":["bash"],"deny":["bash"]}});
        assert_eq!(eval(serde_json::json!({"op":"tool.run","tool":"bash"}), p), "deny");
    }

    #[test]
    fn tool_allowlist_refuses_unlisted() {
        let p = serde_json::json!({"tools":{"allow":["read_file","grep"]}});
        assert_eq!(eval(serde_json::json!({"op":"tool.run","tool":"bash"}), p.clone()), "deny");
        assert_eq!(eval(serde_json::json!({"op":"tool.run","tool":"grep"}), p), "allow");
    }

    #[test]
    fn shell_disabled_blocks_the_bash_tool() {
        let p = serde_json::json!({"shell":{"enabled":false}});
        assert_eq!(eval(serde_json::json!({"op":"tool.run","tool":"bash","command":"ls"}), p), "deny");
    }

    #[test]
    fn shell_allowlist_is_globbed() {
        let p = serde_json::json!({"shell":{"allow":["git *","ls"]}});
        assert_eq!(eval(serde_json::json!({"op":"shell.run","command":"git status"}), p.clone()), "allow");
        assert_eq!(eval(serde_json::json!({"op":"shell.run","command":"rm -rf /"}), p), "deny");
    }

    #[test]
    fn fs_write_off_and_roots() {
        let off = serde_json::json!({"fs":{"write":"off"}});
        assert_eq!(eval(serde_json::json!({"op":"fs.write","path":"/tmp/x"}), off), "deny");
        let roots = serde_json::json!({"fs":{"roots":["/work/proj"]}});
        assert_eq!(eval(serde_json::json!({"op":"fs.read","path":"/work/proj/a.txt"}), roots.clone()), "allow");
        assert_eq!(eval(serde_json::json!({"op":"fs.read","path":"/work/proj2/a.txt"}), roots.clone()), "deny");
        assert_eq!(eval(serde_json::json!({"op":"fs.read","path":"/etc/passwd"}), roots), "deny");
    }

    #[test]
    fn net_wildcard_is_suffix_anchored() {
        let p = serde_json::json!({"net":{"allow":["*.example.com"]}});
        assert_eq!(eval(serde_json::json!({"op":"net.fetch","host":"api.example.com"}), p.clone()), "allow");
        assert_eq!(eval(serde_json::json!({"op":"net.fetch","host":"example.com"}), p.clone()), "allow");
        assert_eq!(eval(serde_json::json!({"op":"net.fetch","host":"api.example.com.attacker.io"}), p.clone()), "deny");
        let deny = serde_json::json!({"net":{"deny":["evil.io"]}});
        assert_eq!(eval(serde_json::json!({"op":"net.fetch","host":"sub.evil.io"}), deny), "deny");
    }

    #[test]
    fn mcp_allowlist() {
        let p = serde_json::json!({"mcp":{"servers":{"allow":["srv1"]}}});
        assert_eq!(eval(serde_json::json!({"op":"mcp.connect","server":"srv1"}), p.clone()), "allow");
        assert_eq!(eval(serde_json::json!({"op":"mcp.connect","server":"srv2"}), p), "deny");
    }

    #[test]
    fn project_layer_overrides_user_and_denies_union() {
        let merged = merge_layers(&[
            serde_json::json!({"fs":{"write":"off"},"tools":{"deny":["bash"]}}),
            serde_json::json!({"fs":{"write":"workspace"},"tools":{"deny":["rm"]}}),
        ]);
        assert_eq!(merged.get("fs").and_then(|f| f.get("write")).and_then(|w| w.as_str()), Some("workspace"));
        let deny: Vec<String> = list_at(&merged, &["tools", "deny"]);
        assert!(deny.contains(&"bash".to_string()));
        assert!(deny.contains(&"rm".to_string()));
    }

    #[test]
    fn invalid_request_fails_closed_in_js_layer_only() {
        // The pure evaluator has no "invalid" case; the JS wrapper denies a
        // non-object request. This pins the rule id text used there.
        assert_eq!(rule(serde_json::json!({"op":"tool.run","tool":"rm"}), serde_json::json!({"tools":{"deny":["rm"]}})), "R7.6/tools.deny");
    }

    /* ── H-02 / R-24 gates ─────────────────────────────────────────── */

    #[test]
    fn tool_inventory_query_is_conditional_not_denied_under_shell_allow() {
        // H-01: sofuu.tools.list() asks tool.run for bash with no command. A
        // command-scoped rule cannot deny a command that was never supplied,
        // so the row reports itself conditional — and a real execution with a
        // non-matching command still denies.
        let p = serde_json::json!({"shell":{"allow":["git *"]}});
        let inv = evaluate(&serde_json::json!({"op":"tool.run","tool":"bash"}), &p);
        assert_eq!(inv.get("decision").and_then(|v| v.as_str()), Some("allow"));
        assert_eq!(inv.get("conditional").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(eval(serde_json::json!({"op":"tool.run","tool":"bash","command":"git status"}), p.clone()), "allow");
        assert_eq!(eval(serde_json::json!({"op":"tool.run","tool":"bash","command":"rm -rf /"}), p), "deny");
    }

    #[test]
    fn ssrf_classes_cover_loopback_private_and_linklocal() {
        for s in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.9",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "::1",
            "fe80::1",
            "fd00::1",
            "::ffff:127.0.0.1",
        ] {
            let ip: IpAddr = s.parse().unwrap();
            assert!(ip_is_internal(ip), "{s} must count as internal");
        }
        for s in ["8.8.8.8", "1.1.1.1", "2606:4700::1111"] {
            let ip: IpAddr = s.parse().unwrap();
            assert!(!ip_is_internal(ip), "{s} must not count as internal");
        }
    }

    #[test]
    fn net_deny_ip_entries_cover_loopback_aliases() {
        let deny: Vec<IpAddr> = vec!["127.0.0.1".parse().unwrap()];
        assert!(ip_denied(&deny, "127.0.0.1".parse().unwrap()));
        assert!(ip_denied(&deny, "::1".parse().unwrap()));
        assert!(!ip_denied(&deny, "10.0.0.1".parse().unwrap()));
        assert!(parse_ip_literal("[::1]:8080").is_some(), "normalised before parsing");
    }

    /* ── AUDIT-2026-10-31 P1-15: the schema check ────────────────── */

    #[test]
    fn schema_accepts_every_shipped_profile_shape() {
        assert!(validate_policy(&serde_json::json!({})).is_ok());
        assert!(validate_policy(&serde_json::json!({
            "_notes": ["generated by sofuu policy init"],
            "fs": { "roots": ["/work/proj"], "write": "off" },
            "shell": { "enabled": false, "deny": ["rm -rf *"], "allow": ["git *"] },
            "net": { "enabled": false, "allow": ["api.example.com"], "deny": ["evil.io"] },
            "http": { "deny": ["/v1/tools"], "auth": "none" },
            "mcp": { "servers": { "allow": ["srv1"] }, "callTimeoutMs": 80 },
            "tools": { "allow": ["read_file"], "deny": ["bash"] },
            "approval": { "mode": "per-run", "cache": true },
            "secrets": { "source": "file", "file": "/tmp/secrets.json" },
            "memory": { "write": "off" },
            "channels": {
                "allow": ["telegram", "desktop"],
                "inbound": {
                    "require_allowlist": true,
                    "allow_anonymous": false,
                    "bind": "127.0.0.1",
                    "allow_public_bind": false,
                    "max_msgs_per_minute": 20
                }
            },
        }))
        .is_ok());
        /* The camelCase spellings are accepted too. */
        assert!(validate_policy(&serde_json::json!({
            "channels": { "inbound": { "allowPublicBind": true, "maxMsgsPerMinute": 5 } }
        })).is_ok());
        let e = validate_policy(&serde_json::json!({"channels":{"inbound":{"allow_public_bind":"yes"}}}))
            .expect_err("a string boolean must be refused");
        assert!(e.contains("channels.inbound.allow_public_bind"), "{e}");
        /* The forms the fs resolver really understands. */
        assert!(validate_policy(&serde_json::json!({"fs":{"write":false}})).is_ok());
        assert!(validate_policy(&serde_json::json!({"fs":{"write":["/a","/b"]}})).is_ok());
        assert!(validate_policy(&serde_json::json!({"fs":{"roots":"/a"}})).is_ok());
    }

    #[test]
    fn schema_refuses_typos_that_used_to_fail_open() {
        /* A misspelt section: nothing reads it, everything stays allowed. */
        let e = validate_policy(&serde_json::json!({"nt":{"deny":["evil.io"]}}))
            .expect_err("unknown section must be refused");
        assert!(e.contains("unknown policy section"), "{e}");
        /* A misspelt key inside a real section. */
        let e = validate_policy(&serde_json::json!({"net":{"denny":["evil.io"]}}))
            .expect_err("unknown key must be refused");
        assert!(e.contains("net.denny"), "{e}");
        /* A string where a list belongs: list_at reads it as an empty list. */
        let e = validate_policy(&serde_json::json!({"net":{"deny":"evil.io"}}))
            .expect_err("deny must be a list");
        assert!(e.contains("net.deny"), "{e}");
        /* A string boolean: bool_at returns None, so the switch never fires. */
        let e = validate_policy(&serde_json::json!({"shell":{"enabled":"false"}}))
            .expect_err("enabled must be a boolean");
        assert!(e.contains("shell.enabled"), "{e}");
        /* An unknown fs mode would deny every call at the gate — refuse it at
         * set time instead, while the operator is looking. */
        let e = validate_policy(&serde_json::json!({"fs":{"write":"readonly"}}))
            .expect_err("unknown fs.write mode must be refused");
        assert!(e.contains("fs.write"), "{e}");
        /* An unknown approval mode silently defaults to per-run. */
        assert!(validate_policy(&serde_json::json!({"approval":{"mode":"sometimes"}})).is_err());
        /* A non-object policy. */
        assert!(validate_policy(&serde_json::json!(["off"])).is_err());
    }

    /* ── PLAN-MULTI-AGENT-COLLAB-PLUGIN §5: the `collab` section ──── */

    #[test]
    fn collab_section_accepts_the_documented_shapes() {
        /* Snake_case is the canonical spelling. */
        assert!(validate_policy(&serde_json::json!({
            "collab": {
                "enabled": true,
                "enforcement": "auto_claim",
                "max_lease_ttl_ms": 300000,
                "default_lease_ttl_ms": 120000,
                "auto_claim_ttl_ms": 30000,
                "inject_max_bytes": 4000,
                "inject_sub_agents": true,
                "board_max_bytes": 2097152,
                "auto_publish": true,
                "allow_worktrees": false,
            }
        }))
        .is_ok());
        /* camelCase aliases are accepted for the same knobs, matching the
         * other sections that expose both spellings. */
        assert!(validate_policy(&serde_json::json!({
            "collab": {
                "enforcement": "strict_lease",
                "maxLeaseTtlMs": 60000,
                "defaultLeaseTtlMs": 60000,
                "autoClaimTtlMs": 15000,
                "injectMaxBytes": 0,
                "injectSubAgents": false,
                "boardMaxBytes": 4096,
                "autoPublish": false,
                "allowWorktrees": true,
            }
        }))
        .is_ok());
        /* Every enforcement mode the plugin implements. */
        for mode in ["strict_lease", "auto_claim", "advisory", "off"] {
            assert!(
                validate_policy(&serde_json::json!({"collab":{"enforcement":mode}})).is_ok(),
                "{mode} must be accepted"
            );
        }
        /* A typo would silently fall back to auto_claim, so refuse it at set
         * time instead of guessing the operator's intent. */
        let e = validate_policy(&serde_json::json!({"collab":{"enforcement":"strict"}}))
            .expect_err("unknown enforcement must be refused");
        assert!(e.contains("collab.enforcement"), "{e}");
        let e = validate_policy(&serde_json::json!({"collab":{"enforce":true}}))
            .expect_err("an unknown collab key must be refused");
        assert!(e.contains("collab.enforce"), "{e}");
        let e = validate_policy(&serde_json::json!({"collab":{"max_lease_ttl_ms":"5m"}}))
            .expect_err("a string TTL must be refused");
        assert!(e.contains("collab.max_lease_ttl_ms"), "{e}");
    }

    /* ── PLAN-DRONES-MAVLINK §4.3: the `hardware` section ─────────── */

    #[test]
    fn hardware_section_accepts_the_documented_shape() {
        assert!(validate_policy(&serde_json::json!({
            "hardware": {
                "enabled": false,
                "devices": {
                    "mode": "allowlist",
                    "allow": [
                        {"path": "udp:192.168.1.20:14550", "class": "mavlink-udp"},
                        {"path": "/dev/ttyAMA0", "class": "uart", "baud": 57600},
                    ],
                },
                "mavlink": {
                    "mode": "observe",
                    "send": ["HEARTBEAT", "COMMAND_LONG"],
                    "deny": ["PARAM_SET", "MAV_CMD_DO_MOTOR_TEST"],
                    "rateLimits": {"COMMAND_*": "10Hz", "HEARTBEAT": "1Hz"},
                },
                "bounds": {"maxSpeedMs": 30, "maxAltRelM": 120, "maxYawRateDs": 180, "geofenceRadiusM": 500},
                "approval": "off",
            }
        }))
        .is_ok());
        /* Every documented shorthand for the two modes. */
        for mode in ["off", "allowlist", "allow-list", "allow"] {
            assert!(validate_policy(&serde_json::json!({"hardware":{"devices":{"mode":mode}}})).is_ok());
        }
        for mode in ["off", "observe", "allowlist"] {
            assert!(validate_policy(&serde_json::json!({"hardware":{"mavlink":{"mode":mode}}})).is_ok());
        }
        for mode in ["off", "every", "once-per-run"] {
            assert!(validate_policy(&serde_json::json!({"hardware":{"approval":mode}})).is_ok());
        }
        /* A disabled section with nothing else is valid — that is the default. */
        assert!(validate_policy(&serde_json::json!({"hardware":{"enabled":false}})).is_ok());
    }

    #[test]
    fn hardware_section_typos_are_refused_not_ignored() {
        /* The whole point of P1-15 applied to the gate: a misspelt key would
         * read as "no rule" and let a frame through unjudged. */
        let e = validate_policy(&serde_json::json!({"hardware":{"enabeld":true}}))
            .expect_err("misspelt enabled must be refused");
        assert!(e.contains("hardware.enabeld"), "{e}");

        let e = validate_policy(&serde_json::json!({"hardware":{"mavlink":{"sendd":["HEARTBEAT"]}}}))
            .expect_err("misspelt send must be refused");
        assert!(e.contains("hardware.mavlink.sendd"), "{e}");

        /* An unknown mode would fall back to Off in the resolver — refuse it
         * while the operator is still looking at the file. */
        assert!(validate_policy(&serde_json::json!({"hardware":{"mavlink":{"mode":"send"}}})).is_err());

        /* A device entry without a path would silently vanish from the
         * allowlist; a bad class/baud would be ignored. Both must refuse. */
        let e = validate_policy(&serde_json::json!({"hardware":{"devices":{"allow":[{"class":"uart"}]}}}))
            .expect_err("an allowlist entry without a path must be refused");
        assert!(e.contains("path"), "{e}");
        assert!(validate_policy(&serde_json::json!({
            "hardware":{"devices":{"allow":[{"path":"/dev/x","baud":"fast"}]}}
        }))
        .is_err());
        assert!(validate_policy(&serde_json::json!({
            "hardware":{"devices":{"allow":[{"path":"/dev/x","klass":"uart"}]}}
        }))
        .is_err());

        /* rateLimits is an object of strings, not a list or a nested object. */
        assert!(validate_policy(&serde_json::json!({"hardware":{"mavlink":{"rateLimits":["1Hz"]}}})).is_err());
        assert!(validate_policy(&serde_json::json!({"hardware":{"mavlink":{"rateLimits":{"X":10}}}})).is_err());

        /* Bounds are numbers. */
        assert!(validate_policy(&serde_json::json!({"hardware":{"bounds":{"maxAltRelM":"120m"}}})).is_err());
    }

    /* ── PLAN-DRONES-MAVLINK §4.3: evaluate() vs the gate ────────── */

    #[cfg(feature = "robotics")]
    #[test]
    fn evaluate_hardware_send_names_the_same_rule_the_gate_enforces() {
        let p = serde_json::json!({
            "hardware": {
                "enabled": true,
                "devices": { "mode": "allowlist",
                             "allow": [{ "path": "udp:127.0.0.1:14550", "class": "mavlink-udp" }] },
                "mavlink": { "mode": "allowlist", "send": ["COMMAND_*", "HEARTBEAT"] },
                "bounds": { "maxSpeedMs": 10, "maxAltRelM": 50, "maxYawRateDs": 90, "geofenceRadiusM": 300 }
            }
        });
        // A permanent deny answers even with no telemetry at all.
        let d = evaluate(
            &serde_json::json!({"op":"hardware.send","device":"udp:127.0.0.1:14550",
                                "message":"COMMAND_LONG","command":"MAV_CMD_DO_MOTOR_TEST"}),
            &p,
        );
        assert_eq!(d["decision"], "deny");
        assert_eq!(d["rule"], "R-HW/deny/always");

        // An out-of-bounds takeoff names the bounds rule.
        let d = evaluate(
            &serde_json::json!({"op":"hardware.send","device":"udp:127.0.0.1:14550",
                                "message":"COMMAND_LONG","command":"MAV_CMD_NAV_TAKEOFF","alt":999}),
            &p,
        );
        assert_eq!(d["decision"], "deny");
        assert_eq!(d["rule"], "R-HW/bounds/maxAltRelM");

        // An in-bounds takeoff is allowed once the request carries a live fix
        // (the fail-closed rules answer as they would on a cold link otherwise).
        let d = evaluate(
            &serde_json::json!({"op":"hardware.send","device":"udp:127.0.0.1:14550",
                                "message":"COMMAND_LONG","command":"MAV_CMD_NAV_TAKEOFF","alt":10}),
            &p,
        );
        assert_eq!(d["decision"], "allow", "{d}");

        // A device outside the allowlist is refused before anything else.
        let d = evaluate(
            &serde_json::json!({"op":"hardware.send","device":"udp:10.0.0.9:14550",
                                "message":"HEARTBEAT"}),
            &p,
        );
        assert_eq!(d["rule"], "R-HW/devices.allow");
    }

    #[cfg(feature = "robotics")]
    #[test]
    fn evaluate_hardware_send_reads_the_supplied_state() {
        let p = serde_json::json!({
            "hardware": {
                "enabled": true,
                "devices": { "mode": "allowlist",
                             "allow": [{ "path": "udp:127.0.0.1:14550", "class": "mavlink-udp" }] },
                "mavlink": { "mode": "allowlist", "send": ["SET_POSITION_TARGET_*"] }
            }
        });
        let req = serde_json::json!({
            "op": "hardware.send", "device": "udp:127.0.0.1:14550",
            "message": "SET_POSITION_TARGET_GLOBAL_INT",
            "lat": 52.1234, "lon": 4.1234, "alt": 20.0,
            "state": { "gps_fix_type": 3, "gps_hdop": 0.8, "gps_age_ms": 10, "home": [52.1234, 4.1234] }
        });
        let d = evaluate(&req, &p);
        assert_eq!(d["decision"], "allow", "{d}");

        // The same question with a 2D fix is refused, naming the fail-closed rule.
        let mut weak = req.clone();
        weak["state"]["gps_fix_type"] = serde_json::json!(2);
        let d = evaluate(&weak, &p);
        assert_eq!(d["decision"], "deny");
        assert_eq!(d["rule"], "R-HW/failClosed");
    }

    /* ── AUDIT-2026-10-31 P1-6: evaluate() vs the gate ───────────── */

    #[test]
    fn evaluate_reads_fs_write_the_way_the_gate_does() {
        /* The audit's "write off" payload was the boolean form; the evaluator
         * used to answer "allow" while gate_fs refused the write. */
        let p = serde_json::json!({"fs":{"write":false}});
        assert_eq!(eval(serde_json::json!({"op":"fs.write","path":"/etc/hosts"}), p.clone()), "deny");
        assert_eq!(rule(serde_json::json!({"op":"fs.write","path":"/etc/hosts"}), p), "R7.6/fs.write");
        /* An unknown mode fails closed on both sides. */
        let typo = serde_json::json!({"fs":{"write":"readonly"}});
        assert_eq!(eval(serde_json::json!({"op":"fs.write","path":"/tmp/x"}), typo.clone()), "deny");
        assert_eq!(rule(serde_json::json!({"op":"fs.write","path":"/tmp/x"}), typo), "R7.6/fs.write");
        /* An inline allowlist is "allowlist", not "no rule". */
        let inline = serde_json::json!({"fs":{"write":["/work/proj"]}});
        assert_eq!(eval(serde_json::json!({"op":"fs.write","path":"/work/proj/a"}), inline.clone()), "allow");
        assert_eq!(eval(serde_json::json!({"op":"fs.write","path":"/etc/hosts"}), inline), "deny");
        /* workspace confines to fs.roots and the cwd — a path under neither
         * is denied, which is what gate_fs enforces. */
        let ws = serde_json::json!({"fs":{"roots":["/work/proj"],"write":"workspace"}});
        assert_eq!(eval(serde_json::json!({"op":"fs.write","path":"/etc/hosts"}), ws.clone()), "deny");
        assert_eq!(eval(serde_json::json!({"op":"fs.write","path":"/work/proj/a"}), ws), "allow");
    }

    #[test]
    fn evaluate_will_not_allow_a_net_fetch_it_cannot_judge() {
        /* The audit asked {op:'net.fetch', target:'example.com'} — a field the
         * evaluator never reads — while the policy had net.deny, and got
         * "allow" from an API whose own fetch was denied. */
        let p = serde_json::json!({"net":{"deny":["example.com"]}});
        let d = evaluate(&serde_json::json!({"op":"net.fetch","target":"example.com"}), &p);
        assert_eq!(d.get("decision").and_then(|v| v.as_str()), Some("deny"));
        assert_eq!(d.get("rule").and_then(|v| v.as_str()), Some("R7.1/net.host-required"));
        /* SSRF is ON by default (R7.1/net.ssrf, AUDIT-2026-11-08 §2.6), so an
         * empty policy still HAS network rules and a host-less fetch cannot be
         * judged: it is refused. Only a policy that switches the guard off has
         * nothing to judge. */
        assert_eq!(eval(serde_json::json!({"op":"net.fetch"}), serde_json::json!({})), "deny");
        assert_eq!(
            eval(serde_json::json!({"op":"net.fetch"}), serde_json::json!({"net":{"ssrf":false}})),
            "allow"
        );
        /* net.ssrf refuses an internal IP literal without a resolver. */
        let ssrf = serde_json::json!({"net":{"ssrf":true}});
        let d = evaluate(&serde_json::json!({"op":"net.fetch","host":"169.254.169.254"}), &ssrf);
        assert_eq!(d.get("decision").and_then(|v| v.as_str()), Some("deny"));
        assert_eq!(d.get("rule").and_then(|v| v.as_str()), Some("R7.1/net.ssrf"));
        assert_eq!(eval(serde_json::json!({"op":"net.fetch","host":"8.8.8.8"}), ssrf), "allow");
        /* allow_private:false is the same switch spelled the other way. */
        let ap = serde_json::json!({"net":{"allow_private":false}});
        assert_eq!(eval(serde_json::json!({"op":"net.fetch","host":"10.0.0.1"}), ap), "deny");
    }

    #[test]
    fn lexical_clean_folds_dot_segments() {
        assert_eq!(lexical_clean(Path::new("/a/b/../c/./d")), PathBuf::from("/a/c/d"));
        assert_eq!(lexical_clean(Path::new("a/./b")), PathBuf::from("a/b"));
    }

    /* ── secrets: a missing value and an unusable source differ ────── */

    #[test]
    fn secret_source_failures_are_distinct_from_a_missing_secret() {
        /* An absent value is the documented "not set" answer. */
        let env = serde_json::json!({"secrets":{"source":"env"}});
        assert!(
            resolve_secret(&env, "SOFUU_DEFINITELY_NOT_SET_9C1F")
                .expect("the env source always answers")
                .is_none()
        );

        /* A source this runtime cannot serve is an unavailable BACKEND, not
         * a missing value — the schema accepts "keychain"/"host", the
         * runtime implements neither, so the caller must be told which. */
        let keychain = serde_json::json!({"secrets":{"source":"keychain"}});
        let e = resolve_secret(&keychain, "TOKEN").expect_err("keychain is not implemented");
        assert_eq!(e.code, "E_CAP_MISSING");
        assert_eq!(e.rule, "R7.5/secrets.source");

        /* A file source with no file is a configuration error. */
        let nofile = serde_json::json!({"secrets":{"source":"file"}});
        let e = resolve_secret(&nofile, "TOKEN").expect_err("secrets.file is required");
        assert_eq!(e.code, "E_CONFIG");

        /* A file that cannot be read is an I/O failure, not "not set". */
        let missing = serde_json::json!({
            "secrets":{"source":"file","file":"/nonexistent/sofuu/policy-secrets.json"}
        });
        let e = resolve_secret(&missing, "TOKEN").expect_err("the file must be read");
        assert_eq!(e.code, "E_IO");

        let dir = std::env::temp_dir();
        let bad = dir.join(format!("sofuu-policy-secret-{}.json", std::process::id()));
        std::fs::write(&bad, b"not json").expect("write");
        let badp = serde_json::json!({
            "secrets":{"source":"file","file": bad.to_string_lossy()}
        });
        let e = resolve_secret(&badp, "TOKEN").expect_err("the file must parse");
        assert_eq!(e.code, "E_CONFIG");
        let _ = std::fs::remove_file(&bad);

        /* A readable file answers the value; a name it does not carry is
         * still "not set". */
        let good = dir.join(format!("sofuu-policy-secret-{}-good.json", std::process::id()));
        std::fs::write(&good, br#"{"TOKEN":"v"}"#).expect("write");
        let goodp = serde_json::json!({
            "secrets":{"source":"file","file": good.to_string_lossy()}
        });
        assert_eq!(
            resolve_secret(&goodp, "TOKEN").expect("the file parses"),
            Some("v".to_string())
        );
        assert!(
            resolve_secret(&goodp, "OTHER").expect("the file parses").is_none(),
            "a name the file does not carry is not set, not an error"
        );
        let _ = std::fs::remove_file(&good);
    }
}

#[cfg(test)]
mod ssrf_class_tests {
    use super::*;
    use std::net::IpAddr;

    fn cls(s: &str) -> Option<&'static str> {
        ip_internal_class(s.parse::<IpAddr>().unwrap())
    }

    fn dec(req: serde_json::Value, p: &serde_json::Value) -> String {
        evaluate(&req, p)
            .get("decision")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    }

    /// AG-110 (AUDIT-2026-11-08, JR-090/JR-092): each internal family has its
    /// own label, IPv6 loopback included, and public addresses have none.
    #[test]
    fn internal_addresses_are_classified_individually() {
        assert_eq!(cls("169.254.169.254"), Some("cloud metadata"));
        assert_eq!(cls("127.0.0.1"), Some("loopback"));
        assert_eq!(cls("::1"), Some("loopback"));
        assert_eq!(cls("10.1.2.3"), Some("private"));
        assert_eq!(cls("192.168.1.1"), Some("private"));
        assert_eq!(cls("172.16.0.1"), Some("private"));
        assert_eq!(cls("100.64.0.1"), Some("CGNAT"));
        assert_eq!(cls("169.254.1.1"), Some("link-local"));
        assert_eq!(cls("fd00::1"), Some("unique-local"));
        assert_eq!(cls("::ffff:127.0.0.1"), Some("loopback"));
        assert_eq!(cls("8.8.8.8"), None);
        assert_eq!(cls("2606:4700::1111"), None);
    }

    /// net.allow_loopback exempts loopback ONLY: the metadata endpoint stays
    /// refused, and the denial names the class it refused.
    #[test]
    fn allow_loopback_exempts_loopback_but_not_metadata() {
        let p = serde_json::json!({"net":{"ssrf":true,"allow_loopback":true}});
        assert_eq!(dec(serde_json::json!({"op":"net.fetch","host":"127.0.0.1"}), &p), "allow");
        assert_eq!(dec(serde_json::json!({"op":"net.fetch","host":"::1"}), &p), "allow");
        assert_eq!(dec(serde_json::json!({"op":"net.fetch","host":"169.254.169.254"}), &p), "deny");
        assert_eq!(dec(serde_json::json!({"op":"net.fetch","host":"10.0.0.1"}), &p), "deny");
        let strict = serde_json::json!({"net":{"ssrf":true}});
        /* SOFUU_ALLOW_LOOPBACK is the process-wide escape hatch for local
         * fixtures and it is applied after the policy document, so it wins
         * here by design. The make test-rust target sets it (the HTTP client
         * tests need a loopback listener); a plain cargo test does not. Assert
         * whichever precedence is in force rather than pinning the ambient
         * environment, so the suite is green either way. */
        if std::env::var_os("SOFUU_ALLOW_LOOPBACK").is_some() {
            assert_eq!(
                dec(serde_json::json!({"op":"net.fetch","host":"127.0.0.1"}), &strict),
                "allow",
                "the env escape hatch outranks the policy document"
            );
        } else {
            let d = evaluate(&serde_json::json!({"op":"net.fetch","host":"127.0.0.1"}), &strict);
            assert_eq!(
                d.get("reason").and_then(|v| v.as_str()),
                Some("host '127.0.0.1' is a loopback address and net.ssrf is on")
            );
        }
    }

    #[test]
    fn env_policy_schema_allow_deny_and_evaluate() {
        let ok = serde_json::json!({"env":{"allow":["SOFUU_*","HOME"],"deny":["SOFUU_SECRET_*"]}});
        assert!(validate_policy(&ok).is_ok(), "{:?}", validate_policy(&ok));
        assert!(validate_policy(&serde_json::json!({"env":{"allow":"HOME"}})).is_err());
        assert!(validate_policy(&serde_json::json!({"env":{"denny":["X"]}})).is_err());
        assert!(env_name_allowed(&ok, "HOME"));
        assert!(env_name_allowed(&ok, "SOFUU_MODEL"));
        assert!(!env_name_allowed(&ok, "SOFUU_SECRET_TOKEN"));
        assert!(!env_name_allowed(&ok, "PATH"));
        // deny wins over allow even on an explicit overlap
        let overlap = serde_json::json!({"env":{"allow":["*"],"deny":["OPENAI_API_KEY"]}});
        assert!(!env_name_allowed(&overlap, "OPENAI_API_KEY"));
        assert!(env_name_allowed(&overlap, "PATH"));
        // no rules preserve the legacy full environment
        assert!(env_name_allowed(&serde_json::json!({}), "ANYTHING"));
        // evaluator parity
        let d = evaluate(&serde_json::json!({"op":"env.read","name":"SOFUU_SECRET_TOKEN"}), &ok);
        assert_eq!(d["decision"], "deny");
        assert_eq!(d["rule"], "R7.6/env.deny");
        let d = evaluate(&serde_json::json!({"op":"env.read","name":"PATH"}), &ok);
        assert_eq!(d["decision"], "deny");
        assert_eq!(d["rule"], "R7.6/env.allow");
        let d = evaluate(&serde_json::json!({"op":"env.read","name":"HOME"}), &ok);
        assert_eq!(d["decision"], "allow");
    }

    #[test]
    fn mcp_server_binary_pin_rejects_path_and_hash_mismatch() {
        let dir = std::env::temp_dir().join(format!("sofuu-mcp-pin-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bin = dir.join("srv-bin");
        let _ = std::fs::write(&bin, b"#!/bin/sh\nexit 0\n");
        let canonical = std::fs::canonicalize(&bin).unwrap();
        let hash = crate::rt::wal::sha256_file(&canonical.to_string_lossy()).unwrap();
        let policy = serde_json::json!({
            "mcp": {"servers": {"allow": [{
                "name": "srv",
                "path": canonical.to_string_lossy(),
                "sha256": hash
            }]}}
        })
        .to_string();
        unsafe {
            let rt = qjs::JS_NewRuntime();
            let ctx = qjs::JS_NewContext(rt);
            let global = qjs::sofuu_js_get_global_object(ctx);
            let cpol = std::ffi::CString::new(policy).unwrap_or_default();
            let v = qjs::sofuu_js_new_string(ctx, cpol.as_ptr());
            qjs::sofuu_js_set_property_str(ctx, global, c"__sofuu_policy_json".as_ptr(), v);
            qjs::sofuu_js_free_value(ctx, global);
            let args = vec![canonical.to_string_lossy().into_owned()];
            assert!(gate_mcp_server(ctx, "srv", &args).is_ok());
            assert!(gate_mcp_server(ctx, "other", &args).is_err());
            let wrong = vec!["/bin/sh".to_string()];
            assert!(gate_mcp_server(ctx, "srv", &wrong).is_err());
            qjs::JS_FreeContext(ctx);
            qjs::JS_FreeRuntime(rt);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

}
