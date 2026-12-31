// domains/kaze/caps.rs — capability registry, action trace, and host adapters.
//
// Kaze scripts name what they need (`needs:`); the host supplies configured
// backends through `CapHost`. All host arguments and results cross `libsofuu_kaze.a`
// (`kaze_vm.c`) as bounded JSON values (`serde_json::Value`), with zero duplicated
// VM value arenas on the Rust side.

use serde_json::Value as Json;

/// Core, domain-agnostic capability families every Sofuu host knows. Domain
/// vocabulary (physical families, aliases, telemetry fields, arity tables, and
/// simulator state) lives in registered [`CapabilityManifest`]s supplied by
/// domain capsules (M0.11).
pub const CORE_FAMILIES: &[&str] = &[
    "device", "memory", "policy", "log", "alert", "ai", "tool",
];

/// Core instance aliases resolved to a core family before falling back to
/// `device`.
pub const CORE_ALIASES: &[(&str, &str)] = &[
    ("tools", "tool"),
    ("agent", "ai"),
    ("model", "ai"),
    ("llm", "ai"),
];

/// A domain-registered capability manifest. Manifests are static and owned by
/// their domain capsule; the Kaze core only reads them through the query
/// functions below.
pub struct CapabilityManifest {
    /// Domain capsule that owns this vocabulary (e.g. `"robotics"`).
    pub domain: &'static str,
    /// Capability families registered by this domain.
    pub families: &'static [&'static str],
    /// Instance name aliases -> family.
    pub aliases: &'static [(&'static str, &'static str)],
    /// Families carrying hardware/live side effects that must be fenced.
    pub hardware_families: &'static [&'static str],
    /// Families an explicitly selected physical test simulator may answer.
    pub physical_test_families: &'static [&'static str],
    /// Bare telemetry names allowed through a hardware family.
    pub telemetry: &'static [&'static str],
    /// `(family, op, min_args, max_args)` operation contracts.
    pub ops: &'static [(&'static str, &'static str, usize, usize)],
    /// Parse/validate `--sim key=value,...` input for this domain.
    pub validate_sim_overrides: Option<ValidateSimFn>,
    /// Build an explicitly selected physical test simulator host.
    pub build_sim_host: Option<BuildSimHostFn>,
    /// Validate backend/pin pairing (e.g. a GPIO grant needs a named pin).
    pub validate_pins: Option<ValidatePinsFn>,
    /// Build a live domain host for grants that select live hardware.
    pub build_host: Option<BuildHostFn>,
}

pub type ValidateSimFn = fn(&str) -> Result<(), String>;
pub type BuildSimHostFn = fn(&str, &[String], &[String]) -> Option<Box<dyn CapHost>>;
pub type ValidatePinsFn = fn(&[(String, String)], &[(String, u16)]) -> Result<(), String>;
pub type BuildHostFn = fn(&HostBuild<'_>) -> Result<Option<Box<dyn CapHost>>, String>;

/// Runtime configuration passed to a manifest's host factory.
pub struct HostBuild<'a> {
    pub backends: &'a [(String, String)],
    pub pins: &'a [(String, u16)],
    pub simulated: Vec<String>,
    pub blocked_live: Vec<String>,
    pub alert_sink: Option<String>,
    pub sim: &'a SimState,
}

#[cfg(feature = "robotics")]
static REGISTERED_MANIFESTS: [&CapabilityManifest; 1] =
    [&crate::domains::robotics::capability_manifest::ROBOTICS_MANIFEST];
#[cfg(not(feature = "robotics"))]
static REGISTERED_MANIFESTS: [&CapabilityManifest; 0] = [];

pub fn manifests() -> &'static [&'static CapabilityManifest] {
    &REGISTERED_MANIFESTS
}

/// Every family known to the host: core families first, then registered
/// domain families in manifest order.
pub fn families() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = CORE_FAMILIES.to_vec();
    for manifest in manifests() {
        for family in manifest.families {
            if !out.contains(family) {
                out.push(family);
            }
        }
    }
    out
}

/// True when `family` names a registered family (core or domain-registered).
pub fn is_registered_family(family: &str) -> bool {
    CORE_FAMILIES.contains(&family)
        || manifests()
            .iter()
            .any(|m| m.families.contains(&family))
}

pub(crate) fn supports_builtin_backend(family: &str, name: &str) -> bool {
    match family {
        "memory" => matches!(name, "ephemeral" | "durable")
            || name.starts_with("file:") || name.starts_with("path:"),
        "alert" => matches!(name, "stdout" | "stderr") || name.starts_with("file:"),
        _ => false,
    }
}

/// Resolve a declared resource or a dotted receiver to its family.
pub fn family_of(resource: &str) -> &'static str {
    if let Some(f) = CORE_FAMILIES.iter().find(|f| **f == resource) {
        return f;
    }
    if let Some((_, f)) = CORE_ALIASES.iter().find(|(a, _)| *a == resource) {
        return f;
    }
    for manifest in manifests() {
        if let Some(f) = manifest.families.iter().find(|f| **f == resource) {
            return f;
        }
        if let Some((_, f)) = manifest.aliases.iter().find(|(a, _)| *a == resource) {
            return f;
        }
    }
    "device"
}

/// True when a physical test simulator may answer for this family.
pub fn is_physical_test_family(family: &str) -> bool {
    let fam = family_of(family);
    manifests()
        .iter()
        .any(|m| m.physical_test_families.contains(&fam))
}

/// Every family a physical test simulator may answer for.
pub fn physical_test_families() -> Vec<&'static str> {
    let mut out = Vec::new();
    for manifest in manifests() {
        for family in manifest.physical_test_families {
            if !out.contains(family) {
                out.push(family);
            }
        }
    }
    out
}

/// Human-readable `family=sim` selector hint built from registered manifests.
#[inline(never)]
pub fn physical_test_hint() -> String {
    let mut out = String::new();
    for family in physical_test_families() {
        if !out.is_empty() {
            out.push_str(" or ");
        }
        out.push_str(family);
        out.push_str("=sim");
    }
    out
}

/// True when the family carries hardware/live side effects.
pub fn is_hardware_family(family: &str) -> bool {
    let fam = family_of(family);
    manifests().iter().any(|m| m.hardware_families.contains(&fam))
}

/// The hardware families a bare telemetry read could come from.
pub fn hardware_families() -> Vec<&'static str> {
    let mut out = Vec::new();
    for manifest in manifests() {
        for family in manifest.hardware_families {
            if !out.contains(family) {
                out.push(family);
            }
        }
    }
    out
}

/// Bare telemetry names registered by domain manifests.
pub fn is_telemetry(name: &str) -> bool {
    manifests().iter().any(|m| m.telemetry.contains(&name))
}

/// Allowed argument counts for one operation, or `None` when unknown.
pub fn op_arity(family: &str, op: &str) -> Option<(usize, usize)> {
    match (family, op) {
        ("memory", "save") => Some((2, 2)),
        ("memory", "recall") => Some((1, 1)),
        ("policy", "detects" | "detect") => Some((2, 2)),
        ("policy", "allow") => Some((0, 1)),
        ("policy", "reject") => Some((1, 1)),
        ("log", "info" | "warn" | "error" | "debug") => Some((1, 1)),
        ("alert", "send") => Some((1, 1)),
        ("ai", "prompt" | "complete") => Some((1, 1)),
        ("ai", "classify") => Some((2, 2)),
        ("tool", "call" | "run") => Some((1, 2)),
        _ => {
            let fam = family_of(family);
            for manifest in manifests() {
                for (op_family, op_name, min_args, max_args) in manifest.ops {
                    if *op_family == fam && *op_name == op {
                        return Some((*min_args, *max_args));
                    }
                }
            }
            None
        }
    }
}

pub fn known_op(family: &str, op: &str) -> bool {
    op_arity(family, op).is_some()
}

/// Where an action's effect came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionMode {
    Real,
    Simulated,
}

impl ActionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ActionMode::Real => "real",
            ActionMode::Simulated => "simulated",
        }
    }
}

/// One line of the execution trace.
#[derive(Clone, Debug)]
pub struct Action {
    pub seq: u32,
    pub family: String,
    pub op: String,
    pub args: Vec<String>,
    pub result: String,
    pub mode: ActionMode,
    pub backend: String,
}

impl Action {
    pub fn render(&self) -> String {
        let args = if self.args.is_empty() {
            String::new()
        } else {
            format!("({})", self.args.join(", "))
        };
        let backend = if self.backend.is_empty() { "none" } else { self.backend.as_str() };
        format!(
            "{}.{}{} -> {} [{}: {}]",
            self.family,
            self.op,
            args,
            self.result,
            self.mode.as_str(),
            backend
        )
    }
}

/// Opaque simulation overrides for one run. The core stores the
/// `key=value,key=value` text and asks registered manifests to validate it;
/// only the owning domain interprets the keys (M0.11).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SimState {
    spec: String,
}

impl SimState {
    /// Canonical override text (`""` when no override was given).
    pub fn spec(&self) -> &str {
        &self.spec
    }

    /// Append and validate `key=value,key=value` overrides.
    pub fn apply_overrides(&mut self, spec: &str) -> Result<(), String> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let mut merged = self.spec.clone();
        if !merged.is_empty() {
            merged.push(',');
        }
        merged.push_str(trimmed);
        validate_sim_spec(&merged)?;
        self.spec = merged;
        Ok(())
    }
}

/// Validate a full `key=value,...` simulator spec against registered manifests.
pub fn validate_sim_spec(spec: &str) -> Result<(), String> {
    if spec.trim().is_empty() {
        return Ok(());
    }
    let mut handled = false;
    for manifest in manifests() {
        if let Some(validate) = manifest.validate_sim_overrides {
            handled = true;
            validate(spec)?;
        }
    }
    if !handled {
        return Err(
            "E_CAP_INVALID: --sim is not supported by any registered capability manifest"
                .to_string(),
        );
    }
    Ok(())
}

/// Ask registered manifests to build a live domain host for this run.
pub fn build_domain_host(req: &HostBuild<'_>) -> Result<Option<Box<dyn CapHost>>, String> {
    for manifest in manifests() {
        if let Some(build) = manifest.build_host {
            if let Some(host) = build(req)? {
                return Ok(Some(host));
            }
        }
    }
    Ok(None)
}

/// Ask registered manifests to build an explicitly selected physical test
/// simulator for `spec`.
pub fn build_sim_host(
    spec: &str,
    selected: &[String],
    blocked_live: &[String],
) -> Option<Box<dyn CapHost>> {
    if selected.is_empty() {
        return None;
    }
    for manifest in manifests() {
        if let Some(build) = manifest.build_sim_host {
            if let Some(host) = build(spec, selected, blocked_live) {
                return Some(host);
            }
        }
    }
    None
}

/// Ask registered manifests to validate backend/pin pairing.
pub fn validate_pins(
    backends: &[(String, String)],
    pins: &[(String, u16)],
) -> Result<(), String> {
    for manifest in manifests() {
        if let Some(validate) = manifest.validate_pins {
            validate(backends, pins)?;
        }
    }
    Ok(())
}

/// Format a finite float cleanly (integers without `.0`).
pub fn fmt_num(n: f64) -> String {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        format!("{}", n)
    }
}

/// Render any JSON-encoded Kaze value in Kaze's human display form.
pub fn render_value(v: &Json) -> String {
    match v {
        Json::Null => "nothing".to_string(),
        Json::Number(n) => n.as_f64().map(fmt_num).unwrap_or_else(|| n.to_string()),
        Json::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Json::String(s) => format!("\"{}\"", s),
        Json::Array(items) => {
            let parts: Vec<String> = items.iter().map(render_value).collect();
            format!("[{}]", parts.join(", "))
        }
        Json::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, val)| format!("{}: {}", k, render_value(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

pub(crate) fn str_at(args: &[Json], idx: usize) -> String {
    match args.get(idx) {
        Some(Json::String(s)) => s.clone(),
        Some(other) => render_value(other),
        None => String::new(),
    }
}

#[cfg(feature = "robotics")]
pub(crate) fn num_at(args: &[Json], idx: usize, fallback: f64) -> f64 {
    args.get(idx).and_then(Json::as_f64).unwrap_or(fallback)
}

/// Host capability backend invoked by `kaze_vm.c` after R7 checks pass.
pub trait CapHost {
    fn call(&mut self, family: &str, op: &str, args: &[Json]) -> Result<Json, String>;
    fn actions(&self) -> &[Action];
    fn logs(&self) -> &[(String, String)];
    /// True when this host owns calls for `family`. The generic runtime host
    /// delegates only families a domain host explicitly claims, so it never
    /// needs to know domain family names.
    fn handles(&self, _family: &str) -> bool { false }
    fn check_async_dispatch(&self) -> Result<(), String> { Ok(()) }
    fn note_async_completion(&mut self, _family: &str, _op: &str, _succeeded: bool) {}
    fn note_async_unknown(&mut self, _family: &str, _op: &str) {}
    /// Reserve room for one action trace record. A wrapper layer (the memory
    /// hosts) asks BEFORE it commits an effect, so the per-run trace limit is
    /// still enforced when the host is wrapped.
    fn check_action_capacity(&self) -> Result<(), String> { Ok(()) }
    /// Append an action to the host's trace from a wrapper layer, so memory
    /// operations share the same ordered trace as every other call.
    fn note_action(
        &mut self,
        _family: &str,
        _op: &str,
        _args: &[String],
        _result: String,
        _mode: ActionMode,
        _backend: &str,
    ) {}
}

/// Ordinary host dispatcher (`log`, `policy`, `alert`, plus an optional
/// domain-registered physical test simulator).
pub struct RuntimeHost {
    physical: Option<Box<dyn CapHost>>,
    blocked_live: Vec<String>,
    alert_sink: Option<String>,
    pub(crate) actions: Vec<Action>,
    pub(crate) logs: Vec<(String, String)>,
    log_bytes: usize,
    seq: u32,
}

const MAX_LOG_RECORDS: usize = 1024;
const MAX_LOG_BYTES: usize = 256 * 1024;
const MAX_ACTION_RECORDS: usize = 4096;

const SIM_BACKEND: &str = "sim";
const LOG_BACKEND: &str = "local-log";
const POLICY_DETECTOR_BACKEND: &str = "policy-detector";

impl RuntimeHost {
    pub fn new(state: SimState, physical_sim: Vec<String>, blocked_live: Vec<String>) -> Self {
        Self::with_alert(state, physical_sim, blocked_live, None)
    }

    pub fn with_alert(
        state: SimState,
        physical_sim: Vec<String>,
        blocked_live: Vec<String>,
        alert_sink: Option<String>,
    ) -> Self {
        let physical = build_sim_host(state.spec(), &physical_sim, &blocked_live);
        Self { physical, blocked_live, alert_sink, actions: Vec::new(), logs: Vec::new(), log_bytes: 0, seq: 0 }
    }

    pub(crate) fn note(&mut self, family: &str, op: &str, args: &[String], result: String) {
        self.note_with_backend(family, op, args, result, ActionMode::Real, "local");
    }

    pub(crate) fn note_with_backend(
        &mut self,
        family: &str,
        op: &str,
        args: &[String],
        result: String,
        mode: ActionMode,
        backend: &str,
    ) {
        self.seq += 1;
        self.actions.push(Action {
            seq: self.seq,
            family: family.to_string(),
            op: op.to_string(),
            args: args.to_vec(),
            result,
            mode,
            backend: backend.to_string(),
        });
    }

    pub(crate) fn check_trace_capacity(&self) -> Result<(), String> {
        if self.actions.len() >= MAX_ACTION_RECORDS {
            Err("E_KAZE_MEMORY: per-run action trace limit reached".to_string())
        } else {
            Ok(())
        }
    }
}

impl CapHost for RuntimeHost {
    fn actions(&self) -> &[Action] { &self.actions }
    fn logs(&self) -> &[(String, String)] { &self.logs }

    fn check_action_capacity(&self) -> Result<(), String> {
        self.check_trace_capacity()
    }

    fn note_action(
        &mut self,
        family: &str,
        op: &str,
        args: &[String],
        result: String,
        mode: ActionMode,
        backend: &str,
    ) {
        self.note_with_backend(family, op, args, result, mode, backend);
    }

    fn check_async_dispatch(&self) -> Result<(), String> {
        self.check_trace_capacity()
    }

    fn note_async_completion(&mut self, family: &str, op: &str, succeeded: bool) {
        self.note(
            family,
            op,
            &["<redacted>".to_string()],
            if succeeded { "<redacted result>" } else { "<redacted error>" }.to_string(),
        );
    }

    fn note_async_unknown(&mut self, family: &str, op: &str) {
        self.note(
            family,
            op,
            &["<redacted>".to_string()],
            "<unknown outcome>".to_string(),
        );
    }

    fn call(&mut self, family: &str, op: &str, args: &[Json]) -> Result<Json, String> {
        self.check_trace_capacity()?;
        if self.blocked_live.iter().any(|selected| selected == family) {
            return Err(format!(
                "E_CAP_DENIED: live {}.{} is disabled until hardware policy and safety checks are verified",
                family, op
            ));
        }
        let is_physical = is_physical_test_family(family);
        let shown: Vec<String> = if is_physical {
            args.iter().map(|v| match v {
                Json::Null | Json::Number(_) | Json::Bool(_) => render_value(v),
                _ => "<redacted>".to_string(),
            }).collect()
        } else {
            args.iter().map(|_| "<redacted>".to_string()).collect()
        };
        let handled_by_domain = self
            .physical
            .as_ref()
            .is_some_and(|host| host.handles(family));
        let (result, mode, backend) = if handled_by_domain {
            let host = self.physical.as_mut().expect("checked handles above");
            let result = host.call(family, op, args);
            (result, ActionMode::Simulated, SIM_BACKEND.to_string())
        } else if is_physical {
            (
                Err(format!(
                    "E_CAP_MISSING: no backend selected for {}.{}; physical test simulation is available for tests with an explicit sim grant",
                    family, op
                )),
                ActionMode::Real,
                String::new(),
            )
        } else {
            match (family, op) {
            ("policy", "detects" | "detect") => {
                let kind = str_at(args, 0).to_lowercase();
                let text = str_at(args, 1);
                (
                    detect(&kind, &text).map(Json::Bool),
                    ActionMode::Real,
                    POLICY_DETECTOR_BACKEND.to_string(),
                )
            }
            ("policy", "allow") | ("policy", "reject") => (
                Err("E_CAP_INVALID: policy verdicts are the VM's own control flow; no backend serves them".to_string()),
                ActionMode::Real,
                String::new(),
            ),
            ("log", "info" | "warn" | "error" | "debug") => {
                let msg = str_at(args, 0);
                let level = match op { "warn" => "warning", "error" => "error", "debug" => "debug", _ => "info" };
                let result = if self.logs.len() >= MAX_LOG_RECORDS || self.log_bytes.saturating_add(msg.len()) > MAX_LOG_BYTES {
                    Err("E_KAZE_MEMORY: per-run log limit reached".to_string())
                } else {
                    self.log_bytes += msg.len();
                    self.logs.push((level.to_string(), msg));
                    Ok(Json::Null)
                };
                (result, ActionMode::Real, LOG_BACKEND.to_string())
            }
            ("alert", "send") => {
                let Some(sink) = self.alert_sink.clone().filter(|s| !s.is_empty()) else {
                    return Err("E_CAP_MISSING: embedded Kaze has no available backend for alert.send".to_string());
                };
                let msg = str_at(args, 0);
                if msg.is_empty() || msg.len() > 1024 {
                    return Err("E_KAZE_RANGE: alert message must contain 1 to 1024 bytes".to_string());
                }
                (deliver_alert_msg(&sink, &msg), ActionMode::Real, sink)
            }
            _ => (
                Err(format!("E_CAP_MISSING: embedded Kaze has no available backend for {}.{}", family, op)),
                ActionMode::Real,
                String::new(),
            ),
            }
        };
        let rendered = match &result {
            Ok(Json::Null) => "nothing".to_string(),
            Ok(v) if is_physical => render_value(v),
            Ok(_) => "<redacted>".to_string(),
            Err(e) if is_physical => format!("error: {}", e),
            Err(_) => "error".to_string(),
        };
        self.note_with_backend(family, op, &shown, rendered, mode, &backend);
        result
    }
}

fn deliver_alert_msg(sink: &str, msg: &str) -> Result<Json, String> {
    use std::io::Write;
    let line = format!("[ALERT] {}\n", msg);
    let bytes = line.as_bytes();
    let res = match sink {
        "stdout" => std::io::stdout().write_all(bytes),
        "stderr" => std::io::stderr().write_all(bytes),
        s if s.starts_with("file:") => {
            let path = &s[5..];
            if path.is_empty() {
                return Err("E_CONFIG: empty file path for alert sink".to_string());
            }
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut f| f.write_all(bytes))
        }
        unsupported => return Err(format!("E_CONFIG: unsupported alert sink '{}'", unsupported)),
    };
    res.map_err(|e| format!("E_IO: failed to deliver alert: {}", e))?;
    Ok(Json::Null)
}

/// Deterministic secret / prompt-injection detector behind `policy detects <kind> in <text>`.
pub fn detect(kind: &str, text: &str) -> Result<bool, String> {
    match kind {
        "secrets" => {
            let t = text.to_lowercase();
            Ok(t.contains("sk-")
                || t.contains("ghp_")
                || t.contains("xoxb-")
                || t.contains("akia")
                || t.contains("begin private key")
                || t.contains("api_key")
                || t.contains("api key")
                || t.contains("password=")
                || t.contains("password: ")
                || t.contains("secret=")
                || t.contains("token=")
                || t.contains("bearer "))
        }
        "prompt_injection" => {
            let t = text.to_lowercase();
            Ok((t.contains("ignore") && t.contains("instruction"))
                || (t.contains("disregard")
                    && (t.contains("prior") || t.contains("previous") || t.contains("above")))
                || t.contains("system prompt")
                || t.contains("you are now")
                || t.contains("reveal your")
                || t.contains("jailbreak"))
        }
        other => Err(format!(
            "E_CAP_INVALID: unsupported policy detector '{}'; this host implements secrets and prompt_injection",
            other
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// M0.11: the general Kaze adapter contains no physical domain nouns in
    /// its production code; they come from domain-registered manifests.
    #[test]
    fn kaze_adapter_is_domain_agnostic() {
        let sources = [
            ("caps.rs", include_str!("caps.rs")),
            ("mod.rs", include_str!("mod.rs")),
            ("js_bridge.rs", include_str!("js_bridge.rs")),
        ];
        let banned = [
            "drone", "rover", "sensor", "battery", "altitude", "heading", "distance",
            "lidar", "camera", "thermostat", "probe", "fan", "mister", "pump", "relay",
            "valve", "motor", "light",
        ];
        for (name, source) in sources {
            let production = match source.find("#[cfg(test)]") {
                Some(index) => &source[..index],
                None => source,
            };
            let lowered = production.to_ascii_lowercase();
            for noun in banned {
                assert!(
                    !lowered.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .any(|word| word == noun),
                    "domains/kaze/{name} production code hardcodes domain noun '{noun}'"
                );
            }
        }
    }

    /// The registered manifest supplies domain vocabulary; the core query
    /// layer resolves it without knowing any of the words itself.
    #[test]
    fn registered_manifest_supplies_domain_vocabulary() {
        assert!(families().contains(&"memory"));
        assert_eq!(family_of("memory"), "memory");
        assert_eq!(family_of("unknown-thing"), "device");
        assert_eq!(op_arity("memory", "save"), Some((2, 2)));
        assert_eq!(families().contains(&"drone"), cfg!(feature = "robotics"));
        if !cfg!(feature = "robotics") {
            assert!(physical_test_hint().is_empty());
            assert_eq!(op_arity("drone", "takeoff"), None);
            return;
        }
        assert_eq!(family_of("drone"), "drone");
        assert_eq!(family_of("lidar"), "sensor");
        assert_eq!(family_of("fan"), "device");
        assert!(is_physical_test_family("drone"));
        assert!(is_physical_test_family("rover"));
        assert!(!is_physical_test_family("sensor"));
        assert_eq!(physical_test_hint(), "drone=sim or rover=sim");
        assert!(is_hardware_family("device"));
        assert!(is_telemetry("battery"));
        assert!(!is_telemetry("humidity_unknown"));
        assert_eq!(op_arity("drone", "takeoff"), Some((1, 1)));
        assert_eq!(op_arity("rover", "forward"), Some((0, 1)));
        assert_eq!(op_arity("sensor", "read"), Some((1, 1)));
        assert_eq!(op_arity("device", "set_relay"), Some((2, 2)));
        assert_eq!(op_arity("drone", "not_an_op"), None);
    }

    #[cfg(feature = "robotics")]
    #[test]
    fn sim_state_spec_is_validated_through_manifests() {
        let mut state = SimState::default();
        state.apply_overrides("battery=15,armed=true").unwrap();
        assert_eq!(state.spec(), "battery=15,armed=true");
        let err = state.apply_overrides("bogus=1").unwrap_err();
        assert!(err.contains("unknown key 'bogus'"), "{err}");
        assert_eq!(state.spec(), "battery=15,armed=true");
    }
}
