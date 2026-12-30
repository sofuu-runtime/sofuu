// rt/boundary.rs — Universal Boundary Contract (boundary-v1).
//
// One table-driven outcome taxonomy, side-effect classification, deterministic
// recovery matrix, and propagated execution context shared across Sofuu's six
// architectural choke points (PLAN-UNIVERSAL-BOUNDARY-CONTRACT.md).
//
// Pure, compact, zero-generic hot path so the stripped release binary stays
// well within the 6.0 MiB ceiling.
//
// JS surface (JSON in, JSON out):
//   sofuu.boundary.codes()
//   sofuu.boundary.classify(code)
//   sofuu.boundary.decide({outcome, side_effect?, attempts_left?, has_fallback?, has_approval?})
//   sofuu.boundary.makeResult({...})
//   sofuu.boundary.childContext({parent, span_id?, child_ms?, margin_ms?})

use std::ffi::{CStr, CString};
use std::os::raw::c_int;

use serde_json::{json, Value};
use sofuu_ffi::qjs::{self, JSContext, JSValue, JSValueConst};

use crate::rt::diag_contract;

pub const BOUNDARY_SCHEMA: u32 = 1;
pub const HOST_BOUNDARY_VERSION: u32 = 1;
pub const DEFAULT_MARGIN_MS: u64 = 1000;

/// The 7 canonical outcomes (PLAN-UNIVERSAL-BOUNDARY-CONTRACT §3.1).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Ok = 0,
    Denied = 1,
    Invalid = 2,
    Transient = 3,
    OutcomeUnknown = 4,
    Cancelled = 5,
    Fatal = 6,
}

impl Outcome {
    pub const ALL: [Outcome; 7] = [
        Outcome::Ok,
        Outcome::Denied,
        Outcome::Invalid,
        Outcome::Transient,
        Outcome::OutcomeUnknown,
        Outcome::Cancelled,
        Outcome::Fatal,
    ];

    pub const fn from_u8(v: u8) -> Outcome {
        match v {
            0 => Outcome::Ok,
            1 => Outcome::Denied,
            2 => Outcome::Invalid,
            3 => Outcome::Transient,
            4 => Outcome::OutcomeUnknown,
            5 => Outcome::Cancelled,
            _ => Outcome::Fatal, // fail closed
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Outcome::Ok => "ok",
            Outcome::Denied => "denied",
            Outcome::Invalid => "invalid",
            Outcome::Transient => "transient",
            Outcome::OutcomeUnknown => "outcome_unknown",
            Outcome::Cancelled => "cancelled",
            Outcome::Fatal => "fatal",
        }
    }

    pub fn parse(s: &str) -> Option<Outcome> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ok" => Some(Outcome::Ok),
            "denied" => Some(Outcome::Denied),
            "invalid" => Some(Outcome::Invalid),
            "transient" => Some(Outcome::Transient),
            "outcome_unknown" | "outcomeunknown" => Some(Outcome::OutcomeUnknown),
            "cancelled" | "canceled" => Some(Outcome::Cancelled),
            "fatal" => Some(Outcome::Fatal),
            _ => None,
        }
    }

    pub const fn default_retryable(self) -> bool {
        matches!(self, Outcome::Transient)
    }

    pub const fn default_cli_exit(self) -> i32 {
        match self {
            Outcome::Ok => 0,
            Outcome::Denied => 13,
            Outcome::Invalid => 2,
            Outcome::Transient => 75,      // EX_TEMPFAIL
            Outcome::OutcomeUnknown => 70, // EX_SOFTWARE / operator reconcile
            Outcome::Cancelled => 130,     // caller abort
            Outcome::Fatal => 1,
        }
    }

    pub const fn default_http_status(self) -> u16 {
        match self {
            Outcome::Ok => 200,
            Outcome::Denied => 403,
            Outcome::Invalid => 400,
            Outcome::Transient => 503,
            Outcome::OutcomeUnknown => 502,
            Outcome::Cancelled => 499,
            Outcome::Fatal => 500,
        }
    }
}

/// The 5 side-effect / idempotency classes (§3.2). Missing class fails closed
/// to `IrreversibleExternal`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SideEffectClass {
    Pure = 0,
    ReadOnly = 1,
    IdempotentWrite = 2,
    NonIdempotentWrite = 3,
    #[default]
    IrreversibleExternal = 4,
}

impl SideEffectClass {
    pub const ALL: [SideEffectClass; 5] = [
        SideEffectClass::Pure,
        SideEffectClass::ReadOnly,
        SideEffectClass::IdempotentWrite,
        SideEffectClass::NonIdempotentWrite,
        SideEffectClass::IrreversibleExternal,
    ];

    pub const fn from_u8(v: u8) -> SideEffectClass {
        match v {
            0 => SideEffectClass::Pure,
            1 => SideEffectClass::ReadOnly,
            2 => SideEffectClass::IdempotentWrite,
            3 => SideEffectClass::NonIdempotentWrite,
            _ => SideEffectClass::IrreversibleExternal, // fail closed
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            SideEffectClass::Pure => "pure",
            SideEffectClass::ReadOnly => "read_only",
            SideEffectClass::IdempotentWrite => "idempotent_write",
            SideEffectClass::NonIdempotentWrite => "non_idempotent_write",
            SideEffectClass::IrreversibleExternal => "irreversible_external",
        }
    }

    pub fn parse(s: &str) -> Option<SideEffectClass> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pure" => Some(SideEffectClass::Pure),
            "read_only" | "readonly" => Some(SideEffectClass::ReadOnly),
            "idempotent_write" | "idempotentwrite" => Some(SideEffectClass::IdempotentWrite),
            "non_idempotent_write" | "nonidempotentwrite" => {
                Some(SideEffectClass::NonIdempotentWrite)
            }
            "irreversible_external" | "irreversibleexternal" | "irreversible" => {
                Some(SideEffectClass::IrreversibleExternal)
            }
            _ => None,
        }
    }
}

/// The 7 deterministic recovery actions (§3.3).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    NoFallback = 0,
    Retry = 1,
    Degrade = 2,
    FallbackRoute = 3,
    Escalate = 4,
    HaltAndPersist = 5,
    FailClosed = 6,
}

impl RecoveryAction {
    pub const fn from_u8(v: u8) -> RecoveryAction {
        match v {
            0 => RecoveryAction::NoFallback,
            1 => RecoveryAction::Retry,
            2 => RecoveryAction::Degrade,
            3 => RecoveryAction::FallbackRoute,
            4 => RecoveryAction::Escalate,
            5 => RecoveryAction::HaltAndPersist,
            _ => RecoveryAction::FailClosed, // fail closed
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            RecoveryAction::NoFallback => "no_fallback",
            RecoveryAction::Retry => "retry",
            RecoveryAction::Degrade => "degrade",
            RecoveryAction::FallbackRoute => "fallback_route",
            RecoveryAction::Escalate => "escalate",
            RecoveryAction::HaltAndPersist => "halt_and_persist",
            RecoveryAction::FailClosed => "fail_closed",
        }
    }

    pub fn parse(s: &str) -> Option<RecoveryAction> {
        match s.trim().to_ascii_lowercase().as_str() {
            "no_fallback" | "no_action" | "proceed" => Some(RecoveryAction::NoFallback),
            "retry" => Some(RecoveryAction::Retry),
            "degrade" => Some(RecoveryAction::Degrade),
            "fallback_route" => Some(RecoveryAction::FallbackRoute),
            "escalate" => Some(RecoveryAction::Escalate),
            "halt_and_persist" => Some(RecoveryAction::HaltAndPersist),
            "fail_closed" => Some(RecoveryAction::FailClosed),
            _ => None,
        }
    }
}

/// Caller identity stamped on `ExecContext`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CallerKind {
    #[default]
    UserCli,
    JsApp,
    Agent,
    Subagent,
    HttpTenant,
    McpServer,
    CabiHost,
    EmbeddedLang,
}

impl CallerKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            CallerKind::UserCli => "user_cli",
            CallerKind::JsApp => "js_app",
            CallerKind::Agent => "agent",
            CallerKind::Subagent => "subagent",
            CallerKind::HttpTenant => "http_tenant",
            CallerKind::McpServer => "mcp_server",
            CallerKind::CabiHost => "cabi_host",
            CallerKind::EmbeddedLang => "embedded_lang",
        }
    }

    pub fn parse(s: &str) -> Option<CallerKind> {
        match s.trim().to_ascii_lowercase().as_str() {
            "user_cli" => Some(CallerKind::UserCli),
            "js_app" => Some(CallerKind::JsApp),
            "agent" => Some(CallerKind::Agent),
            "subagent" => Some(CallerKind::Subagent),
            "http_tenant" => Some(CallerKind::HttpTenant),
            "mcp_server" => Some(CallerKind::McpServer),
            "cabi_host" => Some(CallerKind::CabiHost),
            "embedded_lang" => Some(CallerKind::EmbeddedLang),
            _ => None,
        }
    }
}

/// Propagated execution context (§3.4).
#[derive(Clone, Debug)]
pub struct ExecContext {
    pub schema: u32,
    pub run_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub caller: CallerKind,
    pub deadline_ms: Option<u64>,
    pub cancel_token_id: Option<u32>,
    pub mem_budget_bytes: Option<u64>,
    pub policy_scope: String,
    pub approval_receipts: Vec<String>,
    pub idempotency_key: Option<String>,
    pub fault_scope: Option<String>,
}

impl Default for ExecContext {
    fn default() -> Self {
        Self {
            schema: BOUNDARY_SCHEMA,
            run_id: String::new(),
            span_id: String::new(),
            parent_span_id: None,
            caller: CallerKind::UserCli,
            deadline_ms: None,
            cancel_token_id: None,
            mem_budget_bytes: None,
            policy_scope: String::new(),
            approval_receipts: Vec::new(),
            idempotency_key: None,
            fault_scope: None,
        }
    }
}

impl ExecContext {
    /// Derive a child context conserving the parent's deadline minus `margin_ms`.
    /// Returns `Err(BoundaryEnvelope)` (`E_TIMEOUT` / `Transient` or `Cancelled`)
    /// if the parent deadline leaves no margin.
    pub fn child(
        &self,
        span_id: impl Into<String>,
        child_ms: Option<u64>,
        margin_ms: u64,
    ) -> Result<ExecContext, BoundaryEnvelope> {
        let effective = match (self.deadline_ms, child_ms) {
            (Some(parent), Some(child)) => {
                if parent <= margin_ms {
                    return Err(BoundaryEnvelope::error(
                        Outcome::Cancelled,
                        SideEffectClass::Pure,
                        "E_TIMEOUT",
                        format!("parent budget {parent} ms leaves no margin ({margin_ms} ms)"),
                    ));
                }
                Some(child.min(parent - margin_ms))
            }
            (Some(parent), None) => {
                if parent <= margin_ms {
                    return Err(BoundaryEnvelope::error(
                        Outcome::Cancelled,
                        SideEffectClass::Pure,
                        "E_TIMEOUT",
                        format!("parent budget {parent} ms leaves no margin ({margin_ms} ms)"),
                    ));
                }
                Some(parent - margin_ms)
            }
            (None, Some(child)) => Some(child),
            (None, None) => None,
        };
        Ok(ExecContext {
            schema: BOUNDARY_SCHEMA,
            run_id: self.run_id.clone(),
            span_id: span_id.into(),
            parent_span_id: if self.span_id.is_empty() {
                None
            } else {
                Some(self.span_id.clone())
            },
            caller: self.caller,
            deadline_ms: effective,
            cancel_token_id: self.cancel_token_id,
            mem_budget_bytes: self.mem_budget_bytes,
            policy_scope: self.policy_scope.clone(),
            approval_receipts: self.approval_receipts.clone(),
            idempotency_key: self.idempotency_key.clone(),
            fault_scope: self.fault_scope.clone(),
        })
    }

    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "schema": self.schema,
            "run_id": self.run_id,
            "span_id": self.span_id,
            "caller": self.caller.as_str(),
            "policy_scope": self.policy_scope,
            "approval_receipts": self.approval_receipts,
        });
        if let Some(p) = &self.parent_span_id {
            v["parent_span_id"] = json!(p);
        }
        if let Some(d) = self.deadline_ms {
            v["deadline_ms"] = json!(d);
        }
        if let Some(c) = self.cancel_token_id {
            v["cancel_token_id"] = json!(c);
        }
        if let Some(m) = self.mem_budget_bytes {
            v["mem_budget_bytes"] = json!(m);
        }
        if let Some(k) = &self.idempotency_key {
            v["idempotency_key"] = json!(k);
        }
        if let Some(f) = &self.fault_scope {
            v["fault_scope"] = json!(f);
        }
        v
    }

    pub fn from_json(v: &Value) -> ExecContext {
        ExecContext {
            schema: BOUNDARY_SCHEMA,
            run_id: v.get("run_id").and_then(Value::as_str).unwrap_or("").into(),
            span_id: v.get("span_id").and_then(Value::as_str).unwrap_or("").into(),
            parent_span_id: v
                .get("parent_span_id")
                .and_then(Value::as_str)
                .map(String::from),
            caller: v
                .get("caller")
                .and_then(Value::as_str)
                .and_then(CallerKind::parse)
                .unwrap_or_default(),
            deadline_ms: v.get("deadline_ms").and_then(Value::as_u64),
            cancel_token_id: v
                .get("cancel_token_id")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok()),
            mem_budget_bytes: v.get("mem_budget_bytes").and_then(Value::as_u64),
            policy_scope: v
                .get("policy_scope")
                .and_then(Value::as_str)
                .unwrap_or("")
                .into(),
            approval_receipts: v
                .get("approval_receipts")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default(),
            idempotency_key: v
                .get("idempotency_key")
                .and_then(Value::as_str)
                .map(String::from),
            fault_scope: v
                .get("fault_scope")
                .and_then(Value::as_str)
                .map(String::from),
        }
    }
}

/// The single deterministic recovery evaluator (`Outcome × SideEffectClass`, §3.3).
/// Subsystems MUST NOT invent private retry rules.
pub fn decide_recovery(
    outcome: Outcome,
    side_effect: SideEffectClass,
    attempts_left: u32,
    has_fallback: bool,
    has_approval: bool,
) -> RecoveryAction {
    match (outcome, side_effect) {
        (Outcome::Ok, _) => RecoveryAction::NoFallback,
        (Outcome::Invalid, _) => RecoveryAction::NoFallback,
        (Outcome::Fatal, _) => RecoveryAction::FailClosed,
        (Outcome::Cancelled, _) => RecoveryAction::NoFallback,
        (Outcome::Denied, _) => {
            if has_approval {
                RecoveryAction::Escalate
            } else {
                RecoveryAction::NoFallback
            }
        }
        (Outcome::Transient, SideEffectClass::Pure | SideEffectClass::ReadOnly) => {
            if attempts_left > 0 {
                RecoveryAction::Retry
            } else if has_fallback {
                RecoveryAction::FallbackRoute
            } else {
                RecoveryAction::Degrade
            }
        }
        (Outcome::Transient, SideEffectClass::IdempotentWrite) => {
            if attempts_left > 0 {
                RecoveryAction::Retry
            } else if has_fallback {
                RecoveryAction::FallbackRoute
            } else {
                RecoveryAction::NoFallback
            }
        }
        (
            Outcome::Transient,
            SideEffectClass::NonIdempotentWrite | SideEffectClass::IrreversibleExternal,
        ) => RecoveryAction::NoFallback,
        (Outcome::OutcomeUnknown, SideEffectClass::Pure | SideEffectClass::ReadOnly) => {
            if attempts_left > 0 {
                RecoveryAction::Retry
            } else {
                RecoveryAction::NoFallback
            }
        }
        (Outcome::OutcomeUnknown, SideEffectClass::IdempotentWrite) => {
            if attempts_left > 0 {
                RecoveryAction::Retry
            } else {
                RecoveryAction::HaltAndPersist
            }
        }
        (
            Outcome::OutcomeUnknown,
            SideEffectClass::NonIdempotentWrite | SideEffectClass::IrreversibleExternal,
        ) => RecoveryAction::HaltAndPersist,
    }
}

/// Non-generic canonical result envelope returned across boundary choke points.
#[derive(Clone, Debug)]
pub struct BoundaryEnvelope {
    pub schema: u32,
    pub outcome: Outcome,
    pub side_effect: SideEffectClass,
    pub recovery: RecoveryAction,
    pub retryable: bool,
    pub degraded: bool,
    pub code: String,
    pub message: String,
    pub op: Option<String>,
    pub fallback_kind: Option<String>,
    pub fallback_reason: Option<String>,
    pub original_code: Option<String>,
    pub escalation_required: bool,
    pub rule: Option<String>,
    pub line: Option<u32>,
    pub pc: Option<u32>,
    pub data: Option<Value>,
}

impl BoundaryEnvelope {
    pub fn ok(side_effect: SideEffectClass, data: Option<Value>) -> Self {
        Self {
            schema: BOUNDARY_SCHEMA,
            outcome: Outcome::Ok,
            side_effect,
            recovery: RecoveryAction::NoFallback,
            retryable: false,
            degraded: false,
            code: String::new(),
            message: String::new(),
            op: None,
            fallback_kind: None,
            fallback_reason: None,
            original_code: None,
            escalation_required: false,
            rule: None,
            line: None,
            pc: None,
            data,
        }
    }

    pub fn error(
        outcome: Outcome,
        side_effect: SideEffectClass,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        let code = code.into();
        let recovery = decide_recovery(outcome, side_effect, 1, false, false);
        let retryable = matches!(recovery, RecoveryAction::Retry);
        Self {
            schema: BOUNDARY_SCHEMA,
            outcome,
            side_effect,
            recovery,
            retryable,
            degraded: false,
            code,
            message: message.into(),
            op: None,
            fallback_kind: None,
            fallback_reason: None,
            original_code: None,
            escalation_required: false,
            rule: None,
            line: None,
            pc: None,
            data: None,
        }
    }

    /// Classify a registry error code into a canonical envelope. Unknown codes
    /// stay `UNCLASSIFIED` (`Fatal` / fail-closed) rather than being guessed.
    pub fn from_code(
        code: &str,
        side_effect: SideEffectClass,
        message: impl Into<String>,
    ) -> Self {
        match diag_contract::classify(code) {
            Some(info) => {
                let outcome = Outcome::from_u8(info.outcome);
                let recovery = decide_recovery(
                    outcome,
                    side_effect,
                    u32::from(info.retryable),
                    false,
                    false,
                );
                // Preserve stronger non-retryable registry recovery (e.g. FailClosed / HaltAndPersist).
                let final_recovery = match (outcome, RecoveryAction::from_u8(info.default_recovery)) {
                    (Outcome::Fatal, RecoveryAction::HaltAndPersist) => {
                        RecoveryAction::HaltAndPersist
                    }
                    _ => recovery,
                };
                Self {
                    schema: BOUNDARY_SCHEMA,
                    outcome,
                    side_effect,
                    recovery: final_recovery,
                    retryable: info.retryable && matches!(final_recovery, RecoveryAction::Retry),
                    degraded: false,
                    code: code.to_string(),
                    message: message.into(),
                    op: None,
                    fallback_kind: None,
                    fallback_reason: None,
                    original_code: None,
                    escalation_required: false,
                    rule: None,
                    line: None,
                    pc: None,
                    data: None,
                }
            }
            None => Self::error(
                Outcome::Fatal,
                side_effect,
                diag_contract::UNCLASSIFIED,
                message,
            ),
        }
    }

    /// Stamp an explicit, non-silent degradation record (§3.3 Invariant 1).
    pub fn mark_degraded(
        mut self,
        fallback_kind: impl Into<String>,
        fallback_reason: impl Into<String>,
        original_code: impl Into<String>,
    ) -> Self {
        self.degraded = true;
        self.fallback_kind = Some(fallback_kind.into());
        self.fallback_reason = Some(fallback_reason.into());
        self.original_code = Some(original_code.into());
        self
    }

    pub fn cli_exit(&self) -> i32 {
        self.outcome.default_cli_exit()
    }

    pub fn http_status(&self) -> u16 {
        if !self.code.is_empty() {
            if let Some(info) = diag_contract::classify(&self.code) {
                if info.http_status != 0 {
                    return info.http_status;
                }
            }
        }
        self.outcome.default_http_status()
    }

    pub fn to_json(&self) -> Value {
        let mut out = json!({
            "schema": self.schema,
            "ok": self.outcome == Outcome::Ok,
            "outcome": self.outcome.as_str(),
            "side_effect": self.side_effect.as_str(),
            "recovery": self.recovery.as_str(),
            "retryable": self.retryable,
            "degraded": self.degraded,
            "http_status": self.http_status(),
            "cli_exit": self.cli_exit(),
        });
        if !self.code.is_empty() {
            out["code"] = json!(self.code);
        }
        if !self.message.is_empty() {
            out["message"] = json!(diag_contract::redact_event_text(&self.message));
        }
        if let Some(op) = &self.op {
            out["op"] = json!(op);
        }
        if let Some(k) = &self.fallback_kind {
            out["fallback_kind"] = json!(k);
        }
        if let Some(r) = &self.fallback_reason {
            out["fallback_reason"] = json!(r);
        }
        if let Some(c) = &self.original_code {
            out["original_code"] = json!(c);
        }
        if self.escalation_required {
            out["escalation_required"] = json!(true);
        }
        if let Some(rule) = &self.rule {
            out["rule"] = json!(rule);
        }
        if let Some(line) = self.line {
            out["line"] = json!(line);
        }
        if let Some(pc) = self.pc {
            out["pc"] = json!(pc);
        }
        if self.outcome == Outcome::OutcomeUnknown {
            out["outcome_unknown"] = json!(true);
        }
        if let Some(data) = &self.data {
            out["data"] = data.clone();
        }
        out
    }

    /// Translate the neutral `host-boundary-v1` C/FFI result (§3.6) into
    /// Sofuu's `BoundaryEnvelope`. Kaze never imports Sofuu types.
    pub fn from_host_boundary(
        version: u32,
        outcome: u8,
        side_effect: u8,
        retryable: bool,
        line: u32,
        pc: u32,
        code: &str,
        message: &str,
    ) -> Self {
        if version != HOST_BOUNDARY_VERSION {
            return Self::error(
                Outcome::Fatal,
                SideEffectClass::IrreversibleExternal,
                "E_PROTOCOL",
                format!("unsupported host-boundary version {version}"),
            );
        }
        let outcome = Outcome::from_u8(outcome);
        let side_effect = SideEffectClass::from_u8(side_effect);
        let recovery = decide_recovery(
            outcome,
            side_effect,
            u32::from(retryable),
            false,
            false,
        );
        Self {
            schema: BOUNDARY_SCHEMA,
            outcome,
            side_effect,
            recovery,
            retryable: retryable && matches!(recovery, RecoveryAction::Retry),
            degraded: false,
            code: if code.is_empty() && outcome != Outcome::Ok {
                diag_contract::UNCLASSIFIED.to_string()
            } else {
                code.to_string()
            },
            message: message.to_string(),
            op: Some("host_boundary".into()),
            fallback_kind: None,
            fallback_reason: None,
            original_code: None,
            escalation_required: false,
            rule: None,
            line: if line == 0 { None } else { Some(line) },
            pc: if pc == 0 { None } else { Some(pc) },
            data: None,
        }
    }
}

/// Classify a transport/IPC failure respecting whether request bytes may have
/// already left the process (`dispatched == true`). Post-dispatch drops on
/// mutating/irreversible ops MUST return `OutcomeUnknown` (never auto-retry).
pub fn classify_dispatch_failure(
    dispatched: bool,
    code: &str,
    side_effect: SideEffectClass,
    message: impl Into<String>,
) -> BoundaryEnvelope {
    if dispatched
        && matches!(
            side_effect,
            SideEffectClass::IdempotentWrite
                | SideEffectClass::NonIdempotentWrite
                | SideEffectClass::IrreversibleExternal
        )
    {
        return BoundaryEnvelope::error(
            Outcome::OutcomeUnknown,
            side_effect,
            if code.is_empty() { "E_KAZE_OUTCOME_UNKNOWN" } else { code },
            message,
        );
    }
    BoundaryEnvelope::from_code(code, side_effect, message)
}

/// Choke Point 1 helper: run a native boundary operation with an inherited
/// `ExecContext` and `SideEffectClass`, returning a canonical envelope.
pub fn with_boundary<F>(
    ctx: &ExecContext,
    op: &str,
    side_effect: SideEffectClass,
    f: F,
) -> BoundaryEnvelope
where
    F: FnOnce(&ExecContext) -> Result<Option<Value>, BoundaryEnvelope>,
{
    let child = match ctx.child(op, None, 0) {
        Ok(c) => c,
        Err(mut env) => {
            env.op = Some(op.to_string());
            return env;
        }
    };
    match f(&child) {
        Ok(data) => {
            let mut env = BoundaryEnvelope::ok(side_effect, data);
            env.op = Some(op.to_string());
            env
        }
        Err(mut env) => {
            if env.op.is_none() {
                env.op = Some(op.to_string());
            }
            env.side_effect = side_effect;
            env
        }
    }
}

// ── JS surface ───────────────────────────────────────────────────────────────

fn json_str(v: &str) -> CString {
    CString::new(v).unwrap_or_default()
}

unsafe fn read_str_arg(ctx: *mut JSContext, argc: c_int, argv: *const JSValueConst) -> Option<String> {
    if argc < 1 || argv.is_null() {
        return None;
    }
    let mut len = 0usize;
    let c = qjs::JS_ToCStringLen2(ctx, &mut len, *argv, 0);
    if c.is_null() {
        return None;
    }
    let raw = CStr::from_ptr(c).to_string_lossy().into_owned();
    qjs::sofuu_js_free_cstring(ctx, c);
    Some(raw)
}

unsafe fn read_json_arg(ctx: *mut JSContext, argc: c_int, argv: *const JSValueConst) -> Option<Value> {
    let raw = read_str_arg(ctx, argc, argv)?;
    serde_json::from_str::<Value>(&raw).ok()
}

unsafe fn return_json(ctx: *mut JSContext, v: &Value) -> JSValue {
    let cs = json_str(&serde_json::to_string(v).unwrap_or_else(|_| "{}".into()));
    qjs::sofuu_js_new_string(ctx, cs.as_ptr())
}

unsafe extern "C" fn js_boundary_codes(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let outcomes: Vec<Value> = Outcome::ALL
        .iter()
        .map(|o| {
            json!({
                "outcome": o.as_str(),
                "retryable": o.default_retryable(),
                "http_status": o.default_http_status(),
                "cli_exit": o.default_cli_exit(),
            })
        })
        .collect();
    let side_effects: Vec<&str> = SideEffectClass::ALL.iter().map(|s| s.as_str()).collect();
    return_json(
        ctx,
        &json!({
            "schema": BOUNDARY_SCHEMA,
            "outcomes": outcomes,
            "side_effects": side_effects,
        }),
    )
}

unsafe extern "C" fn js_boundary_classify(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let code = read_str_arg(ctx, argc, argv).unwrap_or_default();
    let out = match diag_contract::classify(&code) {
        Some(info) => {
            let outcome = Outcome::from_u8(info.outcome);
            let recovery = RecoveryAction::from_u8(info.default_recovery);
            json!({
                "classified": true,
                "code": code,
                "subsystem": info.subsystem,
                "outcome": outcome.as_str(),
                "retryable": info.retryable,
                "default_recovery": recovery.as_str(),
                "http_status": if info.http_status != 0 { info.http_status } else { outcome.default_http_status() },
                "reason": info.reason,
                "hint": info.hint,
            })
        }
        None => json!({
            "classified": false,
            "code": diag_contract::UNCLASSIFIED,
            "outcome": Outcome::Fatal.as_str(),
            "retryable": false,
            "default_recovery": RecoveryAction::FailClosed.as_str(),
            "http_status": 500,
        }),
    };
    return_json(ctx, &out)
}

unsafe extern "C" fn js_boundary_decide(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let Some(args) = read_json_arg(ctx, argc, argv) else {
        return return_json(
            ctx,
            &BoundaryEnvelope::from_code("E_SCHEMA", SideEffectClass::Pure, "decide requires a JSON object")
                .to_json(),
        );
    };
    let Some(outcome) = args.get("outcome").and_then(Value::as_str).and_then(Outcome::parse) else {
        return return_json(
            ctx,
            &BoundaryEnvelope::from_code("E_SCHEMA", SideEffectClass::Pure, "invalid or missing outcome")
                .to_json(),
        );
    };
    let side_effect = args
        .get("side_effect")
        .and_then(Value::as_str)
        .and_then(SideEffectClass::parse)
        .unwrap_or_default(); // fail closed to IrreversibleExternal
    let attempts_left = args
        .get("attempts_left")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0);
    let has_fallback = args.get("has_fallback").and_then(Value::as_bool).unwrap_or(false);
    let has_approval = args.get("has_approval").and_then(Value::as_bool).unwrap_or(false);
    let action = decide_recovery(outcome, side_effect, attempts_left, has_fallback, has_approval);
    return_json(
        ctx,
        &json!({
            "outcome": outcome.as_str(),
            "side_effect": side_effect.as_str(),
            "recovery": action.as_str(),
            "retryable": matches!(action, RecoveryAction::Retry),
        }),
    )
}

unsafe extern "C" fn js_boundary_make_result(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let Some(args) = read_json_arg(ctx, argc, argv) else {
        return return_json(
            ctx,
            &BoundaryEnvelope::from_code(
                "E_SCHEMA",
                SideEffectClass::Pure,
                "makeResult requires a JSON object",
            )
            .to_json(),
        );
    };
    let side_effect = args
        .get("side_effect")
        .and_then(Value::as_str)
        .and_then(SideEffectClass::parse)
        .unwrap_or_default();
    let code = args.get("code").and_then(Value::as_str).unwrap_or("");
    let msg = args.get("message").and_then(Value::as_str).unwrap_or("");
    let mut env = if let Some(o) = args.get("outcome").and_then(Value::as_str).and_then(Outcome::parse) {
        if o == Outcome::Ok {
            BoundaryEnvelope::ok(side_effect, args.get("data").cloned())
        } else {
            BoundaryEnvelope::error(o, side_effect, code, msg)
        }
    } else if !code.is_empty() {
        BoundaryEnvelope::from_code(code, side_effect, msg)
    } else {
        BoundaryEnvelope::ok(side_effect, args.get("data").cloned())
    };
    if let Some(op) = args.get("op").and_then(Value::as_str) {
        env.op = Some(op.to_string());
    }
    if args.get("degraded").and_then(Value::as_bool).unwrap_or(false) {
        env = env.mark_degraded(
            args.get("fallback_kind").and_then(Value::as_str).unwrap_or("unspecified"),
            args.get("fallback_reason").and_then(Value::as_str).unwrap_or(""),
            args.get("original_code").and_then(Value::as_str).unwrap_or(code),
        );
    }
    return_json(ctx, &env.to_json())
}

unsafe extern "C" fn js_boundary_child_context(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let Some(args) = read_json_arg(ctx, argc, argv) else {
        return return_json(
            ctx,
            &BoundaryEnvelope::from_code(
                "E_SCHEMA",
                SideEffectClass::Pure,
                "childContext requires a JSON object",
            )
            .to_json(),
        );
    };
    let parent = args.get("parent").map(ExecContext::from_json).unwrap_or_default();
    let span_id = args.get("span_id").and_then(Value::as_str).unwrap_or("child");
    let child_ms = args.get("child_ms").and_then(Value::as_u64);
    let margin_ms = args.get("margin_ms").and_then(Value::as_u64).unwrap_or(DEFAULT_MARGIN_MS);
    match parent.child(span_id, child_ms, margin_ms) {
        Ok(child) => return_json(ctx, &json!({ "ok": true, "context": child.to_json() })),
        Err(env) => return_json(ctx, &env.to_json()),
    }
}

unsafe extern "C" fn js_boundary_get_context(
    ctx: *mut JSContext,
    _this: JSValueConst,
    _argc: c_int,
    _argv: *const JSValueConst,
) -> JSValue {
    let ec = crate::rt::runtime_state::for_ctx(ctx)
        .map(|s| s.exec_context())
        .unwrap_or_default();
    return_json(ctx, &ec.to_json())
}

unsafe extern "C" fn js_boundary_set_context(
    ctx: *mut JSContext,
    _this: JSValueConst,
    argc: c_int,
    argv: *const JSValueConst,
) -> JSValue {
    let Some(args) = read_json_arg(ctx, argc, argv) else {
        return return_json(
            ctx,
            &BoundaryEnvelope::from_code(
                "E_SCHEMA",
                SideEffectClass::Pure,
                "setContext requires a JSON object",
            )
            .to_json(),
        );
    };
    let ec = ExecContext::from_json(&args);
    if let Some(state) = crate::rt::runtime_state::ensure_ctx(ctx) {
        state.set_exec_context(ec.clone());
    }
    return_json(ctx, &json!({ "ok": true, "context": ec.to_json() }))
}

/// Register `sofuu.boundary.*`. Called from `engine_register_builtins`.
pub unsafe fn mod_boundary_register(ctx: *mut JSContext) {
    let global = qjs::sofuu_js_get_global_object(ctx);
    let mut sofuu_obj = qjs::sofuu_js_get_property_str(ctx, global, c"sofuu".as_ptr());
    if qjs::is_undefined(sofuu_obj) {
        sofuu_obj = qjs::sofuu_js_new_object(ctx);
        qjs::sofuu_js_set_property_str(
            ctx,
            global,
            c"sofuu".as_ptr(),
            qjs::sofuu_js_dup_value(ctx, sofuu_obj),
        );
    }
    let obj = qjs::sofuu_js_new_object(ctx);
    let funcs: [(
        &CStr,
        unsafe extern "C" fn(*mut JSContext, JSValueConst, c_int, *const JSValueConst) -> JSValue,
    ); 7] = [
        (c"codes", js_boundary_codes),
        (c"classify", js_boundary_classify),
        (c"decide", js_boundary_decide),
        (c"makeResult", js_boundary_make_result),
        (c"childContext", js_boundary_child_context),
        (c"getContext", js_boundary_get_context),
        (c"setContext", js_boundary_set_context),
    ];
    for (name, f) in funcs {
        qjs::sofuu_js_set_property_str(
            ctx,
            obj,
            name.as_ptr(),
            qjs::sofuu_js_new_cfunction(ctx, f, name.as_ptr(), 1),
        );
    }
    qjs::sofuu_js_set_property_str(ctx, sofuu_obj, c"boundary".as_ptr(), obj);
    qjs::sofuu_js_free_value(ctx, sofuu_obj);
    qjs::sofuu_js_free_value(ctx, global);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_matrix_covers_all_35_cells() {
        let mut count = 0;
        for outcome in Outcome::ALL {
            for se in SideEffectClass::ALL {
                count += 1;
                let a0 = decide_recovery(outcome, se, 0, false, false);
                let a1 = decide_recovery(outcome, se, 1, false, false);
                let af = decide_recovery(outcome, se, 0, true, false);
                let aa = decide_recovery(outcome, se, 0, false, true);

                match outcome {
                    Outcome::Ok | Outcome::Invalid | Outcome::Cancelled => {
                        assert_eq!(a0, RecoveryAction::NoFallback);
                        assert_eq!(a1, RecoveryAction::NoFallback);
                        assert_eq!(af, RecoveryAction::NoFallback);
                    }
                    Outcome::Fatal => {
                        assert_eq!(a0, RecoveryAction::FailClosed);
                        assert_eq!(a1, RecoveryAction::FailClosed);
                        assert_eq!(af, RecoveryAction::FailClosed);
                    }
                    Outcome::Denied => {
                        assert_eq!(a0, RecoveryAction::NoFallback);
                        assert_eq!(aa, RecoveryAction::Escalate);
                    }
                    Outcome::Transient => match se {
                        SideEffectClass::Pure | SideEffectClass::ReadOnly => {
                            assert_eq!(a1, RecoveryAction::Retry);
                            assert_eq!(af, RecoveryAction::FallbackRoute);
                            assert_eq!(a0, RecoveryAction::Degrade);
                        }
                        SideEffectClass::IdempotentWrite => {
                            assert_eq!(a1, RecoveryAction::Retry);
                            assert_eq!(af, RecoveryAction::FallbackRoute);
                            assert_eq!(a0, RecoveryAction::NoFallback);
                        }
                        SideEffectClass::NonIdempotentWrite
                        | SideEffectClass::IrreversibleExternal => {
                            assert_eq!(a1, RecoveryAction::NoFallback);
                            assert_eq!(af, RecoveryAction::NoFallback);
                            assert_eq!(a0, RecoveryAction::NoFallback);
                        }
                    },
                    Outcome::OutcomeUnknown => match se {
                        SideEffectClass::Pure | SideEffectClass::ReadOnly => {
                            assert_eq!(a1, RecoveryAction::Retry);
                            assert_eq!(a0, RecoveryAction::NoFallback);
                        }
                        SideEffectClass::IdempotentWrite => {
                            assert_eq!(a1, RecoveryAction::Retry);
                            assert_eq!(a0, RecoveryAction::HaltAndPersist);
                        }
                        SideEffectClass::NonIdempotentWrite
                        | SideEffectClass::IrreversibleExternal => {
                            assert_eq!(a1, RecoveryAction::HaltAndPersist);
                            assert_eq!(a0, RecoveryAction::HaltAndPersist);
                            assert_eq!(af, RecoveryAction::HaltAndPersist);
                        }
                    },
                }
            }
        }
        assert_eq!(count, 35);
    }

    #[test]
    fn default_side_effect_fails_closed() {
        assert_eq!(SideEffectClass::default(), SideEffectClass::IrreversibleExternal);
        assert_eq!(
            decide_recovery(Outcome::OutcomeUnknown, SideEffectClass::default(), 5, true, false),
            RecoveryAction::HaltAndPersist
        );
    }

    #[test]
    fn child_context_conserves_deadline() {
        let parent = ExecContext {
            run_id: "r1".into(),
            span_id: "s0".into(),
            deadline_ms: Some(10_000),
            ..Default::default()
        };
        let child = parent.child("s1", Some(60_000), 1_000).unwrap();
        assert_eq!(child.deadline_ms, Some(9_000));
        assert_eq!(child.parent_span_id.as_deref(), Some("s0"));

        let exhausted = ExecContext {
            deadline_ms: Some(500),
            ..Default::default()
        };
        let err = exhausted.child("s2", Some(5_000), 1_000).unwrap_err();
        assert_eq!(err.outcome, Outcome::Cancelled);
        assert_eq!(err.code, "E_TIMEOUT");
    }

    #[test]
    fn host_boundary_v1_translates_cleanly() {
        let denied = BoundaryEnvelope::from_host_boundary(
            1, 1, 4, true, 12, 7, "E_KAZE_CAP_DENIED", "cap denied",
        );
        assert_eq!(denied.outcome, Outcome::Denied);
        assert_eq!(denied.retryable, false);
        assert_eq!(denied.line, Some(12));
        assert_eq!(denied.pc, Some(7));

        let bad_ver = BoundaryEnvelope::from_host_boundary(
            99, 0, 0, false, 0, 0, "", "future",
        );
        assert_eq!(bad_ver.outcome, Outcome::Fatal);
        assert_eq!(bad_ver.code, "E_PROTOCOL");
    }

    #[test]
    fn registry_v2_fields_decode_via_classify() {
        let timeout = BoundaryEnvelope::from_code("E_TIMEOUT", SideEffectClass::ReadOnly, "slow");
        assert_eq!(timeout.outcome, Outcome::Transient);
        assert_eq!(timeout.recovery, RecoveryAction::Retry);
        assert_eq!(timeout.http_status(), 504);

        let unknown = BoundaryEnvelope::from_code("E_NO_SUCH", SideEffectClass::Pure, "boom");
        assert_eq!(unknown.outcome, Outcome::Fatal);
        assert_eq!(unknown.code, diag_contract::UNCLASSIFIED);
    }

    #[test]
    fn degrade_stamp_is_explicit() {
        let env = BoundaryEnvelope::ok(SideEffectClass::ReadOnly, None)
            .mark_degraded("fallback_route", "primary 429", "E_RATE_LIMIT");
        let j = env.to_json();
        assert_eq!(j["degraded"], true);
        assert_eq!(j["fallback_kind"], "fallback_route");
        assert_eq!(j["original_code"], "E_RATE_LIMIT");
    }
}
