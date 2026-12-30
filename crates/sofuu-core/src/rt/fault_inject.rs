// rt/fault_inject.rs — RV2 deterministic fault injection (M2.8).
//
// SOFUU_FAULT_INJECT is an operator/test-only switch:
//   SOFUU_FAULT_INJECT="wal.publish=ENOSPC,fs.read=EIO@2,fetch=ECONNRESET"
// Each comma-separated rule is POINT[=CODE][@COUNT]. POINT is an exact name or
// a trailing-* prefix; CODE defaults to E_FAULT_INJECTED; COUNT defaults to 1
// (0 = unlimited for the process). Rules are parsed once; an unset/empty env
// costs one OnceLock check and is disabled everywhere.
//
// Injection points wired in the runtime:
//   wal.publish / wal.record / wal.commit / wal.recover
//   fs.read / fs.write
//   fetch
//   mcp.spawn
//   spawn (process_spawn gate hook)

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

struct Rule {
    pattern: &'static str,
    code: &'static str,
    remaining: AtomicU32,
}

struct Plan {
    rules: Vec<Rule>,
}

static PLAN: OnceLock<Option<Plan>> = OnceLock::new();

fn parse_plan(spec: &str) -> Option<Plan> {
    let mut rules = Vec::new();
    for raw in spec.split(',') {
        let item = raw.trim();
        if item.is_empty() {
            continue;
        }
        let (point_code, count_raw) = match item.rsplit_once('@') {
            Some((left, n)) => (
                left,
                n.trim().parse::<u32>().ok().unwrap_or(1),
            ),
            None => (item, 1),
        };
        /* COUNT 0 means unlimited for the process (the documented contract);
         * Rule::remaining encodes that as u32::MAX. A literal 0 used to be
         * stored as-is and take() treated it as exhausted, so `@0` never
         * fired. */
        let count = if count_raw == 0 { u32::MAX } else { count_raw };
        let (point, code) = match point_code.split_once('=') {
            Some((p, c)) => (p.trim(), c.trim()),
            None => (point_code.trim(), ""),
        };
        if point.is_empty() {
            continue;
        }
        let code = if code.is_empty() { "E_FAULT_INJECTED" } else { code };
        // Leak only the tiny parsed static strings (process-lifetime, parsed once).
        let point: &'static str = Box::leak(point.to_string().into_boxed_str());
        let code: &'static str = Box::leak(code.to_string().into_boxed_str());
        rules.push(Rule {
            pattern: point,
            code,
            remaining: AtomicU32::new(count),
        });
    }
    if rules.is_empty() {
        None
    } else {
        Some(Plan { rules })
    }
}

fn plan() -> Option<&'static Plan> {
    PLAN.get_or_init(|| {
        std::env::var("SOFUU_FAULT_INJECT")
            .ok()
            .and_then(|s| parse_plan(&s))
    })
    .as_ref()
}

/// True when any SOFUU_FAULT_INJECT rule is configured.
pub fn active() -> bool {
    plan().is_some()
}

/// Consume one injection at `point`. Returns the configured error code when
/// the rule fires, else None.
pub fn take(point: &str) -> Option<&'static str> {
    let plan = plan()?;
    for rule in &plan.rules {
        let matches = rule.pattern == point
            || rule
                .pattern
                .strip_suffix('*')
                .is_some_and(|prefix| point.starts_with(prefix));
        if !matches {
            continue;
        }
        let rem = rule.remaining.load(Ordering::Relaxed);
        if rem == 0 {
            continue;
        }
        if rem != u32::MAX
            && rule
                .remaining
                .compare_exchange(rem, rem - 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            continue;
        }
        return Some(rule.code);
    }
    None
}

/// All canonical boundary fault-injection points (PLAN-UNIVERSAL-BOUNDARY-CONTRACT §5 P3).
/// Each entry pairs `(point_name, default_code, side_effect_class, dispatched_post_send)`.
pub const BOUNDARY_POINTS: &[(&str, &str, u8, bool)] = &[
    // policy
    ("policy.deny", "E_POLICY_DENIED", 4, false),
    ("policy.ask", "E_POLICY_DENIED", 4, false),
    ("policy.corrupt", "E_CORRUPT", 4, false),
    // tools
    ("tool.invalid", "E_SCHEMA", 4, false),
    ("tool.timeout", "E_TIMEOUT", 4, true),
    ("tool.denied", "E_POLICY_DENIED", 4, false),
    // mcp
    ("mcp.spawn", "E_MCP_CONNECT", 1, false),
    ("mcp.timeout", "E_MCP_TIMEOUT", 3, true),
    ("mcp.drop_post_send", "E_KAZE_OUTCOME_UNKNOWN", 3, true),
    ("mcp.malformed", "E_PROTOCOL", 1, true),
    ("mcp.oversize", "E_MCP_PAYLOAD_TOO_LARGE", 1, true),
    // fetch
    ("fetch", "E_NETWORK", 1, false),
    ("fetch.dns_fail", "E_NETWORK", 1, false),
    ("fetch.ssrf_redirect", "E_POLICY_DENIED", 1, false),
    ("fetch.drop_mid_stream", "E_NETWORK", 1, true),
    ("fetch.429", "E_RATE_LIMIT", 1, true),
    ("fetch.503", "E_SERVER_ERROR", 1, true),
    // wal / qtsq / session
    ("wal.publish", "E_ENOSPC", 2, true),
    ("wal.record", "E_ENOSPC", 3, true),
    ("wal.commit", "E_ENOSPC", 3, true),
    ("wal.recover", "E_CORRUPT", 1, false),
    ("qtsq.crc", "E_CORRUPT", 1, false),
    ("session.write", "E_ENOSPC", 2, true),
    // workers
    ("worker.spawn", "E_INTERNAL", 3, false),
    ("worker.kill_mid_call", "E_KAZE_OUTCOME_UNKNOWN", 3, true),
    ("worker.oom", "E_INTERNAL", 3, true),
    // embedded kaze adapter
    ("kaze.deny", "E_CAP_DENIED", 4, false),
    ("kaze.timeout", "E_TIMEOUT", 4, true),
    ("kaze.oom", "E_KAZE_MEMORY", 4, true),
    ("kaze.bad_bytecode", "E_PROTOCOL", 4, false),
    // fs & spawn
    ("fs.read", "E_NETWORK", 1, false),
    ("fs.write", "E_ENOSPC", 2, true),
    ("fs.symlink_escape", "E_PATH_OUTSIDE", 1, false),
    ("spawn", "E_PERMISSION_DENIED", 3, false),
];

/// Evaluate a deterministic fault injection rule against a supplied plan and
/// map it through `rt::boundary` (pure helper used by table-driven tests and
/// live call sites).
pub fn classify_point(
    point: &str,
    code_override: Option<&str>,
) -> crate::rt::boundary::BoundaryEnvelope {
    use crate::rt::boundary::{BoundaryEnvelope, Outcome, SideEffectClass};
    let (default_code, se_u8, dispatched) = BOUNDARY_POINTS
        .iter()
        .find(|(p, _, _, _)| *p == point)
        .map(|(_, c, se, d)| (*c, *se, *d))
        .unwrap_or(("E_INTERNAL", 4, true));
    let se = SideEffectClass::from_u8(se_u8);
    let code = match code_override {
        Some(c) if !c.is_empty() && c != "E_FAULT_INJECTED" => c,
        _ => default_code,
    };
    let msg = format!("{code}: injected fault at {point}");
    if dispatched && matches!(code, "E_MCP_TIMEOUT" | "E_KAZE_OUTCOME_UNKNOWN") {
        BoundaryEnvelope::error(Outcome::OutcomeUnknown, se, code, msg)
    } else if point == "policy.ask" {
        let mut env = BoundaryEnvelope::error(Outcome::Denied, se, code, msg);
        env.escalation_required = true;
        env.recovery = crate::rt::boundary::RecoveryAction::Escalate;
        env
    } else {
        BoundaryEnvelope::from_code(code, se, msg)
    }
}

/// Consume one injection at `point` and return its classified boundary envelope.
pub fn take_boundary(point: &str) -> Option<crate::rt::boundary::BoundaryEnvelope> {
    let code = take(point)?;
    Some(classify_point(point, Some(code)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::boundary::{Outcome, RecoveryAction};

    #[test]
    fn parse_and_fire_one_shot_rules() {
        // Parse directly (independent of process env) and verify matching.
        let mut plan = parse_plan("wal.publish=ENOSPC@1,fs.*=EIO@0").expect("rules");
        // take() uses the OnceLock plan; test the rule mechanics inline.
        let fs_rule = plan.rules.iter_mut().find(|r| r.pattern == "fs.*").unwrap();
        assert_eq!(fs_rule.pattern, "fs.*");
        assert_eq!(fs_rule.code, "EIO");
        assert_eq!(fs_rule.remaining.load(Ordering::Relaxed), u32::MAX);
        let wal = plan.rules.iter().find(|r| r.pattern == "wal.publish").unwrap();
        assert_eq!(wal.code, "ENOSPC");
        assert_eq!(wal.remaining.load(Ordering::Relaxed), 1);
        let defaults = parse_plan("fetch").expect("default");
        assert_eq!(defaults.rules[0].code, "E_FAULT_INJECTED");
    }

    #[test]
    fn boundary_fault_matrix_is_exhaustive_and_safe() {
        assert_eq!(BOUNDARY_POINTS.len(), 34);
        for (point, default_code, _, _) in BOUNDARY_POINTS {
            let env = classify_point(point, None);
            assert_eq!(env.code, *default_code, "point {point}");
            match *point {
                "policy.deny" | "tool.denied" | "fetch.ssrf_redirect" | "kaze.deny"
                | "fs.symlink_escape" | "spawn" => {
                    assert_eq!(env.outcome, Outcome::Denied, "{point}");
                    assert!(!env.retryable, "{point}");
                }
                "policy.ask" => {
                    assert_eq!(env.outcome, Outcome::Denied, "{point}");
                    assert!(env.escalation_required, "{point}");
                    assert_eq!(env.recovery, RecoveryAction::Escalate, "{point}");
                }
                "mcp.timeout" | "mcp.drop_post_send" | "worker.kill_mid_call" => {
                    assert_eq!(env.outcome, Outcome::OutcomeUnknown, "{point}");
                    assert!(!env.retryable, "never auto-retry {point}");
                    assert_eq!(env.recovery, RecoveryAction::HaltAndPersist, "{point}");
                }
                "policy.corrupt" | "wal.recover" | "qtsq.crc" | "kaze.oom" => {
                    assert_eq!(env.outcome, Outcome::Fatal, "{point}");
                    assert_eq!(env.recovery, RecoveryAction::FailClosed, "{point}");
                    assert!(!env.retryable, "{point}");
                }
                "wal.publish" | "wal.record" | "wal.commit" | "session.write" | "fs.write" => {
                    assert_eq!(env.outcome, Outcome::Fatal, "{point}");
                    assert!(!env.retryable, "{point}");
                }
                _ => {
                    assert_ne!(env.outcome, Outcome::Ok, "fault must not report Ok: {point}");
                }
            }
        }
    }
}
