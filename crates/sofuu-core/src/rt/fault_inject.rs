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

#[cfg(test)]
mod tests {
    use super::*;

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
}
