//! Bounded AI repair loop (`sofuu-emu verify --repair-contract`).
//!
//! Implements `EMU-REL-3` of the UI/GPU/EMU reliability plan:
//!
//! 1. Snapshot `lkg_scene` before applying the candidate `ScenePatch[]`.
//! 2. For attempt `k` of `max_attempts` (default `3`, clamped `1..=5`):
//!    stage `candidate = lkg_scene + patches + applied_fixes` through
//!    [`Scene::apply_patches_checked`] (Strict), then render + audit it.
//! 3. Evaluate:
//!    - **zero errors** → commit the candidate as the new LKG scene;
//!    - **non-retryable error** → stop immediately, restore LKG;
//!    - **repeated signature** `(code, node_id, rounded_rect_bucket)` →
//!      stop immediately with `E_EMU_REPAIR_CYCLE`, restore LKG;
//!    - **retryable, new signature, `k < max_attempts`** → report the exact
//!      `suggested_patch[]`, auto-apply the auto-fixable subset only when
//!      `auto_fix` (`--auto-fix`) is enabled, advance to `k + 1`;
//!    - **exhausted (`k == max_attempts`)** → stop with
//!      `E_EMU_RETRY_EXHAUSTED`, restore LKG.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use sofuu_ui::audit::Severity;
use sofuu_ui::diagnostic::{DiagnosticStage, UiDiagnostic};
use sofuu_ui::ir::{Scene, ScenePatch};
use sofuu_ui::ValidationMode;

use crate::annotate::annotate_audit;
use crate::host::{EmulatorConfig, EmulatorHost};
use crate::screenshot::{annotated_out_path, render_frame_actions, CaptureMode, FrameShot};

/// `E_EMU_REPAIR_CYCLE`: the same `(code, node_id, rect bucket)` signature
/// reappeared on a later attempt.
pub const E_EMU_REPAIR_CYCLE: &str = "E_EMU_REPAIR_CYCLE";
/// `E_EMU_RETRY_EXHAUSTED`: `max_attempts` was reached with errors remaining.
pub const E_EMU_RETRY_EXHAUSTED: &str = "E_EMU_RETRY_EXHAUSTED";
/// Default attempt budget.
pub const DEFAULT_MAX_ATTEMPTS: u32 = 3;
/// Minimum attempt budget.
pub const MIN_MAX_ATTEMPTS: u32 = 1;
/// Maximum attempt budget.
pub const MAX_MAX_ATTEMPTS: u32 = 5;

/// Clamp the attempt budget into `1..=5` (default `3` when absent/0).
pub fn resolve_max_attempts(requested: Option<u32>) -> u32 {
    match requested {
        Some(v) if v >= MIN_MAX_ATTEMPTS => v.clamp(MIN_MAX_ATTEMPTS, MAX_MAX_ATTEMPTS),
        _ => DEFAULT_MAX_ATTEMPTS,
    }
}

/// Request for one bounded repair-loop run. Same shape as a render job plus
/// `max_attempts` and `auto_fix`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifyJob {
    pub app: Scene,
    #[serde(default)]
    pub config: EmulatorConfig,
    /// Candidate patches to apply on top of the LKG scene.
    #[serde(default)]
    pub patches: Vec<ScenePatch>,
    /// Attempt budget (`1..=5`, default `3`).
    #[serde(default)]
    pub max_attempts: Option<u32>,
    /// Apply auto-fixable `suggested_patch` values between attempts.
    #[serde(default)]
    pub auto_fix: bool,
    /// Clean PNG output path.
    #[serde(default)]
    pub out: Option<String>,
    /// Annotated PNG output path (default: sibling `.annotated.png` of `out`).
    #[serde(default)]
    pub annotated_out: Option<String>,
    #[serde(default)]
    pub scale_limit: Option<f32>,
}

/// One attempt's trace in the repair history.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AttemptTrace {
    pub attempt: u32,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    pub errors: usize,
    pub warnings: usize,
    pub audit_errors: usize,
    pub audit_warnings: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signatures: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<UiDiagnostic>,
    /// Every suggested patch found on this attempt's diagnostics / audit issues.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suggested_patches: Vec<ScenePatch>,
    /// Patches auto-applied before the next attempt (`--auto-fix` only).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub applied_fixes: Vec<ScenePatch>,
}

/// Final report of a bounded repair-loop run (`ui-contract-v1`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VerifyReport {
    pub contract: String,
    pub ok: bool,
    /// `clean` | `fixed` | `non_retryable` | `cycle` | `exhausted`
    pub outcome: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Final attempt number (1-based).
    pub attempt: u32,
    pub attempts: u32,
    pub max_attempts: u32,
    /// True when the loop stopped with an error and did not commit the candidate.
    pub restored_lkg: bool,
    /// True when the candidate was accepted as the new last-known-good scene.
    pub committed: bool,
    #[serde(default)]
    pub frame_id: u64,
    #[serde(default)]
    pub renderer: String,
    #[serde(default)]
    pub requested_backend: String,
    #[serde(default)]
    pub degraded: bool,
    #[serde(default)]
    pub profile: String,
    #[serde(default)]
    pub viewport: [f32; 2],
    #[serde(default)]
    pub dpr: f32,
    /// Diagnostics of the final attempt: warnings only on success, all on failure.
    #[serde(default)]
    pub diagnostics: Vec<UiDiagnostic>,
    pub errors: usize,
    pub warnings: usize,
    pub audit_errors: usize,
    pub audit_warnings: usize,
    #[serde(default)]
    pub history: Vec<AttemptTrace>,
    /// Suggested patches of the final attempt (empty on success without warnings).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub suggested_patches: Vec<ScenePatch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenshot_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotated_path: Option<String>,
    /// Hit-test regions belonged to the compiled frame on the final attempt.
    #[serde(default)]
    pub hits_current: bool,
}

impl VerifyReport {
    /// True when the run ended cleanly (candidate committed, zero errors).
    pub fn passed(&self) -> bool {
        self.ok
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

/// Evaluation of one already-staged candidate scene.
#[derive(Clone, Debug)]
pub struct AttemptEvaluation {
    /// `ui-contract-v1` diagnostics from the UI layout/text/GPU stages.
    pub diagnostics: Vec<UiDiagnostic>,
    /// Audit `Severity::Error` issues converted to diagnostics.
    pub audit_errors: Vec<UiDiagnostic>,
    /// Number of audit warning issues.
    pub audit_warnings: usize,
    /// Every suggested patch found on this attempt.
    pub suggested_patches: Vec<ScenePatch>,
    /// Subset of `suggested_patches` marked `auto_fixable`.
    pub auto_fixable_patches: Vec<ScenePatch>,
}

/// Outcome of the bounded loop.
#[derive(Clone, Debug)]
pub struct LoopOutcome {
    pub ok: bool,
    pub outcome: &'static str,
    pub code: Option<String>,
    pub attempt: u32,
    pub restored_lkg: bool,
    pub committed: bool,
    pub diagnostics: Vec<UiDiagnostic>,
    pub errors: usize,
    pub warnings: usize,
    pub audit_errors: usize,
    pub audit_warnings: usize,
    pub history: Vec<AttemptTrace>,
    pub suggested_patches: Vec<ScenePatch>,
    pub final_scene: Scene,
}

/// Stable signature for cycle detection: `(code, node_id, rounded_rect_bucket)`.
pub fn signature(code: &str, node_id: &str, rect: [f32; 4]) -> String {
    let bucket = |v: f32| -> i32 {
        if v.is_finite() {
            (v / 4.0).round() as i32
        } else {
            i32::MIN
        }
    };
    format!(
        "{code}|{node_id}|{}|{}|{}|{}",
        bucket(rect[0]),
        bucket(rect[1]),
        bucket(rect[2]),
        bucket(rect[3])
    )
}

/// Run the bounded repair loop over `lkg` with an injected evaluator.
///
/// `evaluate(attempt, candidate)` renders + audits the staged candidate. The
/// live LKG scene is never mutated: a candidate is only "committed" by being
/// returned as `final_scene` with `committed == true`.
pub fn run_repair_loop<F>(
    lkg: &Scene,
    patches: &[ScenePatch],
    max_attempts: u32,
    auto_fix: bool,
    mut evaluate: F,
) -> Result<LoopOutcome, String>
where
    F: FnMut(u32, &Scene) -> Result<AttemptEvaluation, String>,
{
    let max_attempts = resolve_max_attempts(Some(max_attempts));
    let mut fixes: Vec<ScenePatch> = Vec::new();
    let mut seen_signatures: HashSet<String> = HashSet::new();
    let mut history: Vec<AttemptTrace> = Vec::new();

    for attempt in 1..=max_attempts {
        // Stage the candidate through the checked, atomic patch API.
        let mut candidate = lkg.clone();
        let mut batch: Vec<ScenePatch> = patches.to_vec();
        batch.extend(fixes.iter().cloned());
        if let Err(err) = candidate.apply_patches_checked(&batch, ValidationMode::Strict) {
            let sig = signature(
                &err.code,
                &err.node_id,
                err.diagnostics.first().map(|d| d.rect).unwrap_or([0.0; 4]),
            );
            history.push(AttemptTrace {
                attempt,
                ok: false,
                code: Some(err.code.clone()),
                errors: 1,
                warnings: 0,
                audit_errors: 0,
                audit_warnings: 0,
                signatures: vec![sig],
                diagnostics: err.diagnostics.clone(),
                suggested_patches: Vec::new(),
                applied_fixes: Vec::new(),
            });
            return Ok(LoopOutcome {
                ok: false,
                outcome: "non_retryable",
                code: Some(err.code),
                attempt,
                restored_lkg: true,
                committed: false,
                diagnostics: err.diagnostics,
                errors: 1,
                warnings: 0,
                audit_errors: 0,
                audit_warnings: 0,
                history,
                suggested_patches: Vec::new(),
                final_scene: lkg.clone(),
            });
        }

        let eval = evaluate(attempt, &candidate)?;
        let mut all_diags: Vec<UiDiagnostic> = eval.diagnostics.clone();
        all_diags.extend(eval.audit_errors.iter().cloned());
        let error_diags: Vec<UiDiagnostic> =
            all_diags.iter().filter(|d| d.is_error()).cloned().collect();
        let warning_diags: Vec<UiDiagnostic> = all_diags
            .iter()
            .filter(|d| !d.is_error())
            .cloned()
            .collect();
        let errors = error_diags.len();
        let warnings = warning_diags.len() + eval.audit_warnings;
        let audit_errors = eval.audit_errors.len();
        let signatures: Vec<String> = error_diags
            .iter()
            .map(|d| signature(&d.code, &d.node_id, d.rect))
            .collect();

        // Zero errors → commit the candidate as the new LKG scene.
        if errors == 0 {
            history.push(AttemptTrace {
                attempt,
                ok: true,
                code: None,
                errors: 0,
                warnings,
                audit_errors,
                audit_warnings: eval.audit_warnings,
                signatures: Vec::new(),
                diagnostics: warning_diags.clone(),
                suggested_patches: Vec::new(),
                applied_fixes: Vec::new(),
            });
            return Ok(LoopOutcome {
                ok: true,
                outcome: if attempt == 1 { "clean" } else { "fixed" },
                code: None,
                attempt,
                restored_lkg: false,
                committed: true,
                diagnostics: warning_diags,
                errors: 0,
                warnings,
                audit_errors,
                audit_warnings: eval.audit_warnings,
                history,
                suggested_patches: Vec::new(),
                final_scene: candidate,
            });
        }

        // Non-retryable error → stop immediately and restore LKG.
        if let Some(non_retryable) = error_diags.iter().find(|d| !d.retryable) {
            history.push(AttemptTrace {
                attempt,
                ok: false,
                code: Some(non_retryable.code.clone()),
                errors,
                warnings,
                audit_errors,
                audit_warnings: eval.audit_warnings,
                signatures,
                diagnostics: all_diags.clone(),
                suggested_patches: eval.suggested_patches.clone(),
                applied_fixes: Vec::new(),
            });
            return Ok(LoopOutcome {
                ok: false,
                outcome: "non_retryable",
                code: Some(non_retryable.code.clone()),
                attempt,
                restored_lkg: true,
                committed: false,
                diagnostics: all_diags,
                errors,
                warnings,
                audit_errors,
                audit_warnings: eval.audit_warnings,
                history,
                suggested_patches: eval.suggested_patches,
                final_scene: lkg.clone(),
            });
        }

        // Repeated signature → stop immediately with E_EMU_REPAIR_CYCLE.
        if signatures.iter().any(|sig| seen_signatures.contains(sig)) {
            history.push(AttemptTrace {
                attempt,
                ok: false,
                code: Some(E_EMU_REPAIR_CYCLE.to_string()),
                errors,
                warnings,
                audit_errors,
                audit_warnings: eval.audit_warnings,
                signatures,
                diagnostics: all_diags.clone(),
                suggested_patches: eval.suggested_patches.clone(),
                applied_fixes: Vec::new(),
            });
            return Ok(LoopOutcome {
                ok: false,
                outcome: "cycle",
                code: Some(E_EMU_REPAIR_CYCLE.to_string()),
                attempt,
                restored_lkg: true,
                committed: false,
                diagnostics: all_diags,
                errors,
                warnings,
                audit_errors,
                audit_warnings: eval.audit_warnings,
                history,
                suggested_patches: eval.suggested_patches,
                final_scene: lkg.clone(),
            });
        }

        // Attempt budget exhausted → stop with E_EMU_RETRY_EXHAUSTED.
        if attempt >= max_attempts {
            history.push(AttemptTrace {
                attempt,
                ok: false,
                code: Some(E_EMU_RETRY_EXHAUSTED.to_string()),
                errors,
                warnings,
                audit_errors,
                audit_warnings: eval.audit_warnings,
                signatures,
                diagnostics: all_diags.clone(),
                suggested_patches: eval.suggested_patches.clone(),
                applied_fixes: Vec::new(),
            });
            return Ok(LoopOutcome {
                ok: false,
                outcome: "exhausted",
                code: Some(E_EMU_RETRY_EXHAUSTED.to_string()),
                attempt,
                restored_lkg: true,
                committed: false,
                diagnostics: all_diags,
                errors,
                warnings,
                audit_errors,
                audit_warnings: eval.audit_warnings,
                history,
                suggested_patches: eval.suggested_patches,
                final_scene: lkg.clone(),
            });
        }

        // Retryable, new signature, attempts left: report suggestions and
        // advance; only --auto-fix applies the auto-fixable subset.
        seen_signatures.extend(signatures.iter().cloned());
        let applied_fixes = if auto_fix {
            dedupe_patches(&eval.auto_fixable_patches)
        } else {
            Vec::new()
        };
        history.push(AttemptTrace {
            attempt,
            ok: false,
            code: error_diags.first().map(|d| d.code.clone()),
            errors,
            warnings,
            audit_errors,
            audit_warnings: eval.audit_warnings,
            signatures,
            diagnostics: all_diags,
            suggested_patches: eval.suggested_patches,
            applied_fixes: applied_fixes.clone(),
        });
        for patch in applied_fixes {
            if !fixes.contains(&patch) {
                fixes.push(patch);
            }
        }
    }

    // Unreachable: the last iteration always returns via `attempt >= max_attempts`.
    Ok(LoopOutcome {
        ok: false,
        outcome: "exhausted",
        code: Some(E_EMU_RETRY_EXHAUSTED.to_string()),
        attempt: max_attempts,
        restored_lkg: true,
        committed: false,
        diagnostics: Vec::new(),
        errors: 0,
        warnings: 0,
        audit_errors: 0,
        audit_warnings: 0,
        history,
        suggested_patches: Vec::new(),
        final_scene: lkg.clone(),
    })
}

fn dedupe_patches(patches: &[ScenePatch]) -> Vec<ScenePatch> {
    let mut out: Vec<ScenePatch> = Vec::new();
    for p in patches {
        if !out.contains(p) {
            out.push(p.clone());
        }
    }
    out
}

/// Convert an audit error issue into a `ui-contract-v1` diagnostic.
fn audit_issue_to_diagnostic(issue: &sofuu_ui::AuditIssue) -> UiDiagnostic {
    let code = if issue.code.is_empty() {
        issue.kind.code()
    } else {
        issue.code.as_str()
    };
    let mut d = UiDiagnostic::new(
        DiagnosticStage::Audit,
        code,
        issue.severity,
        issue.node_id.clone(),
        issue.detail.clone(),
    )
    .with_rect(issue.rect)
    .with_viewport(issue.viewport)
    .with_retryable(issue.retryable)
    .with_auto_fixable(issue.auto_fixable)
    .with_suggested_patch(issue.suggested_patch.clone());
    if issue.code.is_empty() {
        d.code = issue.kind.code().to_string();
    }
    d
}

/// Default clean screenshot path for a verify run.
fn default_verify_out(host: &EmulatorHost) -> PathBuf {
    PathBuf::from(format!(
        ".sofu/verify/{}-{}.png",
        host.profile.id, host.device.id
    ))
}

fn absolute(path: &Path) -> String {
    if path.is_absolute() {
        path.display().to_string()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path).display().to_string())
            .unwrap_or_else(|_| path.display().to_string())
    }
}

/// Execute the canonical bounded repair loop (`sofuu-emu verify
/// --repair-contract`).
///
/// Stages `job.patches` (plus auto-applied fixes when `job.auto_fix`) on top
/// of `job.app` (the LKG scene) through [`Scene::apply_patches_checked`]
/// (Strict), renders + audits the candidate, and applies the stop rules above.
/// PNGs are written for the final attempt (clean + annotated).
pub fn verify_contract(job: VerifyJob) -> Result<VerifyReport, String> {
    let host = EmulatorHost::new(job.config.clone())?;
    let max_attempts = resolve_max_attempts(job.max_attempts);
    let lkg = job.app.clone();
    let mut last_shot: Option<FrameShot> = None;

    let outcome = run_repair_loop(
        &lkg,
        &job.patches,
        max_attempts,
        job.auto_fix,
        |_attempt, candidate| {
            let shot = render_frame_actions(
                &host,
                candidate.clone(),
                &[],
                &[],
                CaptureMode::Clean,
                job.scale_limit,
            )?;
            let diagnostics = shot.audit.diagnostics.clone();
            let mut audit_errors = Vec::new();
            let mut audit_warnings = 0usize;
            let mut suggested_patches: Vec<ScenePatch> = Vec::new();
            let mut auto_fixable_patches: Vec<ScenePatch> = Vec::new();
            for issue in &shot.audit.issues {
                match issue.severity {
                    Severity::Error => audit_errors.push(audit_issue_to_diagnostic(issue)),
                    Severity::Warning => audit_warnings += 1,
                    Severity::Info => {}
                }
                if let Some(patch) = &issue.suggested_patch {
                    suggested_patches.push(patch.clone());
                    if issue.auto_fixable {
                        auto_fixable_patches.push(patch.clone());
                    }
                }
            }
            for d in &diagnostics {
                if let Some(patch) = &d.suggested_patch {
                    suggested_patches.push(patch.clone());
                    if d.auto_fixable {
                        auto_fixable_patches.push(patch.clone());
                    }
                }
            }
            let eval = AttemptEvaluation {
                diagnostics,
                audit_errors,
                audit_warnings,
                suggested_patches: dedupe_patches(&suggested_patches),
                auto_fixable_patches: dedupe_patches(&auto_fixable_patches),
            };
            last_shot = Some(shot);
            Ok(eval)
        },
    )?;

    // Write the final frame's PNGs (the failing candidate on stop, or the
    // committed frame on success).
    let mut screenshot_path: Option<String> = None;
    let mut annotated_path: Option<String> = None;
    if let Some(shot) = last_shot.as_ref() {
        let out = job
            .out
            .as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(|| default_verify_out(&host));
        let annotated_out = job
            .annotated_out
            .as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(|| annotated_out_path(&out));
        let mut annotated = shot.image.clone();
        annotate_audit(
            &mut annotated,
            &shot.audit,
            &host.audit_rules(host.keyboard_open),
            host.app_origin(),
            host.app_size(false),
            shot.scale,
        );
        annotated.save_png(&annotated_out)?;
        shot.image.save_png(&out)?;
        screenshot_path = Some(absolute(&out));
        annotated_path = Some(absolute(&annotated_out));
    }

    let frame_id = last_shot.as_ref().map(|s| s.frame_id).unwrap_or(0);
    let renderer = last_shot
        .as_ref()
        .map(|s| s.renderer.to_string())
        .unwrap_or_default();
    let requested_backend = last_shot
        .as_ref()
        .map(|s| s.requested_backend.to_string())
        .unwrap_or_default();
    let degraded = last_shot.as_ref().map(|s| s.degraded).unwrap_or(false);
    let dpr = last_shot.as_ref().map(|s| s.dpr).unwrap_or(1.0);

    Ok(VerifyReport {
        contract: sofuu_ui::UI_CONTRACT_VERSION.to_string(),
        ok: outcome.ok,
        outcome: outcome.outcome.to_string(),
        code: outcome.code.clone(),
        attempt: outcome.attempt,
        attempts: outcome.history.len() as u32,
        max_attempts,
        restored_lkg: outcome.restored_lkg,
        committed: outcome.committed,
        frame_id,
        renderer,
        requested_backend,
        degraded,
        profile: host.profile.id.clone(),
        viewport: host.app_size(false),
        dpr,
        diagnostics: outcome.diagnostics.clone(),
        errors: outcome.errors,
        warnings: outcome.warnings,
        audit_errors: outcome.audit_errors,
        audit_warnings: outcome.audit_warnings,
        history: outcome.history.clone(),
        suggested_patches: outcome.suggested_patches.clone(),
        screenshot_path,
        annotated_path,
        hits_current: last_shot.as_ref().map(|s| s.hits_current).unwrap_or(false),
    })
}

/// Parse and run a serialized [`VerifyJob`] (CLI / JSON bridge).
pub fn verify_job_json(job_json: &str) -> Result<VerifyReport, String> {
    let job: VerifyJob = serde_json::from_str(job_json).map_err(|e| format!("verify job: {e}"))?;
    verify_contract(job)
}

/// Marker used by the CLI/JS bridge to keep the function name stable.
pub const REPAIR_CONTRACT_COMMAND: &str = "verify --repair-contract";

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ui::ir::{Align, Axis, Node, NodeKind, SizeSpec};
    use sofuu_ui::theme::ThemeMode;

    fn sample_scene() -> Scene {
        Scene::new(
            "verify",
            ThemeMode::Light,
            Node::new(
                "root",
                NodeKind::Container {
                    axis: Axis::Column,
                    align: Align::Stretch,
                    gap: 0.0,
                    fold_width: None,
                    scrollable: false,
                    interactive: false,
                    style: None,
                    children: vec![Node::new("label", NodeKind::Spacer)],
                },
            ),
        )
    }

    fn style_patch(id: &str) -> ScenePatch {
        ScenePatch::UpdateStyle {
            id: id.to_string(),
            width: Some(SizeSpec::Fill(1.0)),
            height: None,
            min_width: None,
            min_height: None,
            flex_shrink: Some(1.0),
            wrap: None,
            scrollable: None,
        }
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-verify-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    /// A Row whose only child is 500 px wide in a ~360 px viewport:
    /// E_UI_OVERFLOW with a validated `UpdateStyle { width: Fill(1.0) }` fix.
    fn overflow_scene() -> Scene {
        let mut child =
            Node::new("wide", NodeKind::Spacer).with_size(SizeSpec::Px(500.0), SizeSpec::Px(20.0));
        child.layout.flex_shrink = 0.0;
        Scene::new(
            "overflow",
            ThemeMode::Light,
            Node::new(
                "root",
                NodeKind::Container {
                    axis: Axis::Row,
                    align: Align::Stretch,
                    gap: 0.0,
                    fold_width: None,
                    scrollable: false,
                    interactive: false,
                    style: None,
                    children: vec![child],
                },
            ),
        )
    }

    #[test]
    fn resolve_max_attempts_clamps_1_to_5() {
        assert_eq!(resolve_max_attempts(None), 3);
        assert_eq!(resolve_max_attempts(Some(0)), 3);
        assert_eq!(resolve_max_attempts(Some(1)), 1);
        assert_eq!(resolve_max_attempts(Some(3)), 3);
        assert_eq!(resolve_max_attempts(Some(9)), 5);
    }

    #[test]
    fn signature_buckets_rects_by_four_pixels() {
        assert_eq!(
            signature("E_UI_OVERFLOW", "n", [10.0, 20.0, 30.0, 40.0]),
            "E_UI_OVERFLOW|n|3|5|8|10"
        );
        // Within the same 4 px bucket → same signature.
        assert_eq!(
            signature("E_UI_OVERFLOW", "n", [11.0, 21.0, 31.0, 39.0]),
            signature("E_UI_OVERFLOW", "n", [10.0, 20.0, 30.0, 40.0])
        );
        // Non-finite rects map to a stable sentinel.
        assert_eq!(
            signature("E_UI_OVERFLOW", "n", [f32::NAN, 0.0, 0.0, 0.0]),
            format!("E_UI_OVERFLOW|n|{}|0|0|0", i32::MIN)
        );
    }

    #[test]
    fn repair_loop_succeeds_on_attempt_2_after_applying_suggested_patch() {
        let lkg = sample_scene();
        let patch = style_patch("label");
        let expected_patch = patch.clone();
        let outcome = run_repair_loop(&lkg, &[], 3, true, move |attempt, candidate| {
            if attempt == 1 {
                Ok(AttemptEvaluation {
                    diagnostics: vec![UiDiagnostic::error(
                        DiagnosticStage::Layout,
                        "E_UI_OVERFLOW",
                        "label",
                        "right edge exceeds parent",
                    )
                    .with_retryable(true)
                    .with_auto_fixable(true)
                    .with_suggested_patch(Some(expected_patch.clone()))],
                    audit_errors: Vec::new(),
                    audit_warnings: 0,
                    suggested_patches: vec![expected_patch.clone()],
                    auto_fixable_patches: vec![expected_patch.clone()],
                })
            } else {
                // The suggested patch was staged on the candidate.
                let node = candidate.root.find("label").expect("label");
                assert_eq!(node.width, SizeSpec::Fill(1.0));
                assert_eq!(node.layout.flex_shrink, 1.0);
                Ok(AttemptEvaluation {
                    diagnostics: Vec::new(),
                    audit_errors: Vec::new(),
                    audit_warnings: 0,
                    suggested_patches: Vec::new(),
                    auto_fixable_patches: Vec::new(),
                })
            }
        })
        .expect("loop");
        assert!(outcome.ok);
        assert_eq!(outcome.outcome, "fixed");
        assert_eq!(outcome.attempt, 2);
        assert!(outcome.committed);
        assert!(!outcome.restored_lkg);
        assert_eq!(outcome.history.len(), 2);
        assert_eq!(outcome.history[0].applied_fixes.len(), 1);
        assert!(outcome.history[1].ok);
        let _ = patch;
    }

    #[test]
    fn repair_loop_stops_on_attempt_2_with_cycle_when_error_repeats() {
        let lkg = sample_scene();
        let outcome = run_repair_loop(&lkg, &[], 3, false, |_attempt, _candidate| {
            Ok(AttemptEvaluation {
                diagnostics: vec![UiDiagnostic::error(
                    DiagnosticStage::Layout,
                    "E_UI_OVERFLOW",
                    "label",
                    "right edge exceeds parent",
                )
                .with_rect([0.0, 10.0, 100.0, 20.0])
                .with_retryable(true)],
                audit_errors: Vec::new(),
                audit_warnings: 0,
                suggested_patches: vec![style_patch("label")],
                auto_fixable_patches: vec![style_patch("label")],
            })
        })
        .expect("loop");
        assert!(!outcome.ok);
        assert_eq!(outcome.outcome, "cycle");
        assert_eq!(outcome.code.as_deref(), Some(E_EMU_REPAIR_CYCLE));
        assert_eq!(outcome.attempt, 2);
        assert!(outcome.restored_lkg);
        assert!(!outcome.committed);
        assert_eq!(outcome.history.len(), 2);
        assert_eq!(outcome.final_scene, lkg);
    }

    #[test]
    fn repair_loop_stops_on_attempt_3_with_retry_exhausted() {
        let lkg = sample_scene();
        let outcome = run_repair_loop(&lkg, &[], 3, true, |attempt, _candidate| {
            // Different rect per attempt → new signature every time, never fixed.
            Ok(AttemptEvaluation {
                diagnostics: vec![UiDiagnostic::error(
                    DiagnosticStage::Layout,
                    "E_UI_OVERFLOW",
                    "label",
                    "right edge exceeds parent",
                )
                .with_rect([0.0, attempt as f32 * 12.0, 100.0, 20.0])
                .with_retryable(true)],
                audit_errors: Vec::new(),
                audit_warnings: 0,
                suggested_patches: Vec::new(),
                auto_fixable_patches: Vec::new(),
            })
        })
        .expect("loop");
        assert!(!outcome.ok);
        assert_eq!(outcome.outcome, "exhausted");
        assert_eq!(outcome.code.as_deref(), Some(E_EMU_RETRY_EXHAUSTED));
        assert_eq!(outcome.attempt, 3);
        assert!(outcome.restored_lkg);
        assert!(!outcome.committed);
        assert_eq!(outcome.history.len(), 3);
        assert_eq!(outcome.final_scene, lkg);
    }

    #[test]
    fn repair_loop_stops_on_attempt_1_for_non_retryable_error() {
        let lkg = sample_scene();
        let outcome = run_repair_loop(&lkg, &[], 3, true, |_attempt, _candidate| {
            Ok(AttemptEvaluation {
                diagnostics: vec![UiDiagnostic::error(
                    DiagnosticStage::Validate,
                    "E_UI_UNKNOWN_COMPONENT",
                    "ghost",
                    "unknown uiKit widget",
                )
                .with_retryable(false)],
                audit_errors: Vec::new(),
                audit_warnings: 0,
                suggested_patches: Vec::new(),
                auto_fixable_patches: Vec::new(),
            })
        })
        .expect("loop");
        assert!(!outcome.ok);
        assert_eq!(outcome.outcome, "non_retryable");
        assert_eq!(outcome.code.as_deref(), Some("E_UI_UNKNOWN_COMPONENT"));
        assert_eq!(outcome.attempt, 1);
        assert!(outcome.restored_lkg);
        assert_eq!(outcome.history.len(), 1);
        assert_eq!(outcome.final_scene, lkg);
    }

    #[test]
    fn repair_loop_rejects_invalid_patch_batch_as_non_retryable() {
        let lkg = sample_scene();
        // `set_text` targeting the container root is a structural bad prop.
        let patches = vec![ScenePatch::SetText {
            id: "root".into(),
            content: "nope".into(),
        }];
        let outcome = run_repair_loop(&lkg, &patches, 3, true, |_attempt, _candidate| {
            panic!("an invalid batch must never be rendered");
        })
        .expect("loop");
        assert!(!outcome.ok);
        assert_eq!(outcome.outcome, "non_retryable");
        assert_eq!(outcome.code.as_deref(), Some("E_UI_BAD_PROP"));
        assert_eq!(outcome.attempt, 1);
        assert!(outcome.restored_lkg);
        assert_eq!(outcome.history.len(), 1);
    }

    #[test]
    fn verify_contract_auto_fix_recovers_on_attempt_2() {
        let dir = temp_dir("autofix");
        let job = VerifyJob {
            app: overflow_scene(),
            config: EmulatorConfig {
                platform: "android".into(),
                ..EmulatorConfig::default()
            },
            patches: Vec::new(),
            max_attempts: Some(3),
            auto_fix: true,
            out: Some(dir.join("fixed.png").display().to_string()),
            annotated_out: None,
            scale_limit: Some(1.0),
        };
        let report = verify_contract(job).expect("verify");
        assert!(report.ok, "report: {}", report.to_json_pretty());
        assert_eq!(report.contract, "ui-contract-v1");
        assert_eq!(report.outcome, "fixed");
        assert_eq!(report.attempt, 2);
        assert!(report.committed);
        assert!(!report.restored_lkg);
        assert_eq!(report.history.len(), 2);
        assert!(
            report
                .history
                .iter()
                .any(|h| h.attempt == 1
                    && h.signatures.iter().any(|s| s.starts_with("E_UI_OVERFLOW|"))),
            "attempt 1 signatures: {:?}",
            report.history
        );
        assert!(report
            .screenshot_path
            .as_ref()
            .map(|p| std::path::Path::new(p).exists())
            .unwrap_or(false));
        assert!(report
            .annotated_path
            .as_ref()
            .map(|p| std::path::Path::new(p).exists())
            .unwrap_or(false));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn verify_contract_without_auto_fix_detects_cycle() {
        let dir = temp_dir("cycle");
        let job = VerifyJob {
            app: overflow_scene(),
            config: EmulatorConfig {
                platform: "android".into(),
                ..EmulatorConfig::default()
            },
            patches: Vec::new(),
            max_attempts: Some(3),
            auto_fix: false,
            out: Some(dir.join("cycle.png").display().to_string()),
            annotated_out: None,
            scale_limit: Some(1.0),
        };
        let report = verify_contract(job).expect("verify");
        assert!(!report.ok);
        assert_eq!(report.outcome, "cycle");
        assert_eq!(report.code.as_deref(), Some(E_EMU_REPAIR_CYCLE));
        assert_eq!(report.attempt, 2);
        assert!(report.restored_lkg);
        assert!(!report.committed);
        assert!(report
            .annotated_path
            .as_ref()
            .map(|p| std::path::Path::new(p).exists())
            .unwrap_or(false));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn verify_contract_max_attempts_one_reports_exhausted() {
        let dir = temp_dir("exhausted");
        let job = VerifyJob {
            app: overflow_scene(),
            config: EmulatorConfig {
                platform: "android".into(),
                ..EmulatorConfig::default()
            },
            patches: Vec::new(),
            max_attempts: Some(1),
            auto_fix: false,
            out: Some(dir.join("exhausted.png").display().to_string()),
            annotated_out: None,
            scale_limit: Some(1.0),
        };
        let report = verify_contract(job).expect("verify");
        assert!(!report.ok);
        assert_eq!(report.outcome, "exhausted");
        assert_eq!(report.code.as_deref(), Some(E_EMU_RETRY_EXHAUSTED));
        assert_eq!(report.attempt, 1);
        assert!(report.restored_lkg);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn verify_contract_rejects_bad_patch_batch() {
        let dir = temp_dir("badpatch");
        let job = VerifyJob {
            app: sample_scene(),
            config: EmulatorConfig {
                platform: "android".into(),
                ..EmulatorConfig::default()
            },
            patches: vec![ScenePatch::SetText {
                id: "root".into(),
                content: "nope".into(),
            }],
            max_attempts: Some(3),
            auto_fix: true,
            out: Some(dir.join("bad.png").display().to_string()),
            annotated_out: None,
            scale_limit: Some(1.0),
        };
        let report = verify_contract(job).expect("verify");
        assert!(!report.ok);
        assert_eq!(report.outcome, "non_retryable");
        assert_eq!(report.code.as_deref(), Some("E_UI_BAD_PROP"));
        assert_eq!(report.attempt, 1);
        assert!(report.restored_lkg);
        assert!(report.screenshot_path.is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn verify_job_json_round_trips() {
        let job = VerifyJob {
            app: sample_scene(),
            config: EmulatorConfig::default(),
            patches: vec![style_patch("label")],
            max_attempts: Some(4),
            auto_fix: true,
            out: None,
            annotated_out: None,
            scale_limit: Some(1.0),
        };
        let json = serde_json::to_string(&job).expect("job json");
        let back: VerifyJob = serde_json::from_str(&json).expect("job back");
        assert_eq!(back.max_attempts, Some(4));
        assert!(back.auto_fix);
        assert_eq!(back.patches, vec![style_patch("label")]);
        assert_eq!(back.app.title, job.app.title);
    }
}
