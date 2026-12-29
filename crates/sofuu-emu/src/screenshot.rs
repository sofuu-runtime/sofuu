//! Headless screenshot engine: `clean`, `annotated` and `filmstrip` PNGs.
//!
//! The screenshot path never opens a window. It compiles the app scene at the
//! platform's exact logical viewport, compiles the device chrome around a
//! clone of it, rasterizes the resulting `DrawList` into an RGBA buffer and
//! encodes PNG. The same run produces the geometric `AuditReport` so pixels
//! and JSON can never drift apart.
//!
//! Two app compiles are intentional:
//!
//! * the **audit** engine renders only the app at `app_size`, so tagged
//!   rectangles are app-local and emulator chrome (status bar buttons, home
//!   indicator) never pollutes the report;
//! * the **pixel** engine renders the full device frame, including status bar,
//!   Dynamic Island / punch hole, titlebar, home bar and the IME overlay.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use sofuu_ui::draw::DrawList;
use sofuu_ui::hit_test::ScrollPhysics;
use sofuu_ui::ir::{Scene, ScenePatch};
use sofuu_ui::theme::ThemeMode;
use sofuu_ui::UiEngine;

use crate::annotate::{annotate_audit, draw_label, draw_panel};
use crate::host::{EmulatorConfig, EmulatorHost};
use crate::image::RgbaImage;
use crate::profiles::resolve;
use crate::raster::{rasterize, RasterStats};

/// One of the three AI-oriented output modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureMode {
    /// True user view: no audit overlay.
    #[default]
    Clean,
    /// True user view + numbered interactive boxes and violation callouts.
    Annotated,
    /// Up to six platform states stitched into one labeled contact sheet.
    Filmstrip,
}

impl CaptureMode {
    pub fn as_str(self) -> &'static str {
        match self {
            CaptureMode::Clean => "clean",
            CaptureMode::Annotated => "annotated",
            CaptureMode::Filmstrip => "filmstrip",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "clean" | "user" => Ok(CaptureMode::Clean),
            "annotated" | "audit" | "overlay" => Ok(CaptureMode::Annotated),
            "filmstrip" | "contact" | "matrix" => Ok(CaptureMode::Filmstrip),
            other => Err(format!(
                "unknown capture mode `{other}` (expected clean, annotated or filmstrip)"
            )),
        }
    }
}

/// Headless scroll gesture replayed after the patch stream (E7).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScrollAction {
    pub id: String,
    pub delta_y: f32,
}

/// Options shared by every capture mode.
#[derive(Clone, Debug, Default)]
pub struct ShotOptions {
    pub mode: CaptureMode,
    /// PNG destination. `None` uses `.sofu/screenshots/<platform>-<device>-<mode>.png`.
    pub out: Option<PathBuf>,
    /// Optional `audit.json` destination.
    pub audit_json: Option<PathBuf>,
    /// Cap the physical scale (e.g. `1.0` for fast CI captures).
    pub scale_limit: Option<f32>,
    /// Hard cap for filmstrip tiles (the plan calls for six).
    pub max_tiles: usize,
    /// Scroll gestures replayed after the patch stream.
    pub scrolls: Vec<ScrollAction>,
    /// Strict verification: fail on any Error issue or GPU unsupported-primitive /
    /// effect-bypass diagnostic, and write an annotated companion PNG.
    pub strict: bool,
}

impl ShotOptions {
    pub fn new(mode: CaptureMode) -> Self {
        Self {
            mode,
            max_tiles: 6,
            ..Self::default()
        }
    }
}

/// Declarative render job used by the `sofuu-emu` binary and by
/// `sofuu-core`'s dynamic bridge. Keeping it JSON-shaped means the core never
/// links `sofuu-emu` statically.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenderJob {
    #[serde(default)]
    pub app: Option<Scene>,
    #[serde(default)]
    pub config: EmulatorConfig,
    #[serde(default)]
    pub mode: CaptureMode,
    #[serde(default)]
    pub out: Option<String>,
    #[serde(default)]
    pub audit_json: Option<String>,
    #[serde(default)]
    pub scale_limit: Option<f32>,
    /// Patch stream recorded from `sofuu.ui` (mount + incremental updates).
    /// Replayed through `UiEngine` before the frame is captured.
    #[serde(default)]
    pub patches: Vec<ScenePatch>,
    /// Headless scroll gestures replayed after `patches` (E7).
    #[serde(default)]
    pub scrolls: Vec<ScrollAction>,
    #[serde(default)]
    pub fail_on_error: bool,
    /// Optional backend request (`auto`, `software`, `metal`, `egl`, `wgl`, `vulkan`);
    /// equivalent to `SOFUU_EMU_RENDERER` for this job.
    #[serde(default)]
    pub backend: Option<String>,
    /// Strict verification mode (non-zero exit on Error issues or GPU
    /// unsupported-primitive / effect-bypass diagnostics, plus an annotated
    /// companion PNG).
    #[serde(default)]
    pub strict: bool,
    /// Optional multi-state filmstrip. Each tile carries its own config and
    /// app scene so callers can drive different scenarios/keyboards.
    #[serde(default)]
    pub tiles: Vec<RenderTileJob>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RenderTileJob {
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub config: EmulatorConfig,
    pub app: Scene,
    #[serde(default)]
    pub patches: Vec<ScenePatch>,
}

impl RenderJob {
    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|e| format!("render job: {e}"))
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TileCapture {
    pub label: String,
    pub platform: String,
    pub device: String,
    pub width: u32,
    pub height: u32,
    pub audit: sofuu_ui::AuditReport,
}

/// CLI/JS-facing result. PNG bytes stay in [`Captured::image`] and are not
/// serialized (agents read paths instead of base64).
#[derive(Clone, Debug, Serialize)]
pub struct Captured {
    /// Contract version of this report (`ui-contract-v1`).
    pub contract: String,
    pub ok: bool,
    pub capture_png: Option<String>,
    pub mode: String,
    pub platform: String,
    pub device: String,
    pub width: u32,
    pub height: u32,
    /// Backend that produced the pixels (`metal` / `egl` / `wgl` / `vulkan` / `software`).
    pub renderer: String,
    /// Requested backend (`auto` unless `SOFUU_EMU_RENDERER` says otherwise).
    #[serde(default)]
    pub renderer_requested: String,
    /// Backend the caller asked for (`auto`, `metal`, `egl`, `wgl`, `vulkan`, `software`).
    #[serde(default)]
    pub requested_backend: String,
    /// Backend that actually produced the pixels.
    #[serde(default)]
    pub actual_backend: String,
    /// Certification tier of the active backend (`tier1` / `tier2`).
    #[serde(default)]
    pub backend_tier: String,
    /// True when auto mode fell back to the software rasterizer.
    #[serde(default)]
    pub degraded: bool,
    /// Why the renderer degraded (`None` when not degraded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degrade_reason: Option<String>,
    /// `ui-contract-v1` GPU diagnostics from offscreen rendering and fallbacks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<serde_json::Value>,
    /// Strict verification mode was requested.
    #[serde(default)]
    pub strict: bool,
    /// Frame id of the layout solve that produced the pixels.
    #[serde(default)]
    pub frame_id: u64,
    /// Platform profile id (`android`, `ios`, `macos`, `windows`, `linux`).
    #[serde(default)]
    pub profile: String,
    /// Logical app viewport `[w, h]`.
    #[serde(default)]
    pub viewport: [f32; 2],
    /// Device pixel ratio (`physical / logical`).
    #[serde(default)]
    pub dpr: f32,
    /// Canonical audit summary (errors/warnings/interactive nodes).
    #[serde(default)]
    pub audit_summary: sofuu_ui::AuditSummary,
    /// Render performance counters for the frame.
    #[serde(default)]
    pub perf: sofuu_ui::AuditPerf,
    /// Clean screenshot path (same as `capture_png`).
    #[serde(default)]
    pub screenshot_path: Option<String>,
    /// Annotated screenshot path (annotated mode or the strict companion image).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotated_path: Option<String>,
    /// Hit-test regions belong to the compiled frame (no stale rects after
    /// resize/patch).
    #[serde(default)]
    pub hits_current: bool,
    pub capture_ms: f64,
    pub audit: sofuu_ui::AuditReport,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiles: Vec<TileCapture>,
    #[serde(skip)]
    pub image: RgbaImage,
}

impl Captured {
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// True when strict verification failed: any Error issue, or any
    /// `W_GPU_UNSUPPORTED_PRIMITIVE` / `W_GPU_EFFECT_BYPASSED` diagnostic.
    pub fn strict_failed(&self) -> bool {
        self.strict
            && (self.audit.has_errors()
                || self.diagnostics.iter().any(|d| {
                    matches!(d["severity"].as_str(), Some("error"))
                        || matches!(
                            d["code"].as_str(),
                            Some("W_GPU_UNSUPPORTED_PRIMITIVE") | Some("W_GPU_EFFECT_BYPASSED")
                        )
                }))
    }

    pub fn write_audit_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
        }
        let json = serde_json::to_string_pretty(&self.audit)
            .map_err(|e| format!("audit json: {e}"))?;
        std::fs::write(path, json).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Output of compiling + rasterizing one frame, before file encoding.
pub struct FrameShot {
    pub image: RgbaImage,
    pub audit: sofuu_ui::AuditReport,
    pub stats: RasterStats,
    pub scale: f32,
    pub frames: u32,
    pub settled: bool,
    /// `metal` / `egl` / `wgl` / `vulkan` when the GPU offscreen path ran, else `software`.
    pub renderer: &'static str,
    /// Requested backend from `SOFUU_EMU_RENDERER` (`auto` by default).
    pub renderer_requested: &'static str,
    /// Requested backend (`auto` or an explicit name).
    pub requested_backend: &'static str,
    /// Backend that actually produced the pixels.
    pub actual_backend: &'static str,
    /// Certification tier of the active backend (`tier1` / `tier2`).
    pub backend_tier: &'static str,
    /// True when auto mode fell back to the software rasterizer.
    pub degraded: bool,
    /// Why the renderer degraded (`None` when not degraded).
    pub degrade_reason: Option<String>,
    /// `ui-contract-v1` GPU diagnostics from offscreen rendering and fallbacks.
    pub diagnostics: Vec<serde_json::Value>,
    /// Frame id of the layout solve that produced the pixels.
    pub frame_id: u64,
    /// Logical app viewport `[w, h]`.
    pub viewport: [f32; 2],
    /// Pixel scale factor.
    pub dpr: f32,
    /// Hit-test regions belong to the compiled frame (no stale rects).
    pub hits_current: bool,
}

/// Compile a frame and audit it. `mode` only affects metadata (annotation is
/// applied by the caller because filmstrip tiles are always clean).
pub fn render_frame(
    host: &EmulatorHost,
    app: Scene,
    mode: CaptureMode,
    scale_limit: Option<f32>,
) -> Result<FrameShot, String> {
    render_frame_patched(host, app, &[], mode, scale_limit)
}

/// Compile the app, replay every recorded `ScenePatch`, then capture.
pub fn render_frame_patched(
    host: &EmulatorHost,
    app: Scene,
    patches: &[ScenePatch],
    mode: CaptureMode,
    scale_limit: Option<f32>,
) -> Result<FrameShot, String> {
    render_frame_actions(host, app, patches, &[], mode, scale_limit)
}

/// Compile, replay patches and scroll gestures, then capture.
pub fn render_frame_actions(
    host: &EmulatorHost,
    app: Scene,
    patches: &[ScenePatch],
    scrolls: &[ScrollAction],
    mode: CaptureMode,
    scale_limit: Option<f32>,
) -> Result<FrameShot, String> {
    let app_size = host.app_size(false);
    let rules = host.audit_rules(host.keyboard_open);
    let mut app_engine = UiEngine::new(app.clone(), app_size);
    if let Some(accent) = host.config.accent {
        app_engine.set_accent(accent);
    }
    // Platform-exact edge behaviour: iOS/macOS rubber band, Android stretch,
    // desktop clamp + scrollbar.
    app_engine.set_scroll_physics(ScrollPhysics::for_platform(&host.profile.id));
    for patch in patches {
        app_engine.apply_patch(patch.clone());
    }
    if !scrolls.is_empty() {
        // Layout must exist before a scroll container can be resolved.
        let mut warm = DrawList::new();
        let _ = app_engine.tick_and_compile(1.0 / 60.0, &mut warm);
        for scroll in scrolls {
            app_engine.scroll_by(&scroll.id, scroll.delta_y);
        }
    }
    let mut app_dl = DrawList::new();
    let (app_frames, app_settled) = settle(&mut app_engine, &mut app_dl);
    let mut audit = app_engine.audit(&app_dl, &rules);
    audit.mode = mode.as_str().to_string();
    audit.platform = host.profile.id.clone();
    audit.device = host.device.id.clone();
    audit.viewport_px = app_size;
    audit.theme = mode_name(host.theme);
    audit.keyboard_open = host.keyboard_open && host.geometry().keyboard_height > 0.0;
    audit.settled = app_settled;
    audit.frames_stepped = app_frames;

    let g = host.geometry();
    let scale = pick_scale([g.width, g.height], g.scale, scale_limit);
    let final_app = app_engine.scene.clone();
    let device_scene = host.wrap_device_scene(final_app, false);
    let mut device_engine = UiEngine::new(device_scene, [g.width, g.height]);
    device_engine.set_render_scale(scale);
    if let Some(accent) = host.config.accent {
        device_engine.set_accent(accent);
    }
    device_engine.set_scroll_physics(ScrollPhysics::for_platform(&host.profile.id));
    if !scrolls.is_empty() {
        // The pixel engine is a fresh `UiEngine`, so it does not inherit the
        // audit engine's interaction state. Warm its layout and replay the
        // gestures here as well; otherwise `--actions scroll` changes the
        // audit rects but not the PNG.
        let mut warm = DrawList::new();
        let _ = device_engine.tick_and_compile(1.0 / 60.0, &mut warm);
        for scroll in scrolls {
            device_engine.scroll_by(&scroll.id, scroll.delta_y);
        }
    }
    let mut dl = DrawList::new();
    let (device_frames, device_settled) = settle(&mut device_engine, &mut dl);

    let bg = device_engine.theme.bg;
    let renderer_requested = crate::gpu::requested();
    let mut diagnostics: Vec<serde_json::Value> = Vec::new();
    for d in app_engine
        .sanitize_diagnostics()
        .iter()
        .chain(app_engine.layout_diagnostics().iter())
        .chain(app_engine.text_diagnostics().iter())
    {
        if let Ok(v) = serde_json::to_value(d) {
            diagnostics.push(v);
        }
    }
    let (mut img, stats, renderer, backend_tier, degraded, degrade_reason) =
        match crate::gpu::render_with_images(
            &dl,
            &device_engine.atlas,
            Some(&device_engine.images),
            [g.width, g.height],
            scale,
        )? {
            crate::gpu::RenderOutcome::Gpu(frame) => {
                diagnostics.extend(frame.diagnostics);
                let width = (g.width * scale).round().max(1.0) as u32;
                let height = (g.height * scale).round().max(1.0) as u32;
                (
                    RgbaImage {
                        width,
                        height,
                        pixels: frame.pixels,
                    },
                    RasterStats {
                        quads: dl.quads.len(),
                        ribbons: dl.ribbons.len(),
                        strokes: dl.strokes.len(),
                        glyphs: dl.glyphs.len(),
                        sprites: dl.sprites.len(),
                        backdrops: dl.backdrops.len(),
                        render_ms: frame.render_ms,
                    },
                    frame.backend,
                    frame.backend_tier,
                    false,
                    None,
                )
            }
            crate::gpu::RenderOutcome::SoftwareFallback {
                reason,
                diagnostics: gpu_diags,
            } => {
                diagnostics.extend(gpu_diags);
                diagnostics.push(software_fallback_diagnostic(&reason));
                let (img, stats) = crate::raster::rasterize_with_images(
                    &dl,
                    &device_engine.atlas,
                    Some(&device_engine.images),
                    [g.width, g.height],
                    scale,
                    unpack(bg),
                );
                (img, stats, "software", "tier1", true, Some(reason))
            }
            crate::gpu::RenderOutcome::SoftwareRequested => {
                let (img, stats) = crate::raster::rasterize_with_images(
                    &dl,
                    &device_engine.atlas,
                    Some(&device_engine.images),
                    [g.width, g.height],
                    scale,
                    unpack(bg),
                );
                (img, stats, "software", "tier1", false, None)
            }
        };

    // The IME is composited, never in layout flow, so a full-height app can
    // still be caught by `keyboard_occluded`.
    if host.keyboard_open && g.keyboard_height > 0.0 {
        if let Some(kb) = render_overlay_part(
            host,
            host.keyboard_node(),
            [g.width, g.keyboard_height.max(160.0)],
            scale,
        ) {
            let y = ((g.height - g.keyboard_height.max(160.0)) * scale).round() as i32;
            img.blit(&kb, 0, y);
        }
    }
    if g.home_bar_height > 0.0 {
        if let Some(bar) = render_overlay_part(
            host,
            host.home_bar_node(),
            [g.width, g.home_bar_height],
            scale,
        ) {
            let y = ((g.height - g.home_bar_height) * scale).round() as i32;
            img.blit(&bar, 0, y);
        }
    }

    audit.scale_factor = scale;
    audit.renderer = renderer.to_string();
    audit.renderer_requested = renderer_requested.to_string();
    let hits_current = app_engine
        .interaction
        .hits_are_current(app_engine.frame_id());
    if !hits_current {
        if let Ok(v) = serde_json::to_value(
            sofuu_ui::UiDiagnostic::error(
                sofuu_ui::DiagnosticStage::Emu,
                crate::codes::E_EMU_FRAME_STALE,
                String::new(),
                "hit-test regions are stale after settle (frame id mismatch)",
            )
            .with_retryable(true),
        ) {
            diagnostics.push(v);
        }
    }
    let ime_rect = if host.keyboard_open && g.keyboard_height > 0.0 {
        let kh = g.keyboard_height.max(160.0);
        Some([0.0, g.height - kh, g.width, kh])
    } else {
        None
    };
    let ink_diags = check_text_ink_presence(
        &img,
        &app_engine.scene.root,
        &app_engine.layout,
        host.app_origin(),
        app_size,
        scale,
        ime_rect,
        &diagnostics,
    );
    for d in ink_diags {
        if let Ok(v) = serde_json::to_value(&d) {
            diagnostics.push(v);
        }
    }
    audit.diagnostics = diagnostics
        .iter()
        .filter_map(|v| serde_json::from_value::<sofuu_ui::UiDiagnostic>(v.clone()).ok())
        .collect();
    audit.frames_stepped = audit.frames_stepped.max(device_frames);
    audit.settled = audit.settled && device_settled;
    audit.perf = sofuu_ui::AuditPerf {
        quads: stats.quads,
        ribbons: stats.ribbons,
        strokes: stats.strokes,
        glyphs: stats.glyphs,
        sprites: stats.sprites,
        render_ms: stats.render_ms,
    };

    Ok(FrameShot {
        image: img,
        audit,
        stats,
        scale,
        frames: device_frames,
        settled: device_settled,
        renderer,
        renderer_requested,
        requested_backend: renderer_requested,
        actual_backend: renderer,
        backend_tier,
        degraded,
        degrade_reason,
        diagnostics,
        frame_id: app_engine.frame_id(),
        viewport: app_size,
        dpr: scale,
        hits_current,
    })
}

/// Generalized pixel invariant (`UR-0`): verify every visible, non-empty,
/// non-transparent text node actually painted ink pixels inside its clipped
/// viewport rect in the final composited image.
///
/// Catches silent text loss from layout clipping, stale paint-cache replays,
/// zero-contrast/same-color fills, or backend draw drops without hardcoding
/// any screen or widget structure.
#[allow(clippy::too_many_arguments)]
fn check_text_ink_presence(
    img: &RgbaImage,
    root: &sofuu_ui::Node,
    layout: &sofuu_ui::LayoutMap,
    app_origin: [f32; 2],
    app_size: [f32; 2],
    scale: f32,
    ime_rect: Option<[f32; 4]>,
    existing_diagnostics: &[serde_json::Value],
) -> Vec<sofuu_ui::UiDiagnostic> {
    use sofuu_ui::ir::{LayerRole, Node, NodeKind};
    use std::collections::HashSet;

    fn intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        let x0 = a[0].max(b[0]);
        let y0 = a[1].max(b[1]);
        let x1 = (a[0] + a[2]).min(b[0] + b[2]);
        let y1 = (a[1] + a[3]).min(b[1] + b[3]);
        [x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0)]
    }

    fn contains_point(r: [f32; 4], px: f32, py: f32) -> bool {
        px >= r[0] && px <= r[0] + r[2] && py >= r[1] && py <= r[1] + r[3]
    }

    let missing_glyph_nodes: HashSet<String> = existing_diagnostics
        .iter()
        .filter(|d| d["code"].as_str() == Some(sofuu_ui::ui_codes::W_UI_GLYPH_MISSING))
        .filter_map(|d| d["node_id"].as_str().map(str::to_string))
        .collect();

    struct TextCandidate {
        id: String,
        rect: [f32; 4],
        paint_order: usize,
        has_overlay_ancestor: bool,
    }
    struct OverlayBox {
        rect: [f32; 4],
        paint_order: usize,
    }

    #[allow(clippy::too_many_arguments)]
    fn collect(
        node: &Node,
        path_hash: u64,
        layout: &sofuu_ui::LayoutMap,
        clip: [f32; 4],
        hidden: bool,
        in_overlay: bool,
        paint_order: &mut usize,
        texts: &mut Vec<TextCandidate>,
        overlays: &mut Vec<OverlayBox>,
    ) {
        let hidden = hidden || !node.visible || node.design_hidden;
        if hidden {
            return;
        }
        let my_order = *paint_order;
        *paint_order += 1;

        let rect = layout
            .get_path(path_hash)
            .or_else(|| (!node.id.is_empty()).then(|| layout.get(&node.id)).flatten());
        let is_overlay = matches!(
            node.layout.layer_role,
            Some(LayerRole::Overlay | LayerRole::Modal | LayerRole::Toast | LayerRole::Popover)
        );
        if is_overlay {
            if let Some(r) = rect {
                if r.w >= 1.0 && r.h >= 1.0 {
                    overlays.push(OverlayBox {
                        rect: [r.x, r.y, r.w, r.h],
                        paint_order: my_order,
                    });
                }
            }
        }
        let next_overlay = in_overlay || is_overlay;

        match &node.kind {
            NodeKind::Text {
                content, color, ..
            } => {
                let opaque_enough = color.map(|c| (c & 0xff) >= 13).unwrap_or(true);
                if !content.trim().is_empty() && opaque_enough {
                    if let Some(r) = rect {
                        let clipped = intersect([r.x, r.y, r.w, r.h], clip);
                        if clipped[2] >= 4.0 && clipped[3] >= 4.0 {
                            texts.push(TextCandidate {
                                id: node.id.clone(),
                                rect: clipped,
                                paint_order: my_order,
                                has_overlay_ancestor: next_overlay,
                            });
                        }
                    }
                }
            }
            NodeKind::Container {
                scrollable,
                children,
                ..
            } => {
                let next_clip = if *scrollable {
                    if let Some(r) = rect {
                        intersect(clip, [r.x, r.y, r.w, r.h])
                    } else {
                        clip
                    }
                } else {
                    clip
                };
                for (i, c) in children.iter().enumerate() {
                    let ch = sofuu_ui::layout::child_path_hash(path_hash, i, &c.id);
                    collect(
                        c,
                        ch,
                        layout,
                        next_clip,
                        false,
                        next_overlay,
                        paint_order,
                        texts,
                        overlays,
                    );
                }
            }
            NodeKind::Grid { children, .. } | NodeKind::Stack { children, .. } => {
                for (i, c) in children.iter().enumerate() {
                    let ch = sofuu_ui::layout::child_path_hash(path_hash, i, &c.id);
                    collect(
                        c,
                        ch,
                        layout,
                        clip,
                        false,
                        next_overlay,
                        paint_order,
                        texts,
                        overlays,
                    );
                }
            }
            _ => {}
        }
    }

    let vp_clip = [0.0, 0.0, app_size[0], app_size[1]];
    let root_hash = sofuu_ui::layout::child_path_hash(0, 0, &root.id);
    let mut order = 0usize;
    let mut texts = Vec::new();
    let mut overlays = Vec::new();
    collect(
        root,
        root_hash,
        layout,
        vp_clip,
        false,
        false,
        &mut order,
        &mut texts,
        &mut overlays,
    );

    let mut out = Vec::new();
    let scale = scale.max(1.0);
    for t in texts {
        if !t.id.is_empty() && missing_glyph_nodes.contains(&t.id) {
            continue;
        }
        let cx = t.rect[0] + t.rect[2] * 0.5;
        let cy = t.rect[1] + t.rect[3] * 0.5;
        if !t.has_overlay_ancestor
            && overlays
                .iter()
                .any(|ov| ov.paint_order > t.paint_order && contains_point(ov.rect, cx, cy))
        {
            continue;
        }
        if let Some(ime) = ime_rect {
            if contains_point(ime, cx + app_origin[0], cy + app_origin[1]) {
                continue;
            }
        }
        let x0 = (((t.rect[0] + app_origin[0]) * scale).floor() as i64).clamp(0, img.width as i64)
            as u32;
        let y0 = (((t.rect[1] + app_origin[1]) * scale).floor() as i64).clamp(0, img.height as i64)
            as u32;
        let x1 = (((t.rect[0] + t.rect[2] + app_origin[0]) * scale).ceil() as i64)
            .clamp(0, img.width as i64) as u32;
        let y1 = (((t.rect[1] + t.rect[3] + app_origin[1]) * scale).ceil() as i64)
            .clamp(0, img.height as i64) as u32;
        if x1.saturating_sub(x0) < 2 || y1.saturating_sub(y0) < 2 {
            continue;
        }
        let p0 = img.get(x0, y0);
        let mut max_delta = 0u8;
        'scan: for py in y0..y1 {
            for px in x0..x1 {
                let p = img.get(px, py);
                let d = p[0]
                    .abs_diff(p0[0])
                    .max(p[1].abs_diff(p0[1]))
                    .max(p[2].abs_diff(p0[2]));
                if d > max_delta {
                    max_delta = d;
                    if max_delta >= 4 {
                        break 'scan;
                    }
                }
            }
        }
        if max_delta < 4 {
            out.push(
                sofuu_ui::UiDiagnostic::error(
                    sofuu_ui::DiagnosticStage::Emu,
                    sofuu_ui::ui_codes::E_UI_TEXT_NO_INK,
                    t.id,
                    format!(
                        "visible non-empty text painted zero ink pixels inside its clipped rect (max channel delta {max_delta} LSB)"
                    ),
                )
                .with_rect(t.rect)
                .with_viewport(app_size)
                .with_retryable(true),
            );
        }
    }
    out
}

/// Build the `W_EMU_SOFTWARE_FALLBACK` diagnostic recorded when auto mode uses
/// the software rasterizer.
fn software_fallback_ui_diagnostic(reason: &str) -> sofuu_ui::UiDiagnostic {
    sofuu_ui::UiDiagnostic::warning(
        sofuu_ui::DiagnosticStage::Emu,
        crate::gpu::W_EMU_SOFTWARE_FALLBACK,
        String::new(),
        reason.to_string(),
    )
    .with_retryable(false)
}

/// JSON form of the `W_EMU_SOFTWARE_FALLBACK` diagnostic.
fn software_fallback_diagnostic(reason: &str) -> serde_json::Value {
    let diag = software_fallback_ui_diagnostic(reason);
    serde_json::to_value(&diag).unwrap_or_else(|_| {
        serde_json::json!({
            "contract": "ui-contract-v1",
            "stage": "emu",
            "code": crate::gpu::W_EMU_SOFTWARE_FALLBACK,
            "severity": "warning",
            "detail": reason,
        })
    })
}

/// Path of the strict-mode companion annotated PNG beside `out`.
pub(crate) fn annotated_out_path(out: &Path) -> PathBuf {
    let stem = out
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "capture".to_string());
    let ext = out
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_else(|| "png".to_string());
    let name = format!("{stem}.annotated.{ext}");
    match out.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// Capture a single device frame (clean or annotated).
pub fn capture(
    host: &EmulatorHost,
    app: Scene,
    opts: &ShotOptions,
) -> Result<Captured, String> {
    capture_patched(host, app, &[], opts)
}

/// Capture a single device frame after replaying recorded patches.
pub fn capture_patched(
    host: &EmulatorHost,
    app: Scene,
    patches: &[ScenePatch],
    opts: &ShotOptions,
) -> Result<Captured, String> {
    if opts.mode == CaptureMode::Filmstrip {
        let tile = FilmstripTile {
            label: format!("{} - {}", host.profile.name, host.device.name),
            host: host.clone(),
            app,
            patches: patches.to_vec(),
        };
        return capture_filmstrip(std::slice::from_ref(&tile), opts);
    }
    let start = Instant::now();
    let mut shot = render_frame_actions(
        host,
        app,
        patches,
        &opts.scrolls,
        opts.mode,
        opts.scale_limit,
    )?;
    let out = opts
        .out
        .clone()
        .unwrap_or_else(|| default_out(host, opts.mode));
    let mut annotated_path: Option<String> = None;
    if opts.mode == CaptureMode::Annotated {
        annotate_audit(
            &mut shot.image,
            &shot.audit,
            &host.audit_rules(host.keyboard_open),
            host.app_origin(),
            host.app_size(false),
            shot.scale,
        );
        annotated_path = Some(absolute(&out));
    } else if opts.strict {
        // Strict mode always leaves an annotated companion image so a visual
        // model can see exactly where each diagnostic points.
        let mut annotated = shot.image.clone();
        annotate_audit(
            &mut annotated,
            &shot.audit,
            &host.audit_rules(host.keyboard_open),
            host.app_origin(),
            host.app_size(false),
            shot.scale,
        );
        let annotated_out = annotated_out_path(&out);
        annotated.save_png(&annotated_out)?;
        annotated_path = Some(absolute(&annotated_out));
    }
    shot.image.save_png(&out)?;
    shot.audit.capture_png = Some(absolute(&out));
    let strict_failed = opts.strict
        && (shot.audit.has_errors()
            || shot.diagnostics.iter().any(|d| {
                matches!(d["severity"].as_str(), Some("error"))
                    || matches!(
                        d["code"].as_str(),
                        Some("W_GPU_UNSUPPORTED_PRIMITIVE") | Some("W_GPU_EFFECT_BYPASSED")
                    )
            }));
    let captured = Captured {
        contract: sofuu_ui::UI_CONTRACT_VERSION.to_string(),
        ok: !shot.audit.has_errors() && !strict_failed,
        capture_png: Some(absolute(&out)),
        mode: opts.mode.as_str().to_string(),
        platform: host.profile.id.clone(),
        device: host.device.id.clone(),
        width: shot.image.width,
        height: shot.image.height,
        renderer: shot.renderer.to_string(),
        renderer_requested: shot.renderer_requested.to_string(),
        requested_backend: shot.requested_backend.to_string(),
        actual_backend: shot.actual_backend.to_string(),
        backend_tier: shot.backend_tier.to_string(),
        degraded: shot.degraded,
        degrade_reason: shot.degrade_reason.clone(),
        diagnostics: shot.diagnostics.clone(),
        strict: opts.strict,
        frame_id: shot.frame_id,
        profile: host.profile.id.clone(),
        viewport: shot.viewport,
        dpr: shot.dpr,
        audit_summary: shot.audit.summary.clone(),
        perf: shot.audit.perf.clone(),
        screenshot_path: Some(absolute(&out)),
        annotated_path,
        hits_current: shot.hits_current,
        capture_ms: start.elapsed().as_secs_f64() * 1000.0,
        audit: shot.audit,
        tiles: Vec::new(),
        image: shot.image,
    };
    if let Some(path) = &opts.audit_json {
        captured
            .write_audit_json(path)
            .map_err(|e| format!("{}: {e}", crate::codes::E_EMU_AUDIT_FAILED))?;
    }
    Ok(captured)
}

pub struct FilmstripTile {
    pub label: String,
    pub host: EmulatorHost,
    pub app: Scene,
    #[doc(hidden)]
    pub patches: Vec<ScenePatch>,
}

/// Stitch up to six platform states into a single labeled contact sheet.
pub fn capture_filmstrip(
    tiles: &[FilmstripTile],
    opts: &ShotOptions,
) -> Result<Captured, String> {
    if tiles.is_empty() {
        return Err("filmstrip needs at least one tile".to_string());
    }
    let limit = opts.max_tiles.clamp(1, 6);
    if tiles.len() > limit {
        return Err(format!(
            "filmstrip supports at most {limit} tiles (received {})",
            tiles.len()
        ));
    }
    let start = Instant::now();
    let mut rendered = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let shot = render_frame_actions(
            &tile.host,
            tile.app.clone(),
            &tile.patches,
            &opts.scrolls,
            CaptureMode::Clean,
            Some(1.0),
        )?;
        rendered.push((tile, shot));
    }

    const CELL_W: u32 = 340;
    const CELL_H: u32 = 660;
    const PAD: u32 = 18;
    const TITLE: u32 = 30;
    let n = rendered.len();
    let cols = match n {
        1 => 1,
        2 => 2,
        _ => 3,
    };
    let rows = n.div_ceil(cols);
    let cell_w = CELL_W;
    let cell_h = CELL_H;
    let width = PAD + cols as u32 * (cell_w + PAD);
    let mut height = PAD + rows as u32 * (cell_h + TITLE + PAD);

    let mut sheet = RgbaImage::new(width, height, [11, 14, 20, 255]);

    let mut tile_captures = Vec::with_capacity(n);
    let mut merged = sofuu_ui::AuditReport {
        mode: CaptureMode::Filmstrip.as_str().to_string(),
        platform: "filmstrip".to_string(),
        device: format!("{n} tiles"),
        theme: mode_name(tiles[0].host.theme),
        keyboard_open: rendered.iter().any(|(_, s)| s.audit.keyboard_open),
        settled: rendered.iter().all(|(_, s)| s.audit.settled),
        frames_stepped: rendered.iter().map(|(_, s)| s.audit.frames_stepped).max().unwrap_or(0),
        ..sofuu_ui::AuditReport::default()
    };

    for (i, (tile, shot)) in rendered.iter().enumerate() {
        let col = i % cols;
        let row = i / cols;
        let x = PAD + col as u32 * (cell_w + PAD);
        let y = PAD + row as u32 * (cell_h + TITLE + PAD);
        // Card background + title.
        draw_panel(&mut sheet, x as f32, y as f32, cell_w as f32, (cell_h + TITLE) as f32, 0x141A24FF);
        draw_label(
            &mut sheet,
            &tile.label,
            x as f32 + 10.0,
            y as f32 + 7.0,
            12.0,
            0xFFFFFFFF,
            None,
        );
        let fit_max_w = cell_w - 20;
        let fit_max_h = cell_h - 16;
        let s = (fit_max_w as f32 / shot.image.width.max(1) as f32)
            .min(fit_max_h as f32 / shot.image.height.max(1) as f32)
            .min(1.0);
        let tw = (shot.image.width as f32 * s).round().max(1.0) as u32;
        let th = (shot.image.height as f32 * s).round().max(1.0) as u32;
        let thumb = shot.image.resize(tw, th);
        let dx = x as i32 + ((cell_w - tw) / 2) as i32;
        let dy = y as i32 + TITLE as i32 + ((cell_h - th) / 2) as i32;
        sheet.blit(&thumb, dx, dy);

        if merged.renderer.is_empty() {
            merged.renderer = shot.audit.renderer.clone();
        }
        if merged.renderer_requested.is_empty() {
            merged.renderer_requested = shot.audit.renderer_requested.clone();
        }
        merged.summary.errors += shot.audit.summary.errors;
        merged.summary.warnings += shot.audit.summary.warnings;
        merged.summary.interactive_nodes += shot.audit.summary.interactive_nodes;
        merged.perf.quads += shot.audit.perf.quads;
        merged.perf.ribbons += shot.audit.perf.ribbons;
        merged.perf.strokes += shot.audit.perf.strokes;
        merged.perf.glyphs += shot.audit.perf.glyphs;
        merged.perf.sprites += shot.audit.perf.sprites;
        merged.perf.render_ms += shot.audit.perf.render_ms;
        merged.issues.extend(shot.audit.issues.iter().cloned().map(|mut issue| {
            issue.detail = format!("[{}] {}", tile.label, issue.detail);
            issue
        }));
        tile_captures.push(TileCapture {
            label: tile.label.clone(),
            platform: tile.host.profile.id.clone(),
            device: tile.host.device.id.clone(),
            width: shot.image.width,
            height: shot.image.height,
            audit: shot.audit.clone(),
        });
    }

    // Keep at least one row even if a caller passes fewer tiles.
    if height == 0 {
        height = PAD;
    }
    let out = opts
        .out
        .clone()
        .unwrap_or_else(|| PathBuf::from(".sofu/screenshots/filmstrip.png"));
    sheet.save_png(&out)?;
    merged.capture_png = Some(absolute(&out));
    merged.viewport_px = [width as f32, height as f32];
    let captured = Captured {
        contract: sofuu_ui::UI_CONTRACT_VERSION.to_string(),
        ok: !merged.has_errors(),
        capture_png: Some(absolute(&out)),
        mode: CaptureMode::Filmstrip.as_str().to_string(),
        platform: "filmstrip".to_string(),
        device: format!("{n} tiles"),
        width,
        height,
        renderer: rendered
            .first()
            .map(|(_, s)| s.renderer)
            .unwrap_or("software")
            .to_string(),
        renderer_requested: rendered
            .first()
            .map(|(_, s)| s.renderer_requested)
            .unwrap_or("auto")
            .to_string(),
        strict: opts.strict,
        frame_id: rendered.first().map(|(_, s)| s.frame_id).unwrap_or(0),
        profile: rendered
            .first()
            .map(|(t, _)| t.host.profile.id.clone())
            .unwrap_or_else(|| "filmstrip".to_string()),
        viewport: [width as f32, height as f32],
        dpr: rendered.first().map(|(_, s)| s.dpr).unwrap_or(1.0),
        audit_summary: rendered
            .first()
            .map(|(_, s)| s.audit.summary.clone())
            .unwrap_or_default(),
        perf: rendered
            .first()
            .map(|(_, s)| s.audit.perf.clone())
            .unwrap_or_default(),
        screenshot_path: Some(absolute(&out)),
        annotated_path: None,
        hits_current: rendered.iter().all(|(_, s)| s.hits_current),
        requested_backend: rendered
            .first()
            .map(|(_, s)| s.requested_backend)
            .unwrap_or("auto")
            .to_string(),
        actual_backend: rendered
            .first()
            .map(|(_, s)| s.actual_backend)
            .unwrap_or("software")
            .to_string(),
        backend_tier: rendered
            .first()
            .map(|(_, s)| s.backend_tier)
            .unwrap_or("tier1")
            .to_string(),
        degraded: rendered.iter().any(|(_, s)| s.degraded),
        degrade_reason: rendered.iter().find_map(|(_, s)| s.degrade_reason.clone()),
        diagnostics: rendered
            .iter()
            .flat_map(|(_, s)| s.diagnostics.iter().cloned())
            .collect(),
        capture_ms: start.elapsed().as_secs_f64() * 1000.0,
        audit: merged,
        tiles: tile_captures,
        image: sheet,
    };
    if let Some(path) = &opts.audit_json {
        captured
            .write_audit_json(path)
            .map_err(|e| format!("{}: {e}", crate::codes::E_EMU_AUDIT_FAILED))?;
    }
    Ok(captured)
}

/// Execute a serialized render job (used by the CLI and the core bridge).
pub fn run_job(job: RenderJob) -> Result<Captured, String> {
    if let Some(requested) = job.backend.as_deref() {
        crate::gpu::set_requested(requested)?;
    }
    let mut opts = ShotOptions::new(job.mode);
    opts.out = job.out.as_ref().map(PathBuf::from);
    opts.audit_json = job.audit_json.as_ref().map(PathBuf::from);
    opts.scale_limit = job.scale_limit;
    opts.scrolls = job.scrolls.clone();
    opts.strict = job.strict;
    if job.mode == CaptureMode::Filmstrip {
        if job.tiles.is_empty() {
            // A filmstrip with one implicit tile is still useful (labeled
            // device shot) but a real matrix should pass `tiles`.
            let app = job
                .app
                .ok_or_else(|| "filmstrip job needs `tiles` or an `app` scene".to_string())?;
            let host = EmulatorHost::new(job.config.clone())?;
            let label = format!("{} - {}", host.profile.name, host.device.name);
            let tile = FilmstripTile {
                label,
                host,
                app,
                patches: job.patches.clone(),
            };
            return capture_filmstrip(&[tile], &opts);
        }
        let mut tiles = Vec::with_capacity(job.tiles.len());
        for tile in job.tiles {
            let host = EmulatorHost::new(tile.config)?;
            let label = if tile.label.is_empty() {
                format!("{} - {}", host.profile.name, host.device.name)
            } else {
                tile.label
            };
            tiles.push(FilmstripTile {
                label,
                host,
                app: tile.app,
                patches: tile.patches,
            });
        }
        return capture_filmstrip(&tiles, &opts);
    }
    let app = job
        .app
        .ok_or_else(|| "render job is missing `app` scene".to_string())?;
    let host = EmulatorHost::new(job.config)?;
    capture_patched(&host, app, &job.patches, &opts)
}

/// Resolve a profile + device pair without building a host (CLI helpers).
pub fn device_name(platform: &str, device: Option<&str>) -> Result<(String, String), String> {
    let (p, d) = resolve(platform, device)?;
    Ok((p.id, d.id))
}

fn settle(engine: &mut UiEngine, dl: &mut DrawList) -> (u32, bool) {
    let mut frames = 0;
    loop {
        let _ = engine.tick_and_compile(1.0 / 60.0, dl);
        frames += 1;
        if !engine.is_dirty_or_animating() || frames >= 240 {
            break;
        }
    }
    (frames, !engine.is_dirty_or_animating())
}

fn render_overlay_part(
    host: &EmulatorHost,
    part: sofuu_ui::Node,
    size: [f32; 2],
    scale: f32,
) -> Option<RgbaImage> {
    let root = sofuu_ui::ir::Node::new(
        "emu_overlay_root",
        sofuu_ui::NodeKind::Container {
            axis: sofuu_ui::Axis::Column,
            align: sofuu_ui::Align::Stretch,
            gap: 0.0,
            fold_width: None,
            scrollable: false,
            interactive: false,
            style: None,
            children: vec![part],
        },
    )
    .with_size(
        sofuu_ui::SizeSpec::Px(size[0]),
        sofuu_ui::SizeSpec::Px(size[1]),
    );
    let scene = Scene::new("emu_overlay", host.theme, root);
    let mut engine = UiEngine::new(scene, size);
    let mut dl = DrawList::new();
    let _ = settle(&mut engine, &mut dl);
    /* Overlay parts are composited over the device frame, so the scene's
     * full-viewport clear quad must not paint the theme background. */
    if let Some(q) = dl.quads.first_mut() {
        if q.rect[0] == 0.0 && q.rect[1] == 0.0 && q.rect[2] >= size[0] && q.rect[3] >= size[1] {
            q.color_top = 0;
            q.color_bottom = 0;
        }
    }
    let (img, _) = rasterize(
        &dl,
        &engine.atlas,
        size,
        scale,
        crate::image::TRANSPARENT,
    );
    Some(img)
}

fn pick_scale(viewport: [f32; 2], preferred: f32, limit: Option<f32>) -> f32 {
    let mut scale = preferred.max(1.0);
    if let Some(limit) = limit {
        scale = scale.min(limit.max(0.5));
    }
    // Keep 6-tile contact sheets and store uploads bounded.
    let max_dim = 4096.0f32;
    let by_w = max_dim / viewport[0].max(1.0);
    let by_h = max_dim / viewport[1].max(1.0);
    scale.min(by_w).min(by_h).max(0.5)
}

fn mode_name(mode: ThemeMode) -> String {
    match mode {
        ThemeMode::Dark => "dark".to_string(),
        _ => "light".to_string(),
    }
}

fn default_out(host: &EmulatorHost, mode: CaptureMode) -> PathBuf {
    PathBuf::from(format!(
        ".sofu/screenshots/{}-{}-{}.png",
        host.profile.id,
        host.device.id,
        mode.as_str()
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

fn unpack(c: u32) -> [u8; 4] {
    sofuu_ui::draw::unpack_rgba8(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ui::ir::{Align, Axis, BoxStyle, Node, NodeKind, SizeSpec};

    fn app_scene() -> Scene {
        let mut kids = Vec::new();
        kids.push(
            Node::new(
                "heading",
                NodeKind::Text {
                    content: "Checkout".to_string(),
                    size: 24.0,
                    color: None,
                    mono: false,
                    family: None,
                    weight: 400,
                    wrap: false,
                },
            )
            .with_size(SizeSpec::Fill(1.0), SizeSpec::Px(40.0)),
        );
        for i in 0..4 {
            kids.push(
                Node::new(
                    &format!("row_{i}"),
                    NodeKind::Surface {
                        style: BoxStyle {
                            bg: Some(0xFF222222),
                            radius: [10.0; 4],
                            ..BoxStyle::default()
                        },
                        interactive: true,
                        child: None,
                    },
                )
                .with_size(SizeSpec::Fill(1.0), SizeSpec::Px(56.0)),
            );
        }
        kids.push(
            Node::new(
                "submit_btn",
                NodeKind::Button {
                    label: "Submit".to_string(),
                    tone: sofuu_ui::Tone::Info,
                    disabled: false,
                },
            )
            .with_size(SizeSpec::Fill(1.0), SizeSpec::Px(48.0)),
        );
        Scene::new(
            "test",
            ThemeMode::Light,
            Node::new(
                "root",
                NodeKind::Container {
                    axis: Axis::Column,
                    align: Align::Stretch,
                    gap: 12.0,
                    fold_width: None,
                    scrollable: false,
                    interactive: false,
                    style: None,
                    children: kids,
                },
            )
            .with_size(SizeSpec::Fill(1.0), SizeSpec::Fill(1.0)),
        )
    }

    #[test]
    fn clean_capture_writes_png_and_audit() {
        let dir = tempdir();
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "ios".to_string(),
            theme: ThemeMode::Light,
            ..EmulatorConfig::default()
        })
        .unwrap();
        let mut opts = ShotOptions::new(CaptureMode::Clean);
        opts.out = Some(dir.join("clean.png"));
        opts.audit_json = Some(dir.join("clean.json"));
        opts.scale_limit = Some(1.0);
        let cap = capture(&host, app_scene(), &opts).expect("capture");
        assert_eq!(cap.mode, "clean");
        assert!(cap.image.width >= 300);
        let path = cap.capture_png.clone().unwrap();
        assert!(std::path::Path::new(&path).exists());
        assert!(dir.join("clean.json").exists());
        assert_eq!(cap.audit.platform, "ios");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn capture_json_reports_requested_vs_actual_backend_and_diagnostics() {
        let dir = tempdir();
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "android".to_string(),
            theme: ThemeMode::Light,
            ..EmulatorConfig::default()
        })
        .unwrap();
        let mut opts = ShotOptions::new(CaptureMode::Clean);
        opts.out = Some(dir.join("diag.png"));
        opts.scale_limit = Some(1.0);
        let cap = capture(&host, app_scene(), &opts).expect("capture");
        let v = serde_json::from_str::<serde_json::Value>(&cap.to_json()).expect("captured json");
        assert_eq!(v["requested_backend"], crate::gpu::requested());
        assert_eq!(v["actual_backend"], cap.renderer);
        assert_eq!(v["degraded"], cap.degraded);
        if cap.renderer == "software" && crate::gpu::requested() == "auto" {
            assert_eq!(v["degraded"], true);
            assert!(v["degrade_reason"].as_str().is_some());
            assert!(
                v["diagnostics"]
                    .as_array()
                    .map(|a| a.iter().any(|d| d["code"] == "W_EMU_SOFTWARE_FALLBACK"))
                    .unwrap_or(false),
                "software fallback must emit W_EMU_SOFTWARE_FALLBACK: {v}"
            );
        } else {
            assert_eq!(v["degraded"], false);
        }
        // The software fallback diagnostic carries the ui-contract-v1 envelope.
        let diag = software_fallback_diagnostic("no gpu");
        assert_eq!(diag["contract"], "ui-contract-v1");
        assert_eq!(diag["stage"], "emu");
        assert_eq!(diag["code"], "W_EMU_SOFTWARE_FALLBACK");
        assert_eq!(diag["severity"], "warning");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn annotate_audit_draws_contract_diagnostics() {
        let rules = sofuu_ui::AuditRules {
            platform: "android".into(),
            viewport: [200.0, 200.0],
            ..sofuu_ui::AuditRules::default()
        };
        let mut report = sofuu_ui::AuditReport::default();
        report.diagnostics.push(
            sofuu_ui::UiDiagnostic::error(
                sofuu_ui::DiagnosticStage::Layout,
                "E_UI_OVERFLOW",
                "card",
                "bottom edge exceeds parent",
            )
            .with_rect([10.0, 10.0, 100.0, 40.0]),
        );
        let mut with_diag = crate::image::RgbaImage::new(200, 200, [0, 0, 0, 255]);
        annotate_audit(
            &mut with_diag,
            &report,
            &rules,
            [0.0, 0.0],
            [200.0, 200.0],
            1.0,
        );
        let mut without = crate::image::RgbaImage::new(200, 200, [0, 0, 0, 255]);
        let empty = sofuu_ui::AuditReport::default();
        annotate_audit(
            &mut without,
            &empty,
            &rules,
            [0.0, 0.0],
            [200.0, 200.0],
            1.0,
        );
        assert_ne!(
            with_diag.pixels, without.pixels,
            "diagnostic overlay must draw pixels"
        );
        assert!(
            with_diag
                .pixels
                .chunks_exact(4)
                .any(|p| p[0] > 150 && p[1] < 120),
            "expected a red error box/label"
        );
    }

    #[test]
    fn strict_mode_surfaces_layout_error_and_writes_annotated_companion() {
        use sofuu_ui::{Align, Axis, BoxStyle, NodeKind};
        let dir = tempdir();
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "android".to_string(),
            theme: ThemeMode::Light,
            ..EmulatorConfig::default()
        })
        .unwrap();
        // Two children in a column with negative gap → E_UI_OVERLAP_SIBLINGS (Error).
        let child = |id: &str| {
            Node::new(
                id,
                NodeKind::Surface {
                    style: BoxStyle {
                        bg: Some(0xFF336699),
                        radius: [4.0; 4],
                        ..BoxStyle::default()
                    },
                    interactive: false,
                    child: None,
                },
            )
            .with_size(SizeSpec::Fill(1.0), SizeSpec::Px(30.0))
        };
        let root = Node::new(
            "root",
            NodeKind::Container {
                axis: Axis::Column,
                align: Align::Stretch,
                gap: -10.0,
                fold_width: None,
                scrollable: false,
                interactive: false,
                style: None,
                children: vec![child("a"), child("b")],
            },
        );
        let scene = Scene::new("strict", ThemeMode::Light, root);
        let mut opts = ShotOptions::new(CaptureMode::Clean);
        opts.out = Some(dir.join("strict.png"));
        opts.scale_limit = Some(1.0);
        opts.strict = true;
        let cap = capture(&host, scene, &opts).expect("strict capture");
        assert!(cap.strict);
        assert!(!cap.ok);
        assert!(cap.strict_failed());
        assert!(
            cap.diagnostics
                .iter()
                .any(|d| d["code"] == "E_UI_OVERLAP_SIBLINGS"),
            "diagnostics: {:?}",
            cap.diagnostics
        );
        assert!(cap
            .audit
            .diagnostics
            .iter()
            .any(|d| d.code == "E_UI_OVERLAP_SIBLINGS"));
        let annotated = cap
            .annotated_path
            .clone()
            .expect("strict annotated companion");
        assert!(std::path::Path::new(&annotated).exists());
        assert_ne!(cap.capture_png, Some(annotated));
        assert_eq!(cap.screenshot_path, cap.capture_png);
        assert_eq!(cap.profile, "android");
        assert!(cap.viewport[0] > 0.0);
        assert_eq!(cap.dpr, 1.0);
        assert!(cap.frame_id > 0);
        assert_eq!(cap.audit_summary.errors, cap.audit.summary.errors);

        // JSON carries every cohesive ui-contract-v1 report field.
        let v: serde_json::Value = serde_json::from_str(&cap.to_json()).expect("json");
        for key in [
            "ok",
            "frame_id",
            "renderer",
            "profile",
            "viewport",
            "dpr",
            "diagnostics",
            "audit_summary",
            "perf",
            "screenshot_path",
            "annotated_path",
        ] {
            assert!(v.get(key).is_some(), "missing cohesive report key `{key}`");
        }
        assert_eq!(v["strict"], true);
        assert_eq!(v["contract"], "ui-contract-v1");
        assert!(
            matches!(v["backend_tier"].as_str(), Some("tier1") | Some("tier2")),
            "backend_tier: {}",
            v["backend_tier"]
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn annotated_capture_draws_overlay_pixels() {
        let dir = tempdir();
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "ios".to_string(),
            ..EmulatorConfig::default()
        })
        .unwrap();
        let clean = render_frame(&host, app_scene(), CaptureMode::Clean, Some(1.0)).unwrap();
        let annotated = render_frame(&host, app_scene(), CaptureMode::Annotated, Some(1.0)).unwrap();
        let mut img = annotated.image.clone();
        annotate_audit(
            &mut img,
            &annotated.audit,
            &host.audit_rules(false),
            host.app_origin(),
            host.app_size(false),
            annotated.scale,
        );
        let diff = img
            .pixels
            .iter()
            .zip(clean.image.pixels.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(diff > 100, "annotation changed only {diff} bytes");
        let mut opts = ShotOptions::new(CaptureMode::Annotated);
        opts.out = Some(dir.join("annotated.png"));
        opts.scale_limit = Some(1.0);
        let cap = capture(&host, app_scene(), &opts).unwrap();
        assert!(cap.audit.nodes.iter().any(|n| n.interactive));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn filmstrip_stitches_labeled_tiles() {
        let dir = tempdir();
        let ios = EmulatorHost::new(EmulatorConfig {
            platform: "ios".to_string(),
            ..EmulatorConfig::default()
        })
        .unwrap();
        let android = EmulatorHost::new(EmulatorConfig {
            platform: "android".to_string(),
            ..EmulatorConfig::default()
        })
        .unwrap();
        let tiles = vec![
            FilmstripTile {
                label: "iOS Light".to_string(),
                host: ios,
                app: app_scene(),
                patches: Vec::new(),
            },
            FilmstripTile {
                label: "Android Dark".to_string(),
                host: android,
                app: app_scene(),
                patches: Vec::new(),
            },
        ];
        let mut opts = ShotOptions::new(CaptureMode::Filmstrip);
        opts.out = Some(dir.join("strip.png"));
        let cap = capture_filmstrip(&tiles, &opts).unwrap();
        assert_eq!(cap.tiles.len(), 2);
        assert!(cap.image.width > 600);
        assert!(cap.image.height > 600);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn capture_is_device_pixels_and_has_no_strip() {
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "android".to_string(),
            device: Some("sofuu-phone-411".to_string()),
            theme: ThemeMode::Light,
            ..EmulatorConfig::default()
        })
        .unwrap();
        let g = host.geometry();
        let shot = render_frame(&host, app_scene(), CaptureMode::Clean, None).unwrap();
        assert_eq!(
            shot.image.width,
            (g.width * g.scale).round() as u32,
            "capture width must be device points x scale"
        );
        assert_eq!(
            shot.image.height,
            (g.height * g.scale).round() as u32,
            "capture height must be device points x scale"
        );
        // The control strip is native host chrome and never enters the scene.
        let wrapped = host.wrap_device_scene(app_scene(), false);
        let json = serde_json::to_string(&wrapped).unwrap();
        assert!(!json.contains("emu_strip"));
        assert!(!json.contains("emu_toolbar"));
        assert!(!json.contains("emu_inspector"));
    }

    fn scroll_scene() -> Scene {
        let rows: Vec<Node> = (0..30)
            .map(|i| {
                Node::new(
                    format!("scroll_row_{i}"),
                    NodeKind::Button {
                        label: format!("Row {i}"),
                        tone: sofuu_ui::Tone::Neutral,
                        disabled: false,
                    },
                )
                .with_size(SizeSpec::Fill(1.0), SizeSpec::Px(48.0))
            })
            .collect();
        let list = Node::new(
            "list",
            NodeKind::Container {
                axis: Axis::Column,
                align: Align::Stretch,
                gap: 8.0,
                fold_width: None,
                scrollable: true,
                interactive: false,
                style: None,
                children: rows,
            },
        )
        .with_size(SizeSpec::Fill(1.0), SizeSpec::Fill(1.0));
        Scene::new("scroll-test", ThemeMode::Light, list)
    }

    #[test]
    fn scroll_actions_change_the_composited_pixels() {
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "android".to_string(),
            device: Some("sofuu-phone-411".to_string()),
            theme: ThemeMode::Light,
            ..EmulatorConfig::default()
        })
        .unwrap();
        let before =
            render_frame_actions(&host, scroll_scene(), &[], &[], CaptureMode::Clean, Some(1.0))
                .unwrap();
        let after = render_frame_actions(
            &host,
            scroll_scene(),
            &[],
            &[ScrollAction {
                id: "list".to_string(),
                delta_y: -600.0,
            }],
            CaptureMode::Clean,
            Some(1.0),
        )
        .unwrap();
        assert_eq!(before.image.width, after.image.width);
        assert_eq!(before.image.height, after.image.height);
        assert_ne!(
            before.image.pixels, after.image.pixels,
            "a scroll action must change the composited PNG, not only audit geometry"
        );
    }

    #[test]
    fn warm_headless_context_captures_a_frame_under_ten_ms() {
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "android".to_string(),
            device: Some("sofuu-phone-411".to_string()),
            theme: ThemeMode::Light,
            ..EmulatorConfig::default()
        })
        .unwrap();
        let g = host.geometry();
        // A warm 120 Hz host keeps ONE UiEngine and asks it for the next
        // frame. Cold capture (fresh engines, shader compile, glyph packing)
        // is a separate path; the gate is the steady-state stream.
        let mut engine = UiEngine::new(
            host.wrap_device_scene(app_scene(), false),
            [g.width, g.height],
        );
        let mut dl = DrawList::new();
        let (warm_frames, settled) = settle(&mut engine, &mut dl);
        assert!(settled, "device scene must settle after {warm_frames} frames");
        let background = unpack(engine.theme.bg);
        let mut samples = Vec::with_capacity(11);
        let mut stats = RasterStats::default();
        for i in 0..11 {
            let t = Instant::now();
            let _ = engine.tick_and_compile(1.0 / 120.0, &mut dl);
            let (img, frame_stats) = crate::raster::rasterize(
                &dl,
                &engine.atlas,
                [g.width, g.height],
                1.0,
                background,
            );
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if i > 0 {
                samples.push(ms);
                stats = frame_stats;
            }
            assert_eq!(img.width, g.width.round() as u32);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = samples[samples.len() / 2];
        eprintln!(
            "warm headless frame (software): median={median:.3} ms, min={:.3} ms, max={:.3} ms,              quads={} glyphs={}",
            samples[0],
            samples[samples.len() - 1],
            stats.quads,
            stats.glyphs
        );
        assert!(
            median < 10.0,
            "warm headless frame must stay under 10 ms (median {median:.3} ms)"
        );
    }

    #[test]
    fn software_and_gpu_renderers_agree_on_core_primitives() {
        use sofuu_ui::draw::{rgba8, QuadInstance, SpriteInstance, SPRITE_FLAG_SDF};
        use sofuu_ui::icons::IconAtlas;

        let host = EmulatorHost::new(EmulatorConfig {
            platform: "android".to_string(),
            device: Some("sofuu-phone-411".to_string()),
            theme: ThemeMode::Light,
            ..EmulatorConfig::default()
        })
        .unwrap();
        let g = host.geometry();
        let mut engine = UiEngine::new(
            host.wrap_device_scene(app_scene(), false),
            [g.width, g.height],
        );
        let mut dl = DrawList::new();
        let _ = settle(&mut engine, &mut dl);

        // Core primitives: quads + text + button are in `app_scene`; add an SDF
        // icon sprite and a magenta placeholder fault box (the dev/emu overlay
        // for unsupported primitives).
        let icons = IconAtlas::builtin();
        let uv = icons.uv("sparkles").expect("sparkles icon");
        dl.push_sprite(
            SpriteInstance::new([20.0, 360.0, 32.0, 32.0], uv)
                .with_tint(rgba8(0, 0, 0, 255))
                .with_flags(SPRITE_FLAG_SDF),
        );
        dl.push_quad(QuadInstance {
            rect: [20.0, 400.0, 60.0, 40.0],
            radii: [4.0; 4],
            color_top: rgba8(255, 0, 255, 48),
            color_bottom: rgba8(255, 0, 255, 48),
            border_color: rgba8(255, 0, 255, 255),
            shadow_color: 0,
            params: [1.5, 0.0, 0.0, 1.0],
            clip_id: 0,
            _pad: [0; 3],
        });

        let bg = unpack(engine.theme.bg);
        let (sw, _) = crate::raster::rasterize(&dl, &engine.atlas, [g.width, g.height], 1.0, bg);
        let frame = match crate::gpu::render_for("auto", &dl, &engine.atlas, [g.width, g.height], 1.0)
            .expect("gpu render outcome")
        {
            crate::gpu::RenderOutcome::Gpu(frame) => frame,
            // No GPU on this host: the software path is the documented contract.
            _ => return,
        };
        assert_eq!(sw.pixels.len(), frame.pixels.len());
        let pixels = (sw.pixels.len() / 4).max(1);
        let mut sum = 0u64;
        let mut over32 = 0usize;
        for (a, b) in sw.pixels.chunks_exact(4).zip(frame.pixels.chunks_exact(4)) {
            let d = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
            sum += d as u64;
            if d > 32 {
                over32 += 1;
            }
        }
        let mae = sum as f64 / sw.pixels.len() as f64;
        let over32_pct = over32 as f64 * 100.0 / pixels as f64;
        eprintln!(
            "software<->gpu parity: pixels={pixels} mae={mae:.3} over32={over32} ({over32_pct:.2}%)"
        );
        assert!(
            mae <= 1.0,
            "software/gpu MAE {mae:.3} LSB exceeds 1.0 LSB"
        );
        assert!(
            over32_pct <= 1.0,
            "{over32_pct:.2}% of pixels differ by >32 LSB (expected only glyph AA edges)"
        );

        // Flat regions must agree closely: the root background and the centre of
        // the placeholder fault box (quads are not AA-ambiguous there).
        let at = |img: &[u8], x: u32, y: u32| -> [u8; 4] {
            let i = ((y * sw.width + x) * 4) as usize;
            [img[i], img[i + 1], img[i + 2], img[i + 3]]
        };
        let center = at(&sw.pixels, 50, 420);
        let center_gpu = at(&frame.pixels, 50, 420);
        for c in 0..4 {
            assert!(
                center[c].abs_diff(center_gpu[c]) <= 4,
                "placeholder box centre differs: sw={center:?} gpu={center_gpu:?}"
            );
        }
        let bg_px = at(&sw.pixels, 200, 600);
        let bg_gpu = at(&frame.pixels, 200, 620);
        for c in 0..4 {
            assert!(
                bg_px[c].abs_diff(bg_gpu[c]) <= 2,
                "background differs: sw={bg_px:?} gpu={bg_gpu:?}"
            );
        }
    }

    #[test]
    fn job_roundtrips_json() {
        let job = RenderJob {
            app: Some(app_scene()),
            mode: CaptureMode::Filmstrip,
            config: EmulatorConfig::default(),
            out: None,
            audit_json: None,
            scale_limit: Some(1.0),
            patches: Vec::new(),
            scrolls: Vec::new(),
            fail_on_error: false,
            backend: Some("auto".to_string()),
            strict: true,
            tiles: Vec::new(),
        };
        let json = job.to_json();
        let back = RenderJob::from_json(&json).unwrap();
        assert_eq!(back.mode, CaptureMode::Filmstrip);
        assert_eq!(back.backend.as_deref(), Some("auto"));
        assert!(back.strict);
        assert!(back.app.is_some());
    }

    #[test]
    fn text_ink_presence_passes_for_visible_text() {
        let scene = Scene::new(
            "visible-text",
            ThemeMode::Light,
            Node::new(
                "root",
                NodeKind::Container {
                    axis: Axis::Column,
                    align: Align::Stretch,
                    gap: 8.0,
                    fold_width: None,
                    scrollable: false,
                    interactive: false,
                    style: None,
                    children: vec![Node::new(
                        "label",
                        NodeKind::Text {
                            content: "Hello world".into(),
                            size: 16.0,
                            color: Some(0x111827ff),
                            mono: false,
                            wrap: false,
                            weight: 400,
                            family: None,
                        },
                    )],
                },
            ),
        );
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "macos".into(),
            device: Some("macbook-air-13".into()),
            ..Default::default()
        })
        .unwrap();
        let shot = render_frame_actions(&host, scene, &[], &[], CaptureMode::Clean, Some(1.0))
            .unwrap();
        assert!(
            shot.diagnostics
                .iter()
                .all(|d| d["code"] != "E_UI_TEXT_NO_INK"),
            "unexpected E_UI_TEXT_NO_INK: {:?}",
            shot.diagnostics
        );
    }

    #[test]
    fn text_ink_presence_flags_invisible_same_color_text() {
        let scene = Scene::new(
            "invisible-text",
            ThemeMode::Light,
            Node::new(
                "root",
                NodeKind::Container {
                    axis: Axis::Column,
                    align: Align::Stretch,
                    gap: 8.0,
                    fold_width: None,
                    scrollable: false,
                    interactive: false,
                    style: Some(sofuu_ui::ir::BoxStyle {
                        bg: Some(0xffffffff),
                        ..Default::default()
                    }),
                    children: vec![Node::new(
                        "ghost",
                        NodeKind::Text {
                            content: "Disappeared subtitle".into(),
                            size: 16.0,
                            color: Some(0xffffffff),
                            mono: false,
                            wrap: true,
                            weight: 400,
                            family: None,
                        },
                    )],
                },
            ),
        );
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "macos".into(),
            device: Some("macbook-air-13".into()),
            ..Default::default()
        })
        .unwrap();
        let shot = render_frame_actions(&host, scene, &[], &[], CaptureMode::Clean, Some(1.0))
            .unwrap();
        assert!(
            shot.diagnostics
                .iter()
                .any(|d| d["code"] == "E_UI_TEXT_NO_INK" && d["node_id"] == "ghost"),
            "expected E_UI_TEXT_NO_INK for ghost text, got {:?}",
            shot.diagnostics
        );
    }

    #[test]
    fn text_ink_presence_skips_scrolled_offscreen_text() {
        let mut children = Vec::new();
        for i in 0..40 {
            let mut n = Node::new(
                format!("row_{i}"),
                NodeKind::Text {
                    content: format!("Line {i}"),
                    size: 16.0,
                    color: Some(0xffffffff),
                    mono: false,
                    wrap: false,
                    weight: 400,
                    family: None,
                },
            );
            n.height = sofuu_ui::SizeSpec::Px(40.0);
            children.push(n);
        }
        let scene = Scene::new(
            "scroll-clip",
            ThemeMode::Light,
            Node::new(
                "root",
                NodeKind::Container {
                    axis: Axis::Column,
                    align: Align::Stretch,
                    gap: 0.0,
                    fold_width: None,
                    scrollable: true,
                    interactive: false,
                    style: Some(sofuu_ui::ir::BoxStyle {
                        bg: Some(0xffffffff),
                        ..Default::default()
                    }),
                    children,
                },
            ),
        );
        let host = EmulatorHost::new(EmulatorConfig {
            platform: "ios".into(),
            device: Some("iphone-se".into()),
            ..Default::default()
        })
        .unwrap();
        let shot = render_frame_actions(&host, scene, &[], &[], CaptureMode::Clean, Some(1.0))
            .unwrap();
        assert!(
            shot.diagnostics.iter().all(|d| d["node_id"] != "row_39"),
            "offscreen scrolled text must not emit E_UI_TEXT_NO_INK: {:?}",
            shot.diagnostics
        );
    }

    fn tempdir() -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "sofuu-emu-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        base
    }
}
