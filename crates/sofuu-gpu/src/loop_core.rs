//! Shared 2-thread UI driver: scene compilation, spring/scroll pacing and 0%-idle waits.
//!
//! Thread 0 owns the native window + GPU backend through [`NativeWindowBackend`]. Thread 1+
//! pushes [`ScenePatch`] values and receives semantic [`UIEvent`]s through [`crate::UiHandle`].
//! Once every spring has converged and no patch is pending, Thread 0 blocks in the OS event
//! loop (Wayland/X11 `poll`, Win32 `MsgWaitForMultipleObjectsEx`, AppKit `nextEventMatchingMask`)
//! so a settled UI consumes 0% CPU/GPU. A patch from any thread wakes it immediately.

use std::collections::VecDeque;
use std::fs;
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use sofuu_ui::{
    DrawList, FrameUniforms, InputEvent, Scene, ScenePatch, StrokeInstance, ThemeMode, UIEvent,
    UiEngine,
};

use crate::backend;
use crate::backend::{NativeWindowBackend, WindowGeometry};
use crate::{CaptureMode, CaptureRequest, HostCommand, UiHandle, WindowConfig};

/// Gap between the exact screen subview and the embedded strip (macOS E6).
const STRIP_GAP: f32 = 2.0;

/// Whether a drawable of logical size `w × h` is visible enough to present.
///
/// Minimized windows report a zero-sized drawable on every platform. The loop
/// keeps polling in that state (so a restore resize wakes it) but skips the GPU
/// present: a 0×0 frame is wasted work and some swapchains reject it.
fn should_present(w: f32, h: f32) -> bool {
    w >= 1.0 && h >= 1.0
}

/// Clamp a resize event to a drawable viewport and report visibility.
///
/// Layout/spring math stays finite at 1×1 while minimized, and the returned
/// flag lets the loop skip presentation without losing the resize event.
fn resize_viewport(w: f32, h: f32) -> ([f32; 2], bool) {
    ([w.max(1.0), h.max(1.0)], should_present(w, h))
}

fn window_reply(geometry: Option<WindowGeometry>) -> String {
    match geometry {
        Some(g) => serde_json::json!({ "window": g.to_json(STRIP_GAP) }).to_string(),
        None => serde_json::json!({ "window": null }).to_string(),
    }
}

/// Attach the live window geometry to a state reply. Headless state has no
/// `window` key, which keeps headless journeys independent of host chrome.
fn state_with_window(
    state: serde_json::Value,
    backend: &dyn NativeWindowBackend,
) -> serde_json::Value {
    let Some(geometry) = backend.window_geometry() else {
        return state;
    };
    let mut state = state;
    if let Some(obj) = state.as_object_mut() {
        obj.insert("window".to_string(), geometry.to_json(STRIP_GAP));
    }
    state
}

/// Step-frame control (E7). `PAUSED` freezes the engine clock; `PENDING_STEPS`
/// advances exactly `1/60 s` per request so springs can be inspected mid-flight.
static PAUSED: AtomicBool = AtomicBool::new(false);
static PENDING_STEPS: AtomicU32 = AtomicU32::new(0);
/// Live layout-bounds overlay (E6 strip "Bounds"). Off for captures.
static BOUNDS: AtomicBool = AtomicBool::new(false);

/// Freeze/unfreeze the engine clock. Pausing wakes Thread 0 so the UI repaints
/// once and then blocks instead of spinning at 120 Hz.
pub fn set_paused(paused: bool) {
    PAUSED.store(paused, Ordering::Release);
    backend::wake_main_loop();
}

pub fn is_paused() -> bool {
    PAUSED.load(Ordering::Acquire)
}

/// Advance a paused engine by exactly one 60 Hz frame.
pub fn step_frame() {
    PENDING_STEPS.fetch_add(1, Ordering::AcqRel);
    backend::wake_main_loop();
}

/// Toggle the live layout-bounds overlay.
pub fn set_bounds(on: bool) {
    BOUNDS.store(on, Ordering::Release);
    backend::wake_main_loop();
}

pub fn is_bounds() -> bool {
    BOUNDS.load(Ordering::Acquire)
}

/// Load the adjacent design document (when present) into a fresh engine.
/// Emulator-only: plain app windows pass `config.design = None` and stay
/// byte-identical to the app-only pipeline.
fn install_design(engine: &mut UiEngine, config: &WindowConfig) {
    use sofuu_ui::design::{DesignDoc, DesignSession};
    let Some(cfg) = config.design.clone() else {
        return;
    };
    let device = if !cfg.device_id.is_empty() {
        cfg.device_id.clone()
    } else {
        config
            .emulator
            .as_ref()
            .map(|e| e.device.clone())
            .unwrap_or_else(|| "default".to_string())
    };
    let app = cfg.app.clone();
    let path = cfg.doc_path.clone().or_else(|| {
        if app.is_empty() {
            None
        } else {
            Some(sofuu_ui::design::doc::default_doc_path(&app))
        }
    });
    let mut session = if !cfg.no_doc {
        match path.as_deref() {
            Some(p) if p.is_file() => match DesignDoc::load(p) {
                Ok(mut loaded) => {
                    if loaded.doc.app.is_empty() {
                        loaded.doc.app = app.clone();
                    }
                    DesignSession::loaded(
                        loaded.doc,
                        loaded.path.clone(),
                        device.clone(),
                        loaded.writable,
                    )
                }
                Err(error) => {
                    eprintln!("sofuu design: {error}");
                    empty_design_session(&cfg, path.clone(), &device)
                }
            },
            _ if cfg.enabled || cfg.doc_path.is_some() => {
                empty_design_session(&cfg, path.clone(), &device)
            }
            _ => return,
        }
    } else if cfg.enabled {
        empty_design_session(&cfg, path.clone(), &device)
    } else {
        return;
    };
    session.enabled = cfg.enabled;
    session.set_autosave(cfg.autosave);
    apply_design_launch_grid(&mut session, &cfg);
    engine.set_design_session(session);
}

fn empty_design_session(
    cfg: &sofuu_ui::design::DesignConfig,
    path: Option<std::path::PathBuf>,
    device: &str,
) -> sofuu_ui::design::DesignSession {
    let mut session = sofuu_ui::design::DesignSession::empty(device);
    if !cfg.app.is_empty() {
        session.doc.app = cfg.app.clone();
    }
    if let Some(path) = path {
        session.set_doc_path(path);
    }
    session.enabled = cfg.enabled;
    session
}

fn apply_design_launch_grid(
    session: &mut sofuu_ui::design::DesignSession,
    cfg: &sofuu_ui::design::DesignConfig,
) {
    if let Some(step) = cfg.grid_step {
        session.set_grid(Some(step), Some(64.0f32.max(step)), None, None);
    }
    if cfg.no_snap {
        session.set_grid(None, None, Some(false), None);
    }
}

/// Start a fresh in-memory design document for the native strip's Design
/// button. Uses the same device/doc path as a `--design` launch.
fn ensure_design_session(engine: &mut UiEngine, config: &WindowConfig) {
    if engine.design_state_json().is_some() {
        return;
    }
    let cfg = config.design.clone();
    let device = cfg
        .as_ref()
        .map(|c| c.device_id.clone())
        .filter(|id| !id.is_empty())
        .or_else(|| config.emulator.as_ref().map(|e| e.device.clone()))
        .unwrap_or_else(|| "default".to_string());
    let mut session = sofuu_ui::design::DesignSession::empty(device);
    let app = cfg.as_ref().map(|c| c.app.clone()).unwrap_or_default();
    let path = cfg
        .as_ref()
        .and_then(|c| c.doc_path.clone())
        .or_else(|| (!app.is_empty()).then(|| sofuu_ui::design::doc::default_doc_path(&app)));
    if let Some(path) = path {
        session.set_doc_path(path);
    }
    session.enabled = true;
    session.set_autosave(cfg.as_ref().map(|c| c.autosave).unwrap_or(false));
    engine.set_design_session(session);
}

/// Apply one `design:*` or GPU-panel action from the native strip. Returns
/// true when consumed by the design surface.
fn apply_design_strip_action(engine: &mut UiEngine, config: &WindowConfig, action: &str) -> bool {
    if let Some(rest) = action.strip_prefix("panel:click:") {
        let mut parts = rest.split(':');
        if let (Some(x), Some(y)) = (parts.next(), parts.next()) {
            if let (Ok(x), Ok(y)) = (x.parse::<f32>(), y.parse::<f32>()) {
                if engine.design_panel_click(x, y, 0).is_err() {
                    engine.mark_dirty();
                }
            }
        }
        return true;
    }
    if !action.starts_with("design:") {
        return false;
    }
    // The library child process is owned by the emulator shell, not the GPU
    // loop, so this action is forwarded to the worker (windowed). Headless
    // runs consume it because there is no second window.
    if action == "design:library" {
        /* A library pick turns Design mode on; create the document session
         * first so the pick route has somewhere to land. */
        if engine.design_state_json().is_none() {
            ensure_design_session(engine, config);
        }
        return false;
    }
    if engine.design_state_json().is_none() {
        if action == "design:toggle" || action == "design:mode:design" {
            ensure_design_session(engine, config);
        } else {
            return true;
        }
    }
    if engine.design_route(action).is_err() {
        engine.mark_dirty();
    }
    true
}

/// Push design state to the native strip only when it changed.
fn sync_strip_design(
    backend: &mut dyn backend::NativeWindowBackend,
    engine: &UiEngine,
    last: &mut Option<String>,
) {
    if !backend.strip_supported() {
        return;
    }
    let Some(state) = engine.design_state_json() else {
        return;
    };
    let Ok(json) = serde_json::to_string(&state) else {
        return;
    };
    if last.as_deref() != Some(json.as_str()) {
        backend.set_strip_design(&json);
        *last = Some(json);
    }
}

/// Route one pointer hit inside the GPU strip (Linux/Windows E6).
///
/// Design verbs stay inside the engine; app verbs are forwarded to the worker
/// through the same `EmuAction` event the macOS AppKit strip emits. Window
/// chrome verbs (`collapse`/`expand`) are applied here and never reach the app.
fn route_strip_hit(
    engine: &mut UiEngine,
    config: &WindowConfig,
    backend: &mut dyn backend::NativeWindowBackend,
    events: &mpsc::Sender<UIEvent>,
    state: &mut crate::strip::StripState,
    collapsed: &mut bool,
    hit: crate::strip::StripHit,
) {
    match hit {
        crate::strip::StripHit::Panel { x, y } => {
            if engine.design_panel_click(x, y, 0).is_err() {
                engine.mark_dirty();
            }
        }
        crate::strip::StripHit::Action(action) => {
            if apply_design_strip_action(engine, config, &action) {
                return;
            }
            match action.as_str() {
                "collapse" | "strip:collapse" => {
                    backend.set_strip_collapsed(true);
                    *collapsed = true;
                    return;
                }
                "expand" | "strip:expand" => {
                    backend.set_strip_collapsed(false);
                    *collapsed = false;
                    return;
                }
                "keyboard:toggle" => state.keyboard = !state.keyboard,
                _ => {}
            }
            let _ = events.send(UIEvent::EmuAction { action });
        }
    }
}

/// Pointer position of an app-level input event, if it carries one.
fn pointer_position(event: &InputEvent) -> Option<(f32, f32)> {
    match event {
        InputEvent::PointerMove {
            x,
            y,
            pointer_id: 0,
        }
        | InputEvent::PointerDown { x, y, .. }
        | InputEvent::PointerUp { x, y, .. }
        | InputEvent::Scroll { x, y, .. } => Some((*x, *y)),
        _ => None,
    }
}

/// Upload the glyph atlas, retrying a retryable failure once. Returns whether
/// the upload succeeded; a final failure is logged as a `ui-contract-v1`
/// diagnostic and the previous GPU texture stays valid (last-known-good).
fn upload_glyph_atlas(
    backend: &mut dyn backend::NativeWindowBackend,
    atlas: &sofuu_ui::GlyphAtlas,
) -> bool {
    for attempt in 0..2 {
        match backend.update_atlas(atlas) {
            Ok(()) => return true,
            Err(err) if attempt == 0 && err.retryable() => continue,
            Err(err) => {
                backend::log_diagnostic(&err.to_diagnostic());
                return false;
            }
        }
    }
    false
}

/// Emoji-atlas counterpart of [`upload_glyph_atlas`].
fn upload_emoji_atlas(
    backend: &mut dyn backend::NativeWindowBackend,
    atlas: &sofuu_ui::GlyphAtlas,
) -> bool {
    for attempt in 0..2 {
        match backend.update_emoji(atlas) {
            Ok(()) => return true,
            Err(err) if attempt == 0 && err.retryable() => continue,
            Err(err) => {
                backend::log_diagnostic(&err.to_diagnostic());
                return false;
            }
        }
    }
    false
}

/// Upload the glyph atlas when `force` is true or its revision changed, and
/// advance `uploaded_rev` only when the upload succeeds so a failed upload is
/// retried on the next frame instead of being silently skipped.
fn sync_glyph_atlas(
    backend: &mut dyn backend::NativeWindowBackend,
    atlas: &sofuu_ui::GlyphAtlas,
    uploaded_rev: &mut u64,
    force: bool,
) -> bool {
    let rev = atlas.atlas_revision();
    if !force && rev == *uploaded_rev {
        return false;
    }
    if upload_glyph_atlas(backend, atlas) {
        *uploaded_rev = rev;
        true
    } else {
        false
    }
}

/// Emoji-atlas counterpart of [`sync_glyph_atlas`].
fn sync_emoji_atlas(
    backend: &mut dyn backend::NativeWindowBackend,
    atlas: &sofuu_ui::GlyphAtlas,
    uploaded_rev: &mut u64,
    force: bool,
) -> bool {
    let rev = atlas.emoji_revision();
    if !force && rev == *uploaded_rev {
        return false;
    }
    if upload_emoji_atlas(backend, atlas) {
        *uploaded_rev = rev;
        true
    } else {
        false
    }
}

/// Upload the `RGBA8` image/SVG atlas pages, retrying a retryable failure once.
fn upload_image_atlas(
    backend: &mut dyn backend::NativeWindowBackend,
    atlas: &sofuu_ui::images::ImageAtlas,
) -> bool {
    for attempt in 0..2 {
        match backend.update_images(atlas) {
            Ok(()) => return true,
            Err(err) if attempt == 0 && err.retryable() => continue,
            Err(err) => {
                backend::log_diagnostic(&err.to_diagnostic());
                return false;
            }
        }
    }
    false
}

/// Image-atlas counterpart of [`sync_glyph_atlas`].
fn sync_image_atlas(
    backend: &mut dyn backend::NativeWindowBackend,
    atlas: &sofuu_ui::images::ImageAtlas,
    uploaded_rev: &mut u64,
    force: bool,
) -> bool {
    let rev = atlas.revision();
    if !force && rev == *uploaded_rev {
        return false;
    }
    if upload_image_atlas(backend, atlas) {
        *uploaded_rev = rev;
        true
    } else {
        false
    }
}

/// Present one frame through `backend`, applying the GPU-REL-3 degradation
/// ladder and logging typed `ui-contract-v1` diagnostics.
///
/// - `SwapchainOutOfDate`: rebuild the swapchain and retry up to 2 times.
/// - `DeviceLost`: recreate the context and retry once.
/// - `ResourceExhausted`: retry once.
/// - `UnsupportedPrimitive`: log `W_GPU_UNSUPPORTED_PRIMITIVE` (non-fatal).
/// - `ShaderCompile` / `AtlasUploadFailed` / `Fatal`: log and return the error.
fn present_frame_checked(
    backend: &mut dyn backend::NativeWindowBackend,
    uniforms: &FrameUniforms,
    dl: &DrawList,
) -> Result<(), backend::BackendError> {
    use backend::{BackendError, FrameOutcome};
    let mut retries_used = 0u32;
    loop {
        match backend.render(uniforms, dl) {
            Ok(FrameOutcome::Presented { .. }) | Ok(FrameOutcome::SkippedUnchanged) => {
                return Ok(());
            }
            Ok(FrameOutcome::Recovered { warnings }) => {
                for w in &warnings {
                    backend::log_diagnostic(w);
                }
                return Ok(());
            }
            Err(err) => {
                if err.retryable() && retries_used < err.max_retries() {
                    retries_used += 1;
                    match &err {
                        BackendError::SwapchainOutOfDate | BackendError::DeviceLost(_) => {
                            backend.recover_context();
                        }
                        BackendError::ResourceExhausted(_) => {
                            backend.purge_blur_cache();
                            backend::log_diagnostic(&backend::gpu_warning(
                                backend::gpu_codes::W_GPU_BLUR_CACHE_PURGED,
                                "static blur cache purged after GPU resource exhaustion; retrying frame",
                            ));
                        }
                        _ => {}
                    }
                    continue;
                }
                backend::log_diagnostic(&err.to_diagnostic());
                return Err(err);
            }
        }
    }
}

/// Layered counterpart of [`present_frame_checked`].
fn present_layers_checked(
    backend: &mut dyn backend::NativeWindowBackend,
    surface: [f32; 2],
    layers: &[backend::RenderLayer<'_>],
) -> Result<(), backend::BackendError> {
    use backend::BackendError;
    let mut retries_used = 0u32;
    loop {
        match backend.render_layers(surface, layers) {
            Ok(()) => return Ok(()),
            Err(err) => {
                if err.retryable() && retries_used < err.max_retries() {
                    retries_used += 1;
                    match &err {
                        BackendError::SwapchainOutOfDate | BackendError::DeviceLost(_) => {
                            backend.recover_context();
                        }
                        BackendError::ResourceExhausted(_) => {
                            backend.purge_blur_cache();
                            backend::log_diagnostic(&backend::gpu_warning(
                                backend::gpu_codes::W_GPU_BLUR_CACHE_PURGED,
                                "static blur cache purged after GPU resource exhaustion; retrying frame",
                            ));
                        }
                        _ => {}
                    }
                    continue;
                }
                backend::log_diagnostic(&err.to_diagnostic());
                return Err(err);
            }
        }
    }
}

/// Whether dev/emu placeholder overlays for unsupported primitives are enabled.
/// Emulator/design sessions always show them; plain apps opt in with
/// `SOFUU_UI_DEV_PLACEHOLDERS=1`.
fn dev_placeholders_enabled(config: &WindowConfig) -> bool {
    if config.emulator.is_some() || config.design.is_some() {
        return true;
    }
    matches!(
        std::env::var("SOFUU_UI_DEV_PLACEHOLDERS")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    )
}

/// Append the dev/emu placeholder overlays for unsupported sprites to a freshly
/// compiled draw list and log the typed `W_GPU_UNSUPPORTED_PRIMITIVE` diagnostics.
fn decorate_dev_frame(draw_list: &mut DrawList, uploaded_pages: u32, config: &WindowConfig) {
    let warnings = backend::append_unsupported_sprite_placeholders_for_pages(
        draw_list,
        uploaded_pages,
        dev_placeholders_enabled(config),
    );
    for w in &warnings {
        backend::log_diagnostic(w);
    }
}

/// Compile and present frames until the native window closes.
pub fn run<F>(config: WindowConfig, initial_scene: Scene, on_ready: F) -> Result<(), String>
where
    F: FnOnce(UiHandle),
{
    let mut engine = UiEngine::new(
        initial_scene,
        [config.width.max(1.0), config.height.max(1.0)],
    );
    if let Some(accent) = config.accent {
        engine.set_accent(accent);
    }
    install_design(&mut engine, &config);
    let mut backend = backend::create_window(&config, &engine.atlas)?;

    let (w, h, mut scale) = backend.metrics();
    scale = scale.max(1.0);
    // Metrics are clamped by every backend; a minimized window still reports a
    // zero-size resize event, which flips this back to false below.
    let mut drawable = should_present(w, h);
    // Fallback glyph packing bumps the atlas revision; re-upload exactly once
    // per revision (and unconditionally after a context rebuild).
    let mut atlas_rev = engine.atlas.atlas_revision();
    let mut emoji_rev = engine.atlas.emoji_revision();
    let mut image_rev = 0u64;
    engine.set_render_scale(scale);
    engine.set_top_inset(backend.top_inset());
    engine.set_touch_reticle(config.reticle);
    if let Some(emu) = &config.emulator {
        engine.set_scroll_physics(sofuu_ui::hit_test::ScrollPhysics::for_platform(
            &emu.platform,
        ));
    }
    let _ = engine.handle_input(InputEvent::Resize {
        width: w.max(1.0),
        height: h.max(1.0),
        scale_factor: scale,
    });

    let (patch_tx, patch_rx) = mpsc::channel::<ScenePatch>();
    let (input_tx, input_rx) = mpsc::channel::<InputEvent>();
    let (command_tx, command_rx) = mpsc::channel::<HostCommand>();
    let (ui_ev_tx, ui_ev_rx) = mpsc::channel::<UIEvent>();

    on_ready(UiHandle {
        patch_tx,
        input_tx,
        command_tx,
        event_tx: ui_ev_tx.clone(),
        event_rx: ui_ev_rx,
        wake_fn: backend::wake_main_loop,
    });

    let start = Instant::now();
    let mut last_frame = start;
    let mut raw_events: Vec<InputEvent> = Vec::with_capacity(32);
    let mut scheduled: VecDeque<(f64, InputEvent)> = VecDeque::new();
    let mut pending_wait: Option<(crate::WaitSpec, Option<f64>, Instant, mpsc::Sender<String>)> =
        None;
    let mut draw_list = DrawList::new();
    let mut present_list = DrawList::new();
    let mut strip_dl = DrawList::new();
    let mut strip_collapsed = false;
    let mut strip_pressed = false;
    let mut strip_dirty = false;
    let mut last_strip_design = engine.design_enabled();
    let mut strip_state = crate::strip::StripState::default();
    if let Some(emu) = &config.emulator {
        strip_state.platform = emu.platform.clone();
        strip_state.device = emu.device.clone();
    }
    let mut last_dark: Option<bool> = None;
    let mut last_design: Option<String> = None;
    let mut last_design_poll = Instant::now();
    sync_strip_design(&mut *backend, &engine, &mut last_design);

    loop {
        while let Ok(patch) = patch_rx.try_recv() {
            engine.apply_patch(patch);
        }

        /* E9.1: commands are drained here, with patches and before the tick, so
         * a capture or state read always describes a fully compiled frame. */
        let mut quit = false;
        while let Ok(cmd) = command_rx.try_recv() {
            match cmd {
                HostCommand::Gesture { events, step_ms } => {
                    let base_ms = engine.now_s * 1000.0;
                    let step = step_ms.max(0.0);
                    for (i, event) in events.into_iter().enumerate() {
                        scheduled.push_back((base_ms + i as f64 * step, event));
                    }
                    engine.mark_dirty();
                }
                HostCommand::GetState { reply } => {
                    let settled = !draw_list.needs_next_frame && scheduled.is_empty();
                    let state = state_with_window(engine.state_json(settled), &*backend);
                    let _ = reply.send(state.to_string());
                }
                HostCommand::GetWindow { reply } => {
                    let _ = reply.send(window_reply(backend.window_geometry()));
                }
                HostCommand::Wait {
                    spec,
                    timeout_ms,
                    reply,
                } => {
                    let target = match spec {
                        crate::WaitSpec::Ms(ms) => Some(engine.now_s + ms.max(0.0) / 1000.0),
                        crate::WaitSpec::Settled => None,
                    };
                    let deadline = Instant::now()
                        + std::time::Duration::from_millis(timeout_ms.clamp(1, 120_000));
                    if let Some((_, _, _, old)) =
                        pending_wait.replace((spec, target, deadline, reply))
                    {
                        let settled = !draw_list.needs_next_frame && scheduled.is_empty();
                        let _ = old.send(engine.state_json(settled).to_string());
                    }
                }
                HostCommand::GetAnchor { id, reply } => {
                    let out = match engine.hit_rect(&id) {
                        Some(r) => serde_json::json!({
                            "ok": true,
                            "id": id,
                            "rect": [r.x, r.y, r.w, r.h],
                            "anchor": [r.x + r.w * 0.5, r.y + r.h * 0.5],
                        }),
                        None => serde_json::json!({
                            "ok": false,
                            "id": id,
                            "error": format!("node '{id}' has no compiled hit region"),
                        }),
                    };
                    let _ = reply.send(out.to_string());
                }
                HostCommand::Capture { request, reply } => {
                    let out = match capture_frame(&engine, &draw_list, scale, &request) {
                        Ok(v) => v,
                        Err(e) => serde_json::json!({"ok": false, "error": e}).to_string(),
                    };
                    let _ = reply.send(out);
                }
                HostCommand::Design {
                    action,
                    args,
                    reply,
                } => {
                    let out = match engine.design_command(&action, &args) {
                        Ok(v) => serde_json::to_string(&v).unwrap_or_else(|e| {
                            serde_json::json!({"ok": false, "error": e.to_string()}).to_string()
                        }),
                        Err(e) => serde_json::json!({"ok": false, "error": e}).to_string(),
                    };
                    engine.mark_dirty();
                    let _ = reply.send(out);
                }
                HostCommand::Event(event) => {
                    /* `collapse`/`expand` are window-chrome verbs, so they are
                     * applied by the backend before the worker sees them. The
                     * app's host-action pump intentionally ignores them. */
                    let mut forward = true;
                    if let UIEvent::EmuAction { action } = &event {
                        if action == "keyboard:toggle" {
                            strip_state.keyboard = !strip_state.keyboard;
                            strip_dirty = true;
                        } else if action == "tab:controls" {
                            strip_state.tab = crate::strip::StripTab::Controls;
                            strip_dirty = true;
                            forward = false;
                        } else if action == "tab:diags" {
                            strip_state.tab = crate::strip::StripTab::Diagnostics;
                            strip_dirty = true;
                            forward = false;
                        } else if action == "tab:tree" {
                            strip_state.tab = crate::strip::StripTab::Tree;
                            strip_dirty = true;
                            forward = false;
                        }
                        if apply_design_strip_action(&mut engine, &config, action) {
                            forward = false;
                        }
                        match action.as_str() {
                            "collapse" | "strip:collapse" => {
                                backend.set_strip_collapsed(true);
                                strip_collapsed = true;
                                strip_dirty = true;
                                forward = false;
                            }
                            "expand" | "strip:expand" => {
                                backend.set_strip_collapsed(false);
                                strip_collapsed = false;
                                strip_dirty = true;
                                forward = false;
                            }
                            _ => {}
                        }
                    }
                    if forward {
                        let _ = ui_ev_tx.send(event);
                    }
                }
                HostCommand::Activate => backend.activate_window(),
                HostCommand::Wake => {}
                HostCommand::Shutdown => quit = true,
            }
        }
        if quit {
            break;
        }
        engine.design_autosave();
        if engine.design_enabled() && last_design_poll.elapsed().as_millis() >= 500 {
            last_design_poll = Instant::now();
            if engine.design_poll_external() {
                engine.mark_dirty();
            }
        }
        sync_strip_design(&mut *backend, &engine, &mut last_design);

        /* Paced gestures advance on the engine clock, one event per step. A
         * settled scene never wakes for them early: `needs_next_frame` stays
         * true while the queue is non-empty. */
        let due_ms = engine.now_s * 1000.0;
        while scheduled.front().is_some_and(|(at, _)| *at <= due_ms) {
            if let Some((_, event)) = scheduled.pop_front() {
                raw_events.push(event);
            }
        }

        let mut scale_changed = false;
        // Screen-reader Invoke/SetFocus requests become normal pointer presses
        // so focus and activation keep flowing through engine hit-testing.
        for point in backend.take_a11y_actions() {
            raw_events.push(InputEvent::PointerDown {
                x: point[0],
                y: point[1],
                button: 0,
                modifiers: 0,
                pointer_id: 0,
            });
            raw_events.push(InputEvent::PointerUp {
                x: point[0],
                y: point[1],
                button: 0,
                pointer_id: 0,
            });
        }
        // Synthetic input from Thread 1 (on-screen keyboard, agent gestures)
        // joins the native event stream before it is dispatched.
        while let Ok(ev) = input_rx.try_recv() {
            raw_events.push(ev);
        }
        for mut ev in raw_events.drain(..) {
            // DPI changes (Windows WM_DPICHANGED, Wayland fractional-scale events) arrive as
            // Resize; track the latest scale so FrameUniforms and the render viewport stay sharp.
            if let InputEvent::Resize {
                width,
                height,
                scale_factor,
            } = &mut ev
            {
                let next = (*scale_factor).max(1.0);
                scale_changed |= (next - scale).abs() > 1e-3;
                scale = next;
                // A minimize reports 0×0: keep layout finite but stop presenting.
                let (viewport, visible) = resize_viewport(*width, *height);
                *width = viewport[0];
                *height = viewport[1];
                drawable = visible;
            }
            /* E6 GPU strip (Linux/Windows): the strip band is chrome, not an
             * app pixel. Pointer events outside the exact app viewport are
             * resolved against the strip layout and never reach the engine. */
            if backend.surface_size().is_some() {
                if let Some((x, y)) = pointer_position(&ev) {
                    let vp = engine.viewport();
                    let in_app = x >= 0.0 && y >= 0.0 && x < vp[0] && y < vp[1];
                    if !in_app {
                        if matches!(ev, InputEvent::PointerDown { .. }) {
                            strip_pressed = true;
                            strip_dirty = true;
                            let win_h = backend.surface_size().map(|s| s[1]).unwrap_or(vp[1]);
                            let rect = crate::strip::chrome_rect_for(vp[0], win_h, strip_collapsed);
                            /* Chrome state can change between paints (collapse,
                             * design toggle); hit-test against the live state. */
                            strip_state.collapsed = strip_collapsed;
                            strip_state.design = engine.design_enabled();
                            let layout = crate::strip::layout(rect[2], rect[3], &strip_state);
                            if x >= rect[0] && y >= 0.0 && y <= rect[3] {
                                if let Some(hit) = layout.hit_test(x - rect[0], y - rect[1]) {
                                    route_strip_hit(
                                        &mut engine,
                                        &config,
                                        &mut *backend,
                                        &ui_ev_tx,
                                        &mut strip_state,
                                        &mut strip_collapsed,
                                        hit,
                                    );
                                }
                            }
                            continue;
                        }
                        if matches!(ev, InputEvent::PointerUp { .. }) {
                            if strip_pressed {
                                strip_pressed = false;
                                continue;
                            }
                            // A press that began on the screen still needs its release.
                        } else if matches!(
                            ev,
                            InputEvent::PointerMove { .. } | InputEvent::Scroll { .. }
                        ) {
                            continue;
                        }
                    }
                }
            }
            for ui_ev in engine.handle_input(ev) {
                let _ = ui_ev_tx.send(ui_ev);
            }
        }
        engine.design_autosave();
        // A scale-only change keeps the logical viewport identical, so `handle_input` does not
        // dirty the scene; force a recompile/repaint at the new physical pixel size anyway.
        if scale_changed {
            engine.set_render_scale(scale);
            engine.mark_dirty();
        }
        sync_strip_design(&mut *backend, &engine, &mut last_design);

        // Rebuild a lost surface/context even if the scene is settled; otherwise an idle
        // window would stay frozen until the next user interaction. When recovery keeps
        // failing (Android app backgrounded, GPU reset) wait for a host event with a slow
        // backoff instead of recompiling every frame.
        if backend.context_lost() {
            backend.recover_context();
            if backend.context_lost() {
                if !backend.poll_or_wait(false, 1.0, &mut raw_events) {
                    break;
                }
                continue;
            }
            // A rebuilt context loses GPU-side textures; re-upload even when the
            // atlas revision itself did not change, advancing only on success so
            // a transient failure retries on the next frame.
            sync_glyph_atlas(&mut *backend, &engine.atlas, &mut atlas_rev, true);
            sync_emoji_atlas(&mut *backend, &engine.atlas, &mut emoji_rev, true);
            sync_image_atlas(&mut *backend, &engine.images, &mut image_rev, true);
            engine.mark_dirty();
        }

        // Accessibility / window lifecycle hints drive the ambient-effect contract: freeze
        // continuous shaders when the OS asks for reduced motion or the app is backgrounded.
        engine.set_reduced_motion(backend.reduce_motion());
        engine.set_ambient_paused(!backend.focused());

        let now = Instant::now();
        // The animation step is clamped for spring/scroll stability; the engine
        // clock gets the real elapsed time so a wake scheduled at a caret
        // deadline advances the blink by the full sleep, not by 50 ms.
        let mut elapsed = (now - last_frame).as_secs_f64();
        let mut dt = (elapsed as f32).clamp(1.0 / 240.0, 0.05);
        last_frame = now;
        if PAUSED.load(Ordering::Acquire) {
            let pending = PENDING_STEPS.load(Ordering::Acquire);
            if pending > 0 {
                PENDING_STEPS.fetch_sub(1, Ordering::AcqRel);
                dt = 1.0 / 60.0;
                engine.mark_dirty();
            } else {
                // Frozen clock: no spring/scroll advance, no repaint.
                dt = 0.0;
                elapsed = 0.0;
            }
        }

        engine.set_show_bounds(BOUNDS.load(Ordering::Acquire));
        let status = engine.tick_with_elapsed(dt, elapsed, &mut draw_list);
        let evicted_images = engine.images.take_evicted_count();
        if evicted_images > 0 {
            backend::log_diagnostic(&backend::gpu_warning(
                backend::gpu_codes::W_GPU_TEXTURE_CACHE_EVICTED,
                format!("evicted {evicted_images} LRU image/SVG atlas entry(ies) under VRAM pressure"),
            ));
        }
        // Upload any newly rasterized SVG/image pages before checking unsupported sprites.
        sync_image_atlas(&mut *backend, &engine.images, &mut image_rev, false);
        if status.compiled {
            decorate_dev_frame(&mut draw_list, backend.image_page_count(), &config);
        }
        if status.compiled {
            let tree =
                sofuu_ui::a11y::scene_tree(&engine.scene, &engine.layout, &engine.interaction);
            backend.a11y_update(&tree);
        }

        // Fallback packing can grow (and rescale UVs in) the atlas during compile.
        // Upload it before the draw list that references the new texels is rendered;
        // only advance the stored revision when the upload succeeds.
        sync_glyph_atlas(&mut *backend, &engine.atlas, &mut atlas_rev, false);
        sync_emoji_atlas(&mut *backend, &engine.atlas, &mut emoji_rev, false);

        let dark = matches!(engine.theme.mode, ThemeMode::Dark);
        /* A strip-only change (keyboard toggle, collapse tab) must repaint even
         * when the app scene is settled; it never touches app layout. */
        if (status.compiled || strip_dirty) && drawable {
            if last_dark != Some(dark) {
                backend.set_theme_dark(dark);
                last_dark = Some(dark);
            }
            let vp = engine.viewport();
            let uniforms = FrameUniforms {
                viewport_size: vp,
                atlas_size: [engine.atlas.width as f32, engine.atlas.height as f32],
                scale_factor: scale,
                time_sec: (now - start).as_secs_f32(),
                _pad: [0.0; 2],
            };
            let app_dl: &DrawList = if engine.design_enabled() {
                present_list.reset(vp);
                present_list.append(&draw_list);
                present_list.append(engine.design_overlay_list());
                &present_list
            } else {
                &draw_list
            };

            let design_on = engine.design_enabled();
            if design_on != last_strip_design {
                backend.set_strip_design_panel(design_on);
                last_strip_design = design_on;
            }
            if let Some(surface) = backend.surface_size() {
                /* E6 GPU strip host (Linux/Windows): the app keeps its exact
                 * viewport and the strip is painted as a second GPU layer. */
                strip_state.collapsed = strip_collapsed;
                strip_state.design = engine.design_enabled();
                strip_state.dark = dark;
                strip_state.paused = PAUSED.load(Ordering::Acquire);
                strip_state.bounds = BOUNDS.load(Ordering::Acquire);
                let rect = crate::strip::chrome_rect_for(vp[0], surface[1], strip_collapsed);
                let layout = crate::strip::paint_sized(
                    &engine.atlas,
                    &mut strip_dl,
                    &strip_state,
                    rect[2],
                    rect[3],
                );
                if let Some(size) = layout.panel_size() {
                    engine.set_design_panel_viewport(size);
                    engine.design_panel_refresh();
                    engine.design_panel_tick(dt);
                    if let Some(panel) = engine.design_panel_list() {
                        let origin = layout.panel_origin().unwrap_or([0.0, 0.0]);
                        strip_dl.append_cached(panel, origin[0], origin[1]);
                    }
                }
                let strip_uniforms = FrameUniforms {
                    viewport_size: [rect[2], rect[3]],
                    ..uniforms
                };
                let layers = [
                    backend::RenderLayer {
                        origin: [0.0, 0.0],
                        uniforms,
                        dl: app_dl,
                    },
                    backend::RenderLayer {
                        origin: [rect[0], rect[1]],
                        uniforms: strip_uniforms,
                        dl: &strip_dl,
                    },
                ];
                match present_layers_checked(&mut *backend, surface, &layers) {
                    Ok(()) => {}
                    Err(err) if err.is_fatal() || err.retryable() => {
                        return Err(format!("{}: {}", err.code(), err.detail()));
                    }
                    Err(_) => {}
                }
            } else {
                match present_frame_checked(&mut *backend, &uniforms, app_dl) {
                    Ok(()) => {}
                    Err(err) if err.is_fatal() || err.retryable() => {
                        return Err(format!("{}: {}", err.code(), err.detail()));
                    }
                    Err(_) => {}
                }

                /* D5: the GPU design panel is a second surface. It reuses the app
                 * pipelines but never enters the app draw list, audit or capture. */
                if let Some(size) = backend.strip_panel_size() {
                    engine.set_design_panel_viewport(size);
                    engine.design_panel_refresh();
                    engine.design_panel_tick(dt);
                    if let Some(panel) = engine.design_panel_list() {
                        let panel_uniforms = FrameUniforms {
                            viewport_size: size,
                            scale_factor: scale,
                            ..uniforms
                        };
                        backend.render_strip_panel(&panel_uniforms, panel);
                    }
                }
            }
            strip_dirty = false;

            if backend.context_lost() {
                backend.recover_context();
                if !backend.context_lost() {
                    sync_glyph_atlas(&mut *backend, &engine.atlas, &mut atlas_rev, true);
                    sync_emoji_atlas(&mut *backend, &engine.atlas, &mut emoji_rev, true);
                    sync_image_atlas(&mut *backend, &engine.images, &mut image_rev, true);
                }
                // A surface/context rebuild invalidates GPU-side text/layout uploads.
                engine.mark_dirty();
            }
        }

        /* E9 wait: resolve on a settled frame or after emulator-clock time.
         * The reply is parked here instead of blocking the command channel, so
         * gestures scheduled for later frames still advance. */
        if let Some((spec, target, deadline, _)) = &pending_wait {
            let settled = !draw_list.needs_next_frame && scheduled.is_empty();
            let clock_due = target.is_some_and(|t| engine.now_s >= t);
            let due = match spec {
                crate::WaitSpec::Settled => settled,
                crate::WaitSpec::Ms(_) => clock_due,
            };
            let timed_out = Instant::now() >= *deadline;
            if due || timed_out {
                let Some((spec, _, _, reply)) = pending_wait.take() else {
                    continue;
                };
                let ok = match spec {
                    crate::WaitSpec::Settled => settled,
                    crate::WaitSpec::Ms(_) => clock_due,
                };
                let mut state = state_with_window(engine.state_json(settled), &*backend);
                if let Some(obj) = state.as_object_mut() {
                    obj.insert("timed_out".to_string(), serde_json::json!(!ok));
                }
                let _ = reply.send(state.to_string());
            }
        }

        // 120 Hz while springs/kinetic scroll move; blocking OS wait (0% CPU/GPU) once settled.
        // A paused engine blocks even mid-spring: only `step_frame` wakes it. A timed deadline
        // (caret blink) is a wake too, but it does not need a 120 Hz present loop: sleep until
        // the deadline and render exactly one toggle frame.
        // The draw list is the whole schedule: `needs_next_frame` covers
        // springs, kinetic scroll, effects and timed wakes; `next_wake_s` is
        // the absolute engine-clock deadline for the caret blink. The host
        // never reaches into `UiEngine` state to decide whether to sleep.
        let wake_s = draw_list
            .next_wake_s
            .map(|due| (due - engine.now_s).max(0.0));
        let mut wait_forever = PAUSED.load(Ordering::Acquire) || !draw_list.needs_next_frame;
        let mut timeout = wake_s
            .map(|s| s.clamp(1.0 / 1000.0, 1.0))
            .unwrap_or(1.0 / 120.0);
        /* A paced gesture is a wake source even when the last frame settled:
         * sleep only until the next scheduled event is due. */
        if let Some((at_ms, _)) = scheduled.front() {
            wait_forever = false;
            let remaining = ((*at_ms - engine.now_s * 1000.0) / 1000.0).max(0.0);
            timeout = timeout.min(remaining.max(1.0 / 1000.0));
        }
        if pending_wait.is_some() {
            wait_forever = false;
            timeout = timeout.min(1.0 / 120.0);
        }
        /* Design mode watches the sidecar for external edits; a 2 Hz wake is
         * cheap next to the interactive strip and lets a clean document reload
         * without waiting for the next click. */
        if engine.design_enabled() {
            wait_forever = false;
            timeout = timeout.min(0.5);
        }
        let alive = backend.poll_or_wait(wait_forever, timeout, &mut raw_events);
        if !alive {
            break;
        }
    }

    Ok(())
}

/// Windowless counterpart to [`run`] (E9 headless journeys). Same engine,
/// channels, command handling and offscreen capture, but no `NSWindow`/surface:
/// the loop ticks only while something moves and otherwise blocks on the
/// command channel, so a headless emulator still idles at 0% CPU.
static HEADLESS_WAKE: Mutex<Option<mpsc::Sender<HostCommand>>> = Mutex::new(None);

fn wake_headless() {
    if let Ok(guard) = HEADLESS_WAKE.lock() {
        if let Some(tx) = guard.as_ref() {
            let _ = tx.send(HostCommand::Wake);
        }
    }
}

/// Command handling shared by every wake path in the windowless loop.
struct HeadlessCore<'a> {
    engine: &'a mut UiEngine,
    config: &'a WindowConfig,
    draw_list: &'a mut DrawList,
    scheduled: &'a mut VecDeque<(f64, InputEvent)>,
    pending_wait: &'a mut Option<(crate::WaitSpec, Option<f64>, Instant, mpsc::Sender<String>)>,
    ui_ev_tx: &'a mpsc::Sender<UIEvent>,
    scale: f32,
    quit: bool,
}

impl HeadlessCore<'_> {
    fn settled(&self) -> bool {
        !self.draw_list.needs_next_frame && self.scheduled.is_empty()
    }

    fn handle(&mut self, cmd: HostCommand) {
        match cmd {
            HostCommand::Gesture { events, step_ms } => {
                let base_ms = self.engine.now_s * 1000.0;
                let step = step_ms.max(0.0);
                for (i, event) in events.into_iter().enumerate() {
                    self.scheduled.push_back((base_ms + i as f64 * step, event));
                }
                self.engine.mark_dirty();
            }
            HostCommand::GetState { reply } => {
                let settled = self.settled();
                let _ = reply.send(self.engine.state_json(settled).to_string());
            }
            HostCommand::GetWindow { reply } => {
                let _ = reply.send(window_reply(None));
            }
            HostCommand::Wait {
                spec,
                timeout_ms,
                reply,
            } => {
                let target = match spec {
                    crate::WaitSpec::Ms(ms) => Some(self.engine.now_s + ms.max(0.0) / 1000.0),
                    crate::WaitSpec::Settled => None,
                };
                let deadline = Instant::now() + Duration::from_millis(timeout_ms.clamp(1, 120_000));
                if let Some((_, _, _, old)) =
                    self.pending_wait.replace((spec, target, deadline, reply))
                {
                    let settled = self.settled();
                    let _ = old.send(self.engine.state_json(settled).to_string());
                }
            }
            HostCommand::GetAnchor { id, reply } => {
                let out = match self.engine.hit_rect(&id) {
                    Some(r) => serde_json::json!({
                        "ok": true,
                        "id": id,
                        "rect": [r.x, r.y, r.w, r.h],
                        "anchor": [r.x + r.w * 0.5, r.y + r.h * 0.5],
                    }),
                    None => serde_json::json!({
                        "ok": false,
                        "id": id,
                        "error": format!("node '{id}' has no compiled hit region"),
                    }),
                };
                let _ = reply.send(out.to_string());
            }
            HostCommand::Capture { request, reply } => {
                let out = match capture_frame(self.engine, self.draw_list, self.scale, &request) {
                    Ok(v) => v,
                    Err(e) => serde_json::json!({"ok": false, "error": e}).to_string(),
                };
                let _ = reply.send(out);
            }
            HostCommand::Design {
                action,
                args,
                reply,
            } => {
                let out = match self.engine.design_command(&action, &args) {
                    Ok(v) => serde_json::to_string(&v).unwrap_or_else(|e| {
                        serde_json::json!({"ok": false, "error": e.to_string()}).to_string()
                    }),
                    Err(e) => serde_json::json!({"ok": false, "error": e}).to_string(),
                };
                self.engine.mark_dirty();
                let _ = reply.send(out);
            }
            HostCommand::Event(event) => {
                let mut forward = true;
                if let UIEvent::EmuAction { action } = &event {
                    if action == "design:library"
                        || apply_design_strip_action(self.engine, self.config, action)
                    {
                        forward = false;
                    }
                }
                if forward {
                    let _ = self.ui_ev_tx.send(event);
                }
            }
            HostCommand::Activate => {}
            HostCommand::Wake => {}
            HostCommand::Shutdown => self.quit = true,
        }
    }
}

pub fn run_headless<F>(
    config: WindowConfig,
    initial_scene: Scene,
    on_ready: F,
) -> Result<(), String>
where
    F: FnOnce(UiHandle),
{
    let width = config.width.max(1.0);
    let height = config.height.max(1.0);
    let mut engine = UiEngine::new(initial_scene, [width, height]);
    install_design(&mut engine, &config);
    let scale = config.scale.unwrap_or(1.0).max(1.0);
    if let Some(emu) = &config.emulator {
        engine.set_scroll_physics(sofuu_ui::hit_test::ScrollPhysics::for_platform(
            &emu.platform,
        ));
    }
    let _ = engine.handle_input(InputEvent::Resize {
        width,
        height,
        scale_factor: scale,
    });

    let (patch_tx, patch_rx) = mpsc::channel::<ScenePatch>();
    let (input_tx, input_rx) = mpsc::channel::<InputEvent>();
    let (command_tx, command_rx) = mpsc::channel::<HostCommand>();
    let (ui_ev_tx, ui_ev_rx) = mpsc::channel::<UIEvent>();
    if let Ok(mut guard) = HEADLESS_WAKE.lock() {
        *guard = Some(command_tx.clone());
    }

    on_ready(UiHandle {
        patch_tx,
        input_tx,
        command_tx,
        event_tx: ui_ev_tx.clone(),
        event_rx: ui_ev_rx,
        wake_fn: wake_headless,
    });

    let mut last_frame = Instant::now();
    let mut last_design_poll = Instant::now();
    let mut raw_events: Vec<InputEvent> = Vec::with_capacity(32);
    let mut scheduled: VecDeque<(f64, InputEvent)> = VecDeque::new();
    let mut pending_wait: Option<(crate::WaitSpec, Option<f64>, Instant, mpsc::Sender<String>)> =
        None;
    let mut draw_list = DrawList::new();
    let mut core = HeadlessCore {
        engine: &mut engine,
        config: &config,
        draw_list: &mut draw_list,
        scheduled: &mut scheduled,
        pending_wait: &mut pending_wait,
        ui_ev_tx: &ui_ev_tx,
        scale,
        quit: false,
    };

    while !core.quit {
        let mut work = false;
        while let Ok(patch) = patch_rx.try_recv() {
            core.engine.apply_patch(patch);
            work = true;
        }
        /* Commands observe a compiled frame even when the patch and the
         * command arrived in the same wake. */
        if work {
            let status = core.engine.tick_with_elapsed(0.0, 0.0, core.draw_list);
            if status.compiled {
                decorate_dev_frame(&mut *core.draw_list, 0, core.config);
            }
        }

        while let Ok(cmd) = command_rx.try_recv() {
            core.handle(cmd);
        }
        if core.quit {
            break;
        }

        let due_ms = core.engine.now_s * 1000.0;
        while core.scheduled.front().is_some_and(|(at, _)| *at <= due_ms) {
            if let Some((_, event)) = core.scheduled.pop_front() {
                raw_events.push(event);
            }
        }
        while let Ok(ev) = input_rx.try_recv() {
            raw_events.push(ev);
        }
        for ev in raw_events.drain(..) {
            for ui_ev in core.engine.handle_input(ev) {
                let _ = ui_ev_tx.send(ui_ev);
            }
            work = true;
        }
        if core.engine.design_autosave() {
            work = true;
        }
        if core.engine.design_enabled() && last_design_poll.elapsed().as_millis() >= 500 {
            last_design_poll = Instant::now();
            if core.engine.design_poll_external() {
                work = true;
            }
        }

        let now = Instant::now();
        let elapsed = (now - last_frame).as_secs_f64();
        let dt = (elapsed as f32).clamp(1.0 / 240.0, 0.05);
        last_frame = now;
        let animating = core.draw_list.needs_next_frame
            || !core.scheduled.is_empty()
            || core.pending_wait.is_some()
            || work
            || core.engine.is_dirty_or_animating();
        if animating {
            let status = core.engine.tick_with_elapsed(dt, elapsed, core.draw_list);
            if status.compiled {
                decorate_dev_frame(&mut *core.draw_list, 0, core.config);
            }
        }

        if let Some((spec, target, deadline, _)) = &*core.pending_wait {
            let settled = core.settled();
            let clock_due = target.is_some_and(|t| core.engine.now_s >= t);
            let due = match spec {
                crate::WaitSpec::Settled => settled,
                crate::WaitSpec::Ms(_) => clock_due,
            };
            let timed_out = Instant::now() >= *deadline;
            if due || timed_out {
                let Some((spec, _, _, reply)) = core.pending_wait.take() else {
                    return Ok(());
                };
                let ok = match spec {
                    crate::WaitSpec::Settled => settled,
                    crate::WaitSpec::Ms(_) => clock_due,
                };
                let mut state = core.engine.state_json(settled);
                if let Some(obj) = state.as_object_mut() {
                    obj.insert("timed_out".to_string(), serde_json::json!(!ok));
                }
                let _ = reply.send(state.to_string());
            }
        }

        let active = core.draw_list.needs_next_frame
            || !core.scheduled.is_empty()
            || core.pending_wait.is_some()
            || core.engine.is_dirty_or_animating();
        let design_watch = core.engine.design_enabled();
        let cmd = if active {
            match command_rx.recv_timeout(Duration::from_millis(16)) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else if design_watch {
            /* Design mode polls its sidecar at 2 Hz; a timed wake keeps that
             * going without a busy loop. */
            match command_rx.recv_timeout(Duration::from_millis(500)) {
                Ok(cmd) => Some(cmd),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match command_rx.recv() {
                Ok(cmd) => Some(cmd),
                Err(_) => break,
            }
        };
        if let Some(cmd) = cmd {
            core.handle(cmd);
        }
    }

    if let Ok(mut guard) = HEADLESS_WAKE.lock() {
        *guard = None;
    }
    Ok(())
}

/// `SOFUU_GPU_SOFTWARE_CAPTURE=1` (or `SOFUU_EMU_RENDERER=software|cpu`) routes
/// headless captures through the deterministic CPU rasterizer instead of
/// creating a GPU context. Explicit opt-in keeps production captures from
/// silently changing backend after a transient driver fault.
fn software_capture_requested() -> bool {
    fn wants_software(value: Option<String>) -> bool {
        matches!(
            value.as_deref().map(str::trim),
            Some("1") | Some("true") | Some("yes") | Some("software") | Some("cpu")
        )
    }
    wants_software(std::env::var("SOFUU_GPU_SOFTWARE_CAPTURE").ok())
        || wants_software(std::env::var("SOFUU_EMU_RENDERER").ok())
}

/// Render the current frame through the offscreen backend, write the PNG and
/// audit the same `DrawList` (E9.2). Runs on Thread 0.
fn capture_frame(
    engine: &UiEngine,
    draw_list: &DrawList,
    scale: f32,
    request: &CaptureRequest,
) -> Result<String, String> {
    let viewport = engine.viewport();
    let physical_w = (viewport[0] * scale).round().max(1.0) as u32;
    let physical_h = (viewport[1] * scale).round().max(1.0) as u32;

    let mut report = engine.audit(draw_list, &request.rules);
    let annotated = if request.mode == CaptureMode::Annotated {
        Some(annotate(draw_list, &report, &engine.atlas))
    } else {
        None
    };

    let uniforms = FrameUniforms {
        viewport_size: viewport,
        atlas_size: [engine.atlas.width as f32, engine.atlas.height as f32],
        scale_factor: scale,
        time_sec: engine.now_s as f32,
        _pad: [0.0; 2],
    };
    let composed;
    let frame = if request.overlay {
        let mut merged = annotated.clone().unwrap_or_else(|| draw_list.clone());
        merged.append(engine.design_overlay_list());
        composed = Some(merged);
        match composed.as_ref() {
            Some(c) => c,
            None => draw_list,
        }
    } else {
        annotated.as_ref().unwrap_or(draw_list)
    };
    // A host with no working GPU compiler should still be able to run the
    // behavioural gates (journeys, design panels) on the deterministic CPU
    // reference rasterizer. Opt in: production captures keep failing loudly
    // rather than silently changing backend.
    let (rgba, renderer_name) = if software_capture_requested() {
        let background = sofuu_ui::draw::unpack_rgba8(engine.theme.bg);
        let (img, _) = sofuu_raster::rasterize(frame, &engine.atlas, viewport, scale, background);
        (img.pixels, "software".to_string())
    } else {
        let mut renderer = crate::offscreen::OffscreenRenderer::new(&engine.atlas)?;
        let rgba = renderer
            .render(&uniforms, frame, physical_w, physical_h)
            .map_err(|err| format!("{}: {}", err.code(), err.detail()))?;
        (
            sofuu_raster::image::PixelBuf::from_vec(rgba),
            renderer.backend_name().to_string(),
        )
    };
    write_png(&request.path, physical_w, physical_h, &rgba)?;

    report.capture_png = Some(request.path.clone());
    report.mode = match request.mode {
        CaptureMode::Clean => "clean".to_string(),
        CaptureMode::Annotated => "annotated".to_string(),
    };
    report.platform = request.rules.platform.clone();
    report.viewport_px = viewport;
    report.scale_factor = scale;
    report.theme = match engine.theme.mode {
        ThemeMode::Dark => "dark".to_string(),
        ThemeMode::Light => "light".to_string(),
    };
    report.settled = !draw_list.needs_next_frame;
    report.renderer = renderer_name;
    if let Some(path) = &request.audit_path {
        if let Some(dir) = Path::new(path).parent() {
            fs::create_dir_all(dir).map_err(|e| format!("create {dir:?}: {e}"))?;
        }
        fs::write(
            path,
            serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("write {path}: {e}"))?;
    }

    Ok(serde_json::json!({
        "ok": true,
        "path": request.path,
        "width": physical_w,
        "height": physical_h,
        "renderer": report.renderer,
        "audit": report,
    })
    .to_string())
}

/// Draw audit rects and interactive bounds into a cloned list so annotated
/// captures are rasterized by the same GPU pass as the frame.
fn annotate(
    draw_list: &DrawList,
    report: &sofuu_ui::audit::AuditReport,
    atlas: &sofuu_ui::text::GlyphAtlas,
) -> DrawList {
    use sofuu_ui::audit::Severity;
    use sofuu_ui::draw::rgba8;

    let mut dl = draw_list.clone();
    let blue = rgba8(0x3b, 0x82, 0xf6, 200);
    let red = rgba8(0xef, 0x44, 0x44, 230);
    let amber = rgba8(0xf5, 0x9e, 0x0b, 230);

    for node in report.nodes.iter().filter(|n| n.interactive && n.visible) {
        let [x, y, w, h] = node.rect;
        outline(&mut dl, x, y, w, h, blue, 1.0);
    }
    for issue in &report.issues {
        let color = if issue.severity == Severity::Error {
            red
        } else if issue.severity == Severity::Warning {
            amber
        } else {
            blue
        };
        let [x, y, w, h] = issue.rect;
        outline(&mut dl, x, y, w, h, color, 2.0);
        if !issue.node_id.is_empty() {
            let label = format!("#{} {}", issue.tag, issue.node_id);
            let py = (y - 13.0).max(1.0);
            let lw = atlas.measure(&label, 10.0, false).0;
            dl.push_quad(sofuu_ui::draw::QuadInstance {
                rect: [x, py - 1.0, lw + 6.0, 13.0],
                radii: [3.0; 4],
                color_top: color,
                color_bottom: color,
                border_color: 0,
                shadow_color: 0,
                params: [0.0, 0.0, 0.0, 1.0],
                clip_id: 0,
                _pad: [0; 3],
            });
            atlas.layout_dl(
                &label,
                x + 3.0,
                py + 1.0,
                10.0,
                rgba8(255, 255, 255, 255),
                false,
                None,
                &mut dl,
            );
        }
    }
    dl
}

fn outline(dl: &mut DrawList, x: f32, y: f32, w: f32, h: f32, color: u32, width: f32) {
    let x2 = x + w;
    let y2 = y + h;
    for (p0, p1) in [
        ([x, y], [x2, y]),
        ([x2, y], [x2, y2]),
        ([x2, y2], [x, y2]),
        ([x, y2], [x, y]),
    ] {
        dl.push_stroke(StrokeInstance::solid(p0, p1, width, 0.4, color, 0));
    }
}

fn write_png(path: &str, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    if let Some(dir) = Path::new(path).parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).map_err(|e| format!("create {dir:?}: {e}"))?;
        }
    }
    let file = fs::File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimized_drawables_are_not_presented() {
        assert!(!should_present(0.0, 0.0));
        assert!(!should_present(0.0, 720.0));
        assert!(!should_present(1280.0, 0.0));
        assert!(!should_present(0.5, 0.5));
        assert!(should_present(1.0, 1.0));
        assert!(should_present(1280.0, 720.0));
    }

    #[test]
    fn resize_events_clamp_to_one_pixel_while_hidden() {
        assert_eq!(resize_viewport(0.0, 0.0), ([1.0, 1.0], false));
        assert_eq!(resize_viewport(0.0, 720.0), ([1.0, 720.0], false));
        assert_eq!(resize_viewport(800.0, 600.0), ([800.0, 600.0], true));
    }

    struct MockBackend {
        results: VecDeque<Result<backend::FrameOutcome, backend::BackendError>>,
        recoveries: u32,
        purges: u32,
    }

    impl MockBackend {
        fn new(
            results: impl IntoIterator<Item = Result<backend::FrameOutcome, backend::BackendError>>,
        ) -> Self {
            Self {
                results: results.into_iter().collect(),
                recoveries: 0,
                purges: 0,
            }
        }
    }

    impl NativeWindowBackend for MockBackend {
        fn metrics(&self) -> (f32, f32, f32) {
            (100.0, 100.0, 1.0)
        }

        fn poll_or_wait(
            &mut self,
            _wait_forever: bool,
            _timeout_sec: f64,
            _out_events: &mut Vec<InputEvent>,
        ) -> bool {
            false
        }

        fn render(
            &mut self,
            _uniforms: &FrameUniforms,
            _dl: &DrawList,
        ) -> Result<backend::FrameOutcome, backend::BackendError> {
            self.results
                .pop_front()
                .unwrap_or(Ok(backend::FrameOutcome::SkippedUnchanged))
        }

        fn recover_context(&mut self) {
            self.recoveries += 1;
        }

        fn purge_blur_cache(&mut self) {
            self.purges += 1;
        }

        fn backend_name(&self) -> &'static str {
            "mock"
        }
    }

    fn mock_uniforms() -> FrameUniforms {
        FrameUniforms {
            viewport_size: [100.0, 100.0],
            atlas_size: [1440.0, 4096.0],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        }
    }

    #[test]
    fn present_frame_retries_swapchain_twice_then_succeeds() {
        use backend::{BackendError, FrameOutcome};
        let mut mock = MockBackend::new([
            Err(BackendError::SwapchainOutOfDate),
            Err(BackendError::SwapchainOutOfDate),
            Ok(FrameOutcome::Presented { frame_ms: 1.0 }),
        ]);
        let dl = DrawList::new();
        let res = present_frame_checked(&mut mock, &mock_uniforms(), &dl);
        assert!(res.is_ok(), "3rd attempt must succeed: {res:?}");
        assert_eq!(mock.recoveries, 2, "one recover_context per retry");
    }

    #[test]
    fn present_frame_fails_after_swapchain_retry_budget() {
        use backend::{BackendError, FrameOutcome};
        let mut mock = MockBackend::new([
            Err(BackendError::SwapchainOutOfDate),
            Err(BackendError::SwapchainOutOfDate),
            Err(BackendError::SwapchainOutOfDate),
        ]);
        let dl = DrawList::new();
        let err = present_frame_checked(&mut mock, &mock_uniforms(), &dl)
            .expect_err("retry budget exhausted");
        assert_eq!(err, BackendError::SwapchainOutOfDate);
        assert_eq!(mock.recoveries, 2);
        let _ = FrameOutcome::SkippedUnchanged;
    }

    #[test]
    fn present_frame_recovers_device_lost_once() {
        use backend::{BackendError, FrameOutcome};
        let mut mock = MockBackend::new([
            Err(BackendError::DeviceLost("lost".into())),
            Err(BackendError::DeviceLost("still lost".into())),
        ]);
        let dl = DrawList::new();
        let err = present_frame_checked(&mut mock, &mock_uniforms(), &dl)
            .expect_err("device lost after one retry");
        assert_eq!(err, BackendError::DeviceLost("still lost".into()));
        assert_eq!(mock.recoveries, 1);
        let _ = FrameOutcome::Presented { frame_ms: 0.0 };
    }

    #[test]
    fn present_frame_purges_blur_cache_on_resource_exhausted() {
        use backend::{BackendError, FrameOutcome};
        let mut mock = MockBackend::new([
            Err(BackendError::ResourceExhausted("vram".into())),
            Ok(FrameOutcome::Presented { frame_ms: 1.0 }),
        ]);
        let dl = DrawList::new();
        let res = present_frame_checked(&mut mock, &mock_uniforms(), &dl);
        assert!(res.is_ok());
        assert_eq!(mock.purges, 1);
        assert_eq!(mock.recoveries, 0);
    }

    #[test]
    fn present_frame_handles_outcomes_and_non_retryable_errors() {
        use backend::{BackendError, FrameOutcome};
        let dl = DrawList::new();
        let uniforms = mock_uniforms();

        // SkippedUnchanged and Presented are both Ok.
        let mut mock = MockBackend::new([
            Ok(FrameOutcome::SkippedUnchanged),
            Ok(FrameOutcome::Presented { frame_ms: 0.5 }),
        ]);
        assert!(present_frame_checked(&mut mock, &uniforms, &dl).is_ok());
        assert!(present_frame_checked(&mut mock, &uniforms, &dl).is_ok());

        // Recovered carries warnings and is Ok.
        let mut mock = MockBackend::new([Ok(FrameOutcome::Recovered {
            warnings: vec![crate::contract::gpu_warning(
                crate::contract::gpu_codes::W_GPU_BACKEND_DOWNGRADED,
                "downgraded",
            )],
        })]);
        assert!(present_frame_checked(&mut mock, &uniforms, &dl).is_ok());

        // UnsupportedPrimitive is not retried.
        let mut mock = MockBackend::new([Err(BackendError::UnsupportedPrimitive {
            kind: "sprite",
            detail: "no atlas".into(),
        })]);
        let err = present_frame_checked(&mut mock, &uniforms, &dl).expect_err("non-fatal warning");
        assert_eq!(err.code(), "W_GPU_UNSUPPORTED_PRIMITIVE");
        assert_eq!(mock.recoveries, 0);

        // Fatal is not retried.
        let mut mock = MockBackend::new([Err(BackendError::Fatal("boom".into()))]);
        let err = present_frame_checked(&mut mock, &uniforms, &dl).expect_err("fatal");
        assert!(err.is_fatal());
        assert_eq!(mock.recoveries, 0);
    }

    struct FailingAtlasBackend {
        glyph_results: VecDeque<Result<(), backend::BackendError>>,
        emoji_results: VecDeque<Result<(), backend::BackendError>>,
        glyph_calls: u32,
        emoji_calls: u32,
    }

    impl NativeWindowBackend for FailingAtlasBackend {
        fn metrics(&self) -> (f32, f32, f32) {
            (100.0, 100.0, 1.0)
        }

        fn poll_or_wait(
            &mut self,
            _wait_forever: bool,
            _timeout_sec: f64,
            _out_events: &mut Vec<InputEvent>,
        ) -> bool {
            false
        }

        fn render(
            &mut self,
            _uniforms: &FrameUniforms,
            _dl: &DrawList,
        ) -> Result<backend::FrameOutcome, backend::BackendError> {
            Ok(backend::FrameOutcome::SkippedUnchanged)
        }

        fn update_atlas(&mut self, _atlas: &sofuu_ui::GlyphAtlas) -> Result<(), backend::BackendError> {
            self.glyph_calls += 1;
            self.glyph_results.pop_front().unwrap_or(Ok(()))
        }

        fn update_emoji(&mut self, _atlas: &sofuu_ui::GlyphAtlas) -> Result<(), backend::BackendError> {
            self.emoji_calls += 1;
            self.emoji_results.pop_front().unwrap_or(Ok(()))
        }

        fn backend_name(&self) -> &'static str {
            "failing-atlas-mock"
        }
    }

    #[test]
    fn failed_atlas_upload_keeps_previous_revision_for_retry() {
        use backend::BackendError;
        let atlas = sofuu_ui::GlyphAtlas::builtin();
        let mut uploaded_glyph_rev = atlas.atlas_revision().wrapping_add(1);
        let mut uploaded_emoji_rev = atlas.emoji_revision().wrapping_add(1);
        let mut mock = FailingAtlasBackend {
            glyph_results: VecDeque::from([
                Err(BackendError::AtlasUploadFailed("fail 1".into())),
                Err(BackendError::AtlasUploadFailed("fail 2".into())),
                Ok(()),
            ]),
            emoji_results: VecDeque::from([
                Err(BackendError::AtlasUploadFailed("emoji fail 1".into())),
                Err(BackendError::AtlasUploadFailed("emoji fail 2".into())),
                Ok(()),
            ]),
            glyph_calls: 0,
            emoji_calls: 0,
        };

        // First sync exhausts the 1-retry budget and leaves the old revision intact.
        assert!(!sync_glyph_atlas(&mut mock, &atlas, &mut uploaded_glyph_rev, false));
        assert_eq!(mock.glyph_calls, 2);
        assert_ne!(uploaded_glyph_rev, atlas.atlas_revision());

        assert!(!sync_emoji_atlas(&mut mock, &atlas, &mut uploaded_emoji_rev, false));
        assert_eq!(mock.emoji_calls, 2);
        assert_ne!(uploaded_emoji_rev, atlas.emoji_revision());

        // Subsequent sync retries automatically and advances the revision on success.
        assert!(sync_glyph_atlas(&mut mock, &atlas, &mut uploaded_glyph_rev, false));
        assert_eq!(mock.glyph_calls, 3);
        assert_eq!(uploaded_glyph_rev, atlas.atlas_revision());

        assert!(sync_emoji_atlas(&mut mock, &atlas, &mut uploaded_emoji_rev, false));
        assert_eq!(mock.emoji_calls, 3);
        assert_eq!(uploaded_emoji_rev, atlas.emoji_revision());

        // Once current, non-forced sync is a no-op.
        assert!(!sync_glyph_atlas(&mut mock, &atlas, &mut uploaded_glyph_rev, false));
        assert_eq!(mock.glyph_calls, 3);
    }
}
