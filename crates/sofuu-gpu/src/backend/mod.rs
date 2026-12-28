//! Platform window/GPU backend abstraction for [`crate::run_window`].
//!
//! The shared 2-thread scheduler in [`crate::loop_core`] is completely independent of the
//! window system and graphics API. Each backend implements [`NativeWindowBackend`] once and
//! inherits the same adaptive 120 Hz / blocking-idle pacing, patch pumping and input routing.

use sofuu_ui::{DrawList, FrameUniforms, GlyphAtlas, InputEvent};

pub use crate::contract::{
    backend_tier, gpu_codes, gpu_warning, BackendError, BackendTier, FrameOutcome, GpuDiagnostic,
};
use crate::WindowConfig;

#[cfg(target_os = "macos")]
pub mod macos_metal;

#[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
pub mod linux;

#[cfg(target_os = "windows")]
pub mod windows;

#[cfg(target_os = "android")]
pub mod android;

pub mod gles;

/// Validate a [`DrawList`] before GPU upload: every command range must lie
/// inside its target array and every vertex float must be finite.
///
/// Returns a typed `ui-contract-v1` diagnostic (`E_GPU_FATAL`) for the first
/// violation, or `None` when the list is safe to upload.
pub fn validate_draw_list(dl: &DrawList) -> Option<GpuDiagnostic> {
    fn finite(values: &[f32]) -> bool {
        values.iter().all(|v| v.is_finite())
    }
    let fatal = |detail: String| {
        Some(
            BackendError::Fatal(detail)
                .to_diagnostic()
                .with_retryable(false),
        )
    };
    for (idx, cmd) in dl.cmds.iter().enumerate() {
        let kind = cmd.kind as usize;
        let len = match kind {
            0 => dl.quads.len(),
            1 => dl.ribbons.len(),
            2 => dl.strokes.len(),
            3 => dl.glyphs.len(),
            // kind 4 indexes the derived icon instance list, one per sprite.
            4 => dl.sprites.len(),
            5 => dl.effects.len(),
            6 => dl.particles.len(),
            7 => dl.backdrops.len(),
            _ => {
                return fatal(format!(
                    "DrawCmd[{idx}] has unknown kind {} (valid: 0..=7)",
                    cmd.kind
                ));
            }
        };
        if cmd.count == 0 {
            continue;
        }
        let start = cmd.start as usize;
        let end = start.saturating_add(cmd.count as usize);
        if end > len || start >= len {
            return fatal(format!(
                "DrawCmd[{idx}] kind {} range {start}..{end} is out of bounds (len {len})",
                cmd.kind
            ));
        }
    }
    for (i, q) in dl.quads.iter().enumerate() {
        if !finite(&q.rect) || !finite(&q.radii) || !finite(&q.params) {
            return fatal(format!("QuadInstance[{i}] contains a non-finite value"));
        }
    }
    for (i, r) in dl.ribbons.iter().enumerate() {
        if ![
            r.x0,
            r.y0_top,
            r.y0_bot,
            r.x1,
            r.y1_top,
            r.y1_bot,
        ]
        .iter()
        .all(|v| v.is_finite())
        {
            return fatal(format!("RibbonInstance[{i}] contains a non-finite value"));
        }
    }
    for (i, st) in dl.strokes.iter().enumerate() {
        if !finite(&st.p0)
            || !finite(&st.p1)
            || ![
                st.width,
                st.feather,
                st.dash_len,
                st.gap_len,
            ]
            .iter()
            .all(|v| v.is_finite())
        {
            return fatal(format!("StrokeInstance[{i}] contains a non-finite value"));
        }
    }
    for (i, g) in dl.glyphs.iter().enumerate() {
        if !finite(&g.pos)
            || !finite(&g.size)
            || !finite(&g.uv)
            || !g.px_range.is_finite()
        {
            return fatal(format!("GlyphInstance[{i}] contains a non-finite value"));
        }
    }
    for (i, s) in dl.sprites.iter().enumerate() {
        if !finite(&s.rect) || !finite(&s.uv) || !finite(&s.radii) {
            return fatal(format!("SpriteInstance[{i}] contains a non-finite value"));
        }
    }
    for (i, e) in dl.effects.iter().enumerate() {
        if !finite(&e.rect) || !finite(&e.radii) || !finite(&e.params0) || !finite(&e.params1) {
            return fatal(format!("EffectQuadInstance[{i}] contains a non-finite value"));
        }
    }
    for (i, p) in dl.particles.iter().enumerate() {
        if !finite(&p.pos) || !finite(&p.size) || !p.angle_rad.is_finite() {
            return fatal(format!("ParticleInstance[{i}] contains a non-finite value"));
        }
    }
    for (i, b) in dl.backdrops.iter().enumerate() {
        if !finite(&b.rect) || !finite(&b.radii) || !finite(&b.params) {
            return fatal(format!("BackdropRegion[{i}] contains a non-finite value"));
        }
    }
    None
}

/// True when `s` can be drawn with `uploaded_image_pages` RGBA8 pages
/// (`tex_id == 0` SDF icon or `1 <= tex_id <= uploaded_image_pages`).
#[inline]
pub(crate) fn sprite_is_supported(s: &sofuu_ui::SpriteInstance, uploaded_image_pages: u32) -> bool {
    use sofuu_ui::draw::{SPRITE_FLAG_PREMULTIPLIED, SPRITE_FLAG_SDF};
    let is_sdf_icon = s.tex_id == sofuu_ui::images::ICON_TEX_ID
        && s.flags & SPRITE_FLAG_SDF != 0
        && s.flags & SPRITE_FLAG_PREMULTIPLIED == 0;
    let is_uploaded_image = s.tex_id >= sofuu_ui::images::FIRST_IMAGE_TEX_ID
        && s.tex_id - sofuu_ui::images::FIRST_IMAGE_TEX_ID < uploaded_image_pages;
    is_sdf_icon || is_uploaded_image
}

/// Count sprites that are not backed by the SDF icon atlas or an uploaded image page.
pub(crate) fn count_unsupported_sprites_for_pages(
    dl: &sofuu_ui::DrawList,
    uploaded_image_pages: u32,
) -> usize {
    dl.sprites
        .iter()
        .filter(|s| !sprite_is_supported(s, uploaded_image_pages))
        .count()
}

/// `W_GPU_UNSUPPORTED_PRIMITIVE` diagnostic for sprites that are neither SDF
/// icons nor backed by an uploaded `RGBA8` image-atlas page (`tex_id = 1..=N`).
pub(crate) fn unsupported_sprite_diagnostic_for_pages(
    dl: &sofuu_ui::DrawList,
    uploaded_image_pages: u32,
) -> Option<GpuDiagnostic> {
    let mut skipped = 0usize;
    let mut first: Option<[f32; 4]> = None;
    for s in &dl.sprites {
        if !sprite_is_supported(s, uploaded_image_pages) {
            skipped += 1;
            if first.is_none() {
                first = Some(s.rect);
            }
        }
    }
    if skipped == 0 {
        return None;
    }
    let mut diag = BackendError::UnsupportedPrimitive {
        kind: "sprite",
        detail: format!(
            "{skipped} sprite(s) reference an un-uploaded image page (uploaded pages: {uploaded_image_pages})"
        ),
    }
    .to_diagnostic();
    if let Some(rect) = first {
        diag = diag.with_rect(rect);
    }
    if let Some(clip) = dl.clips.first() {
        diag = diag.with_viewport([clip.w, clip.h]);
    }
    Some(diag)
}

/// `W_GPU_UNSUPPORTED_PRIMITIVE` diagnostic when no image atlas pages are uploaded.
pub(crate) fn unsupported_sprite_diagnostic(dl: &sofuu_ui::DrawList) -> Option<GpuDiagnostic> {
    unsupported_sprite_diagnostic_for_pages(dl, 0)
}

/// Convert SDF icon sprites into glyph instances 1:1 so draw-command sprite
/// ranges keep their indices, and return a `W_GPU_UNSUPPORTED_PRIMITIVE`
/// diagnostic for every non-icon sprite that must be skipped until the image
/// atlas pass exists.
pub(crate) fn sdf_icon_instances_with_diagnostics(
    dl: &sofuu_ui::DrawList,
) -> (Vec<sofuu_ui::GlyphInstance>, Vec<GpuDiagnostic>) {
    let diagnostics: Vec<GpuDiagnostic> = unsupported_sprite_diagnostic(dl).into_iter().collect();
    use sofuu_ui::draw::{SPRITE_FLAG_PREMULTIPLIED, SPRITE_FLAG_SDF};
    let icons = dl
        .sprites
        .iter()
        .map(|s| {
            let is_sdf_icon = s.tex_id == sofuu_ui::images::ICON_TEX_ID
                && s.flags & SPRITE_FLAG_SDF != 0
                && s.flags & SPRITE_FLAG_PREMULTIPLIED == 0;
            sofuu_ui::GlyphInstance {
                pos: [s.rect[0], s.rect[1]],
                size: if is_sdf_icon {
                    [s.rect[2], s.rect[3]]
                } else {
                    [0.0, 0.0]
                },
                uv: s.uv,
                color: s.tint,
                px_range: sofuu_ui::icons::ICON_PX_RANGE,
                clip_id: s.clip_id,
                flags: 0,
            }
        })
        .collect();
    (icons, diagnostics)
}

/// Convenience wrapper that logs the unsupported-sprite diagnostics and
/// returns only the glyph instances.
pub(crate) fn sdf_icon_instances(dl: &sofuu_ui::DrawList) -> Vec<sofuu_ui::GlyphInstance> {
    let (icons, diagnostics) = sdf_icon_instances_with_diagnostics(dl);
    for d in &diagnostics {
        eprintln!("sofuu-gpu: [{}] {}", d.code, d.detail);
    }
    icons
}

/// Log one `ui-contract-v1` diagnostic to stderr with its code.
pub fn log_diagnostic(d: &GpuDiagnostic) {
    eprintln!("sofuu-gpu: [{}] {}", d.code, d.detail);
}

/// For every non-icon sprite, emit a `W_GPU_UNSUPPORTED_PRIMITIVE`
/// diagnostic. In dev/emu mode also append a magenta outlined placeholder
/// quad at the sprite's rect so unsupported primitives stay visible instead
/// of silently disappearing; production skips only the sprite and keeps the
/// diagnostic.
pub fn append_unsupported_sprite_placeholders_for_pages(
    dl: &mut sofuu_ui::DrawList,
    uploaded_image_pages: u32,
    dev_mode: bool,
) -> Vec<GpuDiagnostic> {
    use sofuu_ui::draw::{rgba8, QuadInstance};
    let unsupported: Vec<[f32; 4]> = dl
        .sprites
        .iter()
        .filter(|s| !sprite_is_supported(s, uploaded_image_pages))
        .map(|s| s.rect)
        .collect();
    if unsupported.is_empty() {
        return Vec::new();
    }
    if dev_mode {
        let fill = rgba8(255, 0, 255, 48);
        let border = rgba8(255, 0, 255, 255);
        for rect in &unsupported {
            dl.push_quad(QuadInstance {
                rect: *rect,
                radii: [2.0; 4],
                color_top: fill,
                color_bottom: fill,
                border_color: border,
                shadow_color: 0,
                params: [1.5, 0.0, 0.0, 1.0],
                clip_id: 0,
                _pad: [0; 3],
            });
        }
    }
    unsupported_sprite_diagnostic_for_pages(dl, uploaded_image_pages)
        .into_iter()
        .collect()
}

pub fn append_unsupported_sprite_placeholders(
    dl: &mut sofuu_ui::DrawList,
    dev_mode: bool,
) -> Vec<GpuDiagnostic> {
    append_unsupported_sprite_placeholders_for_pages(dl, 0, dev_mode)
}

/// How many independent static backdrop blur results the GPU backends keep.
/// Stacked modals/sheets each snapshot the scene at a different painter
/// position, so one slot per backdrop in flight avoids re-blurring every frame.
pub(crate) const MAX_CACHED_BACKDROPS: usize = 4;

/// Stable FNV-1a hash of everything that can change the framebuffer state at a
/// backdrop marker.
///
/// Shared by the GL/GLES and Vulkan blur caches so a scene that hits the cache
/// on one backend also hits it on another. `cmd_idx`, the blur scale and every
/// preceding draw (plus their instance bytes) are folded in; effects and
/// particles pull in the frame clock because their output is time-dependent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backdrop_cache_key(
    uniforms: &FrameUniforms,
    dl: &DrawList,
    icon_instances: &[sofuu_ui::SpriteInstance],
    cmd_idx: usize,
    fb_w: u32,
    fb_h: u32,
    atlas_revision: u64,
    blur_scale: f32,
    origin: [i32; 2],
) -> u64 {
    unsafe fn as_bytes<T>(v: &[T]) -> &[u8] {
        std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v))
    }
    fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(1_099_511_628_211);
        }
        h
    }
    let mut h = 14_695_981_039_346_656_037u64;
    h = fnv(h, &fb_w.to_ne_bytes());
    h = fnv(h, &fb_h.to_ne_bytes());
    h = fnv(h, &origin[0].to_ne_bytes());
    h = fnv(h, &origin[1].to_ne_bytes());
    h = fnv(h, &atlas_revision.to_ne_bytes());
    h = fnv(h, &blur_scale.to_bits().to_ne_bytes());
    for f in uniforms
        .viewport_size
        .iter()
        .chain(uniforms.atlas_size.iter())
        .chain(std::iter::once(&uniforms.scale_factor))
    {
        h = fnv(h, &f.to_bits().to_ne_bytes());
    }
    h = fnv(h, &(dl.clips.len() as u32).to_ne_bytes());
    h = fnv(h, unsafe { as_bytes(&dl.clips) });

    let mut uses_time = false;
    for pc in &dl.cmds[..cmd_idx.min(dl.cmds.len())] {
        if pc.count == 0 {
            continue;
        }
        h = fnv(h, unsafe { as_bytes(std::slice::from_ref(pc)) });
        let start = pc.start as usize;
        let count = pc.count as usize;
        let end = start.saturating_add(count);
        let slice_bytes: &[u8] = match pc.kind {
            0 => unsafe { as_bytes(dl.quads.get(start..end).unwrap_or(&[])) },
            1 => unsafe { as_bytes(dl.ribbons.get(start..end).unwrap_or(&[])) },
            2 => unsafe { as_bytes(dl.strokes.get(start..end).unwrap_or(&[])) },
            3 => unsafe { as_bytes(dl.glyphs.get(start..end).unwrap_or(&[])) },
            4 => unsafe { as_bytes(icon_instances.get(start..end).unwrap_or(&[])) },
            5 => {
                uses_time = true;
                unsafe { as_bytes(dl.effects.get(start..end).unwrap_or(&[])) }
            }
            6 => {
                uses_time = true;
                unsafe { as_bytes(dl.particles.get(start..end).unwrap_or(&[])) }
            }
            7 => unsafe { as_bytes(dl.backdrops.get(start..end).unwrap_or(&[])) },
            _ => &[],
        };
        h = fnv(h, slice_bytes);
    }
    if uses_time {
        h = fnv(h, &uniforms.time_sec.to_bits().to_ne_bytes());
    }
    h
}

/// Rectangle in logical points, `(x, y, w, h)`. Window geometry stays in
/// points so it can be compared with the resolved device preset directly;
/// captures multiply by the backing scale.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindowRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl WindowRect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    /// Whether `self` is fully inside `outer` with a small point tolerance.
    pub fn inside(&self, outer: &Self) -> bool {
        const TOL: f32 = 0.5;
        self.x + TOL >= outer.x
            && self.y + TOL >= outer.y
            && self.x + self.w <= outer.x + outer.w + TOL
            && self.y + self.h <= outer.y + outer.h + TOL
    }
}

/// Engine-owned one-window geometry (E6/R3).
///
/// `window` is the content rect in host-screen points, `screen`/`strip` are
/// subview frames in content coordinates, `visible` is the host work area in
/// screen points, and `device` is the configured device size (an independent
/// expectation for the screen subview). Backends that only have a plain
/// app window return `strip` as zero-sized.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindowGeometry {
    pub window: WindowRect,
    pub screen: WindowRect,
    pub strip: WindowRect,
    pub visible: WindowRect,
    pub device: WindowRect,
    pub collapsed: bool,
}

impl WindowGeometry {
    pub fn inside_visible(&self) -> bool {
        self.window.inside(&self.visible)
    }

    /// The window's top edge is inside the work area. A device taller than the
    /// display can still be top-aligned so the app bar and menu bar never
    /// overlap; only its bottom edge runs past the dock.
    pub fn top_visible(&self) -> bool {
        const TOL: f32 = 0.5;
        self.window.y + self.window.h <= self.visible.y + self.visible.h + TOL
    }

    /// The window is fully inside the work area horizontally.
    pub fn horizontally_visible(&self) -> bool {
        const TOL: f32 = 0.5;
        self.window.x + TOL >= self.visible.x
            && self.window.x + self.window.w <= self.visible.x + self.visible.w + TOL
    }

    /// `screen + gap + strip` fits inside the content rect on the strip
    /// axis. This is containment, not exact equality: a window larger
    /// than the layout (e.g. a compositor-forced fullscreen surface on
    /// Linux, whose size the app does not control) still fits as long as
    /// the screen and strip are fully inside it. A window *smaller* than
    /// screen + gap + strip fails, which is the `steals screen width`
    /// regression the journey guards against.
    pub fn strip_fits(&self, gap: f32) -> bool {
        const TOL: f32 = 1.0;
        if self.strip.w <= 0.0 || self.strip.h <= 0.0 {
            return true;
        }
        // Side strip: it starts to the right of the screen and shares height.
        if self.strip.x >= self.screen.x + self.screen.w - TOL {
            return self.window.w + TOL >= self.screen.w + gap + self.strip.w
                && self.window.h + TOL >= self.screen.h.max(self.strip.h)
                && self.strip.x + self.strip.w
                    <= self.screen.x + self.screen.w + gap + self.strip.w + TOL;
        }
        // Top strip: it sits above the screen and shares width.
        self.window.h + TOL >= self.screen.h + gap + self.strip.h
            && self.window.w + TOL >= self.screen.w.max(self.strip.w)
    }

    pub fn to_json(&self, gap: f32) -> serde_json::Value {
        let rect = |r: &WindowRect| serde_json::json!({ "x": r.x, "y": r.y, "w": r.w, "h": r.h });
        serde_json::json!({
            "window": rect(&self.window),
            "screen": rect(&self.screen),
            "strip": rect(&self.strip),
            "visible": rect(&self.visible),
            "device": rect(&self.device),
            "collapsed": self.collapsed,
            "inside_visible": self.inside_visible(),
            "top_visible": self.top_visible(),
            "horizontally_visible": self.horizontally_visible(),
            "strip_fits": self.strip_fits(gap),
            "gap": gap,
        })
    }
}

// The Vulkan module is pure Rust (libvulkan is resolved at runtime), so it builds on any
// host. Linux/Windows/Android select it as a window backend; macOS uses it for the
// headless MoltenVK offscreen path (R6) while windows stay on Metal.
#[cfg(any(
    target_os = "macos",
    target_os = "linux",
    target_os = "windows",
    target_os = "android",
    target_os = "freebsd",
    target_os = "openbsd",
    test
))]
pub mod vulkan;

/// Attached emulator control strip (E6).
///
/// The strip is host chrome, but it lives inside the same OS window as the
/// simulated screen. The screen region keeps the exact device size; the window
/// grows by the strip region plus a gap. Nothing from the strip enters the app
/// `Scene`/`DrawList`, so headless captures cannot contain it. Backends that
/// cannot embed a native strip report `supported() == false` and the caller
/// keeps the hotkey-only path.
pub trait StripHost {
    /// Whether this backend can attach a native strip.
    fn supported(&self) -> bool {
        false
    }

    /// Collapse/expand the strip (`⌘.` / `Ctrl+.`).
    fn set_collapsed(&mut self, _collapsed: bool) {}

    /// Push compact design-session state (the `state_json.design` object) to
    /// the native design panel. GPU strip hosts ignore it: the panel is painted
    /// from `sofuu-gpu::strip` and `UiEngine::design_panel_list`.
    fn set_design_json(&mut self, _json: &str) {}

    /// Strip surface rect in window coordinates (logical points, top-left
    /// origin). `None` when the strip is native chrome (macOS) or detached.
    fn surface_rect(&self) -> Option<[f32; 4]> {
        None
    }
}

/// One logical region painted into the window surface during a single present.
///
/// `origin` is the region's top-left corner in logical window points.
/// `uniforms.viewport_size` is the region's own logical size, so shader layout
/// is identical to a standalone window of that size.
pub struct RenderLayer<'a> {
    pub origin: [f32; 2],
    pub uniforms: FrameUniforms,
    pub dl: &'a DrawList,
}

/// Window + swapchain plus input-event pumping contract implemented by every OS/GPU backend.
pub trait NativeWindowBackend {
    /// Current logical size and DPI scale factor `(w_px, h_px, scale)`.
    fn metrics(&self) -> (f32, f32, f32);

    /// Block Thread 0 efficiently inside the OS event loop until input arrives OR
    /// `timeout_sec` elapses (or indefinitely when `wait_forever == true`).
    ///
    /// Must return early immediately when [`wake_main_loop`] is invoked from Thread 1+.
    /// Returns `false` once the native window has closed.
    fn poll_or_wait(
        &mut self,
        wait_forever: bool,
        timeout_sec: f64,
        out_events: &mut Vec<InputEvent>,
    ) -> bool;

    /// Upload the frame's [`DrawList`] slices and present the swapchain frame.
    ///
    /// Backends report a typed [`FrameOutcome`] or [`BackendError`]; the
    /// scheduler in `loop_core` handles every outcome (retry, degrade, keep
    /// the last-known-good frame, or exit with a typed error).
    fn render(
        &mut self,
        uniforms: &FrameUniforms,
        dl: &DrawList,
    ) -> Result<FrameOutcome, BackendError>;

    /// Re-upload the CPU glyph atlas after runtime fallback packing changed it.
    ///
    /// [`GlyphAtlas::atlas_revision`] is monotonic, so the loop only calls this
    /// when the pixels (and possibly the texture height) actually changed. The
    /// default is a no-op for backends that own no glyph texture.
    fn update_atlas(&mut self, _atlas: &GlyphAtlas) -> Result<(), BackendError> {
        Ok(())
    }

    /// Re-upload the paged RGBA8 colour-emoji atlas after new pages were packed.
    /// The default is a no-op for backends without an emoji texture.
    fn update_emoji(&mut self, _atlas: &GlyphAtlas) -> Result<(), BackendError> {
        Ok(())
    }

    /// Reserved top safe-area inset (macOS frameless traffic lights); `0.0` elsewhere.
    fn top_inset(&self) -> f32 {
        0.0
    }

    /// Engine-owned window/strip geometry (R3). `None` for headless or
    /// backends that cannot report it.
    fn window_geometry(&self) -> Option<WindowGeometry> {
        None
    }

    /// Whether the window currently owns keyboard focus. Ambient effects pause when it does
    /// not so a backgrounded app does not keep waking the GPU.
    fn focused(&self) -> bool {
        true
    }

    /// OS accessibility preference (`reduce motion`). Ambient effects freeze into a static
    /// refined style while one-shot transitions still settle.
    fn reduce_motion(&self) -> bool {
        false
    }

    /// Synchronize the native title bar / chrome with the active [`sofuu_ui::ThemeMode`].
    fn set_theme_dark(&mut self, _dark: bool) {}

    /// Whether this backend can embed the native emulator strip.
    fn strip_supported(&self) -> bool {
        false
    }

    /// Collapse/expand the embedded strip (`collapse`/`expand` host actions).
    fn set_strip_collapsed(&mut self, _collapsed: bool) {}

    /// Push compact design-session state to the embedded design panel.
    fn set_strip_design(&mut self, _json: &str) {}

    /// Grow/shrink the GPU strip window when the design panel appears or
    /// disappears. The app viewport itself never changes size.
    fn set_strip_design_panel(&mut self, _visible: bool) {}

    /// D5: logical size of the GPU design panel surface, or `None` when the
    /// panel is hidden or the backend has no strip.
    fn strip_panel_size(&self) -> Option<[f32; 2]> {
        None
    }

    /// Upload the `RGBA8` image/SVG atlas pages (`tex_id = 1..=N`).
    fn update_images(
        &mut self,
        _atlas: &sofuu_ui::images::ImageAtlas,
    ) -> Result<(), BackendError> {
        Ok(())
    }

    /// Number of `RGBA8` image-atlas pages currently resident on the GPU.
    fn image_page_count(&self) -> u32 {
        0
    }

    /// D5: present the panel `DrawList` into the strip surface. The list is
    /// separate from the app list, so audits and captures never include it.
    fn render_strip_panel(&mut self, _uniforms: &FrameUniforms, _dl: &DrawList) {}

    /// Publish the current semantic tree to the platform screen reader.
    ///
    /// Called after a compiled/layout frame. Backends without a native
    /// accessibility bridge keep the default no-op.
    fn a11y_update(&mut self, _root: &sofuu_ui::a11y::A11yNode) {}

    /// Logical app-space points requested by the platform accessibility layer
    /// (`Invoke`/`SetFocus`). The loop turns each one into a pointer press +
    /// release so focus and activation keep flowing through normal hit-testing.
    fn take_a11y_actions(&mut self) -> Vec<[f32; 2]> {
        Vec::new()
    }

    /// Logical size of the GPU strip surface (app viewport + strip), or `None`
    /// when the backend presents only the app viewport. Used with
    /// [`Self::render_layers`] by GPU strip hosts (Windows/Linux).
    fn surface_size(&self) -> Option<[f32; 2]> {
        None
    }

    /// Paint several logical regions into one window present.
    ///
    /// The default implementation supports single-layer backends (macOS,
    /// Android) and simply renders the first layer into the app viewport.
    /// GL/GLES/Vulkan hosts override it with viewport + scissor passes so the
    /// app pixels stay byte-identical to a screen-only window.
    fn render_layers(
        &mut self,
        _surface: [f32; 2],
        layers: &[RenderLayer<'_>],
    ) -> Result<(), BackendError> {
        if let Some(first) = layers.first() {
            self.render(&first.uniforms, first.dl).map(|_| ())
        } else {
            Ok(())
        }
    }

    /// Bring this window to the front and activate the app (library pick/raise).
    fn activate_window(&mut self) {}

    /// Human-readable backend name (`"metal"`, `"gles"`, `"gl"`, `"vulkan"`).
    fn backend_name(&self) -> &'static str;

    /// True after a swapchain/surface loss that the renderer must recover from.
    fn context_lost(&self) -> bool {
        false
    }

    /// Rebuild swapchain/surface resources after [`Self::context_lost`].
    fn recover_context(&mut self) {}

    /// Drop cached static backdrop blur results (VRAM pressure). Called by the
    /// scheduler before retrying a `ResourceExhausted` frame.
    fn purge_blur_cache(&mut self) {}
}

#[cfg(test)]
mod geometry_tests {
    use super::*;

    fn sample() -> WindowGeometry {
        WindowGeometry {
            window: WindowRect::new(100.0, 100.0, 589.43, 914.29),
            screen: WindowRect::new(0.0, 0.0, 411.43, 914.29),
            strip: WindowRect::new(413.43, 0.0, 176.0, 914.29),
            visible: WindowRect::new(0.0, 0.0, 1512.0, 1200.0),
            device: WindowRect::new(0.0, 0.0, 411.43, 914.29),
            collapsed: false,
        }
    }

    #[test]
    fn side_strip_fits_screen_plus_gap() {
        assert!(sample().strip_fits(2.0));
        assert!(sample().inside_visible());
    }

    #[test]
    fn geometry_detects_a_strip_that_steals_screen_width() {
        let mut g = sample();
        g.window.w = 411.43 + 176.0;
        assert!(!g.strip_fits(2.0));
    }

    #[test]
    fn oversized_fullscreen_window_still_fits() {
        // A compositor-forced fullscreen window (1080p output, device
        // screen + strip laid out at their exact sizes inside it) fits
        // by containment even though the window is far larger than
        // screen + gap + strip — the Pi 5 labwc fullscreen case.
        let mut g = sample();
        g.window.w = 1920.0;
        g.window.h = 1080.0;
        assert!(g.strip_fits(2.0));
    }

    #[test]
    fn collapsed_tab_keeps_the_screen_exact() {
        let mut g = sample();
        g.collapsed = true;
        g.window.w = 411.43 + 2.0 + 28.0;
        g.window.h = 914.29;
        g.strip = WindowRect::new(413.43, 0.0, 28.0, 28.0);
        assert!(g.strip_fits(2.0));
    }

    #[test]
    fn geometry_outside_the_work_area_is_reported() {
        let mut g = sample();
        g.window.x = 1000.0;
        assert!(!g.inside_visible());
        assert!(!g.horizontally_visible());
        assert!(g.top_visible());
    }

    #[test]
    fn a_device_taller_than_the_work_area_can_stay_top_aligned() {
        let mut g = sample();
        g.visible = WindowRect::new(0.0, 60.0, 1512.0, 884.0);
        g.window = WindowRect::new(461.0, 29.0, 590.0, 915.0);
        assert!(!g.inside_visible());
        assert!(g.top_visible());
        assert!(g.horizontally_visible());
        // Pushed down to the work-area floor, the top is hidden: that is the
        // placement bug this probe exists to catch.
        g.window.y = 60.0;
        assert!(!g.top_visible());
    }
}

/// Normalize the small platform key-code enum emitted by the Linux/Windows/Android shims into
/// the semantic names understood by `UiEngine` (`Backspace`, `Enter`, `Escape`, arrows, ...).
/// Codes `>= 1000` are raw platform key codes and are surfaced as `keycode:N`.
#[allow(dead_code)] // Used by the Linux/Windows/Android backends, not the macOS build.
pub(crate) fn key_name(code: u32) -> String {
    match code {
        1 => "Backspace".to_string(),
        2 => "Enter".to_string(),
        3 => "Escape".to_string(),
        4 => "ArrowLeft".to_string(),
        5 => "ArrowRight".to_string(),
        6 => "ArrowUp".to_string(),
        7 => "ArrowDown".to_string(),
        8 => "Home".to_string(),
        9 => "End".to_string(),
        10 => "Tab".to_string(),
        11 => "Delete".to_string(),
        n if n >= 1000 => format!("keycode:{}", n - 1000),
        n => format!("keycode:{n}"),
    }
}

/// Wake Thread 0 from its OS-level blocking wait. Safe to call from any thread.
pub fn wake_main_loop() {
    #[cfg(target_os = "macos")]
    {
        macos_metal::wake_main_loop();
    }
    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
    {
        linux::wake_main_loop();
    }
    #[cfg(target_os = "windows")]
    {
        windows::wake_main_loop();
    }
    #[cfg(target_os = "android")]
    {
        android::wake_main_loop();
    }
    #[cfg(target_os = "ios")]
    {
        // The iOS host drives the cadence: `GpuUiMetalView` resumes its own
        // display link from the `sofuu_ui_wake_cb` on the main queue.
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "windows",
        target_os = "android",
        target_os = "freebsd",
        target_os = "openbsd"
    )))]
    {
        // Unsupported target: `create_window` returns a structured error before this is reachable.
    }
}

/// Create the native window and GPU renderer for the current target.
pub fn create_window(
    config: &WindowConfig,
    atlas: &GlyphAtlas,
) -> Result<Box<dyn NativeWindowBackend>, String> {
    #[cfg(target_os = "macos")]
    {
        Ok(Box::new(macos_metal::MacosMetalBackend::new(
            config, atlas,
        )?))
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
    {
        Ok(Box::new(linux::LinuxBackend::new(config, atlas)?))
    }

    #[cfg(target_os = "windows")]
    {
        Ok(Box::new(windows::WindowsBackend::new(config, atlas)?))
    }

    #[cfg(target_os = "android")]
    {
        Ok(Box::new(android::AndroidBackend::new(config, atlas)?))
    }

    #[cfg(target_os = "ios")]
    {
        // iOS renders through the host-owned `MTKView` in GpuUiMetalView.swift
        // (`sofuu_ui_poll_draw_list`), exactly like the macOS in-app surface.
        // There is no `run_window` process model on iOS.
        let _ = (config, atlas);
        Err(
            "E_UI_HOST_DRAWN: iOS renders DrawLists inside GpuUiMetalView; \
             call sofuu_ui_poll_draw_list from the host instead of run_window"
                .to_string(),
        )
    }

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "windows",
        target_os = "android",
        target_os = "freebsd",
        target_os = "openbsd"
    )))]
    {
        let _ = (config, atlas);
        Err(
            "E_UI_NO_DISPLAY: no native window backend is implemented for this target; \
             omit --ui to run headless"
                .to_string(),
        )
    }
}

/// Name of the compile-time backend family (for diagnostics and the `sofuu ui status` surface).
pub const fn compiled_backend_family() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "metal"
    }
    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
    {
        "wayland/x11 + egl"
    }
    #[cfg(target_os = "windows")]
    {
        "win32 + wgl"
    }
    #[cfg(target_os = "android")]
    {
        "android + egl"
    }
    #[cfg(target_os = "ios")]
    {
        "metal (host-drawn)"
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "windows",
        target_os = "android",
        target_os = "freebsd",
        target_os = "openbsd"
    )))]
    {
        "unsupported"
    }
}

#[cfg(test)]
mod degradation_tests {
    use super::*;
    use sofuu_ui::draw::{rgba8, SpriteInstance, SPRITE_FLAG_SDF};

    fn sprite(tex_id: u32, flags: u32) -> SpriteInstance {
        SpriteInstance::new([10.0, 20.0, 30.0, 40.0], [0.0, 0.0, 1.0, 1.0])
            .with_tex(tex_id)
            .with_flags(flags)
    }

    #[test]
    fn non_icon_sprite_emits_diagnostic_and_dev_placeholder() {
        let mut dl = DrawList::new();
        dl.reset([100.0, 100.0]);
        dl.push_sprite(sprite(1, 0)); // bound image texture, not the icon atlas
        let quads_before = dl.quads.len();
        let diags = append_unsupported_sprite_placeholders(&mut dl, true);
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0].code, "W_GPU_UNSUPPORTED_PRIMITIVE");
        assert_eq!(diags[0].stage, sofuu_ui::diagnostic::DiagnosticStage::Gpu);
        assert_eq!(dl.quads.len(), quads_before + 1);
        let q = dl.quads.last().expect("placeholder quad");
        assert_eq!(q.rect, [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(q.border_color, rgba8(255, 0, 255, 255));
        assert_eq!(q.color_top, rgba8(255, 0, 255, 48));
        assert_eq!(q.params[0], 1.5);

        // Production mode: diagnostic only, no placeholder quad.
        let mut dl = DrawList::new();
        dl.reset([100.0, 100.0]);
        dl.push_sprite(sprite(1, 0));
        let quads_before = dl.quads.len();
        let diags = append_unsupported_sprite_placeholders(&mut dl, false);
        assert_eq!(diags.len(), 1);
        assert_eq!(dl.quads.len(), quads_before);
    }

    #[test]
    fn sdf_icon_sprite_has_no_diagnostic_and_no_placeholder() {
        let mut dl = DrawList::new();
        dl.reset([100.0, 100.0]);
        dl.push_sprite(sprite(sofuu_ui::images::ICON_TEX_ID, SPRITE_FLAG_SDF));
        let quads_before = dl.quads.len();
        let diags = append_unsupported_sprite_placeholders(&mut dl, true);
        assert!(diags.is_empty());
        assert_eq!(dl.quads.len(), quads_before);
    }

    #[test]
    fn validate_draw_list_rejects_bad_ranges_and_non_finite_vertices() {
        use sofuu_ui::draw::{DrawCmd, GlyphInstance, QuadInstance};
        let mut dl = DrawList::new();
        dl.reset([100.0, 100.0]);
        dl.push_quad(QuadInstance::default());
        assert!(validate_draw_list(&dl).is_none());

        // Out-of-bounds command range.
        let mut bad = dl.clone();
        bad.cmds.push(DrawCmd {
            kind: 0,
            start: 5,
            count: 1,
            _pad: 0,
        });
        let d = validate_draw_list(&bad).expect("out-of-bounds diagnostic");
        assert_eq!(d.code, "E_GPU_FATAL");
        assert_eq!(d.stage, sofuu_ui::diagnostic::DiagnosticStage::Gpu);
        assert!(d.detail.contains("out of bounds"), "{}", d.detail);

        // Unknown draw kind.
        let mut bad = dl.clone();
        bad.cmds.push(DrawCmd {
            kind: 99,
            start: 0,
            count: 1,
            _pad: 0,
        });
        let d = validate_draw_list(&bad).expect("unknown kind diagnostic");
        assert!(d.detail.contains("unknown kind"), "{}", d.detail);

        // Non-finite quad vertex.
        let mut bad = dl.clone();
        bad.quads[0].rect[2] = f32::NAN;
        let d = validate_draw_list(&bad).expect("non-finite quad diagnostic");
        assert!(d.detail.contains("QuadInstance[0]"), "{}", d.detail);

        // Non-finite glyph.
        let mut bad = DrawList::new();
        bad.reset([100.0, 100.0]);
        bad.glyphs.push(GlyphInstance {
            pos: [f32::INFINITY, 0.0],
            size: [1.0, 1.0],
            uv: [0.0; 4],
            color: 0,
            px_range: 1.0,
            clip_id: 0,
            flags: 0,
        });
        bad.cmds.push(DrawCmd {
            kind: 3,
            start: 0,
            count: 1,
            _pad: 0,
        });
        let d = validate_draw_list(&bad).expect("non-finite glyph diagnostic");
        assert!(d.detail.contains("GlyphInstance[0]"), "{}", d.detail);
    }
}
