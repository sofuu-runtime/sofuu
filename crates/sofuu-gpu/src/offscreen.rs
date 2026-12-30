//! Headless GPU offscreen rendering (E2b).
//!
//! Renders a [`DrawList`] into an offscreen texture and reads it back as
//! RGBA8. No window, layer or drawable is created, so captures are identical
//! whether or not a live emulator window is open.
//!
//! macOS uses Metal (`MTLTexture` + shared-storage readback); Linux/BSD use a
//! surfaceless EGL context (ES 3.0 or desktop GL 3.3 Core) and Windows uses a
//! hidden WGL OpenGL 3.3 Core context, both rendering into the shared
//! `GlesRenderer` FBO helpers. Any other platform returns
//! [`OFFSCREEN_UNSUPPORTED`] and the emulator keeps its software rasterizer,
//! reporting `renderer: "software"` honestly.

use sofuu_ui::{DrawList, FrameUniforms, GlyphAtlas};

use crate::contract::{BackendError, GpuDiagnostic};

/// Stable error prefix for platforms without an offscreen GPU path.
pub const OFFSCREEN_UNSUPPORTED: &str = "E_UI_OFFSCREEN_UNSUPPORTED";

/// A reusable offscreen GPU renderer. Creation is expensive (shader compile);
/// keep one per capture session and render many frames.
#[cfg(any(
    target_os = "linux",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "windows"
))]
mod gl {
    //! Shared EGL/WGL offscreen backend built on [`GlesRenderer`].
    //!
    //! The native shim owns the surfaceless EGL context (Linux/BSD) or the
    //! hidden WGL context (Windows). This module owns the FBO and the
    //! bottom-up → top-down RGBA flip so callers always receive the same
    //! row-major layout as the Metal backend.

    use super::*;
    use crate::backend::gles::{GlesRenderer, GlslFlavor};
    use std::ffi::{c_void, CString};
    use std::os::raw::c_char;

    pub struct Sys {
        pub name: &'static str,
        pub create: unsafe extern "C" fn() -> *mut c_void,
        pub destroy: unsafe extern "C" fn(*mut c_void),
        pub make_current: unsafe extern "C" fn(*mut c_void) -> i32,
        pub is_gles: unsafe extern "C" fn(*mut c_void) -> i32,
        pub get_proc: unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void,
    }

    struct Target {
        width: u32,
        height: u32,
        fbo: u32,
        tex: u32,
    }

    pub struct Renderer {
        sys: Sys,
        ctx: *mut c_void,
        gles: Option<GlesRenderer>,
        target: Option<Target>,
        /// CA4: explicit non-Metal staging arena for GL readback. The raw
        /// bottom-up `glReadPixels` buffer comes from this retained arena
        /// (account `GpuStaging`), is reset per frame, and is decommitted by
        /// `purge(Warn|Critical)`. macOS Metal's zero-copy path is untouched.
        staging: std::sync::Arc<sofuu_alloc::SofuuArena>,
    }

    // The context is created and used through `&mut self`; the C shim's
    // make-current call moves it between threads when the capture mutex
    // hands the renderer to another caller.
    unsafe impl Send for Renderer {}

    impl Renderer {
        pub fn new(sys: Sys, atlas: &GlyphAtlas) -> Result<Self, String> {
            let ctx = unsafe { (sys.create)() };
            if ctx.is_null() {
                return Err(format!(
                    "{OFFSCREEN_UNSUPPORTED}: failed to create the {} context",
                    sys.name
                ));
            }
            if unsafe { (sys.make_current)(ctx) } == 0 {
                unsafe { (sys.destroy)(ctx) };
                return Err(format!(
                    "E_UI_NO_GPU: {} context could not be made current",
                    sys.name
                ));
            }
            let flavor = if unsafe { (sys.is_gles)(ctx) } != 0 {
                GlslFlavor::Es300
            } else {
                GlslFlavor::Desktop330
            };
            let loader = |name: &str| -> *const c_void {
                let Ok(cname) = CString::new(name) else {
                    return std::ptr::null();
                };
                unsafe { (sys.get_proc)(ctx, cname.as_ptr()) }
            };
            let mut gles = match GlesRenderer::new(loader, atlas, flavor) {
                Ok(gles) => gles,
                Err(err) => {
                    unsafe { (sys.destroy)(ctx) };
                    return Err(err);
                }
            };
            if let Err(err) = gles.update_emoji(atlas) {
                unsafe { (sys.destroy)(ctx) };
                return Err(err);
            }
            let staging = sofuu_alloc::SofuuArena::new_shared(
                1024 * 1024,
                sofuu_alloc::ArenaMode::RetainOneChunk,
                sofuu_alloc::account::MemoryAccount::global(sofuu_alloc::AccountId::GpuStaging),
            );
            Ok(Self {
                sys,
                ctx,
                gles: Some(gles),
                target: None,
                staging,
            })
        }

        pub fn backend_name(&self) -> &'static str {
            self.sys.name
        }

        pub fn blur_cache_stats(&self) -> (u64, u64) {
            self.gles
                .as_ref()
                .map(|gles| gles.blur_cache_stats())
                .unwrap_or((0, 0))
        }

        pub fn update_images(
            &mut self,
            atlas: &sofuu_ui::images::ImageAtlas,
        ) -> Result<(), String> {
            self.make_current()?;
            if let Some(gles) = self.gles.as_mut() {
                gles.update_images(atlas)?;
            }
            Ok(())
        }

        pub fn image_page_count(&self) -> u32 {
            self.gles
                .as_ref()
                .map(|gles| gles.image_page_count())
                .unwrap_or(0)
        }

        fn make_current(&self) -> Result<(), String> {
            if unsafe { (self.sys.make_current)(self.ctx) } != 0 {
                Ok(())
            } else {
                Err(format!(
                    "E_UI_NO_GPU: {} context is no longer current",
                    self.sys.name
                ))
            }
        }

        pub fn render(
            &mut self,
            uniforms: &FrameUniforms,
            dl: &DrawList,
            width: u32,
            height: u32,
        ) -> Result<Vec<u8>, String> {
            self.make_current()?;
            let width = width.max(1);
            let height = height.max(1);

            let needs_target = self
                .target
                .as_ref()
                .map(|t| t.width != width || t.height != height)
                .unwrap_or(true);
            if needs_target {
                if let (Some(gles), Some(old)) = (self.gles.as_ref(), self.target.take()) {
                    gles.destroy_offscreen_target(old.fbo, old.tex);
                }
                let (fbo, tex) = self
                    .gles
                    .as_ref()
                    .ok_or_else(|| "E_UI_GL_INIT: renderer was dropped".to_string())?
                    .create_offscreen_target(width, height)?;
                self.target = Some(Target {
                    width,
                    height,
                    fbo,
                    tex,
                });
            }

            let Some(target) = self.target.as_ref() else {
                return Err("E_UI_GL_INIT: offscreen target missing".to_string());
            };
            let gles = self
                .gles
                .as_mut()
                .ok_or_else(|| "E_UI_GL_INIT: renderer was dropped".to_string())?;
            gles.bind_offscreen_target(target.fbo);
            gles.render(uniforms, dl)?;
            let len = width as usize * height as usize * 4;
            // SAFETY: the previous frame's ArenaBuf was dropped before render
            // returned; this method holds `&mut self`.
            unsafe { self.staging.reset_shared() };
            let mut staging_buf = self
                .staging
                .alloc_zeroed(len, 4)
                .map_err(|e| format!("E_MEM_BUDGET: gpu staging {len} B refused: {e}"))?;
            let bottom_up = staging_buf.as_mut_slice();
            gles.read_offscreen(width, height, bottom_up)?;
            gles.bind_offscreen_target(0);

            // GL reads bottom-up; PNG and the Metal backend are top-down.
            let stride = width as usize * 4;
            let mut top_down = vec![0u8; len];
            for y in 0..height as usize {
                let src = (height as usize - 1 - y) * stride;
                let dst = y * stride;
                top_down[dst..dst + stride].copy_from_slice(&bottom_up[src..src + stride]);
            }
            Ok(top_down)
        }
    }

    impl Drop for Renderer {
        fn drop(&mut self) {
            let _ = self.make_current();
            if let (Some(gles), Some(target)) = (self.gles.as_ref(), self.target.take()) {
                gles.destroy_offscreen_target(target.fbo, target.tex);
            }
            // Drop the GL objects while the context is still current, then
            // release the context itself.
            drop(self.gles.take());
            unsafe { (self.sys.destroy)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
    }

    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
    pub fn platform_sys() -> Sys {
        extern "C" {
            fn sofuu_egl_offscreen_create() -> *mut c_void;
            fn sofuu_egl_offscreen_destroy(ctx: *mut c_void);
            fn sofuu_egl_offscreen_make_current(ctx: *mut c_void) -> i32;
            fn sofuu_egl_offscreen_is_gles(ctx: *mut c_void) -> i32;
            fn sofuu_egl_offscreen_proc(ctx: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        Sys {
            name: "egl",
            create: sofuu_egl_offscreen_create,
            destroy: sofuu_egl_offscreen_destroy,
            make_current: sofuu_egl_offscreen_make_current,
            is_gles: sofuu_egl_offscreen_is_gles,
            get_proc: sofuu_egl_offscreen_proc,
        }
    }

    #[cfg(target_os = "windows")]
    pub fn platform_sys() -> Sys {
        extern "C" {
            fn sofuu_wgl_offscreen_create() -> *mut c_void;
            fn sofuu_wgl_offscreen_destroy(ctx: *mut c_void);
            fn sofuu_wgl_offscreen_make_current(ctx: *mut c_void) -> i32;
            fn sofuu_wgl_offscreen_is_gles(ctx: *mut c_void) -> i32;
            fn sofuu_wgl_offscreen_proc(ctx: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        Sys {
            name: "wgl",
            create: sofuu_wgl_offscreen_create,
            destroy: sofuu_wgl_offscreen_destroy,
            make_current: sofuu_wgl_offscreen_make_current,
            is_gles: sofuu_wgl_offscreen_is_gles,
            get_proc: sofuu_wgl_offscreen_proc,
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum Inner {
    #[cfg(target_os = "macos")]
    Metal(macos::Renderer),
    #[cfg(any(
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "windows"
    ))]
    Gl(gl::Renderer),
    #[cfg(any(
        target_os = "macos",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "windows"
    ))]
    Vulkan(crate::backend::vulkan::VulkanRenderer),
    #[cfg(not(any(
        target_os = "macos",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "windows"
    )))]
    Unsupported,
}

pub struct OffscreenRenderer {
    inner: Inner,
    /// `ui-contract-v1` diagnostics from the last render call
    /// (`W_GPU_UNSUPPORTED_PRIMITIVE`, `E_GPU_*`, ...).
    last_diagnostics: Vec<GpuDiagnostic>,
}

impl OffscreenRenderer {
    /// Create a renderer that uploads `atlas` once. The atlas must match the
    /// one used to compile the `DrawList` (the built-in UI atlas by default).
    pub fn new(atlas: &GlyphAtlas) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        {
            Ok(Self {
                inner: Inner::Metal(macos::Renderer::new(atlas)?),
                last_diagnostics: Vec::new(),
            })
        }
        #[cfg(any(
            target_os = "linux",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "windows"
        ))]
        {
            Ok(Self {
                inner: Inner::Gl(gl::Renderer::new(gl::platform_sys(), atlas)?),
                last_diagnostics: Vec::new(),
            })
        }
        #[cfg(not(any(
            target_os = "macos",
            target_os = "linux",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "windows"
        )))]
        {
            let _ = atlas;
            Err(format!(
                "{OFFSCREEN_UNSUPPORTED}: no offscreen GPU backend on this platform"
            ))
        }
    }

    /// Create a renderer for an explicit backend request (R7).
    ///
    /// `auto` keeps the platform default. An explicit name must match a
    /// backend compiled into this build; anything else is a structured
    /// `E_UI_OFFSCREEN_UNSUPPORTED` / `E_GPU_UNSUPPORTED_BACKEND` error
    /// rather than a silent fallback.
    pub fn new_for(atlas: &GlyphAtlas, requested: &str) -> Result<Self, String> {
        match requested {
            "auto" => Self::new(atlas),
            #[cfg(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            "vulkan" => Ok(Self {
                inner: Inner::Vulkan(
                    unsafe { crate::backend::vulkan::VulkanRenderer::new_offscreen(atlas) }?,
                ),
                last_diagnostics: Vec::new(),
            }),
            #[cfg(target_os = "macos")]
            "metal" => Ok(Self {
                inner: Inner::Metal(macos::Renderer::new(atlas)?),
                last_diagnostics: Vec::new(),
            }),
            #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
            "egl" => Ok(Self {
                inner: Inner::Gl(gl::Renderer::new(gl::platform_sys(), atlas)?),
                last_diagnostics: Vec::new(),
            }),
            #[cfg(target_os = "windows")]
            "wgl" => Ok(Self {
                inner: Inner::Gl(gl::Renderer::new(gl::platform_sys(), atlas)?),
                last_diagnostics: Vec::new(),
            }),
            _ => Err(format!(
                "{OFFSCREEN_UNSUPPORTED} ({}): requested renderer '{requested}' is not compiled into this build",
                crate::contract::gpu_codes::E_GPU_UNSUPPORTED_BACKEND
            )),
        }
    }

    /// Backend name reported in capture metadata (`metal`, `egl`, `wgl`, `vulkan`).
    pub fn backend_name(&self) -> &'static str {
        match &self.inner {
            #[cfg(target_os = "macos")]
            Inner::Metal(_) => "metal",
            #[cfg(any(
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Gl(gl) => gl.backend_name(),
            #[cfg(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Vulkan(_) => "vulkan",
            #[cfg(not(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            )))]
            Inner::Unsupported => "software",
        }
    }

    /// Certification tier of the active offscreen backend (`Tier1` on macOS
    /// Metal / GL 3.3 / MoltenVK, `Tier2` on Linux/Win32/Android GL).
    pub fn backend_tier(&self) -> crate::contract::BackendTier {
        crate::contract::backend_tier(self.backend_name())
    }

    /// Cache `(hits, misses)` for static-background backdrop blur reuse.
    pub fn blur_cache_stats(&self) -> (u64, u64) {
        match &self.inner {
            #[cfg(target_os = "macos")]
            Inner::Metal(r) => r.blur_cache_stats(),
            #[cfg(any(
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Gl(r) => r.blur_cache_stats(),
            #[cfg(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Vulkan(r) => r.blur_cache_stats(),
            #[cfg(not(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            )))]
            Inner::Unsupported => (0, 0),
        }
    }

    /// Upload `RGBA8` image/SVG atlas pages (`tex_id = 1..=N`) so Pipeline 9
    /// (`sprite`) renders them natively without `W_GPU_UNSUPPORTED_PRIMITIVE`.
    pub fn update_images(
        &mut self,
        atlas: &sofuu_ui::images::ImageAtlas,
    ) -> Result<(), BackendError> {
        let res: Result<(), String> = match &mut self.inner {
            #[cfg(target_os = "macos")]
            Inner::Metal(r) => r.update_images(atlas),
            #[cfg(any(
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Gl(r) => r.update_images(atlas),
            #[cfg(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Vulkan(r) => r.update_images(atlas),
            #[cfg(not(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            )))]
            Inner::Unsupported => {
                let _ = atlas;
                Err(format!(
                    "{OFFSCREEN_UNSUPPORTED}: no offscreen GPU backend on this platform"
                ))
            }
        };
        res.map_err(|msg| {
            let err = BackendError::AtlasUploadFailed(msg);
            self.last_diagnostics.push(err.to_diagnostic());
            err
        })
    }

    /// Number of uploaded `RGBA8` image-atlas pages resident in this renderer.
    pub fn image_page_count(&self) -> u32 {
        match &self.inner {
            #[cfg(target_os = "macos")]
            Inner::Metal(r) => r.image_page_count(),
            #[cfg(any(
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Gl(r) => r.image_page_count(),
            #[cfg(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Vulkan(r) => r.image_page_count(),
            #[cfg(not(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            )))]
            Inner::Unsupported => 0,
        }
    }

    /// Render `dl` at `width × height` pixels and return tightly packed RGBA8.
    pub fn render(
        &mut self,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, BackendError> {
        self.last_diagnostics.clear();
        if let Some(diag) = crate::backend::validate_draw_list(dl) {
            self.last_diagnostics.push(diag.clone());
            return Err(BackendError::Fatal(diag.detail));
        }
        let uploaded_pages = self.image_page_count();
        if let Some(diag) =
            crate::backend::unsupported_sprite_diagnostic_for_pages(dl, uploaded_pages)
        {
            self.last_diagnostics.push(diag);
        }
        // Offscreen is the emulator / verification path, so sprites referencing
        // an un-uploaded image page get the magenta dev placeholder quad instead
        // of a silent hole (window apps opt in via `SOFUU_UI_DEV_PLACEHOLDERS=1`).
        let placeholder_dl;
        let dl = if crate::backend::count_unsupported_sprites_for_pages(dl, uploaded_pages) > 0 {
            let mut patched = dl.clone();
            crate::backend::append_unsupported_sprite_placeholders_for_pages(
                &mut patched,
                uploaded_pages,
                true,
            );
            placeholder_dl = patched;
            &placeholder_dl
        } else {
            dl
        };
        // iOS and other host-drawn targets have no offscreen arm below.
        let _ = (uniforms, dl, width, height);
        let result = match &mut self.inner {
            #[cfg(target_os = "macos")]
            Inner::Metal(r) => r.render(uniforms, dl, width, height),
            #[cfg(any(
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Gl(r) => r.render(uniforms, dl, width, height),
            #[cfg(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            ))]
            Inner::Vulkan(r) => r.render_offscreen(uniforms, dl, width, height),
            #[cfg(not(any(
                target_os = "macos",
                target_os = "linux",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "windows"
            )))]
            Inner::Unsupported => Err(format!(
                "{OFFSCREEN_UNSUPPORTED}: no offscreen GPU backend on this platform"
            )),
        };
        result.map_err(|msg| {
            let err = BackendError::classify(msg);
            self.last_diagnostics.push(err.to_diagnostic());
            err
        })
    }

    /// `ui-contract-v1` diagnostics from the last [`Self::render`] call.
    pub fn last_diagnostics(&self) -> &[GpuDiagnostic] {
        &self.last_diagnostics
    }

    /// JSON array of the last render's diagnostics (empty array when clean).
    pub fn last_diagnostics_json(&self) -> String {
        serde_json::to_string(&self.last_diagnostics).unwrap_or_else(|_| "[]".to_string())
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::*;
    use std::ffi::c_void;
    use std::os::raw::c_char;

    type Handle = *mut c_void;

    extern "C" {
        fn sofuu_macos_create_offscreen(
            msl_source_utf8: *const c_char,
            msl_lib_bytes: *const u8,
            msl_lib_len: usize,
            atlas_pixels: *const u8,
            atlas_w: u32,
            atlas_h: u32,
            icon_pixels: *const u8,
            icon_w: u32,
            icon_h: u32,
        ) -> Handle;
        fn sofuu_macos_render_offscreen(
            handle: Handle,
            width: u32,
            height: u32,
            uniforms: *const FrameUniforms,
            clips: *const c_void,
            clips_count: u32,
            quads: *const c_void,
            quads_count: u32,
            ribbons: *const c_void,
            ribbons_count: u32,
            strokes: *const c_void,
            strokes_count: u32,
            glyphs: *const c_void,
            glyphs_count: u32,
            icons: *const c_void,
            icons_count: u32,
            effects: *const c_void,
            effects_count: u32,
            particles: *const c_void,
            particles_count: u32,
            backdrops: *const c_void,
            backdrops_count: u32,
            cmds: *const c_void,
            cmds_count: u32,
            out_rgba: *mut u8,
            out_len: usize,
        ) -> i32;
    }

    pub struct Renderer {
        handle: Handle,
    }

    // The renderer is created and used on one thread; the raw handle is only
    // touched through `&mut self`.
    unsafe impl Send for Renderer {}

    impl Renderer {
        pub fn new(atlas: &GlyphAtlas) -> Result<Self, String> {
            let icons = sofuu_ui::icons::IconAtlas::builtin();
            let handle = unsafe {
                sofuu_macos_create_offscreen(
                    crate::backend::macos_metal::MSL_SOURCE.as_ptr() as *const c_char,
                    crate::backend::macos_metal::MSL_LIB.as_ptr(),
                    crate::backend::macos_metal::MSL_LIB.len(),
                    atlas.pixels.as_ptr(),
                    atlas.width,
                    atlas.height,
                    icons.pixels.as_ptr(),
                    icons.width,
                    icons.height,
                )
            };
            if handle.is_null() {
                return Err(
                    "E_UI_NO_GPU: failed to create the Metal offscreen renderer".to_string()
                );
            }
            let layers = atlas.emoji_page_count();
            if layers > 0 && !atlas.emoji_pixels().is_empty() {
                unsafe {
                    crate::backend::macos_metal::update_emoji_raw(
                        handle,
                        atlas.emoji_pixels().as_ptr(),
                        sofuu_ui::text::EMOJI_PAGE_SIZE,
                        sofuu_ui::text::EMOJI_PAGE_SIZE,
                        layers,
                    );
                }
            }
            Ok(Self { handle })
        }

        pub fn render(
            &mut self,
            uniforms: &FrameUniforms,
            dl: &DrawList,
            width: u32,
            height: u32,
        ) -> Result<Vec<u8>, String> {
            let mut out = vec![0u8; width as usize * height as usize * 4];
            let rc = unsafe {
                sofuu_macos_render_offscreen(
                    self.handle,
                    width,
                    height,
                    uniforms,
                    dl.clips.as_ptr().cast(),
                    dl.clips.len() as u32,
                    dl.quads.as_ptr().cast(),
                    dl.quads.len() as u32,
                    dl.ribbons.as_ptr().cast(),
                    dl.ribbons.len() as u32,
                    dl.strokes.as_ptr().cast(),
                    dl.strokes.len() as u32,
                    dl.glyphs.as_ptr().cast(),
                    dl.glyphs.len() as u32,
                    dl.sprites.as_ptr().cast(),
                    dl.sprites.len() as u32,
                    dl.effects.as_ptr().cast(),
                    dl.effects.len() as u32,
                    dl.particles.as_ptr().cast(),
                    dl.particles.len() as u32,
                    dl.backdrops.as_ptr().cast(),
                    dl.backdrops.len() as u32,
                    dl.cmds.as_ptr().cast(),
                    dl.cmds.len() as u32,
                    out.as_mut_ptr(),
                    out.len(),
                )
            };
            if rc != 0 {
                return Err(format!("E_UI_OFFSCREEN_RENDER: Metal returned {rc}"));
            }
            Ok(out)
        }

        pub fn blur_cache_stats(&self) -> (u64, u64) {
            let mut hits = 0u64;
            let mut misses = 0u64;
            unsafe {
                crate::backend::macos_metal::blur_cache_stats_raw(
                    self.handle,
                    &mut hits,
                    &mut misses,
                );
            }
            (hits, misses)
        }

        pub fn update_images(
            &mut self,
            atlas: &sofuu_ui::images::ImageAtlas,
        ) -> Result<(), String> {
            let pages = atlas.pages();
            if pages.is_empty() {
                unsafe {
                    crate::backend::macos_metal::update_images_raw(
                        self.handle,
                        std::ptr::null(),
                        0,
                        0,
                        0,
                    );
                }
                return Ok(());
            }
            let w = pages[0].width;
            let h = pages[0].height;
            let layers = pages.len() as u32;
            let mut flat = Vec::with_capacity(w as usize * h as usize * 4 * pages.len());
            for p in pages {
                if p.width != w || p.height != h {
                    return Err("E_GPU_ATLAS_UPLOAD: mismatched image atlas page dimensions".into());
                }
                flat.extend_from_slice(&p.pixels);
            }
            let rc = unsafe {
                crate::backend::macos_metal::update_images_raw(
                    self.handle,
                    flat.as_ptr(),
                    w,
                    h,
                    layers,
                )
            };
            if rc != 0 {
                Err(format!("E_GPU_ATLAS_UPLOAD: Metal returned {rc}"))
            } else {
                Ok(())
            }
        }

        pub fn image_page_count(&self) -> u32 {
            unsafe { crate::backend::macos_metal::image_page_count_raw(self.handle) }
        }
    }

    impl Drop for Renderer {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { crate::backend::macos_metal::destroy_raw(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

// ── C ABI for the headless emulator ─────────────────────────────────────
//
// `sofuu-emu` loads `libsofuu_gpu` dynamically (it never links this crate), so
// these symbols are the whole contract. The atlas is the built-in UI atlas,
// matching `UiEngine::new`.

/// Create a headless renderer with the platform default backend. Returns
/// null when that backend is unavailable.
#[no_mangle]
pub extern "C" fn sofuu_gpu_offscreen_create() -> *mut std::ffi::c_void {
    let atlas = GlyphAtlas::builtin();
    match OffscreenRenderer::new(&atlas) {
        Ok(r) => Box::into_raw(Box::new(r)).cast(),
        Err(err) => {
            if std::env::var_os("SOFUU_GPU_DEBUG").is_some() {
                eprintln!("[gpu] offscreen create (auto) failed: {err}");
            }
            std::ptr::null_mut()
        }
    }
}

/// Create a headless renderer for an explicit backend request (R7).
///
/// `backend` is `auto`, `metal`, `egl`, `wgl` or `vulkan`. Returns null when
/// the requested backend is unavailable or not compiled into this build.
///
/// # Safety
/// `backend` must be a NUL-terminated UTF-8 string or null.
#[no_mangle]
pub unsafe extern "C" fn sofuu_gpu_offscreen_create_with(
    backend: *const std::os::raw::c_char,
) -> *mut std::ffi::c_void {
    let requested = if backend.is_null() {
        "auto".to_string()
    } else {
        std::ffi::CStr::from_ptr(backend)
            .to_string_lossy()
            .into_owned()
    };
    let atlas = GlyphAtlas::builtin();
    match OffscreenRenderer::new_for(&atlas, requested.trim()) {
        Ok(r) => Box::into_raw(Box::new(r)).cast(),
        Err(err) => {
            if std::env::var_os("SOFUU_GPU_DEBUG").is_some() {
                eprintln!("[gpu] offscreen create ({requested}) failed: {err}");
            }
            std::ptr::null_mut()
        }
    }
}

/// Actual backend name for a renderer created above (`metal`/`egl`/`wgl`).
///
/// # Safety
/// `handle` must come from `sofuu_gpu_offscreen_create*` and stay live.
#[no_mangle]
pub unsafe extern "C" fn sofuu_gpu_offscreen_backend(
    handle: *mut std::ffi::c_void,
) -> *const std::os::raw::c_char {
    if handle.is_null() {
        return std::ptr::null();
    }
    let renderer = &*(handle as *mut OffscreenRenderer);
    match renderer.backend_name() {
        "metal" => c"metal".as_ptr(),
        "egl" => c"egl".as_ptr(),
        "wgl" => c"wgl".as_ptr(),
        "vulkan" => c"vulkan".as_ptr(),
        _ => c"gpu".as_ptr(),
    }
}

/// Certification tier for the offscreen backend (`tier1` / `tier2`).
///
/// Returns a static NUL-terminated string, or null for a null handle.
///
/// # Safety
/// `handle` must come from `sofuu_gpu_offscreen_create*` and stay live.
#[no_mangle]
pub unsafe extern "C" fn sofuu_gpu_offscreen_backend_tier(
    handle: *mut std::ffi::c_void,
) -> *const std::os::raw::c_char {
    if handle.is_null() {
        return std::ptr::null();
    }
    let renderer = &*(handle as *mut OffscreenRenderer);
    match renderer.backend_tier() {
        crate::contract::BackendTier::Tier1 => c"tier1".as_ptr(),
        crate::contract::BackendTier::Tier2 => c"tier2".as_ptr(),
    }
}

/// JSON array of the last frame's `ui-contract-v1` GPU diagnostics
/// (`W_GPU_UNSUPPORTED_PRIMITIVE`, `E_GPU_*`, ...).
///
/// Returns the number of bytes written (`> 0`), or the negated required length
/// when `out_buf` is null or `out_len` is too small; `-1` on a null/invalid
/// handle. An empty array is `[]` (2 bytes).
///
/// # Safety
/// `handle` must come from [`sofuu_gpu_offscreen_create`]; `out_buf` must be
/// writable for `out_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn sofuu_gpu_offscreen_last_diagnostics_json(
    handle: *mut std::ffi::c_void,
    out_buf: *mut u8,
    out_len: usize,
) -> i64 {
    if handle.is_null() {
        return -1;
    }
    let renderer = &*(handle as *mut OffscreenRenderer);
    let Ok(json) = serde_json::to_vec(&renderer.last_diagnostics) else {
        return -1;
    };
    if out_buf.is_null() || json.len() > out_len {
        return -(json.len() as i64);
    }
    std::ptr::copy_nonoverlapping(json.as_ptr(), out_buf, json.len());
    json.len() as i64
}

/// Render one frame into `out_rgba` (`out_len` bytes). Returns `0` on success.
///
/// # Safety
/// `handle` must come from [`sofuu_gpu_offscreen_create`]; every array pointer
/// must be valid for its count; `out_rgba` must be writable for `out_len`.
#[no_mangle]
pub unsafe extern "C" fn sofuu_gpu_offscreen_render(
    handle: *mut std::ffi::c_void,
    width: u32,
    height: u32,
    uniforms: *const FrameUniforms,
    clips: *const std::ffi::c_void,
    clips_count: u32,
    quads: *const std::ffi::c_void,
    quads_count: u32,
    ribbons: *const std::ffi::c_void,
    ribbons_count: u32,
    strokes: *const std::ffi::c_void,
    strokes_count: u32,
    glyphs: *const std::ffi::c_void,
    glyphs_count: u32,
    sprites: *const std::ffi::c_void,
    sprites_count: u32,
    effects: *const std::ffi::c_void,
    effects_count: u32,
    particles: *const std::ffi::c_void,
    particles_count: u32,
    backdrops: *const std::ffi::c_void,
    backdrops_count: u32,
    cmds: *const std::ffi::c_void,
    cmds_count: u32,
    out_rgba: *mut u8,
    out_len: usize,
) -> i64 {
    if handle.is_null() || uniforms.is_null() || out_rgba.is_null() {
        return -1;
    }
    let Some(expected_len) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
    else {
        return -2;
    };
    if out_len != expected_len {
        return -2;
    }
    let renderer = &mut *(handle as *mut OffscreenRenderer);
    let uniforms = &*uniforms;
    // Copy the caller's `repr(C)` arrays into an owned DrawList; reject
    // misaligned pointers instead of invoking UB in `slice::from_raw_parts`.
    unsafe fn slice_or_empty<'a, T>(ptr: *const std::ffi::c_void, count: u32) -> Result<&'a [T], ()> {
        if count == 0 || ptr.is_null() {
            Ok(&[])
        } else if (ptr as usize) % std::mem::align_of::<T>() != 0 {
            Err(())
        } else {
            Ok(std::slice::from_raw_parts(ptr as *const T, count as usize))
        }
    }
    let mut dl = DrawList::new();
    let (Ok(s_clips), Ok(s_quads), Ok(s_ribbons), Ok(s_strokes), Ok(s_glyphs),
         Ok(s_sprites), Ok(s_effects), Ok(s_particles), Ok(s_backdrops), Ok(s_cmds)) = (
        slice_or_empty(clips, clips_count),
        slice_or_empty(quads, quads_count),
        slice_or_empty(ribbons, ribbons_count),
        slice_or_empty(strokes, strokes_count),
        slice_or_empty(glyphs, glyphs_count),
        slice_or_empty(sprites, sprites_count),
        slice_or_empty(effects, effects_count),
        slice_or_empty(particles, particles_count),
        slice_or_empty(backdrops, backdrops_count),
        slice_or_empty(cmds, cmds_count),
    ) else {
        return -1;
    };
    dl.clips = s_clips.to_vec();
    dl.quads = s_quads.to_vec();
    dl.ribbons = s_ribbons.to_vec();
    dl.strokes = s_strokes.to_vec();
    dl.glyphs = s_glyphs.to_vec();
    dl.sprites = s_sprites.to_vec();
    dl.effects = s_effects.to_vec();
    dl.particles = s_particles.to_vec();
    dl.backdrops = s_backdrops.to_vec();
    dl.cmds = s_cmds.to_vec();

    let out = std::slice::from_raw_parts_mut(out_rgba, out_len);
    match renderer.render(uniforms, &dl, width, height) {
        Ok(pixels) if pixels.len() == out.len() => {
            out.copy_from_slice(&pixels);
            0
        }
        Ok(_) => -2,
        Err(_) => -3,
    }
}

/// Upload packed `RGBA8` image-atlas pages (`pages` slices of `width × height × 4`
/// bytes) for Pipeline 9 (`sprite`, `tex_id = 1 + slice`).
///
/// Returns `0` on success, `-1` for a null handle / invalid dimensions, `-2` if
/// `rgba_len` does not match `width * height * 4 * pages`, or `-3` on upload error.
///
/// # Safety
/// `handle` must come from `sofuu_gpu_offscreen_create*`; `rgba_ptr` must be valid
/// for `rgba_len` bytes when `pages > 0`.
#[no_mangle]
pub unsafe extern "C" fn sofuu_gpu_offscreen_update_images(
    handle: *mut std::ffi::c_void,
    width: u32,
    height: u32,
    pages: u32,
    rgba_ptr: *const u8,
    rgba_len: usize,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let renderer = &mut *(handle as *mut OffscreenRenderer);
    if pages == 0 {
        let empty = sofuu_ui::images::ImageAtlas::with_page_size(64, 1);
        return if renderer.update_images(&empty).is_ok() {
            0
        } else {
            -3
        };
    }
    if width == 0 || height == 0 || rgba_ptr.is_null() {
        return -1;
    }
    let per_page = match (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
    {
        Some(n) => n,
        None => return -2,
    };
    let need = match per_page.checked_mul(pages as usize) {
        Some(n) => n,
        None => return -2,
    };
    if rgba_len < need {
        return -2;
    }
    let max_mb = ((need + 1024 * 1024 - 1) / (1024 * 1024)).max(1) as u32;
    let mut atlas = sofuu_ui::images::ImageAtlas::with_page_size(width.max(height), max_mb);
    let raw = std::slice::from_raw_parts(rgba_ptr, need);
    for p in 0..pages as usize {
        let slice = &raw[p * per_page..(p + 1) * per_page];
        if let Ok(img) = sofuu_ui::images::DecodedImage::new(width, height, slice.to_vec()) {
            let _ = atlas.insert(p as u64 + 1, img);
        } else {
            return -1;
        }
    }
    if renderer.update_images(&atlas).is_ok() {
        0
    } else {
        -3
    }
}

/// Destroy a renderer created by [`sofuu_gpu_offscreen_create`].
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn sofuu_gpu_offscreen_destroy(handle: *mut std::ffi::c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut OffscreenRenderer));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ui::draw::QuadInstance;

    #[test]
    fn offscreen_renders_rgba_without_a_window() {
        let atlas = GlyphAtlas::builtin();
        let mut renderer = match OffscreenRenderer::new(&atlas) {
            Ok(r) => r,
            Err(_) => return, // no Metal device (CI container) — software fallback covers it
        };
        let mut dl = DrawList::new();
        dl.reset([64.0, 64.0]);
        dl.push_quad(QuadInstance {
            rect: [0.0, 0.0, 64.0, 64.0],
            color_top: 0xFF0000FF, // packed RGBA8: opaque red
            color_bottom: 0xFF0000FF,
            ..Default::default()
        });
        let uniforms = FrameUniforms {
            viewport_size: [64.0, 64.0],
            atlas_size: [atlas.width as f32, atlas.height as f32],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        };
        let px = renderer
            .render(&uniforms, &dl, 64, 64)
            .expect("offscreen render");
        assert_eq!(px.len(), 64 * 64 * 4);
        let i = (32 * 64 + 32) * 4;
        assert!(px[i] > 200, "red channel = {}", px[i]);
        assert!(px[i + 1] < 60, "green channel = {}", px[i + 1]);
        assert_eq!(px[i + 3], 255, "alpha");
    }

    #[test]
    fn offscreen_draws_sdf_icon_sprites() {
        use sofuu_ui::draw::{SpriteInstance, SPRITE_FLAG_SDF};
        use sofuu_ui::icons::IconAtlas;

        let atlas = GlyphAtlas::builtin();
        let mut renderer = match OffscreenRenderer::new(&atlas) {
            Ok(r) => r,
            Err(_) => return,
        };
        let icons = IconAtlas::builtin();
        let uv = icons.uv("menu").expect("menu icon");
        let mut dl = DrawList::new();
        dl.reset([64.0, 64.0]);
        dl.push_sprite(
            SpriteInstance::new([8.0, 8.0, 48.0, 48.0], uv)
                .with_tint(0xFF0000FF)
                .with_tex(sofuu_ui::images::ICON_TEX_ID)
                .with_flags(SPRITE_FLAG_SDF),
        );
        let uniforms = FrameUniforms {
            viewport_size: [64.0, 64.0],
            atlas_size: [atlas.width as f32, atlas.height as f32],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        };
        let px = renderer
            .render(&uniforms, &dl, 64, 64)
            .expect("offscreen render");
        let ink = px.chunks_exact(4).filter(|p| p[3] > 32).count();
        assert!(ink > 40, "icon sprite emitted only {ink} covered pixels");
    }

    #[test]
    fn static_backdrop_blur_reuses_cached_texture() {
        use sofuu_ui::BackdropRegion;

        let atlas = GlyphAtlas::builtin();
        let mut renderer = match OffscreenRenderer::new(&atlas) {
            Ok(r) => r,
            Err(_) => return,
        };
        let uniforms = FrameUniforms {
            viewport_size: [128.0, 128.0],
            atlas_size: [atlas.width as f32, atlas.height as f32],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        };
        let build = |bg_red: u8, fg_green: u8| {
            let mut dl = DrawList::new();
            dl.reset([128.0, 128.0]);
            dl.push_quad(QuadInstance {
                rect: [0.0, 0.0, 128.0, 128.0],
                color_top: u32::from_le_bytes([bg_red, 40, 40, 255]),
                color_bottom: u32::from_le_bytes([bg_red, 40, 40, 255]),
                ..Default::default()
            });
            dl.push_backdrop(BackdropRegion {
                rect: [16.0, 16.0, 64.0, 64.0],
                radii: [8.0; 4],
                tint: u32::from_le_bytes([255, 255, 255, 64]),
                rim: 0,
                params: [18.0, 1.0, 0.0, 1.0],
                clip_id: 0,
                _pad: 0,
            });
            dl.push_quad(QuadInstance {
                rect: [96.0, 96.0, 24.0, 24.0],
                color_top: u32::from_le_bytes([20, fg_green, 20, 255]),
                color_bottom: u32::from_le_bytes([20, fg_green, 20, 255]),
                ..Default::default()
            });
            dl
        };

        // Frame 1: cold miss -> computes blur.
        let dl1 = build(200, 100);
        let px1 = renderer.render(&uniforms, &dl1, 128, 128).expect("frame 1");
        assert_eq!(renderer.blur_cache_stats(), (0, 1));

        // Frame 2: foreground after backdrop changes -> cache hit, blur pixels match identically.
        let dl2 = build(200, 220);
        let px2 = renderer.render(&uniforms, &dl2, 128, 128).expect("frame 2");
        assert_eq!(renderer.blur_cache_stats(), (1, 1));
        let idx = (32 * 128 + 32) * 4;
        assert_eq!(&px1[idx..idx + 4], &px2[idx..idx + 4]);

        // Frame 3: background before backdrop changes -> cache miss, blur recomputes.
        let dl3 = build(40, 220);
        let px3 = renderer.render(&uniforms, &dl3, 128, 128).expect("frame 3");
        assert_eq!(renderer.blur_cache_stats(), (1, 2));
        assert_ne!(
            px3[idx], px2[idx],
            "recomputed blur must reflect new backdrop"
        );
    }

    #[test]
    fn non_icon_sprite_emits_unsupported_primitive_diagnostic() {
        use sofuu_ui::draw::SpriteInstance;

        let atlas = GlyphAtlas::builtin();
        let mut renderer = match OffscreenRenderer::new(&atlas) {
            Ok(r) => r,
            Err(_) => return,
        };
        let uniforms = FrameUniforms {
            viewport_size: [64.0, 64.0],
            atlas_size: [atlas.width as f32, atlas.height as f32],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        };
        let mut dl = DrawList::new();
        dl.reset([64.0, 64.0]);
        dl.push_sprite(SpriteInstance::new(
            [8.0, 8.0, 32.0, 32.0],
            [0.0, 0.0, 0.5, 0.5],
        ));
        let px = renderer
            .render(&uniforms, &dl, 64, 64)
            .expect("offscreen render with unsupported sprite");
        assert_eq!(renderer.last_diagnostics().len(), 1);
        let d = &renderer.last_diagnostics()[0];
        assert_eq!(d.code, "W_GPU_UNSUPPORTED_PRIMITIVE");
        assert_eq!(d.stage, sofuu_ui::diagnostic::DiagnosticStage::Gpu);
        assert_eq!(d.severity, sofuu_ui::audit::Severity::Warning);
        assert_eq!(d.rect, [8.0, 8.0, 32.0, 32.0]);
        assert_eq!(d.viewport, [64.0, 64.0]);
        // The emulator/offscreen path paints the magenta placeholder box.
        let i = (24 * 64 + 24) * 4;
        assert!(
            px[i] > 0 || px[i + 2] > 0,
            "placeholder quad must paint at the sprite rect, got {:?}",
            &px[i..i + 4]
        );
        let json: serde_json::Value =
            serde_json::from_str(&renderer.last_diagnostics_json()).expect("diagnostics json");
        assert_eq!(json[0]["contract"], "ui-contract-v1");
        assert_eq!(json[0]["code"], "W_GPU_UNSUPPORTED_PRIMITIVE");

        // A clean frame clears the previous diagnostics.
        let mut clean = DrawList::new();
        clean.reset([64.0, 64.0]);
        let _ = renderer.render(&uniforms, &clean, 64, 64);
        assert!(renderer.last_diagnostics().is_empty());
    }

    #[test]
    fn unsupported_backend_request_reports_the_gpu_contract_code() {
        let atlas = GlyphAtlas::builtin();
        let err = OffscreenRenderer::new_for(&atlas, "not-a-real-backend")
            .err()
            .expect("an unknown backend must fail closed");
        assert!(
            err.contains(crate::contract::gpu_codes::E_GPU_UNSUPPORTED_BACKEND),
            "expected E_GPU_UNSUPPORTED_BACKEND in error, got: {err}"
        );
        assert!(err.contains("not-a-real-backend"), "{err}");
    }

    #[test]
    fn offscreen_diagnostics_c_abi_round_trips() {
        let mut buf = [0u8; 256];
        let rc = unsafe {
            sofuu_gpu_offscreen_last_diagnostics_json(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len(),
            )
        };
        assert_eq!(rc, -1, "null handle must fail closed");

        let atlas = GlyphAtlas::builtin();
        let mut renderer = match OffscreenRenderer::new(&atlas) {
            Ok(r) => r,
            Err(_) => return,
        };
        let handle = (&mut renderer as *mut OffscreenRenderer).cast();
        let written = unsafe {
            sofuu_gpu_offscreen_last_diagnostics_json(handle, buf.as_mut_ptr(), buf.len())
        };
        assert!(written > 0);
        let json = std::str::from_utf8(&buf[..written as usize]).expect("utf8");
        assert_eq!(json, "[]");
        // Too-small buffer reports the required length as a negative value.
        let mut tiny = [0u8; 1];
        let rc = unsafe {
            sofuu_gpu_offscreen_last_diagnostics_json(handle, tiny.as_mut_ptr(), tiny.len())
        };
        assert_eq!(rc, -(written as i64));
    }

    #[test]
    fn offscreen_renders_uploaded_rgba8_sprites_without_warning() {
        use sofuu_ui::draw::{rgba8, SpriteInstance, SPRITE_FLAG_PREMULTIPLIED};
        use sofuu_ui::images::{DecodedImage, ImageAtlas};

        let atlas = GlyphAtlas::builtin();
        let mut renderer = match OffscreenRenderer::new(&atlas) {
            Ok(r) => r,
            Err(_) => return,
        };

        let mut images = ImageAtlas::with_page_size(16, 1);
        let white = DecodedImage::new(4, 4, vec![255u8; 4 * 4 * 4]).expect("white");
        let h_white = images.insert(1, white).expect("insert white");
        let mut premul_px = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            premul_px.extend_from_slice(&[128, 0, 0, 128]);
        }
        let premul = DecodedImage::new(4, 4, premul_px).expect("premul");
        let h_premul = images.insert(2, premul).expect("insert premul");

        renderer.update_images(&images).expect("upload images");
        assert_eq!(renderer.image_page_count(), 1);

        let mut dl = DrawList::new();
        dl.reset([64.0, 64.0]);
        dl.push_quad(sofuu_ui::QuadInstance {
            rect: [0.0, 0.0, 64.0, 64.0],
            radii: [0.0; 4],
            color_top: rgba8(255, 255, 255, 255),
            color_bottom: rgba8(255, 255, 255, 255),
            border_color: 0,
            shadow_color: 0,
            params: [0.0, 0.0, 0.0, 1.0],
            clip_id: 0,
            _pad: [0; 3],
        });
        dl.push_sprite(
            SpriteInstance::new([4.0, 4.0, 20.0, 20.0], h_white.uv)
                .with_tex(h_white.tex_id)
                .with_tint(rgba8(0, 255, 0, 255))
                .with_radii([8.0; 4]),
        );
        dl.push_sprite(
            SpriteInstance::new([32.0, 4.0, 20.0, 20.0], h_premul.uv)
                .with_tex(h_premul.tex_id)
                .with_flags(SPRITE_FLAG_PREMULTIPLIED),
        );

        let uniforms = FrameUniforms {
            viewport_size: [64.0, 64.0],
            atlas_size: [atlas.width as f32, atlas.height as f32],
            scale_factor: 1.0,
            time_sec: 0.0,
            _pad: [0.0; 2],
        };
        let px = renderer.render(&uniforms, &dl, 64, 64).expect("render");
        assert!(
            renderer.last_diagnostics().is_empty(),
            "uploaded RGBA8 sprites must not emit warnings: {:?}",
            renderer.last_diagnostics()
        );
        let at = |x: usize, y: usize| {
            let i = (y * 64 + x) * 4;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        let g = at(14, 14);
        assert!(g[1] > 240 && g[0] < 15 && g[2] < 15, "tinted sprite: {g:?}");
        assert_eq!(at(4, 4), [255, 255, 255, 255], "rounded corner must stay white");
        let r = at(42, 14);
        assert!(
            r[0] > 245 && r[1] > 115 && r[1] < 140,
            "premul half-red over white: {r:?}"
        );

        // Un-uploaded page still triggers W_GPU_UNSUPPORTED_PRIMITIVE honestly.
        let mut bad = DrawList::new();
        bad.reset([64.0, 64.0]);
        bad.push_sprite(SpriteInstance::new([4.0, 4.0, 20.0, 20.0], [0.0, 0.0, 1.0, 1.0]).with_tex(99));
        let _ = renderer.render(&uniforms, &bad, 64, 64);
        assert!(
            renderer
                .last_diagnostics()
                .iter()
                .any(|d| d.code == "W_GPU_UNSUPPORTED_PRIMITIVE"),
            "missing image page must still report W_GPU_UNSUPPORTED_PRIMITIVE"
        );
    }
}
