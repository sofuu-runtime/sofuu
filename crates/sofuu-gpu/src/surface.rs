//! Mode B direct GPU surface rendering: draw a [`sofuu_ui::DrawList`] onto a
//! host-owned `CAMetalLayer` (macOS / iOS) or EGL surface (Linux / Android) without
//! creating or owning an OS window, an event loop or a display link.
//!
//! The host owns the GPU device / `EGLDisplay` / `EGLContext` / `EGLSurface`
//! and drives its own frame clock. It only hands those handles to
//! [`SurfaceRenderer`] once, then calls [`SurfaceRenderer::render`] on its UI
//! thread (the same thread that owns the sofuu-ui session).
//!
//! The Metal path shares the exact pipelines, upload rings and shaders of
//! [`crate::backend::macos_metal`] (`sofuu_macos_surface_*` in
//! `native/macos_metal.m`). The EGL path resolves every GL entry point from
//! the host context's `eglGetProcAddress` and reuses
//! [`crate::backend::gles::GlesRenderer`] directly.

use std::ffi::c_void;

use sofuu_ui::{DrawList, FrameUniforms, GlyphAtlas};

/// Surface handle attached to an interactive sofuu-ui session (Mode B).
///
/// `SurfaceRenderer` owns only its own GPU resources; the `MTLDevice`,
/// `CAMetalLayer`, `EGLDisplay`, `EGLSurface` and `EGLContext` stay owned by
/// the host. Dropping the value releases Sofuu's textures/pipelines but never
/// the host's handles.
pub struct SurfaceRenderer {
    imp: imp::Renderer,
    atlas_rev: u64,
    emoji_rev: u64,
}

impl SurfaceRenderer {
    fn wrap(imp: imp::Renderer, atlas: &GlyphAtlas) -> Self {
        Self {
            imp,
            atlas_rev: atlas.atlas_revision(),
            emoji_rev: atlas.emoji_revision(),
        }
    }

    /// Attach to a host-owned `MTLDevice` + `CAMetalLayer` (macOS / iOS).
    ///
    /// The layer is retained for the lifetime of the renderer and released on
    /// drop. Both handles are borrowed: Sofuu never creates or destroys them.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub fn attach_metal(
        mtl_device: *mut c_void,
        ca_metal_layer: *mut c_void,
        atlas: &GlyphAtlas,
    ) -> Result<Self, String> {
        let imp = imp::Renderer::create_metal(mtl_device, ca_metal_layer, atlas)?;
        Ok(Self::wrap(imp, atlas))
    }

    /// Attach to an existing host-owned EGL context and its draw surface.
    ///
    /// The context is made current on the calling thread before the first
    /// draw and again before every frame. Sofuu never calls `eglTerminate` or
    /// destroys the host's context/surface.
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    pub fn attach_egl(
        egl_display: *mut c_void,
        egl_surface: *mut c_void,
        egl_context: *mut c_void,
        atlas: &GlyphAtlas,
    ) -> Result<Self, String> {
        let imp = imp::Renderer::create_egl(egl_display, egl_surface, egl_context, atlas)?;
        Ok(Self::wrap(imp, atlas))
    }

    /// Human-readable backend name for diagnostics (`metal`, `egl-gles3`, ...).
    pub fn backend_name(&self) -> &'static str {
        self.imp.name()
    }

    /// Upload atlas changes and render one complete frame.
    ///
    /// `uniforms.viewport_size` is logical (points/dp); `uniforms.scale_factor`
    /// converts to physical pixels, exactly as in Mode A. The host is expected
    /// to have sized its layer/window to `viewport * scale` before calling.
    /// Presentation (Metal `presentDrawable`, EGL `eglSwapBuffers`) is issued
    /// before this function returns.
    pub fn render(
        &mut self,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        atlas: &GlyphAtlas,
    ) -> Result<(), String> {
        let rev = atlas.atlas_revision();
        if rev != self.atlas_rev {
            self.imp.update_atlas(atlas)?;
            self.atlas_rev = rev;
        }
        let erev = atlas.emoji_revision();
        if erev != self.emoji_rev {
            self.imp.update_emoji(atlas)?;
            self.emoji_rev = erev;
        }
        self.imp.render(uniforms, dl)
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod imp {
    use super::*;
    use std::os::raw::{c_char, c_int};

    const MSL_SOURCE: &str = sofuu_ui::shaders::METAL_SRC_NUL;
    const MSL_LIB: &[u8] = sofuu_ui::shaders::METAL_LIB;

    extern "C" {
        fn sofuu_macos_surface_create(
            mtl_device: *mut c_void,
            ca_metal_layer: *mut c_void,
            msl_source_utf8: *const c_char,
            msl_lib_bytes: *const u8,
            msl_lib_len: usize,
            atlas_pixels: *const u8,
            atlas_w: u32,
            atlas_h: u32,
            icon_pixels: *const u8,
            icon_w: u32,
            icon_h: u32,
        ) -> *mut c_void;
        fn sofuu_macos_surface_destroy(surface: *mut c_void);
        fn sofuu_macos_surface_render(
            surface: *mut c_void,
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
        ) -> c_int;
        fn sofuu_macos_update_atlas(
            win: *mut c_void,
            pixels: *const u8,
            width: u32,
            height: u32,
        );
        fn sofuu_macos_update_emoji(
            win: *mut c_void,
            pixels: *const u8,
            width: u32,
            height: u32,
            layers: u32,
        );
    }

    pub(super) struct Renderer {
        ptr: *mut c_void,
    }

    // Only touched under the sofuu-ui session mutex on its owner thread.
    unsafe impl Send for Renderer {}

    impl Renderer {
        pub fn name(&self) -> &'static str {
            "metal"
        }

        pub fn create_metal(
            device: *mut c_void,
            layer: *mut c_void,
            atlas: &GlyphAtlas,
        ) -> Result<Self, String> {
            if device.is_null() || layer.is_null() {
                return Err("metal: null device/layer".to_string());
            }
            let icons = sofuu_ui::icons::IconAtlas::builtin();
            let ptr = unsafe {
                sofuu_macos_surface_create(
                    device,
                    layer,
                    MSL_SOURCE.as_ptr().cast::<c_char>(),
                    MSL_LIB.as_ptr(),
                    MSL_LIB.len(),
                    atlas.pixels.as_ptr(),
                    atlas.width,
                    atlas.height,
                    icons.pixels.as_ptr(),
                    icons.width,
                    icons.height,
                )
            };
            if ptr.is_null() {
                return Err(
                    "metal: surface init failed"
                        .to_string(),
                );
            }
            if atlas.emoji_page_count() > 0 {
                unsafe {
                    sofuu_macos_update_emoji(
                        ptr,
                        atlas.emoji_pixels().as_ptr(),
                        sofuu_ui::text::EMOJI_PAGE_SIZE,
                        sofuu_ui::text::EMOJI_PAGE_SIZE,
                        atlas.emoji_page_count(),
                    );
                }
            }
            Ok(Self { ptr })
        }

        pub fn update_atlas(&mut self, atlas: &GlyphAtlas) -> Result<(), String> {
            unsafe {
                sofuu_macos_update_atlas(
                    self.ptr,
                    atlas.pixels.as_ptr(),
                    atlas.width,
                    atlas.height,
                );
            }
            Ok(())
        }

        pub fn update_emoji(&mut self, atlas: &GlyphAtlas) -> Result<(), String> {
            if atlas.emoji_page_count() == 0 {
                return Ok(());
            }
            unsafe {
                sofuu_macos_update_emoji(
                    self.ptr,
                    atlas.emoji_pixels().as_ptr(),
                    sofuu_ui::text::EMOJI_PAGE_SIZE,
                    sofuu_ui::text::EMOJI_PAGE_SIZE,
                    atlas.emoji_page_count(),
                );
            }
            Ok(())
        }

        pub fn render(
            &mut self,
            uniforms: &FrameUniforms,
            dl: &DrawList,
        ) -> Result<(), String> {
            let icons = crate::backend::sdf_icon_instances(dl);
            let rc = unsafe {
                sofuu_macos_surface_render(
                    self.ptr,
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
                    icons.as_ptr().cast(),
                    icons.len() as u32,
                    dl.effects.as_ptr().cast(),
                    dl.effects.len() as u32,
                    dl.particles.as_ptr().cast(),
                    dl.particles.len() as u32,
                    dl.backdrops.as_ptr().cast(),
                    dl.backdrops.len() as u32,
                    dl.cmds.as_ptr().cast(),
                    dl.cmds.len() as u32,
                )
            };
            match rc {
                0 => Ok(()),
                -3 => Err("metal: no drawable".to_string()),
                other => Err(format!(
                    "metal: render rc={other}"
                )),
            }
        }
    }

    impl Drop for Renderer {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { sofuu_macos_surface_destroy(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
))]
mod imp {
    use super::*;
    use crate::backend::gles::{GlesRenderer, GlslFlavor};
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int};

    extern "C" {
        fn sofuu_egl_surface_create(
            display: *mut c_void,
            surface: *mut c_void,
            context: *mut c_void,
        ) -> *mut c_void;
        fn sofuu_egl_surface_destroy(handle: *mut c_void);
        fn sofuu_egl_surface_make_current(handle: *mut c_void) -> c_int;
        fn sofuu_egl_surface_present(handle: *mut c_void) -> c_int;
        fn sofuu_egl_surface_proc(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn sofuu_egl_surface_is_gles(handle: *mut c_void) -> c_int;
    }

    /// GL_FRAMEBUFFER: bind the host window surface's default framebuffer.
    const GL_FRAMEBUFFER: u32 = 0x8D40;

    type GlBindFramebuffer = unsafe extern "C" fn(target: u32, framebuffer: u32);

    pub(super) struct Renderer {
        shim: *mut c_void,
        gles: Option<GlesRenderer>,
        bind_framebuffer: Option<GlBindFramebuffer>,
        gles_flavor: bool,
    }

    // Only touched under the sofuu-ui session mutex on its owner thread.
    unsafe impl Send for Renderer {}

    impl Renderer {
        pub fn name(&self) -> &'static str {
            if self.gles_flavor {
                "egl-gles3"
            } else {
                "egl-gl330"
            }
        }

        pub fn create_egl(
            display: *mut c_void,
            surface: *mut c_void,
            context: *mut c_void,
            atlas: &GlyphAtlas,
        ) -> Result<Self, String> {
            if display.is_null() || surface.is_null() || context.is_null() {
                return Err("egl: null handles".to_string());
            }
            let shim = unsafe { sofuu_egl_surface_create(display, surface, context) };
            if shim.is_null() {
                return Err(
                    "egl: loader init failed".to_string(),
                );
            }
            if unsafe { sofuu_egl_surface_make_current(shim) } == 0 {
                unsafe { sofuu_egl_surface_destroy(shim) };
                return Err(
                    "egl: makeCurrent failed".to_string(),
                );
            }
            let is_gles = unsafe { sofuu_egl_surface_is_gles(shim) } != 0;
            let flavor = if is_gles {
                GlslFlavor::Es300
            } else {
                GlslFlavor::Desktop330
            };
            let loader = |name: &str| -> *const c_void {
                let Ok(cname) = CString::new(name) else {
                    return std::ptr::null();
                };
                unsafe { sofuu_egl_surface_proc(shim, cname.as_ptr()) }
            };
            let mut gles = match GlesRenderer::new(loader, atlas, flavor) {
                Ok(gles) => gles,
                Err(err) => {
                    unsafe { sofuu_egl_surface_destroy(shim) };
                    return Err(err);
                }
            };
            if let Err(err) = gles.update_emoji(atlas) {
                unsafe { sofuu_egl_surface_destroy(shim) };
                return Err(err);
            }
            let bind_ptr = loader("glBindFramebuffer");
            let bind_framebuffer = if bind_ptr.is_null() {
                None
            } else {
                Some(unsafe {
                    std::mem::transmute::<*const c_void, GlBindFramebuffer>(bind_ptr)
                })
            };
            Ok(Self {
                shim,
                gles: Some(gles),
                bind_framebuffer,
                gles_flavor: is_gles,
            })
        }

        pub fn update_atlas(&mut self, atlas: &GlyphAtlas) -> Result<(), String> {
            match self.gles.as_mut() {
                Some(gles) => gles.update_atlas(atlas),
                None => Err("egl: unattached".to_string()),
            }
        }

        pub fn update_emoji(&mut self, atlas: &GlyphAtlas) -> Result<(), String> {
            match self.gles.as_mut() {
                Some(gles) => gles.update_emoji(atlas),
                None => Err("egl: unattached".to_string()),
            }
        }

        pub fn render(
            &mut self,
            uniforms: &FrameUniforms,
            dl: &DrawList,
        ) -> Result<(), String> {
            if unsafe { sofuu_egl_surface_make_current(self.shim) } == 0 {
                return Err(
                    "egl: makeCurrent failed".to_string(),
                );
            }
            // `GlesRenderer::render` documents that the caller binds the native
            // default framebuffer; everything else (viewport, clear, uploads) is
            // handled inside the renderer.
            if let Some(bind) = self.bind_framebuffer {
                unsafe { bind(GL_FRAMEBUFFER, 0) };
            }
            match self.gles.as_mut() {
                Some(gles) => gles.render(uniforms, dl)?,
                None => return Err("egl: unattached".to_string()),
            }
            if unsafe { sofuu_egl_surface_present(self.shim) } == 0 {
                return Err("egl: swap failed".to_string());
            }
            Ok(())
        }
    }

    impl Drop for Renderer {
        fn drop(&mut self) {
            if !self.shim.is_null() {
                // GL object deletion (GlesRenderer::drop) needs the host context current.
                let _ = unsafe { sofuu_egl_surface_make_current(self.shim) };
                self.gles = None;
                unsafe { sofuu_egl_surface_destroy(self.shim) };
                self.shim = std::ptr::null_mut();
            }
        }
    }
}
