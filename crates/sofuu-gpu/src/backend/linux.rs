//! Linux / FreeBSD / OpenBSD window backend: Wayland (`xdg_wm_base`) with an X11 fallback,
//! both presenting through EGL (GLES 3.0 first, desktop OpenGL 3.3 second).
//!
//! Window creation, EGL setup, input translation and the `eventfd`/`poll` idle wake all live in
//! `native/linux_wayland_egl.c` so this crate never hard-links `libwayland-client`, `libX11`,
//! `libEGL` or `libGLESv2`. The shared [`GlesRenderer`](super::gles::GlesRenderer) owns every GL
//! object and draws the exact same instanced pipelines as Metal.
//!
//! Set `SOFUU_UI_BACKEND=vulkan` to try the direct Vulkan renderer first; any Vulkan
//! initialization failure is reported on stderr and falls back to GL/GLES without aborting.
//! `SOFUU_UI_SCALE=1.5` overrides the compositor-reported DPI scale.

use std::ffi::{c_void, CStr, CString};

use sofuu_ui::{DrawList, FrameUniforms, GlyphAtlas, InputEvent};

use super::gles::{GlesRenderer, GlslFlavor};
use super::vulkan::{NativeSurface, SurfaceKind};
use super::{key_name, BackendError, FrameOutcome, NativeWindowBackend};
use crate::WindowConfig;

const EV_POINTER_MOVE: u32 = 1;
const EV_POINTER_DOWN: u32 = 2;
const EV_POINTER_UP: u32 = 3;
const EV_SCROLL: u32 = 4;
const EV_RESIZE: u32 = 5;
const EV_CLOSE: u32 = 6;
const EV_KEY_DOWN: u32 = 7;
const EV_TEXT_CHAR: u32 = 8;

#[repr(C)]
struct SofuuLinuxWindow {
    _unused: [u8; 0],
}

type EventCb = extern "C" fn(*mut c_void, u32, f32, f32, f32, f32, u32);

extern "C" {
    fn sofuu_linux_create_window(
        title_utf8: *const libc::c_char,
        width: f32,
        height: f32,
        min_w: f32,
        min_h: f32,
        cb: EventCb,
        user_ctx: *mut c_void,
    ) -> *mut SofuuLinuxWindow;
    fn sofuu_linux_destroy_window(win: *mut SofuuLinuxWindow);
    fn sofuu_linux_get_metrics(
        win: *mut SofuuLinuxWindow,
        out_w: *mut f32,
        out_h: *mut f32,
        out_scale: *mut f32,
    );
    fn sofuu_linux_poll_or_wait(
        win: *mut SofuuLinuxWindow,
        wait_forever: libc::c_int,
        timeout_sec: f64,
    ) -> libc::c_int;
    fn sofuu_linux_make_current(win: *mut SofuuLinuxWindow) -> libc::c_int;
    fn sofuu_linux_swap_buffers(win: *mut SofuuLinuxWindow);
    fn sofuu_linux_get_proc_address(name: *const libc::c_char) -> *mut c_void;
    fn sofuu_linux_wake();
    fn sofuu_linux_set_theme_dark(win: *mut SofuuLinuxWindow, dark: libc::c_int);
    fn sofuu_linux_context_lost(win: *mut SofuuLinuxWindow) -> libc::c_int;
    fn sofuu_linux_recover(win: *mut SofuuLinuxWindow) -> libc::c_int;
    fn sofuu_linux_api_kind(win: *mut SofuuLinuxWindow) -> libc::c_int;
    fn sofuu_linux_surface_kind(win: *mut SofuuLinuxWindow) -> libc::c_int;
    fn sofuu_linux_display_handle(win: *mut SofuuLinuxWindow) -> *mut c_void;
    fn sofuu_linux_window_handle(win: *mut SofuuLinuxWindow) -> *mut c_void;
    fn sofuu_linux_last_error() -> *const libc::c_char;
    fn sofuu_linux_set_client_size(
        win: *mut SofuuLinuxWindow,
        logical_w: f32,
        logical_h: f32,
    ) -> libc::c_int;
    fn sofuu_linux_get_work_area(win: *mut SofuuLinuxWindow, out4: *mut f32) -> libc::c_int;
}

struct EventCollector {
    raw_events: Vec<InputEvent>,
    scale_factor: f32,
    closed: bool,
}

extern "C" fn on_native_event(ctx: *mut c_void, kind: u32, x: f32, y: f32, a: f32, b: f32, u: u32) {
    if ctx.is_null() {
        return;
    }
    let state = unsafe { &mut *(ctx as *mut EventCollector) };
    match kind {
        EV_POINTER_MOVE => state.raw_events.push(InputEvent::PointerMove {
            x,
            y,
            pointer_id: 0,
        }),
        EV_POINTER_DOWN => state.raw_events.push(InputEvent::PointerDown {
            x,
            y,
            button: u as u8,
            modifiers: 0,
            pointer_id: 0,
        }),
        EV_POINTER_UP => state.raw_events.push(InputEvent::PointerUp {
            x,
            y,
            button: u as u8,
            pointer_id: 0,
        }),
        EV_SCROLL => state.raw_events.push(InputEvent::Scroll {
            x,
            y,
            delta_x: a,
            delta_y: b,
        }),
        EV_RESIZE => {
            state.scale_factor = a.max(1.0);
            state.raw_events.push(InputEvent::Resize {
                width: x,
                height: y,
                scale_factor: state.scale_factor,
            });
        }
        EV_CLOSE => {
            state.closed = true;
            state.raw_events.push(InputEvent::CloseRequested);
        }
        EV_KEY_DOWN => state.raw_events.push(InputEvent::KeyDown {
            key: key_name(u),
            // The shims pass the SOFUU_MOD_* bitmask in `a` (Shift=1, Ctrl=2, Alt=4, Meta=8).
            modifiers: a.max(0.0) as u32,
        }),
        EV_TEXT_CHAR => {
            if let Some(ch) = char::from_u32(u) {
                state.raw_events.push(InputEvent::TextInput {
                    text: ch.to_string(),
                });
            }
        }
        _ => {}
    }
}

enum Presenter {
    Gles(GlesRenderer),
    Vulkan(super::vulkan::VulkanRenderer),
}

pub struct LinuxBackend {
    win: *mut SofuuLinuxWindow,
    collector: Box<EventCollector>,
    presenter: Option<Presenter>,
    /// Set when a requested Vulkan presenter failed to initialize and the GL/GLES
    /// fallback is in use; reported once as `W_GPU_BACKEND_DOWNGRADED`.
    downgraded: bool,
    surface_kind: SurfaceKind,
    /// Exact simulated-screen size in logical points. With an E6 GPU strip this
    /// is smaller than the native client area; without one they are equal.
    screen: [f32; 2],
    /// Native client size when a GPU strip is attached (`None` otherwise).
    surface: Option<[f32; 2]>,
    collapsed: bool,
    /// Design mode is active; the strip window grows so the panel fits.
    strip_design: bool,
    /// AT-SPI provider thread. `None` when no session bus is reachable or
    /// `SOFUU_UI_A11Y=0`.
    atspi: Option<crate::a11y::atspi::AtspiServer>,
}

// Thread 0 owns the Wayland/X11 display connection and EGL context for the whole session.
unsafe impl Send for LinuxBackend {}

impl LinuxBackend {
    pub fn new(config: &WindowConfig, atlas: &GlyphAtlas) -> Result<Self, String> {
        let title_c = CString::new(config.title.as_str()).unwrap_or_else(|_| c"Sofuu".to_owned());
        let collector = Box::new(EventCollector {
            raw_events: Vec::with_capacity(32),
            scale_factor: 1.0,
            closed: false,
        });
        let gpu_strip = config.strip && config.emulator.is_some();
        let screen = [config.width.max(1.0), config.height.max(1.0)];
        let strip_design = gpu_strip && config.design.is_some();
        let (create_w, create_h) = if gpu_strip {
            crate::strip::window_size(screen[0], screen[1], false, strip_design)
        } else {
            (screen[0], screen[1])
        };
        let (min_w, min_h) = if gpu_strip {
            (
                config.min_width + crate::strip::STRIP_GAP + crate::strip::STRIP_WIDTH,
                config.min_height,
            )
        } else {
            (config.min_width, config.min_height)
        };
        let win = unsafe {
            sofuu_linux_create_window(
                title_c.as_ptr(),
                create_w,
                create_h,
                min_w,
                min_h,
                on_native_event,
                (&*collector as *const EventCollector as *mut EventCollector).cast(),
            )
        };
        if win.is_null() {
            let msg = unsafe {
                let p = sofuu_linux_last_error();
                if p.is_null() {
                    "E_UI_NO_DISPLAY: no Wayland or X11 display server available; omit --ui to run headless".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(msg);
        }

        let surface_kind = match unsafe { sofuu_linux_surface_kind(win) } {
            1 => SurfaceKind::Xlib,
            _ => SurfaceKind::Wayland,
        };

        let want_vulkan = std::env::var("SOFUU_UI_BACKEND")
            .map(|v| v.eq_ignore_ascii_case("vulkan"))
            .unwrap_or(false);

        let mut presenter = None;
        let mut downgraded = false;
        if want_vulkan {
            let surface = NativeSurface {
                kind: surface_kind,
                display: unsafe { sofuu_linux_display_handle(win) },
                window: unsafe { sofuu_linux_window_handle(win) },
            };
            match unsafe { super::vulkan::VulkanRenderer::new(surface, atlas) } {
                Ok(vk) => presenter = Some(Presenter::Vulkan(vk)),
                Err(err) => {
                    eprintln!("sofuu-gpu: Vulkan unavailable ({err}); falling back to GL/GLES");
                    downgraded = true;
                }
            }
        }

        let presenter = match presenter {
            Some(p) => p,
            None => {
                let flavor = if unsafe { sofuu_linux_api_kind(win) } == 1 {
                    GlslFlavor::Desktop330
                } else {
                    GlslFlavor::Es300
                };
                let renderer = match GlesRenderer::new(
                    |name| {
                        let c = CString::new(name).unwrap_or_default();
                        unsafe { sofuu_linux_get_proc_address(c.as_ptr()) }
                    },
                    atlas,
                    flavor,
                ) {
                    Ok(renderer) => renderer,
                    Err(err) => {
                        // No backend owns the native window yet; release it before returning.
                        unsafe { sofuu_linux_destroy_window(win) };
                        return Err(err);
                    }
                };
                Presenter::Gles(renderer)
            }
        };

        let surface = gpu_strip.then_some([create_w, create_h]);
        let mut backend = Self {
            win,
            collector,
            presenter: Some(presenter),
            downgraded,
            surface_kind,
            screen,
            surface,
            collapsed: false,
            strip_design,
            atspi: if std::env::var("SOFUU_UI_A11Y").as_deref() == Ok("0") {
                None
            } else {
                crate::a11y::atspi::AtspiServer::start()
            },
        };
        let (_, _, scale) = backend.metrics();
        backend.collector.scale_factor = scale.max(1.0);
        Ok(backend)
    }
}

impl Drop for LinuxBackend {
    fn drop(&mut self) {
        // Release GPU objects while the EGL context is still current, then destroy the window.
        unsafe { sofuu_linux_make_current(self.win) };
        drop(self.presenter.take());
        unsafe { sofuu_linux_destroy_window(self.win) };
        self.win = std::ptr::null_mut();
    }
}

impl NativeWindowBackend for LinuxBackend {
    fn metrics(&self) -> (f32, f32, f32) {
        let mut w = 1.0f32;
        let mut h = 1.0f32;
        let mut scale = 1.0f32;
        unsafe { sofuu_linux_get_metrics(self.win, &mut w, &mut h, &mut scale) };
        let scale = scale.max(1.0);
        if self.surface.is_some() {
            (self.screen[0], self.screen[1], scale)
        } else {
            (w.max(1.0), h.max(1.0), scale)
        }
    }

    fn poll_or_wait(
        &mut self,
        wait_forever: bool,
        timeout_sec: f64,
        out_events: &mut Vec<InputEvent>,
    ) -> bool {
        let alive = unsafe {
            sofuu_linux_poll_or_wait(self.win, if wait_forever { 1 } else { 0 }, timeout_sec)
        };
        for mut ev in self.collector.raw_events.drain(..) {
            if let InputEvent::Resize {
                width,
                height,
                scale_factor,
            } = &mut ev
            {
                self.collector.scale_factor = (*scale_factor).max(1.0);
                if self.surface.is_some() {
                    // The compositor reports the full client size; the engine
                    // viewport is the exact device screen. Keep the strip surface
                    // in sync with any compositor-initiated resize.
                    if *width > 0.0 && *height > 0.0 {
                        self.surface = Some([*width, *height]);
                    }
                    *width = self.screen[0];
                    *height = self.screen[1];
                }
            }
            out_events.push(ev);
        }
        alive != 0 && !self.collector.closed
    }

    fn render(
        &mut self,
        uniforms: &FrameUniforms,
        dl: &DrawList,
    ) -> Result<FrameOutcome, BackendError> {
        if uniforms.viewport_size[0] < 1.0 || uniforms.viewport_size[1] < 1.0 {
            return Ok(FrameOutcome::SkippedUnchanged);
        }
        let Some(presenter) = self.presenter.as_mut() else {
            return Err(BackendError::Fatal(
                "no GPU presenter initialized".to_string(),
            ));
        };
        let started = std::time::Instant::now();
        match presenter {
            Presenter::Gles(renderer) => {
                // EGL/WGL may have lost the surface/context; recover before issuing GL calls
                // against a dead context.
                if unsafe { sofuu_linux_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("EGL context lost".to_string()));
                }
                if unsafe { sofuu_linux_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "EGL context is not current".to_string(),
                    ));
                }
                renderer
                    .render(uniforms, dl)
                    .map_err(BackendError::classify)?;
                unsafe { sofuu_linux_swap_buffers(self.win) };
                if renderer.take_effects_bypassed() {
                    return Ok(FrameOutcome::Recovered {
                        warnings: vec![crate::contract::gpu_warning(
                            crate::contract::gpu_codes::W_GPU_EFFECT_BYPASSED,
                            "effect/particle shader failed to compile; base UI rendered without that pass",
                        )],
                    });
                }
            }
            Presenter::Vulkan(vk) => {
                vk.render(uniforms, dl).map_err(BackendError::classify)?;
            }
        }
        if self.downgraded {
            self.downgraded = false;
            return Ok(FrameOutcome::Recovered {
                warnings: vec![crate::contract::gpu_warning(
                    crate::contract::gpu_codes::W_GPU_BACKEND_DOWNGRADED,
                    "Vulkan requested via SOFUU_UI_BACKEND but unavailable; using GL/GLES fallback",
                )],
            });
        }
        Ok(FrameOutcome::Presented {
            frame_ms: started.elapsed().as_secs_f32() * 1000.0,
        })
    }

    fn update_atlas(&mut self, atlas: &GlyphAtlas) -> Result<(), BackendError> {
        let Some(presenter) = self.presenter.as_mut() else {
            return Err(BackendError::AtlasUploadFailed(
                "no GPU presenter initialized".to_string(),
            ));
        };
        match presenter {
            Presenter::Gles(renderer) => {
                if unsafe { sofuu_linux_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("EGL context lost".to_string()));
                }
                if unsafe { sofuu_linux_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "EGL context is not current".to_string(),
                    ));
                }
                renderer
                    .update_atlas(atlas)
                    .map_err(BackendError::AtlasUploadFailed)
            }
            Presenter::Vulkan(vk) => vk
                .update_atlas(atlas)
                .map_err(BackendError::AtlasUploadFailed),
        }
    }

    fn update_emoji(&mut self, atlas: &GlyphAtlas) -> Result<(), BackendError> {
        let Some(presenter) = self.presenter.as_mut() else {
            return Err(BackendError::AtlasUploadFailed(
                "no GPU presenter initialized".to_string(),
            ));
        };
        match presenter {
            Presenter::Gles(renderer) => {
                if unsafe { sofuu_linux_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("EGL context lost".to_string()));
                }
                if unsafe { sofuu_linux_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "EGL context is not current".to_string(),
                    ));
                }
                renderer
                    .update_emoji(atlas)
                    .map_err(BackendError::AtlasUploadFailed)
            }
            Presenter::Vulkan(vk) => vk
                .update_emoji(atlas)
                .map_err(BackendError::AtlasUploadFailed),
        }
    }

    fn set_theme_dark(&mut self, dark: bool) {
        unsafe { sofuu_linux_set_theme_dark(self.win, if dark { 1 } else { 0 }) };
    }

    fn strip_supported(&self) -> bool {
        self.surface.is_some()
    }

    fn set_strip_collapsed(&mut self, collapsed: bool) {
        if self.surface.is_none() || self.collapsed == collapsed {
            return;
        }
        self.collapsed = collapsed;
        let (w, h) =
            crate::strip::window_size(self.screen[0], self.screen[1], collapsed, self.strip_design);
        unsafe { sofuu_linux_set_client_size(self.win, w, h) };
        self.surface = Some([w, h]);
        self.collector.scale_factor = self.metrics().2;
    }

    fn set_strip_design_panel(&mut self, visible: bool) {
        if self.surface.is_none() || self.strip_design == visible {
            return;
        }
        self.strip_design = visible;
        let (w, h) =
            crate::strip::window_size(self.screen[0], self.screen[1], self.collapsed, visible);
        unsafe {
            let _ = sofuu_linux_set_client_size(self.win, w, h);
        }
        self.surface = Some([w, h]);
        self.collector.scale_factor = self.metrics().2;
    }

    fn surface_size(&self) -> Option<[f32; 2]> {
        self.surface?;
        let mut w = 1.0f32;
        let mut h = 1.0f32;
        let mut scale = 1.0f32;
        unsafe { sofuu_linux_get_metrics(self.win, &mut w, &mut h, &mut scale) };
        Some([w.max(1.0), h.max(1.0)])
    }

    fn render_layers(
        &mut self,
        surface: [f32; 2],
        layers: &[super::RenderLayer<'_>],
    ) -> Result<(), BackendError> {
        if surface[0] < 1.0 || surface[1] < 1.0 {
            return Ok(());
        }
        let Some(presenter) = self.presenter.as_mut() else {
            return Err(BackendError::Fatal(
                "no GPU presenter initialized".to_string(),
            ));
        };
        match presenter {
            Presenter::Gles(renderer) => {
                if unsafe { sofuu_linux_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("EGL context lost".to_string()));
                }
                if unsafe { sofuu_linux_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "EGL context is not current".to_string(),
                    ));
                }
                renderer
                    .render_layers(surface, layers)
                    .map_err(BackendError::classify)?;
                unsafe { sofuu_linux_swap_buffers(self.win) };
                Ok(())
            }
            Presenter::Vulkan(vk) => vk
                .render_layers(surface, layers)
                .map_err(BackendError::classify),
        }
    }

    fn window_geometry(&self) -> Option<super::WindowGeometry> {
        let surface = self.surface?;
        let strip = crate::strip::chrome_rect_for(self.screen[0], surface[1], self.collapsed);
        let mut visible = [0.0f32; 4];
        let has_work_area =
            unsafe { sofuu_linux_get_work_area(self.win, visible.as_mut_ptr()) } != 0;
        let rect = |x: f32, y: f32, w: f32, h: f32| super::WindowRect::new(x, y, w, h);
        // Wayland has no global window coordinates; the client rect is the
        // window-local frame the geometry contract expects there.
        let window = rect(0.0, 0.0, surface[0], surface[1]);
        Some(super::WindowGeometry {
            window,
            screen: rect(0.0, 0.0, self.screen[0], self.screen[1]),
            strip: rect(strip[0], strip[1], strip[2], strip[3]),
            visible: if has_work_area {
                rect(visible[0], visible[1], visible[2], visible[3])
            } else {
                window
            },
            device: rect(0.0, 0.0, self.screen[0], self.screen[1]),
            collapsed: self.collapsed,
        })
    }

    fn a11y_update(&mut self, root: &sofuu_ui::a11y::A11yNode) {
        if let Some(server) = &self.atspi {
            server.update(sofuu_ui::a11y::flatten(root));
        }
    }

    fn take_a11y_actions(&mut self) -> Vec<[f32; 2]> {
        let mut out = Vec::new();
        if let Some(server) = self.atspi.as_mut() {
            while let Some(point) = server.take_action() {
                out.push(point);
            }
        }
        out
    }

    fn backend_name(&self) -> &'static str {
        let Some(presenter) = self.presenter.as_ref() else {
            return "none";
        };
        match presenter {
            Presenter::Gles(renderer) => match renderer.flavor() {
                GlslFlavor::Desktop330 => "gl",
                GlslFlavor::Es300 => "gles",
            },
            Presenter::Vulkan(_) => "vulkan",
        }
    }

    fn update_images(
        &mut self,
        atlas: &sofuu_ui::images::ImageAtlas,
    ) -> Result<(), BackendError> {
        let Some(presenter) = self.presenter.as_mut() else {
            return Err(BackendError::AtlasUploadFailed(
                "Linux presenter is not initialized".into(),
            ));
        };
        match presenter {
            Presenter::Gles(renderer) => {
                if unsafe { sofuu_linux_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "EGL/GL make_current failed".into(),
                    ));
                }
                renderer
                    .update_images(atlas)
                    .map_err(BackendError::AtlasUploadFailed)
            }
            Presenter::Vulkan(vk) => vk
                .update_images(atlas)
                .map_err(BackendError::AtlasUploadFailed),
        }
    }

    fn image_page_count(&self) -> u32 {
        match self.presenter.as_ref() {
            Some(Presenter::Gles(renderer)) => renderer.image_page_count(),
            Some(Presenter::Vulkan(vk)) => vk.image_page_count(),
            None => 0,
        }
    }

    fn purge_blur_cache(&mut self) {
        let Some(presenter) = self.presenter.as_mut() else {
            return;
        };
        match presenter {
            Presenter::Gles(renderer) => renderer.purge_blur_cache(),
            Presenter::Vulkan(vk) => vk.purge_blur_cache(),
        }
    }

    fn context_lost(&self) -> bool {
        let Some(presenter) = self.presenter.as_ref() else {
            return true;
        };
        match presenter {
            Presenter::Gles(_) => unsafe { sofuu_linux_context_lost(self.win) != 0 },
            Presenter::Vulkan(vk) => vk.context_lost(),
        }
    }

    fn recover_context(&mut self) {
        let Some(presenter) = self.presenter.as_mut() else {
            return;
        };
        match presenter {
            Presenter::Gles(renderer) => {
                let recreated = unsafe { sofuu_linux_recover(self.win) != 0 };
                let current = unsafe { sofuu_linux_make_current(self.win) != 0 };
                if !current {
                    super::log_diagnostic(
                        &BackendError::DeviceLost(
                            "EGL/GL make_current failed after context recovery".to_string(),
                        )
                        .to_diagnostic(),
                    );
                } else if recreated {
                    if let Err(msg) = renderer.rebuild_after_loss() {
                        super::log_diagnostic(&BackendError::classify(msg).to_diagnostic());
                    }
                }
            }
            Presenter::Vulkan(vk) => vk.recover_context(),
        }
    }
}

pub fn wake_main_loop() {
    unsafe { sofuu_linux_wake() };
}

impl super::StripHost for LinuxBackend {
    fn supported(&self) -> bool {
        self.surface.is_some()
    }

    fn set_collapsed(&mut self, collapsed: bool) {
        <Self as NativeWindowBackend>::set_strip_collapsed(self, collapsed);
    }

    fn surface_rect(&self) -> Option<[f32; 4]> {
        self.surface.map(|_| {
            crate::strip::chrome_rect_for(
                self.screen[0],
                self.surface.unwrap_or([1.0, 1.0])[1],
                self.collapsed,
            )
        })
    }
}

/// Native handles used by the Vulkan surface factory (kept for diagnostics/tests).
pub fn native_surface(backend: &LinuxBackend) -> NativeSurface {
    NativeSurface {
        kind: backend.surface_kind,
        display: unsafe { sofuu_linux_display_handle(backend.win) },
        window: unsafe { sofuu_linux_window_handle(backend.win) },
    }
}
