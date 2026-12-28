//! Windows backend: Win32 HWND with Per-Monitor DPI v2 + WGL OpenGL 3.3 Core.
//!
//! `native/windows_win32_gl.c` owns the window/message pump/context; [`GlesRenderer`] owns the
//! GL 3.3 pipelines. Set `SOFUU_UI_BACKEND=vulkan` to try the direct Vulkan renderer first,
//! falling back to WGL if no Vulkan ICD/swapchain is available.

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
struct SofuuWindowsWindow {
    _unused: [u8; 0],
}

type EventCb = extern "C" fn(*mut c_void, u32, f32, f32, f32, f32, u32);

extern "C" {
    fn sofuu_windows_create_window(
        title_utf8: *const libc::c_char,
        width: f32,
        height: f32,
        min_w: f32,
        min_h: f32,
        decorations: libc::c_int,
        cb: EventCb,
        user_ctx: *mut c_void,
    ) -> *mut SofuuWindowsWindow;
    fn sofuu_windows_destroy_window(win: *mut SofuuWindowsWindow);
    fn sofuu_windows_get_metrics(
        win: *mut SofuuWindowsWindow,
        out_w: *mut f32,
        out_h: *mut f32,
        out_scale: *mut f32,
    );
    fn sofuu_windows_poll_or_wait(
        win: *mut SofuuWindowsWindow,
        wait_forever: libc::c_int,
        timeout_sec: f64,
    ) -> libc::c_int;
    fn sofuu_windows_make_current(win: *mut SofuuWindowsWindow) -> libc::c_int;
    fn sofuu_windows_swap_buffers(win: *mut SofuuWindowsWindow);
    fn sofuu_windows_get_proc_address(name: *const libc::c_char) -> *mut c_void;
    fn sofuu_windows_wake();
    fn sofuu_windows_set_theme_dark(win: *mut SofuuWindowsWindow, dark: libc::c_int);
    fn sofuu_windows_context_lost(win: *mut SofuuWindowsWindow) -> libc::c_int;
    fn sofuu_windows_recover(win: *mut SofuuWindowsWindow) -> libc::c_int;
    fn sofuu_windows_display_handle(win: *mut SofuuWindowsWindow) -> *mut c_void;
    fn sofuu_windows_window_handle(win: *mut SofuuWindowsWindow) -> *mut c_void;
    fn sofuu_windows_last_error() -> *const libc::c_char;
    fn sofuu_windows_set_client_size(
        win: *mut SofuuWindowsWindow,
        logical_w: f32,
        logical_h: f32,
    ) -> libc::c_int;
    fn sofuu_windows_set_strip_width(win: *mut SofuuWindowsWindow, logical_w: f32);
    fn sofuu_windows_get_work_area(win: *mut SofuuWindowsWindow, out4: *mut f32) -> libc::c_int;
    fn sofuu_windows_get_window_origin(win: *mut SofuuWindowsWindow, out2: *mut f32)
        -> libc::c_int;
    fn sofuu_windows_a11y_update(
        win: *mut SofuuWindowsWindow,
        nodes: *const crate::a11y::SofuuA11yNode,
        count: libc::c_int,
    );
    fn sofuu_windows_a11y_take_action(win: *mut SofuuWindowsWindow, out2: *mut f32) -> libc::c_int;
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

pub struct WindowsBackend {
    win: *mut SofuuWindowsWindow,
    collector: Box<EventCollector>,
    presenter: Option<Presenter>,
    /// Set when a requested Vulkan presenter failed to initialize and the GL/GLES
    /// fallback is in use; reported once as `W_GPU_BACKEND_DOWNGRADED`.
    downgraded: bool,
    /// Exact simulated-screen size in logical points. With an E6 GPU strip this
    /// is smaller than the native client area; without one they are equal.
    screen: [f32; 2],
    /// Native client size when a GPU strip is attached (`None` otherwise).
    surface: Option<[f32; 2]>,
    collapsed: bool,
    /// Design mode is active; the strip window grows so the panel fits.
    strip_design: bool,
}

// Thread 0 owns the HWND/HDC/HGLRC for the whole session.
unsafe impl Send for WindowsBackend {}

impl WindowsBackend {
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
            sofuu_windows_create_window(
                title_c.as_ptr(),
                create_w,
                create_h,
                min_w,
                min_h,
                if config.decorations { 1 } else { 0 },
                on_native_event,
                (&*collector as *const EventCollector as *mut EventCollector).cast(),
            )
        };
        if win.is_null() {
            let msg = unsafe {
                let p = sofuu_windows_last_error();
                if p.is_null() {
                    "E_UI_NO_DISPLAY: failed to create a Win32 window".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(msg);
        }

        let want_vulkan = std::env::var("SOFUU_UI_BACKEND")
            .map(|v| v.eq_ignore_ascii_case("vulkan"))
            .unwrap_or(false);

        let mut presenter = None;
        let mut downgraded = false;
        if want_vulkan {
            let surface = NativeSurface {
                kind: SurfaceKind::Win32,
                display: unsafe { sofuu_windows_display_handle(win) },
                window: unsafe { sofuu_windows_window_handle(win) },
            };
            match unsafe { super::vulkan::VulkanRenderer::new(surface, atlas) } {
                Ok(vk) => presenter = Some(Presenter::Vulkan(vk)),
                Err(err) => {
                    eprintln!("sofuu-gpu: Vulkan unavailable ({err}); falling back to WGL");
                    downgraded = true;
                }
            }
        }

        let presenter = match presenter {
            Some(p) => p,
            None => {
                let renderer = match GlesRenderer::new(
                    |name| {
                        let c = CString::new(name).unwrap_or_default();
                        unsafe { sofuu_windows_get_proc_address(c.as_ptr()) }
                    },
                    atlas,
                    GlslFlavor::Desktop330,
                ) {
                    Ok(renderer) => renderer,
                    Err(err) => {
                        unsafe { sofuu_windows_destroy_window(win) };
                        return Err(err);
                    }
                };
                Presenter::Gles(renderer)
            }
        };

        let surface = gpu_strip.then_some([create_w, create_h]);
        if gpu_strip {
            unsafe {
                sofuu_windows_set_strip_width(win, crate::strip::STRIP_WIDTH);
            }
        }
        let mut backend = Self {
            win,
            collector,
            presenter: Some(presenter),
            downgraded,
            screen,
            surface,
            collapsed: false,
            strip_design,
        };
        let (_, _, scale) = backend.metrics();
        backend.collector.scale_factor = scale.max(1.0);
        Ok(backend)
    }
}

impl Drop for WindowsBackend {
    fn drop(&mut self) {
        unsafe { sofuu_windows_make_current(self.win) };
        drop(self.presenter.take());
        unsafe { sofuu_windows_destroy_window(self.win) };
        self.win = std::ptr::null_mut();
    }
}

impl NativeWindowBackend for WindowsBackend {
    fn metrics(&self) -> (f32, f32, f32) {
        let mut w = 1.0f32;
        let mut h = 1.0f32;
        let mut scale = 1.0f32;
        unsafe { sofuu_windows_get_metrics(self.win, &mut w, &mut h, &mut scale) };
        let scale = scale.max(1.0);
        if self.surface.is_some() {
            // The simulated screen stays exact; the native client area is bigger.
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
            sofuu_windows_poll_or_wait(self.win, if wait_forever { 1 } else { 0 }, timeout_sec)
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
                    // The shim reports the full client area; the engine viewport is
                    // the exact device screen. Keep the strip surface in sync with
                    // any compositor-initiated resize.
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
                if unsafe { sofuu_windows_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("WGL context lost".to_string()));
                }
                if unsafe { sofuu_windows_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "WGL context is not current".to_string(),
                    ));
                }
                renderer
                    .render(uniforms, dl)
                    .map_err(BackendError::classify)?;
                unsafe { sofuu_windows_swap_buffers(self.win) };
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
                if unsafe { sofuu_windows_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("WGL context lost".to_string()));
                }
                if unsafe { sofuu_windows_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "WGL context is not current".to_string(),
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
                if unsafe { sofuu_windows_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("WGL context lost".to_string()));
                }
                if unsafe { sofuu_windows_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "WGL context is not current".to_string(),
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
        unsafe { sofuu_windows_set_theme_dark(self.win, if dark { 1 } else { 0 }) };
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
        unsafe {
            sofuu_windows_set_client_size(self.win, w, h);
            sofuu_windows_set_strip_width(
                self.win,
                if collapsed {
                    crate::strip::STRIP_COLLAPSED
                } else {
                    crate::strip::STRIP_WIDTH
                },
            );
        }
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
            let _ = sofuu_windows_set_client_size(self.win, w, h);
        }
        self.surface = Some([w, h]);
        self.collector.scale_factor = self.metrics().2;
    }

    fn surface_size(&self) -> Option<[f32; 2]> {
        self.surface?;
        let mut w = 1.0f32;
        let mut h = 1.0f32;
        let mut scale = 1.0f32;
        unsafe { sofuu_windows_get_metrics(self.win, &mut w, &mut h, &mut scale) };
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
                if unsafe { sofuu_windows_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("WGL context lost".to_string()));
                }
                if unsafe { sofuu_windows_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "WGL context is not current".to_string(),
                    ));
                }
                renderer
                    .render_layers(surface, layers)
                    .map_err(BackendError::classify)?;
                unsafe { sofuu_windows_swap_buffers(self.win) };
                Ok(())
            }
            Presenter::Vulkan(vk) => vk
                .render_layers(surface, layers)
                .map_err(BackendError::classify),
        }
    }

    fn window_geometry(&self) -> Option<super::WindowGeometry> {
        let surface = self.surface?;
        let mut origin = [0.0f32; 2];
        let _ = unsafe { sofuu_windows_get_window_origin(self.win, origin.as_mut_ptr()) };
        let strip = crate::strip::chrome_rect_for(self.screen[0], surface[1], self.collapsed);
        let mut visible = [0.0f32; 4];
        let has_work_area =
            unsafe { sofuu_windows_get_work_area(self.win, visible.as_mut_ptr()) } != 0;
        let rect = |x: f32, y: f32, w: f32, h: f32| super::WindowRect::new(x, y, w, h);
        let window = rect(origin[0], origin[1], surface[0], surface[1]);
        Some(super::WindowGeometry {
            window,
            screen: rect(origin[0], origin[1], self.screen[0], self.screen[1]),
            strip: rect(
                origin[0] + strip[0],
                origin[1] + strip[1],
                strip[2],
                strip[3],
            ),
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
        let packed = crate::a11y::PackedTree::new(root);
        unsafe {
            sofuu_windows_a11y_update(
                self.win,
                packed.nodes().as_ptr(),
                packed.nodes().len() as i32,
            );
        }
    }

    fn take_a11y_actions(&mut self) -> Vec<[f32; 2]> {
        let mut out = Vec::new();
        let mut point = [0.0f32; 2];
        while unsafe { sofuu_windows_a11y_take_action(self.win, point.as_mut_ptr()) } != 0 {
            out.push(point);
        }
        out
    }

    fn backend_name(&self) -> &'static str {
        let Some(presenter) = self.presenter.as_ref() else {
            return "none";
        };
        match presenter {
            Presenter::Gles(_) => "gl",
            Presenter::Vulkan(_) => "vulkan",
        }
    }

    fn update_images(
        &mut self,
        atlas: &sofuu_ui::images::ImageAtlas,
    ) -> Result<(), BackendError> {
        let Some(presenter) = self.presenter.as_mut() else {
            return Err(BackendError::AtlasUploadFailed(
                "Windows presenter is not initialized".into(),
            ));
        };
        match presenter {
            Presenter::Gles(renderer) => {
                if unsafe { sofuu_windows_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "WGL make_current failed".into(),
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
            Presenter::Gles(_) => unsafe { sofuu_windows_context_lost(self.win) != 0 },
            Presenter::Vulkan(vk) => vk.context_lost(),
        }
    }

    fn recover_context(&mut self) {
        let Some(presenter) = self.presenter.as_mut() else {
            return;
        };
        match presenter {
            Presenter::Gles(renderer) => {
                let recreated = unsafe { sofuu_windows_recover(self.win) != 0 };
                if recreated {
                    if unsafe { sofuu_windows_make_current(self.win) } == 0 {
                        super::log_diagnostic(
                            &BackendError::DeviceLost(
                                "WGL make_current failed after context recovery".to_string(),
                            )
                            .to_diagnostic(),
                        );
                    } else if let Err(msg) = renderer.rebuild_after_loss() {
                        super::log_diagnostic(&BackendError::classify(msg).to_diagnostic());
                    }
                }
            }
            Presenter::Vulkan(vk) => vk.recover_context(),
        }
    }
}

pub fn wake_main_loop() {
    unsafe { sofuu_windows_wake() };
}

impl super::StripHost for WindowsBackend {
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
