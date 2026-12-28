//! Android backend: host-attached `ANativeWindow` + EGL/GLES 3.0.
//!
//! The Android host (Java/Kotlin `SurfaceView`, GameActivity, or `sofuu-android` Mode B) owns
//! the surface and forwards lifecycle/input through the additive FFI at the bottom of this file:
//!
//! ```c
//! sofuu_ui_android_attach_surface(window, width, height, scale);
//! sofuu_ui_run_json(...);                        // Thread 0, GLES surface
//! sofuu_ui_android_push_motion(action, x, y);    // from the Android UI thread
//! sofuu_ui_android_push_text("hello");
//! ```
//!
//! EGL surface loss (rotation, app background/foreground) rebuilds only the swapchain; the
//! `UiEngine` scene, springs and scroll offsets survive.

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
struct SofuuAndroidWindow {
    _unused: [u8; 0],
}

type EventCb = extern "C" fn(*mut c_void, u32, f32, f32, f32, f32, u32);

extern "C" {
    fn sofuu_android_attach_window(native_window: *mut c_void, width: f32, height: f32, scale: f32);
    fn sofuu_android_surface_changed(
        native_window: *mut c_void,
        width: f32,
        height: f32,
        scale: f32,
    );
    fn sofuu_android_create_window(
        title_utf8: *const libc::c_char,
        width: f32,
        height: f32,
        min_w: f32,
        min_h: f32,
        cb: EventCb,
        user_ctx: *mut c_void,
    ) -> *mut SofuuAndroidWindow;
    fn sofuu_android_destroy_window(win: *mut SofuuAndroidWindow);
    fn sofuu_android_get_metrics(
        win: *mut SofuuAndroidWindow,
        out_w: *mut f32,
        out_h: *mut f32,
        out_scale: *mut f32,
    );
    fn sofuu_android_poll_or_wait(
        win: *mut SofuuAndroidWindow,
        wait_forever: libc::c_int,
        timeout_sec: f64,
    ) -> libc::c_int;
    fn sofuu_android_make_current(win: *mut SofuuAndroidWindow) -> libc::c_int;
    fn sofuu_android_swap_buffers(win: *mut SofuuAndroidWindow);
    fn sofuu_android_get_proc_address(name: *const libc::c_char) -> *mut c_void;
    fn sofuu_android_wake();
    fn sofuu_android_push_motion(action: libc::c_int, x: f32, y: f32);
    fn sofuu_android_push_motion_id(action: libc::c_int, pointer_id: libc::c_int, x: f32, y: f32);
    fn sofuu_android_attach_input_queue(queue: *mut c_void) -> libc::c_int;
    fn sofuu_android_pump_input_queue() -> libc::c_int;
    fn sofuu_android_push_scroll(x: f32, y: f32, dx: f32, dy: f32);
    fn sofuu_android_push_key(keycode: libc::c_int, modifiers: libc::c_int);
    fn sofuu_android_push_text(utf8: *const libc::c_char);
    fn sofuu_android_push_close();
    fn sofuu_android_context_lost(win: *mut SofuuAndroidWindow) -> libc::c_int;
    fn sofuu_android_recover(win: *mut SofuuAndroidWindow) -> libc::c_int;
    fn sofuu_android_window_handle(win: *mut SofuuAndroidWindow) -> *mut c_void;
    fn sofuu_android_window_generation(win: *mut SofuuAndroidWindow) -> u64;
    fn sofuu_android_last_error() -> *const libc::c_char;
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
        // Pointer ids ride in the high 24 bits of `u`; the low byte is the
        // mouse button. `sofuu_android_push_motion` passes id 0, so every
        // legacy JNI host keeps the single-pointer contract.
        EV_POINTER_MOVE => state.raw_events.push(InputEvent::PointerMove {
            x,
            y,
            pointer_id: u >> 8,
        }),
        EV_POINTER_DOWN => state.raw_events.push(InputEvent::PointerDown {
            x,
            y,
            button: (u & 0xff) as u8,
            modifiers: 0,
            pointer_id: u >> 8,
        }),
        EV_POINTER_UP => state.raw_events.push(InputEvent::PointerUp {
            x,
            y,
            button: (u & 0xff) as u8,
            pointer_id: u >> 8,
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

pub struct AndroidBackend {
    win: *mut SofuuAndroidWindow,
    collector: Box<EventCollector>,
    presenter: Option<Presenter>,
    /// Set when a requested Vulkan presenter failed to initialize and the GL/GLES
    /// fallback is in use; reported once as `W_GPU_BACKEND_DOWNGRADED`.
    downgraded: bool,
    /// Host attach generation the current `VkSurfaceKHR` was created from.
    vulkan_generation: u64,
}

unsafe impl Send for AndroidBackend {}

impl AndroidBackend {
    pub fn new(config: &WindowConfig, atlas: &GlyphAtlas) -> Result<Self, String> {
        let title_c = CString::new(config.title.as_str()).unwrap_or_else(|_| c"Sofuu".to_owned());
        let collector = Box::new(EventCollector {
            raw_events: Vec::with_capacity(32),
            scale_factor: 1.0,
            closed: false,
        });
        let win = unsafe {
            sofuu_android_create_window(
                title_c.as_ptr(),
                config.width,
                config.height,
                config.min_width,
                config.min_height,
                on_native_event,
                (&*collector as *const EventCollector as *mut EventCollector).cast(),
            )
        };
        if win.is_null() {
            let msg = unsafe {
                let p = sofuu_android_last_error();
                if p.is_null() {
                    "E_UI_NO_DISPLAY: no Android surface attached".to_string()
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
                kind: SurfaceKind::Android,
                display: std::ptr::null_mut(),
                window: unsafe { sofuu_android_window_handle(win) },
            };
            match unsafe { super::vulkan::VulkanRenderer::new(surface, atlas) } {
                Ok(vk) => presenter = Some(Presenter::Vulkan(vk)),
                Err(err) => {
                    eprintln!("sofuu-gpu: Vulkan unavailable ({err}); falling back to GLES");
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
                        unsafe { sofuu_android_get_proc_address(c.as_ptr()) }
                    },
                    atlas,
                    GlslFlavor::Es300,
                ) {
                    Ok(renderer) => renderer,
                    Err(err) => {
                        unsafe { sofuu_android_destroy_window(win) };
                        return Err(err);
                    }
                };
                Presenter::Gles(renderer)
            }
        };

        let vulkan_generation = if matches!(presenter, Presenter::Vulkan(_)) {
            unsafe { sofuu_android_window_generation(win) }
        } else {
            0
        };
        let mut backend = Self {
            win,
            collector,
            presenter: Some(presenter),
            downgraded,
            vulkan_generation,
        };
        let (_, _, scale) = backend.metrics();
        backend.collector.scale_factor = scale.max(1.0);
        Ok(backend)
    }
}

impl Drop for AndroidBackend {
    fn drop(&mut self) {
        unsafe { sofuu_android_make_current(self.win) };
        drop(self.presenter.take());
        unsafe { sofuu_android_destroy_window(self.win) };
        self.win = std::ptr::null_mut();
    }
}

impl NativeWindowBackend for AndroidBackend {
    fn metrics(&self) -> (f32, f32, f32) {
        let mut w = 1.0f32;
        let mut h = 1.0f32;
        let mut scale = 1.0f32;
        unsafe { sofuu_android_get_metrics(self.win, &mut w, &mut h, &mut scale) };
        (w.max(1.0), h.max(1.0), scale.max(1.0))
    }

    fn poll_or_wait(
        &mut self,
        wait_forever: bool,
        timeout_sec: f64,
        out_events: &mut Vec<InputEvent>,
    ) -> bool {
        let alive = unsafe {
            sofuu_android_poll_or_wait(self.win, if wait_forever { 1 } else { 0 }, timeout_sec)
        };
        for ev in self.collector.raw_events.drain(..) {
            if let InputEvent::Resize { scale_factor, .. } = &ev {
                self.collector.scale_factor = (*scale_factor).max(1.0);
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
                if unsafe { sofuu_android_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("EGL context lost".to_string()));
                }
                if unsafe { sofuu_android_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost(
                        "EGL context is not current".to_string(),
                    ));
                }
                renderer
                    .render(uniforms, dl)
                    .map_err(BackendError::classify)?;
                unsafe { sofuu_android_swap_buffers(self.win) };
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
                if unsafe { sofuu_android_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("EGL context lost".to_string()));
                }
                if unsafe { sofuu_android_make_current(self.win) } == 0 {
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
                if unsafe { sofuu_android_context_lost(self.win) } != 0 {
                    return Err(BackendError::DeviceLost("EGL context lost".to_string()));
                }
                if unsafe { sofuu_android_make_current(self.win) } == 0 {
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

    fn backend_name(&self) -> &'static str {
        let Some(presenter) = self.presenter.as_ref() else {
            return "none";
        };
        match presenter {
            Presenter::Gles(_) => "gles",
            Presenter::Vulkan(_) => "vulkan",
        }
    }

    fn update_images(
        &mut self,
        atlas: &sofuu_ui::images::ImageAtlas,
    ) -> Result<(), BackendError> {
        let Some(presenter) = self.presenter.as_mut() else {
            return Err(BackendError::AtlasUploadFailed(
                "Android presenter is not initialized".into(),
            ));
        };
        match presenter {
            Presenter::Gles(renderer) => {
                if unsafe { sofuu_android_make_current(self.win) } == 0 {
                    return Err(BackendError::DeviceLost("EGL make_current failed".into()));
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
            Presenter::Gles(_) => unsafe { sofuu_android_context_lost(self.win) != 0 },
            Presenter::Vulkan(vk) => {
                // A host `attach_window` (rotation/new SurfaceView) changes the native window
                // before the old VkSurface is destroyed; recover before rendering into it.
                // A NULL window means the host backgrounded the app: keep the old swapchain
                // instead of recreating a surface we cannot use yet.
                let window = unsafe { sofuu_android_window_handle(self.win) };
                let generation = unsafe { sofuu_android_window_generation(self.win) };
                vk.context_lost() || (!window.is_null() && generation != self.vulkan_generation)
            }
        }
    }

    fn recover_context(&mut self) {
        let Some(presenter) = self.presenter.as_mut() else {
            return;
        };
        match presenter {
            Presenter::Gles(renderer) => {
                let recreated = unsafe { sofuu_android_recover(self.win) != 0 };
                let current = unsafe { sofuu_android_make_current(self.win) != 0 };
                if !current {
                    super::log_diagnostic(
                        &BackendError::DeviceLost(
                            "EGL make_current failed after context recovery".to_string(),
                        )
                        .to_diagnostic(),
                    );
                } else if recreated {
                    if let Err(msg) = renderer.rebuild_after_loss() {
                        super::log_diagnostic(&BackendError::classify(msg).to_diagnostic());
                    }
                }
            }
            Presenter::Vulkan(vk) => {
                let window = unsafe { sofuu_android_window_handle(self.win) };
                if window.is_null() {
                    // Backgrounded: wait for the host to attach a real ANativeWindow.
                    return;
                }
                let generation = unsafe { sofuu_android_window_generation(self.win) };
                if generation != self.vulkan_generation {
                    // Rotation / SurfaceView recreation invalidates the old VkSurfaceKHR.
                    let surface = super::vulkan::NativeSurface {
                        kind: super::vulkan::SurfaceKind::Android,
                        display: std::ptr::null_mut(),
                        window,
                    };
                    match unsafe { vk.recreate_surface(surface) } {
                        Ok(()) => self.vulkan_generation = generation,
                        Err(err) => eprintln!("sofuu-gpu: Vulkan surface recreation failed: {err}"),
                    }
                } else {
                    vk.recover_context();
                }
            }
        }
    }
}

pub fn wake_main_loop() {
    unsafe { sofuu_android_wake() };
}

// ── Additive host FFI (Java/Kotlin or Mode B native glue) ─────────────────────────────────
/// Attach the host's `ANativeWindow`. `width`/`height` are logical (dp) units and `scale` is
/// the display density; the native surface must be `width * scale` by `height * scale` physical
/// pixels (the host's surface size).
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_attach_surface(
    native_window: *mut c_void,
    width: f32,
    height: f32,
    scale: f32,
) {
    sofuu_android_attach_window(native_window, width, height, scale);
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_surface_changed(
    native_window: *mut c_void,
    width: f32,
    height: f32,
    scale: f32,
) {
    sofuu_android_surface_changed(native_window, width, height, scale);
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_push_motion(action: libc::c_int, x: f32, y: f32) {
    sofuu_android_push_motion(action, x, y);
}

/// Multi-touch variant of [`sofuu_ui_android_push_motion`]. `pointer_id` is the
/// Android `MotionEvent` pointer id; `action` uses the same 0=down, 1=up,
/// 2=move encoding. Ten concurrent contacts are tracked by `PointerTracker`.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_push_motion_id(
    action: libc::c_int,
    pointer_id: libc::c_int,
    x: f32,
    y: f32,
) {
    sofuu_android_push_motion_id(action, pointer_id, x, y);
}

/// Attach a standalone-NDK `AInputQueue` (NativeActivity hosts). The host
/// either lets the engine drain it on `poll_or_wait` or calls
/// [`sofuu_ui_android_pump_input_queue`] from its own input thread.
#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_attach_input_queue(queue: *mut c_void) -> libc::c_int {
    sofuu_android_attach_input_queue(queue)
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_pump_input_queue() -> libc::c_int {
    sofuu_android_pump_input_queue()
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_push_scroll(x: f32, y: f32, dx: f32, dy: f32) {
    sofuu_android_push_scroll(x, y, dx, dy);
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_push_key(keycode: libc::c_int, modifiers: libc::c_int) {
    sofuu_android_push_key(keycode, modifiers);
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_push_text(utf8: *const libc::c_char) {
    sofuu_android_push_text(utf8);
}

#[no_mangle]
pub unsafe extern "C" fn sofuu_ui_android_push_close() {
    sofuu_android_push_close();
}
