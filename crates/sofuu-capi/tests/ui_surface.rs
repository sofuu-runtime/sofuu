//! Mode B (direct GPU surface) C-ABI lifecycle tests.
//!
//! On hosts without a GPU surface these tests exercise the argument/lifecycle
//! contract that never needs a live device: NULL-session rejection, the
//! unattached error code, idempotent detach, backend/OS mismatch handling and
//! the fact that Mode A (`sofuu_ui_poll_draw_list`) keeps working while the
//! optional `ui-surface` feature is compiled in or out.
//!
//! The live Metal/EGL attach + frame path is covered by the backend smoke
//! tests in `sofuu-gpu` where a device/context can be created.

use std::ffi::c_char;
use std::ptr;

use sofuu_capi::ui::{
    sofuu_ui_poll_draw_list, sofuu_ui_session_free, sofuu_ui_session_new,
    sofuu_ui_surface_attach_egl, sofuu_ui_surface_attach_metal, sofuu_ui_surface_detach,
    sofuu_ui_surface_render, SofuuUiDrawList,
};

const OK: i32 = 0;
const ERR_INVALID_ARG: i32 = -1;
const ERR_NOT_IMPL: i32 = -2;

fn new_session() -> *mut sofuu_capi::ui::SofuuUiSession {
    unsafe {
        let ui = sofuu_ui_session_new(ptr::null(), ptr::null_mut());
        assert!(!ui.is_null(), "session creation must succeed");
        ui
    }
}

#[test]
fn null_session_is_invalid_argument() {
    unsafe {
        assert_eq!(
            sofuu_ui_surface_attach_metal(ptr::null_mut(), ptr::null_mut(), ptr::null_mut()),
            ERR_INVALID_ARG
        );
        assert_eq!(
            sofuu_ui_surface_attach_egl(
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut()
            ),
            ERR_INVALID_ARG
        );
        assert_eq!(
            sofuu_ui_surface_render(ptr::null_mut(), 0.016, 800, 600, 1.0),
            ERR_INVALID_ARG
        );
        assert_eq!(sofuu_ui_surface_detach(ptr::null_mut()), ERR_INVALID_ARG);
    }
}

#[cfg(not(feature = "ui-surface"))]
#[test]
fn surface_entry_points_are_not_impl_without_feature() {
    unsafe {
        let ui = new_session();
        // The stable ABI surface detection contract: every Mode B entry point
        // answers SOFUU_ERR_NOT_IMPL when the optional backend is compiled out.
        assert_eq!(
            sofuu_ui_surface_attach_metal(ui, 1 as *mut _, 1 as *mut _),
            ERR_NOT_IMPL
        );
        assert_eq!(
            sofuu_ui_surface_attach_egl(ui, 1 as *mut _, 1 as *mut _, 1 as *mut _),
            ERR_NOT_IMPL
        );
        assert_eq!(
            sofuu_ui_surface_render(ui, 0.016, 800, 600, 1.0),
            ERR_NOT_IMPL
        );
        assert_eq!(sofuu_ui_surface_detach(ui), ERR_NOT_IMPL);
        // ... and Mode A is unaffected.
        let mut dl = SofuuUiDrawList::default();
        assert_eq!(
            sofuu_ui_poll_draw_list(ui, 0.016, 800.0, 600.0, 1.0, &mut dl),
            OK
        );
        sofuu_ui_session_free(ui);
    }
}

#[cfg(feature = "ui-surface")]
#[test]
fn unattached_surface_is_invalid_arg_and_detach_is_idempotent() {
    unsafe {
        let ui = new_session();

        // Rendering before any attach is an argument error, not a crash.
        assert_eq!(
            sofuu_ui_surface_render(ui, 0.016, 800, 600, 2.0),
            ERR_INVALID_ARG
        );
        // Detach is always safe/idempotent, including when nothing is attached.
        assert_eq!(sofuu_ui_surface_detach(ui), OK);
        assert_eq!(sofuu_ui_surface_detach(ui), OK);
        assert_eq!(
            sofuu_ui_surface_render(ui, 0.016, 800, 600, 2.0),
            ERR_INVALID_ARG
        );

        // NULL device/layer arguments are rejected before any GPU work.
        assert_eq!(
            sofuu_ui_surface_attach_metal(ui, ptr::null_mut(), ptr::null_mut()),
            ERR_INVALID_ARG
        );
        assert_eq!(
            sofuu_ui_surface_render(ui, 0.016, 800, 600, 2.0),
            ERR_INVALID_ARG
        );

        // Attaching a backend that does not match this OS is a clean NOT_IMPL.
        #[cfg(target_os = "macos")]
        assert_eq!(
            sofuu_ui_surface_attach_egl(
                ui,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut()
            ),
            ERR_NOT_IMPL
        );

        // Mode A still works after the Mode B lifecycle calls.
        let mut dl = SofuuUiDrawList::default();
        assert_eq!(
            sofuu_ui_poll_draw_list(ui, 0.016, 800.0, 600.0, 2.0, &mut dl),
            OK
        );
        assert_eq!(dl.uniforms.viewport_size, [800.0, 600.0]);
        assert_eq!(dl.uniforms.scale_factor, 2.0);

        sofuu_ui_session_free(ui);
    }
}

#[cfg(all(feature = "ui-surface", target_os = "macos"))]
#[test]
fn metal_attach_with_null_handles_keeps_session_mode_a_usable() {
    unsafe {
        let ui = new_session();
        let mut dl = SofuuUiDrawList::default();
        assert_eq!(
            sofuu_ui_poll_draw_list(ui, 0.016, 640.0, 480.0, 1.0, &mut dl),
            OK
        );
        assert_eq!(
            sofuu_ui_surface_attach_metal(ui, ptr::null_mut(), ptr::null_mut()),
            ERR_INVALID_ARG
        );
        assert_eq!(sofuu_ui_surface_detach(ui), OK);
        assert_eq!(
            sofuu_ui_poll_draw_list(ui, 0.016, 640.0, 480.0, 1.0, &mut dl),
            OK
        );
        assert_eq!(dl.uniforms.viewport_size, [640.0, 480.0]);
        sofuu_ui_session_free(ui);
    }
}

/// The session's wake callback must not be required for Mode B; a session
/// without a wake cb can be attached/detached without touching a runtime.
#[cfg(feature = "ui-surface")]
#[test]
fn detach_after_free_of_other_session_is_isolated() {
    unsafe {
        let a = new_session();
        let b = new_session();
        assert_eq!(sofuu_ui_surface_detach(a), OK);
        assert_eq!(sofuu_ui_surface_detach(b), OK);
        sofuu_ui_session_free(a);
        // Freeing session A must not invalidate B's surface state.
        assert_eq!(sofuu_ui_surface_detach(b), OK);
        sofuu_ui_session_free(b);
    }
}

#[allow(dead_code)]
fn _assert_error_codes_type(_e: &c_char) {}

/// Minimal Objective-C/Metal bindings for a live host-owned `CAMetalLayer`.
/// The layer is standalone (not attached to an `NSView`/`NSWindow`), which is
/// exactly the host-owned "surface" contract Mode B is meant to serve.
#[cfg(all(feature = "ui-surface", target_os = "macos"))]
mod metal_live {
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CGSize {
        pub width: f64,
        pub height: f64,
    }

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend();
    }

    // `objc_msgSend` is a trampoline with no single C prototype; each call
    // site transmutes it to the exact receiver/selector/argument signature.
    unsafe fn msg_send_0(receiver: *mut c_void, selector: *mut c_void) -> *mut c_void {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            std::mem::transmute(objc_msgSend as *const ());
        f(receiver, selector)
    }

    unsafe fn msg_send_id(receiver: *mut c_void, selector: *mut c_void, arg: *mut c_void) {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
            std::mem::transmute(objc_msgSend as *const ());
        f(receiver, selector, arg);
    }

    unsafe fn msg_send_size(receiver: *mut c_void, selector: *mut c_void, arg: CGSize) {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, CGSize) =
            std::mem::transmute(objc_msgSend as *const ());
        f(receiver, selector, arg);
    }

    unsafe fn msg_send_u64(receiver: *mut c_void, selector: *mut c_void, arg: u64) {
        let f: unsafe extern "C" fn(*mut c_void, *mut c_void, u64) =
            std::mem::transmute(objc_msgSend as *const ());
        f(receiver, selector, arg);
    }

    fn sel(name: &[u8]) -> *mut c_void {
        debug_assert!(name.ends_with(b"\0"));
        unsafe { sel_registerName(name.as_ptr().cast::<c_char>()) }
    }

    pub unsafe fn system_default_device() -> *mut c_void {
        MTLCreateSystemDefaultDevice()
    }

    /// Allocate and configure a standalone `CAMetalLayer` for `device`.
    pub unsafe fn new_metal_layer(device: *mut c_void, width: f64, height: f64) -> *mut c_void {
        let cls = objc_getClass(b"CAMetalLayer\0".as_ptr().cast::<c_char>());
        assert!(!cls.is_null(), "CAMetalLayer class not found");
        let layer = msg_send_0(cls, sel(b"alloc\0"));
        let layer = msg_send_0(layer, sel(b"init\0"));
        assert!(!layer.is_null(), "CAMetalLayer init returned nil");
        msg_send_id(layer, sel(b"setDevice:\0"), device);
        // MTLPixelFormatBGRA8Unorm = 80, the pipeline color-attachment format.
        msg_send_u64(layer, sel(b"setPixelFormat:\0"), 80);
        msg_send_size(layer, sel(b"setDrawableSize:\0"), CGSize { width, height });
        layer
    }

    pub unsafe fn release(obj: *mut c_void) {
        msg_send_0(obj, sel(b"release\0"));
    }
}

/// A live Mode B Metal frame: create a real `MTLDevice` + `CAMetalLayer` (no
/// NSWindow and no AppKit run loop), attach it through the C ABI, render and
/// present one frame, then detach and confirm the session is unattached again.
#[cfg(all(feature = "ui-surface", target_os = "macos"))]
#[test]
fn live_metal_layer_attach_render_detach() {
    unsafe {
        let device = metal_live::system_default_device();
        if device.is_null() {
            eprintln!("skipping live Metal test: no system-default MTLDevice");
            return;
        }
        let layer = metal_live::new_metal_layer(device, 640.0, 480.0);
        let ui = new_session();

        assert_eq!(
            sofuu_ui_surface_attach_metal(ui, device, layer),
            OK,
            "attach must accept a live MTLDevice + CAMetalLayer"
        );

        // One complete frame through the C ABI: tick the UI, upload the atlas,
        // acquire a drawable from the host-owned layer and present it.
        assert_eq!(
            sofuu_ui_surface_render(ui, 0.016, 640, 480, 1.0),
            OK,
            "live Metal surface render must succeed"
        );
        // A second frame exercises the steady-state atlas-unchanged path.
        assert_eq!(sofuu_ui_surface_render(ui, 0.016, 640, 480, 1.0), OK);

        assert_eq!(sofuu_ui_surface_detach(ui), OK);
        assert_eq!(
            sofuu_ui_surface_render(ui, 0.016, 640, 480, 1.0),
            ERR_INVALID_ARG,
            "detach must leave the session unattached"
        );

        sofuu_ui_session_free(ui);
        metal_live::release(layer);
    }
}
