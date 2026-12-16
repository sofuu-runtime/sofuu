//! Optional GPU offscreen capture (E2b).
//!
//! `sofuu-emu` never links `sofuu-gpu`; it loads `libsofuu_gpu` at runtime and
//! calls the stable `sofuu_gpu_offscreen_*` C ABI. When the library or a GPU
//! backend is unavailable the caller keeps the software rasterizer and reports
//! `renderer: "software"` honestly.

use std::ffi::{c_void, CString};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use sofuu_ui::{DrawList, FrameUniforms, GlyphAtlas};

use crate::image::PixelBuf;

type CreateFn = unsafe extern "C" fn() -> *mut c_void;
type CreateWithFn = unsafe extern "C" fn(*const std::ffi::c_char) -> *mut c_void;
type BackendFn = unsafe extern "C" fn(*mut c_void) -> *const std::ffi::c_char;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type RenderFn = unsafe extern "C" fn(
    handle: *mut c_void,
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
    sprites: *const c_void,
    sprites_count: u32,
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
) -> i64;

struct GpuLib {
    #[cfg(any(unix, windows))]
    handle: *mut c_void,
    create: CreateFn,
    /// Optional backend-selecting constructor (`auto|metal|egl|wgl|vulkan`).
    create_with: Option<CreateWithFn>,
    /// Optional actual-backend name for requested-vs-actual metadata.
    backend_name: Option<BackendFn>,
    render: RenderFn,
    destroy: DestroyFn,
}

// The library handle and function pointers are process-wide and immutable.
unsafe impl Send for GpuLib {}

impl Drop for GpuLib {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
        }
        #[cfg(windows)]
        if !self.handle.is_null() {
            unsafe { FreeLibrary(self.handle) };
        }
    }
}

struct GpuRenderer {
    lib: GpuLib,
    handle: *mut c_void,
    /// Backend that actually produced the pixels (`metal`, `egl`, `wgl`, `vulkan`).
    actual: &'static str,
}

unsafe impl Send for GpuRenderer {}

impl Drop for GpuRenderer {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.lib.destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

static GPU: OnceLock<Mutex<Option<GpuRenderer>>> = OnceLock::new();

/// Requested renderer from `SOFUU_EMU_RENDERER`.
///
/// `auto` (the default) keeps the platform default with a software fallback.
/// An explicit backend name must either run that backend or fail loudly;
/// silently rendering with another backend would make capture metadata lie.
pub fn requested() -> &'static str {
    match std::env::var("SOFUU_EMU_RENDERER")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "software" | "cpu" => "software",
        "metal" => "metal",
        "egl" => "egl",
        "wgl" => "wgl",
        "vulkan" => "vulkan",
        _ => "auto",
    }
}

fn static_backend(name: &str) -> &'static str {
    match name {
        "metal" => "metal",
        "egl" => "egl",
        "wgl" => "wgl",
        "vulkan" => "vulkan",
        _ => "gpu",
    }
}

fn lib_filename() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "libsofuu_gpu.dylib"
    }
    #[cfg(target_os = "windows")]
    {
        "sofuu_gpu.dll"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "libsofuu_gpu.so"
    }
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(p) = std::env::var("SOFUU_GPU_LIB") {
        let p = p.trim();
        if !p.is_empty() {
            paths.push(PathBuf::from(p));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            paths.push(dir.join(lib_filename()));
            paths.push(dir.join("lib").join(lib_filename()));
            if let Some(parent) = dir.parent() {
                paths.push(parent.join("release").join(lib_filename()));
                paths.push(parent.join("debug").join(lib_filename()));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        paths.push(cwd.join(lib_filename()));
        paths.push(cwd.join("target/release").join(lib_filename()));
        paths.push(cwd.join("target/debug").join(lib_filename()));
    }
    if let Ok(home) = std::env::var("HOME") {
        paths.push(PathBuf::from(home).join(".sofuu/lib").join(lib_filename()));
    }
    paths
}

#[cfg(unix)]
fn load_lib() -> Option<GpuLib> {
    for path in candidate_paths() {
        if !path.exists() {
            continue;
        }
        let Ok(cpath) = CString::new(path.to_string_lossy().as_bytes()) else {
            continue;
        };
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            continue;
        }
        unsafe fn sym<T: Copy>(handle: *mut c_void, name: &CString) -> Option<T> {
            let p = libc::dlsym(handle, name.as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute_copy(&p))
            }
        }
        let create = unsafe { sym::<CreateFn>(handle, &CString::new("sofuu_gpu_offscreen_create").ok()?) };
        let create_with = unsafe { sym::<CreateWithFn>(handle, &CString::new("sofuu_gpu_offscreen_create_with").ok()?) };
        let backend_name = unsafe { sym::<BackendFn>(handle, &CString::new("sofuu_gpu_offscreen_backend").ok()?) };
        let render = unsafe { sym::<RenderFn>(handle, &CString::new("sofuu_gpu_offscreen_render").ok()?) };
        let destroy = unsafe { sym::<DestroyFn>(handle, &CString::new("sofuu_gpu_offscreen_destroy").ok()?) };
        match (create, render, destroy) {
            (Some(create), Some(render), Some(destroy)) => {
                return Some(GpuLib {
                    handle,
                    create,
                    create_with,
                    backend_name,
                    render,
                    destroy,
                });
            }
            _ => unsafe {
                libc::dlclose(handle);
            },
        }
    }
    None
}

#[cfg(windows)]
extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: *mut c_void) -> i32;
}

#[cfg(windows)]
fn load_lib() -> Option<GpuLib> {
    use std::os::windows::ffi::OsStrExt;

    unsafe fn sym<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
        let mut cname = Vec::with_capacity(name.len() + 1);
        cname.extend_from_slice(name.as_bytes());
        cname.push(0);
        let p = unsafe { GetProcAddress(handle, cname.as_ptr()) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&p) })
        }
    }

    for path in candidate_paths() {
        if !path.exists() {
            continue;
        }
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            continue;
        }
        let create = unsafe { sym::<CreateFn>(handle, "sofuu_gpu_offscreen_create") };
        let create_with = unsafe { sym::<CreateWithFn>(handle, "sofuu_gpu_offscreen_create_with") };
        let backend_name = unsafe { sym::<BackendFn>(handle, "sofuu_gpu_offscreen_backend") };
        let render = unsafe { sym::<RenderFn>(handle, "sofuu_gpu_offscreen_render") };
        let destroy = unsafe { sym::<DestroyFn>(handle, "sofuu_gpu_offscreen_destroy") };
        match (create, render, destroy) {
            (Some(create), Some(render), Some(destroy)) => {
                return Some(GpuLib {
                    handle,
                    create,
                    create_with,
                    backend_name,
                    render,
                    destroy,
                });
            }
            _ => unsafe {
                FreeLibrary(handle);
            },
        }
    }
    None
}

#[cfg(not(any(unix, windows)))]
fn load_lib() -> Option<GpuLib> {
    None
}

fn default_backend() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "metal"
    }
    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
    {
        "egl"
    }
    #[cfg(target_os = "windows")]
    {
        "wgl"
    }
    #[cfg(not(any(
        target_os = "macos",
        target_os = "linux",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "windows"
    )))]
    {
        "software"
    }
}

fn renderer(
    requested: &'static str,
) -> Option<std::sync::MutexGuard<'static, Option<GpuRenderer>>> {
    let cell = GPU.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().ok()?;
    if guard.is_none() {
        let lib = load_lib()?;
        let handle = match lib.create_with {
            Some(create_with) if requested != "auto" => {
                let name = CString::new(requested).ok()?;
                unsafe { create_with(name.as_ptr()) }
            }
            _ => unsafe { (lib.create)() },
        };
        if handle.is_null() {
            return None;
        }
        let actual_name = lib.backend_name.map(|f| unsafe {
            let p = f(handle);
            if p.is_null() {
                None
            } else {
                Some(std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned())
            }
        });
        let actual = static_backend(
            actual_name
                .flatten()
                .as_deref()
                .unwrap_or(if requested == "auto" {
                    default_backend()
                } else {
                    requested
                }),
        );
        *guard = Some(GpuRenderer {
            lib,
            handle,
            actual,
        });
    }
    Some(guard)
}

/// Render `dl` with the GPU offscreen backend.
///
/// `Ok(None)` means the deterministic software rasterizer should run (auto
/// mode with no GPU). An explicit `SOFUU_EMU_RENDERER=metal|egl|wgl|vulkan`
/// that cannot run returns `Err`, so a requested backend never silently
/// degrades to a different one.
#[allow(clippy::type_complexity)]
pub fn render(
    dl: &DrawList,
    atlas: &GlyphAtlas,
    logical: [f32; 2],
    scale: f32,
) -> Result<Option<(PixelBuf, f64, &'static str)>, String> {
    let requested = requested();
    if requested == "software" {
        return Ok(None);
    }
    let width = (logical[0] * scale).round().max(1.0) as u32;
    let height = (logical[1] * scale).round().max(1.0) as u32;
    let uniforms = FrameUniforms {
        viewport_size: logical,
        atlas_size: [atlas.width as f32, atlas.height as f32],
        scale_factor: scale,
        time_sec: 0.0,
        _pad: [0.0; 2],
    };
    let mut guard = match renderer(requested) {
        Some(g) => g,
        None if requested == "auto" => return Ok(None),
        None => {
            return Err(format!(
                "E_UI_NO_GPU: requested renderer '{requested}' is unavailable on this host"
            ))
        }
    };
    let r = match guard.as_mut() {
        Some(r) => r,
        None if requested == "auto" => return Ok(None),
        None => {
            return Err(format!(
                "E_UI_NO_GPU: requested renderer '{requested}' has no live context"
            ))
        }
    };
    let actual = r.actual;
    let mut out = PixelBuf::zeroed(width as usize * height as usize * 4);
    let start = std::time::Instant::now();
    let rc = unsafe {
        (r.lib.render)(
            r.handle,
            width,
            height,
            &uniforms,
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
            out.as_mut_ptr() as *mut u8,
            out.len(),
        )
    };
    if rc != 0 {
        if requested == "auto" {
            return Ok(None);
        }
        return Err(format!(
            "E_UI_OFFSCREEN_RENDER: requested renderer '{requested}' returned {rc}"
        ));
    }
    Ok(Some((
        out,
        start.elapsed().as_secs_f64() * 1000.0,
        actual,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sofuu_ui::draw::QuadInstance;

    #[test]
    fn gpu_matches_software_within_aa_tolerance() {
        let atlas = GlyphAtlas::builtin();
        let mut dl = DrawList::new();
        dl.reset([120.0, 80.0]);
        dl.push_quad(QuadInstance {
            rect: [0.0, 0.0, 120.0, 80.0],
            color_top: 0xFFFFFFFF,
            color_bottom: 0xFFFFFFFF,
            ..Default::default()
        });
        dl.push_quad(QuadInstance {
            rect: [8.0, 8.0, 104.0, 64.0],
            radii: [12.0; 4],
            color_top: 0x3366FFFF,
            color_bottom: 0x3366FFFF,
            ..Default::default()
        });
        let gpu = match render(&dl, &atlas, [120.0, 80.0], 2.0) {
            Ok(Some((pixels, _ms, _renderer))) => pixels,
            // no GPU library on this machine — software fallback is the contract
            Ok(None) => return,
            Err(err) => panic!("GPU render failed: {err}"),
        };
        let (sw, _) = crate::raster::rasterize(
            &dl,
            &atlas,
            [120.0, 80.0],
            2.0,
            [255, 255, 255, 255],
        );
        assert_eq!(gpu.len(), sw.pixels.len());
        let total: u64 = gpu
            .iter()
            .zip(sw.pixels.iter())
            .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs() as u64)
            .sum();
        let mae = total as f64 / gpu.len() as f64;
        assert!(mae < 8.0, "GPU/software MAE {mae:.2} exceeds AA tolerance");
    }
}
