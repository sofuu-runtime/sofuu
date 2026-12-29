//! Optional GPU offscreen capture (E2b).
//!
//! `sofuu-emu` never links `sofuu-gpu`; it loads `libsofuu_gpu` at runtime and
//! calls the stable `sofuu_gpu_offscreen_*` C ABI. When the library or a GPU
//! backend is unavailable in auto mode the caller keeps the software
//! rasterizer and reports `renderer: "software"` plus `W_EMU_SOFTWARE_FALLBACK`
//! honestly. An explicit backend request (`SOFUU_EMU_RENDERER=metal|egl|wgl|vulkan`
//! or `--backend`) that cannot load fails with `E_EMU_LIBGPU_LOAD` instead of
//! silently downgrading.

use std::ffi::{c_void, CString};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use sofuu_ui::{DrawList, FrameUniforms, GlyphAtlas};

use crate::image::PixelBuf;

/// `E_EMU_LIBGPU_LOAD`: an explicit backend request could not load
/// `libsofuu_gpu` or the requested backend is unavailable. Never silently downgraded.
pub const E_EMU_LIBGPU_LOAD: &str = "E_EMU_LIBGPU_LOAD";
/// `W_EMU_SOFTWARE_FALLBACK`: auto mode fell back to the software rasterizer.
pub const W_EMU_SOFTWARE_FALLBACK: &str = "W_EMU_SOFTWARE_FALLBACK";

type CreateFn = unsafe extern "C" fn() -> *mut c_void;
type CreateWithFn = unsafe extern "C" fn(*const std::ffi::c_char) -> *mut c_void;
type BackendFn = unsafe extern "C" fn(*mut c_void) -> *const std::ffi::c_char;
type BackendTierFn = unsafe extern "C" fn(*mut c_void) -> *const std::ffi::c_char;
type DiagnosticsJsonFn =
    unsafe extern "C" fn(handle: *mut c_void, out_buf: *mut u8, out_len: usize) -> i64;
type UpdateImagesFn = unsafe extern "C" fn(
    handle: *mut c_void,
    width: u32,
    height: u32,
    pages: u32,
    rgba_ptr: *const u8,
    rgba_len: usize,
) -> i32;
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
    /// Optional `sofuu_gpu_offscreen_backend_tier` (`tier1` / `tier2`).
    backend_tier: Option<BackendTierFn>,
    /// Optional `sofuu_gpu_offscreen_last_diagnostics_json` (ui-contract-v1 array).
    last_diagnostics_json: Option<DiagnosticsJsonFn>,
    /// Optional `sofuu_gpu_offscreen_update_images` (Pipeline 9 RGBA8 atlas pages).
    update_images: Option<UpdateImagesFn>,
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
    /// Certification tier reported by the offscreen library (`tier1` / `tier2`).
    tier: &'static str,
}

impl GpuRenderer {
    /// Pull the `ui-contract-v1` GPU diagnostics array from the loaded library.
    /// Returns an empty list when the library predates the symbol.
    fn diagnostics(&self) -> Vec<serde_json::Value> {
        let Some(f) = self.lib.last_diagnostics_json else {
            return Vec::new();
        };
        let mut buf = vec![0u8; 16 * 1024];
        let mut rc = unsafe { f(self.handle, buf.as_mut_ptr(), buf.len()) };
        if rc < 0 {
            let need = (-rc) as usize;
            if need == 0 || need > 16 * 1024 * 1024 {
                return Vec::new();
            }
            buf.resize(need, 0);
            rc = unsafe { f(self.handle, buf.as_mut_ptr(), buf.len()) };
        }
        if rc <= 0 || rc as usize > buf.len() {
            return Vec::new();
        }
        buf.truncate(rc as usize);
        serde_json::from_slice::<Vec<serde_json::Value>>(&buf).unwrap_or_default()
    }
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

/// Set the requested renderer for this process (`--backend` / `RenderJob.backend`).
pub fn set_requested(name: &str) -> Result<(), String> {
    let normalized = name.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "auto" | "software" | "cpu" | "metal" | "egl" | "wgl" | "vulkan" => {
            std::env::set_var("SOFUU_EMU_RENDERER", normalized);
            Ok(())
        }
        other => Err(format!(
            "unknown backend '{other}' (valid: auto, software, metal, egl, wgl, vulkan)"
        )),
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
        let backend_tier = unsafe {
            sym::<BackendTierFn>(handle, &CString::new("sofuu_gpu_offscreen_backend_tier").ok()?)
        };
        let last_diagnostics_json = unsafe {
            sym::<DiagnosticsJsonFn>(
                handle,
                &CString::new("sofuu_gpu_offscreen_last_diagnostics_json").ok()?,
            )
        };
        let update_images = unsafe {
            sym::<UpdateImagesFn>(
                handle,
                &CString::new("sofuu_gpu_offscreen_update_images").ok()?,
            )
        };
        let render = unsafe { sym::<RenderFn>(handle, &CString::new("sofuu_gpu_offscreen_render").ok()?) };
        let destroy = unsafe { sym::<DestroyFn>(handle, &CString::new("sofuu_gpu_offscreen_destroy").ok()?) };
        match (create, render, destroy) {
            (Some(create), Some(render), Some(destroy)) => {
                return Some(GpuLib {
                    handle,
                    create,
                    create_with,
                    backend_name,
                    backend_tier,
                    last_diagnostics_json,
                    update_images,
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
        let backend_tier =
            unsafe { sym::<BackendTierFn>(handle, "sofuu_gpu_offscreen_backend_tier") };
        let last_diagnostics_json =
            unsafe { sym::<DiagnosticsJsonFn>(handle, "sofuu_gpu_offscreen_last_diagnostics_json") };
        let render = unsafe { sym::<RenderFn>(handle, "sofuu_gpu_offscreen_render") };
        let destroy = unsafe { sym::<DestroyFn>(handle, "sofuu_gpu_offscreen_destroy") };
        match (create, render, destroy) {
            (Some(create), Some(render), Some(destroy)) => {
                return Some(GpuLib {
                    handle,
                    create,
                    create_with,
                    backend_name,
                    backend_tier,
                    last_diagnostics_json,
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

fn static_tier(name: &str) -> &'static str {
    match name {
        "tier1" => "tier1",
        _ => "tier2",
    }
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
        let tier_name = lib.backend_tier.map(|f| unsafe {
            let p = f(handle);
            if p.is_null() {
                None
            } else {
                Some(std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned())
            }
        });
        let tier = static_tier(tier_name.flatten().as_deref().unwrap_or("tier2"));
        *guard = Some(GpuRenderer {
            lib,
            handle,
            actual,
            tier,
        });
    }
    Some(guard)
}

/// Pixels + metadata from one GPU offscreen frame.
#[derive(Clone, Debug)]
pub struct GpuFrame {
    pub pixels: PixelBuf,
    pub render_ms: f64,
    /// Backend that actually produced the pixels.
    pub backend: &'static str,
    /// Certification tier reported by the offscreen library (`tier1`/`tier2`).
    pub backend_tier: &'static str,
    /// Backend the caller requested (`auto` or an explicit name).
    pub requested: &'static str,
    /// `ui-contract-v1` GPU diagnostics reported through the C ABI.
    pub diagnostics: Vec<serde_json::Value>,
}

/// Outcome of [`render`].
#[derive(Clone, Debug)]
pub enum RenderOutcome {
    /// A GPU backend rendered the frame.
    Gpu(GpuFrame),
    /// Auto mode could not use the GPU; the software rasterizer should run and
    /// the caller records `W_EMU_SOFTWARE_FALLBACK`.
    SoftwareFallback {
        reason: String,
        diagnostics: Vec<serde_json::Value>,
    },
    /// The caller explicitly asked for the software renderer (not a degradation).
    SoftwareRequested,
}

/// Render `dl` with the GPU offscreen backend.
///
/// - `Ok(RenderOutcome::Gpu(frame))` — GPU rendered the frame; `frame.diagnostics`
///   carries the `ui-contract-v1` GPU diagnostics from the C ABI.
/// - `Ok(RenderOutcome::SoftwareFallback { reason, diagnostics })` — auto mode
///   fell back to the software rasterizer.
/// - `Ok(RenderOutcome::SoftwareRequested)` — `SOFUU_EMU_RENDERER=software`.
/// - `Err(E_EMU_LIBGPU_LOAD...)` — an explicit backend request
///   (`metal|egl|wgl|vulkan`) could not be loaded/created. It never silently
///   degrades to software.
/// - `Err(E_UI_OFFSCREEN_RENDER...)` — an explicit backend failed to render.
pub fn render(
    dl: &DrawList,
    atlas: &GlyphAtlas,
    logical: [f32; 2],
    scale: f32,
) -> Result<RenderOutcome, String> {
    render_for_with_images(requested(), dl, atlas, None, logical, scale)
}

/// [`render`] plus optional `RGBA8` image/SVG atlas upload (Pipeline 9).
pub fn render_with_images(
    dl: &DrawList,
    atlas: &GlyphAtlas,
    images: Option<&sofuu_ui::images::ImageAtlas>,
    logical: [f32; 2],
    scale: f32,
) -> Result<RenderOutcome, String> {
    render_for_with_images(requested(), dl, atlas, images, logical, scale)
}

/// [`render`] with an explicit requested backend (`auto`, `software`, `metal`,
/// `egl`, `wgl`, `vulkan`). Used by tests and by the `--backend` CLI flag.
pub fn render_for(
    requested: &'static str,
    dl: &DrawList,
    atlas: &GlyphAtlas,
    logical: [f32; 2],
    scale: f32,
) -> Result<RenderOutcome, String> {
    render_for_with_images(requested, dl, atlas, None, logical, scale)
}

/// [`render_for`] with optional `RGBA8` image/SVG atlas pages uploaded before draw.
pub fn render_for_with_images(
    requested: &'static str,
    dl: &DrawList,
    atlas: &GlyphAtlas,
    images: Option<&sofuu_ui::images::ImageAtlas>,
    logical: [f32; 2],
    scale: f32,
) -> Result<RenderOutcome, String> {
    if requested == "software" {
        return Ok(RenderOutcome::SoftwareRequested);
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
        None if requested == "auto" => {
            return Ok(RenderOutcome::SoftwareFallback {
                reason: format!(
                    "libsofuu_gpu / a GPU offscreen backend is unavailable on this host ({})",
                    lib_filename()
                ),
                diagnostics: Vec::new(),
            })
        }
        None => {
            return Err(format!(
                "{E_EMU_LIBGPU_LOAD}: requested backend '{requested}' could not be loaded (libsofuu_gpu or the backend is unavailable)"
            ))
        }
    };
    let r = match guard.as_mut() {
        Some(r) => r,
        None if requested == "auto" => {
            return Ok(RenderOutcome::SoftwareFallback {
                reason: "no live GPU offscreen context".to_string(),
                diagnostics: Vec::new(),
            })
        }
        None => {
            return Err(format!(
                "{E_EMU_LIBGPU_LOAD}: requested backend '{requested}' has no live context"
            ))
        }
    };
    let actual = r.actual;
    if requested != "auto" && actual != requested {
        return Err(format!(
            "{E_EMU_LIBGPU_LOAD}: requested backend '{requested}' but libsofuu_gpu produced '{actual}'"
        ));
    }
    if let (Some(upload_fn), Some(img_atlas)) = (r.lib.update_images, images) {
        let pages = img_atlas.pages();
        if !pages.is_empty() {
            let pw = pages[0].width;
            let ph = pages[0].height;
            let mut flat = Vec::with_capacity(pages.len() * pages[0].pixels.len());
            for p in pages {
                flat.extend_from_slice(&p.pixels);
            }
            let rc = unsafe {
                upload_fn(
                    r.handle,
                    pw,
                    ph,
                    pages.len() as u32,
                    flat.as_ptr(),
                    flat.len(),
                )
            };
            if rc != 0 {
                return Err(format!("E_GPU_ATLAS_UPLOAD: offscreen image upload returned {rc}"));
            }
        }
    }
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
    let diagnostics = r.diagnostics();
    if rc != 0 {
        if requested == "auto" {
            return Ok(RenderOutcome::SoftwareFallback {
                reason: format!("GPU offscreen render returned {rc}"),
                diagnostics,
            });
        }
        return Err(format!(
            "E_UI_OFFSCREEN_RENDER: requested renderer '{requested}' returned {rc}"
        ));
    }
    Ok(RenderOutcome::Gpu(GpuFrame {
        pixels: out,
        render_ms: start.elapsed().as_secs_f64() * 1000.0,
        backend: actual,
        backend_tier: r.tier,
        requested,
        diagnostics,
    }))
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
            Ok(RenderOutcome::Gpu(frame)) => frame.pixels,
            // no GPU library on this machine — software fallback is the contract
            Ok(RenderOutcome::SoftwareFallback { .. }) | Ok(RenderOutcome::SoftwareRequested) => {
                return
            }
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

    #[cfg(target_os = "macos")]
    #[test]
    fn explicit_unavailable_backend_fails_with_libgpu_load() {
        let atlas = GlyphAtlas::builtin();
        let dl = DrawList::new();
        let err = render_for("egl", &dl, &atlas, [64.0, 64.0], 1.0)
            .expect_err("EGL is not compiled into the macOS offscreen renderer");
        assert!(err.starts_with(E_EMU_LIBGPU_LOAD), "{err}");
    }

    #[test]
    fn software_requested_is_not_a_degradation() {
        let atlas = GlyphAtlas::builtin();
        let dl = DrawList::new();
        let out = render_for("software", &dl, &atlas, [64.0, 64.0], 1.0).expect("software");
        assert!(matches!(out, RenderOutcome::SoftwareRequested));
    }

    #[test]
    fn gpu_frame_carries_contract_diagnostics_from_c_abi() {
        let atlas = GlyphAtlas::builtin();
        let mut dl = DrawList::new();
        dl.reset([64.0, 64.0]);
        // A non-icon sprite produces W_GPU_UNSUPPORTED_PRIMITIVE in last_diagnostics.
        dl.push_sprite(sofuu_ui::draw::SpriteInstance::new(
            [8.0, 8.0, 32.0, 32.0],
            [0.0, 0.0, 1.0, 1.0],
        ));
        match render_for("auto", &dl, &atlas, [64.0, 64.0], 1.0).expect("auto render") {
            RenderOutcome::Gpu(frame) => {
                assert!(
                    frame
                        .diagnostics
                        .iter()
                        .any(|d| d["code"] == "W_GPU_UNSUPPORTED_PRIMITIVE"
                            && d["contract"] == "ui-contract-v1"),
                    "diagnostics: {:?}",
                    frame.diagnostics
                );
            }
            // No GPU on this host: software fallback is the documented contract.
            _ => return,
        }
    }
}
