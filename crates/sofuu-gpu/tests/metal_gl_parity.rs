//! Metal ↔ desktop GL 3.3 offscreen parity harness.
//!
//! Renders the same deterministic `DrawList` through the Metal reference backend and the
//! shared GL 3.3 renderer, then compares the RGBA8 readbacks. This is the G2 golden gate:
//! the intent is `<= 1 LSB` per channel for every pipeline at 1x, 1.5x and 2x. Edge pixels
//! are also reported so rasterization differences are visible instead of hidden by an average.
//!
//! Requires a normal GUI login session (`SOFUU_GPU_GL_OFFSCREEN=1`) because macOS compiles
//! OpenGL shaders through `MTLCompiler`; the test skips otherwise.

#![cfg(target_os = "macos")]

use std::ffi::{c_void, CString};

use sofuu_gpu::backend::gles::{GlesRenderer, GlslFlavor};
use sofuu_gpu::offscreen::OffscreenRenderer;
use sofuu_ui::draw::SPRITE_FLAG_SDF;
use sofuu_ui::{
    rgba8, BackdropRegion, ClipRect, DrawList, EffectQuadInstance, FrameUniforms, GlyphAtlas,
    GlyphInstance, ParticleInstance, QuadInstance, RibbonInstance, SpriteInstance, StrokeInstance,
};

type CGLPixelFormatObj = *mut c_void;
type CGLContextObj = *mut c_void;

struct Cgl {
    handle: *mut c_void,
    choose_pixel_format: unsafe extern "C" fn(*const u32, *mut CGLPixelFormatObj, *mut i32) -> i32,
    create_context:
        unsafe extern "C" fn(CGLPixelFormatObj, CGLContextObj, *mut CGLContextObj) -> i32,
    set_current: unsafe extern "C" fn(CGLContextObj) -> i32,
    destroy_context: unsafe extern "C" fn(CGLContextObj) -> i32,
    destroy_pixel_format: unsafe extern "C" fn(CGLPixelFormatObj) -> i32,
}

impl Cgl {
    fn open() -> Option<Self> {
        let path = CString::new("/System/Library/Frameworks/OpenGL.framework/OpenGL").ok()?;
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return None;
        }
        unsafe fn sym<T: Copy>(handle: *mut c_void, name: &str) -> Option<T> {
            let name = CString::new(name).ok()?;
            let ptr = libc::dlsym(handle, name.as_ptr());
            if ptr.is_null() {
                None
            } else {
                Some(std::mem::transmute_copy(&ptr))
            }
        }
        Some(Self {
            handle,
            choose_pixel_format: unsafe { sym(handle, "CGLChoosePixelFormat")? },
            create_context: unsafe { sym(handle, "CGLCreateContext")? },
            set_current: unsafe { sym(handle, "CGLSetCurrentContext")? },
            destroy_context: unsafe { sym(handle, "CGLDestroyContext")? },
            destroy_pixel_format: unsafe { sym(handle, "CGLDestroyPixelFormat")? },
        })
    }

    fn make_current(&self) -> Option<CGLContextObj> {
        // kCGLPFAOpenGLProfile, kCGLOGLPVersion_3_2_Core, kCGLPFAAllowOfflineRenderers,
        // kCGLPFAColorSize 24, kCGLPFAAlphaSize 8.
        let attrs: [u32; 8] = [99, 0x3200, 96, 8, 24, 11, 8, 0];
        let mut format: CGLPixelFormatObj = std::ptr::null_mut();
        let mut count = 0i32;
        let err = unsafe { (self.choose_pixel_format)(attrs.as_ptr(), &mut format, &mut count) };
        if err != 0 || format.is_null() {
            return None;
        }
        let mut ctx: CGLContextObj = std::ptr::null_mut();
        let err = unsafe { (self.create_context)(format, std::ptr::null_mut(), &mut ctx) };
        unsafe { (self.destroy_pixel_format)(format) };
        if err != 0 || ctx.is_null() {
            return None;
        }
        if unsafe { (self.set_current)(ctx) } != 0 {
            unsafe { (self.destroy_context)(ctx) };
            return None;
        }
        Some(ctx)
    }
}

impl Drop for Cgl {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
        }
    }
}

const VP: [f32; 2] = [128.0, 128.0];

fn uniforms(atlas: &GlyphAtlas, scale: f32) -> FrameUniforms {
    FrameUniforms {
        viewport_size: VP,
        atlas_size: [atlas.width as f32, atlas.height as f32],
        scale_factor: scale,
        time_sec: 0.0,
        _pad: [0.0; 2],
    }
}

fn base() -> DrawList {
    let mut dl = DrawList::new();
    dl.reset(VP);
    dl
}

fn quad(rect: [f32; 4], top: u32, bottom: u32, radii: [f32; 4]) -> QuadInstance {
    QuadInstance {
        rect,
        radii,
        color_top: top,
        color_bottom: bottom,
        ..Default::default()
    }
}

fn scenes(atlas: &GlyphAtlas) -> Vec<(&'static str, DrawList)> {
    let mut out = Vec::new();

    // 1. Flat + vertical-gradient rounded quad.
    let mut dl = base();
    dl.push_quad(quad(
        [8.0, 8.0, 112.0, 56.0],
        rgba8(200, 40, 40, 255),
        rgba8(40, 40, 200, 255),
        [12.0; 4],
    ));
    out.push(("quad_gradient", dl));

    // 2. Analytic clip: only the left half of the viewport may be painted.
    let mut dl = base();
    dl.push_clip(ClipRect::new(0.0, 0.0, 64.0, 128.0));
    dl.push_quad(quad(
        [0.0, 0.0, 128.0, 128.0],
        rgba8(220, 30, 30, 255),
        rgba8(220, 30, 30, 255),
        [0.0; 4],
    ));
    out.push(("clip_left_half", dl));

    // 3. Ribbon: a sloped trapezoid with independent top/bottom colors.
    let mut dl = base();
    dl.push_ribbon(RibbonInstance {
        x0: 12.0,
        y0_top: 24.0,
        y0_bot: 64.0,
        x1: 116.0,
        y1_top: 40.0,
        y1_bot: 80.0,
        color_top: rgba8(30, 200, 80, 255),
        color_bottom: rgba8(220, 200, 20, 255),
        clip_id: 0,
        _pad: [0; 3],
    });
    out.push(("ribbon", dl));

    // 4. Antialiased capsule stroke, sampled on its centerline.
    let mut dl = base();
    dl.push_stroke(StrokeInstance::solid(
        [18.0, 40.0],
        [110.0, 88.0],
        10.0,
        1.0,
        rgba8(250, 120, 20, 255),
        0,
    ));
    out.push(("stroke", dl));

    // 5. Two 50% layers exercise premultiplied src-over.
    let mut dl = base();
    dl.push_quad(quad(
        [16.0, 16.0, 96.0, 96.0],
        rgba8(255, 0, 0, 128),
        rgba8(255, 0, 0, 128),
        [0.0; 4],
    ));
    dl.push_quad(quad(
        [32.0, 32.0, 64.0, 64.0],
        rgba8(0, 0, 255, 128),
        rgba8(0, 0, 255, 128),
        [0.0; 4],
    ));
    out.push(("premultiplied_blend", dl));

    // 6. SDF text from the shared R8 atlas.
    let mut dl = base();
    let m = atlas.metrics('H');
    let size = 64.0;
    let pen = [24.0, 104.0];
    dl.push_glyph(GlyphInstance {
        pos: [
            pen[0] + m.prop_offset_x_em * size,
            pen[1] + m.quad_offset_y_em * size,
        ],
        size: [m.quad_w_em * size, m.quad_h_em * size],
        uv: m.uv,
        color: rgba8(240, 240, 240, 255),
        px_range: atlas.px_range,
        clip_id: 0,
        flags: 0,
    });
    out.push(("glyph_sdf", dl));

    // 7. Effect pipeline (cursor glow has a flat primary-color centre).
    let mut dl = base();
    dl.push_effect(EffectQuadInstance {
        rect: [0.0, 0.0, 128.0, 128.0],
        radii: [0.0; 4],
        params0: [64.0, 64.0, 48.0, 1.0],
        params1: [0.0; 4],
        color0: rgba8(255, 128, 64, 255),
        color1: rgba8(0, 0, 0, 0),
        color2: 0,
        kind_and_clip: 3,
    });
    out.push(("effect_cursor_glow", dl));

    // 8. Particle pipeline (circle).
    let mut dl = base();
    dl.push_particle(ParticleInstance {
        pos: [64.0, 64.0],
        size: [30.0, 30.0],
        angle_rad: 0.0,
        color: rgba8(0, 200, 80, 255),
        shape_clip: 0,
        _pad: 0,
    });
    out.push(("particle_circle", dl));

    // 9. Composite painter-order frame: every pipeline in one clipped scene.
    let mut dl = base();
    dl.push_quad(quad(
        [0.0, 0.0, 128.0, 128.0],
        rgba8(18, 20, 28, 255),
        rgba8(18, 20, 28, 255),
        [0.0; 4],
    ));
    dl.push_clip(ClipRect::new(4.0, 4.0, 120.0, 120.0));
    dl.push_ribbon(RibbonInstance {
        x0: 8.0,
        y0_top: 16.0,
        y0_bot: 48.0,
        x1: 120.0,
        y1_top: 26.0,
        y1_bot: 58.0,
        color_top: rgba8(60, 180, 120, 220),
        color_bottom: rgba8(20, 90, 160, 220),
        clip_id: 0,
        _pad: [0; 3],
    });
    dl.push_stroke(StrokeInstance::solid(
        [14.0, 66.0],
        [114.0, 74.0],
        7.0,
        1.0,
        rgba8(240, 150, 40, 255),
        0,
    ));
    let m = atlas.metrics('S');
    let size = 40.0;
    let pen = [46.0, 88.0];
    dl.push_glyph(GlyphInstance {
        pos: [
            pen[0] + m.prop_offset_x_em * size,
            pen[1] + m.quad_offset_y_em * size,
        ],
        size: [m.quad_w_em * size, m.quad_h_em * size],
        uv: m.uv,
        color: rgba8(245, 245, 245, 255),
        px_range: atlas.px_range,
        clip_id: 0,
        flags: 0,
    });
    dl.push_effect(EffectQuadInstance {
        rect: [18.0, 18.0, 92.0, 40.0],
        radii: [10.0; 4],
        params0: [0.5, 1.0, 10.0, 0.0],
        params1: [0.25, 0.0, 0.0, 0.0],
        color0: rgba8(120, 200, 255, 255),
        color1: rgba8(255, 255, 255, 0),
        color2: 0,
        kind_and_clip: 0,
    });
    dl.push_particle(ParticleInstance {
        pos: [96.0, 108.0],
        size: [9.0, 9.0],
        angle_rad: 0.4,
        color: rgba8(255, 90, 160, 230),
        shape_clip: 0,
        _pad: 0,
    });
    dl.pop_clip();
    out.push(("composite_all_pipelines", dl));

    // 10. Backdrop blur of a flat red field (uniform red must stay red).
    let mut dl = base();
    dl.push_quad(quad(
        [0.0, 0.0, 128.0, 128.0],
        rgba8(200, 40, 40, 255),
        rgba8(200, 40, 40, 255),
        [0.0; 4],
    ));
    dl.push_backdrop(BackdropRegion {
        rect: [32.0, 32.0, 64.0, 64.0],
        radii: [8.0; 4],
        tint: rgba8(0, 0, 0, 0),
        rim: rgba8(255, 255, 255, 0),
        params: [18.0, 1.0, 0.0, 1.0],
        clip_id: 0,
        _pad: 0,
    });
    out.push(("backdrop_blur", dl));

    // 11. SDF icon sprite from the second R8 atlas. Metal and GL/GLES both
    // convert kind-4 sprites into glyph-pipeline instances; a divergence here
    // means one backend dropped `DrawList::sprites`.
    let icons = sofuu_ui::icons::IconAtlas::builtin();
    let uv = icons.uv("sparkles").expect("built-in `sparkles` icon");
    let mut dl = base();
    dl.push_quad(quad(
        [0.0, 0.0, 128.0, 128.0],
        rgba8(24, 26, 34, 255),
        rgba8(24, 26, 34, 255),
        [0.0; 4],
    ));
    dl.push_sprite(SpriteInstance::new([32.0, 32.0, 64.0, 64.0], uv));
    dl.sprites[0].flags = SPRITE_FLAG_SDF;
    dl.sprites[0].tint = rgba8(235, 240, 255, 255);
    out.push(("sdf_icon_sprite", dl));

    out
}

fn flip_rows(buf: &[u8], w: u32, h: u32) -> Vec<u8> {
    let stride = (w * 4) as usize;
    let mut out = vec![0u8; buf.len()];
    for y in 0..h as usize {
        let src = y * stride;
        let dst = (h as usize - 1 - y) * stride;
        out[dst..dst + stride].copy_from_slice(&buf[src..src + stride]);
    }
    out
}

#[derive(Default, Debug)]
struct Diff {
    max: u8,
    over1: usize,
    over4: usize,
    worst: Option<(u32, u32, usize, u8, u8)>,
}

fn diff(metal: &[u8], gl: &[u8], width: u32) -> Diff {
    let mut d = Diff::default();
    for (i, (a, b)) in metal.iter().zip(gl.iter()).enumerate() {
        let delta = a.abs_diff(*b);
        if delta > d.max {
            d.max = delta;
            d.worst = Some((
                (i as u32 / 4) % width,
                (i as u32 / 4) / width,
                i % 4,
                *a,
                *b,
            ));
        }
        if delta > 1 {
            d.over1 += 1;
        }
        if delta > 4 {
            d.over4 += 1;
        }
    }
    d
}

#[test]
fn metal_gl_offscreen_pixel_parity() {
    if std::env::var_os("SOFUU_GPU_GL_OFFSCREEN").is_none() {
        eprintln!(
            "skip: set SOFUU_GPU_GL_OFFSCREEN=1 in a GUI login session to run Metal/GL parity"
        );
        return;
    }
    let Some(cgl) = Cgl::open() else {
        eprintln!("skip: macOS OpenGL.framework is unavailable");
        return;
    };
    let Some(ctx) = cgl.make_current() else {
        eprintln!("skip: CGL cannot create an offscreen Core Profile context");
        return;
    };

    let atlas = GlyphAtlas::builtin();
    let loader = |name: &str| -> *const c_void {
        let Ok(name) = CString::new(name) else {
            return std::ptr::null();
        };
        unsafe { libc::dlsym(cgl.handle, name.as_ptr()) as *const c_void }
    };
    let mut gl = GlesRenderer::new(loader, &atlas, GlslFlavor::Desktop330)
        .expect("GL 3.3 renderer init for parity harness");

    let mut metal = OffscreenRenderer::new(&atlas).expect("Metal offscreen renderer init");
    assert_eq!(metal.backend_name(), "metal");

    let scenes = scenes(&atlas);
    let mut failures = Vec::new();
    // 100% and 200% DPI: the shader maps logical coordinates through the same viewport math,
    // so a mismatch here exposes a scale-factor or rounding divergence between the APIs.
    for scale in [1.0f32, 1.5, 2.0] {
        let dim = (VP[0] * scale).round() as u32;
        let (fbo, tex) = gl.create_offscreen_target(dim, dim).expect("offscreen FBO");
        let mut gl_pixels = vec![0u8; (dim * dim * 4) as usize];
        let u = uniforms(&atlas, scale);
        for (name, dl) in &scenes {
            gl.bind_offscreen_target(fbo);
            gl.render(&u, dl).expect("GL parity render");
            gl.read_offscreen(dim, dim, &mut gl_pixels)
                .expect("GL parity readback");
            let gl_top_down = flip_rows(&gl_pixels, dim, dim);
            let metal_pixels = metal.render(&u, dl, dim, dim).expect("Metal parity render");
            let d = diff(&metal_pixels, &gl_top_down, dim);
            // Tolerance is documented per scale: integer DPRs (1x, 2x) must be
            // <= 1 LSB; the fractional 1.5x scale allows <= 4 LSB (over4 must
            // still be 0) because Metal and Apple CGL GL 3.3 round interpolated
            // SDF glyph derivatives differently at fractional sub-pixel phases.
            let tolerance = if scale.fract() == 0.0 { 1 } else { 4 };
            eprintln!(
                "{name} @{scale}x ({dim}px): max={} over1={} over4={} worst={:?} (tolerance {tolerance})",
                d.max, d.over1, d.over4, d.worst
            );
            let exceeded = if tolerance == 1 {
                d.over1 > 0
            } else {
                d.over4 > 0 || d.max > tolerance
            };
            if exceeded {
                failures.push((format!("{name}@{scale}x"), d));
            }
        }
        gl.destroy_offscreen_target(fbo, tex);
    }
    unsafe { (cgl.set_current)(std::ptr::null_mut()) };
    unsafe { (cgl.destroy_context)(ctx) };

    assert!(
        failures.is_empty(),
        "Metal/GL parity exceeded the documented tolerance (1 LSB at integer DPR, 4 LSB at 1.5x): {failures:?} (of {} scenes)",
        failures.len()
    );
}

fn alpha_mask_mismatch(a: &[u8], b: &[u8]) -> usize {
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(a, b)| (a[3] > 127) != (b[3] > 127))
        .count()
}

fn kind_subset(dl: &DrawList, kind: u32) -> DrawList {
    let mut out = DrawList::default();
    out.clips = dl.clips.clone();
    match kind {
        0 => out.quads = dl.quads.clone(),
        2 => out.strokes = dl.strokes.clone(),
        3 => out.glyphs = dl.glyphs.clone(),
        _ => {}
    }
    out.cmds = dl.cmds.iter().filter(|c| c.kind == kind).cloned().collect();
    out
}

fn render_pair(
    gl: &mut GlesRenderer,
    metal: &mut OffscreenRenderer,
    atlas: &GlyphAtlas,
    dl: &DrawList,
    viewport: [f32; 2],
    scale: f32,
) -> (u32, u32, Vec<u8>, Vec<u8>) {
    let w = (viewport[0] * scale).round().max(1.0) as u32;
    let h = (viewport[1] * scale).round().max(1.0) as u32;
    let u = FrameUniforms {
        viewport_size: viewport,
        atlas_size: [atlas.width as f32, atlas.height as f32],
        scale_factor: scale,
        time_sec: 0.0,
        _pad: [0.0; 2],
    };
    let (fbo, tex) = gl
        .create_offscreen_target(w, h)
        .expect("GL offscreen target");
    let mut gl_pixels = vec![0u8; (w * h * 4) as usize];
    gl.bind_offscreen_target(fbo);
    gl.render(&u, dl).expect("GL parity render");
    gl.read_offscreen(w, h, &mut gl_pixels)
        .expect("GL parity readback");
    gl.destroy_offscreen_target(fbo, tex);
    let gl_top_down = flip_rows(&gl_pixels, w, h);
    let metal_pixels = metal.render(&u, dl, w, h).expect("Metal parity render");
    (w, h, metal_pixels, gl_top_down)
}

/// Component-scene parity gate for the shared renderer.
///
/// The synthetic scenes above exercise every pipeline at 1:1, where Metal and GL agree on every
/// byte. A real `UiEngine` scene adds minified SDF text: glyphs are authored in 64 px atlas cells
/// and drawn at ~20 px, so Metal and GL can pick a marginally different texel footprint at glyph
/// edges. Binary coverage still matches; only partial-coverage AA pixels differ. Quads, strokes
/// and glyph masks are therefore required to match exactly, and the full frame's text edges are
/// bounded by the documented tolerance instead of the synthetic scenes' 1 LSB gate.
#[test]
fn metal_gl_component_scene_parity() {
    if std::env::var_os("SOFUU_GPU_GL_OFFSCREEN").is_none() {
        eprintln!(
            "skip: set SOFUU_GPU_GL_OFFSCREEN=1 in a GUI login session to run component parity"
        );
        return;
    }
    let Some(cgl) = Cgl::open() else {
        eprintln!("skip: macOS OpenGL.framework is unavailable");
        return;
    };
    let Some(ctx) = cgl.make_current() else {
        eprintln!("skip: CGL cannot create an offscreen Core Profile context");
        return;
    };

    use sofuu_ui::{ui, Scene, ThemeMode, UiEngine};

    fn scene(dark: bool) -> Scene {
        ui::app("Sofuu Parity Components")
            .theme(if dark {
                ThemeMode::Dark
            } else {
                ThemeMode::Light
            })
            .padding(14.0)
            .gap(10.0)
            .header(
                ui::row("hdr")
                    .add(ui::title("Sofuu Parity"))
                    .add(ui::theme_toggle("theme_toggle")),
            )
            .stats([ui::stat("st_rate", "Throughput", 1420.5)
                .badge("LIVE")
                .suffix("/s")
                .delta("+6.4%")])
            .add(
                ui::row("actions")
                    .add(ui::button("run_btn", "Run"))
                    .add(ui::switch("live_switch", true, Some("Live"))),
            )
            .add(ui::input("filter_input", "Filter items..."))
            .build()
    }

    let viewport = [640.0f32, 360.0];
    let mut failures = Vec::new();
    for dark in [false, true] {
        let mut engine = UiEngine::new(scene(dark), viewport);
        let atlas = engine.atlas.clone();
        let mut dl = DrawList::new();
        for _ in 0..3 {
            let _ = engine.tick_and_compile(1.0 / 60.0, &mut dl);
        }

        let loader = |name: &str| -> *const c_void {
            let Ok(name) = CString::new(name) else {
                return std::ptr::null();
            };
            unsafe { libc::dlsym(cgl.handle, name.as_ptr()) as *const c_void }
        };
        let mut gl = GlesRenderer::new(loader, &atlas, GlslFlavor::Desktop330)
            .expect("GL 3.3 renderer init for component parity");
        let mut metal =
            OffscreenRenderer::new(&atlas).expect("Metal offscreen renderer for component parity");

        for (name, kind, exact_max) in [("quads", 0u32, 0u8), ("strokes", 2, 0), ("glyphs", 3, 64)]
        {
            let subset = kind_subset(&dl, kind);
            let (w, _h, mp, glp) = render_pair(&mut gl, &mut metal, &atlas, &subset, viewport, 1.0);
            let d = diff(&mp, &glp, w);
            let masks = alpha_mask_mismatch(&mp, &glp);
            eprintln!(
                "component dark={dark} {name}: max={} over4={} mask_diff={masks}",
                d.max, d.over4
            );
            if d.max > exact_max || masks > 0 {
                failures.push(format!(
                    "dark={dark} {name}: max={} (limit {exact_max}) mask_diff={masks}",
                    d.max
                ));
            }
        }

        for scale in [1.0f32, 2.0] {
            let (w, h, mp, glp) = render_pair(&mut gl, &mut metal, &atlas, &dl, viewport, scale);
            let d = diff(&mp, &glp, w);
            let masks = alpha_mask_mismatch(&mp, &glp);
            let allowed = ((w * h) as usize / 1000).max(8);
            eprintln!(
                "component dark={dark} @{scale}x ({w}x{h}): max={} over1={} over4={} mask_diff={masks} allowed_edges={allowed}",
                d.max, d.over1, d.over4
            );
            if d.max > 96 || d.over4 > allowed || masks > 4 {
                failures.push(format!(
                    "dark={dark}@{scale}x: max={} over4={} (limit {allowed}) mask_diff={masks}",
                    d.max, d.over4
                ));
            }
        }
    }

    unsafe { (cgl.set_current)(std::ptr::null_mut()) };
    unsafe { (cgl.destroy_context)(ctx) };
    assert!(
        failures.is_empty(),
        "component Metal/GL parity regressed: {failures:#?}"
    );
}

#[test]
fn static_backdrop_blur_caches_across_metal_and_gl() {
    if std::env::var_os("SOFUU_GPU_GL_OFFSCREEN").is_none() {
        eprintln!(
            "skip: set SOFUU_GPU_GL_OFFSCREEN=1 in a GUI login session to run Metal/GL parity"
        );
        return;
    }
    let Some(cgl) = Cgl::open() else {
        return;
    };
    let Some(ctx) = cgl.make_current() else {
        return;
    };

    let atlas = GlyphAtlas::builtin();
    let loader = |name: &str| -> *const c_void {
        let Ok(name) = CString::new(name) else {
            return std::ptr::null();
        };
        unsafe { libc::dlsym(cgl.handle, name.as_ptr()) as *const c_void }
    };
    let mut gl =
        GlesRenderer::new(loader, &atlas, GlslFlavor::Desktop330).expect("GL 3.3 renderer init");
    let mut metal = OffscreenRenderer::new(&atlas).expect("Metal offscreen renderer init");
    let dim = 128u32;
    let (fbo, tex) = gl.create_offscreen_target(dim, dim).expect("offscreen FBO");
    let mut gl_pixels = vec![0u8; (dim * dim * 4) as usize];
    let u = uniforms(&atlas, 1.0);

    let build = |bg_red: u8, fg_green: u8| {
        let mut dl = base();
        dl.push_quad(quad(
            [0.0, 0.0, 128.0, 128.0],
            rgba8(bg_red, 40, 40, 255),
            rgba8(bg_red, 40, 40, 255),
            [0.0; 4],
        ));
        dl.push_backdrop(BackdropRegion {
            rect: [16.0, 16.0, 64.0, 64.0],
            radii: [8.0; 4],
            tint: rgba8(255, 255, 255, 64),
            rim: 0,
            params: [18.0, 1.0, 0.0, 1.0],
            clip_id: 0,
            _pad: 0,
        });
        dl.push_quad(quad(
            [96.0, 96.0, 24.0, 24.0],
            rgba8(20, fg_green, 20, 255),
            rgba8(20, fg_green, 20, 255),
            [0.0; 4],
        ));
        dl
    };

    let mut run_both = |dl: &DrawList| {
        gl.bind_offscreen_target(fbo);
        gl.render(&u, dl).expect("GL render");
        gl.read_offscreen(dim, dim, &mut gl_pixels)
            .expect("GL read");
        let gl_top_down = flip_rows(&gl_pixels, dim, dim);
        let mp = metal.render(&u, dl, dim, dim).expect("Metal render");
        let d = diff(&mp, &gl_top_down, dim);
        assert_eq!(d.over1, 0, "backdrop parity exceeded 1 LSB: {d:?}");
        (gl.blur_cache_stats(), metal.blur_cache_stats())
    };

    assert_eq!(run_both(&build(200, 100)), ((0, 1), (0, 1)));
    assert_eq!(run_both(&build(200, 220)), ((1, 1), (1, 1)));
    assert_eq!(run_both(&build(40, 220)), ((1, 2), (1, 2)));

    gl.destroy_offscreen_target(fbo, tex);
    unsafe { (cgl.set_current)(std::ptr::null_mut()) };
    unsafe { (cgl.destroy_context)(ctx) };
}

/// Metal <-> MoltenVK (Vulkan offscreen) parity gate.
///
/// Runs the same synthetic scenes through the Metal reference and the Vulkan
/// offscreen renderer (`libvulkan` / MoltenVK on macOS): quads, clipping,
/// ribbons, strokes, premultiplied blending, glyph SDF, effects, particles,
/// the composite frame, backdrop blur and SDF icon sprites. The documented
/// tolerance is `max channel delta <= 1 LSB` and `MAE <= 0.25 LSB`; exact
/// numbers are printed for every scene.
#[test]
fn metal_vulkan_offscreen_pixel_parity() {
    if std::env::var_os("SOFUU_GPU_GL_OFFSCREEN").is_none() {
        eprintln!(
            "skip: set SOFUU_GPU_GL_OFFSCREEN=1 in a GUI login session to run Metal/Vulkan parity"
        );
        return;
    }
    let atlas = GlyphAtlas::builtin();
    let mut metal = OffscreenRenderer::new(&atlas).expect("Metal offscreen renderer init");
    let mut vulkan = match OffscreenRenderer::new_for(&atlas, "vulkan") {
        Ok(v) => v,
        Err(err) => {
            eprintln!("skip: MoltenVK/Vulkan offscreen unavailable ({err})");
            return;
        }
    };
    assert_eq!(vulkan.backend_name(), "vulkan");

    let scenes = scenes(&atlas);
    let mut failures = Vec::new();
    for scale in [1.0f32, 2.0] {
        let dim = (VP[0] * scale).round() as u32;
        let u = uniforms(&atlas, scale);
        for (name, dl) in &scenes {
            let metal_pixels = metal.render(&u, dl, dim, dim).expect("Metal parity render");
            let vk_pixels = vulkan
                .render(&u, dl, dim, dim)
                .expect("Vulkan parity render");
            let mut sum = 0u64;
            let mut max = 0u8;
            for (a, b) in metal_pixels.chunks_exact(4).zip(vk_pixels.chunks_exact(4)) {
                for c in 0..3 {
                    let d = a[c].abs_diff(b[c]);
                    sum += d as u64;
                    max = max.max(d);
                }
            }
            let px = (dim * dim).max(1) as u64;
            let mae = sum as f64 / (px as f64 * 3.0);
            eprintln!("metal<->vk {name} @{scale}x ({dim}px): max={max} mae={mae:.4}");
            if max > 1 || mae > 0.25 {
                failures.push((format!("{name}@{scale}x"), max, mae));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Metal/Vulkan parity exceeded tolerance (max<=1 LSB, mae<=0.25): {failures:?}"
    );
}

/// Pipeline 9 (`sprite`) parity gate across Metal, GL 3.3, and Vulkan/MoltenVK.
///
/// Covers straight-alpha, premultiplied-alpha, tinted, and rounded-rect clipped
/// `RGBA8` image-atlas sprites at `1.0x` and `2.0x` scale, and asserts zero
/// `W_GPU_UNSUPPORTED_PRIMITIVE` diagnostics once the image page is uploaded.
#[test]
fn rgba_sprite_parity_across_metal_gl_and_vulkan() {
    use sofuu_ui::draw::SPRITE_FLAG_PREMULTIPLIED;
    use sofuu_ui::images::{DecodedImage, ImageAtlas};

    if std::env::var_os("SOFUU_GPU_GL_OFFSCREEN").is_none() {
        eprintln!(
            "skip: set SOFUU_GPU_GL_OFFSCREEN=1 in a GUI login session to run RGBA8 sprite parity"
        );
        return;
    }
    let Some(cgl) = Cgl::open() else {
        eprintln!("skip: CGL unavailable");
        return;
    };
    let Some(ctx) = cgl.make_current() else {
        eprintln!("skip: CGL context unavailable");
        return;
    };

    let atlas = GlyphAtlas::builtin();
    let mut images = ImageAtlas::with_page_size(32, 1);

    // Straight-alpha RGBA8 gradient tile (semi-transparent).
    let mut straight_px = Vec::with_capacity(8 * 8 * 4);
    for y in 0..8u8 {
        for x in 0..8u8 {
            straight_px.extend_from_slice(&[x * 32, y * 32, 220, 180]);
        }
    }
    let h_straight = images
        .insert(1, DecodedImage::new(8, 8, straight_px).expect("straight"))
        .expect("insert straight");

    // Premultiplied-alpha RGBA8 tile (half-opacity red).
    let mut premul_px = Vec::with_capacity(8 * 8 * 4);
    for y in 0..8u8 {
        for x in 0..8u8 {
            let a = 128u8;
            let r = if (x + y) % 2 == 0 { 128 } else { 64 };
            premul_px.extend_from_slice(&[r, 32, 16, a]);
        }
    }
    let h_premul = images
        .insert(2, DecodedImage::new(8, 8, premul_px).expect("premul"))
        .expect("insert premul");

    // Solid white tile for GPU tint + rounded-rect clipping.
    let h_white = images
        .insert(
            3,
            DecodedImage::new(4, 4, vec![255u8; 4 * 4 * 4]).expect("white"),
        )
        .expect("insert white");

    let mut dl = base();
    dl.push_quad(quad(
        [0.0, 0.0, VP[0], VP[1]],
        rgba8(24, 30, 42, 255),
        rgba8(24, 30, 42, 255),
        [0.0; 4],
    ));
    // Straight alpha sprite.
    dl.push_sprite(SpriteInstance::new([12.0, 12.0, 56.0, 56.0], h_straight.uv).with_tex(h_straight.tex_id));
    // Premultiplied alpha sprite.
    dl.push_sprite(
        SpriteInstance::new([84.0, 12.0, 56.0, 56.0], h_premul.uv)
            .with_tex(h_premul.tex_id)
            .with_flags(SPRITE_FLAG_PREMULTIPLIED),
    );
    // Tinted + rounded-rect clipped sprite.
    dl.push_sprite(
        SpriteInstance::new([12.0, 84.0, 56.0, 56.0], h_white.uv)
            .with_tex(h_white.tex_id)
            .with_tint(rgba8(52, 211, 153, 215))
            .with_radii([14.0; 4]),
    );
    // Straight alpha + tint + rounded-rect clipped sprite.
    dl.push_sprite(
        SpriteInstance::new([84.0, 84.0, 56.0, 56.0], h_straight.uv)
            .with_tex(h_straight.tex_id)
            .with_tint(rgba8(255, 200, 120, 230))
            .with_radii([10.0, 20.0, 6.0, 16.0]),
    );

    let loader = |name: &str| -> *const c_void {
        let Ok(name) = CString::new(name) else {
            return std::ptr::null();
        };
        unsafe { libc::dlsym(cgl.handle, name.as_ptr()) as *const c_void }
    };
    let mut gl =
        GlesRenderer::new(loader, &atlas, GlslFlavor::Desktop330).expect("GL 3.3 renderer init");
    let mut metal = OffscreenRenderer::new(&atlas).expect("Metal offscreen renderer init");
    let mut vulkan = match OffscreenRenderer::new_for(&atlas, "vulkan") {
        Ok(v) => Some(v),
        Err(err) => {
            eprintln!("note: MoltenVK/Vulkan offscreen unavailable ({err}); checking Metal<->GL only");
            None
        }
    };

    gl.update_images(&images).expect("GL image upload");
    metal.update_images(&images).expect("Metal image upload");
    if let Some(vk) = vulkan.as_mut() {
        vk.update_images(&images).expect("Vulkan image upload");
    }

    let rgb_mae = |a_px: &[u8], b_px: &[u8], dim: u32| -> f64 {
        let mut sum = 0u64;
        for (a, b) in a_px.chunks_exact(4).zip(b_px.chunks_exact(4)) {
            for c in 0..3 {
                sum += a[c].abs_diff(b[c]) as u64;
            }
        }
        sum as f64 / ((dim * dim).max(1) as f64 * 3.0)
    };

    let mut failures = Vec::new();
    for scale in [1.0f32, 2.0] {
        let dim = (VP[0] * scale).round() as u32;
        let u = uniforms(&atlas, scale);
        let (fbo, tex) = gl.create_offscreen_target(dim, dim).expect("offscreen FBO");
        let mut gl_pixels = vec![0u8; (dim * dim * 4) as usize];
        gl.bind_offscreen_target(fbo);
        gl.render(&u, &dl).expect("GL sprite render");
        gl.read_offscreen(dim, dim, &mut gl_pixels)
            .expect("GL sprite read");
        gl.destroy_offscreen_target(fbo, tex);
        let gl_top_down = flip_rows(&gl_pixels, dim, dim);

        let metal_pixels = metal
            .render(&u, &dl, dim, dim)
            .expect("Metal sprite render");
        assert!(
            metal.last_diagnostics().is_empty(),
            "Metal emitted unexpected diagnostic for uploaded RGBA8 sprites: {:?}",
            metal.last_diagnostics()
        );

        let d_gl = diff(&metal_pixels, &gl_top_down, dim);
        let mae_gl = rgb_mae(&metal_pixels, &gl_top_down, dim);
        eprintln!(
            "rgba_sprite metal<->gl @{scale}x ({dim}px): max={} mae={mae_gl:.4} over1={} over4={}",
            d_gl.max, d_gl.over1, d_gl.over4
        );
        if d_gl.max > 1 || mae_gl > 0.25 {
            failures.push(format!("metal<->gl @{scale}x: {d_gl:?} mae={mae_gl:.4}"));
        }

        if let Some(vk) = vulkan.as_mut() {
            let vk_pixels = vk
                .render(&u, &dl, dim, dim)
                .expect("Vulkan sprite render");
            assert!(
                vk.last_diagnostics().is_empty(),
                "Vulkan emitted unexpected diagnostic for uploaded RGBA8 sprites: {:?}",
                vk.last_diagnostics()
            );
            let d_vk = diff(&metal_pixels, &vk_pixels, dim);
            let mae_vk = rgb_mae(&metal_pixels, &vk_pixels, dim);
            eprintln!(
                "rgba_sprite metal<->vk @{scale}x ({dim}px): max={} mae={mae_vk:.4} over1={} over4={}",
                d_vk.max, d_vk.over1, d_vk.over4
            );
            if d_vk.max > 1 || mae_vk > 0.25 {
                failures.push(format!("metal<->vk @{scale}x: {d_vk:?} mae={mae_vk:.4}"));
            }
        }
    }

    unsafe { (cgl.set_current)(std::ptr::null_mut()) };
    unsafe { (cgl.destroy_context)(ctx) };
    assert!(
        failures.is_empty(),
        "RGBA8 sprite parity exceeded tolerance (max<=1 LSB, mae<=0.25): {failures:?}"
    );
}

/// `UR-2` / `UR-6` gate: renders a 25-SVG suite (Lucide icons, `currentColor`,
/// multi-color gradients, `clipPath`, SSRF probe, malformed XML, oversized
/// `viewBox`) into `ImageAtlas` and verifies pixel parity across Metal, GL 3.3,
/// Vulkan/MoltenVK, and `sofuu-raster`.
#[test]
fn svg_25_suite_parity_across_metal_gl_vulkan_and_raster() {
    use sofuu_ui::draw::SPRITE_FLAG_PREMULTIPLIED;
    use sofuu_ui::images::ImageAtlas;
    use sofuu_ui::svg::{builtin_svg, render_svg, SvgRenderOptions};

    if std::env::var_os("SOFUU_GPU_GL_OFFSCREEN").is_none() {
        eprintln!("skip: set SOFUU_GPU_GL_OFFSCREEN=1 in a GUI login session to run 25-SVG parity");
        return;
    }
    let Some(cgl) = Cgl::open() else { return };
    let Some(ctx) = cgl.make_current() else { return };

    // 25 deterministic SVGs: 9 built-in Lucide icons + 13 geometric/gradient/clip SVGs
    // + 1 SSRF probe + 1 malformed XML + 1 oversized viewBox.
    let mut svgs: Vec<(&str, String)> = Vec::with_capacity(25);
    for name in [
        "sparkles", "paperclip", "layers", "caret", "chevron-right",
        "plus", "menu", "more-vertical", "send",
    ] {
        svgs.push((name, builtin_svg(name).expect("builtin svg").to_string()));
    }
    for i in 0..13u32 {
        let hue = (i * 28) % 360;
        let fill = format!("hsl({hue},70%,55%)");
        svgs.push((
            "shape",
            format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><defs><linearGradient id="g{i}" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#3b82f6"/><stop offset="100%" stop-color="#10b981"/></linearGradient><clipPath id="c{i}"><circle cx="12" cy="12" r="10"/></clipPath></defs><rect x="2" y="2" width="20" height="20" rx="{}" fill="url(#g{i})" clip-path="url(#c{i})"/><circle cx="12" cy="12" r="4" fill="{fill}"/></svg>"##,
                (i % 8) + 1
            ),
        ));
    }
    svgs.push(("ssrf", r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><image href="https://example.invalid/x.png" width="24" height="24"/></svg>"#.into()));
    svgs.push(("malformed", "<svg><path d=".into()));
    svgs.push(("oversized", r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 5000 5000"><rect width="5000" height="5000" fill="#22c55e"/></svg>"##.into()));
    assert_eq!(svgs.len(), 25);

    let atlas = GlyphAtlas::builtin();
    let mut images = ImageAtlas::with_page_size(256, 2);
    let mut dl = base();
    dl.push_quad(quad(
        [0.0, 0.0, VP[0], VP[1]],
        rgba8(248, 250, 252, 255),
        rgba8(248, 250, 252, 255),
        [0.0; 4],
    ));

    let mut rendered_ok = 0usize;
    let mut malformed_errs = 0usize;
    let mut ssrf_blocked = false;
    for (idx, (name, xml)) in svgs.iter().enumerate() {
        match render_svg(xml, SvgRenderOptions::new(20.0, 20.0, 1.0), name) {
            Ok(out) => {
                if *name == "ssrf" {
                    assert!(out.external_blocked);
                    ssrf_blocked = true;
                }
                rendered_ok += 1;
                let handle = images
                    .insert_premultiplied(idx as u64 + 100, out.image)
                    .expect("insert svg");
                let col = (idx % 5) as f32;
                let row = (idx / 5) as f32;
                let mut sp = SpriteInstance::new([6.0 + col * 24.0, 6.0 + row * 24.0, 20.0, 20.0], handle.uv)
                    .with_tex(handle.tex_id)
                    .with_flags(SPRITE_FLAG_PREMULTIPLIED);
                if out.tintable_mono {
                    sp = sp.with_tint(rgba8(29, 78, 216, 255));
                }
                dl.push_sprite(sp);
            }
            Err(_) => {
                assert_eq!(*name, "malformed", "unexpected SVG failure for {name}");
                malformed_errs += 1;
            }
        }
    }
    assert_eq!(rendered_ok, 24);
    assert_eq!(malformed_errs, 1);
    assert!(ssrf_blocked);

    let loader = |name: &str| -> *const c_void {
        let Ok(name) = CString::new(name) else { return std::ptr::null() };
        unsafe { libc::dlsym(cgl.handle, name.as_ptr()) as *const c_void }
    };
    let mut gl = GlesRenderer::new(loader, &atlas, GlslFlavor::Desktop330).expect("GL init");
    let mut metal = OffscreenRenderer::new(&atlas).expect("Metal init");
    let mut vulkan = OffscreenRenderer::new_for(&atlas, "vulkan").ok();

    gl.update_images(&images).expect("GL images");
    metal.update_images(&images).expect("Metal images");
    if let Some(vk) = vulkan.as_mut() {
        vk.update_images(&images).expect("VK images");
    }

    let dim = VP[0].round() as u32;
    let u = uniforms(&atlas, 1.0);
    let (fbo, tex) = gl.create_offscreen_target(dim, dim).expect("FBO");
    let mut gl_px = vec![0u8; (dim * dim * 4) as usize];
    gl.bind_offscreen_target(fbo);
    gl.render(&u, &dl).expect("GL svg render");
    gl.read_offscreen(dim, dim, &mut gl_px).expect("GL read");
    gl.destroy_offscreen_target(fbo, tex);
    let gl_top = flip_rows(&gl_px, dim, dim);

    let metal_px = metal.render(&u, &dl, dim, dim).expect("Metal svg render");
    assert!(metal.last_diagnostics().is_empty());

    let d_gl = diff(&metal_px, &gl_top, dim);
    eprintln!("svg_25 metal<->gl: max={} over1={} over4={}", d_gl.max, d_gl.over1, d_gl.over4);
    assert!(d_gl.max <= 1, "svg_25 metal<->gl exceeded 1 LSB: {d_gl:?}");

    if let Some(vk) = vulkan.as_mut() {
        let vk_px = vk.render(&u, &dl, dim, dim).expect("VK svg render");
        assert!(vk.last_diagnostics().is_empty());
        let d_vk = diff(&metal_px, &vk_px, dim);
        eprintln!("svg_25 metal<->vk: max={} over1={} over4={}", d_vk.max, d_vk.over1, d_vk.over4);
        assert!(d_vk.max <= 1, "svg_25 metal<->vk exceeded 1 LSB: {d_vk:?}");
    }

    let (sw_img, _) = sofuu_raster::raster::rasterize_with_images(
        &dl,
        &atlas,
        Some(&images),
        VP,
        1.0,
        [248, 250, 252, 255],
    );
    let d_sw = diff(&metal_px, sw_img.pixels.as_slice(), dim);
    eprintln!("svg_25 metal<->raster: max={} over1={} over4={}", d_sw.max, d_sw.over1, d_sw.over4);
    assert!(d_sw.over4 == 0 || d_sw.max <= 2, "svg_25 metal<->raster diverged: {d_sw:?}");

    unsafe { (cgl.set_current)(std::ptr::null_mut()) };
    unsafe { (cgl.destroy_context)(ctx) };
}
