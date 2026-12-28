#![allow(non_snake_case)]

//! Shared OpenGL 3.3 Core / OpenGL ES 3.0 renderer for Linux, Windows, Android and RPi 5.
//!
//! The renderer is deliberately API-thin: every GL entry point is resolved dynamically from
//! the platform window shim (`eglGetProcAddress` / `wglGetProcAddress` / `dlsym`), so the
//! shared library never hard-links a GPU driver. Four instanced pipelines consume the exact
//! `#[repr(C)]` `sofuu-ui` arrays; all geometry, SDF and alpha math mirrors
//! `sofuu_ui::shaders::METAL_SRC` line-for-line.
//!
//! ## Layout contract
//! - QuadInstance 80 B: `vec4 rect`, `vec4 radii`, `uvec4 colors`, `vec4 params`, `uint clip`, 3 pad
//! - RibbonInstance 48 B: `vec4 (x0,y0t,y0b,x1)`, `vec2 (y1t,y1b)`, `uvec4 (ct,cb,clip,pad)`
//! - StrokeInstance 48 B: `vec4 (p0,p1)`, `vec4 (width,feather,dash,gap)`, `uvec4 (color,clip,pad,pad)`
//! - GlyphInstance 48 B: `vec4 (pos,size)`, `vec4 uv`, `uint color`, `float px_range`, `uint clip`, `uint flags`
//!
//! Clip rectangles (16 B each) are uploaded into a std140 `ClipsBlock` UBO of 256 `vec4`s (4 KiB,
//! well inside the guaranteed 16 KiB GLES 3.0 minimum). Scenes with more than 256 clips are split
//! into ordered clip windows automatically without changing draw/blend order.

use std::ffi::c_void;

use sofuu_ui::{DrawList, FrameUniforms, GlyphAtlas};
#[cfg(test)]
use sofuu_ui::{QuadInstance, RibbonInstance, StrokeInstance};

use crate::backend::MAX_CACHED_BACKDROPS;

/// Maximum clip rectangles per std140 UBO upload. Oversized scenes are split into windows.
pub const MAX_CLIPS: usize = 256;

const QUAD_STRIDE: usize = 80;
const RIBBON_STRIDE: usize = 48;
const STROKE_STRIDE: usize = 48;
const GLYPH_STRIDE: usize = 48;
const SPRITE_STRIDE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlslFlavor {
    Desktop330,
    Es300,
}

pub type GLenum = u32;
pub type GLuint = u32;
pub type GLint = i32;
pub type GLsizei = i32;
pub type GLboolean = u8;
pub type GLbitfield = u32;
pub type GLchar = libc::c_char;
pub type GLsizeiptr = isize;
pub type GLintptr = isize;
pub type GLfloat = f32;

const GL_FRAGMENT_SHADER: GLenum = 0x8B30;
const GL_VERTEX_SHADER: GLenum = 0x8B31;
const GL_COMPILE_STATUS: GLenum = 0x8B81;
const GL_LINK_STATUS: GLenum = 0x8B82;
const GL_INFO_LOG_LENGTH: GLenum = 0x8B84;
const GL_ARRAY_BUFFER: GLenum = 0x8892;
const GL_UNIFORM_BUFFER: GLenum = 0x8A11;
const GL_STREAM_DRAW: GLenum = 0x88E0;
const GL_STATIC_DRAW: GLenum = 0x88E4;
const GL_TRIANGLE_STRIP: GLenum = 0x0005;
const GL_FLOAT: GLenum = 0x1406;
const GL_UNSIGNED_INT: GLenum = 0x1405;
const GL_UNSIGNED_BYTE: GLenum = 0x1401;
const GL_UNPACK_ALIGNMENT: GLenum = 0x0CF5;
const GL_TEXTURE_2D: GLenum = 0x0DE1;
const GL_TEXTURE_2D_ARRAY: GLenum = 0x8C1A;
const GL_MAX_TEXTURE_SIZE: GLenum = 0x0D33;
const GL_TEXTURE0: GLenum = 0x84C0;
const GL_TEXTURE1: GLenum = 0x84C1;
const GL_TEXTURE2: GLenum = 0x84C2;
const GL_FRAMEBUFFER_BINDING: GLenum = 0x8CA6;
const GL_TEXTURE_MIN_FILTER: GLenum = 0x2801;
const GL_TEXTURE_MAG_FILTER: GLenum = 0x2800;
const GL_TEXTURE_WRAP_S: GLenum = 0x2802;
const GL_TEXTURE_WRAP_T: GLenum = 0x2803;
const GL_LINEAR: GLenum = 0x2601;
const GL_CLAMP_TO_EDGE: GLenum = 0x812F;
const GL_R8: GLenum = 0x8229;
const GL_RED: GLenum = 0x1903;
const GL_RGBA8: GLenum = 0x8058;
const GL_RGBA: GLenum = 0x1908;
const GL_COLOR_BUFFER_BIT: GLbitfield = 0x0000_4000;
const GL_BLEND: GLenum = 0x0BE2;
/// `GL_SCISSOR_TEST`: clip clears/draws to the layer viewport (E6 GPU strip).
const GL_SCISSOR_TEST: GLenum = 0x0C11;
const GL_ONE: GLenum = 1;
const GL_ONE_MINUS_SRC_ALPHA: GLenum = 0x0303;
const GL_VERSION: GLenum = 0x1F02;
const GL_FRAMEBUFFER: GLenum = 0x8D40;
const GL_COLOR_ATTACHMENT0: GLenum = 0x8CE0;
const GL_FRAMEBUFFER_COMPLETE: GLenum = 0x8CD5;
const GL_NO_ERROR: GLenum = 0;

macro_rules! gl_api {
    ($( fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty; )*) => {
        /// Dynamically resolved GL entry points.
        #[allow(dead_code)]
        #[derive(Clone, Copy)]
        pub struct GlApi {
            $(pub $name: Option<unsafe extern "C" fn($($ty),*) -> $ret>,)*
        }

        impl GlApi {
            /// Resolve every entry point through the platform loader. Missing symbols are left
            /// as `None`; [`GlesRenderer::new`] fails with a precise name when a required one is
            /// absent.
            ///
            /// # Safety
            ///
            /// `loader` must return entry points for the currently current GL/GLES context; the
            /// resulting function pointers are only valid while that context exists.
            pub unsafe fn load<F>(loader: F) -> Self
            where
                F: Fn(&str) -> *const c_void,
            {
                $(
                    let $name = {
                        let p = loader(stringify!($name));
                        if p.is_null() {
                            None
                        } else {
                            Some(std::mem::transmute::<
                                *const c_void,
                                unsafe extern "C" fn($($ty),*) -> $ret,
                            >(p))
                        }
                    };
                )*
                Self { $($name,)* }
            }
        }
    };
}

gl_api! {
    fn glGetString(name: GLenum) -> *const u8;
    fn glGetError() -> GLenum;
    fn glViewport(x: GLint, y: GLint, w: GLsizei, h: GLsizei) -> ();
    fn glClearColor(r: GLfloat, g: GLfloat, b: GLfloat, a: GLfloat) -> ();
    fn glClear(mask: GLbitfield) -> ();
    fn glEnable(cap: GLenum) -> ();
    fn glDisable(cap: GLenum) -> ();
    fn glScissor(x: GLint, y: GLint, w: GLsizei, h: GLsizei) -> ();
    fn glBlendFuncSeparate(srgb: GLenum, drgb: GLenum, sa: GLenum, da: GLenum) -> ();
    fn glGenBuffers(n: GLsizei, out: *mut GLuint) -> ();
    fn glBindBuffer(target: GLenum, buf: GLuint) -> ();
    fn glBufferData(target: GLenum, size: GLsizeiptr, data: *const c_void, usage: GLenum) -> ();
    fn glBufferSubData(target: GLenum, offset: GLintptr, size: GLsizeiptr, data: *const c_void) -> ();
    fn glDeleteBuffers(n: GLsizei, bufs: *const GLuint) -> ();
    fn glGenVertexArrays(n: GLsizei, out: *mut GLuint) -> ();
    fn glBindVertexArray(vao: GLuint) -> ();
    fn glDeleteVertexArrays(n: GLsizei, vaos: *const GLuint) -> ();
    fn glEnableVertexAttribArray(index: GLuint) -> ();
    fn glVertexAttribPointer(index: GLuint, size: GLint, ty: GLenum, normalized: GLboolean, stride: GLsizei, ptr: *const c_void) -> ();
    fn glVertexAttribIPointer(index: GLuint, size: GLint, ty: GLenum, stride: GLsizei, ptr: *const c_void) -> ();
    fn glVertexAttribDivisor(index: GLuint, divisor: GLuint) -> ();
    fn glCreateShader(stage: GLenum) -> GLuint;
    fn glShaderSource(shader: GLuint, count: GLsizei, src: *const *const GLchar, len: *const GLint) -> ();
    fn glCompileShader(shader: GLuint) -> ();
    fn glGetShaderiv(shader: GLuint, pname: GLenum, out: *mut GLint) -> ();
    fn glGetShaderInfoLog(shader: GLuint, cap: GLsizei, len: *mut GLsizei, out: *mut GLchar) -> ();
    fn glDeleteShader(shader: GLuint) -> ();
    fn glCreateProgram() -> GLuint;
    fn glAttachShader(program: GLuint, shader: GLuint) -> ();
    fn glLinkProgram(program: GLuint) -> ();
    fn glGetProgramiv(program: GLuint, pname: GLenum, out: *mut GLint) -> ();
    fn glGetProgramInfoLog(program: GLuint, cap: GLsizei, len: *mut GLsizei, out: *mut GLchar) -> ();
    fn glUseProgram(program: GLuint) -> ();
    fn glDeleteProgram(program: GLuint) -> ();
    fn glGetUniformLocation(program: GLuint, name: *const GLchar) -> GLint;
    fn glUniform1i(loc: GLint, v: GLint) -> ();
    fn glUniform1f(loc: GLint, v: GLfloat) -> ();
    fn glUniform2f(loc: GLint, x: GLfloat, y: GLfloat) -> ();
    fn glGetUniformBlockIndex(program: GLuint, name: *const GLchar) -> GLuint;
    fn glUniformBlockBinding(program: GLuint, block_index: GLuint, binding: GLuint) -> ();
    fn glBindBufferBase(target: GLenum, index: GLuint, buf: GLuint) -> ();
    fn glGenTextures(n: GLsizei, out: *mut GLuint) -> ();
    fn glBindTexture(target: GLenum, tex: GLuint) -> ();
    fn glTexImage2D(target: GLenum, level: GLint, internal: GLint, w: GLsizei, h: GLsizei, border: GLint, format: GLenum, ty: GLenum, data: *const c_void) -> ();
    fn glTexImage3D(target: GLenum, level: GLint, internal: GLint, w: GLsizei, h: GLsizei, depth: GLsizei, border: GLint, format: GLenum, ty: GLenum, data: *const c_void) -> ();
    fn glTexParameteri(target: GLenum, pname: GLenum, value: GLint) -> ();
    fn glActiveTexture(unit: GLenum) -> ();
    fn glPixelStorei(pname: GLenum, value: GLint) -> ();
    fn glDeleteTextures(n: GLsizei, tex: *const GLuint) -> ();
    fn glDrawArraysInstanced(mode: GLenum, first: GLint, count: GLsizei, instances: GLsizei) -> ();
    fn glGenFramebuffers(n: GLsizei, out: *mut GLuint) -> ();
    fn glBindFramebuffer(target: GLenum, fb: GLuint) -> ();
    fn glFramebufferTexture2D(target: GLenum, attachment: GLenum, textarget: GLenum, texture: GLuint, level: GLint) -> ();
    fn glCheckFramebufferStatus(target: GLenum) -> GLenum;
    fn glDeleteFramebuffers(n: GLsizei, fbs: *const GLuint) -> ();
    fn glGetIntegerv(pname: GLenum, out: *mut GLint) -> ();
    fn glCopyTexSubImage2D(target: GLenum, level: GLint, xoffset: GLint, yoffset: GLint, x: GLint, y: GLint, width: GLsizei, height: GLsizei) -> ();
    fn glReadPixels(x: GLint, y: GLint, w: GLsizei, h: GLsizei, format: GLenum, ty: GLenum, out: *mut c_void) -> ();
}

impl GlApi {
    fn req<T>(v: Option<T>, name: &str) -> Result<T, String> {
        v.ok_or_else(|| format!("E_UI_GL_MISSING: required GL entry point `{name}` is unavailable"))
    }
}

#[derive(Clone, Copy)]
struct Program {
    id: GLuint,
    loc_viewport: GLint,
    loc_atlas_size: GLint,
    loc_scale: GLint,
    loc_time: GLint,
    loc_texel: GLint,
    loc_offset: GLint,
}

struct StreamingBuffer {
    id: GLuint,
    capacity: usize,
}

impl StreamingBuffer {
    fn new() -> Self {
        Self { id: 0, capacity: 0 }
    }
}

/// Half-resolution Kawase blur scratch targets. `copy_tex` snapshots the framebuffer at the
/// backdrop marker; `tex_a`/`tex_b` ping-pong the downsample and blur passes.
#[derive(Clone, Copy)]
struct BlurTargets {
    width: u32,
    height: u32,
    copy_tex: GLuint,
    tex_a: GLuint,
    tex_b: GLuint,
    fbo_a: GLuint,
    fbo_b: GLuint,
}

/// One entry of the bounded LRU: its own snapshot + ping-pong pair plus the
/// key of the scene that produced `tex_a`.
struct BlurSlot {
    targets: BlurTargets,
    key: Option<u64>,
    last_used: u64,
}

/// Up to `MAX_CACHED_BACKDROPS` independent blur targets so stacked modals and
/// sheets each keep their own frosted background.
struct BlurScratch {
    width: u32,
    height: u32,
    slots: Vec<BlurSlot>,
    clock: u64,
}

/// Shared GL/GLES renderer. Construction and every draw happen on the thread that owns the
/// current EGL/WGL context.
pub struct GlesRenderer {
    api: GlApi,
    flavor: GlslFlavor,
    programs: [Program; 4],
    vaos: [GLuint; 4],
    corner_vbo: GLuint,
    instance_vbos: [StreamingBuffer; 5],
    /// Effect, particle and backdrop programs (draw kinds 5, 6, 7).
    fx_programs: [Program; 3],
    fx_vaos: [GLuint; 3],
    fx_vbos: [StreamingBuffer; 3],
    blur_program: Program,
    blur_scratch: Option<BlurScratch>,
    atlas_revision: u64,
    blur_cache_hits: u64,
    blur_cache_misses: u64,
    /// True when the effect/particle shader failed to compile and those passes
    /// are bypassed (GPU-REL-3 degradation ladder).
    effects_bypassed: bool,
    clip_ubo: GLuint,
    atlas_tex: GLuint,
    atlas_w: u32,
    atlas_h: u32,
    atlas_px_range: f32,
    atlas_pixels: Vec<u8>,
    /// SDF icon atlas drawn through the glyph pipeline (kind 4 sprites).
    icon_tex: GLuint,
    icon_w: u32,
    icon_h: u32,
    icon_pixels: Vec<u8>,
    /// Paged premultiplied RGBA8 colour-emoji atlas (`texture2d_array`).
    emoji_tex: GLuint,
    emoji_layers: u32,
    /// Dedicated Pipeline 9 sprite program/VAO (64-byte `SpriteInstance`).
    sprite_program: Program,
    sprite_vao: GLuint,
    /// Paged RGBA8 image/SVG atlas (`texture2d_array`, `tex_id = 1 + slice`).
    image_tex: GLuint,
    image_layers: u32,
    initialized: bool,
}

impl GlesRenderer {
    /// Build all GL resources. `loader` is the platform shim's `get_proc_address` function.
    pub fn new<F>(loader: F, atlas: &GlyphAtlas, flavor: GlslFlavor) -> Result<Self, String>
    where
        F: Fn(&str) -> *const c_void,
    {
        let api = unsafe { GlApi::load(loader) };
        let icons = sofuu_ui::icons::IconAtlas::builtin();
        let mut renderer = Self {
            api,
            flavor,
            programs: [Program {
                id: 0,
                loc_viewport: -1,
                loc_atlas_size: -1,
                loc_scale: -1,
                loc_time: -1,
                loc_texel: -1,
                loc_offset: -1,
            }; 4],
            vaos: [0; 4],
            corner_vbo: 0,
            instance_vbos: [
                StreamingBuffer::new(),
                StreamingBuffer::new(),
                StreamingBuffer::new(),
                StreamingBuffer::new(),
                StreamingBuffer::new(),
            ],
            fx_programs: [Program {
                id: 0,
                loc_viewport: -1,
                loc_atlas_size: -1,
                loc_scale: -1,
                loc_time: -1,
                loc_texel: -1,
                loc_offset: -1,
            }; 3],
            fx_vaos: [0; 3],
            fx_vbos: [
                StreamingBuffer::new(),
                StreamingBuffer::new(),
                StreamingBuffer::new(),
            ],
            blur_program: Program {
                id: 0,
                loc_viewport: -1,
                loc_atlas_size: -1,
                loc_scale: -1,
                loc_time: -1,
                loc_texel: -1,
                loc_offset: -1,
            },
            blur_scratch: None,
            atlas_revision: 0,
            blur_cache_hits: 0,
            blur_cache_misses: 0,
            effects_bypassed: false,
            clip_ubo: 0,
            atlas_tex: 0,
            atlas_w: atlas.width,
            atlas_h: atlas.height,
            atlas_px_range: atlas.px_range,
            atlas_pixels: atlas.pixels.clone(),
            icon_tex: 0,
            icon_w: icons.width,
            icon_h: icons.height,
            icon_pixels: icons.pixels.clone(),
            emoji_tex: 0,
            emoji_layers: 0,
            sprite_program: Program {
                id: 0,
                loc_viewport: -1,
                loc_atlas_size: -1,
                loc_scale: -1,
                loc_time: -1,
                loc_texel: -1,
                loc_offset: -1,
            },
            sprite_vao: 0,
            image_tex: 0,
            image_layers: 0,
            initialized: false,
        };
        renderer.init_resources()?;
        Ok(renderer)
    }

    pub fn flavor(&self) -> GlslFlavor {
        self.flavor
    }

    pub fn initialize_after_context_loss(&mut self) -> Result<(), String> {
        self.init_resources()
    }

    fn init_resources(&mut self) -> Result<(), String> {
        let api = self.api;
        unsafe {
            let version = GlApi::req(api.glGetString, "glGetString")?(GL_VERSION);
            if version.is_null() {
                return Err("E_UI_GL_CONTEXT: glGetString(GL_VERSION) returned null".to_string());
            }
            let version = std::ffi::CStr::from_ptr(version as *const libc::c_char)
                .to_string_lossy()
                .into_owned();
            if self.flavor == GlslFlavor::Desktop330 && version.contains("OpenGL ES") {
                return Err(format!(
                    "E_UI_GL_CONTEXT: requested desktop GL 3.3 but got `{version}`"
                ));
            }
            if self.flavor == GlslFlavor::Es300 && !version.contains("OpenGL ES") {
                return Err(format!(
                    "E_UI_GL_CONTEXT: requested GLES 3.0 but got `{version}`"
                ));
            }

            // An oversized texture fails the first glTexImage2D with a bare
            // GL_INVALID_VALUE, which reads as a generic resource-setup error.
            // Check the real device limit first so the diagnostic is actionable.
            let mut max_texture: GLint = 0;
            GlApi::req(api.glGetIntegerv, "glGetIntegerv")?(GL_MAX_TEXTURE_SIZE, &mut max_texture);
            for (label, w, h) in [
                ("glyph", self.atlas_w, self.atlas_h),
                ("icon", self.icon_w, self.icon_h),
            ] {
                if w > max_texture as u32 || h > max_texture as u32 {
                    return Err(format!(
                        "E_UI_GL_INIT: {label} atlas {w}x{h} exceeds GL_MAX_TEXTURE_SIZE {max_texture}"
                    ));
                }
            }

            for (i, name) in ["QUAD", "RIBBON", "STROKE", "GLYPH"].iter().enumerate() {
                self.programs[i] = self.make_program(name)?;
            }
            self.sprite_program = self.make_program("SPRITE")?;
            for (i, name) in ["EFFECT", "PARTICLE", "BACKDROP"].iter().enumerate() {
                match self.make_program(name) {
                    Ok(program) => self.fx_programs[i] = program,
                    Err(err) => {
                        // Degradation ladder (GPU-REL-3): a failed effect /
                        // particle shader disables only that pass; the base
                        // quad/border/text pipeline still renders.
                        if i <= 1 {
                            eprintln!(
                                "sofuu-gpu: [W_GPU_EFFECT_BYPASSED] {name} shader failed ({err}); bypassing this pass"
                            );
                            self.fx_programs[i].id = 0;
                            self.effects_bypassed = true;
                        } else {
                            return Err(err);
                        }
                    }
                }
            }
            self.blur_program = self.make_program("BLUR")?;

            let mut corner = [0.0f32; 8];
            corner[2] = 1.0;
            corner[5] = 1.0;
            corner[6] = 1.0;
            corner[7] = 1.0;
            let mut vbo = 0u32;
            GlApi::req(api.glGenBuffers, "glGenBuffers")?(1, &mut vbo);
            self.corner_vbo = vbo;
            GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_ARRAY_BUFFER, vbo);
            GlApi::req(api.glBufferData, "glBufferData")?(
                GL_ARRAY_BUFFER,
                std::mem::size_of_val(&corner) as isize,
                corner.as_ptr().cast(),
                GL_STATIC_DRAW,
            );

            for i in 0..5 {
                let mut ids = [0u32; 1];
                GlApi::req(api.glGenBuffers, "glGenBuffers")?(1, ids.as_mut_ptr());
                self.instance_vbos[i].id = ids[0];
                self.instance_vbos[i].capacity = 0;
            }
            for i in 0..3 {
                let mut ids = [0u32; 1];
                GlApi::req(api.glGenBuffers, "glGenBuffers")?(1, ids.as_mut_ptr());
                self.fx_vbos[i].id = ids[0];
                self.fx_vbos[i].capacity = 0;
            }

            for (i, program) in self.programs.iter().enumerate() {
                let mut vao = 0u32;
                GlApi::req(api.glGenVertexArrays, "glGenVertexArrays")?(1, &mut vao);
                self.vaos[i] = vao;
                GlApi::req(api.glBindVertexArray, "glBindVertexArray")?(vao);
                GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_ARRAY_BUFFER, self.corner_vbo);
                GlApi::req(api.glEnableVertexAttribArray, "glEnableVertexAttribArray")?(0);
                GlApi::req(api.glVertexAttribPointer, "glVertexAttribPointer")?(
                    0,
                    2,
                    GL_FLOAT,
                    0,
                    8,
                    std::ptr::null(),
                );
                GlApi::req(api.glBindBuffer, "glBindBuffer")?(
                    GL_ARRAY_BUFFER,
                    self.instance_vbos[i].id,
                );
                self.configure_attributes(i, 0)?;
                let _ = program;
            }

            {
                let mut vao = 0u32;
                GlApi::req(api.glGenVertexArrays, "glGenVertexArrays")?(1, &mut vao);
                self.sprite_vao = vao;
                GlApi::req(api.glBindVertexArray, "glBindVertexArray")?(vao);
                GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_ARRAY_BUFFER, self.corner_vbo);
                GlApi::req(api.glEnableVertexAttribArray, "glEnableVertexAttribArray")?(0);
                GlApi::req(api.glVertexAttribPointer, "glVertexAttribPointer")?(
                    0,
                    2,
                    GL_FLOAT,
                    0,
                    8,
                    std::ptr::null(),
                );
                GlApi::req(api.glBindBuffer, "glBindBuffer")?(
                    GL_ARRAY_BUFFER,
                    self.instance_vbos[4].id,
                );
                self.configure_attributes(4, 0)?;
            }

            for i in 0..3 {
                let mut vao = 0u32;
                GlApi::req(api.glGenVertexArrays, "glGenVertexArrays")?(1, &mut vao);
                self.fx_vaos[i] = vao;
                GlApi::req(api.glBindVertexArray, "glBindVertexArray")?(vao);
                GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_ARRAY_BUFFER, self.corner_vbo);
                GlApi::req(api.glEnableVertexAttribArray, "glEnableVertexAttribArray")?(0);
                GlApi::req(api.glVertexAttribPointer, "glVertexAttribPointer")?(
                    0,
                    2,
                    GL_FLOAT,
                    0,
                    8,
                    std::ptr::null(),
                );
                GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_ARRAY_BUFFER, self.fx_vbos[i].id);
                self.configure_attributes(5 + i, 0)?;
            }

            let mut clips = 0u32;
            GlApi::req(api.glGenBuffers, "glGenBuffers")?(1, &mut clips);
            self.clip_ubo = clips;
            GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_UNIFORM_BUFFER, clips);
            GlApi::req(api.glBufferData, "glBufferData")?(
                GL_UNIFORM_BUFFER,
                (MAX_CLIPS * 16) as isize,
                std::ptr::null(),
                GL_STREAM_DRAW,
            );
            GlApi::req(api.glBindBufferBase, "glBindBufferBase")?(GL_UNIFORM_BUFFER, 0, clips);

            let mut tex = 0u32;
            GlApi::req(api.glGenTextures, "glGenTextures")?(1, &mut tex);
            self.atlas_tex = tex;
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, tex);
            GlApi::req(api.glPixelStorei, "glPixelStorei")?(GL_UNPACK_ALIGNMENT, 1);
            GlApi::req(api.glTexImage2D, "glTexImage2D")?(
                GL_TEXTURE_2D,
                0,
                GL_R8 as GLint,
                self.atlas_w as GLsizei,
                self.atlas_h as GLsizei,
                0,
                GL_RED,
                GL_UNSIGNED_BYTE,
                self.atlas_pixels.as_ptr().cast(),
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_MIN_FILTER,
                GL_LINEAR as GLint,
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_MAG_FILTER,
                GL_LINEAR as GLint,
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_WRAP_S,
                GL_CLAMP_TO_EDGE as GLint,
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_WRAP_T,
                GL_CLAMP_TO_EDGE as GLint,
            );

            // Icons share the glyph shader; a second R8 page keeps their SDF
            // UVs independent from the font atlas (kind-4 sprite batches).
            let mut icon = 0u32;
            GlApi::req(api.glGenTextures, "glGenTextures")?(1, &mut icon);
            self.icon_tex = icon;
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, icon);
            GlApi::req(api.glTexImage2D, "glTexImage2D")?(
                GL_TEXTURE_2D,
                0,
                GL_R8 as GLint,
                self.icon_w as GLsizei,
                self.icon_h as GLsizei,
                0,
                GL_RED,
                GL_UNSIGNED_BYTE,
                self.icon_pixels.as_ptr().cast(),
            );
            for (param, value) in [
                (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
                (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
                (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
            ] {
                GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                    GL_TEXTURE_2D,
                    param,
                    value as GLint,
                );
            }

            // Colour emoji: one transparent 1×1 layer until the first page is
            // packed, then `update_emoji` replaces the array texture.
            let mut emoji = 0u32;
            GlApi::req(api.glGenTextures, "glGenTextures")?(1, &mut emoji);
            self.emoji_tex = emoji;
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE1);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D_ARRAY, emoji);
            let clear = [0u8; 4];
            GlApi::req(api.glTexImage3D, "glTexImage3D")?(
                GL_TEXTURE_2D_ARRAY,
                0,
                GL_RGBA8 as GLint,
                1,
                1,
                1,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                clear.as_ptr().cast(),
            );
            for (param, value) in [
                (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
                (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
                (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
            ] {
                GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                    GL_TEXTURE_2D_ARRAY,
                    param,
                    value as GLint,
                );
            }

            // Image/SVG atlas: one transparent 1×1 layer until `update_images` uploads pages.
            let mut img_tex = 0u32;
            GlApi::req(api.glGenTextures, "glGenTextures")?(1, &mut img_tex);
            self.image_tex = img_tex;
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE2);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D_ARRAY, img_tex);
            GlApi::req(api.glTexImage3D, "glTexImage3D")?(
                GL_TEXTURE_2D_ARRAY,
                0,
                GL_RGBA8 as GLint,
                1,
                1,
                1,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                clear.as_ptr().cast(),
            );
            for (param, value) in [
                (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
                (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
                (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
            ] {
                GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                    GL_TEXTURE_2D_ARRAY,
                    param,
                    value as GLint,
                );
            }
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
            self.emoji_layers = 0;

            GlApi::req(api.glDisable, "glDisable")?(0x0B71); // GL_DEPTH_TEST
            GlApi::req(api.glEnable, "glEnable")?(GL_BLEND);
            // Shaders output premultiplied alpha (rgba = rgb*alpha, alpha), exactly like Metal.
            GlApi::req(api.glBlendFuncSeparate, "glBlendFuncSeparate")?(
                GL_ONE,
                GL_ONE_MINUS_SRC_ALPHA,
                GL_ONE,
                GL_ONE_MINUS_SRC_ALPHA,
            );
            GlApi::req(api.glBindVertexArray, "glBindVertexArray")?(0);
            let err = api.glGetError.map(|f| f()).unwrap_or(0);
            if err != GL_NO_ERROR {
                return Err(format!(
                    "E_UI_GL_INIT: OpenGL error 0x{err:04x} during resource setup"
                ));
            }
        }
        self.initialized = true;
        Ok(())
    }

    fn make_program(&self, pipeline: &str) -> Result<Program, String> {
        let api = &self.api;
        let (vert_src, frag_src) = shader_sources(self.flavor, pipeline);
        unsafe {
            let vs = compile_shader(api, GL_VERTEX_SHADER, &vert_src, pipeline, "vertex")?;
            let fs = match compile_shader(api, GL_FRAGMENT_SHADER, &frag_src, pipeline, "fragment")
            {
                Ok(s) => s,
                Err(e) => {
                    let _ = api.glDeleteShader.map(|f| f(vs));
                    return Err(e);
                }
            };
            let program = GlApi::req(api.glCreateProgram, "glCreateProgram")?();
            GlApi::req(api.glAttachShader, "glAttachShader")?(program, vs);
            GlApi::req(api.glAttachShader, "glAttachShader")?(program, fs);
            GlApi::req(api.glLinkProgram, "glLinkProgram")?(program);
            GlApi::req(api.glDeleteShader, "glDeleteShader")?(vs);
            GlApi::req(api.glDeleteShader, "glDeleteShader")?(fs);

            let mut ok = 0;
            GlApi::req(api.glGetProgramiv, "glGetProgramiv")?(program, GL_LINK_STATUS, &mut ok);
            if ok == 0 {
                let log = program_log(api, program);
                let _ = api.glDeleteProgram.map(|f| f(program));
                return Err(format!(
                    "E_UI_GL_LINK: {pipeline} program link failed: {log}"
                ));
            }

            let name = std::ffi::CString::new("ClipsBlock").unwrap();
            let block = api
                .glGetUniformBlockIndex
                .map(|f| f(program, name.as_ptr()))
                .unwrap_or(u32::MAX);
            if block != u32::MAX {
                if let Some(f) = api.glUniformBlockBinding {
                    f(program, block, 0);
                }
            }

            let loc = |n: &str| -> GLint {
                let c = std::ffi::CString::new(n).unwrap();
                api.glGetUniformLocation
                    .map(|f| f(program, c.as_ptr()))
                    .unwrap_or(-1)
            };
            let p = Program {
                id: program,
                loc_viewport: loc("u_viewport_size"),
                loc_atlas_size: loc("u_atlas_size"),
                loc_scale: loc("u_scale_factor"),
                loc_time: loc("u_time_sec"),
                loc_texel: loc("u_texel"),
                loc_offset: loc("u_offset"),
            };
            if let Some(f) = api.glUseProgram {
                f(program);
            }
            if let Some(f) = api.glUniform1i {
                f(loc("u_atlas"), 0);
                f(loc("u_emoji"), 1);
                f(loc("u_images"), 2);
                f(loc("u_blur_tex"), 0);
                f(loc("u_blur_src"), 0);
            }
            Ok(p)
        }
    }

    unsafe fn configure_attributes(&self, kind: usize, offset: usize) -> Result<(), String> {
        let api = self.api;
        let b = offset as *const c_void;
        let stride = match kind {
            0 => QUAD_STRIDE,
            1 => RIBBON_STRIDE,
            2 => STROKE_STRIDE,
            4 => SPRITE_STRIDE,
            5 => 80,
            6 => 32,
            7 => 64,
            _ => GLYPH_STRIDE,
        } as GLsizei;
        let ptr = |o: usize| (offset + o) as *const c_void;
        let en = GlApi::req(api.glEnableVertexAttribArray, "glEnableVertexAttribArray")?;
        let f = GlApi::req(api.glVertexAttribPointer, "glVertexAttribPointer")?;
        let i = GlApi::req(api.glVertexAttribIPointer, "glVertexAttribIPointer")?;
        let d = GlApi::req(api.glVertexAttribDivisor, "glVertexAttribDivisor")?;
        let _ = b;
        match kind {
            0 => {
                en(1);
                f(1, 4, GL_FLOAT, 0, stride, ptr(0));
                en(2);
                f(2, 4, GL_FLOAT, 0, stride, ptr(16));
                en(3);
                i(3, 4, GL_UNSIGNED_INT, stride, ptr(32));
                en(4);
                f(4, 4, GL_FLOAT, 0, stride, ptr(48));
                en(5);
                i(5, 1, GL_UNSIGNED_INT, stride, ptr(64));
                d(1, 1);
                d(2, 1);
                d(3, 1);
                d(4, 1);
                d(5, 1);
            }
            1 => {
                en(1);
                f(1, 4, GL_FLOAT, 0, stride, ptr(0));
                en(2);
                f(2, 2, GL_FLOAT, 0, stride, ptr(16));
                en(3);
                i(3, 4, GL_UNSIGNED_INT, stride, ptr(24));
                d(1, 1);
                d(2, 1);
                d(3, 1);
            }
            2 => {
                en(1);
                f(1, 4, GL_FLOAT, 0, stride, ptr(0));
                en(2);
                f(2, 4, GL_FLOAT, 0, stride, ptr(16));
                en(3);
                i(3, 4, GL_UNSIGNED_INT, stride, ptr(32));
                d(1, 1);
                d(2, 1);
                d(3, 1);
            }
            4 => {
                en(1);
                f(1, 4, GL_FLOAT, 0, stride, ptr(0));
                en(2);
                f(2, 4, GL_FLOAT, 0, stride, ptr(16));
                en(3);
                f(3, 4, GL_FLOAT, 0, stride, ptr(32));
                en(4);
                i(4, 4, GL_UNSIGNED_INT, stride, ptr(48));
                d(1, 1);
                d(2, 1);
                d(3, 1);
                d(4, 1);
            }
            5 => {
                en(1);
                f(1, 4, GL_FLOAT, 0, stride, ptr(0));
                en(2);
                f(2, 4, GL_FLOAT, 0, stride, ptr(16));
                en(3);
                f(3, 4, GL_FLOAT, 0, stride, ptr(32));
                en(4);
                f(4, 4, GL_FLOAT, 0, stride, ptr(48));
                en(5);
                i(5, 4, GL_UNSIGNED_INT, stride, ptr(64));
                d(1, 1);
                d(2, 1);
                d(3, 1);
                d(4, 1);
                d(5, 1);
            }
            6 => {
                en(1);
                f(1, 4, GL_FLOAT, 0, stride, ptr(0));
                en(2);
                f(2, 1, GL_FLOAT, 0, stride, ptr(16));
                en(3);
                i(3, 1, GL_UNSIGNED_INT, stride, ptr(20));
                en(4);
                i(4, 1, GL_UNSIGNED_INT, stride, ptr(24));
                d(1, 1);
                d(2, 1);
                d(3, 1);
                d(4, 1);
            }
            7 => {
                en(1);
                f(1, 4, GL_FLOAT, 0, stride, ptr(0));
                en(2);
                f(2, 4, GL_FLOAT, 0, stride, ptr(16));
                en(3);
                i(3, 2, GL_UNSIGNED_INT, stride, ptr(32));
                en(4);
                f(4, 4, GL_FLOAT, 0, stride, ptr(40));
                en(5);
                i(5, 1, GL_UNSIGNED_INT, stride, ptr(56));
                d(1, 1);
                d(2, 1);
                d(3, 1);
                d(4, 1);
                d(5, 1);
            }
            _ => {
                en(1);
                f(1, 4, GL_FLOAT, 0, stride, ptr(0));
                en(2);
                f(2, 4, GL_FLOAT, 0, stride, ptr(16));
                en(3);
                i(3, 1, GL_UNSIGNED_INT, stride, ptr(32));
                en(4);
                f(4, 1, GL_FLOAT, 0, stride, ptr(36));
                en(5);
                i(5, 1, GL_UNSIGNED_INT, stride, ptr(40));
                en(6);
                i(6, 1, GL_UNSIGNED_INT, stride, ptr(44));
                d(1, 1);
                d(2, 1);
                d(3, 1);
                d(4, 1);
                d(5, 1);
                d(6, 1);
            }
        }
        Ok(())
    }

    unsafe fn upload_streaming(&mut self, kind: usize, bytes: &[u8]) -> Result<(), String> {
        if bytes.is_empty() {
            return Ok(());
        }
        let api = self.api;
        let buf = match kind {
            5 => &mut self.fx_vbos[0],
            6 => &mut self.fx_vbos[1],
            7 => &mut self.fx_vbos[2],
            _ => &mut self.instance_vbos[kind],
        };
        if buf.id == 0 {
            return Err(format!(
                "E_UI_GL_BUFFER: instance buffer {kind} is not allocated"
            ));
        }
        let target = GL_ARRAY_BUFFER;
        GlApi::req(api.glBindBuffer, "glBindBuffer")?(target, buf.id);
        let needed = bytes.len().max(4096);
        if needed > buf.capacity {
            let mut cap = 4096usize;
            while cap < needed {
                cap = cap.saturating_mul(2);
            }
            GlApi::req(api.glBufferData, "glBufferData")?(
                target,
                cap as isize,
                std::ptr::null(),
                GL_STREAM_DRAW,
            );
            buf.capacity = cap;
        } else {
            // Orphan the previous storage so queued draws keep their snapshot.
            GlApi::req(api.glBufferData, "glBufferData")?(
                target,
                buf.capacity as isize,
                std::ptr::null(),
                GL_STREAM_DRAW,
            );
        }
        GlApi::req(api.glBufferSubData, "glBufferSubData")?(
            target,
            0,
            bytes.len() as isize,
            bytes.as_ptr().cast(),
        );
        Ok(())
    }

    unsafe fn upload_clips(
        &mut self,
        clips: &[sofuu_ui::ClipRect],
        base: usize,
        count: usize,
    ) -> Result<(), String> {
        let api = self.api;
        let mut raw = vec![[0.0f32; 4]; count];
        for (i, c) in clips.iter().skip(base).take(count).enumerate() {
            raw[i] = [c.x, c.y, c.w, c.h];
        }
        GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_UNIFORM_BUFFER, self.clip_ubo);
        GlApi::req(api.glBufferData, "glBufferData")?(
            GL_UNIFORM_BUFFER,
            (MAX_CLIPS * 16) as isize,
            std::ptr::null(),
            GL_STREAM_DRAW,
        );
        if !raw.is_empty() {
            GlApi::req(api.glBufferSubData, "glBufferSubData")?(
                GL_UNIFORM_BUFFER,
                0,
                (raw.len() * 16) as isize,
                raw.as_ptr().cast(),
            );
        }
        Ok(())
    }

    /// Render one frame into the currently bound framebuffer and present it.
    ///
    /// The caller is responsible for binding the native default framebuffer (or an offscreen FBO
    /// in parity tests) and for executing the platform swap after this returns.
    pub fn render(&mut self, uniforms: &FrameUniforms, dl: &DrawList) -> Result<(), String> {
        if !self.initialized {
            return Err("E_UI_GL_INIT: renderer is not initialized".to_string());
        }
        let api = self.api;
        let scale = uniforms.scale_factor.max(1.0);
        let fb_w = (uniforms.viewport_size[0] * scale).round().max(1.0) as GLsizei;
        let fb_h = (uniforms.viewport_size[1] * scale).round().max(1.0) as GLsizei;
        unsafe {
            if let Some(f) = api.glDisable {
                f(GL_SCISSOR_TEST);
            }
            GlApi::req(api.glViewport, "glViewport")?(0, 0, fb_w, fb_h);
            GlApi::req(api.glClearColor, "glClearColor")?(0.0, 0.0, 0.0, 0.0);
            GlApi::req(api.glClear, "glClear")?(GL_COLOR_BUFFER_BIT);
            self.render_into(uniforms, dl, fb_w, fb_h)
        }
    }

    /// Paint several logical regions into one swapchain frame (E6 GPU strip).
    ///
    /// The full surface is cleared once, then every layer is rendered through
    /// its own scissored viewport. App-layer pixels are identical to
    /// [`Self::render`] because the app layer always starts at `(0, 0)` with a
    /// scissor of exactly its viewport.
    pub fn render_layers(
        &mut self,
        surface: [f32; 2],
        layers: &[super::RenderLayer<'_>],
    ) -> Result<(), String> {
        if !self.initialized {
            return Err("E_UI_GL_INIT: renderer is not initialized".to_string());
        }
        let api = self.api;
        let scale = layers
            .iter()
            .map(|l| l.uniforms.scale_factor)
            .fold(1.0f32, f32::max)
            .max(1.0);
        let fb_w = (surface[0] * scale).round().max(1.0) as GLsizei;
        let fb_h = (surface[1] * scale).round().max(1.0) as GLsizei;
        unsafe {
            if let Some(f) = api.glDisable {
                f(GL_SCISSOR_TEST);
            }
            GlApi::req(api.glViewport, "glViewport")?(0, 0, fb_w, fb_h);
            GlApi::req(api.glClearColor, "glClearColor")?(0.0, 0.0, 0.0, 0.0);
            GlApi::req(api.glClear, "glClear")?(GL_COLOR_BUFFER_BIT);
            if let Some(f) = api.glEnable {
                f(GL_SCISSOR_TEST);
            }
        }
        for layer in layers {
            let x = (layer.origin[0] * scale).round() as GLint;
            let top = (layer.origin[1] * scale).round() as GLint;
            let w = (layer.uniforms.viewport_size[0] * scale).round().max(1.0) as GLsizei;
            let h = (layer.uniforms.viewport_size[1] * scale).round().max(1.0) as GLsizei;
            // GL's window origin is bottom-left; the scheduler's is top-left.
            let y = fb_h - top - h;
            let x = x.clamp(-fb_w, fb_w);
            let y = y.clamp(-fb_h, fb_h);
            unsafe {
                GlApi::req(api.glScissor, "glScissor")?(x, y, w, h);
                GlApi::req(api.glViewport, "glViewport")?(x, y, w, h);
            }
            self.render_into(&layer.uniforms, layer.dl, w, h)?;
        }
        unsafe {
            if let Some(f) = api.glDisable {
                f(GL_SCISSOR_TEST);
            }
        }
        Ok(())
    }

    /// Execute the draw list into the already-bound framebuffer and viewport.
    /// Clears are owned by the caller so layered frames never wipe an earlier
    /// layer.
    fn render_into(
        &mut self,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        fb_w: GLsizei,
        fb_h: GLsizei,
    ) -> Result<(), String> {
        let api = self.api;
        if let Some(diag) = crate::backend::validate_draw_list(dl) {
            return Err(format!("{}: {}", diag.code, diag.detail));
        }
        if dl.cmds.is_empty() {
            return Ok(());
        }
        unsafe {
            unsafe fn bytes_of<T>(v: &[T]) -> &[u8] {
                std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v))
            }
            let qbytes = bytes_of(&dl.quads);
            let rbytes = bytes_of(&dl.ribbons);
            let sbytes = bytes_of(&dl.strokes);
            let gbytes = bytes_of(&dl.glyphs);
            let icon_instances = &dl.sprites;
            if let Some(diag) =
                super::unsupported_sprite_diagnostic_for_pages(dl, self.image_layers)
            {
                super::log_diagnostic(&diag);
            }
            self.upload_streaming(0, qbytes)?;
            self.upload_streaming(1, rbytes)?;
            self.upload_streaming(2, sbytes)?;
            self.upload_streaming(3, gbytes)?;
            self.upload_streaming(4, bytes_of(icon_instances))?;
            self.upload_streaming(5, bytes_of(&dl.effects))?;
            self.upload_streaming(6, bytes_of(&dl.particles))?;
            self.upload_streaming(7, bytes_of(&dl.backdrops))?;

            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE2);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D_ARRAY, self.image_tex);
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE1);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D_ARRAY, self.emoji_tex);
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, self.atlas_tex);
            GlApi::req(api.glEnable, "glEnable")?(GL_BLEND);
            GlApi::req(api.glBlendFuncSeparate, "glBlendFuncSeparate")?(
                GL_ONE,
                GL_ONE_MINUS_SRC_ALPHA,
                GL_ONE,
                GL_ONE_MINUS_SRC_ALPHA,
            );

            // Backdrop markers blur the framebuffer at their exact painter position. When a
            // scene needs more than one clip window the painter order is already partitioned;
            // skip backdrop compositing there rather than blurring partially drawn windows.
            let backdrop_ok = dl.clips.len() <= MAX_CLIPS;

            for (base, count) in clip_windows(dl.clips.len()) {
                self.upload_clips(&dl.clips, base, count)?;
                GlApi::req(api.glBindBufferBase, "glBindBufferBase")?(
                    GL_UNIFORM_BUFFER,
                    0,
                    self.clip_ubo,
                );

                for (cmd_idx, cmd) in dl.cmds.iter().enumerate() {
                    if cmd.count == 0 {
                        continue;
                    }
                    let kind = cmd.kind as usize;
                    if kind == 7 {
                        if backdrop_ok {
                            let first = cmd.start as usize;
                            if first < dl.backdrops.len() {
                                let scale = (dl.backdrops[first].params[0] / 18.0).clamp(0.5, 3.0);
                                let cache_key = Some(self.backdrop_cache_key(
                                    uniforms,
                                    dl,
                                    icon_instances,
                                    cmd_idx,
                                    fb_w,
                                    fb_h,
                                    scale,
                                ));
                                self.apply_backdrop(uniforms, fb_w, fb_h, first, scale, cache_key)?;
                            }
                        }
                        continue;
                    }
                    if kind > 7 {
                        continue;
                    }
                    if (5..=6).contains(&kind) && self.fx_programs[kind - 5].id == 0 {
                        // Shader failed to compile at init; this pass is bypassed.
                        continue;
                    }
                    let stride = match kind {
                        0 => QUAD_STRIDE,
                        1 => RIBBON_STRIDE,
                        2 => STROKE_STRIDE,
                        3 => GLYPH_STRIDE,
                        4 => SPRITE_STRIDE,
                        5 => 80,
                        _ => 32,
                    };
                    let (array_len, start, count_i) =
                        (cmd.start as usize, cmd.start as usize, cmd.count as usize);
                    let end = start.saturating_add(count_i);
                    let max_len = match kind {
                        0 => dl.quads.len(),
                        1 => dl.ribbons.len(),
                        2 => dl.strokes.len(),
                        3 => dl.glyphs.len(),
                        4 => icon_instances.len(),
                        5 => dl.effects.len(),
                        _ => dl.particles.len(),
                    };
                    if start >= max_len || end > max_len {
                        continue;
                    }

                    let full_pass = dl.clips.len() <= MAX_CLIPS;
                    let filtered: Option<Vec<u8>> = if full_pass {
                        None
                    } else {
                        // Rebase clip ids into the UBO window: instance `clip_id` becomes
                        // `clip_id - base`, matching the `count` clips uploaded at slot 0.
                        let remap = |clip: u32| clip_in_window(clip, base, count);
                        let mut out: Vec<u8> = Vec::new();
                        match kind {
                            0 => {
                                for inst in &dl.quads[start..end] {
                                    if let Some(id) = remap(inst.clip_id) {
                                        let mut copy = *inst;
                                        copy.clip_id = id;
                                        out.extend_from_slice(bytes_of(std::slice::from_ref(
                                            &copy,
                                        )));
                                    }
                                }
                            }
                            1 => {
                                for inst in &dl.ribbons[start..end] {
                                    if let Some(id) = remap(inst.clip_id) {
                                        let mut copy = *inst;
                                        copy.clip_id = id;
                                        out.extend_from_slice(bytes_of(std::slice::from_ref(
                                            &copy,
                                        )));
                                    }
                                }
                            }
                            2 => {
                                for inst in &dl.strokes[start..end] {
                                    if let Some(id) = remap(inst.clip_id) {
                                        let mut copy = *inst;
                                        copy.clip_id = id;
                                        out.extend_from_slice(bytes_of(std::slice::from_ref(
                                            &copy,
                                        )));
                                    }
                                }
                            }
                            3 => {
                                for inst in &dl.glyphs[start..end] {
                                    if let Some(id) = remap(inst.clip_id) {
                                        let mut copy = *inst;
                                        copy.clip_id = id;
                                        out.extend_from_slice(bytes_of(std::slice::from_ref(
                                            &copy,
                                        )));
                                    }
                                }
                            }
                            4 => {
                                for inst in &icon_instances[start..end] {
                                    if let Some(id) = remap(inst.clip_id) {
                                        let mut copy = *inst;
                                        copy.clip_id = id;
                                        out.extend_from_slice(bytes_of(std::slice::from_ref(
                                            &copy,
                                        )));
                                    }
                                }
                            }
                            _ => {
                                // Effects/particles pack their clip id inline; the GPU-side
                                // remap happens in the shader, so pass them through unchanged.
                                out.extend_from_slice(bytes_of(&dl.effects[start..end]));
                            }
                        }
                        Some(out)
                    };

                    if let Some(ref filtered) = filtered {
                        self.upload_streaming(kind, filtered)?;
                    }

                    let program = if kind >= 5 {
                        &self.fx_programs[kind - 5]
                    } else if kind == 4 {
                        &self.sprite_program
                    } else {
                        &self.programs[kind]
                    };
                    GlApi::req(api.glUseProgram, "glUseProgram")?(program.id);
                    let (tex, atlas_w, atlas_h) = if kind == 4 {
                        (self.icon_tex, self.icon_w as f32, self.icon_h as f32)
                    } else {
                        (
                            self.atlas_tex,
                            uniforms.atlas_size[0],
                            uniforms.atlas_size[1],
                        )
                    };
                    GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
                    GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, tex);
                    if program.loc_viewport >= 0 {
                        if let Some(f) = api.glUniform2f {
                            f(
                                program.loc_viewport,
                                uniforms.viewport_size[0],
                                uniforms.viewport_size[1],
                            );
                        }
                    }
                    if program.loc_atlas_size >= 0 {
                        if let Some(f) = api.glUniform2f {
                            f(program.loc_atlas_size, atlas_w, atlas_h);
                        }
                    }
                    if program.loc_scale >= 0 {
                        if let Some(f) = api.glUniform1f {
                            f(program.loc_scale, uniforms.scale_factor);
                        }
                    }
                    if program.loc_time >= 0 {
                        if let Some(f) = api.glUniform1f {
                            f(program.loc_time, uniforms.time_sec);
                        }
                    }

                    let (vao, vbo) = if kind >= 5 {
                        (self.fx_vaos[kind - 5], self.fx_vbos[kind - 5].id)
                    } else if kind == 4 {
                        (self.sprite_vao, self.instance_vbos[4].id)
                    } else {
                        (self.vaos[kind], self.instance_vbos[kind].id)
                    };
                    GlApi::req(api.glBindVertexArray, "glBindVertexArray")?(vao);
                    GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_ARRAY_BUFFER, vbo);
                    let (offset, draw_count) = match &filtered {
                        Some(filtered) => (0, (filtered.len() / stride) as GLsizei),
                        None => (array_len * stride, count_i as GLsizei),
                    };
                    self.configure_attributes(kind, offset)?;
                    if draw_count > 0 {
                        GlApi::req(api.glDrawArraysInstanced, "glDrawArraysInstanced")?(
                            GL_TRIANGLE_STRIP,
                            0,
                            4,
                            draw_count,
                        );
                    }
                }
            }

            GlApi::req(api.glBindVertexArray, "glBindVertexArray")?(0);
            GlApi::req(api.glUseProgram, "glUseProgram")?(0);
        }
        Ok(())
    }

    /// Upload a new glyph atlas without rebuilding pipelines (runtime font swap / surface loss).
    pub fn update_atlas(&mut self, atlas: &GlyphAtlas) -> Result<(), String> {
        self.atlas_w = atlas.width;
        self.atlas_h = atlas.height;
        self.atlas_px_range = atlas.px_range;
        self.atlas_pixels = atlas.pixels.clone();
        self.atlas_revision = self.atlas_revision.wrapping_add(1);
        let api = self.api;
        unsafe {
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, self.atlas_tex);
            GlApi::req(api.glPixelStorei, "glPixelStorei")?(GL_UNPACK_ALIGNMENT, 1);
            GlApi::req(api.glTexImage2D, "glTexImage2D")?(
                GL_TEXTURE_2D,
                0,
                GL_R8 as GLint,
                self.atlas_w as GLsizei,
                self.atlas_h as GLsizei,
                0,
                GL_RED,
                GL_UNSIGNED_BYTE,
                self.atlas_pixels.as_ptr().cast(),
            );
        }
        Ok(())
    }

    /// Upload the paged colour-emoji atlas as a `texture2d_array`.
    ///
    /// Zero pages keeps the transparent dummy layer bound, so a scene without
    /// emoji never allocates an RGBA texture.
    pub fn update_emoji(&mut self, atlas: &GlyphAtlas) -> Result<(), String> {
        let layers = atlas.emoji_page_count();
        if layers == 0 {
            return Ok(());
        }
        self.emoji_layers = layers;
        self.atlas_revision = self.atlas_revision.wrapping_add(1);
        let api = self.api;
        unsafe {
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE1);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D_ARRAY, self.emoji_tex);
            GlApi::req(api.glPixelStorei, "glPixelStorei")?(GL_UNPACK_ALIGNMENT, 1);
            GlApi::req(api.glTexImage3D, "glTexImage3D")?(
                GL_TEXTURE_2D_ARRAY,
                0,
                GL_RGBA8 as GLint,
                sofuu_ui::text::EMOJI_PAGE_SIZE as GLsizei,
                sofuu_ui::text::EMOJI_PAGE_SIZE as GLsizei,
                layers as GLsizei,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                atlas.emoji_pixels().as_ptr().cast(),
            );
            for (param, value) in [
                (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
                (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
                (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
            ] {
                GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                    GL_TEXTURE_2D_ARRAY,
                    param,
                    value as GLint,
                );
            }
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
        }
        Ok(())
    }

    /// Upload all `RGBA8` image/SVG atlas pages (`tex_id = 1 + slice`).
    pub fn update_images(&mut self, atlas: &sofuu_ui::images::ImageAtlas) -> Result<(), String> {
        let pages = atlas.pages();
        if pages.is_empty() {
            self.image_layers = 0;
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
        self.image_layers = layers;
        self.atlas_revision = self.atlas_revision.wrapping_add(1);
        let api = self.api;
        unsafe {
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE2);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D_ARRAY, self.image_tex);
            GlApi::req(api.glPixelStorei, "glPixelStorei")?(GL_UNPACK_ALIGNMENT, 1);
            GlApi::req(api.glTexImage3D, "glTexImage3D")?(
                GL_TEXTURE_2D_ARRAY,
                0,
                GL_RGBA8 as GLint,
                w as GLsizei,
                h as GLsizei,
                layers as GLsizei,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                flat.as_ptr().cast(),
            );
            for (param, value) in [
                (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
                (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
                (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
                (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
            ] {
                GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                    GL_TEXTURE_2D_ARRAY,
                    param,
                    value as GLint,
                );
            }
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
        }
        Ok(())
    }

    pub fn image_page_count(&self) -> u32 {
        self.image_layers
    }

    /// Re-create every GPU object after a lost EGL surface/context. Scene state lives in
    /// `sofuu-ui` and is intentionally untouched.
    pub fn rebuild_after_loss(&mut self) -> Result<(), String> {
        self.delete_resources();
        self.init_resources()
    }

    fn delete_resources(&mut self) {
        let api = self.api;
        self.destroy_blur_targets();
        unsafe {
            if let Some(f) = api.glDeleteTextures {
                if self.atlas_tex != 0 {
                    f(1, &self.atlas_tex);
                }
                if self.icon_tex != 0 {
                    f(1, &self.icon_tex);
                }
                if self.emoji_tex != 0 {
                    f(1, &self.emoji_tex);
                }
                if self.image_tex != 0 {
                    f(1, &self.image_tex);
                }
            }
            if let Some(f) = api.glDeleteBuffers {
                if self.clip_ubo != 0 {
                    f(1, &self.clip_ubo);
                }
                if self.corner_vbo != 0 {
                    f(1, &self.corner_vbo);
                }
                for b in &self.instance_vbos {
                    if b.id != 0 {
                        f(1, &b.id);
                    }
                }
                for b in &self.fx_vbos {
                    if b.id != 0 {
                        f(1, &b.id);
                    }
                }
            }
            if let Some(f) = api.glDeleteVertexArrays {
                for v in &self.vaos {
                    if *v != 0 {
                        f(1, v);
                    }
                }
                for v in &self.fx_vaos {
                    if *v != 0 {
                        f(1, v);
                    }
                }
            }
            if let Some(f) = api.glDeleteProgram {
                for p in &self.programs {
                    if p.id != 0 {
                        f(p.id);
                    }
                }
                for p in &self.fx_programs {
                    if p.id != 0 {
                        f(p.id);
                    }
                }
                if self.blur_program.id != 0 {
                    f(self.blur_program.id);
                }
            }
        }
        self.atlas_tex = 0;
        self.icon_tex = 0;
        self.emoji_tex = 0;
        self.image_tex = 0;
        self.image_layers = 0;
        self.sprite_vao = 0;
        self.sprite_program.id = 0;
        self.emoji_layers = 0;
        self.clip_ubo = 0;
        self.corner_vbo = 0;
        self.vaos = [0; 4];
        for b in &mut self.instance_vbos {
            b.id = 0;
            b.capacity = 0;
        }
        self.fx_vaos = [0; 3];
        for b in &mut self.fx_vbos {
            b.id = 0;
            b.capacity = 0;
        }
        self.programs = [Program {
            id: 0,
            loc_viewport: -1,
            loc_atlas_size: -1,
            loc_scale: -1,
            loc_time: -1,
            loc_texel: -1,
            loc_offset: -1,
        }; 4];
        self.fx_programs = [Program {
            id: 0,
            loc_viewport: -1,
            loc_atlas_size: -1,
            loc_scale: -1,
            loc_time: -1,
            loc_texel: -1,
            loc_offset: -1,
        }; 3];
        self.blur_program = Program {
            id: 0,
            loc_viewport: -1,
            loc_atlas_size: -1,
            loc_scale: -1,
            loc_time: -1,
            loc_texel: -1,
            loc_offset: -1,
        };
        self.initialized = false;
    }

    /// Release every half-resolution Kawase scratch slot (context loss, resize).
    fn destroy_blur_targets(&mut self) {
        if let Some(scratch) = self.blur_scratch.take() {
            unsafe {
                for slot in &scratch.slots {
                    if let Some(f) = self.api.glDeleteFramebuffers {
                        f(1, &slot.targets.fbo_a);
                        f(1, &slot.targets.fbo_b);
                    }
                    if let Some(f) = self.api.glDeleteTextures {
                        f(1, &slot.targets.copy_tex);
                        f(1, &slot.targets.tex_a);
                        f(1, &slot.targets.tex_b);
                    }
                }
            }
        }
    }

    /// Allocate the full-res snapshot + half-res ping-pong pair for one LRU
    /// entry. Leaves the previously bound framebuffer untouched only when the
    /// caller restores it; `ensure_blur_scratch` is always called below the
    /// scene's FBO save/restore.
    unsafe fn create_blur_targets(&self, width: u32, height: u32) -> Result<BlurTargets, String> {
        let api = self.api;
        let hw = (width / 2).max(1);
        let hh = (height / 2).max(1);
        let make_tex = |w: u32, h: u32| -> Result<GLuint, String> {
            let mut tex = 0u32;
            GlApi::req(api.glGenTextures, "glGenTextures")?(1, &mut tex);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, tex);
            GlApi::req(api.glTexImage2D, "glTexImage2D")?(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8 as GLint,
                w as GLsizei,
                h as GLsizei,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                std::ptr::null(),
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_MIN_FILTER,
                GL_LINEAR as GLint,
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_MAG_FILTER,
                GL_LINEAR as GLint,
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_WRAP_S,
                GL_CLAMP_TO_EDGE as GLint,
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_WRAP_T,
                GL_CLAMP_TO_EDGE as GLint,
            );
            Ok(tex)
        };
        let copy_tex = make_tex(width, height)?;
        let tex_a = make_tex(hw, hh)?;
        let tex_b = make_tex(hw, hh)?;
        let make_fbo = |tex: GLuint| -> Result<GLuint, String> {
            let mut fbo = 0u32;
            GlApi::req(api.glGenFramebuffers, "glGenFramebuffers")?(1, &mut fbo);
            GlApi::req(api.glBindFramebuffer, "glBindFramebuffer")?(GL_FRAMEBUFFER, fbo);
            GlApi::req(api.glFramebufferTexture2D, "glFramebufferTexture2D")?(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                tex,
                0,
            );
            let status = GlApi::req(api.glCheckFramebufferStatus, "glCheckFramebufferStatus")?(
                GL_FRAMEBUFFER,
            );
            if status != GL_FRAMEBUFFER_COMPLETE {
                return Err(format!(
                    "E_UI_GL_FBO: blur framebuffer incomplete (0x{status:04x})"
                ));
            }
            Ok(fbo)
        };
        let fbo_a = make_fbo(tex_a)?;
        let fbo_b = make_fbo(tex_b)?;
        Ok(BlurTargets {
            width,
            height,
            copy_tex,
            tex_a,
            tex_b,
            fbo_a,
            fbo_b,
        })
    }

    /// Ensure one blob slot exists at `width`x`height`. Slots are allocated
    /// lazily up to `MAX_CACHED_BACKDROPS`; reallocating on a target resize
    /// drops every slot because the snapshot dimensions are baked in.
    fn ensure_blur_scratch(&mut self, width: u32, height: u32) -> Result<(), String> {
        if let Some(s) = &self.blur_scratch {
            if s.width == width && s.height == height {
                return Ok(());
            }
        }
        self.destroy_blur_targets();
        self.blur_scratch = Some(BlurScratch {
            width,
            height,
            slots: Vec::with_capacity(MAX_CACHED_BACKDROPS),
            clock: 0,
        });
        Ok(())
    }

    /// Run one 4-tap Kawase pass from `src_tex` into `fbo`/`dst_tex`.
    unsafe fn draw_blur_pass(
        &mut self,
        fbo: GLuint,
        src_tex: GLuint,
        dst_size: (u32, u32),
        src_size: (u32, u32),
        offset: f32,
    ) -> Result<(), String> {
        let api = self.api;
        GlApi::req(api.glBindFramebuffer, "glBindFramebuffer")?(GL_FRAMEBUFFER, fbo);
        GlApi::req(api.glViewport, "glViewport")?(
            0,
            0,
            dst_size.0 as GLsizei,
            dst_size.1 as GLsizei,
        );
        GlApi::req(api.glUseProgram, "glUseProgram")?(self.blur_program.id);
        if self.blur_program.loc_texel >= 0 {
            if let Some(f) = api.glUniform2f {
                f(
                    self.blur_program.loc_texel,
                    1.0 / src_size.0.max(1) as f32,
                    1.0 / src_size.1.max(1) as f32,
                );
            }
        }
        if self.blur_program.loc_offset >= 0 {
            if let Some(f) = api.glUniform1f {
                f(self.blur_program.loc_offset, offset);
            }
        }
        GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
        GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, src_tex);
        GlApi::req(api.glBindVertexArray, "glBindVertexArray")?(self.vaos[0]);
        GlApi::req(api.glDrawArraysInstanced, "glDrawArraysInstanced")?(GL_TRIANGLE_STRIP, 0, 4, 1);
        Ok(())
    }

    /// Cache hits vs. misses for static-background backdrop blur reuse.
    pub fn blur_cache_stats(&self) -> (u64, u64) {
        (self.blur_cache_hits, self.blur_cache_misses)
    }

    /// True once when an effect/particle shader was bypassed after a compile failure.
    pub fn take_effects_bypassed(&mut self) -> bool {
        let was = self.effects_bypassed;
        self.effects_bypassed = false;
        was
    }

    /// Drop every cached static backdrop blur result (VRAM pressure retry).
    pub fn purge_blur_cache(&mut self) {
        if let Some(scratch) = self.blur_scratch.as_mut() {
            for slot in &mut scratch.slots {
                slot.key = None;
            }
        }
    }

    /// Thin wrapper over the backend-shared key so the GL and Vulkan caches hit
    /// for identical scenes.
    #[allow(clippy::too_many_arguments)]
    fn backdrop_cache_key(
        &self,
        uniforms: &FrameUniforms,
        dl: &DrawList,
        icon_instances: &[sofuu_ui::SpriteInstance],
        cmd_idx: usize,
        fb_w: GLsizei,
        fb_h: GLsizei,
        blur_scale: f32,
    ) -> u64 {
        crate::backend::backdrop_cache_key(
            uniforms,
            dl,
            icon_instances,
            cmd_idx,
            fb_w.max(0) as u32,
            fb_h.max(0) as u32,
            self.atlas_revision,
            blur_scale,
            [0, 0],
        )
    }

    /// Snapshot the framebuffer at a backdrop marker, blur it at half resolution and composite
    /// the SDF-clipped frosted pane back in painter order. Reuses the cached blur texture when
    /// all underlying draws and parameters are unchanged.
    fn apply_backdrop(
        &mut self,
        uniforms: &FrameUniforms,
        fb_w: GLsizei,
        fb_h: GLsizei,
        first: usize,
        blur_scale: f32,
        cache_key: Option<u64>,
    ) -> Result<(), String> {
        if fb_w <= 0 || fb_h <= 0 {
            return Ok(());
        }
        let api = self.api;
        // Save the scene framebuffer before scratch-target creation rebinding it.
        let mut target: GLint = 0;
        unsafe {
            GlApi::req(api.glGetIntegerv, "glGetIntegerv")?(GL_FRAMEBUFFER_BINDING, &mut target);
        }
        self.ensure_blur_scratch(fb_w as u32, fb_h as u32)?;
        // Pick the LRU slot: a hit keeps its blurred texture, a miss re-blurs into
        // the least-recently-used entry (or a fresh one until all 4 exist).
        let hit = cache_key.and_then(|key| {
            self.blur_scratch
                .as_ref()
                .and_then(|scratch| scratch.slots.iter().position(|slot| slot.key == Some(key)))
        });
        let slot_index = match hit {
            Some(index) => {
                self.blur_cache_hits += 1;
                if let Some(scratch) = self.blur_scratch.as_mut() {
                    scratch.clock += 1;
                    let now = scratch.clock;
                    scratch.slots[index].last_used = now;
                }
                index
            }
            None => {
                self.blur_cache_misses += 1;
                let full = self
                    .blur_scratch
                    .as_ref()
                    .map(|scratch| scratch.slots.len() >= MAX_CACHED_BACKDROPS)
                    .unwrap_or(false);
                if full {
                    let index = self
                        .blur_scratch
                        .as_ref()
                        .and_then(|scratch| {
                            scratch
                                .slots
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, slot)| slot.last_used)
                                .map(|(i, _)| i)
                        })
                        .unwrap_or(0);
                    if let Some(scratch) = self.blur_scratch.as_mut() {
                        scratch.clock += 1;
                        let now = scratch.clock;
                        scratch.slots[index].last_used = now;
                        scratch.slots[index].key = None;
                    }
                    index
                } else {
                    // Allocate with an immutable borrow released before the push.
                    let targets = unsafe { self.create_blur_targets(fb_w as u32, fb_h as u32)? };
                    let mut index = 0;
                    if let Some(scratch) = self.blur_scratch.as_mut() {
                        scratch.clock += 1;
                        let now = scratch.clock;
                        scratch.slots.push(BlurSlot {
                            targets,
                            key: None,
                            last_used: now,
                        });
                        index = scratch.slots.len() - 1;
                    }
                    index
                }
            }
        };
        unsafe {
            // Slot creation binds scratch FBOs; restore the caller's scene FBO so
            // `glCopyTexSubImage2D` and the backdrop composite hit it.
            GlApi::req(api.glBindFramebuffer, "glBindFramebuffer")?(
                GL_FRAMEBUFFER,
                target as GLuint,
            );
        }
        let (cache_hit, b) = {
            let Some(scratch) = self.blur_scratch.as_mut() else {
                return Ok(());
            };
            let slot = &mut scratch.slots[slot_index];
            let hit = cache_key.is_some() && slot.key == cache_key;
            (hit, slot.targets)
        };
        let hw = (b.width / 2).max(1);
        let hh = (b.height / 2).max(1);
        unsafe {
            if !cache_hit {
                GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
                GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, b.copy_tex);
                GlApi::req(api.glCopyTexSubImage2D, "glCopyTexSubImage2D")?(
                    GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    0,
                    0,
                    fb_w,
                    fb_h,
                );
                GlApi::req(api.glDisable, "glDisable")?(GL_BLEND);
                self.draw_blur_pass(
                    b.fbo_a,
                    b.copy_tex,
                    (hw, hh),
                    (b.width, b.height),
                    0.5 * blur_scale,
                )?;
                self.draw_blur_pass(b.fbo_b, b.tex_a, (hw, hh), (hw, hh), 1.5 * blur_scale)?;
                self.draw_blur_pass(b.fbo_a, b.tex_b, (hw, hh), (hw, hh), 2.5 * blur_scale)?;

                GlApi::req(api.glBindFramebuffer, "glBindFramebuffer")?(
                    GL_FRAMEBUFFER,
                    target as GLuint,
                );
                GlApi::req(api.glViewport, "glViewport")?(0, 0, fb_w, fb_h);
                GlApi::req(api.glEnable, "glEnable")?(GL_BLEND);
                GlApi::req(api.glBlendFuncSeparate, "glBlendFuncSeparate")?(
                    GL_ONE,
                    GL_ONE_MINUS_SRC_ALPHA,
                    GL_ONE,
                    GL_ONE_MINUS_SRC_ALPHA,
                );
                if let Some(scratch) = self.blur_scratch.as_mut() {
                    scratch.slots[slot_index].key = cache_key;
                }
            }
            GlApi::req(api.glActiveTexture, "glActiveTexture")?(GL_TEXTURE0);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, b.tex_a);

            let program = &self.fx_programs[2];
            GlApi::req(api.glUseProgram, "glUseProgram")?(program.id);
            if program.loc_viewport >= 0 {
                if let Some(f) = api.glUniform2f {
                    f(
                        program.loc_viewport,
                        uniforms.viewport_size[0],
                        uniforms.viewport_size[1],
                    );
                }
            }
            if program.loc_scale >= 0 {
                if let Some(f) = api.glUniform1f {
                    f(program.loc_scale, uniforms.scale_factor);
                }
            }
            GlApi::req(api.glBindVertexArray, "glBindVertexArray")?(self.fx_vaos[2]);
            GlApi::req(api.glBindBuffer, "glBindBuffer")?(GL_ARRAY_BUFFER, self.fx_vbos[2].id);
            self.configure_attributes(7, first * 64)?;
            GlApi::req(api.glDrawArraysInstanced, "glDrawArraysInstanced")?(
                GL_TRIANGLE_STRIP,
                0,
                4,
                1,
            );

            // Glyph sampling expects the atlas on unit 0 for subsequent commands.
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, self.atlas_tex);
        }
        Ok(())
    }

    /// Offscreen FBO helper used by the macOS/EGL golden parity harness.
    pub fn create_offscreen_target(
        &self,
        width: u32,
        height: u32,
    ) -> Result<(GLuint, GLuint), String> {
        let api = self.api;
        unsafe {
            let mut tex = 0u32;
            GlApi::req(api.glGenTextures, "glGenTextures")?(1, &mut tex);
            GlApi::req(api.glBindTexture, "glBindTexture")?(GL_TEXTURE_2D, tex);
            GlApi::req(api.glTexImage2D, "glTexImage2D")?(
                GL_TEXTURE_2D,
                0,
                GL_RGBA8 as GLint,
                width as GLsizei,
                height as GLsizei,
                0,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                std::ptr::null(),
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_MIN_FILTER,
                GL_LINEAR as GLint,
            );
            GlApi::req(api.glTexParameteri, "glTexParameteri")?(
                GL_TEXTURE_2D,
                GL_TEXTURE_MAG_FILTER,
                GL_LINEAR as GLint,
            );
            let mut fbo = 0u32;
            GlApi::req(api.glGenFramebuffers, "glGenFramebuffers")?(1, &mut fbo);
            GlApi::req(api.glBindFramebuffer, "glBindFramebuffer")?(GL_FRAMEBUFFER, fbo);
            GlApi::req(api.glFramebufferTexture2D, "glFramebufferTexture2D")?(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                tex,
                0,
            );
            let status = GlApi::req(api.glCheckFramebufferStatus, "glCheckFramebufferStatus")?(
                GL_FRAMEBUFFER,
            );
            if status != GL_FRAMEBUFFER_COMPLETE {
                return Err(format!(
                    "E_UI_GL_FBO: offscreen framebuffer incomplete (0x{status:04x})"
                ));
            }
            Ok((fbo, tex))
        }
    }

    /// Bind an offscreen target created by [`Self::create_offscreen_target`].
    pub fn bind_offscreen_target(&self, fbo: GLuint) {
        if let Some(f) = self.api.glBindFramebuffer {
            unsafe { f(GL_FRAMEBUFFER, fbo) };
        }
    }

    /// Read an offscreen RGBA8 target bottom-up (OpenGL order).
    pub fn read_offscreen(&self, width: u32, height: u32, out: &mut [u8]) -> Result<(), String> {
        let api = self.api;
        if out.len() < (width * height * 4) as usize {
            return Err("E_UI_GL_READ: output buffer too small".to_string());
        }
        unsafe {
            GlApi::req(api.glReadPixels, "glReadPixels")?(
                0,
                0,
                width as GLsizei,
                height as GLsizei,
                GL_RGBA,
                GL_UNSIGNED_BYTE,
                out.as_mut_ptr().cast(),
            );
        }
        Ok(())
    }

    /// Delete an offscreen target created by [`Self::create_offscreen_target`].
    pub fn destroy_offscreen_target(&self, fbo: GLuint, tex: GLuint) {
        unsafe {
            if let Some(f) = self.api.glDeleteFramebuffers {
                f(1, &fbo);
            }
            if let Some(f) = self.api.glDeleteTextures {
                f(1, &tex);
            }
        }
    }
}

impl Drop for GlesRenderer {
    fn drop(&mut self) {
        if self.initialized {
            self.delete_resources();
        }
    }
}

fn program_log(api: &GlApi, program: GLuint) -> String {
    unsafe {
        let mut len = 0;
        if let Some(f) = api.glGetProgramiv {
            f(program, GL_INFO_LOG_LENGTH, &mut len);
        }
        if len <= 1 {
            return String::new();
        }
        let mut buf = vec![0u8; len as usize];
        if let Some(f) = api.glGetProgramInfoLog {
            f(program, len, std::ptr::null_mut(), buf.as_mut_ptr().cast());
        }
        String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .to_string()
    }
}

fn shader_log(api: &GlApi, shader: GLuint) -> String {
    unsafe {
        let mut len = 0;
        if let Some(f) = api.glGetShaderiv {
            f(shader, GL_INFO_LOG_LENGTH, &mut len);
        }
        if len <= 1 {
            return String::new();
        }
        let mut buf = vec![0u8; len as usize];
        if let Some(f) = api.glGetShaderInfoLog {
            f(shader, len, std::ptr::null_mut(), buf.as_mut_ptr().cast());
        }
        String::from_utf8_lossy(&buf)
            .trim_end_matches('\0')
            .to_string()
    }
}

unsafe fn compile_shader(
    api: &GlApi,
    stage: GLenum,
    source: &str,
    pipeline: &str,
    stage_name: &str,
) -> Result<GLuint, String> {
    let shader = GlApi::req(api.glCreateShader, "glCreateShader")?(stage);
    let c = std::ffi::CString::new(source).map_err(|_| {
        format!("E_UI_GL_SHADER: {pipeline} {stage_name} source contains a NUL byte")
    })?;
    let ptr = c.as_ptr();
    let len = source.len() as GLint;
    GlApi::req(api.glShaderSource, "glShaderSource")?(shader, 1, &ptr, &len);
    GlApi::req(api.glCompileShader, "glCompileShader")?(shader);
    let mut ok = 0;
    GlApi::req(api.glGetShaderiv, "glGetShaderiv")?(shader, GL_COMPILE_STATUS, &mut ok);
    if ok == 0 {
        let log = shader_log(api, shader);
        let _ = api.glDeleteShader.map(|f| f(shader));
        return Err(format!(
            "E_UI_GL_SHADER: {pipeline} {stage_name} compile failed: {log}"
        ));
    }
    Ok(shader)
}

/// Partition the scene's clip rectangles into contiguous windows small enough for the std140
/// `ClipsBlock` UBO. Every clip id in `0..clip_count` appears in exactly one window, in order.
fn clip_windows(clip_count: usize) -> Vec<(usize, usize)> {
    if clip_count <= MAX_CLIPS {
        return vec![(0, clip_count)];
    }
    (0..clip_count)
        .step_by(MAX_CLIPS)
        .map(|base| (base, (clip_count - base).min(MAX_CLIPS)))
        .collect()
}

/// Translate a scene clip id into the slot index used by the current clip window. Returns
/// `None` when the instance belongs to a different window and must be skipped here.
fn clip_in_window(clip: u32, base: usize, count: usize) -> Option<u32> {
    let c = clip as usize;
    if c >= base && c < base + count {
        Some((c - base) as u32)
    } else {
        None
    }
}

fn shader_sources(flavor: GlslFlavor, pipeline: &str) -> (String, String) {
    let body = match flavor {
        GlslFlavor::Desktop330 => sofuu_ui::shaders::GLSL_330_SRC,
        GlslFlavor::Es300 => sofuu_ui::shaders::GLSL_ES3_SRC,
    };
    let vertex = body.replacen(
        "// __SOFUU_PIPELINE_DEFINES__",
        &format!("#define SOFUU_PIPELINE_{pipeline}\n#define SOFUU_VERTEX\n"),
        1,
    );
    let fragment = body.replacen(
        "// __SOFUU_PIPELINE_DEFINES__",
        &format!("#define SOFUU_PIPELINE_{pipeline}\n#define SOFUU_FRAGMENT\n"),
        1,
    );
    (vertex, fragment)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_layout_constants_match_rust_structs() {
        assert_eq!(std::mem::size_of::<QuadInstance>(), QUAD_STRIDE);
        assert_eq!(std::mem::size_of::<RibbonInstance>(), RIBBON_STRIDE);
        assert_eq!(std::mem::size_of::<StrokeInstance>(), STROKE_STRIDE);
        assert_eq!(std::mem::size_of::<sofuu_ui::GlyphInstance>(), GLYPH_STRIDE);
        assert_eq!(std::mem::size_of::<sofuu_ui::EffectQuadInstance>(), 80);
        assert_eq!(std::mem::size_of::<sofuu_ui::ParticleInstance>(), 32);
        assert_eq!(std::mem::size_of::<sofuu_ui::BackdropRegion>(), 64);
        assert_eq!(std::mem::size_of::<sofuu_ui::ClipRect>(), 16);
    }

    #[test]
    fn all_pipeline_shader_pairs_define_expected_entry_stages() {
        for flavor in [GlslFlavor::Desktop330, GlslFlavor::Es300] {
            for pipeline in ["QUAD", "RIBBON", "STROKE", "GLYPH"] {
                let (v, f) = shader_sources(flavor, pipeline);
                assert!(v.contains(&format!("#define SOFUU_PIPELINE_{pipeline}")));
                assert!(v.contains("#define SOFUU_VERTEX"));
                assert!(f.contains("#define SOFUU_FRAGMENT"));
                assert!(v.contains("#version"));
                assert!(f.contains("void main()"));
                // The prose header mentions the marker; the actual placeholder line must be gone.
                assert!(!v
                    .lines()
                    .any(|l| l.trim() == "// __SOFUU_PIPELINE_DEFINES__"));
                assert!(!f
                    .lines()
                    .any(|l| l.trim() == "// __SOFUU_PIPELINE_DEFINES__"));
            }
        }
    }

    #[test]
    fn clip_windows_partition_every_clip_in_order() {
        assert_eq!(clip_windows(0), vec![(0, 0)]);
        assert_eq!(clip_windows(1), vec![(0, 1)]);
        assert_eq!(clip_windows(MAX_CLIPS), vec![(0, MAX_CLIPS)]);
        assert_eq!(
            clip_windows(MAX_CLIPS + 1),
            vec![(0, MAX_CLIPS), (MAX_CLIPS, 1)]
        );

        let total = MAX_CLIPS * 2 + 7;
        let windows = clip_windows(total);
        assert_eq!(windows.len(), 3);
        let mut expected_base = 0;
        for (base, count) in windows {
            assert_eq!(base, expected_base);
            assert!(count > 0 && count <= MAX_CLIPS);
            expected_base += count;
        }
        assert_eq!(expected_base, total);
    }

    #[test]
    fn clip_ids_rebase_into_the_active_window() {
        // Window [256, 512) maps 256..512 to 0..256 and rejects everything else.
        assert_eq!(clip_in_window(255, 256, 256), None);
        assert_eq!(clip_in_window(256, 256, 256), Some(0));
        assert_eq!(clip_in_window(511, 256, 256), Some(255));
        assert_eq!(clip_in_window(512, 256, 256), None);

        // A short tail window still only accepts its own range.
        assert_eq!(clip_in_window(511, 512, 3), None);
        assert_eq!(clip_in_window(514, 512, 3), Some(2));
        assert_eq!(clip_in_window(515, 512, 3), None);
    }

    #[test]
    fn oversized_scene_filters_instances_per_window_without_duplicates() {
        let clip_count = MAX_CLIPS + 3;
        let windows = clip_windows(clip_count);
        let mut seen = vec![0u8; clip_count];
        for (base, count) in windows {
            for clip in 0..clip_count as u32 {
                if let Some(remapped) = clip_in_window(clip, base, count) {
                    assert!(remapped < count as u32);
                    seen[clip as usize] += 1;
                }
            }
        }
        assert!(seen.iter().all(|hits| *hits == 1));
    }
}
