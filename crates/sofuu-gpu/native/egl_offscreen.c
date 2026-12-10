// Sofuu EGL offscreen shim (Linux/BSD, E2b).
//
// Creates a surfaceless EGL context (or a 1x1 pbuffer fallback) with no
// window and no display-server dependency. OpenGL ES 3.0 is preferred;
// desktop OpenGL 3.3 Core is used when the driver cannot expose ES3 through
// EGL. The Rust `GlesRenderer` then renders into an FBO and reads pixels back.
//
// Every EGL/GL entry point is resolved through dlopen/dlsym or
// eglGetProcAddress, so the shared library never hard-links a GPU driver.

#define _GNU_SOURCE 1
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void egl_debug(const char* fmt, ...) {
    if (!getenv("SOFUU_EGL_DEBUG")) return;
    va_list ap;
    va_start(ap, fmt);
    fputs("[egl] ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

typedef void* EGLDisplay;
typedef void* EGLContext;
typedef void* EGLSurface;
typedef void* EGLConfig;
typedef void* EGLNativeDisplayType;
typedef int EGLint;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;
typedef intptr_t EGLAttrib;

#define EGL_DEFAULT_DISPLAY ((EGLNativeDisplayType)0)
#define EGL_NO_CONTEXT ((EGLContext)0)
#define EGL_NO_SURFACE ((EGLSurface)0)
#define EGL_NO_DISPLAY ((EGLDisplay)0)

#define EGL_SUCCESS 0x3000
#define EGL_NOT_INITIALIZED 0x3001
#define EGL_BAD_ACCESS 0x3002
#define EGL_BAD_ALLOC 0x3003
#define EGL_BAD_ATTRIBUTE 0x3004
#define EGL_BAD_CONFIG 0x3005
#define EGL_BAD_CONTEXT 0x3006
#define EGL_BAD_CURRENT_SURFACE 0x3007
#define EGL_BAD_DISPLAY 0x3008
#define EGL_BAD_MATCH 0x3009
#define EGL_BAD_NATIVE_PIXMAP 0x300A
#define EGL_BAD_NATIVE_WINDOW 0x300B
#define EGL_BAD_PARAMETER 0x300C
#define EGL_BAD_SURFACE 0x300D

#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD

#define EGL_SURFACE_TYPE 0x3033
#define EGL_PBUFFER_BIT 0x0001
#define EGL_RENDERABLE_TYPE 0x3040
#define EGL_OPENGL_ES2_BIT 0x0004
#define EGL_OPENGL_ES3_BIT 0x0040
#define EGL_OPENGL_BIT 0x0008
#define EGL_RED_SIZE 0x3024
#define EGL_GREEN_SIZE 0x3023
#define EGL_BLUE_SIZE 0x3022
#define EGL_ALPHA_SIZE 0x3021
#define EGL_WIDTH 0x3057
#define EGL_HEIGHT 0x3056
#define EGL_NONE 0x3038

#define EGL_CONTEXT_CLIENT_VERSION 0x3098
#define EGL_CONTEXT_MAJOR_VERSION 0x3098
#define EGL_CONTEXT_MINOR_VERSION 0x30FB
#define EGL_CONTEXT_OPENGL_PROFILE_MASK 0x30FD
#define EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT 0x00000001

#define EGL_OPENGL_ES_API 0x30A0
#define EGL_OPENGL_API 0x30A2

typedef EGLDisplay (*PFN_eglGetDisplay)(EGLNativeDisplayType);
typedef EGLDisplay (*PFN_eglGetPlatformDisplay)(EGLenum, void*, const EGLAttrib*);
typedef EGLDisplay (*PFN_eglGetPlatformDisplayEXT)(EGLenum, void*, const EGLint*);
typedef EGLBoolean (*PFN_eglInitialize)(EGLDisplay, EGLint*, EGLint*);
typedef EGLBoolean (*PFN_eglTerminate)(EGLDisplay);
typedef EGLBoolean (*PFN_eglChooseConfig)(EGLDisplay, const EGLint*, EGLConfig*, EGLint, EGLint*);
typedef EGLContext (*PFN_eglCreateContext)(EGLDisplay, EGLConfig, EGLContext, const EGLint*);
typedef EGLSurface (*PFN_eglCreatePbufferSurface)(EGLDisplay, EGLConfig, const EGLint*);
typedef EGLBoolean (*PFN_eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
typedef EGLBoolean (*PFN_eglBindAPI)(EGLenum);
typedef EGLBoolean (*PFN_eglDestroyContext)(EGLDisplay, EGLContext);
typedef EGLBoolean (*PFN_eglDestroySurface)(EGLDisplay, EGLSurface);
typedef EGLint (*PFN_eglGetError)(void);
typedef void (*EGLProc)(void);
typedef EGLProc (*PFN_eglGetProcAddress)(const char*);

typedef struct SofuuEglOffscreen {
    void* lib;
    void* gl_lib;
    EGLDisplay display;
    EGLContext context;
    EGLSurface surface;
    PFN_eglTerminate terminate;
    PFN_eglDestroyContext destroy_context;
    PFN_eglDestroySurface destroy_surface;
    PFN_eglMakeCurrent make_current;
    PFN_eglGetProcAddress get_proc_address;
    int is_gles;
} SofuuEglOffscreen;

static void* load_egl(void) {
    const char* names[] = {
        "libEGL.so.1",
        "libEGL.so",
        "libEGL.dylib",
        NULL,
    };
    for (int i = 0; names[i]; i++) {
        void* lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (lib) return lib;
    }
    return NULL;
}

static void* egl_sym(void* lib, const char* name) {
    void* p = dlsym(lib, name);
    if (!p) p = dlsym(RTLD_DEFAULT, name);
    return p;
}

static void* egl_proc(PFN_eglGetProcAddress get_proc, void* gl_lib, const char* name) {
    if (get_proc) {
        void* p = (void*)(uintptr_t)get_proc(name);
        if (p) return p;
    }
    if (gl_lib) {
        void* p = dlsym(gl_lib, name);
        if (p) return p;
    }
    return dlsym(RTLD_DEFAULT, name);
}

// Try one API/config/context combination. Returns 1 when the context is
// current; on failure every partially-created object is destroyed.
static int try_api(SofuuEglOffscreen* off, PFN_eglChooseConfig choose_config,
                   PFN_eglCreateContext create_context,
                   PFN_eglCreatePbufferSurface create_pbuffer,
                   EGLenum api, EGLint renderable, const EGLint* context_attribs,
                   int allow_surface) {
    PFN_eglBindAPI bind_api = (PFN_eglBindAPI)egl_sym(off->lib, "eglBindAPI");
    if (bind_api && !bind_api(api)) {
        egl_debug("eglBindAPI(0x%x) failed", api);
        return 0;
    }

    const EGLint config_attribs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, renderable,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_ALPHA_SIZE, 8,
        EGL_NONE,
    };
    EGLConfig config = NULL;
    EGLint count = 0;
    if (!choose_config(off->display, config_attribs, &config, 1, &count) || count < 1) {
        egl_debug("eglChooseConfig failed (count=%d)", count);
        return 0;
    }

    EGLContext ctx = create_context(off->display, config, EGL_NO_CONTEXT, context_attribs);
    if (!ctx) {
        egl_debug("eglCreateContext failed for API 0x%x", api);
        return 0;
    }

    // Surfaceless is the zero-window path. Some drivers still require a
    // drawable even for FBO rendering, so fall back to a 1x1 pbuffer.
    if (off->make_current(off->display, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        egl_debug("current without a surface for API 0x%x", api);
        off->context = ctx;
        off->surface = EGL_NO_SURFACE;
        return 1;
    }
    egl_debug("surfaceless eglMakeCurrent failed for API 0x%x", api);
    if (!allow_surface || !create_pbuffer) {
        off->destroy_context(off->display, ctx);
        return 0;
    }
    const EGLint pbuffer_attribs[] = {
        EGL_WIDTH, 1,
        EGL_HEIGHT, 1,
        EGL_NONE,
    };
    EGLSurface surface = create_pbuffer(off->display, config, pbuffer_attribs);
    if (surface && off->make_current(off->display, surface, surface, ctx)) {
        egl_debug("current with a 1x1 pbuffer for API 0x%x", api);
        off->context = ctx;
        off->surface = surface;
        return 1;
    }
    egl_debug("pbuffer path failed for API 0x%x", api);
    if (surface) off->destroy_surface(off->display, surface);
    off->destroy_context(off->display, ctx);
    return 0;
}

void* sofuu_egl_offscreen_create(void) {
    void* lib = load_egl();
    if (!lib) {
        egl_debug("no libEGL found");
        return NULL;
    }

    PFN_eglGetDisplay get_display = (PFN_eglGetDisplay)egl_sym(lib, "eglGetDisplay");
    PFN_eglGetPlatformDisplay get_platform =
        (PFN_eglGetPlatformDisplay)egl_sym(lib, "eglGetPlatformDisplay");
    PFN_eglGetPlatformDisplayEXT get_platform_ext =
        (PFN_eglGetPlatformDisplayEXT)egl_sym(lib, "eglGetPlatformDisplayEXT");
    PFN_eglInitialize initialize = (PFN_eglInitialize)egl_sym(lib, "eglInitialize");
    PFN_eglChooseConfig choose_config = (PFN_eglChooseConfig)egl_sym(lib, "eglChooseConfig");
    PFN_eglCreateContext create_context = (PFN_eglCreateContext)egl_sym(lib, "eglCreateContext");
    PFN_eglCreatePbufferSurface create_pbuffer =
        (PFN_eglCreatePbufferSurface)egl_sym(lib, "eglCreatePbufferSurface");
    PFN_eglMakeCurrent make_current = (PFN_eglMakeCurrent)egl_sym(lib, "eglMakeCurrent");
    PFN_eglDestroyContext destroy_context =
        (PFN_eglDestroyContext)egl_sym(lib, "eglDestroyContext");
    PFN_eglDestroySurface destroy_surface =
        (PFN_eglDestroySurface)egl_sym(lib, "eglDestroySurface");
    PFN_eglTerminate terminate = (PFN_eglTerminate)egl_sym(lib, "eglTerminate");
    PFN_eglGetProcAddress get_proc =
        (PFN_eglGetProcAddress)egl_sym(lib, "eglGetProcAddress");

    if (!initialize || !choose_config || !create_context || !create_pbuffer ||
        !make_current || !destroy_context || !destroy_surface || !terminate) {
        egl_debug(
            "missing EGL entry points: init=%p choose=%p ctx=%p pbuffer=%p current=%p",
            (void*)initialize, (void*)choose_config, (void*)create_context,
            (void*)create_pbuffer, (void*)make_current);
        dlclose(lib);
        return NULL;
    }

    EGLDisplay display = EGL_NO_DISPLAY;
    if (get_platform) {
        display = get_platform(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
    }
    egl_debug("surfaceless display=%p", display);
    if ((display == EGL_NO_DISPLAY || !initialize(display, NULL, NULL)) && get_platform_ext) {
        display = get_platform_ext(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
        egl_debug("EXT surfaceless display=%p", display);
    }
    if (display == EGL_NO_DISPLAY || !initialize(display, NULL, NULL)) {
        if (get_display) display = get_display(EGL_DEFAULT_DISPLAY);
        egl_debug("default display=%p", display);
    }
    if (display == EGL_NO_DISPLAY || !initialize(display, NULL, NULL)) {
        egl_debug("eglInitialize failed");
        if (display != EGL_NO_DISPLAY) terminate(display);
        dlclose(lib);
        return NULL;
    }

    SofuuEglOffscreen* off = (SofuuEglOffscreen*)calloc(1, sizeof(SofuuEglOffscreen));
    if (!off) {
        terminate(display);
        dlclose(lib);
        return NULL;
    }
    off->lib = lib;
    off->display = display;
    off->terminate = terminate;
    off->destroy_context = destroy_context;
    off->destroy_surface = destroy_surface;
    off->make_current = make_current;
    off->get_proc_address = get_proc;
    off->is_gles = 0;

    // ES 3.0 first: it is what Android/GLES hosts use, and Mesa exposes it
    // even on desktop GPUs. Then desktop GL 3.3 Core.
    const EGLint es_attribs[] = {
        EGL_CONTEXT_CLIENT_VERSION, 3,
        EGL_NONE,
    };
    if (try_api(off, choose_config, create_context, create_pbuffer,
                EGL_OPENGL_ES_API, EGL_OPENGL_ES3_BIT, es_attribs, 1)) {
        off->is_gles = 1;
        off->gl_lib = dlopen("libGLESv2.so.2", RTLD_NOW | RTLD_LOCAL);
        if (!off->gl_lib) off->gl_lib = dlopen("libGLESv2.so", RTLD_NOW | RTLD_LOCAL);
        return off;
    }

    const EGLint gl_attribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE,
    };
    if (try_api(off, choose_config, create_context, create_pbuffer,
                EGL_OPENGL_API, EGL_OPENGL_BIT, gl_attribs, 1)) {
        off->is_gles = 0;
        off->gl_lib = dlopen("libGL.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!off->gl_lib) off->gl_lib = dlopen("libGL.so", RTLD_NOW | RTLD_LOCAL);
        return off;
    }

    terminate(display);
    dlclose(lib);
    free(off);
    return NULL;
}

void sofuu_egl_offscreen_destroy(void* handle) {
    SofuuEglOffscreen* off = (SofuuEglOffscreen*)handle;
    if (!off) return;
    if (off->make_current) {
        off->make_current(off->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    }
    if (off->surface != EGL_NO_SURFACE && off->destroy_surface) {
        off->destroy_surface(off->display, off->surface);
    }
    if (off->context != EGL_NO_CONTEXT && off->destroy_context) {
        off->destroy_context(off->display, off->context);
    }
    if (off->display != EGL_NO_DISPLAY && off->terminate) {
        off->terminate(off->display);
    }
    if (off->gl_lib) dlclose(off->gl_lib);
    if (off->lib) dlclose(off->lib);
    free(off);
}

int sofuu_egl_offscreen_make_current(void* handle) {
    SofuuEglOffscreen* off = (SofuuEglOffscreen*)handle;
    if (!off || !off->make_current || off->display == EGL_NO_DISPLAY ||
        off->context == EGL_NO_CONTEXT) {
        return 0;
    }
    return off->make_current(off->display, off->surface, off->surface, off->context) ? 1 : 0;
}

int sofuu_egl_offscreen_is_gles(void* handle) {
    SofuuEglOffscreen* off = (SofuuEglOffscreen*)handle;
    return off ? off->is_gles : 0;
}

void* sofuu_egl_offscreen_proc(void* handle, const char* name) {
    SofuuEglOffscreen* off = (SofuuEglOffscreen*)handle;
    if (!off || !name) return NULL;
    return egl_proc(off->get_proc_address, off->gl_lib, name);
}
