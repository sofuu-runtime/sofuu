// Sofuu EGL host-surface shim (Mode B: Linux / Android).
//
// Wraps an EXISTING host-owned EGLDisplay / EGLSurface / EGLContext. Unlike
// egl_offscreen.c nothing is created or destroyed here: the host owns the
// window, the config and the context lifetime. Every EGL/GL entry point is
// resolved through dlopen/dlsym or eglGetProcAddress, so libsofuu never
// hard-links a GPU driver. The host must keep the context current on this
// thread (sofuu calls eglMakeCurrent defensively before issuing GL calls).
#define _GNU_SOURCE 1
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void* EGLDisplay;
typedef void* EGLContext;
typedef void* EGLSurface;
typedef unsigned int EGLBoolean;

typedef EGLBoolean (*PFN_eglMakeCurrent)(EGLDisplay, EGLSurface, EGLSurface, EGLContext);
typedef EGLBoolean (*PFN_eglSwapBuffers)(EGLDisplay, EGLSurface);
typedef EGLBoolean (*PFN_eglBindAPI)(unsigned int);
typedef void* (*PFN_eglGetProcAddress)(const char*);
typedef const unsigned char* (*PFN_glGetString)(unsigned int);

#define SOFUU_GL_VERSION 0x1F02

typedef struct SofuuEglSurface {
    void* lib;
    void* gl_lib;
    EGLDisplay display;
    EGLSurface surface;
    EGLContext context;
    PFN_eglMakeCurrent make_current;
    PFN_eglSwapBuffers swap;
    PFN_eglGetProcAddress get_proc_address;
    int is_gles;
    int is_gles_known;
} SofuuEglSurface;

static void* sofuu_egl_load_lib(void) {
    const char* names[] = {
#ifdef __ANDROID__
        "libEGL.so",
#endif
        "libEGL.so.1",
        "libEGL.so",
        NULL,
    };
    for (int i = 0; names[i]; i++) {
        void* lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (lib) return lib;
    }
    return NULL;
}

static void* sofuu_egl_load_gl_lib(void) {
    const char* names[] = {
#ifdef __ANDROID__
        "libGLESv3.so",
        "libGLESv2.so",
#endif
        "libGLESv2.so.2",
        "libGLESv2.so",
        "libGL.so.1",
        "libGL.so",
        NULL,
    };
    for (int i = 0; names[i]; i++) {
        void* lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
        if (lib) return lib;
    }
    return NULL;
}

static void* egl_surface_proc(SofuuEglSurface* s, const char* name) {
    if (!s || !name) return NULL;
    if (s->get_proc_address) {
        void* p = (void*)(uintptr_t)s->get_proc_address(name);
        if (p) return p;
    }
    if (s->gl_lib) {
        void* p = dlsym(s->gl_lib, name);
        if (p) return p;
    }
    return dlsym(RTLD_DEFAULT, name);
}

void* sofuu_egl_surface_create(void* display, void* surface, void* context) {
    if (!display || !surface || !context) return NULL;
    void* lib = sofuu_egl_load_lib();
    if (!lib) return NULL;
    SofuuEglSurface* s = (SofuuEglSurface*)calloc(1, sizeof(SofuuEglSurface));
    if (!s) {
        dlclose(lib);
        return NULL;
    }
    s->lib = lib;
    s->display = display;
    s->surface = surface;
    s->context = context;
    s->make_current = (PFN_eglMakeCurrent)dlsym(lib, "eglMakeCurrent");
    s->swap = (PFN_eglSwapBuffers)dlsym(lib, "eglSwapBuffers");
    s->get_proc_address = (PFN_eglGetProcAddress)dlsym(lib, "eglGetProcAddress");
    if (!s->make_current) {
        dlclose(lib);
        free(s);
        return NULL;
    }
    s->gl_lib = sofuu_egl_load_gl_lib();
    return s;
}

void sofuu_egl_surface_destroy(void* handle) {
    if (!handle) return;
    SofuuEglSurface* s = (SofuuEglSurface*)handle;
    // Never destroy the host's EGL context/surface/display: only our wrappers.
    if (s->gl_lib) dlclose(s->gl_lib);
    if (s->lib) dlclose(s->lib);
    free(s);
}

int sofuu_egl_surface_make_current(void* handle) {
    if (!handle) return 0;
    SofuuEglSurface* s = (SofuuEglSurface*)handle;
    return s->make_current(s->display, s->surface, s->surface, s->context) ? 1 : 0;
}

int sofuu_egl_surface_present(void* handle) {
    if (!handle) return 0;
    SofuuEglSurface* s = (SofuuEglSurface*)handle;
    if (!s->swap) return 1; // no swap needed / host presents off-thread
    return s->swap(s->display, s->surface) ? 1 : 0;
}

void* sofuu_egl_surface_proc(void* handle, const char* name) {
    if (!handle) return NULL;
    return egl_surface_proc((SofuuEglSurface*)handle, name);
}

int sofuu_egl_surface_is_gles(void* handle) {
    if (!handle) return 0;
    SofuuEglSurface* s = (SofuuEglSurface*)handle;
    if (s->is_gles_known) return s->is_gles;
    s->is_gles_known = 1;
    s->is_gles = 0;
    if (!s->make_current || !s->make_current(s->display, s->surface, s->surface, s->context)) {
        return 0;
    }
    PFN_glGetString get_string = (PFN_glGetString)egl_surface_proc(s, "glGetString");
    if (!get_string) return 0;
    const unsigned char* v = get_string(SOFUU_GL_VERSION);
    if (v && strstr((const char*)v, "OpenGL ES") != NULL) s->is_gles = 1;
    return s->is_gles;
}
