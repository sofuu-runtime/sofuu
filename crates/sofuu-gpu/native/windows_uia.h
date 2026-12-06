// Sofuu Windows UIA bridge: flat semantic nodes shared with the Rust backend.
#ifndef SOFUU_WINDOWS_UIA_H
#define SOFUU_WINDOWS_UIA_H

#include <stdint.h>

#ifdef _WIN32
#include <windows.h>
#endif

#define SOFUU_A11Y_ENABLED 1u
#define SOFUU_A11Y_FOCUSABLE 2u
#define SOFUU_A11Y_FOCUSED 4u
#define SOFUU_A11Y_SECURE 8u
#define SOFUU_A11Y_OFFSCREEN 16u

#define SOFUU_A11Y_INVOKE 1u
#define SOFUU_A11Y_TOGGLE 2u
#define SOFUU_A11Y_EXPAND 4u
#define SOFUU_A11Y_SET_VALUE 8u

typedef struct SofuuUiaNode {
    const char* id;
    const char* label;
    const char* value;
    const char* hint;
    float rect[4];
    int32_t parent;
    int32_t control_type;
    uint32_t atspi_role;
    uint32_t flags;
    uint32_t actions;
} SofuuUiaNode;

#ifdef _WIN32
void* sofuu_uia_attach(HWND hwnd);
void sofuu_uia_detach(void* provider);
void sofuu_uia_update(void* provider, const SofuuUiaNode* nodes, int count);
int sofuu_uia_take_action(void* provider, float* out2);
LRESULT sofuu_uia_wm_getobject(void* provider, HWND hwnd, WPARAM wp, LPARAM lp);
#endif

#endif
