// Win32 UI Automation provider for the Sofuu GPU canvas.
//
// The renderer owns every pixel, so Windows sees one custom HWND. This file
// publishes the engine's accessibility tree through
// IRawElementProviderSimple/Fragment/FragmentRoot and answers WM_GETOBJECT.
// Invoke/SetFocus are translated back into logical canvas points; the engine's
// own hit-testing decides what (if anything) is under that point.

#define WIN32_LEAN_AND_MEAN 1
#include <windows.h>
#include <oleauto.h>
#include <uiautomationcore.h>
#include <uiautomationcoreapi.h>
#include <uiautomationclient.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "windows_uia.h"

typedef struct SofuuUiaProvider SofuuUiaProvider;

typedef struct SofuuUiaHost {
    HWND hwnd;
    SofuuUiaNode* nodes;
    int count;
    int capacity;
    SofuuUiaProvider** providers;
    int provider_capacity;
    float point_queue[32][2];
    int point_head;
    int point_tail;
    int generation;
    int last_count;
    int last_focus;
    volatile LONG refs;
} SofuuUiaHost;

struct SofuuUiaProvider {
    IRawElementProviderSimple simple;
    IRawElementProviderFragment fragment;
    IRawElementProviderFragmentRoot root;
    IInvokeProvider invoke;
    LONG refs;
    SofuuUiaHost* host;
    int index;
};

static HRESULT STDMETHODCALLTYPE prov_QueryInterface(IRawElementProviderSimple* This,
                                                     REFIID riid, void** out);
static ULONG STDMETHODCALLTYPE prov_AddRef(IRawElementProviderSimple* This);
static ULONG STDMETHODCALLTYPE prov_Release(IRawElementProviderSimple* This);
static HRESULT STDMETHODCALLTYPE prov_ProviderOptions(IRawElementProviderSimple* This,
                                                      enum ProviderOptions* out);
static HRESULT STDMETHODCALLTYPE prov_GetPatternProvider(IRawElementProviderSimple* This,
                                                         PATTERNID pattern, IUnknown** out);
static HRESULT STDMETHODCALLTYPE prov_GetPropertyValue(IRawElementProviderSimple* This,
                                                       PROPERTYID property, VARIANT* out);
static HRESULT STDMETHODCALLTYPE prov_HostRawElementProvider(IRawElementProviderSimple* This,
                                                             IRawElementProviderSimple** out);

static HRESULT STDMETHODCALLTYPE frag_QueryInterface(IRawElementProviderFragment* This,
                                                     REFIID riid, void** out);
static ULONG STDMETHODCALLTYPE frag_AddRef(IRawElementProviderFragment* This);
static ULONG STDMETHODCALLTYPE frag_Release(IRawElementProviderFragment* This);
static HRESULT STDMETHODCALLTYPE frag_Navigate(IRawElementProviderFragment* This,
                                               enum NavigateDirection direction,
                                               IRawElementProviderFragment** out);
static HRESULT STDMETHODCALLTYPE frag_GetRuntimeId(IRawElementProviderFragment* This,
                                                   SAFEARRAY** out);
static HRESULT STDMETHODCALLTYPE frag_BoundingRectangle(IRawElementProviderFragment* This,
                                                        struct UiaRect* out);
static HRESULT STDMETHODCALLTYPE frag_EmbeddedRoots(IRawElementProviderFragment* This,
                                                    SAFEARRAY** out);
static HRESULT STDMETHODCALLTYPE frag_SetFocus(IRawElementProviderFragment* This);
static HRESULT STDMETHODCALLTYPE frag_FragmentRoot(IRawElementProviderFragment* This,
                                                   IRawElementProviderFragmentRoot** out);

static HRESULT STDMETHODCALLTYPE root_QueryInterface(IRawElementProviderFragmentRoot* This,
                                                     REFIID riid, void** out);
static ULONG STDMETHODCALLTYPE root_AddRef(IRawElementProviderFragmentRoot* This);
static ULONG STDMETHODCALLTYPE root_Release(IRawElementProviderFragmentRoot* This);
static HRESULT STDMETHODCALLTYPE root_FromPoint(IRawElementProviderFragmentRoot* This,
                                                double x, double y,
                                                IRawElementProviderFragment** out);
static HRESULT STDMETHODCALLTYPE root_GetFocus(IRawElementProviderFragmentRoot* This,
                                               IRawElementProviderFragment** out);

static HRESULT STDMETHODCALLTYPE invoke_QueryInterface(IInvokeProvider* This, REFIID riid,
                                                       void** out);
static ULONG STDMETHODCALLTYPE invoke_AddRef(IInvokeProvider* This);
static ULONG STDMETHODCALLTYPE invoke_Release(IInvokeProvider* This);
static HRESULT STDMETHODCALLTYPE invoke_Invoke(IInvokeProvider* This);

static IRawElementProviderSimpleVtbl kSimpleVtbl = {
    prov_QueryInterface, prov_AddRef, prov_Release,
    prov_ProviderOptions, prov_GetPatternProvider, prov_GetPropertyValue,
    prov_HostRawElementProvider,
};

static IRawElementProviderFragmentVtbl kFragmentVtbl = {
    frag_QueryInterface, frag_AddRef, frag_Release,
    frag_Navigate, frag_GetRuntimeId, frag_BoundingRectangle,
    frag_EmbeddedRoots, frag_SetFocus, frag_FragmentRoot,
};

static IRawElementProviderFragmentRootVtbl kRootVtbl = {
    root_QueryInterface, root_AddRef, root_Release,
    root_FromPoint, root_GetFocus,
};

static IInvokeProviderVtbl kInvokeVtbl = {
    invoke_QueryInterface, invoke_AddRef, invoke_Release, invoke_Invoke,
};

#define PROVIDER_FROM_SIMPLE(p) ((SofuuUiaProvider*)(p))
#define PROVIDER_FROM_FRAGMENT(p) \
    ((SofuuUiaProvider*)((char*)(p) - offsetof(SofuuUiaProvider, fragment)))
#define PROVIDER_FROM_ROOT(p) \
    ((SofuuUiaProvider*)((char*)(p) - offsetof(SofuuUiaProvider, root)))
#define PROVIDER_FROM_INVOKE(p) \
    ((SofuuUiaProvider*)((char*)(p) - offsetof(SofuuUiaProvider, invoke)))

static SofuuUiaHost* host_of(SofuuUiaProvider* p) { return p ? p->host : NULL; }

static float window_scale(HWND hwnd) {
    typedef UINT(WINAPI * PFN_GetDpiForWindow)(HWND);
    static PFN_GetDpiForWindow get_dpi = NULL;
    static int resolved = 0;
    if (!resolved) {
        HMODULE user32 = GetModuleHandleW(L"user32.dll");
        if (user32) get_dpi = (PFN_GetDpiForWindow)GetProcAddress(user32, "GetDpiForWindow");
        resolved = 1;
    }
    UINT dpi = 96;
    if (get_dpi && hwnd) dpi = get_dpi(hwnd);
    if (dpi < 48) dpi = 96;
    return (float)dpi / 96.0f;
}

static const SofuuUiaNode* node_at(SofuuUiaProvider* p) {
    if (!p || !p->host || p->index < 0 || p->index >= p->host->count) return NULL;
    return &p->host->nodes[p->index];
}

static int node_count(SofuuUiaProvider* p) { return p ? p->host->count : 0; }

static SofuuUiaProvider* provider_for(SofuuUiaHost* host, int index);

static SofuuUiaProvider* provider_create(SofuuUiaHost* host, int index) {
    SofuuUiaProvider* p = (SofuuUiaProvider*)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->simple.lpVtbl = &kSimpleVtbl;
    p->fragment.lpVtbl = &kFragmentVtbl;
    p->root.lpVtbl = &kRootVtbl;
    p->invoke.lpVtbl = &kInvokeVtbl;
    p->refs = 1;
    p->host = host;
    p->index = index;
    InterlockedIncrement(&host->refs);
    return p;
}

static void provider_grow(SofuuUiaHost* host, int capacity) {
    if (capacity <= host->provider_capacity) return;
    int next = host->provider_capacity ? host->provider_capacity : 16;
    while (next < capacity) next *= 2;
    SofuuUiaProvider** grown =
        (SofuuUiaProvider**)realloc(host->providers, (size_t)next * sizeof(*grown));
    if (!grown) return;
    memset(grown + host->provider_capacity, 0,
           (size_t)(next - host->provider_capacity) * sizeof(*grown));
    host->providers = grown;
    host->provider_capacity = next;
}

static SofuuUiaProvider* provider_for(SofuuUiaHost* host, int index) {
    if (!host || index < 0 || index >= host->count) return NULL;
    provider_grow(host, index + 1);
    if (!host->providers || index >= host->provider_capacity) return NULL;
    if (!host->providers[index]) host->providers[index] = provider_create(host, index);
    return host->providers[index];
}

static int node_flags(const SofuuUiaNode* n, uint32_t flag) {
    return n && (n->flags & flag) != 0;
}

static const char* node_text(const SofuuUiaNode* n, int which) {
    if (!n) return "";
    switch (which) {
        case 0: return n->id ? n->id : "";
        case 1: return n->label ? n->label : "";
        case 2: return n->value ? n->value : "";
        default: return n->hint ? n->hint : "";
    }
}

static BSTR bstr_of(const char* text) {
    if (!text) return NULL;
    int wide = MultiByteToWideChar(CP_UTF8, 0, text, -1, NULL, 0);
    if (wide <= 1) return SysAllocString(L"");
    wchar_t* buf = (wchar_t*)calloc((size_t)wide, sizeof(wchar_t));
    if (!buf) return NULL;
    MultiByteToWideChar(CP_UTF8, 0, text, -1, buf, wide);
    BSTR out = SysAllocString(buf);
    free(buf);
    return out;
}

static void rect_points(SofuuUiaHost* host, const SofuuUiaNode* n, double out[4]) {
    POINT origin = {0, 0};
    if (host && host->hwnd) ClientToScreen(host->hwnd, &origin);
    float scale = host && host->hwnd ? window_scale(host->hwnd) : 1.0f;
    out[0] = (double)origin.x + (double)n->rect[0] * scale;
    out[1] = (double)origin.y + (double)n->rect[1] * scale;
    out[2] = (double)n->rect[2] * scale;
    out[3] = (double)n->rect[3] * scale;
    if (out[2] < 0.0) out[2] = 0.0;
    if (out[3] < 0.0) out[3] = 0.0;
}

static void queue_point(SofuuUiaHost* host, const SofuuUiaNode* n) {
    if (!host || !n) return;
    int next = (host->point_tail + 1) % 32;
    if (next == host->point_head) return; // full: drop rather than block UIA
    host->point_queue[host->point_tail][0] = n->rect[0] + n->rect[2] * 0.5f;
    host->point_queue[host->point_tail][1] = n->rect[1] + n->rect[3] * 0.5f;
    host->point_tail = next;
}

static int first_child(SofuuUiaHost* host, int index) {
    for (int i = 0; i < host->count; i++)
        if (host->nodes[i].parent == index) return i;
    return -1;
}

static int last_child(SofuuUiaHost* host, int index) {
    int found = -1;
    for (int i = 0; i < host->count; i++)
        if (host->nodes[i].parent == index) found = i;
    return found;
}

static int sibling(SofuuUiaHost* host, int index, int delta) {
    if (index < 0 || index >= host->count) return -1;
    int parent = host->nodes[index].parent;
    int step = delta > 0 ? 1 : -1;
    for (int i = index + step; i >= 0 && i < host->count; i += step)
        if (host->nodes[i].parent == parent) return i;
    return -1;
}

static HRESULT query_interface(SofuuUiaProvider* p, REFIID riid, void** out) {
    if (!out) return E_POINTER;
    *out = NULL;
    if (!p) return E_NOINTERFACE;
    if (IsEqualIID(riid, &IID_IUnknown) || IsEqualIID(riid, &IID_IRawElementProviderSimple)) {
        p->refs++;
        *out = &p->simple;
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IRawElementProviderFragment)) {
        p->refs++;
        *out = &p->fragment;
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IRawElementProviderFragmentRoot) &&
        p->index >= 0 && p->index < node_count(p) && p->host->nodes[p->index].parent < 0) {
        p->refs++;
        *out = &p->root;
        return S_OK;
    }
    if (IsEqualIID(riid, &IID_IInvokeProvider)) {
        const SofuuUiaNode* n = node_at(p);
        if (n && (n->actions & SOFUU_A11Y_INVOKE)) {
            p->refs++;
            *out = &p->invoke;
            return S_OK;
        }
    }
    return E_NOINTERFACE;
}

static HRESULT STDMETHODCALLTYPE prov_QueryInterface(IRawElementProviderSimple* This,
                                                     REFIID riid, void** out) {
    return query_interface(PROVIDER_FROM_SIMPLE(This), riid, out);
}
static ULONG STDMETHODCALLTYPE prov_AddRef(IRawElementProviderSimple* This) {
    return (ULONG)InterlockedIncrement(&PROVIDER_FROM_SIMPLE(This)->refs);
}
static ULONG STDMETHODCALLTYPE prov_Release(IRawElementProviderSimple* This) {
    SofuuUiaProvider* p = PROVIDER_FROM_SIMPLE(This);
    LONG left = InterlockedDecrement(&p->refs);
    if (left == 0) {
        if (p->host) InterlockedDecrement(&p->host->refs);
        free(p);
    }
    return (ULONG)left;
}
static HRESULT STDMETHODCALLTYPE prov_ProviderOptions(IRawElementProviderSimple* This,
                                                      enum ProviderOptions* out) {
    (void)This;
    if (!out) return E_POINTER;
    *out = ProviderOptions_ServerSideProvider | ProviderOptions_UseComThreading;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE prov_GetPatternProvider(IRawElementProviderSimple* This,
                                                         PATTERNID pattern, IUnknown** out) {
    if (!out) return E_POINTER;
    *out = NULL;
    SofuuUiaProvider* p = PROVIDER_FROM_SIMPLE(This);
    const SofuuUiaNode* n = node_at(p);
    if (!n) return S_OK;
    if (pattern == UIA_InvokePatternId && (n->actions & SOFUU_A11Y_INVOKE)) {
        p->refs++;
        *out = (IUnknown*)&p->invoke;
    }
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE prov_GetPropertyValue(IRawElementProviderSimple* This,
                                                       PROPERTYID property, VARIANT* out) {
    if (!out) return E_POINTER;
    VariantInit(out);
    SofuuUiaProvider* p = PROVIDER_FROM_SIMPLE(This);
    const SofuuUiaNode* n = node_at(p);
    if (!n) return S_OK;
    const char* role = n->id ? n->id : "";
    (void)role;
    switch (property) {
        case UIA_NamePropertyId:
            out->vt = VT_BSTR;
            out->bstrVal = bstr_of(
                node_text(n, 1)[0] ? node_text(n, 1) : (n->parent < 0 ? "Sofuu" : ""));
            return S_OK;
        case UIA_AutomationIdPropertyId:
            out->vt = VT_BSTR;
            out->bstrVal = bstr_of(node_text(n, 0));
            return S_OK;
        case UIA_HelpTextPropertyId:
            out->vt = VT_BSTR;
            out->bstrVal = bstr_of(node_text(n, 3));
            return S_OK;
        case UIA_ValueValuePropertyId:
            out->vt = VT_BSTR;
            out->bstrVal = bstr_of(node_text(n, 2));
            return S_OK;
        case UIA_ControlTypePropertyId:
            out->vt = VT_I4;
            out->lVal = n->control_type;
            return S_OK;
        case UIA_IsEnabledPropertyId:
            out->vt = VT_BOOL;
            out->boolVal = node_flags(n, SOFUU_A11Y_ENABLED) ? VARIANT_TRUE : VARIANT_FALSE;
            return S_OK;
        case UIA_IsKeyboardFocusablePropertyId:
            out->vt = VT_BOOL;
            out->boolVal = node_flags(n, SOFUU_A11Y_FOCUSABLE) ? VARIANT_TRUE : VARIANT_FALSE;
            return S_OK;
        case UIA_HasKeyboardFocusPropertyId:
            out->vt = VT_BOOL;
            out->boolVal = node_flags(n, SOFUU_A11Y_FOCUSED) ? VARIANT_TRUE : VARIANT_FALSE;
            return S_OK;
        case UIA_IsPasswordPropertyId:
            out->vt = VT_BOOL;
            out->boolVal = node_flags(n, SOFUU_A11Y_SECURE) ? VARIANT_TRUE : VARIANT_FALSE;
            return S_OK;
        case UIA_IsOffscreenPropertyId:
            out->vt = VT_BOOL;
            out->boolVal = node_flags(n, SOFUU_A11Y_OFFSCREEN) ? VARIANT_TRUE : VARIANT_FALSE;
            return S_OK;
        case UIA_IsControlElementPropertyId:
        case UIA_IsContentElementPropertyId:
            out->vt = VT_BOOL;
            out->boolVal = VARIANT_TRUE;
            return S_OK;
        case UIA_IsInvokePatternAvailablePropertyId:
            out->vt = VT_BOOL;
            out->boolVal = (n->actions & SOFUU_A11Y_INVOKE) ? VARIANT_TRUE : VARIANT_FALSE;
            return S_OK;
        case UIA_BoundingRectanglePropertyId: {
            double rect[4];
            rect_points(p->host, n, rect);
            SAFEARRAY* sa = SafeArrayCreateVector(VT_R8, 0, 4);
            if (!sa) return E_OUTOFMEMORY;
            double* data = NULL;
            SafeArrayAccessData(sa, (void**)&data);
            if (data) memcpy(data, rect, sizeof(rect));
            SafeArrayUnaccessData(sa);
            out->vt = VT_ARRAY | VT_R8;
            out->parray = sa;
            return S_OK;
        }
        default:
            return S_OK;
    }
}

static HRESULT STDMETHODCALLTYPE prov_HostRawElementProvider(IRawElementProviderSimple* This,
                                                             IRawElementProviderSimple** out) {
    if (!out) return E_POINTER;
    *out = NULL;
    SofuuUiaProvider* p = PROVIDER_FROM_SIMPLE(This);
    const SofuuUiaNode* n = node_at(p);
    if (n && n->parent < 0 && p->host && p->host->hwnd)
        return UiaHostProviderFromHwnd(p->host->hwnd, out);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE frag_QueryInterface(IRawElementProviderFragment* This,
                                                     REFIID riid, void** out) {
    return query_interface(PROVIDER_FROM_FRAGMENT(This), riid, out);
}
static ULONG STDMETHODCALLTYPE frag_AddRef(IRawElementProviderFragment* This) {
    return (ULONG)InterlockedIncrement(&PROVIDER_FROM_FRAGMENT(This)->refs);
}
static ULONG STDMETHODCALLTYPE frag_Release(IRawElementProviderFragment* This) {
    return prov_Release(&PROVIDER_FROM_FRAGMENT(This)->simple);
}
static HRESULT STDMETHODCALLTYPE frag_Navigate(IRawElementProviderFragment* This,
                                               enum NavigateDirection direction,
                                               IRawElementProviderFragment** out) {
    if (!out) return E_POINTER;
    *out = NULL;
    SofuuUiaProvider* p = PROVIDER_FROM_FRAGMENT(This);
    SofuuUiaHost* host = host_of(p);
    if (!host || p->index < 0 || p->index >= host->count) return S_OK;
    int target = -1;
    switch (direction) {
        case NavigateDirection_Parent:
            target = host->nodes[p->index].parent;
            break;
        case NavigateDirection_FirstChild:
            target = first_child(host, p->index);
            break;
        case NavigateDirection_LastChild:
            target = last_child(host, p->index);
            break;
        case NavigateDirection_NextSibling:
            target = sibling(host, p->index, 1);
            break;
        case NavigateDirection_PreviousSibling:
            target = sibling(host, p->index, -1);
            break;
        default:
            break;
    }
    if (target < 0) return S_OK;
    SofuuUiaProvider* child = provider_for(host, target);
    if (!child) return E_OUTOFMEMORY;
    child->refs++;
    *out = &child->fragment;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE frag_GetRuntimeId(IRawElementProviderFragment* This,
                                                   SAFEARRAY** out) {
    if (!out) return E_POINTER;
    *out = NULL;
    SofuuUiaProvider* p = PROVIDER_FROM_FRAGMENT(This);
    SAFEARRAY* sa = SafeArrayCreateVector(VT_I4, 0, 2);
    if (!sa) return E_OUTOFMEMORY;
    int* data = NULL;
    SafeArrayAccessData(sa, (void**)&data);
    if (data) {
        data[0] = 3; /* UiaAppendRuntimeId */
        data[1] = p->index + 1;
    }
    SafeArrayUnaccessData(sa);
    *out = sa;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE frag_BoundingRectangle(IRawElementProviderFragment* This,
                                                        struct UiaRect* out) {
    if (!out) return E_POINTER;
    memset(out, 0, sizeof(*out));
    SofuuUiaProvider* p = PROVIDER_FROM_FRAGMENT(This);
    const SofuuUiaNode* n = node_at(p);
    if (!n) return S_OK;
    double rect[4];
    rect_points(p->host, n, rect);
    out->left = rect[0];
    out->top = rect[1];
    out->width = rect[2];
    out->height = rect[3];
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE frag_EmbeddedRoots(IRawElementProviderFragment* This,
                                                    SAFEARRAY** out) {
    (void)This;
    if (!out) return E_POINTER;
    *out = NULL;
    return S_FALSE;
}

static HRESULT STDMETHODCALLTYPE frag_SetFocus(IRawElementProviderFragment* This) {
    SofuuUiaProvider* p = PROVIDER_FROM_FRAGMENT(This);
    const SofuuUiaNode* n = node_at(p);
    if (!n) return UIA_E_ELEMENTNOTAVAILABLE;
    queue_point(p->host, n);
    UiaRaiseAutomationEvent(&p->simple, UIA_AutomationFocusChangedEventId);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE frag_FragmentRoot(IRawElementProviderFragment* This,
                                                   IRawElementProviderFragmentRoot** out) {
    if (!out) return E_POINTER;
    *out = NULL;
    SofuuUiaProvider* p = PROVIDER_FROM_FRAGMENT(This);
    SofuuUiaProvider* root = provider_for(p->host, 0);
    if (!root) return E_OUTOFMEMORY;
    root->refs++;
    *out = &root->root;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE root_QueryInterface(IRawElementProviderFragmentRoot* This,
                                                     REFIID riid, void** out) {
    return query_interface(PROVIDER_FROM_ROOT(This), riid, out);
}
static ULONG STDMETHODCALLTYPE root_AddRef(IRawElementProviderFragmentRoot* This) {
    return (ULONG)InterlockedIncrement(&PROVIDER_FROM_ROOT(This)->refs);
}
static ULONG STDMETHODCALLTYPE root_Release(IRawElementProviderFragmentRoot* This) {
    return prov_Release(&PROVIDER_FROM_ROOT(This)->simple);
}

static HRESULT STDMETHODCALLTYPE root_FromPoint(IRawElementProviderFragmentRoot* This,
                                                double x, double y,
                                                IRawElementProviderFragment** out) {
    if (!out) return E_POINTER;
    *out = NULL;
    SofuuUiaProvider* p = PROVIDER_FROM_ROOT(This);
    SofuuUiaHost* host = host_of(p);
    if (!host) return S_OK;
    int best = 0;
    for (int i = host->count - 1; i >= 0; i--) {
        double rect[4];
        rect_points(host, &host->nodes[i], rect);
        if (x >= rect[0] && y >= rect[1] && x < rect[0] + rect[2] && y < rect[1] + rect[3]) {
            best = i;
            break;
        }
    }
    SofuuUiaProvider* found = provider_for(host, best);
    if (!found) return E_OUTOFMEMORY;
    found->refs++;
    *out = &found->fragment;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE root_GetFocus(IRawElementProviderFragmentRoot* This,
                                               IRawElementProviderFragment** out) {
    if (!out) return E_POINTER;
    *out = NULL;
    SofuuUiaProvider* p = PROVIDER_FROM_ROOT(This);
    SofuuUiaHost* host = host_of(p);
    if (!host) return S_OK;
    int focused = 0;
    for (int i = 0; i < host->count; i++) {
        if (host->nodes[i].flags & SOFUU_A11Y_FOCUSED) {
            focused = i;
            break;
        }
    }
    SofuuUiaProvider* found = provider_for(host, focused);
    if (!found) return E_OUTOFMEMORY;
    found->refs++;
    *out = &found->fragment;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE invoke_QueryInterface(IInvokeProvider* This, REFIID riid,
                                                       void** out) {
    return query_interface(PROVIDER_FROM_INVOKE(This), riid, out);
}
static ULONG STDMETHODCALLTYPE invoke_AddRef(IInvokeProvider* This) {
    return (ULONG)InterlockedIncrement(&PROVIDER_FROM_INVOKE(This)->refs);
}
static ULONG STDMETHODCALLTYPE invoke_Release(IInvokeProvider* This) {
    return prov_Release(&PROVIDER_FROM_INVOKE(This)->simple);
}
static HRESULT STDMETHODCALLTYPE invoke_Invoke(IInvokeProvider* This) {
    SofuuUiaProvider* p = PROVIDER_FROM_INVOKE(This);
    const SofuuUiaNode* n = node_at(p);
    if (!n || !(n->actions & SOFUU_A11Y_INVOKE)) return UIA_E_ELEMENTNOTAVAILABLE;
    queue_point(p->host, n);
    UiaRaiseAutomationEvent(&p->simple, UIA_Invoke_InvokedEventId);
    return S_OK;
}

void* sofuu_uia_attach(HWND hwnd) {
    SofuuUiaHost* host = (SofuuUiaHost*)calloc(1, sizeof(*host));
    if (!host) return NULL;
    host->hwnd = hwnd;
    host->refs = 1;
    host->last_count = -1;
    host->last_focus = -2;
    provider_grow(host, 1);
    if (!host->providers) {
        free(host);
        return NULL;
    }
    host->providers[0] = provider_create(host, 0);
    if (!host->providers[0]) {
        free(host->providers);
        free(host);
        return NULL;
    }
    return host;
}

void sofuu_uia_detach(void* provider) {
    SofuuUiaHost* host = (SofuuUiaHost*)provider;
    if (!host) return;
    if (host->providers) {
        for (int i = 0; i < host->provider_capacity; i++) {
            SofuuUiaProvider* p = host->providers[i];
            if (p) {
                p->host = NULL;
                if (InterlockedDecrement(&p->refs) == 0) free(p);
            }
        }
        free(host->providers);
    }
    for (int i = 0; i < host->capacity; i++) {
        free((void*)host->nodes[i].id);
        free((void*)host->nodes[i].label);
        free((void*)host->nodes[i].value);
        free((void*)host->nodes[i].hint);
    }
    free(host->nodes);
    free(host);
}

static char* dup_utf8(const char* text) {
    if (!text) text = "";
    size_t len = strlen(text);
    char* out = (char*)malloc(len + 1);
    if (!out) return NULL;
    memcpy(out, text, len + 1);
    return out;
}

void sofuu_uia_update(void* provider, const SofuuUiaNode* nodes, int count) {
    SofuuUiaHost* host = (SofuuUiaHost*)provider;
    if (!host) return;
    if (count < 1) count = 1;
    if (count > host->capacity) {
        int next = host->capacity ? host->capacity : 16;
        while (next < count) next *= 2;
        SofuuUiaNode* grown =
            (SofuuUiaNode*)realloc(host->nodes, (size_t)next * sizeof(*grown));
        if (!grown) return;
        memset(grown + host->capacity, 0, (size_t)(next - host->capacity) * sizeof(*grown));
        host->nodes = grown;
        host->capacity = next;
    }
    for (int i = 0; i < host->capacity; i++) {
        if (i < host->count && i < count) continue;
        free((void*)host->nodes[i].id);
        free((void*)host->nodes[i].label);
        free((void*)host->nodes[i].value);
        free((void*)host->nodes[i].hint);
        memset(&host->nodes[i], 0, sizeof(host->nodes[i]));
    }
    for (int i = 0; i < count; i++) {
        SofuuUiaNode copy = nodes[i];
        copy.id = dup_utf8(nodes[i].id);
        copy.label = dup_utf8(nodes[i].label);
        copy.value = dup_utf8(nodes[i].value);
        copy.hint = dup_utf8(nodes[i].hint);
        free((void*)host->nodes[i].id);
        free((void*)host->nodes[i].label);
        free((void*)host->nodes[i].value);
        free((void*)host->nodes[i].hint);
        host->nodes[i] = copy;
    }
    host->count = count;
    host->generation++;
    provider_grow(host, count);
    int focus = -1;
    for (int i = 0; i < count; i++) {
        if (host->nodes[i].flags & SOFUU_A11Y_FOCUSED) {
            focus = i;
            break;
        }
    }
    int count_changed = count != host->last_count;
    int focus_changed = focus != host->last_focus;
    host->last_count = count;
    host->last_focus = focus;
    if (UiaClientsAreListening()) {
        SofuuUiaProvider* root = provider_for(host, 0);
        if (root && count_changed) {
            UiaRaiseStructureChangedEvent(&root->simple, StructureChangeType_ChildrenInvalidated,
                                          NULL, 0);
        }
        if (root && focus_changed && focus >= 0) {
            SofuuUiaProvider* focused = provider_for(host, focus);
            if (focused) {
                UiaRaiseAutomationEvent(&focused->simple, UIA_AutomationFocusChangedEventId);
            }
        }
    }
}

int sofuu_uia_take_action(void* provider, float* out2) {
    SofuuUiaHost* host = (SofuuUiaHost*)provider;
    if (!host || !out2 || host->point_head == host->point_tail) return 0;
    out2[0] = host->point_queue[host->point_head][0];
    out2[1] = host->point_queue[host->point_head][1];
    host->point_head = (host->point_head + 1) % 32;
    return 1;
}

LRESULT sofuu_uia_wm_getobject(void* provider, HWND hwnd, WPARAM wp, LPARAM lp) {
    SofuuUiaHost* host = (SofuuUiaHost*)provider;
    if (!host || (LONG)lp != UiaRootObjectId) return 0;
    SofuuUiaProvider* root = provider_for(host, 0);
    if (!root) return 0;
    root->refs++;
    LRESULT result = UiaReturnRawElementProvider(hwnd, wp, lp, &root->simple);
    prov_Release(&root->simple);
    return result;
}
