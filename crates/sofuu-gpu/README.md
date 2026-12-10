# `sofuu-gpu` — Native window + GPU backends

Direct, dependency-light windowing and 2D GPU compositing for the Sofuu UI. One shared
`UiEngine` loop (`src/loop_core.rs`) drives every platform through the
`NativeWindowBackend` trait (`src/backend/mod.rs`); the scene, springs and input semantics are
identical everywhere.

No `winit`, no `wgpu`, no Skia/ANGLE/WebView. The OS window and GPU API are reached through a
small C shim compiled per target plus dynamically resolved entry points, so the crate has no
hard link-time dependency on Wayland, X11, EGL, GLES, GL, Vulkan or Win32 window libraries.

## Backends

| Target | Window / context | Default renderer | Optional renderer |
| :--- | :--- | :--- | :--- |
| macOS | AppKit `NSWindow` + `CAMetalLayer` | Metal | — |
| iOS | host-drawn `CAMetalLayer` (`GpuUiMetalView`) | Metal (host-drawn) | — |
| Linux / BSD | Wayland `xdg_wm_base`, X11 fallback; EGL | GLES 3.0, then desktop GL 3.3 | Vulkan 1.1 via `SOFUU_UI_BACKEND=vulkan` |
| Windows | Win32 `HWND`; WGL | desktop GL 3.3 Core | Vulkan 1.1 via `SOFUU_UI_BACKEND=vulkan` |
| Android | host-attached `ANativeWindow`; EGL | GLES 3.0 | Vulkan 1.1 via `SOFUU_UI_BACKEND=vulkan` |

iOS never creates an `NSWindow`/`UIWindow` inside `sofuu-gpu`: `compiled_backend_family()`
reports `"metal (host-drawn)"`, `create_window` returns `E_UI_HOST_DRAWN`, and the Swift
`GpuUiMetalView` owns the `CAMetalLayer` and session loop.

The same renderer also has headless paths: Metal, GL 3.3 (CGL on macOS),
Vulkan/MoltenVK and the software rasterizer render into an offscreen target and
read back RGBA8. `SOFUU_EMU_RENDERER` selects the emulator's backend (`auto`
resolves to Metal on macOS; `vulkan` and `software` are explicit), and
`SOFUU_GPU_GL_OFFSCREEN=1` runs the GL 3.3 CGL parity gate. On MoltenVK the
Vulkan offscreen captures are byte-identical to Metal, and the dark capture is
clean under `VK_LAYER_KHRONOS_validation`; native Linux/Windows Vulkan
validation is still pending.

On Wayland, `wp_fractional_scale_v1` plus `wp_viewporter` keep `buffer_scale=1` and declare the
logical size through the viewport destination, as the protocol requires; the buffer is rendered
at `logical * scale`. Without fractional-scale support, integer scales use
`wl_surface.set_buffer_scale` so the compositor samples the buffer 1:1.

The GL/GLES renderer is one Rust implementation (`src/backend/gles.rs`) with dynamically loaded
entry points. It uses a shared 4-vertex corner quad, eight instanced pipelines (quad, ribbon,
stroke, glyph plus the `sofuu.fx` effect, particle, backdrop and Kawase-blur passes), streaming
instance VBOs, an `R8` glyph atlas, and a `std140` clip UBO capped at 256 `vec4` clip rectangles.
Scenes with more clips are split into ordered clip windows automatically.

Vulkan (`src/backend/vulkan.rs`) is a raw dynamic `libvulkan` / `vulkan-1.dll` loader. Instances
and clips are `std430` storage buffers; per-draw `base_instance` travels in a 32-byte push
constant, so no `shaderDrawParameters` feature is required. The swapchain prefers MAILBOX when
the surface advertises it, falls back to FIFO otherwise, and retries FIFO if a MAILBOX
swapchain cannot be created. Precompiled SPIR-V modules are committed under
`src/shaders/spirv/`; builds never invoke `glslc`/`shaderc`.

Vulkan runs the full `BackdropBlur` path used by Metal and GL/GLES: it copies the current colour
image into a scratch snapshot, downsamples through three half-res Kawase passes, and samples the
result in the SDF backdrop shader before resuming the main render pass. Static backdrops use the
same bounded 4-slot cache (`MAX_CACHED_BACKDROPS = 4`) as Metal and GLES, keyed per command,
blur scale and prior-command hash, so stacked sheets do not re-blur unchanged content.

If Vulkan initialization fails (missing loader or ICD, unsupported surface, no suitable queue),
the backend logs the reason and falls back to GL/GLES without aborting.

## Environment variables

| Variable | Effect |
| :--- | :--- |
| `SOFUU_UI_BACKEND=vulkan` | Try the direct Vulkan renderer first (Linux/Windows/Android). Falls back to GL/GLES on any initialization failure. |
| `SOFUU_UI_SCALE=1.5` | Override the compositor/DPI scale on Linux (Wayland/X11); values outside `1.0..=4.0` clamp to the nearest bound. |
| `SOFUU_UI_FULLSCREEN=1` | Kiosk/fullscreen mode: Wayland `xdg_toplevel.set_fullscreen`, X11 `_NET_WM_STATE_FULLSCREEN` plus a screen-sized fallback, Win32 borderless monitor fullscreen. Android is always fullscreen. |
| `SOFUU_GPU_SKIP_NATIVE=1` | Build-time escape hatch: skip the native C shims and compile only Rust. Useful for cross-`cargo check` on a host without a target C toolchain; the resulting library cannot open a window. |

`SOFUU_UI_DRM=1` direct DRM/KMS scanout is **not implemented**. Use `SOFUU_UI_FULLSCREEN=1`
under a Wayland/X11 kiosk compositor for robotics/edge dashboards.

### Known limitations

- **X11 smooth scrolling:** the fallback still translates core button `4`–`7` wheel events, and
  now also queries XInput2 scroll valuators when `libXi` is present, so two-finger touchpad
  deltas arrive as `Scroll`. Pointer-button routing is unchanged when XI2 is unavailable.
- **X11 DPI:** `Xft.dpi`/`SOFUU_UI_SCALE` is sampled at creation and re-read on
  `ConfigureNotify`; when `libXrandr` is present, `RRScreenChangeNotify` refreshes Xlib's screen
  metrics and emits a scale `Resize` after the window moves between outputs.
- **Wayland key repeat:** `wl_keyboard.repeat_info` arms a poll-deadline timer on key press,
  emits repeated `KeyDown` events while held, and disarms on key release or focus loss.
- **Wayland without `wp_viewporter`:** fractional scales fall back to the nearest integer
  `wl_output.scale`; 125%/150% output is only exact when the compositor advertises
  `wp_viewporter`.
- **Wayland integer-scale fallback:** without `wp_fractional_scale_v1`, every entered output is
  tracked through `wl_surface.enter`/`leave`, so moving the window to a monitor with a different
  integer scale updates live. Before any output is entered the current scale is kept rather than
  resetting to 1.
- **Android input:** the host owns `AInputQueue`/`AMotionEvent`/`AKeyEvent` and forwards them
  through `sofuu_ui_android_push_*`. `sofuu_ui_android_push_motion_id` carries the contact id,
  and an optional `AInputQueue` attach/pump pair supports standalone NDK hosts. The engine
  tracks up to 10 contacts; the lowest id is the primary contact and drives the existing
  single-pointer state machine.
- **Android touch scrolling:** drags arrive as `PointerDown`/`PointerMove`/`PointerUp`; scroll
  containers consume the host's explicit `sofuu_ui_android_push_scroll` deltas.
- **Vulkan** is opt-in (`SOFUU_UI_BACKEND=vulkan`) for windowed hosts and has not been
  exercised against a real window-system ICD on this development host. The offscreen Vulkan
  path has run on MoltenVK; windowed Vulkan on Linux/Windows/Android still falls back to
  GL/GLES on any initialization failure.
- **Vulkan runtime:** the full `BackdropBlur` chain is implemented and its four offscreen
  tests pass on the Raspberry Pi 5 Broadcom ICD with `VK_LAYER_KHRONOS_validation` and 0
  validation errors (2026-12-08). On the macOS development host `vulkaninfo` still reports
  `XPC_ERROR_CONNECTION_INVALID` and `vkCreateGraphicsPipelines` returns `VkResult -3` — a host
  MoltenVK/Metal-compiler failure, not a missing Vulkan path. The windowed Vulkan path has not
  been exercised against a real window-system ICD.

## Threading and pacing

- Thread 0 owns the window, EGL/WGL/Vulkan context and every GPU object.
- Threads 1+ push `ScenePatch` values through `UiHandle`; `push_patch` sends over `mpsc` and
  calls the platform wake function (`eventfd`/pipe write, `PostMessageW(WM_APP+1)`,
  `sofuu_macos_wake`) to interrupt the OS wait immediately.
- While springs, kinetic scroll or pending patches keep the scene dirty, Thread 0 polls with a
  `<= 1/120 s` deadline. Once settled it blocks indefinitely in `poll()` /
  `MsgWaitForMultipleObjectsEx` / `nextEventMatchingMask` — 0% CPU/GPU at idle.
- DPI changes arrive as `Resize` events and update `FrameUniforms.scale_factor`, so a window
  dragged between 100%/150%/200% monitors stays sharp without restarting.

## Building

The Rust crate is `cdylib` + `rlib`. `build.rs` compiles exactly one native shim per target:

- macOS: `native/macos_metal.m` (Objective-C ARC), AppKit/Metal/QuartzCore frameworks.
- Linux/BSD: `native/linux_wayland_egl.c`, links only `libdl`/`libm`; every display/GPU library
  is `dlopen`ed at runtime.
- Windows: `native/windows_win32_gl.c`, links `user32`, `gdi32`, `opengl32`; `dwmapi.dll` is
  loaded dynamically.
- Android: `native/android_egl.c`; the NDK toolchain is auto-detected from `ANDROID_NDK_HOME`,
  `ANDROID_NDK_ROOT`, `ANDROID_HOME/ndk`, `~/Library/Android/sdk/ndk` or `~/Android/Sdk/ndk`.

On Debian/Ubuntu the runtime packages are typically:

```sh
sudo apt install libwayland-client0 libwayland-egl1 libegl1 libgles2 libgl1 \
                 libxkbcommon0 libx11-6
```

No `-dev` packages are needed to build or run; the C shim declares the ABI it uses.

`cargo build -p sofuu-gpu` also builds **`sofuu-library`**, the separate Design Mode
catalog window. The emulator launches it with `--stdio` and speaks private JSON lines;
`--probe` prints the catalog without opening a window and `--auto-pick <entry>` is the
engine-native CI smoke. `make` copies it next to `sofuu`/`sofuu-emu`, and
`SOFUU_LIBRARY_BIN` overrides discovery.

macOS windowed Design Mode (D5) hosts the GPU panel in a second `CAMetalLayer`
inside the strip: `sofuu_macos_strip_panel_size` reports the viewport and
`sofuu_macos_strip_render_panel` renders the panel `DrawList` through the same
Metal pipelines. The panel is a `sofuu-ui` scene compiled by `UiEngine`, never
merged into the app draw list or captures; clicks arrive as
`panel:click:<x>:<y>` strip actions. The native strip design controls are gone.
Windows/Linux use the same `design:*` routes through their E6 strip hosts
(`windows_win32_gl.c`/`linux_wayland_egl.c`); physical panel validation is still pending on those
hosts.

## Android host integration

Android cannot create an Activity on its own. The host attaches an `ANativeWindow` before
opening the UI:

```c
sofuu_ui_android_attach_surface(window, width, height, density_scale);
sofuu_ui_run_json(/* ... */);                       // Thread 0
sofuu_ui_android_push_motion(action, x, y);         // host input thread
sofuu_ui_android_push_scroll(x, y, dx, dy);
sofuu_ui_android_push_key(keycode, modifiers);  // modifiers = SOFUU_MOD_* bits
sofuu_ui_android_push_text("hello");
sofuu_ui_android_push_close();
```

Key events on every platform carry the `SOFUU_MOD_*` bitmask (`Shift = 1`, `Ctrl = 2`, `Alt = 4`,
`Meta = 8`). Linux derives it from `xkb_state` / the X11 state mask, Windows from
`GetKeyState`, Android from the `modifiers` argument above.

`width` and `height` are logical (dp) units and `density_scale` is the display density, so the
attached surface must be `width * density_scale` by `height * density_scale` physical pixels.
`sofuu_ui_android_surface_changed` re-attaches a new surface after rotation / `SurfaceView`
recreation. The `UiEngine` scene, springs and scroll offsets survive; only GPU surface resources
are rebuilt. With Vulkan selected, the `VkSurfaceKHR` is recreated against the new
`ANativeWindow`.

## Shaders

The Metal sources are the reference. GL/GLES and Vulkan keep the same geometry, SDF and
premultiplied-alpha math:

- `sofuu_ui::shaders::METAL_SRC` (`sofuu-ui/shaders/msl/ui_shaders.metal`) — Metal reference kernels (quad, ribbon, stroke, glyph,
  effect, particle, backdrop, Kawase blur).
- `sofuu_ui::shaders::GLSL_330_SRC` (`sofuu-ui/shaders/glsl/ui_shaders_330.glsl`) — desktop OpenGL 3.3 Core (one source compiled eight
  times with `SOFUU_PIPELINE_*` / `SOFUU_VERTEX|FRAGMENT` defines).
- `sofuu_ui::shaders::GLSL_ES3_SRC` (`sofuu-ui/shaders/glsl/ui_shaders_es3.glsl`) — OpenGL ES 3.0 (same eight pipelines as 330).
- `sofuu_ui::shaders::GLSL_450_SRC` (`sofuu-ui/shaders/glsl/ui_shaders_450.glsl`) + `src/shaders/spirv/*.spv` — Vulkan 1.1 (quad, ribbon,
  stroke, glyph, effect, particle, backdrop and blur).
- `src/shaders/generate_spirv.sh` — regenerate the committed SPIR-V modules (requires
  `glslangValidator`; not used by normal builds).

Blending is premultiplied alpha on every API:
`glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)` and the
Metal equivalent `sourceRGB = One`, `destinationRGB = OneMinusSourceAlpha`. Framebuffers are
non-sRGB UNORM (`BGRA8Unorm` on Metal, `RGBA8`/`BGRA8` UNORM elsewhere) so theme colors match
bit-for-bit.

## Tests and verification

Run:

```sh
cargo test -p sofuu-gpu
cargo check -p sofuu-gpu --examples
```

Unit tests cover shader source/entry-stage generation, SPIR-V headers and entry-point stages,
push-constant/SSBO struct layouts, descriptor bindings, `base_instance` presence, and GL clip
window partitioning/remapping.

`tests/gl330_offscreen.rs` is a real GPU execution test: it creates a macOS CGL Core Profile
context, compiles all eight GLSL 330 pipelines on the driver, renders into an `RGBA8` FBO and
checks solid fill, clipping, >256-clip window rebasing, premultiplied blending, effect/particle
emission and a frosted backdrop pane by reading pixels back. `tests/metal_gl_parity.rs` renders
the same deterministic `DrawList` scenes through Metal and GL 3.3 and compares every RGBA8 byte
at 1x, 1.5x and 2x scale, enforcing the ≤1 LSB G2 gate. Its
`static_backdrop_blur_caches_across_metal_and_gl` case also asserts identical 4-slot backdrop
cache statistics and a zero-pixel difference on the second frame. It also renders a real `UiEngine`
component scene: quads and strokes are byte-identical and glyph coverage masks match, while
minified SDF text edges differ by at most 75/255 on under 0.05% of pixels (Metal/GL rasterizer
subpixel snapping on a 64 px atlas cell drawn at ~20 px). macOS implements OpenGL on top of
Metal and needs the `MTLCompiler` XPC service; sandboxed/background agent sessions cannot reach
it and the driver aborts the process, so the tests are opt-in and must be run from a normal GUI
login session:

```sh
SOFUU_GPU_GL_OFFSCREEN=1 cargo test -p sofuu-gpu --test gl330_offscreen -- --nocapture
SOFUU_GPU_GL_OFFSCREEN=1 cargo test -p sofuu-gpu --test metal_gl_parity -- --nocapture
```

`examples/fx_showcase.rs` exercises the whole `sofuu.fx` decorator set in a live window, and its
headless mode prints the CPU compile delta for the animated scene plus the reduced-motion idle
gate (the GPU half of the frame budget belongs to the emulator perf capture):

```sh
SOFUU_FX_BENCH=1 cargo run -p sofuu-gpu --example fx_showcase
```

Cross-target checks used during development (with the native shims compiled):

```sh
cargo check -p sofuu-gpu --target x86_64-unknown-linux-gnu   # zig cc wrappers
cargo check -p sofuu-gpu --target x86_64-pc-windows-gnu      # MinGW
cargo check -p sofuu-gpu --target aarch64-linux-android      # NDK autodetect
```

### Verification matrix (2026-12-08)

| Area | Status |
| :--- | :--- |
| macOS Metal `cargo check` / `cargo test` | Historical (2026-12-06): `57` lib tests total (`53` passed, `4` Vulkan offscreen host-blocked) + opt-in GPU parity tests. The Pi run below now covers all `58` lib tests, including the four Vulkan offscreen cases. |
| GLSL 330 / ES3 syntax | Validated with `glslangValidator`; 330/ES3 compile all eight pipeline pairs, Vulkan GLSL compiles all eight (including backdrop/blur). |
| SPIR-V modules | All 16 committed modules re-generated byte-identically and validated for magic, stage and bindings. |
| Linux Wayland/X11 + EGL runtime | **Verified on Raspberry Pi 5 (2026-12-08)** — Debian 13, V3D 7.1.7.0 / Mesa 26.2.2, labwc Wayland. `SOFUU_EMU_RENDERER=auto` selects `egl`; explicit `egl` is byte-identical to `auto` (1080×2400, SHA-256 `198c741f…`) and about `2.1×` faster than software (`48.5 ms` vs `102.4 ms` `render_ms`); the four-slot GLES backdrop cache test passes on EGL; the windowed `v2_window` journey passes `19/19` through a real EGL window when the labwc output is on (an idle output stops frame callbacks). X11 itself was not exercised (Wayland session only). |
| Windows Win32/WGL runtime | **Unverified** — cross-compiled and syntax-checked only. |
| Android EGL/GLES runtime | **Unverified** — cross-compiled and syntax-checked only; no device/emulator run. |
| Vulkan offscreen (Broadcom V3D) | **Passed on Raspberry Pi 5 (2026-12-08)** — all four `vulkan_` tests (context creation, opaque-layer replacement, RGBA/icon rendering, deterministic backdrop blur/cache) pass against the Broadcom ICD with `VK_LAYER_KHRONOS_validation` and **0 validation errors**. The macOS `vkCreateGraphicsPipelines`/`XPC_ERROR_CONNECTION_INVALID` block remains host-specific to that machine. |
| Vulkan windowed (Linux/Windows/Android) | **Unverified** — the Pi windowed run used the EGL/GLES window path; no window-system Vulkan WSI surface was exercised. |
| GL 3.3 renderer runtime (offscreen) | **Passed on macOS** — `tests/gl330_offscreen.rs` compiles all eight GLSL 330 pipelines through CGL and checks geometry, clipping, >256-clip windowing, premultiplied blending, effects, particles and backdrop readback. Run with `SOFUU_GPU_GL_OFFSCREEN=1` from a GUI session. |
| Metal ↔ GL 3.3 offscreen pixel diff ≤ 1 LSB | **Passed on macOS** — `tests/metal_gl_parity.rs` (`3 passed; 0 failed`) renders 11 deterministic scenes through Metal and GL 3.3 at 1x, 1.5x and 2x plus `static_backdrop_blur_caches_across_metal_and_gl` (`over1 == 0` with identical 4-slot `blur_cache_stats`). Max channel delta is 0 at 1x/2x; one ribbon boundary pixel at 1.5x differs by 1 LSB. |
| Metal ↔ GL 3.3 component scene | **Passed with a text-AA bound** — `tests/metal_gl_parity.rs` renders a real `UiEngine` scene in Light/Dark at 1x/2x. Quads and strokes are byte-identical; glyph coverage masks are identical; full-frame text edges differ by at most 75/255 on under 0.05% of pixels. This is a documented residual, not a claim of strict 1 LSB parity for minified SDF text. |
| 0% idle CPU / < 50 ms first frame / 100–200% DPI | **Not yet measured** — the Pi 5 now provides Linux/Wayland/EGL runtime, but idle CPU, first-frame timing and DPI transitions were not instrumented there; Windows/Android hardware is still absent. |

No runtime result in this table should be read as validated on hardware that was not available.
The matrix records both historical passes and the current host state; when they conflict, the
dated note in the row wins. On 2026-12-06 the macOS Metal shader compiler was unavailable
(`XPC_ERROR_CONNECTION_INVALID`), so all runtime GPU pixel gates and the four Vulkan offscreen
tests were host-blocked on that machine. The 2026-12-08 Raspberry Pi 5 run supersedes the
Linux/Vulkan-offscreen rows with real hardware results; macOS-specific rows and the Windows,
Android and windowed-Vulkan rows remain open as noted above.
