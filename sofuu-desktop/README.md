<p align="center"><img src="../docs/sofuu-logo.png" width="118" alt="Sofuu logo"></p>

# Sofuu Desktop

Two desktop hosts for the Sofuu runtime. The **native GPU shell**
(`native-shell/`, U7 convergence) owns the primary surface and renders through
`sofuu_ui_*` with no WebView. The **Tauri 2 companion** (`src-tauri/`) keeps
the React/TypeScript settings, keychain and diff-view features; its engine
(`sofuu-core` + the QuickJS C core via `sofuu-ffi`) links in-process and every
runtime touch lives in Rust.

## Native GPU shell (U7 convergence)

`native-shell/` is the convergence surface from
[Reliability §6.3](../docs/reliability/GPU-UI-AND-EMULATOR-RELIABILITY.md#6-catalog-craft-verification-emulator-design-mode--native-app-convergence)
option (b): a native AppKit/Win32/Wayland window that evaluates the same
`v2_ui` app the Android host ships and renders it through `sofuu_ui_*` — the
WebView is not in the primary render path. `app/desktop.js` adds the
wide-viewport sidebar; below 820 px the shared phone layout is used unchanged.

```sh
make desktop-native-bundle   # build/desktop.bundle.js (v2_ui + desktop.js)
make desktop-native-check    # headless: desktop + phone layout assertions
make desktop-native          # open the native GPU window
```

`desktop-native-check` runs without a GPU compiler (it only evaluates the
bundle and records the scene patches). It checks `1280×800` for the persistent
sidebar and `480×720` for the unchanged shared phone layout, then opens the
drawer in both: the phone shows it, the desktop consumes it. Plain shell
windows can shrink to `360×280`; screen-exact emulator windows keep their
device floor. `desktop-native` needs
`libsofuu_gpu.{dylib,so}` (built by `make`, or set `SOFUU_UI_LIB`). The bundle
itself is produced by the tracked `scripts/v2_ui_bundle.js --desktop`, which
appends `app/desktop.js` after the shared app; the Tauri build below remains an
optional companion for keychain/settings/diff-view features and is no longer
the only desktop host.

The native shell also drains the same `v2_ui` host queue (`hostBridge: "queue"`).
It implements `file.save` (native save dialog on macOS/Windows, `zenity`/`kdialog`
on Linux, with a documented Downloads fallback on headless Linux), clipboard
read/write, non-secret `settings.get`/`settings.set` (`E_SETTINGS_SECRET` for
secret-looking keys), `device.info`, and R7-gated `http.request`/`lan.request`.
`lan.request` rejects public addresses with `E_CAP_DENIED` before any network call;
`cargo test -p sofuu-desktop-shell` covers the save path, secret-key refusal,
private-LAN gate and R7 denial (`9 passed`).

## macOS

```sh
npm install
npm run tauri dev     # dev loop (beforeDevCommand runs vite)
npm run tauri build   # .app + .dmg in ../target/release/bundle/
```

API keys are stored in the macOS Keychain (`com.sofuu.desktop`); provider
models are fetched inside the engine — keys never reach the WebView.

## Windows (x64)

Build prerequisites:

- **Rust** (MSVC toolchain) + **Visual Studio Build Tools** (Desktop C++)
- **Node 20+**
- **libuv** — built from the vendored `deps/libuv` with CMake:
  ```sh
  cd deps/libuv
  cmake -S . -B build-win64 -A x64 -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF
  cmake --build build-win64 --config Release
  ```
- **curl** — [vcpkg](https://vcpkg.io) `curl[schannel]` static-MD
  triplet:
  ```sh
  vcpkg install "curl[schannel]:x64-windows-static-md"
  ```

Then point the build at the two libs and bundle:

```sh
cd sofuu-desktop
export SOFUU_UV_DIR="$PWD/../deps/libuv/build-win64/Release"   # dir holding uv_a.lib
export VCPKG_INSTALLATION_ROOT="C:/vcpkg"                      # or SOFUU_CURL_STATIC_DIR=<lib dir>
npm ci
npm run tauri build -- --bundles nsis
```

`build.rs` finds `uv_a.lib` via `SOFUU_UV_DIR` and `libcurl.lib` via
`SOFUU_CURL_STATIC_DIR` or `$VCPKG_INSTALLATION_ROOT/installed/x64-windows-static-md/lib`.

### CI

> **Not built in CI for now.** The Windows workflow existed here and was
> removed alongside the other non-macOS jobs; the commands it ran are listed
> above so it can be restored verbatim. To rebuild by hand: install curl via
> the runner's preinstalled vcpkg, build vendored libuv with
> `-DBUILD_SHARED_LIBS=OFF`, then `npm run tauri build -- --bundles nsis`.

### Windows notes & limitations

- **QTSQ (full session persistence) is now buildable on Windows.** The
  open-source QTSQ checkout (github.com/haruhito2666/qtsq, Apache-2.0) ships an
  MSVC port (`windows/CMakeLists.txt` +
  `windows/shim/` — a single `qtsq.lib` with the qtc compressor, the crypto
  suite, and a Win32 POSIX-compat shim baked in). Build it inside the
  checkout, point `SOFUU_QTSQ_DIR` at it, and `build.rs` links it:
  brain/memory persistence and the session store work, chats survive app
  restarts. zlib comes from the same vcpkg triplet as curl
  (`x64-windows-static-md`).

  ```sh
  # inside the QTSQ checkout (see its windows/README.md for details)
  vcpkg install zlib --triplet x64-windows-static-md
  cmake -S windows -B windows/build-win64
  cmake --build windows/build-win64 --config Release   # → Release/qtsq.lib

  # then build the desktop app with
  export SOFUU_QTSQ_DIR="<path to the QTSQ checkout>"
  ```

  CI still builds **without** QTSQ (the checkout lives outside this repo and
  is not vendored for CI) — CI artifacts remain fail-closed: providers/models/chat
  itself are unaffected, but chats don't survive an app restart there.
- **No `Atomics.*` in engine JS.** The vendored QuickJS `CONFIG_ATOMICS`
  (pthread-dependent) is gated off for MSVC; user JS that uses `Atomics`
  throws. QuickJS's own `_WIN32` branches cover the rest of the port; three
  small POSIX shim headers live in `deps/quickjs/msvc-compat/` (only added
  to cl.exe's include path — gcc/clang never see them).
- **Glass effect**: Mica on Windows 11, acrylic on Windows 10 1809+ (the
  acrylic fallback lags on resize/drag — a known upstream limitation). On
  older systems the window is plain. Light/Dark/System themes work
  throughout; the theme setting drives the native window theme too.
- **Transparency** requires Windows 10 1809+; older systems get an opaque
  window.

## Linux (x64)

Build prerequisites (Debian/Ubuntu package names; adjust for other distros):

- **Rust** + **Node 20+**
- Tauri's Linux prerequisites:
  ```sh
  sudo apt-get install -y \
    libwebkit2gtk-4.1-dev build-essential curl wget file \
    libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev
  ```
- **libcurl** headers (`libcurl4-openssl-dev` — the engine links system
  `-lcurl`) and **libdbus-1-dev** (Secret Service keyring backend)
- **libfuse2** (or `libfuse2t64`) — needed by the AppImage tooling

Then build libuv from the vendored tree and bundle:

```sh
cd deps/libuv
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF
cmake --build build --config Release -j"$(nproc)"

cd ../../sofuu-desktop
npm ci
npm run tauri build -- --bundles deb,appimage
```

Packages land in `../target/release/bundle/{deb,appimage}/`. `build.rs`'s
default non-Windows link branch (system `-lcurl`, `pthread`/`m`/`dl`,
`deps/libuv/build/libuv.a`) is exactly the Linux recipe — no env vars
needed.

### CI

> **Not built in CI for now.** The Linux workflow existed here and was
> removed alongside the other non-macOS jobs; the commands it ran are listed
> above so it can be restored verbatim. To rebuild by hand: install the apt
> prerequisites, build vendored libuv with `-DBUILD_SHARED_LIBS=OFF`, then
> `npm run tauri build -- --bundles deb,appimage`.

### Linux notes & limitations

- **QTSQ on Linux = build the checkout locally.** The codec builds cleanly
  on Linux (docker gcc:13 clean-build proven) — run `make` inside the QTSQ
  checkout (needs zlib dev headers), export `SOFUU_QTSQ_DIR=<checkout path>`,
  and the app links it: full brain/memory persistence and session store.
  CI artifacts build without it (the checkout is not vendored for
  CI), so they stay fail-closed — chats don't survive an app restart there.
  Providers/models/chat itself are unaffected either way.
- **API keys** persist in the freedesktop Secret Service (GNOME Keyring /
  KWallet) via keyring. A running secret-service daemon is required at
  runtime; on a headless box without one, keys simply don't persist
  (fail-closed, same as the session store).
- **Glass effect**: there is no cross-distro Mica/vibrancy equivalent, so
  the sidebar renders as a translucent pane (the CSS tint does the work);
  window transparency depends on the compositor. Light/Dark/System themes
  work throughout.
