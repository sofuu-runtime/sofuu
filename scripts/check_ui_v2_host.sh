#!/usr/bin/env bash
# scripts/check_ui_v2_host.sh — headless gate for the shared v2 host on the
# Apple apps (and the same bundle the Android/desktop hosts render).
#
#   1. Generate both host bundles from the tracked Android v2 assets.
#   2. Drive the embedded C ABI exactly as GpuUiMetalView does:
#        session_new -> attach_runtime -> seed __v2 -> eval bundle
#        -> poll_draw_list -> a11y_json -> resize/remount
#        -> drain the host queue and resolve file.pick/mic/notify/models
#   3. Mount the same bundles through `sofuu ui snapshot` (the full emulator
#      app path) and assert the desktop sidebar / phone top bar in the audit.
#   4. Swift-typecheck both Apple apps (on a macOS/Xcode host) so the host
#      wiring cannot drift.
#
# No GPU is required; the C ABI check uses the CPU-side DrawList, and the
# snapshot path is forced to software capture. The real windowed Metal path
# still needs a healthy GPU host.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

SOFUU="${SOFUU_BIN:-$REPO_ROOT/sofuu}"
if [ ! -x "$SOFUU" ]; then
    echo "  ✗ $SOFUU is missing; run make first" >&2
    exit 1
fi

BUNDLE_DIR="$REPO_ROOT/build"
OUT_DIR="$REPO_ROOT/target/v2-host"
mkdir -p "$BUNDLE_DIR" "$OUT_DIR"

NODE="$(command -v node || true)"
if [ -z "$NODE" ]; then NODE="/opt/homebrew/bin/node"; fi
if [ ! -x "$NODE" ]; then
    echo "  ✗ node is required to bundle the shared v2 tree" >&2
    exit 1
fi

MACOS_BUNDLE="$BUNDLE_DIR/v2_ui.macos.bundle.js"
IOS_BUNDLE="$BUNDLE_DIR/v2_ui.ios.bundle.js"

echo "  ▸ checking the app roots still mount the shared host"
grep -q 'SofuuV2Root' "$REPO_ROOT/sofuu-macos/SofuuMac/App/SofuuMacApp.swift" || {
    echo "  ✗ macOS root no longer mounts SofuuV2Root" >&2; exit 1; }
grep -q 'SofuuV2Root' "$REPO_ROOT/sofuu-ios/SofuuApp/SofuuApp.swift" || {
    echo "  ✗ iOS root no longer mounts SofuuV2Root" >&2; exit 1; }
grep -q 'v2_ui.bundle' "$REPO_ROOT/sofuu-macos/SofuuMac/UI/V2UiHost.swift" || {
    echo "  ✗ macOS host no longer loads v2_ui.bundle.js" >&2; exit 1; }
grep -q 'v2_ui.bundle' "$REPO_ROOT/sofuu-ios/SofuuApp/UI/V2UiHost.swift" || {
    echo "  ✗ iOS host no longer loads v2_ui.bundle.js" >&2; exit 1; }
grep -q 'Bundle v2 UI' "$REPO_ROOT/sofuu-macos/project.yml" || {
    echo "  ✗ macOS project lost its v2 bundle phase" >&2; exit 1; }
grep -q 'Bundle v2 UI' "$REPO_ROOT/sofuu-ios/project.yml" || {
    echo "  ✗ iOS project lost its v2 bundle phase" >&2; exit 1; }

echo "  ▸ checking the Apple host-action bridge"
for app in sofuu-macos/SofuuMac sofuu-ios/SofuuApp; do
    bridge="$REPO_ROOT/$app/UI/V2HostBridge.swift"
    if [ ! -f "$bridge" ]; then
        echo "  ✗ $app/UI/V2HostBridge.swift is missing" >&2; exit 1
    fi
    for action in 'file.pick' 'file.save' 'clipboard.read' 'clipboard.write' \
                  'clipboard.get' 'clipboard.set' 'settings.get' 'settings.set' \
                  'device.info' 'http.request' 'lan.request' 'mic.start' \
                  'notify' 'models.listlocal'; do
        grep -q "\"$action\"" "$bridge" || {
            echo "  ✗ $app bridge lost the $action handler" >&2; exit 1; }
    done
    grep -q 'takeV2HostRequests' "$REPO_ROOT/$app/UI/V2UiHost.swift" || {
        echo "  ✗ $app host no longer drains the v2 queue" >&2; exit 1; }
done
grep -q 'v.hostBridge = "queue"' "$REPO_ROOT/sofuu-macos/SofuuMac/Engine/SofuuEngine.swift" || {
    echo "  ✗ macOS engine no longer opts into the queue bridge" >&2; exit 1; }
grep -q 'v.hostBridge = "queue"' "$REPO_ROOT/sofuu-ios/SofuuApp/Engine/SofuuEngine.swift" || {
    echo "  ✗ iOS engine no longer opts into the queue bridge" >&2; exit 1; }

echo "  ▸ checking the canonical host channel and desktop bridge"
BRIDGE_JS="$REPO_ROOT/sofuu-android-v-2/app/src/main/assets/v2_ui/bridge.js"
grep -q '__sofuu_host_invoke' "$BRIDGE_JS" || {
    echo "  ✗ bridge.js lost the canonical __sofuu_host_invoke entry point" >&2; exit 1; }
grep -q '__sofuu_android_invoke' "$BRIDGE_JS" || {
    echo "  ✗ bridge.js dropped the Android compatibility alias" >&2; exit 1; }
grep -q 'g.SofuuHost = api' "$BRIDGE_JS" || {
    echo "  ✗ bridge.js no longer exports SofuuHost" >&2; exit 1; }
EMU_ENV="$REPO_ROOT/sofuu-android-v-2/app/src/main/assets/v2_ui/emu_env.js"
grep -q 'hostBridge' "$EMU_ENV" || {
    echo "  ✗ emu_env.js no longer preserves the hostBridge opt-in" >&2; exit 1; }
DESKTOP="$REPO_ROOT/sofuu-desktop/native-shell/src"
grep -q 'hostBridge' "$DESKTOP/main.rs" || {
    echo "  ✗ desktop prelude no longer opts into the queue bridge" >&2; exit 1; }
grep -q 'host_bridge::poll' "$DESKTOP/main.rs" || {
    echo "  ✗ desktop pump no longer drains the host queue" >&2; exit 1; }
for action in 'file.save' 'clipboard.read' 'clipboard.write' 'clipboard.get' \
              'clipboard.set' 'settings.get' 'settings.set' 'device.info' \
              'http.request' 'lan.request'; do
    grep -q "\"$action\"" "$DESKTOP/host_bridge.rs" || {
        echo "  ✗ desktop bridge lost the $action handler" >&2; exit 1; }
done

echo "  ▸ bundling the shared v2 tree"
"$NODE" "$REPO_ROOT/scripts/v2_ui_bundle.js" \
    --out "$MACOS_BUNDLE" \
    --desktop "$REPO_ROOT/sofuu-desktop/native-shell/app/desktop.js" >/dev/null
"$NODE" "$REPO_ROOT/scripts/v2_ui_bundle.js" --out "$IOS_BUNDLE" >/dev/null
"$NODE" --check "$MACOS_BUNDLE"
"$NODE" --check "$IOS_BUNDLE"

echo "  ▸ mounting through the embedded C ABI"
make libsofuu >/dev/null
LIB=""
for candidate in "$REPO_ROOT/dist/libsofuu.dylib" "$REPO_ROOT/dist/libsofuu.so"; do
    if [ -f "$candidate" ]; then LIB="$candidate"; break; fi
done
if [ -z "$LIB" ]; then
    echo "  ✗ no dist/libsofuu.dylib or dist/libsofuu.so" >&2
    exit 1
fi
cc "$REPO_ROOT/scripts/ui_v2_host_smoke.c" \
    -I"$REPO_ROOT/dist" -L"$REPO_ROOT/dist" -lsofuu \
    -Wl,-rpath,"$REPO_ROOT/dist" -o "$OUT_DIR/ui_v2_host_smoke"
"$OUT_DIR/ui_v2_host_smoke" "$MACOS_BUNDLE" "$IOS_BUNDLE"

echo "  ▸ mounting through the emulator snapshot path"
SOFUU_GPU_SOFTWARE_CAPTURE=1 "$SOFUU" ui snapshot "$MACOS_BUNDLE" \
    --platform macos --device macbook-air-13 \
    --out "$OUT_DIR/macos.png" --json > "$OUT_DIR/macos.json" --fail-on-error
SOFUU_GPU_SOFTWARE_CAPTURE=1 "$SOFUU" ui snapshot "$IOS_BUNDLE" \
    --platform ios --device iphone-16-pro \
    --out "$OUT_DIR/ios.png" --json > "$OUT_DIR/ios.json" --fail-on-error

python3 - "$OUT_DIR/macos.json" "$OUT_DIR/ios.json" <<'PY'
import json
import sys

def ids(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {n["id"] for n in data["audit"]["nodes"] if n.get("visible")}

macos = ids(sys.argv[1])
ios = ids(sys.argv[2])
if "desktop_nav_home" not in macos:
    raise SystemExit("macOS snapshot lost the desktop sidebar route")
if "tb_menu" not in macos:
    raise SystemExit("macOS snapshot lost the route top bar")
if "tb_menu" not in ios:
    raise SystemExit("iOS snapshot lost the phone top bar")
if "desktop_nav_home" in ios:
    raise SystemExit("iOS snapshot grew a desktop sidebar")
print("  ✓ snapshot node audits: desktop sidebar + phone top bar")
PY

if [ "$(uname -s)" = "Darwin" ] && command -v xcrun >/dev/null 2>&1; then
    echo "  ▸ type-checking the two Apple hosts"
    bash "$REPO_ROOT/sofuu-macos/scripts/typecheck.sh"
    bash "$REPO_ROOT/scripts/mobile/typecheck_ios.sh" sim
else
    echo "  ▸ Apple typechecks skipped (not a macOS/Xcode host)"
fi

echo "  ✓ ui-v2-host-check: OK"
