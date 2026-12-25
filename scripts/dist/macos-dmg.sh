#!/usr/bin/env bash
# scripts/dist/macos-dmg.sh - build a distributable macOS .dmg for Sofuu.
#
# Packages the built CLI plus optional companion binaries/GPU dylib into a
# Sofuu.app bundle and creates a compressed UDZO disk image.
#
# Usage:
#   bash scripts/dist/macos-dmg.sh [--out dist/Sofuu.dmg] [--binary ./sofuu]
# Requires: macOS hdiutil; a built ./sofuu binary (run make first).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/dist/Sofuu.dmg"
BINARY="$ROOT/sofuu"
VERSION="$(sed -nE 's/^version = "([^"]+)"/\1/p' "$ROOT/Cargo.toml" | head -1)"
VERSION="${VERSION:-0.3.0-beta}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out) OUT="${2:?--out needs a path}"; shift 2 ;;
        --binary) BINARY="${2:?--binary needs a path}"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--out <file.dmg>] [--binary <sofuu>]"
            exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [ "$(uname -s)" != "Darwin" ] || ! command -v hdiutil >/dev/null 2>&1; then
    echo "macos-dmg: blocked — hdiutil/macOS is required to build a .dmg" >&2
    exit 2
fi
if [ ! -x "$BINARY" ]; then
    echo "macos-dmg: missing executable $BINARY (run make first)" >&2
    exit 1
fi

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/sofuu-dmg.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
APP="$STAGE/Sofuu.app"
MACOS="$APP/Contents/MacOS"
FRAMEWORKS="$APP/Contents/Frameworks"
mkdir -p "$MACOS" "$FRAMEWORKS"
cp "$BINARY" "$MACOS/sofuu"
chmod 755 "$MACOS/sofuu"
# Companion tools live beside the CLI (the runtime resolves siblings).
for tool in sofuu-web sofuu-agent sofuu-micro sofuu-emu sofuu-library; do
    if [ -x "$ROOT/$tool" ]; then
        cp "$ROOT/$tool" "$MACOS/$tool"
        chmod 755 "$MACOS/$tool"
    fi
done
if [ -f "$ROOT/libsofuu_gpu.dylib" ]; then
    cp "$ROOT/libsofuu_gpu.dylib" "$FRAMEWORKS/libsofuu_gpu.dylib"
fi
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Sofuu</string>
  <key>CFBundleDisplayName</key><string>Sofuu</string>
  <key>CFBundleIdentifier</key><string>xyz.sofuu.runtime</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleExecutable</key><string>sofuu</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
</dict>
</plist>
PLIST
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
hdiutil create -volname "Sofuu" -srcfolder "$STAGE" -ov -format UDZO "$OUT" >/dev/null
echo "macos-dmg: built $OUT ($(stat -f%z "$OUT") bytes)"
