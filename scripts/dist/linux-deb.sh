#!/usr/bin/env bash
# scripts/dist/linux-deb.sh - build a Debian/Ubuntu .deb for Sofuu.
#
# Packages the Linux base binary (sofuu-linux-x86_64 / sofuu-linux-arm64) and
# companions into a standard .deb. Requires dpkg-deb (Debian/Ubuntu host or
# container); fails closed with exit 2 when unavailable.
#
# Usage:
#   bash scripts/dist/linux-deb.sh [--binary dist/sofuu-linux-x86_64]
#                                   [--arch amd64|arm64] [--out dist/sofuu.deb]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/dist/sofuu.deb"
ARCH="$(uname -m)"
case "$ARCH" in
    x86_64|amd64) ARCH="amd64" ;;
    aarch64|arm64) ARCH="arm64" ;;
esac
BINARY=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out) OUT="${2:?--out needs a path}"; shift 2 ;;
        --binary) BINARY="${2:?--binary needs a path}"; shift 2 ;;
        --arch) ARCH="${2:?--arch needs amd64 or arm64}"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--binary <sofuu-linux-*>] [--arch amd64|arm64] [--out <file.deb>]"
            exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "linux-deb: blocked — dpkg-deb is required (run on Debian/Ubuntu or install dpkg)." >&2
    exit 2
fi
if [ -z "$BINARY" ]; then
    for cand in "$ROOT/dist/sofuu-linux-x86_64" "$ROOT/dist/sofuu-linux-arm64"; do
        if [ -x "$cand" ]; then BINARY="$cand"; break; fi
    done
fi
if [ -z "$BINARY" ] || [ ! -f "$BINARY" ]; then
    echo "linux-deb: missing Linux base binary (pass --binary or build scripts/cross/cross_compile.sh first)" >&2
    exit 1
fi

VERSION="$(grep -m1 '^version = ' "$ROOT/Cargo.toml" | sed -E 's/.*"([^"]+)".*/\1/')"
VERSION="${VERSION:-0.3.0-beta}"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/sofuu-deb.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/DEBIAN" "$STAGE/usr/bin" "$STAGE/usr/lib/sofuu" "$STAGE/usr/share/doc/sofuu"
cp "$BINARY" "$STAGE/usr/bin/sofuu"
chmod 755 "$STAGE/usr/bin/sofuu"
for tool in sofuu-web sofuu-agent sofuu-micro sofuu-emu sofuu-library; do
    if [ -x "$ROOT/$tool" ]; then
        cp "$ROOT/$tool" "$STAGE/usr/lib/sofuu/$tool"
        chmod 755 "$STAGE/usr/lib/sofuu/$tool"
    fi
done
if [ -f "$ROOT/libsofuu_gpu.so" ]; then
    cp "$ROOT/libsofuu_gpu.so" "$STAGE/usr/lib/sofuu/libsofuu_gpu.so"
fi
for doc in LICENSE NOTICE; do
    [ -f "$ROOT/$doc" ] && cp "$ROOT/$doc" "$STAGE/usr/share/doc/sofuu/$doc"
done
cat > "$STAGE/DEBIAN/control" <<CONTROL
Package: sofuu
Version: $VERSION
Section: devel
Priority: optional
Architecture: $ARCH
Maintainer: Sofuu <hello@sofuu.xyz>
Description: Sofuu - a general-purpose runtime for AI.
 Single-binary runtime combining QuickJS, libuv, QTSQ memory, agents, MCP,
 and Kaze scripting. Includes the sofuu CLI and companion binaries.
CONTROL
mkdir -p "$(dirname "$OUT")"
dpkg-deb --build --root-owner-group "$STAGE" "$OUT" >/dev/null
echo "linux-deb: built $OUT ($(stat -c%s "$OUT" 2>/dev/null || stat -f%z "$OUT") bytes)"
