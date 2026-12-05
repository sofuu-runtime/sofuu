#!/usr/bin/env bash
# scripts/check-no-host-automation.sh — E9 isolation guard.
#
# Every tap, drag, scroll, key, text/IME input and screenshot used by an
# emulator test must come from the emulator itself: `EmuDriver` commands into
# the engine's own input path, and framebuffer capture on the GPU thread. The
# host supplies a window (or nothing, in headless mode) and human input — it
# is never the test driver.
#
# This guard rejects any test/capture script that reintroduces host automation:
#   osascript, System Events, CGEvent, CGWindowList, screencapture, cliclick,
#   xdotool, uinput (plus ScreenCaptureKit/CGDisplayStream screen recording and
#   XTest injection, which are the same violation on other hosts).
#
# A line may opt out only with an explicit `host-automation-guard: allow`
# marker — used by this script's own fixtures and by documentation of the ban.
#
# Usage: bash scripts/check-no-host-automation.sh [--self-test]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

SELF="$REPO_ROOT/scripts/check-no-host-automation.sh"
MARKER='host-automation-guard: allow'
# `System Events` is the AppleScript suite; keep the space exact so ordinary
# "system events" prose does not trip the guard.
PATTERN='osascript|System Events|CGEvent|CGWindowList|screencapture|cliclick|xdotool|uinput|ScreenCaptureKit|CGDisplayStream|XTest'

scan_dir() {
    local dir="$1"
    local root="$2"
    local failed=0
    [ -d "$dir" ] || return 0
    while IFS= read -r hit; do
        [ -n "$hit" ] || continue
        local file="${hit%%:*}"
        local rest="${hit#*:}"
        local line="${rest#*:}"
        case "$line" in
            *"$MARKER"*) continue ;;
        esac
        if [ "$file" = "$SELF" ]; then
            continue
        fi
        echo "  ✗ host automation in $file" >&2
        echo "      $line" >&2
        failed=1
    done < <(grep -rInE -- "$PATTERN" "$dir" 2>/dev/null || true)
    [ "$failed" -eq 0 ] || return 1
    echo "  ✓ $root: no host automation"
}

run_scan() {
    local failed=0
    scan_dir "$REPO_ROOT/scripts" "scripts/" || failed=1
    scan_dir "$REPO_ROOT/tests" "tests/" || failed=1
    scan_dir "$REPO_ROOT/build" "build/" || failed=1
    return "$failed"
}

self_test() {
    local tmp
    tmp="$(mktemp -d "${TMPDIR:-/tmp}/sofuu-guard.XXXXXX")"
    trap 'rm -rf "$tmp"' RETURN

    mkdir -p "$tmp/scripts" "$tmp/tests" "$tmp/build"
    printf '%s\n' 'screencapture -l 42 /tmp/shot.png' > "$tmp/scripts/bad.sh"
    if scan_dir "$tmp/scripts" "fixture" >/dev/null 2>&1; then
        echo "  ✗ guard self-test: offending fixture passed" >&2
        return 1
    fi
    echo "  ✓ guard self-test: offending fixture rejected"

    rm -f "$tmp/scripts/bad.sh"
    printf '%s\n' "target/debug/sofuu ui emu app.js --journey journey.json  # $MARKER" \
        > "$tmp/scripts/good.sh"
    if ! scan_dir "$tmp/scripts" "fixture" >/dev/null 2>&1; then
        echo "  ✗ guard self-test: allowance marker not honoured" >&2
        return 1
    fi
    echo "  ✓ guard self-test: marker allowance honoured"
}

self_test
run_scan
echo "  ✓ no host automation in scripts/, tests/ or build/"
