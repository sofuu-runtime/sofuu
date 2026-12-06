#!/usr/bin/env bash
# check-size-cap-sync.sh — fail when a build/size script carries a cap that
# disagrees with the Makefile's SIZE_LIMIT (RULES.md §3.1).
#
# The Makefile is the source of truth. Cross-build, Pi, CUDA and dist
# verification scripts each duplicate the number so they can run standalone;
# this gate makes the duplication safe.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MAKEFILE="$ROOT/Makefile"
cap=$(sed -nE 's/^SIZE_LIMIT \?= *([0-9]+).*/\1/p' "$MAKEFILE" 2>/dev/null | head -1)
if [ -z "${cap:-}" ]; then
    echo "✗ cannot read SIZE_LIMIT from Makefile" >&2
    exit 1
fi

fail=0
checked=0

check_assignment() { # <file> <regex> <label>
    file="$1"
    re="$2"
    label="$3"
    [ -f "$file" ] || return 0
    found=$(sed -nE "s/^[[:space:]]*(export[[:space:]]+)?${re}[[:space:]]*=[[:space:]]*([0-9_]+).*/\2/p" "$file" | head -1)
    [ -n "$found" ] || return 0
    checked=$((checked + 1))
    value=${found//_/}
    if [ "$value" != "$cap" ]; then
        echo "✗ $file: $label=$found, Makefile SIZE_LIMIT=$cap" >&2
        fail=1
    fi
}

# Shell scripts that duplicate the cap.
for f in "$ROOT"/scripts/cross/*.sh "$ROOT"/scripts/pi5/*.sh \
         "$ROOT"/scripts/cuda/*.sh "$ROOT"/scripts/preflight.sh \
         "$ROOT"/scripts/verify-dist.sh; do
    check_assignment "$f" 'CAP' 'CAP'
    check_assignment "$f" 'rules_cap' 'rules_cap'
done

# Python baseline helper.
for f in "$ROOT"/scripts/pi5/*.py; do
    [ -f "$f" ] || continue
    found=$(sed -nE 's/^CAP_BYTES[[:space:]]*=[[:space:]]*([0-9_]+).*/\1/p' "$f" | head -1)
    if [ -n "$found" ]; then
        checked=$((checked + 1))
        value=${found//_/}
        if [ "$value" != "$cap" ]; then
            echo "✗ $f: CAP_BYTES=$found, Makefile SIZE_LIMIT=$cap" >&2
            fail=1
        fi
    fi
done

if [ "$fail" -ne 0 ]; then
    exit 1
fi
echo "✓ size cap $cap B is consistent across $checked script(s)"
