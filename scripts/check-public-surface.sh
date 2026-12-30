#!/usr/bin/env bash
# scripts/check-public-surface.sh - audit the public distribution surface
# (M7.5): npm package metadata, landing page wiring, capability register rows,
# and release docs. Read-only; exits non-zero on drift.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
fail=0
note() { printf '  %s %s\n' "$1" "$2"; }
ok() { note "ok  " "$1"; }
bad() { note "FAIL" "$1"; fail=$((fail + 1)); }

[ -f npm/package.json ] && ok "npm/package.json present" || { bad "npm/package.json missing"; }
[ -f npm/sofuu.d.ts ] && ok "npm/sofuu.d.ts present" || { bad "npm/sofuu.d.ts missing"; }
[ -f npm/bin/sofuu.js ] && ok "npm/bin/sofuu.js present" || { bad "npm/bin/sofuu.js missing"; }
if [ -f sofuu-landing/package.json ]; then
    ok "sofuu-landing/package.json present"
else
    note "SKIP" "sofuu-landing/package.json absent (optional sibling checkout)"
fi
[ -f contract/CAPABILITY-REGISTER.md ] && ok "contract/CAPABILITY-REGISTER.md present" || { bad "contract/CAPABILITY-REGISTER.md missing"; }

CARGO_V="$(grep -m1 '^version = ' Cargo.toml | sed -E 's/.*"([^"]+)".*/\1/')"
NPM_V="$(node -e 'console.log(require("./npm/package.json").version)' 2>/dev/null || true)"
case "$NPM_V" in
    "$CARGO_V"*) ok "npm version $NPM_V matches Cargo $CARGO_V" ;;
    *) bad "npm version '$NPM_V' does not match Cargo version '$CARGO_V'" ;;
esac

for div in D01 D02 D03 D04 D05 D06 D07 D08 D09 D10 D11; do
    grep -q "$div" contract/CAPABILITY-REGISTER.md || bad "CAPABILITY-REGISTER missing $div"
done
ok "capability register covers D01-D11"

for api in "sofuu.agent" "sofuu.memory" "sofuu.tools" "sofuu.mcp" "sofuu.sandbox" "sofuu.diagnostics"; do
    grep -q "$api" npm/sofuu.d.ts || bad "npm/sofuu.d.ts missing $api"
done
ok "npm typings expose the core sofuu namespaces"

if [ -f sofuu-landing/package.json ]; then
    if grep -q 'sofuu-runtime/landing-page' sofuu-landing/package.json; then
        ok "landing repository metadata points at landing-page"
    else
        bad "landing repository metadata changed"
    fi
elif [ "${SOFUU_REQUIRE_LANDING:-0}" = "1" ]; then
    bad "sofuu-landing/package.json missing (SOFUU_REQUIRE_LANDING=1)"
fi

if [ "$fail" -ne 0 ]; then
    echo "public-surface-audit: FAIL ($fail issue(s))"
    exit 1
fi
echo "public-surface-audit: PASS"
