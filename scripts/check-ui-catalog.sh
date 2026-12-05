#!/usr/bin/env bash
# scripts/check-ui-catalog.sh - craft gate for the 72-component catalog.
#
# Renders the family specimen sheet (examples/ui_catalog_families.js) on phone
# and desktop, light and dark, and fails on any layout/contrast **error or
# warning**. The specimen is deliberately dense: every component gets real
# copy, its optional slots, and a 44px touch target on iOS, so a warning here
# is a real defect rather than an empty-state artefact.
#
#   scripts/check-ui-catalog.sh
#   SOFUU_BIN=/path/to/sofuu scripts/check-ui-catalog.sh
#
# The binary must embed the current `src/js/ui_kit.bc.gz`; build with `make`
# after editing the kit.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

OUT="$ROOT/target/ui-catalog"
mkdir -p "$OUT"

BIN="${SOFUU_BIN:-}"
if [ -z "$BIN" ]; then
    if [ -x "$ROOT/target/debug/sofuu" ]; then
        BIN="$ROOT/target/debug/sofuu"
    elif [ -x "$ROOT/sofuu" ]; then
        BIN="$ROOT/sofuu"
    else
        echo "ui-catalog: no sofuu binary (run 'make' or set SOFUU_BIN)" >&2
        exit 1
    fi
fi

echo "ui-catalog: $BIN"

# A stale embedded ui_kit shows up as "X is not a function", which reads like
# an example bug. Name the real cause here.
PREFLIGHT="$(mktemp -t catalog-preflight)"
cat >"$PREFLIGHT" <<'JS'
var missing = [];
if (!sofuu.uiKit || typeof sofuu.uiKit.Page !== 'function') missing.push('uiKit.Page');
if (!sofuu.uiKit || typeof sofuu.uiKit.AgentMessage !== 'function') missing.push('uiKit.AgentMessage');
if (!sofuu.uiKit || typeof sofuu.uiKit.SwitchRow !== 'function') missing.push('uiKit.SwitchRow');
if (typeof sofuu.ui.theme !== 'function') missing.push('ui.theme');
if (missing.length) { console.log('STALE ' + missing.join(',')); }
JS
if "$BIN" run "$PREFLIGHT" 2>/dev/null | grep -q '^STALE '; then
    echo "ui-catalog: $BIN embeds a stale ui_kit snapshot" >&2
    echo "  rebuild the binary (make) so it carries src/js/ui_kit.bc.gz" >&2
    rm -f "$PREFLIGHT"
    exit 1
fi
rm -f "$PREFLIGHT"

FAMILIES="typography layout display forms navigation overlays feedback assistant"
FAILED=0

for family in $FAMILIES; do
    for pair in ios:light ios:dark macos:light macos:dark; do
        platform="${pair%%:*}"
        theme="${pair##*:}"
        base="$OUT/$family-$platform-$theme"
        rm -f "$base.json"
        if ! "$BIN" ui snapshot examples/ui_catalog_families.js \
            --props "{\"family\":\"$family\"}" \
            --platform "$platform" --theme "$theme" \
            --out "$base.png" --audit-json "$base.json" \
            --fail-on-error >/dev/null 2>"$base.err"; then
            echo "ui-catalog: $family/$platform/$theme did not render" >&2
            sed -n '1,6p' "$base.err" >&2
            FAILED=1
        fi
    done
done

python3 - "$OUT" <<'PY'
import glob
import json
import os
import sys

out = sys.argv[1]
reports = sorted(glob.glob(os.path.join(out, "*.json")))
if not reports:
    print("ui-catalog: no audit reports were produced", file=sys.stderr)
    sys.exit(1)

total_errors = 0
total_warnings = 0
for path in reports:
    report = json.load(open(path))
    summary = report.get("summary", {})
    errors = int(summary.get("errors", 0))
    warnings = int(summary.get("warnings", 0))
    total_errors += errors
    total_warnings += warnings
    if errors or warnings:
        name = os.path.basename(path).replace(".json", "")
        print(f"  {name}: errors={errors} warnings={warnings}")
        for issue in report.get("issues", []):
            if issue.get("severity") in ("error", "warning"):
                print(f"    {issue['severity'].upper()} {issue.get('kind')} "
                      f"{issue.get('node_id')}: {issue.get('detail')}")

print(f"ui-catalog: {len(reports)} renders, errors={total_errors} warnings={total_warnings}")
if total_errors or total_warnings:
    sys.exit(1)
PY

exit "$FAILED"
