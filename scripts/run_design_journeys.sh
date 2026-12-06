#!/usr/bin/env bash
# Headless Design Mode gate (D1–D5).
#
# Runs the checked-in design journeys in their required order with isolated
# sidecars under target/design-journeys (never build/ or a developer's real
# document). Every report must be ok with every step passing; no OS window and
# no host automation are involved.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOFUU_BIN="${SOFUU_BIN:-$ROOT/target/debug/sofuu}"
OUT="${DESIGN_JOURNEY_OUT:-$ROOT/target/design-journeys}"
BUNDLE="$OUT/v2_ui.bundle.js"
DOC="$OUT/v2_ui.bundle.design.json"
D3_DOC="$OUT/design_d3.design.json"
AUTO_DOC="$OUT/autosave.design.json"

if [[ ! -x "$SOFUU_BIN" ]]; then
  echo "error: $SOFUU_BIN is missing; build it first (cargo build -p sofuu-core)" >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1; then
  echo "error: node is required to generate the v2 bundle" >&2
  exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT"
node "$ROOT/scripts/v2_ui_bundle.js" --out "$BUNDLE" >/dev/null

check_report() {
  local report="$1"
  local name="$2"
  python3 - "$report" "$name" <<'PY'
import json
import sys

path, name = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as fh:
    report = json.load(fh)
steps = report.get("steps") or []
if report.get("ok") is not True:
    sys.exit(f"{name}: journey failed: {report.get('error')}")
if not steps:
    sys.exit(f"{name}: journey produced no steps")
for step in steps:
    if step.get("ok") is not True:
        sys.exit(f"{name}: step {step.get('index')} failed: {step.get('error')}")
print(f"  {name}: {len(steps)} steps")
PY
}

run_case() {
  local name="$1"
  local doc="$2"
  shift 2
  local report="$OUT/$name.report.json"
  echo "== $name =="
  "$SOFUU_BIN" ui emu "$BUNDLE" --headless \
    --platform android --device sofuu-phone-411 \
    --design --design-doc "$doc" "$@" \
    --journey "$ROOT/scripts/journeys/$name.json" --report "$report" \
    >"$OUT/$name.stdout.log" 2>&1
  check_report "$report" "$name"
}

# D1/D2/restart: v2 creates the first saved document, strip edits it further,
# restart proves projection with and without editing.
run_case design_v2 "$DOC"
run_case design_strip "$DOC"
run_case design_v2_restart "$DOC"
"$SOFUU_BIN" ui emu "$BUNDLE" --headless \
  --platform android --device sofuu-phone-411 \
  --design-doc "$DOC" \
  --journey "$ROOT/scripts/journeys/design_v2_restart.json" \
  --report "$OUT/design_v2_restart_plain.report.json" \
  >"$OUT/design_v2_restart_plain.stdout.log" 2>&1
check_report "$OUT/design_v2_restart_plain.report.json" design_v2_restart_plain

run_case design_library "$DOC"
run_case design_library_restart "$DOC"

# D3: a stale override fixture exercises explicit prune; the same run adds
# shift multi-select, align/distribute, the numeric inspector and autosave.
cat >"$D3_DOC" <<'JSON'
{
  "version": 1,
  "grid": { "step": 8, "major": 64, "snap": true, "guides": true },
  "devices": {
    "sofuu-phone-411": {
      "nodes": { "root/home/home_content/missing_card": { "dx": 8 } },
      "instances": []
    }
  }
}
JSON
run_case design_d3 "$D3_DOC"
run_case design_d3_restart "$D3_DOC"

# The panel gate needs its own stale fixture: design_d3 saves the pruned
# document back to $D3_DOC, so reusing it would leave nothing to prune.
PANEL_DOC="$OUT/design_panel.design.json"
cat >"$PANEL_DOC" <<'JSON'
{
  "version": 1,
  "grid": { "step": 8, "major": 64, "snap": true, "guides": true },
  "devices": {
    "sofuu-phone-411": {
      "nodes": { "root/home/home_content/missing_card": { "dx": 8 } },
      "instances": []
    }
  }
}
JSON
run_case design_panel "$PANEL_DOC"

# D3.5: --design-autosave writes every commit, including undo.
run_case design_autosave "$AUTO_DOC" --design-autosave
run_case design_autosave_restart "$AUTO_DOC"

# D4: export the designed overrides, rebuild the bundle with the emitted
# module, and prove the applied bundle reproduces the designed node frames
# without loading the document. A second export with no document must be
# byte-neutral: its module applies zero overrides.
EXPORT_DOC="$OUT/design_export.design.json"
EXPORT_JS="$OUT/design_export.js"
EMPTY_JS="$OUT/design_export_empty.js"
APPLIED_BUNDLE="$OUT/v2_ui_design.bundle.js"
EMPTY_BUNDLE="$OUT/v2_ui_empty_design.bundle.js"

cat >"$EXPORT_DOC" <<'JSON'
{
  "version": 1,
  "app": "v2_ui.bundle.js",
  "devices": {
    "sofuu-phone-411": {
      "nodes": {
        "__emu_screen/__emu_screen_col/__emu_viewport/root/home/home_content/home_cards/starter_0": {
          "dx": 8,
          "dy": 16,
          "width": 300,
          "height": 64,
          "order": 1
        },
        "__emu_screen/__emu_screen_col/__emu_viewport/root/home/home_content/home_cards/starter_1": {
          "hidden": true
        }
      },
      "instances": []
    }
  }
}
JSON

echo "== design_export =="
"$SOFUU_BIN" ui emu "$BUNDLE" --headless \
  --platform android --device sofuu-phone-411 \
  --design-doc "$EXPORT_DOC" --design-export "$EXPORT_JS" \
  >"$OUT/design_export.stdout.log" 2>&1
if [[ ! -s "$EXPORT_JS" ]] || ! grep -q '"id": "starter_0"' "$EXPORT_JS"; then
  echo "error: design export did not contain starter_0" >&2
  exit 1
fi
node "$ROOT/scripts/v2_ui_bundle.js" --out "$APPLIED_BUNDLE" --design "$EXPORT_JS" >/dev/null

"$SOFUU_BIN" ui emu "$BUNDLE" --headless \
  --platform android --device sofuu-phone-411 \
  --design-doc "$EXPORT_DOC" \
  --journey "$ROOT/scripts/journeys/design_export.json" \
  --report "$OUT/design_export_doc.report.json" \
  >"$OUT/design_export_doc.stdout.log" 2>&1
check_report "$OUT/design_export_doc.report.json" design_export_doc

"$SOFUU_BIN" ui emu "$APPLIED_BUNDLE" --headless \
  --platform android --device sofuu-phone-411 --no-design-doc \
  --journey "$ROOT/scripts/journeys/design_export.json" \
  --report "$OUT/design_export_applied.report.json" \
  >"$OUT/design_export_applied.stdout.log" 2>&1
check_report "$OUT/design_export_applied.report.json" design_export_applied

python3 - "$OUT/design_export_doc.report.json" "$OUT/design_export_applied.report.json" <<'PY'
import json
import sys

doc = json.load(open(sys.argv[1], encoding="utf-8"))
applied = json.load(open(sys.argv[2], encoding="utf-8"))
a = doc["steps"][-1]["state"]["nodes"]
b = applied["steps"][-1]["state"]["nodes"]
if set(a) != set(b):
    sys.exit("design_export: node set changed")
for node_id, na in a.items():
    ra = na["rect"]
    rb = b[node_id]["rect"]
    for i, (x, y) in enumerate(zip(ra, rb)):
        if abs(x - y) > 0.05:
            sys.exit(f"design_export: {node_id}[{i}] {x} != {y}")
    ha = na.get("design_hidden")
    hb = b[node_id].get("design_hidden")
    if bool(ha) != bool(hb):
        sys.exit(f"design_export: {node_id} hidden {ha} != {hb}")
print(f"  design_export: {len(a)} node frames match")
PY

echo "== design_export_empty =="
"$SOFUU_BIN" ui emu "$BUNDLE" --headless \
  --platform android --device sofuu-phone-411 --no-design-doc \
  --design-export "$EMPTY_JS" \
  >"$OUT/design_export_empty.stdout.log" 2>&1
node "$ROOT/scripts/v2_ui_bundle.js" --out "$EMPTY_BUNDLE" --design "$EMPTY_JS" >/dev/null

"$SOFUU_BIN" ui emu "$BUNDLE" --headless \
  --platform android --device sofuu-phone-411 --no-design-doc \
  --journey "$ROOT/scripts/journeys/design_export.json" \
  --report "$OUT/design_export_plain.report.json" \
  >"$OUT/design_export_plain.stdout.log" 2>&1
check_report "$OUT/design_export_plain.report.json" design_export_plain

"$SOFUU_BIN" ui emu "$EMPTY_BUNDLE" --headless \
  --platform android --device sofuu-phone-411 --no-design-doc \
  --journey "$ROOT/scripts/journeys/design_export.json" \
  --report "$OUT/design_export_empty.report.json" \
  >"$OUT/design_export_empty_applied.stdout.log" 2>&1
check_report "$OUT/design_export_empty.report.json" design_export_empty

python3 - "$OUT/design_export_plain.report.json" "$OUT/design_export_empty.report.json" <<'PY'
import json
import sys

plain = json.load(open(sys.argv[1], encoding="utf-8"))
empty = json.load(open(sys.argv[2], encoding="utf-8"))
a = plain["steps"][-1]["state"]["nodes"]
b = empty["steps"][-1]["state"]["nodes"]
if set(a) != set(b):
    sys.exit("design_export_empty: node set changed")
for node_id, na in a.items():
    ra = na["rect"]
    rb = b[node_id]["rect"]
    for i, (x, y) in enumerate(zip(ra, rb)):
        if abs(x - y) > 0.001:
            sys.exit(f"design_export_empty: {node_id}[{i}] {x} != {y}")
print(f"  design_export_empty: {len(a)} node frames unchanged")
PY

echo "design journeys: $OUT"
