#!/usr/bin/env bash
# Headless emulator journey gate (R10).
#
# Runs the checked-in v2 journey across every profile, parses the report and
# fails unless every step passed and every live audit has zero errors. A
# deliberately failing fixture proves the runner exits non-zero. Pass
# `--windowed` (macOS) to also run the window-geometry companion, which is
# opt-in because it opens one OS window.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOFUU_BIN="${SOFUU_BIN:-$ROOT/target/debug/sofuu}"
BUNDLE="$ROOT/build/v2_ui.bundle.js"
JOURNEY="$ROOT/scripts/journeys/v2_interactive.json"
WINDOW_JOURNEY="$ROOT/scripts/journeys/v2_window.json"
FAIL_FIXTURE="$ROOT/scripts/journeys/failing_assert.json"
HOST_APP="$ROOT/scripts/journeys/host_bridge_app.js"
HOST_JOURNEY="$ROOT/scripts/journeys/host_bridge.json"
OUT="${JOURNEY_OUT:-$ROOT/target/journeys}"
SHOT_DIR="$ROOT/scripts/journeys/out"
WINDOWED=0
[[ "${1:-}" == "--windowed" ]] && WINDOWED=1

if [[ ! -x "$SOFUU_BIN" ]]; then
  echo "error: $SOFUU_BIN is missing; build it first (cargo build -p sofuu-core)" >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1; then
  echo "error: node is required to generate the v2 bundle" >&2
  exit 1
fi

node "$ROOT/scripts/v2_ui_bundle.js" --out "$BUNDLE" >/dev/null
mkdir -p "$OUT"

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
if len(steps) < 16:
    sys.exit(f"{name}: expected at least 16 steps, got {len(steps)}")
for step in steps:
    if step.get("ok") is not True:
        sys.exit(f"{name}: step {step.get('index')} failed: {step.get('error')}")
    shot = step.get("screenshot") or {}
    audit = shot.get("audit") or {}
    summary = audit.get("summary") or {}
    errors = summary.get("errors", 0)
    if errors:
        sys.exit(f"{name}: step {step.get('index')} audit has {errors} errors")
print(f"  {name}: {len(steps)} steps, 0 audit errors")
PY
}

archive_shots() {
  local name="$1"
  if [[ -d "$SHOT_DIR" ]]; then
    rm -rf "$OUT/$name/shots"
    mkdir -p "$OUT/$name"
    mv "$SHOT_DIR" "$OUT/$name/shots"
  fi
}

run_case() {
  local name="$1"
  shift
  local report="$OUT/$name/report.json"
  mkdir -p "$OUT/$name"
  echo "== $name =="
  if ! "$SOFUU_BIN" ui emu "$BUNDLE" --headless "$@" \
      --journey "$JOURNEY" --report "$report" >"$OUT/$name/stdout.log" 2>&1; then
    cat "$OUT/$name/stdout.log"
    exit 1
  fi
  check_report "$report" "$name"
  archive_shots "$name"
}

run_v2_app() {
  local name="$1"
  local journey="$2"
  shift 2
  local report="$OUT/$name/report.json"
  mkdir -p "$OUT/$name"
  echo "== $name =="
  if ! "$SOFUU_BIN" ui emu "$BUNDLE" --headless "$@" \
      --journey "$journey" --report "$report" >"$OUT/$name/stdout.log" 2>&1; then
    cat "$OUT/$name/stdout.log"
    exit 1
  fi
  check_report "$report" "$name"
  archive_shots "$name"
}

run_case android-phone --platform android --device sofuu-phone-411 --theme light
run_case ios-phone --platform ios --theme light
run_case macos-desktop --platform macos --theme light
run_case windows-desktop --platform windows --theme light
run_case linux-desktop --platform linux --theme light

echo "== v2 app slices (A3-A5) =="
run_v2_app v2-chat "$ROOT/scripts/journeys/v2_chat.json" \
  --host-bridge --platform android --device sofuu-phone-411 --theme light
run_v2_app v2-remote "$ROOT/scripts/journeys/v2_remote.json" \
  --host-bridge --policy "$ROOT/scripts/journeys/v2_lan_policy.json" \
  --platform android --device sofuu-phone-411 --theme light

echo "== U4 host bridge faults =="
mkdir -p "$OUT/host_bridge"
if ! "$SOFUU_BIN" ui emu "$HOST_APP" --headless --host-bridge \
    --journey "$HOST_JOURNEY" --report "$OUT/host_bridge/report.json" \
    >"$OUT/host_bridge/stdout.log" 2>&1; then
  cat "$OUT/host_bridge/stdout.log"
  exit 1
fi
check_report "$OUT/host_bridge/report.json" "host-bridge"
python3 - "$OUT/host_bridge/report.json" <<'PYJ'
import json
import sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
host = report.get("host") or {}
if host.get("enabled") is not True:
    sys.exit("host bridge report is not enabled")
if host.get("faults"):
    sys.exit(f"host bridge left faults set: {host.get('faults')}")
print(f"  host bridge: {host.get('journal', 0)} envelopes, 0 faults left")
PYJ

echo "== failing fixture (must exit non-zero) =="
mkdir -p "$OUT/failing"
if "$SOFUU_BIN" ui emu "$BUNDLE" --headless --platform android \
    --device sofuu-phone-411 --theme light \
    --journey "$FAIL_FIXTURE" --report "$OUT/failing/report.json" \
    >"$OUT/failing/stdout.log" 2>&1; then
  echo "error: failing fixture unexpectedly passed" >&2
  cat "$OUT/failing/stdout.log" >&2
  exit 1
fi
python3 - "$OUT/failing/report.json" <<'PY'
import json
import sys
report = json.load(open(sys.argv[1], encoding="utf-8"))
if report.get("ok") is not False:
    sys.exit("failing fixture report did not record ok=false")
print("  failing fixture: non-zero exit and ok=false")
PY

if [[ "$WINDOWED" == "1" ]]; then
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "== windowed geometry: skipped (macOS only) =="
  else
    echo "== windowed geometry (one OS window) =="
    local_report="$OUT/windowed/report.json"
    mkdir -p "$OUT/windowed"
    "$SOFUU_BIN" ui emu "$BUNDLE" --platform android --device sofuu-phone-411 \
      --theme light --journey "$WINDOW_JOURNEY" --report "$local_report" \
      >"$OUT/windowed/stdout.log" 2>&1
    check_report "$local_report" "windowed-geometry"
  fi
fi

echo "journeys: $OUT"
