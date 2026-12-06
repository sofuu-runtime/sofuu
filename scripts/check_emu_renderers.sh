#!/usr/bin/env bash
# Requested-vs-actual GPU renderer matrix (R7).
#
# `auto` may fall back to software; an explicit backend must either run that
# backend or fail loudly. This script never opens a window.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOFUU_BIN="${SOFUU_BIN:-$ROOT/target/debug/sofuu}"
BUNDLE="$ROOT/build/v2_ui.bundle.js"
OUT="${RENDERER_OUT:-$ROOT/target/renderers}"

if [[ ! -x "$SOFUU_BIN" ]]; then
  echo "error: $SOFUU_BIN is missing; build it first (cargo build -p sofuu-core)" >&2
  exit 1
fi
if [[ ! -f "$BUNDLE" ]]; then
  node "$ROOT/scripts/v2_ui_bundle.js" --out "$BUNDLE" >/dev/null
fi
mkdir -p "$OUT"

case "$(uname -s)" in
  Darwin) HOST_BACKEND=metal; UNAVAILABLE=(egl wgl); EXTRA_OK=(vulkan) ;;
  Linux)  HOST_BACKEND=egl;   UNAVAILABLE=(metal wgl); EXTRA_OK=() ;;
  *)      HOST_BACKEND=wgl;   UNAVAILABLE=(metal egl); EXTRA_OK=() ;;
esac

run_ok() {
  local requested="$1"
  echo "== $requested =="
  SOFUU_EMU_RENDERER="$requested" "$SOFUU_BIN" ui snapshot "$BUNDLE" \
    --platform android --device sofuu-phone-411 --theme light \
    --out "$OUT/$requested.png" --json >"$OUT/$requested.json" \
    2>"$OUT/$requested.err"
  python3 - "$OUT/$requested.json" "$requested" "$HOST_BACKEND" <<'PY'
import json
import sys

path, requested, host_backend = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.load(open(path, encoding="utf-8"))
actual = data.get("renderer")
recorded = data.get("renderer_requested")
if recorded != requested:
    sys.exit(f"requested metadata is {recorded!r}, expected {requested!r}")
if requested == "software":
    if actual != "software":
        sys.exit(f"software request produced {actual!r}")
elif requested == "auto":
    if actual not in {host_backend, "software"}:
        sys.exit(f"auto produced unexpected backend {actual!r}")
elif actual != requested:
    sys.exit(f"explicit {requested!r} produced {actual!r}")
print(f"  renderer {actual} (requested {recorded})")
PY
}

run_ok auto
run_ok "$HOST_BACKEND"
run_ok software
for backend in "${EXTRA_OK[@]}"; do
  run_ok "$backend"
done

for backend in "${UNAVAILABLE[@]}"; do
  echo "== $backend (must fail loudly) =="
  if SOFUU_EMU_RENDERER="$backend" "$SOFUU_BIN" ui snapshot "$BUNDLE" \
      --platform android --device sofuu-phone-411 --theme light \
      --out "$OUT/$backend.png" --json >"$OUT/$backend.json" 2>"$OUT/$backend.err"; then
    echo "error: explicit $backend unexpectedly succeeded" >&2
    cat "$OUT/$backend.json" >&2
    exit 1
  fi
  if ! grep -q "requested renderer '$backend' is unavailable" "$OUT/$backend.err"; then
    echo "error: $backend failed without the explicit diagnostics:" >&2
    cat "$OUT/$backend.err" >&2
    exit 1
  fi
  echo "  $(tail -1 "$OUT/$backend.err")"
done

echo "renderers: $OUT"
