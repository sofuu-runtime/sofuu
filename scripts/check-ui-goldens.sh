#!/usr/bin/env bash
# scripts/check-ui-goldens.sh - U7 per-state visual regression.
#
#   bash scripts/check-ui-goldens.sh             # check baselines
#   bash scripts/check-ui-goldens.sh --update    # regenerate baselines
#   bash scripts/check-ui-goldens.sh --contact-only
#
# Baselines live in `sofuu-ui/tests/goldens/ui/`. The matrix is 5 states
# (rest/hover/pressed/focused/disabled) x 2 themes x 2 DPIs on an Android
# 360x640 profile. Captures are headless (`--headless`) and deterministic; the
# status/home bars are cropped because the emulator clock is wall-clock based.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

BIN="${SOFUU_BIN:-$ROOT/target/debug/sofuu}"
if [[ ! -x "$BIN" ]]; then
    echo "ui-goldens: missing $BIN (run 'make' or set SOFUU_BIN)" >&2
    exit 1
fi
export SOFUU_BIN="$BIN"

MODE="check"
CONTACT=""
for arg in "$@"; do
    case "$arg" in
        --update) MODE="update" ;;
        --check) MODE="check" ;;
        --contact-only) MODE="contact-only" ;;
        --no-contact) CONTACT="--no-contact" ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "ui-goldens: unknown argument '$arg'" >&2
            exit 2
            ;;
    esac
done

python3 "$ROOT/scripts/ui_goldens.py" "$MODE" ${CONTACT:+"$CONTACT"}
