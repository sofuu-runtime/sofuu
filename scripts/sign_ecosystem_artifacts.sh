#!/usr/bin/env sh
# scripts/sign_ecosystem_artifacts.sh — dual-sign (or verify) release
# ecosystem artifacts with the Ed25519 + ML-DSA envelope:
#   libsofuu_gpu.dylib/.so, libsofuu.xcframework(.zip), *.aar, *.apk,
#   plugin bundles, *.kazebc, and any other file passed on the command line.
#
#   SOFUU_PQC_SEED_FILE=/path/to/seed scripts/sign_ecosystem_artifacts.sh <file>...
#   SOFUU_PQC_PUBKEY=<hex> scripts/sign_ecosystem_artifacts.sh --verify <file>...
#
# Each artifact gets a sibling <file>.sig.pqc.json. Directories (for example
# .xcframework) are zipped deterministically before signing if the caller
# passes the directory path.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SIGN="$ROOT/scripts/sign_release.sh"
MODE="sign"
if [ "${1:-}" = "--verify" ]; then
    MODE="verify"
    shift
fi

if [ "$#" -eq 0 ]; then
    echo "Usage: SOFUU_PQC_SEED_FILE=<file> $0 <artifact>... | SOFUU_PQC_PUBKEY=<hex> $0 --verify <artifact>..." >&2
    exit 2
fi

fail=0
for art in "$@"; do
    target="$art"
    if [ -d "$art" ]; then
        target="${art%/}.zip"
        (cd "$(dirname "$art")" && zip -qr -X "$(basename "$target")" "$(basename "$art")")
    fi
    if [ "$MODE" = "verify" ]; then
        PUB="${SOFUU_PQC_PUBKEY:-}"
        if ! "$SIGN" --verify-artifact "$target" "$PUB"; then
            fail=1
        fi
    else
        if ! "$SIGN" --sign-artifact "$target"; then
            fail=1
        fi
    fi
done
exit "$fail"
