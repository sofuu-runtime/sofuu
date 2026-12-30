#!/usr/bin/env sh
# scripts/sign_release.sh — sign (or verify) a release manifest with minisign.
#
# R7.P4: SHA-256 digests prove the download was not corrupted; a signature
# proves the digest came from us. This script is the signing half; install.sh
# is the verifying half.
#
# Signing (CI, or a release manager's machine):
#   SOFUU_MINISIGN_SECRET_KEY=/path/to/sofuu.key \
#   SOFUU_MINISIGN_PUBKEY=RWQ... \
#     scripts/sign_release.sh dist/SHA256SUMS
#
#   → dist/SHA256SUMS.minisig
#
#   SOFUU_MINISIGN_SECRET_KEY must be a FILE (0600) holding the secret key —
#   never an inline secret in the environment, so it cannot leak through
#   `ps` or a crash dump.
#   SOFUU_MINISIGN_PUBKEY, when set, makes the script verify its own output:
#   a signature that does not validate against the published key is a bug,
#   not a release.
#
# Verifying (anyone):
#   scripts/sign_release.sh --verify dist/SHA256SUMS RWQ...
#
# Hybrid PQC envelope (PQC2, optional):
#   SOFUU_PQC_SEED_FILE=/path/to/pqc-seed.hex scripts/sign_release.sh dist/SHA256SUMS
#     → also writes dist/SHA256SUMS.sig.pqc.json (Ed25519 + ML-DSA-65).
#   SOFUU_PQC_PUBKEY=<1984-byte hex> makes --verify check it too.
#   SOFUU_PQC_PARAMS=87 selects the ML-DSA-87 root/release envelope
#     (2624-byte hex pubkey) instead of the default ML-DSA-65.
#   The helper binary is $SOFUU_PQC_BIN, else target/{release,debug}/pqc-artifact,
#   else `pqc-artifact` on PATH. Without a seed file nothing changes.
set -eu

usage() {
    echo "Usage: SOFUU_MINISIGN_SECRET_KEY=<keyfile> [SOFUU_MINISIGN_PUBKEY=<base64>] $0 <manifest>" >&2
    echo "       $0 --verify <manifest> <base64-public-key>" >&2
    exit 2
}

pqc_bin() {
    if [ -n "${SOFUU_PQC_BIN:-}" ]; then
        echo "$SOFUU_PQC_BIN"
    elif [ -x target/release/pqc-artifact ]; then
        echo target/release/pqc-artifact
    elif [ -x target/debug/pqc-artifact ]; then
        echo target/debug/pqc-artifact
    else
        command -v pqc-artifact
    fi
}

release_pqc_bin() {
    helper="$(pqc_bin)" || return 1
    if [ -x "$helper" ] && [ "$("$helper" provider)" = ring+aws-lc ]; then
        printf '%s\n' "$helper"
    else
        echo "✗ Build the ring and AWS-LC helper with cargo build -p sofuu-pqc --bin pqc-artifact" >&2
        return 1
    fi
}

if [ "${1:-}" = "--sign-artifact" ]; then
    [ $# -eq 2 ] || usage
    ART="$2"
    [ -f "$ART" ] || { echo "✗ artifact not found: $ART" >&2; exit 1; }
    SEED_FILE="${SOFUU_PQC_SEED_FILE:-}"
    [ -n "$SEED_FILE" ] && [ -f "$SEED_FILE" ] || {
        echo "✗ SOFUU_PQC_SEED_FILE must name the 64-byte dual signing seed file" >&2
        exit 1
    }
    PQC_BIN="$(release_pqc_bin)"
    [ -n "$PQC_BIN" ] && [ -x "$PQC_BIN" ] || {
        echo "✗ pqc-artifact helper not found" >&2
        exit 1
    }
    "$PQC_BIN" sign --artifact "$ART" --seed-file "$SEED_FILE" --params "${SOFUU_PQC_PARAMS:-65}" \
        --out "${ART}.sig.pqc.json"
    echo "✓ wrote ${ART}.sig.pqc.json (Ed25519 + ML-DSA-${SOFUU_PQC_PARAMS:-65})"
    exit 0
fi

if [ "${1:-}" = "--verify-artifact" ]; then
    [ $# -eq 3 ] || usage
    ART="$2"
    PUB="${3:-${SOFUU_PQC_PUBKEY:-}}"
    [ -f "$ART" ] || { echo "✗ artifact not found: $ART" >&2; exit 1; }
    [ -f "${ART}.sig.pqc.json" ] || { echo "✗ signature not found: ${ART}.sig.pqc.json" >&2; exit 1; }
    [ -n "$PUB" ] || { echo "✗ public key required" >&2; exit 1; }
    PQC_BIN="$(release_pqc_bin)"
    [ -n "$PQC_BIN" ] && [ -x "$PQC_BIN" ] || { echo "✗ pqc-artifact helper not found" >&2; exit 1; }
    "$PQC_BIN" verify --artifact "$ART" --params "${SOFUU_PQC_PARAMS:-65}" \
        --manifest "${ART}.sig.pqc.json" --pubkey "$PUB"
    exit 0
fi

if [ "${1:-}" = "--verify" ]; then
    [ $# -eq 3 ] || usage
    MANIFEST="$2"
    PUBKEY="$3"
    [ -f "$MANIFEST" ] || { echo "✗ manifest not found: $MANIFEST" >&2; exit 1; }
    [ -f "${MANIFEST}.minisig" ] || { echo "✗ signature not found: ${MANIFEST}.minisig" >&2; exit 1; }
    command -v minisign > /dev/null 2>&1 || { echo "✗ minisign is not installed" >&2; exit 1; }
    minisign -Vm "$MANIFEST" -P "$PUBKEY" -x "${MANIFEST}.minisig"
    echo "✓ signature verifies against the published key"
    if [ -n "${SOFUU_PQC_PUBKEY:-}" ] && [ -f "${MANIFEST}.sig.pqc.json" ]; then
        PQC_BIN="$(release_pqc_bin)"
        "$PQC_BIN" verify --artifact "$MANIFEST" --params "${SOFUU_PQC_PARAMS:-65}" \
            --manifest "${MANIFEST}.sig.pqc.json" --pubkey "$SOFUU_PQC_PUBKEY"
    fi
    exit 0
fi

[ $# -eq 1 ] || usage
MANIFEST="$1"
[ -f "$MANIFEST" ] || { echo "✗ manifest not found: $MANIFEST" >&2; exit 1; }
command -v minisign > /dev/null 2>&1 || {
    echo "✗ minisign is not installed (brew install minisign / apt install minisign)" >&2
    exit 1
}

SECRET="${SOFUU_MINISIGN_SECRET_KEY:-}"
if [ -z "$SECRET" ]; then
    echo "SOFUU_MINISIGN_SECRET_KEY is not set — nothing signed." >&2
    echo "  (CI treats this as 'no signing key configured', not as a failure.)" >&2
    exit 3
fi
[ -f "$SECRET" ] || { echo "✗ SOFUU_MINISIGN_SECRET_KEY must be a key FILE (0600), got: $SECRET" >&2; exit 1; }

# Sign with the key file only; minisign may still prompt for its password when
# the key is encrypted, which is exactly what a CI secret store should supply
# through a tty-less agent. -t attaches a trusted comment (accidentally omitted
# in the past; it is part of the signed payload).
minisign -Sm "$MANIFEST" -s "$SECRET" -x "${MANIFEST}.minisig" -t "sofuu release manifest"

PUBKEY="${SOFUU_MINISIGN_PUBKEY:-}"
if [ -n "$PUBKEY" ]; then
    minisign -Vm "$MANIFEST" -P "$PUBKEY" -x "${MANIFEST}.minisig" \
        || { echo "✗ the signature just produced does not verify against SOFUU_MINISIGN_PUBKEY" >&2; exit 1; }
    echo "✓ ${MANIFEST}.minisig verifies against SOFUU_MINISIGN_PUBKEY"
else
    echo "✓ wrote ${MANIFEST}.minisig"
    echo "  (set SOFUU_MINISIGN_PUBKEY to self-verify; publish that key in install.sh)"
fi

# Optional hybrid post-quantum envelope over the same manifest.
if [ -n "${SOFUU_PQC_SEED_FILE:-}" ]; then
    [ -f "$SOFUU_PQC_SEED_FILE" ] || {
        echo "✗ SOFUU_PQC_SEED_FILE is not a file: $SOFUU_PQC_SEED_FILE" >&2
        exit 1
    }
    PQC_BIN="$(release_pqc_bin)"
    [ -n "$PQC_BIN" ] && [ -x "$PQC_BIN" ] || {
        echo "✗ pqc-artifact helper not found (build with: cargo build -p sofuu-pqc --bin pqc-artifact)" >&2
        exit 1
    }
    "$PQC_BIN" sign --artifact "$MANIFEST" --seed-file "$SOFUU_PQC_SEED_FILE" --params "${SOFUU_PQC_PARAMS:-65}" \
        --out "${MANIFEST}.sig.pqc.json"
    echo "✓ wrote ${MANIFEST}.sig.pqc.json (Ed25519 + ML-DSA-${SOFUU_PQC_PARAMS:-65})"
else
    echo "  (set SOFUU_PQC_SEED_FILE to also emit the hybrid PQC envelope)"
fi
