#!/usr/bin/env sh
# Sofuu install script — https://sofuu.xyz/install
# Usage: curl -fsSL https://sofuu.xyz/install | sh
#
# Prefer a package manager? The same binary installs via:
#   npm install -g sofuu      (or: npx sofuu)
#   https://sofuu.xyz/downloads  (tarball + .sha256, any platform)
set -e

# ── Target directory ──────────────────────────────────────────
if [ -n "$SOFUU_INSTALL_DIR" ]; then
    INSTALL_DIR="$SOFUU_INSTALL_DIR"
elif [ -w "/usr/local/bin" ] || [ -w "/usr/local/bin/sofuu" ]; then
    INSTALL_DIR="/usr/local/bin"
elif echo ":$PATH:" | grep -q ":$HOME/.local/bin:"; then
    INSTALL_DIR="$HOME/.local/bin"
    mkdir -p "$INSTALL_DIR" 2>/dev/null || true
elif [ "$(id -u)" -eq 0 ]; then
    INSTALL_DIR="/usr/local/bin"
elif [ -d "$HOME/.local/bin" ]; then
    INSTALL_DIR="$HOME/.local/bin"
else
    INSTALL_DIR="/usr/local/bin"
fi
BINARY="sofuu"

# ── Release signature (R7.P4) ─────────────────────────────────
# Published minisign public key for SHA256SUMS. An empty value means no key
# has been published yet: this script then says so and installs on the
# SHA-256 checksum alone. Set this to the base64 "RW…" key to turn signature
# verification ON — after that, a missing signature or tool is a hard failure,
# not a warning. NEVER paste a private key here.
SOFUU_MINISIGN_PUBKEY=""

# ── Hybrid PQC signature (PQC2) ───────────────────────────────
# Dual Ed25519 + ML-DSA root public key (hex) for SHA256SUMS.sig.pqc.json.
# Empty (default) means no PQC key is pinned yet and this half is skipped,
# exactly like the minisign key above. Pin the 1984-byte ML-DSA-65 key
# (3968 hex chars) or the 2624-byte ML-DSA-87 root key (5248 hex chars) —
# or export SOFUU_PQC_PUBKEY — to turn dual verification ON; after that a
# missing manifest/helper or a bad signature is a hard failure.
SOFUU_PQC_PUBKEY="${SOFUU_PQC_PUBKEY:-}"

# ── Detect platform ───────────────────────────────────────────
OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)

case "$ARCH" in
    arm64|aarch64) ARCH="arm64"  ;;
    x86_64)        ARCH="x86_64" ;;
    *)
        echo "Unsupported architecture: $ARCH"
        exit 1
        ;;
esac

case "$OS" in
    darwin) PLATFORM="darwin" ;;
    linux)  PLATFORM="linux"  ;;
    *)
        echo "Unsupported OS: $OS"
        exit 1
        ;;
esac

ASSET_NAME="sofuu-${PLATFORM}-${ARCH}"
ARCHIVE_NAME="${ASSET_NAME}.tar.gz"
CHECKSUM_NAME="${ARCHIVE_NAME}.sha256"

# ── Download location (served straight from sofuu.xyz) ──────
BASE_URL="https://sofuu.xyz/downloads"
ARCHIVE_URL="${BASE_URL}/${ARCHIVE_NAME}"
CHECKSUM_URL="${BASE_URL}/${CHECKSUM_NAME}"

echo "→ Downloading sofuu (${PLATFORM}/${ARCH})..."
TMP_DIR=$(mktemp -d)
if ! curl -fsSL "$ARCHIVE_URL" -o "${TMP_DIR}/${ARCHIVE_NAME}"; then
    echo "✗ No pre-built binary for ${PLATFORM}/${ARCH} yet." >&2
    echo "  Published builds live at https://sofuu.xyz/downloads" >&2
    exit 1
fi

# ── Verify checksum ───────────────────────────────────────────
echo "→ Verifying checksum..."
curl -fsSL "$CHECKSUM_URL" -o "${TMP_DIR}/${CHECKSUM_NAME}"
cd "$TMP_DIR"
# sha256sum on Linux, shasum on macOS
if command -v sha256sum > /dev/null 2>&1; then
    sha256sum -c "${CHECKSUM_NAME}"
elif command -v shasum > /dev/null 2>&1; then
    # Convert format: sha256sum uses "hash  file" but shasum -a 256 expects same
    shasum -a 256 -c "${CHECKSUM_NAME}"
else
    echo "✗ No checksum tool (sha256sum/shasum) found — refusing to install an unverified binary." >&2
    exit 1
fi
cd -

# ── Verify the signed manifest (R7.P4) ────────────────────────
# Fail-closed once a key is published: a missing SHA256SUMS, a missing
# signature, a missing minisign, or a bad signature all abort the install.
# With no key published the script states that plainly instead of implying
# a verification that did not happen.
if [ -n "$SOFUU_MINISIGN_PUBKEY" ]; then
    echo "→ Verifying release signature..."
    command -v minisign > /dev/null 2>&1 || {
        echo "✗ minisign is required to verify this release — install it (brew install minisign / apt install minisign)." >&2
        exit 1
    }
    if ! curl -fsSL "${BASE_URL}/SHA256SUMS" -o "${TMP_DIR}/SHA256SUMS"; then
        echo "✗ signed manifest SHA256SUMS is missing for this release — refusing." >&2
        exit 1
    fi
    if ! curl -fsSL "${BASE_URL}/SHA256SUMS.minisig" -o "${TMP_DIR}/SHA256SUMS.minisig"; then
        echo "✗ signature SHA256SUMS.minisig is missing for this release — refusing." >&2
        exit 1
    fi
    minisign -Vm "${TMP_DIR}/SHA256SUMS" -P "$SOFUU_MINISIGN_PUBKEY" \
        -x "${TMP_DIR}/SHA256SUMS.minisig" > /dev/null || {
        echo "✗ Release signature does not verify — refusing to install." >&2
        exit 1
    }
    SIGNED_LINE=$(grep -E "[[:space:]]\*?${ARCHIVE_NAME}\$" "${TMP_DIR}/SHA256SUMS" | head -1 || true)
    [ -n "$SIGNED_LINE" ] || {
        echo "✗ Signed manifest does not list ${ARCHIVE_NAME} — refusing." >&2
        exit 1
    }
    SIGNED_HASH=$(printf '%s\n' "$SIGNED_LINE" | cut -d' ' -f1)
    if command -v sha256sum > /dev/null 2>&1; then
        ACTUAL=$(sha256sum "${TMP_DIR}/${ARCHIVE_NAME}" | cut -d' ' -f1)
    else
        ACTUAL=$(shasum -a 256 "${TMP_DIR}/${ARCHIVE_NAME}" | cut -d' ' -f1)
    fi
    if [ "$ACTUAL" != "$SIGNED_HASH" ]; then
        echo "✗ Archive hash does not match the SIGNED manifest — refusing." >&2
        exit 1
    fi
    echo "→ Release signature verified."
else
    echo "→ Signature: no public key published yet — SHA-256 checksum only."
fi

# ── Verify the hybrid PQC envelope (PQC2) ─────────────────────
# Runs only when a root key is pinned above or via the environment. Once
# pinned it is fail-closed: a malformed key, a missing helper/manifest, or
# a signature that does not verify aborts the install.
if [ -n "$SOFUU_PQC_PUBKEY" ]; then
    echo "→ Verifying hybrid PQC signature..."
    case ${#SOFUU_PQC_PUBKEY} in
        3968) PQC_PARAMS="65" ;;
        5248) PQC_PARAMS="87" ;;
        *)
            echo "✗ SOFUU_PQC_PUBKEY is not a 1984-byte (ML-DSA-65) or 2624-byte (ML-DSA-87) hex key — refusing." >&2
            exit 1
            ;;
    esac
    PQC_BIN="${SOFUU_PQC_BIN:-}"
    if [ -z "$PQC_BIN" ]; then
        PQC_BIN=$(command -v pqc-artifact || true)
    fi
    [ -n "$PQC_BIN" ] && [ -x "$PQC_BIN" ] || {
        echo "✗ pqc-artifact helper is required to verify this release — build it with: cargo build -p sofuu-pqc --bin pqc-artifact (or set SOFUU_PQC_BIN)." >&2
        exit 1
    }
    if [ ! -f "${TMP_DIR}/SHA256SUMS" ]; then
        if ! curl -fsSL "${BASE_URL}/SHA256SUMS" -o "${TMP_DIR}/SHA256SUMS"; then
            echo "✗ signed manifest SHA256SUMS is missing for this release — refusing." >&2
            exit 1
        fi
    fi
    if ! curl -fsSL "${BASE_URL}/SHA256SUMS.sig.pqc.json" -o "${TMP_DIR}/SHA256SUMS.sig.pqc.json"; then
        echo "✗ PQC signature SHA256SUMS.sig.pqc.json is missing for this release — refusing." >&2
        exit 1
    fi
    "$PQC_BIN" verify --artifact "${TMP_DIR}/SHA256SUMS" --params "$PQC_PARAMS" \
        --manifest "${TMP_DIR}/SHA256SUMS.sig.pqc.json" --pubkey "$SOFUU_PQC_PUBKEY" || {
        echo "✗ E_UI_SIG_INVALID: hybrid PQC signature does not verify — refusing to install." >&2
        exit 1
    }
    echo "→ Hybrid PQC signature verified (Ed25519 + ML-DSA-${PQC_PARAMS})."
fi

# ── Sanity-check archive members ──────────────────────────────
# P3 (AUDIT-2026-09-07): extraction used to run on whatever the tarball
# contained. A compromised or MITM'd archive could carry `../` or
# absolute-path members that escape the temp dir while extracting. The
# checksum above already ties the tarball to the release; this refuses
# any member that would write outside $TMP_DIR regardless.
if tar -tzf "${TMP_DIR}/${ARCHIVE_NAME}" | grep -Eq '(^|/)\.\.(/|$)|^/'; then
    echo "✗ Archive contains path-traversal members — refusing to extract." >&2
    exit 1
fi

# ── Extract ───────────────────────────────────────────────────
tar -xzf "${TMP_DIR}/${ARCHIVE_NAME}" -C "$TMP_DIR"
chmod +x "${TMP_DIR}/${ASSET_NAME}"

# P3 (AUDIT-2026-09-07): the checksum above covers the tarball only. If the
# checksums file also lists the raw binary, verify the extracted file
# directly — a packing mistake (or a tampered extraction) is caught here.
# When the release ships only the archive's hash, this is a no-op.
BIN_LINE=$(grep -E "[[:space:]]\*?${ASSET_NAME}\$" "${TMP_DIR}/${CHECKSUM_NAME}" 2>/dev/null | head -1 || true)
if [ -n "$BIN_LINE" ]; then
    EXPECTED_HASH=$(printf '%s\n' "$BIN_LINE" | cut -d' ' -f1)
    if command -v sha256sum > /dev/null 2>&1; then
        ACTUAL_HASH=$(sha256sum "${TMP_DIR}/${ASSET_NAME}" | cut -d' ' -f1)
    else
        ACTUAL_HASH=$(shasum -a 256 "${TMP_DIR}/${ASSET_NAME}" | cut -d' ' -f1)
    fi
    if [ "$ACTUAL_HASH" != "$EXPECTED_HASH" ]; then
        echo "✗ Extracted binary checksum mismatch — refusing to install." >&2
        exit 1
    fi
    echo "→ Extracted binary checksum verified."
fi

# ── Install ───────────────────────────────────────────────────
echo "→ Installing to ${INSTALL_DIR}/${BINARY}..."
mkdir -p "$INSTALL_DIR" 2>/dev/null || true
if cp -f "${TMP_DIR}/${ASSET_NAME}" "${INSTALL_DIR}/${BINARY}" 2>/dev/null; then
    chmod +x "${INSTALL_DIR}/${BINARY}"
elif [ -w "$INSTALL_DIR" ]; then
    mv "${TMP_DIR}/${ASSET_NAME}" "${INSTALL_DIR}/${BINARY}"
    chmod +x "${INSTALL_DIR}/${BINARY}"
else
    sudo cp -f "${TMP_DIR}/${ASSET_NAME}" "${INSTALL_DIR}/${BINARY}"
    sudo chmod +x "${INSTALL_DIR}/${BINARY}"
fi

rm -rf "$TMP_DIR"

# ── Verify ────────────────────────────────────────────────────
echo ""
echo "Sofuu installed successfully!"
echo ""
"${INSTALL_DIR}/${BINARY}" version
echo ""
echo "   Docs: https://sofuu.xyz"
echo "   Run:  sofuu run app.js"
echo "   REPL: sofuu"
echo ""
