#!/usr/bin/env bash
# scripts/build_release_host.sh — release build for the host platform.
#
# The 5,924,454 B cap in RULES.md §3.1 is not platform-specific. On macOS the
# stable std does not fit it: this tree measures 7,454,480 B with stable std and
# 5,881,056 B through `make size-check` with the lean path below (2026-12-06,
# stripped `sofuu`). The Linux release scripts already take this path; this
# keeps the host build honest instead of shipping an over-cap artifact from
# `make`.
#
# Levers, all documented in docs/AGENT-PLATFORM-SIZE-BUDGET.md:
#   * std rebuilt with panic=abort          (~1.15 MB on the Linux artifact)
#   * -Zlocation-detail=none               (no panic file/line strings)
#     Do NOT add -Zfmt-debug=none: the runtime builds JS, temp-file names and
#     redaction-test messages with `{:?}`. That flag prints those values as
#     empty (verified: `lazy({:?},{:?})` becomes `lazy(,)`), which breaks the
#     lazy-driver bootstrap and thread-unique probe paths.
#   * -C force-unwind-tables=no             (Rust emits no unwind tables)
#   * C/C++ -Oz + per-function sections     (QuickJS/Kaze dead-strip)
#   * -Wl,-dead_strip,-no_function_starts   (drop unreachable sections and the
#                                            sampling-only LC_FUNCTION_STARTS)
#
# SOFUU_BUILD_STD=0 keeps the stable build for local debugging. It is over the
# cap and must not be published.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ "$(uname -s)" != "Darwin" ]; then
    # The cross scripts own Linux artifacts; a native Linux host has the same
    # flags available, but the linker switches below are Darwin-specific.
    exec cargo build --release
fi

BUILD_STD="${SOFUU_BUILD_STD:-1}"

# cc-rs reads these before it compiles QuickJS, Kaze, http-parser and the
# inference kernels. The build script already asks for -Oz; these flags add
# section granularity and remove unwind tables from the C side too.
NOUNWIND="-fno-asynchronous-unwind-tables -fno-unwind-tables -ffunction-sections -fdata-sections"
export CFLAGS="${CFLAGS:-} $NOUNWIND"
export CXXFLAGS="${CXXFLAGS:-} $NOUNWIND"
export SOFUU_KERNEL_OPT="${SOFUU_KERNEL_OPT:-z}"

REMAP="$(bash scripts/cross/remap_flags.sh 2>/dev/null || true)"
LINK_FLAGS="-C link-arg=-Wl,-dead_strip ${SOFUU_LINK_FLAGS:--C link-arg=-Wl,-no_function_starts}"
BASE_RUSTFLAGS="${RUSTFLAGS:-} ${REMAP} -C force-unwind-tables=no ${LINK_FLAGS}"

if [ "$BUILD_STD" != "0" ]; then
    if ! rustc +nightly --version >/dev/null 2>&1; then
        echo "ERROR: SOFUU_BUILD_STD=1 needs a nightly toolchain." >&2
        echo "       rustup toolchain install nightly" >&2
        echo "       rustup component add rust-src --toolchain nightly" >&2
        echo "       Set SOFUU_BUILD_STD=0 for a stable build (over the 5,924,454 B cap)." >&2
        exit 1
    fi
    if [ ! -d "$(rustc +nightly --print sysroot)/lib/rustlib/src/rust/library" ]; then
        echo "ERROR: nightly is missing rust-src." >&2
        echo "       rustup component add rust-src --toolchain nightly" >&2
        exit 1
    fi
    echo "→ building std from source with panic=abort (host size cap)"
    RUSTFLAGS="$BASE_RUSTFLAGS -Zunstable-options -Cpanic=abort -Zlocation-detail=none" \
        cargo +nightly build --release -Z build-std=std,panic_abort
else
    echo "→ SOFUU_BUILD_STD=0: stable std; this artifact is over the 5,924,454 B cap"
    RUSTFLAGS="$BASE_RUSTFLAGS" cargo build --release
fi
