#!/usr/bin/env bash
# scripts/gen-driver-bc.sh - recompile every shipped driver snapshot.
#
# Run after editing anything in src/js/, then rebuild (make): a release
# build embeds the .bc snapshots and NOT the sources, so the snapshot IS the
# shipped driver code.
#
#   scripts/gen-driver-bc.sh && make && make bc-check
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SOFUU="$ROOT/sofuu"
if [ ! -f "$SOFUU" ]; then
    echo "sofuu binary not found - run 'make' first" >&2
    exit 1
fi

cd "$ROOT" || exit 1
if [ -f "$ROOT/scripts/bundle-drivers.py" ]; then
    python3 "$ROOT/scripts/bundle-drivers.py"
fi
for js in src/js/*.js; do
    # Keep source-only files out of the snapshot lane (same marker the check
    # script uses; see memory_api.js).
    if grep -q '@sofuu-source-only' "$js"; then
        continue
    fi
    name="$(basename "$js" .js)"
    "$SOFUU" compile-bc "$js" "src/js/$name.bc" >/dev/null
    gzip -9 -n -k -f "src/js/$name.bc"
    if command -v advdef > /dev/null 2>&1; then
        advdef -z -4 "src/js/$name.bc.gz" > /dev/null 2>&1 || true
    fi
    echo "  compiled $name.js -> src/js/$name.bc ($(wc -c < "src/js/$name.bc" | tr -d ' ') B, gz: $(wc -c < "src/js/$name.bc.gz" | tr -d ' ') B)"
done
# The worker-backed memory shim is embedded gzipped beside its Rust binding;
# keep its gzip atomic with the source.
SHIM="crates/sofuu-core/src/rt/brain_worker_shim.js"
if [ -f "$SHIM" ]; then
    gzip -9 -n -k -f "$SHIM"
    echo "  compressed $SHIM -> $SHIM.gz ($(wc -c < "$SHIM.gz" | tr -d ' ') B)"
fi
echo "GEN-DRIVER-BC: done - now run 'make' so the binary embeds them"
