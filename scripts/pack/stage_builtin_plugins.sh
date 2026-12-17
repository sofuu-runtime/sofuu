#!/usr/bin/env bash
# stage_builtin_plugins.sh — put the on-disk first-party plugins in a CLI release stage.
#
# `@builtin/collab` is resolved from builtin-plugins/collab/collab.ts relative to
# SOFUU_ROOT, the cwd ancestors, or the executable's ancestors. A checkout has
# that file beside the Cargo workspace; a downloaded archive or npm package
# does not unless it is staged here. The plugin is not embedded in the binary
# (it stays opt-in), so the companion payload is what makes `plugin add
# @builtin/collab` work on a non-checkout install.
#
# Usage: bash scripts/pack/stage_builtin_plugins.sh <dest-dir> [<repo-root>]
set -u

dest="${1:?usage: stage_builtin_plugins.sh <dest-dir> [<repo-root>]}"
root="${2:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
src="$root/builtin-plugins"

if [ ! -f "$src/collab/collab.ts" ]; then
    echo "stage_builtin_plugins: ✗ builtin-plugins/collab/collab.ts not found under $root" >&2
    exit 1
fi

rm -rf "$dest/builtin-plugins"
mkdir -p "$dest/builtin-plugins/collab" || exit 1
cp "$src/README.md" "$dest/builtin-plugins/README.md" || exit 1
cp "$src/collab/collab.ts" "$dest/builtin-plugins/collab/collab.ts" || exit 1
cp "$src/collab/README.md" "$dest/builtin-plugins/collab/README.md" || exit 1
