#!/usr/bin/env bash
# scripts/check-ui-tokens.sh - U7 token lint.
#
# Components and apps may only read semantic/accent tokens. Raw colour
# literals are confined to the token definitions:
#
#   sofuu-ui/src/theme.rs          core Theme (light/dark palette)
#   sofuu-ui/src/draw.rs           packed-colour constructors
#   sofuu-ui/src/kit/tokens.rs     shipped token set
#   sofuu-ui/src/kit/style.rs      tone palette
#   sofuu-ui/bindings/js/ui_kit.js read-only token mirror for user code
#
# Every other Rust file is scanned, including compiler/effects. A live debug
# overlay or transparent sentinel opts out on its own line with
# `// ui-token: allow`. Test modules are skipped from `#[cfg(test)]` onward,
# which is where every Rust test block in this crate lives.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

if ! command -v python3 >/dev/null 2>&1; then
    echo "ui-token-lint: python3 is required" >&2
    exit 1
fi

python3 - <<'PY'
import pathlib
import re
import sys

root = pathlib.Path("sofuu-ui/src")
allowed = {
    # Sanctioned token definitions only. Engine files are scanned; live debug
    # overlays opt out per line with `// ui-token: allow`.
    "theme.rs",
    "draw.rs",
    "tokens.rs",
    "style.rs",
}
# `#RRGGBB` / `#RRGGBBAA` and packed `0xRRGGBB` / `0xRRGGBBAA`. The word
# boundaries keep FNV/murmur 64-bit constants out of the match.
rust = re.compile(r"\b0x(?:[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})\b|#[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?\b")
js = re.compile(r"#[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?\b|\b0x(?:[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})\b")

hits = []
for path in sorted(root.rglob("*.rs")):
    if path.name in allowed:
        continue
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    cut = len(lines)
    for i, line in enumerate(lines):
        if "#[cfg(test)]" in line:
            cut = i
            break
    for i, line in enumerate(lines[:cut], 1):
        if "ui-token: allow" in line:
            continue
        if rust.search(line):
            hits.append((str(path), i, line.strip()))

for path in sorted((pathlib.Path("examples")).glob("*.js")):
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        stripped = line.strip()
        # Accept colours in prose comments; only executable literals count.
        if stripped.startswith(("//", "/*", "*")):
            continue
        code = line.split(" //", 1)[0]
        if js.search(code):
            hits.append((str(path), i, stripped))

if hits:
    print("ui-token-lint: hardcoded colours outside semantic/accent tokens", file=sys.stderr)
    for path, line, text in hits:
        print(f"  {path}:{line}: {text}", file=sys.stderr)
    print(
        "  use kit.tokens / Tokens::for_mode / Theme fields; define new colours in tokens.rs or style.rs",
        file=sys.stderr,
    )
    sys.exit(1)

print("ui-token-lint: 0 hardcoded colours outside tokens")
PY
