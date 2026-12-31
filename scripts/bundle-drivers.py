#!/usr/bin/env python3
"""Bundle ordered JS driver source parts back into single-file drivers.

Sofuu embeds each shipped driver as a single QuickJS bytecode snapshot
(`src/js/<name>.bc.gz`), so keeping modular source files under
`src/js/<name>/` with a deterministic manifest preserves zero runtime/loader
overhead while shrinking the files developers read and edit.

Usage:
    python3 scripts/bundle-drivers.py            # rebuild bundles from parts
    python3 scripts/bundle-drivers.py --check    # verify bundles match parts
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DRIVERS = ("agent", "tools")


def read_manifest(driver: str) -> list[pathlib.Path]:
    parts_dir = ROOT / "src" / "js" / driver
    manifest = parts_dir / "manifest.txt"
    if not manifest.is_file():
        return []
    out: list[pathlib.Path] = []
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        p = parts_dir / line
        if not p.is_file():
            raise FileNotFoundError(f"{manifest}: missing part {line}")
        out.append(p)
    return out


def main() -> int:
    check_only = "--check" in sys.argv[1:]
    failed = False
    bundled = 0
    for driver in DRIVERS:
        parts = read_manifest(driver)
        if not parts:
            continue
        bundled += 1
        target = ROOT / "src" / "js" / f"{driver}.js"
        assembled = b"".join(p.read_bytes() for p in parts)
        if check_only:
            current = target.read_bytes() if target.is_file() else b""
            if current != assembled:
                print(
                    f"DRIFT    src/js/{driver}.js does not match src/js/{driver}/* "
                    f"({len(current)} B vs {len(assembled)} B) — run scripts/bundle-drivers.py"
                )
                failed = True
            else:
                print(f"OK       src/js/{driver}.js matches {len(parts)} parts ({len(assembled)} B)")
        else:
            target.write_bytes(assembled)
            print(f"BUNDLED  src/js/{driver}.js <- {len(parts)} parts ({len(assembled)} B)")
    if failed:
        return 1
    if bundled == 0:
        print("No driver manifests found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
