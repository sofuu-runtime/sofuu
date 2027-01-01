#!/usr/bin/env python3
"""Panic-site ratchet for scoped agent/AI and UI/GPU/EMU paths (AGP-007).

`unwrap()` and `expect(` abort the process under `panic = "abort"`. A site on
a path reachable from model weights, network input, user input, file content
or tool output is therefore a remote crash, not a recoverable bug.

The plan's target is zero. Reaching zero in `domains/infer/**` in one pass
would rewrite ~100 sites whose invariants are not individually documented, so
this gate does the honest half: it records today's counts per file and fails
when a file grows. Converted sites may fall below their baseline freely; run
`--update` only when the number went DOWN.

Test modules are not counted: `#[cfg(test)]` / `#[cfg(all(test` cuts the file
at that line, and obviously-inert lines (comments, `#[cfg(test)]` helpers) are
excluded. String literals that merely mention `unwrap()` are not lines we can
distinguish cheaply; a false positive only makes the baseline conservative.

Usage:
    scripts/check-panic-ratchet.py            # check against the baseline
    scripts/check-panic-ratchet.py --update   # rewrite the baseline
    scripts/check-panic-ratchet.py --list     # print every counted site
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(ROOT, ".ci", "panic-baseline.tsv")

SCOPED = []
SCOPED_DIRS = [
    "crates/sofuu-core/src/rt",
    "crates/sofuu-core/src/domains/memory",
    "crates/sofuu-core/src/domains/infer",
    "crates/sofuu-ffi/src",
    # UI/GPU/EMU reliability contract (PLAN-MASTER-UI-GPU-EMU-RELIABILITY-AND-AI-CONTRACT):
    # sofuu-gpu and sofuu-emu are at 0 sites; sofuu-ui keeps only its 2 baked-constant
    # invariants (icons.rs BUILTIN, text.rs DEFAULT_FONT_SFDF).
    "crates/sofuu-gpu/src",
    "crates/sofuu-emu/src",
    "sofuu-ui/src",
]

TEST_MARK = re.compile(r"\s*#\[cfg\((all\()?test\b")
TEST_MOD = re.compile(r"\s*mod tests\b")
SITE = re.compile(r"\bunwrap\(\)|\bexpect\(")
COMMENT = re.compile(r"\s*//")


def scoped_files() -> list[str]:
    paths: list[str] = []
    for rel in SCOPED:
        if os.path.exists(os.path.join(ROOT, rel)):
            paths.append(rel)
    for rel_dir in SCOPED_DIRS:
        for dirpath, _dirnames, filenames in os.walk(os.path.join(ROOT, rel_dir)):
            for name in sorted(filenames):
                if name.endswith(".rs"):
                    paths.append(
                        os.path.relpath(os.path.join(dirpath, name), ROOT).replace("\\", "/")
                    )
    return sorted(set(paths))


def count_file(rel: str) -> tuple[int, list[tuple[int, str]]]:
    # Test-only modules extracted beside their subject (rt/ai_tests.rs, loaded
    # through #[cfg(test)] #[path = "ai_tests.rs"] mod tests) are test modules
    # even though the #[cfg(test)] attribute lives on the including file.
    if rel.endswith("_tests.rs"):
        return 0, []
    path = os.path.join(ROOT, rel)
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    cut = len(lines)
    for i, line in enumerate(lines):
        if TEST_MARK.match(line) or TEST_MOD.match(line):
            cut = i
            break
    hits: list[tuple[int, str]] = []
    for i, line in enumerate(lines[:cut]):
        if COMMENT.match(line):
            continue
        if SITE.search(line):
            hits.append((i + 1, line.strip()))
    return len(hits), hits


def read_baseline() -> dict[str, int]:
    if not os.path.exists(BASELINE):
        return {}
    out: dict[str, int] = {}
    with open(BASELINE, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            out[parts[0]] = int(parts[1])
    return out


def main(argv: list[str]) -> int:
    update = "--update" in argv
    listing = "--list" in argv
    if any(a not in ("--update", "--list") for a in argv):
        print("usage: check-panic-ratchet.py [--update] [--list]", file=sys.stderr)
        return 2

    counts = {rel: count_file(rel)[0] for rel in scoped_files()}
    total = sum(counts.values())

    if listing:
        for rel in sorted(counts):
            n, hits = count_file(rel)
            for line_no, text in hits:
                print(f"{rel}:{line_no}: {text}")
        print(f"panic-ratchet: {total} site(s) in scope")
        return 0

    if update:
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        decreased = False
        old = read_baseline()
        with open(BASELINE, "w", encoding="utf-8") as fh:
            fh.write("# AGP-007 panic-site baseline: `unwrap()`/`expect(` outside test modules.\n")
            fh.write("# The gate fails when a count rises. Tighten with --update after a fall.\n")
            for rel in sorted(counts):
                fh.write(f"{rel}\t{counts[rel]}\n")
                if counts[rel] > old.get(rel, 0):
                    decreased = False
                if counts[rel] < old.get(rel, 0):
                    decreased = True
        print(f"panic-ratchet: baseline updated — {total} site(s) in scope")
        if not decreased and old:
            print("panic-ratchet: WARNING no file went down; the baseline was rewritten anyway")
        return 0

    base = read_baseline()
    if not base:
        print(f"panic-ratchet: missing baseline {os.path.relpath(BASELINE, ROOT)}", file=sys.stderr)
        return 2

    failures: list[str] = []
    for rel in sorted(counts):
        allowed = base.get(rel, 0)
        if counts[rel] > allowed:
            failures.append(f"{rel}: {counts[rel]} site(s), baseline {allowed}")
    grew_by_total = total - sum(base.values())
    if failures:
        print("panic-ratchet: FAILED — new unwrap()/expect() in scoped paths", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
        print("  Convert the site to a typed error, or justify it and re-baseline.", file=sys.stderr)
        return 1

    print(f"panic-ratchet: OK — {total} site(s) in scope, no file above its baseline"
          + (f" ({grew_by_total:+d} total)" if grew_by_total else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
