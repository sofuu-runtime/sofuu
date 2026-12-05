#!/usr/bin/env python3
"""AGP-055: compressed driver-snapshot size report.

The release binary embeds `src/js/*.bc.gz`; their gzip size is the unit that
matters for the binary budget. This prints HEAD vs the working tree so a phase
cannot claim a size win (or hide a loss) without a number.

    scripts/bench/js_size_report.py
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def head_size(rel: str) -> int | None:
    p = subprocess.run(["git", "cat-file", "-s", f"HEAD:{rel}"], cwd=ROOT,
                       capture_output=True, text=True)
    return int(p.stdout) if p.returncode == 0 else None


def main() -> int:
    out = subprocess.run(["git", "ls-files", "src/js"], cwd=ROOT,
                         capture_output=True, text=True)
    files = [line for line in out.stdout.splitlines() if line.endswith(".bc.gz")]
    rows = []
    for rel in files:
        old = head_size(rel)
        new = os.path.getsize(os.path.join(ROOT, rel))
        rows.append((new - (old or 0), old, new, rel))
    rows.sort(reverse=True)
    width = max(len(r[3]) for r in rows) if rows else 0
    print(f"{'delta':>8} {'HEAD':>9} {'now':>9}  file")
    for delta, old, new, rel in rows:
        old_s = "—" if old is None else str(old)
        print(f"{delta:>+8} {old_s:>9} {new:>9}  {rel:<{width}}")
    total = sum(r[0] for r in rows)
    print(f"{total:>+8} {'':>9} {sum(r[2] for r in rows):>9}  TOTAL")
    print("budget: 25% of the 73,798-byte D12-free headroom = 18,449 bytes/phase;"
          " see docs/AGENT-PLATFORM-SIZE-BUDGET.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
