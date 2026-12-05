#!/usr/bin/env python3
"""check-js-test-registry.py - every first-party agent/reactivity test must be
registered in tests/run_js_tests.sh, or explicitly waived.

Why this exists: `tests/` is local-only (gitignored) and the JS runner is a
static registry. A new test file that nobody registers simply never runs, so a
regression it would have caught stays invisible while `make test` stays green.
AGP-001 found 17 such files; this gate makes the 18th impossible.

A waiver is a deliberate, written decision (AGP-001 keeps them out of the repo
unless the case cannot run honestly). Waived files must still name a reason.

Usage:
  python3 scripts/check-js-test-registry.py            # check this tree
  python3 scripts/check-js-test-registry.py --verbose  # print every match

Exit codes: 0 clean, 1 unregistered test(s), 2 no tests/ directory (a clean
checkout has no local corpus; that is BLOCKED, not a pass).
"""

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
RUNNER = os.path.join(TESTS, "run_js_tests.sh")
WAIVERS = os.path.join(TESTS, "REGISTRY-WAIVERS.md")

# The agent / reactivity corpus this gate owns. `test_agent_*` and
# `agent_*` are covered by the globs; the reactive files are named
# explicitly because they do not carry the agent prefix.
GLOBS = ("agent_*.js", "test_agent_*.js")
EXPLICIT = (
    "triggers_test.js",
    "state_test.js",
    "evaluators_test.js",
    "reactive_runtime_e2e.js",
    "watch_trigger_e2e.js",
)

REGISTRY_RE = re.compile(r'^\s*"([^"|]+)\|', re.MULTILINE)


def registered_files(runner_text: str) -> set[str]:
    return {m.group(1).strip() for m in REGISTRY_RE.finditer(runner_text)}


def waived_files(waiver_text: str) -> dict[str, str]:
    """A waiver line is `file.js - reason` (or `file.js: reason`)."""
    out: dict[str, str] = {}
    for line in waiver_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # A markdown list bullet is fine; it is not a delimiter here.
        if line.startswith("- "):
            line = line[2:].strip()
        m = re.match(r'^`?([\w./-]+\.(?:js|sh))`?\s*(?:-|:)\s*(.+)$', line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def owned_tests() -> list[str]:
    names: set[str] = set()
    for entry in sorted(os.listdir(TESTS)):
        if not entry.endswith(".js"):
            continue
        if any(re.fullmatch(g.replace(".", r"\.").replace("*", ".*"), entry) for g in GLOBS):
            names.add(entry)
    for entry in EXPLICIT:
        if os.path.isfile(os.path.join(TESTS, entry)):
            names.add(entry)
    return sorted(names)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(TESTS):
        print("BLOCKED: no tests/ directory - the local corpus is not in this checkout")
        return 2
    if not os.path.isfile(RUNNER):
        print("BLOCKED: tests/run_js_tests.sh is missing - cannot verify the registry")
        return 2

    with open(RUNNER, encoding="utf-8") as fh:
        registered = registered_files(fh.read())

    waivers: dict[str, str] = {}
    if os.path.isfile(WAIVERS):
        with open(WAIVERS, encoding="utf-8") as fh:
            waivers = waived_files(fh.read())

    owned = owned_tests()
    unregistered = [n for n in owned if n not in registered and n not in waivers]
    stale = [n for n in waivers if n not in owned]
    waived_present = [n for n in owned if n in waivers and n not in registered]

    if args.verbose:
        print(f"owned={len(owned)} registered={len(owned) - len(unregistered) - len(waived_present)} "
              f"waived={len(waived_present)}")

    if unregistered:
        print("UNREGISTERED agent/reactivity tests (add a line to tests/run_js_tests.sh"
              " or a reason to tests/REGISTRY-WAIVERS.md):")
        for name in unregistered:
            print(f"  - {name}")
    if stale:
        print("STALE waiver(s) - the file no longer exists; drop the line:")
        for name in stale:
            print(f"  - {name}")

    if unregistered or stale:
        return 1

    # A waiver must carry a reason: a bare filename is not a decision.
    for name, reason in waivers.items():
        if len(reason) < 12:
            print(f"WAIVER too short to be a reason: {name} -> {reason!r}")
            return 1

    print(f"registry OK: {len(owned)} agent/reactivity tests, "
          f"{len(waivers)} waived with a reason")
    return 0


if __name__ == "__main__":
    sys.exit(main())
