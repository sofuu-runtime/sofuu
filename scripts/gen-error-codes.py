#!/usr/bin/env python3
"""gen-error-codes.py - one catalogue for the codes this runtime can emit.

Why: error codes were scattered across JS and Rust with no single place that
says what a code MEANS and what to do about it. An operator reading
`E_SCHEMA_REGEX` had to grep the tree to learn it came from a bounded-pattern
guard. AGP-021 turns the tree into the catalogue instead of a hand-written list
that drifts.

Source of truth: every `makeError('E_...', '<message>')` and every
`code = 'E_...'` assignment in the JS drivers, plus the recovery hints in
src/js/agent.js (OBS_RECOVERY_HINTS).

Usage:
  python3 scripts/gen-error-codes.py           # write docs/ERROR_CODES.md
  python3 scripts/gen-error-codes.py --check   # fail if the doc is stale
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "ERROR_CODES.md"
# The runtime ships the same table so `sofuu doctor --errors` can answer from
# the BINARY, not from a docs directory a release archive may not carry.
JSON_OUT = ROOT / "src" / "error_codes.json"
# M2.7: one structured registry drives BOTH the generated diag_contract
# classifed table (include!'d by diag_contract.rs) and the human/JSON
# catalogue. JS/Kaze emitted codes are discovered as before and merged in.
REGISTRY = ROOT / "scripts" / "error_registry.json"
CLASSIFIED_RS = ROOT / "crates" / "sofuu-core" / "src" / "rt" / "diag_classified.rs"
SOURCES = [
    ROOT / "src" / "js" / "agent.js",
    ROOT / "src" / "js" / "tools.js",
    ROOT / "src" / "js" / "serve.js",
    ROOT / "src" / "js" / "triggers.js",
    ROOT / "src" / "js" / "state.js",
]
# The self-hosted Kaze compiler raises its own E_ codes next to the emitted C.
# The audit found 435 occurrences and no catalogue, so the same generated table
# now covers them; --check fails when a new code is not regenerated.
KAZE_SOURCES = sorted((ROOT / "kaze" / "compiler").glob("*.kaze"))
KAZE_CODE = re.compile(r"\bE_[A-Z][A-Z0-9_]*\b")

MK = re.compile(r"makeError\(\s*['\"](E_[A-Z0-9_]+)['\"]\s*,\s*(['\"])(.*?)\2", re.S)
ASSIGN = re.compile(r"\bcode\s*=\s*['\"](E_[A-Z0-9_]+)['\"]")
HINT = re.compile(r"(E_[A-Z0-9_]+)\s*:\s*'([^']*)'")
THROW = re.compile(r"['\"](E_[A-Z0-9_]+):\s")


def collect() -> dict[str, dict[str, object]]:
    codes: dict[str, dict[str, object]] = {}
    for path in SOURCES:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(ROOT).as_posix()
        for m in MK.finditer(text):
            code, msg = m.group(1), m.group(3).strip()
            entry = codes.setdefault(code, {"files": [], "messages": set(), "hints": []})
            entry["files"].append(rel)
            if msg and len(msg) < 300:
                entry["messages"].add(msg)
        for m in ASSIGN.finditer(text):
            entry = codes.setdefault(m.group(1), {"files": [], "messages": set(), "hints": []})
            entry["files"].append(rel)
        for m in THROW.finditer(text):
            entry = codes.setdefault(m.group(1), {"files": [], "messages": set(), "hints": []})
            entry["files"].append(rel)
        for m in HINT.finditer(text):
            entry = codes.setdefault(m.group(1), {"files": [], "messages": set(), "hints": []})
            entry["hints"].append(m.group(2).strip())
    for path in KAZE_SOURCES:
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(ROOT).as_posix()
        for line in text.splitlines():
            for m in KAZE_CODE.finditer(line):
                code = m.group(0)
                if code == "E_KAZE_":
                    continue
                entry = codes.setdefault(code, {"files": [], "messages": set(), "hints": []})
                entry["files"].append(rel)
                snippet = line.strip()
                if len(snippet) > 200:
                    snippet = snippet[:197] + "..."
                entry["messages"].add(snippet)
    for entry in codes.values():
        entry["files"] = sorted(set(entry["files"]))
    reg = load_registry()
    for c in reg.get("classified", []):
        code = c["code"]
        entry = codes.setdefault(code, {"files": [], "messages": set(), "hints": []})
        entry["files"].append("crates/sofuu-core/src/rt/diag_contract.rs")
        entry.setdefault("classified", c)
        if not entry["hints"] and c.get("hint"):
            entry["hints"].append(c["hint"])
    for entry in codes.values():
        entry["files"] = sorted(set(entry["files"]))
    return codes


def load_registry() -> dict:
    if not REGISTRY.is_file():
        return {"schema": 1, "subsystems": [], "classified": []}
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


OUTCOMES = {
    "ok": 0,
    "denied": 1,
    "invalid": 2,
    "transient": 3,
    "outcome_unknown": 4,
    "cancelled": 5,
    "fatal": 6,
}

RECOVERIES = {
    "no_fallback": 0,
    "retry": 1,
    "degrade": 2,
    "fallback_route": 3,
    "escalate": 4,
    "halt_and_persist": 5,
    "fail_closed": 6,
}


def validate_registry(reg: dict) -> list[str]:
    errs: list[str] = []
    if reg.get("schema") != 2:
        errs.append(f"error_registry.json: expected schema=2, got {reg.get('schema')!r}")
    seen: set[str] = set()
    for c in reg.get("classified", []):
        code = c.get("code", "")
        if not code or code in seen:
            errs.append(f"error_registry.json: empty or duplicate code {code!r}")
        seen.add(code)
        if c.get("outcome") not in OUTCOMES:
            errs.append(f"{code}: invalid or missing outcome {c.get('outcome')!r}")
        if not isinstance(c.get("default_retryable"), bool):
            errs.append(f"{code}: default_retryable must be bool")
        if c.get("default_recovery") not in RECOVERIES:
            errs.append(f"{code}: invalid or missing default_recovery {c.get('default_recovery')!r}")
        hs = c.get("http_status")
        if hs is not None and (not isinstance(hs, int) or isinstance(hs, bool) or not (400 <= hs <= 654)):
            errs.append(f"{code}: invalid http_status {hs!r} (expected 400..=654 or omitted)")
    return errs


def render_classified_rs(reg: dict) -> str:
    lines = [
        "// Generated by scripts/gen-error-codes.py from scripts/error_registry.json (schema v2).",
        "// Do not edit by hand; run `python3 scripts/gen-error-codes.py`.",
        "// meta bit layout: outcome(0..3) | recovery(3..6) | retryable(6)",
        "// http_off: 0 = derive from outcome default; else http_status = 399 + http_off",
        "static CLASSIFIED: &[CodeEntry] = &[",
    ]
    for c in reg.get("classified", []):
        reason = json.dumps(c["reason"])
        hint = json.dumps(c["hint"])
        outcome = OUTCOMES[c["outcome"]]
        recovery = RECOVERIES[c["default_recovery"]]
        retryable = 1 if c["default_retryable"] else 0
        meta = outcome | (recovery << 3) | (retryable << 6)
        hs = c.get("http_status")
        http_off = (hs - 399) if hs is not None else 0
        lines.append(
            "    CodeEntry { code: %s, subsystem: %d, meta: 0x%02x, http_off: %d, severity: Severity::%s, reason: %s, hint: %s },"
            % (json.dumps(c["code"]), int(c["subsystem"]), meta, http_off, c["severity"], reason, hint)
        )
    lines.append("];")
    return "\n".join(lines) + "\n"


def render(codes: dict[str, dict[str, object]]) -> str:
    lines = [
        "# Error codes",
        "",
        "<!-- Generated by scripts/gen-error-codes.py. Do not edit by hand. -->",
        "",
        "Every code below is emitted by the JS driver layer or the Kaze compiler. `make contract-docs-check`",
        "and `scripts/gen-error-codes.py --check` fail when this file is stale.",
        "",
        "| code | emitted by | first message | recovery hint |",
        "|---|---|---|---|",
    ]
    for code in sorted(codes):
        e = codes[code]
        files = ", ".join(f"`{f}`" for f in e["files"][:3])  # type: ignore[index]
        msgs = sorted(e["messages"])  # type: ignore[arg-type]
        msg = (msgs[0] if msgs else "—").replace("|", "\\|")
        if len(msg) > 120:
            msg = msg[:117] + "…"
        hint = (e["hints"][0] if e["hints"] else "—").replace("|", "\\|")  # type: ignore[index]
        lines.append(f"| `{code}` | {files} | {msg} | {hint} |")
    lines += [
        "",
        f"Total: {len(codes)} codes.",
        "",
        "## Conventions",
        "",
        "- `E_` codes are stable identifiers: a driver branches on them, never on text.",
        "- A code is added only with the path that raises it; an unregistered code is a",
        "  review failure (see RULES.md §1.4).",
        "- `E_POLICY_*` means the decision came from R7 policy, not from a tool fault.",
        "",
    ]
    return "\n".join(lines)


def render_json(codes: dict[str, dict[str, object]]) -> str:
    rows = []
    reg_subsystems = load_registry().get("subsystems", [])
    for code in sorted(codes):
        e = codes[code]
        msgs = sorted(e["messages"])  # type: ignore[arg-type]
        # Rust-only classified codes live in diag_classified.rs; keeping them
        # out of the embedded --errors JSON saves ~3 KB of gzipped payload.
        if e["files"] == ["crates/sofuu-core/src/rt/diag_contract.rs"] and not msgs:
            continue
        rows.append({
            "code": code,
            "files": e["files"],
            "message": msgs[0] if msgs else "",
            "hint": (e["hints"][0] if e["hints"] else ""),  # type: ignore[index]
        })
    doc = {"schema": 1, "generated_by": "scripts/gen-error-codes.py", "codes": rows}
    return json.dumps(doc, separators=(",", ":")) + "\n"


def main() -> int:
    codes = collect()
    text = render(codes)
    payload = render_json(codes)
    reg = load_registry()
    reg_errors = validate_registry(reg)
    if reg_errors:
        print("ERROR REGISTRY INVALID:")
        for e in reg_errors:
            print("  -", e)
        return 1
    classified_rs = render_classified_rs(reg)
    if "--check" in sys.argv[1:]:
        stale = []
        if KAZE_SOURCES:
            checks = ((OUT, text), (JSON_OUT, payload), (CLASSIFIED_RS, classified_rs))
        else:
            # kaze/ and /docs/ are gitignored on clean CI clones.
            # Always enforce diag_classified.rs byte-for-byte, and verify every
            # non-kaze entry in src/error_codes.json still matches the repo.
            checks = ((CLASSIFIED_RS, classified_rs),)
            if not JSON_OUT.is_file():
                stale.append(f"{JSON_OUT.relative_to(ROOT)}: missing")
            else:
                want_rows = {
                    code: sorted(f for f in e["files"] if not f.startswith("kaze/"))  # type: ignore[union-attr]
                    for code, e in codes.items()
                }
                got_doc = json.loads(JSON_OUT.read_text(encoding="utf-8"))
                got_by_code = {r["code"]: r for r in got_doc["codes"]}
                # Entries whose only source files are non-kaze (or empty) must match
                # their collected sources; mixed kaze+diag_contract entries keep their
                # kaze-sourced message when kaze/ is absent, so check their non-kaze files.
                for code, r in got_by_code.items():
                    non_kaze = sorted(f for f in r["files"] if not f.startswith("kaze/"))
                    if non_kaze and want_rows.get(code) != non_kaze:
                        stale.append(f"{JSON_OUT.relative_to(ROOT)}: stale ({code})")
                        break
                for code, want_files in want_rows.items():
                    if not want_files or want_files == ["crates/sofuu-core/src/rt/diag_contract.rs"]:
                        continue
                    got = got_by_code.get(code)
                    if got is None or sorted(f for f in got["files"] if not f.startswith("kaze/")) != want_files:
                        stale.append(f"{JSON_OUT.relative_to(ROOT)}: stale ({code})")
                        break
        for path, want in checks:
            if not path.is_file():
                stale.append(f"{path.relative_to(ROOT)}: missing")
            elif path.read_text(encoding="utf-8") != want:
                stale.append(f"{path.relative_to(ROOT)}: stale")
        if stale:
            print("ERROR CATALOGUE DRIFT:")
            for d in stale:
                print("  -", d)
            print("  fix: python3 scripts/gen-error-codes.py")
            return 1
        if KAZE_SOURCES:
            print(f"error catalogue: fresh ({len(codes)} codes)")
        else:
            print(f"error catalogue: fresh ({len(codes)} non-kaze codes; kaze/ absent)")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(payload, encoding="utf-8")
    CLASSIFIED_RS.parent.mkdir(parents=True, exist_ok=True)
    CLASSIFIED_RS.write_text(classified_rs, encoding="utf-8")
    print(f"wrote docs/ERROR_CODES.md, src/error_codes.json and diag_classified.rs ({len(codes)} codes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
