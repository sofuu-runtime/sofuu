#!/usr/bin/env python3
"""scripts/gate_ui_contract.py — cross-profile headless sofuu-emu verification matrix.

EMU-REL-4 of PLAN-MASTER-UI-GPU-EMU-RELIABILITY-AND-AI-CONTRACT.md: one fast
headless matrix wired into scripts/sofuu_gate.py (`t2-ui-contract`).

For each of the five OS profiles (`macos`, `ios`, `android`, `windows`, `linux`)
it renders one deterministic contract fixture through `sofuu-emu render
--strict` across:
  * narrow and desktop device presets (narrow/desktop resize behaviour),
  * 1x and 2x scale caps (actual DPR reported),
  * software IME closed and open.

Every case asserts:
  * the render exits 0 and produces a Capture JSON,
  * `hits_current == true` (no stale hit-test rects after layout),
  * `audit.summary.errors == 0` and no error diagnostics,
  * no `E_UI_LAYOUT_NON_FINITE`, `E_UI_NAN_OR_INF_RECT`, `E_UI_OVERFLOW`,
    `E_UI_SAFE_AREA`, `E_UI_KEYBOARD_OCCLUDED`, `E_UI_OVERLAP_SIBLINGS`,
    `E_UI_DUPLICATE_ID`, `E_UI_INVALID_NESTING`, `E_UI_OFFSCREEN_NODE`,
    `E_UI_ZERO_AREA` or `W_UI_GLYPH_MISSING`,
  * deterministic bytes: the same case rendered twice is byte-identical,
  * optional golden diff against `scripts/ui-contract-goldens/<case>.png`:
    exact MAE / max-LSB reported; baselines are never rewritten unless
    `--update-goldens` is passed explicitly.

Zero-window / zero-focus: only `sofuu-emu render` (headless offscreen) is used;
no window or OS focus is ever created.

Usage:
  python3 scripts/gate_ui_contract.py [--binary ./sofuu] [--emu ./sofuu-emu]
                                       [--out report.json] [--json]
                                       [--profiles ios,android,macos,windows,linux]
                                       [--update-goldens]
Exit: 0 all cases pass, 1 any failure.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLDEN_DIR = ROOT / "scripts" / "ui-contract-goldens"
ALL_PROFILES = ["macos", "ios", "android", "windows", "linux"]
DEFAULT_DEVICES = {
    "ios": ("iphone-se", "ipad-air-11"),
    "android": ("budget-small", "android-tablet"),
    "macos": ("narrow-split-pane", "macbook-air-13"),
    "windows": ("snap-half-screen", "uhd-4k-200"),
    "linux": ("tiling-half", "wayland-125"),
}
FORBIDDEN_CODES = [
    "E_UI_LAYOUT_NON_FINITE",
    "E_UI_NAN_OR_INF_RECT",
    "E_UI_OVERFLOW",
    "E_UI_SAFE_AREA",
    "E_UI_KEYBOARD_OCCLUDED",
    "E_UI_OVERLAP_SIBLINGS",
    "E_UI_DUPLICATE_ID",
    "E_UI_INVALID_NESTING",
    "E_UI_OFFSCREEN_NODE",
    "E_UI_ZERO_AREA",
    "W_UI_GLYPH_MISSING",
]


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fixture_scene() -> dict:
    """One deterministic, ASCII-only contract scene that fits every profile."""
    return {
        "title": "Sofuu UI Contract",
        "theme": "light",
        "root": {
            "id": "contract_root",
            "width": {"fill": 1.0},
            "height": {"fill": 1.0},
            "padding": {"top": 12.0, "right": 12.0, "bottom": 12.0, "left": 12.0},
            "kind": {
                "type": "container",
                "axis": "column",
                "align": "stretch",
                "gap": 8.0,
                "fold_width": None,
                "scrollable": True,
                "interactive": False,
                "style": None,
                "children": [
                    {
                        "id": "contract_title",
                        "kind": {
                            "type": "text",
                            "content": "Sofuu UI Contract",
                            "size": 20.0,
                            "color": None,
                            "mono": False,
                            "wrap": False,
                            "weight": 600,
                        },
                    },
                    {
                        "id": "contract_body",
                        "kind": {
                            "type": "text",
                            "content": "Headless layout, audit and IME verification.",
                            "size": 13.0,
                            "color": None,
                            "mono": False,
                            "wrap": True,
                            "weight": 400,
                        },
                    },
                    {
                        "id": "contract_input",
                        "width": {"fill": 1.0},
                        "height": {"px": 48.0},
                        "kind": {
                            "type": "input",
                            "value": "",
                            "placeholder": "Email address",
                            "tone": "neutral",
                            "keyboard": "email",
                            "prefix_icon": None,
                            "clearable": False,
                            "error": None,
                        },
                    },
                    {
                        "id": "contract_submit",
                        "width": {"fill": 1.0},
                        "height": {"px": 48.0},
                        "kind": {
                            "type": "button",
                            "label": "Continue",
                            "tone": "neutral",
                            "disabled": False,
                        },
                    },
                    {
                        "id": "contract_progress",
                        "width": {"fill": 1.0},
                        "height": {"px": 8.0},
                        "kind": {
                            "type": "progress",
                            "value": 0.5,
                            "variant": "linear",
                            "tone": "neutral",
                            "label": None,
                            "indeterminate": False,
                        },
                    },
                    {
                        "id": "contract_caption",
                        "kind": {
                            "type": "text",
                            "content": "All checks pass",
                            "size": 12.0,
                            "color": None,
                            "mono": False,
                            "wrap": False,
                            "weight": 400,
                        },
                    },
                ],
            },
        },
    }


def resolve_emu(binary: str | None, emu: str | None) -> str | None:
    if emu:
        return emu if os.path.exists(emu) else None
    env = os.environ.get("SOFUU_EMU_BIN")
    if env and os.path.exists(env):
        return env
    if binary:
        cand = pathlib.Path(binary).resolve().parent / "sofuu-emu"
        if cand.exists():
            return str(cand)
    for cand in (ROOT / "sofuu-emu", ROOT / "target" / "debug" / "sofuu-emu",
                 ROOT / "target" / "release" / "sofuu-emu"):
        if cand.exists():
            return str(cand)
    return None


def png_stats(path_a: pathlib.Path, path_b: pathlib.Path) -> dict:
    """Exact MAE and max-LSB between two RGBA8 PNGs (via scripts/ui_goldens.py)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import ui_goldens as ug  # local repo helper

    a = ug.read_png(path_a)
    b = ug.read_png(path_b)
    aw, ah, ac, ap = a
    bw, bh, bc, bp = b
    if (aw, ah) != (bw, bh):
        return {"error": "size mismatch %dx%d vs %dx%d" % (aw, ah, bw, bh)}
    total = 0
    max_lsb = 0
    changed = 0
    for y in range(ah):
        for x in range(aw):
            i = (y * aw + x) * ac
            j = (y * bw + x) * bc
            d = max(
                abs(ap[i] - bp[j]),
                abs(ap[i + 1] - bp[j + 1]),
                abs(ap[i + 2] - bp[j + 2]),
            )
            total += abs(ap[i] - bp[j]) + abs(ap[i + 1] - bp[j + 1]) + abs(ap[i + 2] - bp[j + 2])
            max_lsb = max(max_lsb, d)
            if d > 1:
                changed += 1
    return {
        "mae": round(total / (max(1, aw * ah) * 3.0), 6),
        "max_lsb": max_lsb,
        "changed_over_1": changed,
    }


def collect_codes(capture: dict) -> tuple[list[str], list[str]]:
    """Return (error_codes, warning_codes) across diagnostics + audit issues."""
    errors: list[str] = []
    warnings: list[str] = []
    for d in capture.get("diagnostics") or []:
        code = str(d.get("code") or "")
        if str(d.get("severity") or "") == "error":
            errors.append(code)
        else:
            warnings.append(code)
    audit = capture.get("audit") or {}
    for issue in audit.get("issues") or []:
        code = str(issue.get("code") or issue.get("kind") or "")
        if str(issue.get("severity") or "") == "error":
            errors.append(code)
        else:
            warnings.append(code)
    return errors, warnings


def run_case(
    emu_bin: str,
    profile: str,
    device: str,
    scale_limit: float,
    keyboard_open: bool,
    tmp: pathlib.Path,
    golden_update: bool,
) -> dict:
    case_id = "%s-%s-%sx-%s" % (
        profile,
        device,
        "1" if scale_limit <= 1.0 else "2",
        "ime" if keyboard_open else "closed",
    )
    case_dir = tmp / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    png_a = case_dir / "frame_a.png"
    png_b = case_dir / "frame_b.png"
    annotated = case_dir / "frame.annotated.png"
    job = {
        "config": {
            "platform": profile,
            "device": device,
            "keyboard_open": keyboard_open,
        },
        "app": fixture_scene(),
        "mode": "clean",
        "out": str(png_a),
        "scale_limit": scale_limit,
    }
    started = time.time()
    out = {"id": case_id, "profile": profile, "device": device,
           "scale_limit": scale_limit, "keyboard_open": keyboard_open,
           "status": "FAIL", "reason": "", "failures": []}

    def run_render(out_path: pathlib.Path) -> tuple[int, dict | None, str]:
        j = dict(job)
        j["out"] = str(out_path)
        proc = subprocess.run(
            [emu_bin, "render", "--job", "-", "--strict"],
            input=json.dumps(j),
            capture_output=True,
            text=True,
            timeout=120,
        )
        parsed = None
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    parsed = json.loads(line)
                    break
                except ValueError:
                    continue
        return proc.returncode, parsed, proc.stderr[-2000:]

    try:
        rc, cap, stderr = run_render(png_a)
        if cap is None:
            out["failures"].append("render produced no JSON (rc=%d): %s" % (rc, stderr.strip()[-400:]))
            out["reason"] = "; ".join(out["failures"])
            return out
        out["renderer"] = cap.get("renderer")
        out["requested_backend"] = cap.get("requested_backend")
        out["actual_backend"] = cap.get("actual_backend")
        out["degraded"] = cap.get("degraded")
        out["degrade_reason"] = cap.get("degrade_reason")
        out["dpr"] = cap.get("dpr")
        out["viewport"] = cap.get("viewport")
        out["hits_current"] = cap.get("hits_current")
        out["frame_id"] = cap.get("frame_id")
        audit = cap.get("audit") or {}
        out["audit_errors"] = (audit.get("summary") or {}).get("errors", 0)
        out["audit_warnings"] = (audit.get("summary") or {}).get("warnings", 0)
        errors, warnings = collect_codes(cap)
        out["error_codes"] = sorted(set(errors))
        out["warning_codes"] = sorted(set(warnings))

        if rc != 0:
            out["failures"].append("render exited %d (strict failures)" % rc)
        if cap.get("hits_current") is not True:
            out["failures"].append("stale hit-test rects: hits_current=%r" % (cap.get("hits_current"),))
        if out["audit_errors"]:
            out["failures"].append("audit errors: %d" % out["audit_errors"])
        if out["audit_warnings"]:
            out["failures"].append("audit warnings: %d" % out["audit_warnings"])
        for code in errors:
            if code in FORBIDDEN_CODES or code.startswith("E_UI_") or code.startswith("E_GPU_") or code.startswith("E_EMU_"):
                out["failures"].append("error diagnostic: %s" % code)
        for code in warnings:
            if code in FORBIDDEN_CODES:
                out["failures"].append("forbidden warning: %s" % code)
        if cap.get("degraded") and "W_EMU_SOFTWARE_FALLBACK" not in warnings:
            out["failures"].append("degraded without W_EMU_SOFTWARE_FALLBACK")
        if not png_a.exists():
            out["failures"].append("missing PNG %s" % png_a)

        # Determinism: a second render of the same job must be byte-identical.
        rc_b, cap_b, stderr_b = run_render(png_b)
        if rc_b != 0 or cap_b is None:
            out["failures"].append("second render failed (rc=%d): %s" % (rc_b, stderr_b.strip()[-200:]))
        elif png_a.exists() and png_b.exists():
            a_bytes = png_a.read_bytes()
            b_bytes = png_b.read_bytes()
            out["deterministic"] = a_bytes == b_bytes
            if a_bytes != b_bytes:
                stats = png_stats(png_a, png_b)
                out["determinism_diff"] = stats
                out["failures"].append("non-deterministic render: %s" % json.dumps(stats))

        # Optional golden diff (exact MAE / max LSB); baselines are never
        # rewritten implicitly.
        golden = GOLDEN_DIR / ("%s.png" % case_id)
        if golden.exists():
            stats = png_stats(golden, png_a)
            out["golden"] = stats
            if stats.get("error"):
                out["failures"].append("golden size mismatch: %s" % stats["error"])
            elif stats.get("max_lsb", 0) > 1 or stats.get("mae", 0.0) > 1.0:
                out["failures"].append("golden diff: %s" % json.dumps(stats))
        elif golden_update:
            GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(png_a, golden)
            out["golden_written"] = str(golden)

        if not out["failures"]:
            out["status"] = "PASS"
    except Exception as exc:  # noqa: BLE001 — harness crash is a gate failure
        out["failures"].append("harness error: %s" % exc)
    finally:
        out["duration_ms"] = int((time.time() - started) * 1000)
    out["reason"] = "; ".join(out["failures"])
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="", help="sofuu binary (used to locate sofuu-emu)")
    ap.add_argument("--emu", default="", help="explicit sofuu-emu binary path")
    ap.add_argument("--profiles", default=",".join(ALL_PROFILES))
    ap.add_argument("--json", action="store_true", help="print the full JSON report")
    ap.add_argument("--out", default="", help="write the JSON report here")
    ap.add_argument("--update-goldens", action="store_true",
                    help="write missing golden baselines (explicit opt-in only)")
    ap.add_argument("--strict", action="store_true",
                    help="treat disabled/blocked matrix entries as exit 2")
    ap.add_argument("--keep", action="store_true", help="keep the scratch dir")
    args = ap.parse_args(argv)

    emu = resolve_emu(args.binary or None, args.emu or None)
    started_at = utc_now()
    if not emu:
        report = {
            "schema": "sofuu-gate-ui-contract-v1",
            "started_at": started_at,
            "finished_at": utc_now(),
            "emu": None,
            "checks": [],
            "totals": {"pass": 0, "fail": 0, "blocked": 1, "total": 1},
            "verdict": "BLOCKED",
            "reason": "emu_binary_missing",
        }
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        if args.json:
            print(json.dumps(report, indent=2))
        print("  • BLOCK   t2-ui-contract  emu_binary_missing (build sofuu-emu)")
        return 2 if args.strict else 1

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="sofuu-ui-contract-"))
    checks: list[dict] = []
    try:
        for profile in profiles:
            narrow, wide = DEFAULT_DEVICES.get(profile, ("", ""))
            if not narrow or not wide:
                checks.append({"id": "%s-unknown" % profile, "profile": profile,
                               "status": "BLOCKED", "reason": "no device presets",
                               "failures": ["no device presets"]})
                continue
            cases = [
                (narrow, 1.0, False),
                (narrow, 2.0, False),
                (wide, 2.0, False),
                (narrow, 1.0, True),
            ]
            for device, scale_limit, kb in cases:
                chk = run_case(emu, profile, device, scale_limit, kb, tmp, args.update_goldens)
                checks.append(chk)
                print("  %s  %-52s %6.1fs  %s" % (
                    "✓ PASS" if chk["status"] == "PASS" else "✗ FAIL",
                    chk["id"], chk.get("duration_ms", 0) / 1000.0,
                    chk.get("reason", "")[:160]))
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print("scratch kept: %s" % tmp)

    totals = {
        "pass": sum(1 for c in checks if c["status"] == "PASS"),
        "fail": sum(1 for c in checks if c["status"] == "FAIL"),
        "blocked": sum(1 for c in checks if c["status"] == "BLOCKED"),
        "total": len(checks),
    }
    verdict = "FAIL" if totals["fail"] else ("BLOCKED" if totals["blocked"] else "PASS")
    report = {
        "schema": "sofuu-gate-ui-contract-v1",
        "started_at": started_at,
        "finished_at": utc_now(),
        "emu": emu,
        "profiles": profiles,
        "checks": checks,
        "totals": totals,
        "verdict": verdict,
    }
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    if args.json:
        print(json.dumps(report, indent=2))
    print("  totals: %d PASS · %d FAIL · %d BLOCKED" % (
        totals["pass"], totals["fail"], totals["blocked"]))
    if totals["fail"]:
        return 1
    if totals["blocked"] and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
