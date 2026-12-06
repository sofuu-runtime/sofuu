#!/usr/bin/env python3
"""Per-state UI goldens, baseline diffs and the contact sheet (U7).

The specimen (`examples/ui_golden_states.js`) renders one fixed scene. Each
capture applies exactly one state to the same tree:

    rest      no event
    hover     pointer move over `golden_target`
    pressed   pointer down on `golden_target` (held)
    focused   pointer down/up on `golden_input`
    disabled  props.state = "disabled" (Target button + checkbox disabled)

Every matrix is captured at 1x and 2x on a 360x640 Android profile, light and
dark. 2x is a real 720x1280 physical render (`--scale 2`), not an upscale. The
status bar / home bar are cropped out of diffs because the emulator clock is
wall-clock based; the app viewport is deterministic.

Baselines live in `sofuu-ui/tests/goldens/ui/<theme>-<scale>/<state>.png`.
`--update` rewrites them. `check` fails above 1 LSB MAE (plan U7 tolerance).
The contact sheet is regenerated for human review on every run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "examples" / "ui_golden_states.js"
GOLDEN_DIR = ROOT / "sofuu-ui" / "tests" / "goldens" / "ui"
OUT_DIR = ROOT / "target" / "ui-goldens"
PLATFORM = "android"
DEVICE = "budget-small"
STATES = ["rest", "hover", "pressed", "focused", "disabled"]
THEMES = ["light", "dark"]
SCALES = [("1x", 1.0), ("2x", 2.0)]
MAX_MAE = 1.0
MAX_CHANGED = 0
# A state must move pixels vs. rest; 200 catches a single control without
# accepting chrome/clock noise (which is cropped).
MIN_STATE_PIXELS = 200


def read_png(path: Path) -> tuple[int, int, int, bytes]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{path}: not a PNG")
    pos = 8
    idat = b""
    width = height = color_type = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, _c, _f, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            if interlace or bit_depth != 8:
                raise SystemExit(f"{path}: only 8-bit non-interlaced PNGs")
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
    channels = {2: 3, 6: 4}.get(color_type)
    if channels is None:
        raise SystemExit(f"{path}: unsupported color type {color_type}")
    raw = zlib.decompress(idat)
    stride = width * channels
    out = bytearray()
    prev = bytearray(stride)
    p = 0
    for _ in range(height):
        filt = raw[p]
        p += 1
        line = bytearray(raw[p : p + stride])
        p += stride
        if filt == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 255
        elif filt == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif filt == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif filt == 4:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                up = prev[i]
                up_left = prev[i - channels] if i >= channels else 0
                est = left + up - up_left
                pa, pb, pc = abs(est - left), abs(est - up), abs(est - up_left)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else up_left)
                line[i] = (line[i] + pred) & 255
        elif filt != 0:
            raise SystemExit(f"{path}: bad PNG filter {filt}")
        out += line
        prev = line
    return width, height, channels, bytes(out)


def write_png(path: Path, width: int, height: int, rgba: bytes) -> None:
    def chunk(kind: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw += rgba[y * stride : (y + 1) * stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b"")
    )


def app_bands(scale: float) -> tuple[int, int]:
    """Chrome rows to ignore at this scale, from the emulator profile."""
    bin_path = os.environ.get("SOFUU_BIN") or str(ROOT / "target" / "debug" / "sofuu")
    out = subprocess.run(
        [bin_path, "ui", "profiles", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(out.stdout)
    profile = next(p for p in data["profiles"] if p["id"] == PLATFORM)
    device = next(d for d in profile["devices"] if d["id"] == DEVICE)
    top = round(float(device.get("status_bar_height") or 0.0) * scale)
    bottom = round(float(device.get("home_bar_height") or 0.0) * scale)
    return top, bottom


def diff(a: tuple[int, int, int, bytes], b: tuple[int, int, int, bytes]) -> tuple[float, int, tuple[int, int, int, int] | None]:
    aw, ah, ac, ap = a
    bw, bh, bc, bp = b
    if (aw, ah) != (bw, bh):
        raise SystemExit(f"size mismatch: {aw}x{ah} vs {bw}x{bh}")
    scale = aw / 360.0
    top, bottom = app_bands(scale)
    y0, y1 = min(top, ah), max(min(ah - bottom, ah), 0)
    total = 0
    changed = 0
    min_x, min_y, max_x, max_y = aw, ah, -1, -1
    for y in range(y0, y1):
        for x in range(aw):
            i = (y * aw + x) * ac
            j = (y * bw + x) * bc
            d = max(abs(ap[i] - bp[j]), abs(ap[i + 1] - bp[j + 1]), abs(ap[i + 2] - bp[j + 2]))
            total += abs(ap[i] - bp[j]) + abs(ap[i + 1] - bp[j + 1]) + abs(ap[i + 2] - bp[j + 2])
            if d > 1:
                changed += 1
                min_x, min_y = min(min_x, x), min(min_y, y)
                max_x, max_y = max(max_x, x), max(max_y, y)
    pixels = max(1, (y1 - y0) * aw)
    mae = total / (pixels * 3.0)
    bbox = None if max_x < 0 else (min_x, min_y, max_x, max_y)
    return mae, changed, bbox


def run_state(theme: str, scale: float, state: str) -> tuple[Path, dict]:
    folder = OUT_DIR / f"{theme}-{int(scale)}x"
    folder.mkdir(parents=True, exist_ok=True)
    png = folder / f"{state}.png"
    report = folder / f"{state}.report.json"
    journey = folder / f"{state}.journey.json"
    steps: list[dict] = []
    if state == "hover":
        steps += [
            {"do": "pointer", "id": "golden_target", "action": "move"},
            {"do": "wait", "wait": {"settled": True, "timeout_ms": 5000}},
        ]
    elif state == "pressed":
        steps += [
            {"do": "pointer", "id": "golden_target", "action": "move"},
            {"do": "pointer", "id": "golden_target", "action": "down"},
            {"do": "wait", "wait": {"settled": True, "timeout_ms": 5000}},
        ]
    elif state == "focused":
        steps += [
            {"do": "pointer", "id": "golden_input", "action": "move"},
            {"do": "pointer", "id": "golden_input", "action": "down"},
            {"do": "pointer", "id": "golden_input", "action": "up"},
            # The caret is solid for the first 500 ms after focus; stay well
            # inside that window so the blink phase is not sampled.
            {"do": "wait", "ms": 200},
        ]
    else:
        steps += [{"do": "wait", "ms": 120}]
    steps += [{"do": "state"}, {"screenshot": {"path": str(png)}}]
    journey.write_text(json.dumps({"steps": steps}, indent=2))

    bin_path = os.environ.get("SOFUU_BIN") or str(ROOT / "target" / "debug" / "sofuu")
    cmd = [
        bin_path,
        "ui",
        "emu",
        str(APP),
        "--headless",
        "--platform",
        PLATFORM,
        "--device",
        DEVICE,
        "--scale",
        str(scale),
        "--theme",
        theme,
        "--props",
        json.dumps({"state": state}),
        "--journey",
        str(journey),
        "--report",
        str(report),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if not report.exists():
        raise SystemExit(f"{theme}/{scale}/{state}: no report\n{proc.stderr[-2000:]}")
    data = json.loads(report.read_text())
    if not data.get("ok"):
        raise SystemExit(f"{theme}/{scale}/{state}: {data.get('error')}")
    for step in data.get("steps", []):
        if not step.get("ok"):
            raise SystemExit(
                f"{theme}/{scale}/{state}: step {step.get('index')} failed: {step.get('error')}"
            )
    shot = next((s.get("screenshot") for s in data["steps"] if s.get("screenshot")), None)
    if not shot or not shot.get("ok"):
        raise SystemExit(f"{theme}/{scale}/{state}: capture failed")
    summary = (shot.get("audit") or {}).get("summary") or {}
    if summary.get("errors") or summary.get("warnings"):
        raise SystemExit(
            f"{theme}/{scale}/{state}: audit errors={summary.get('errors')} "
            f"warnings={summary.get('warnings')}"
        )

    state_json = next((s.get("state") for s in data["steps"] if s.get("state")), {})
    if state == "hover":
        if not state_json.get("pointer"):
            raise SystemExit(f"{theme}/{scale}/{state}: pointer did not move")
    elif state == "pressed":
        if not state_json.get("pointer_down"):
            raise SystemExit(f"{theme}/{scale}/{state}: pointer_down missing")
    elif state == "focused":
        if state_json.get("focused") != "input::golden_input":
            raise SystemExit(
                f"{theme}/{scale}/{state}: focused={state_json.get('focused')!r}"
            )
    else:
        if state_json.get("pointer_down"):
            raise SystemExit(f"{theme}/{scale}/{state}: unexpected pointer_down")
    return png, state_json


def generate() -> dict[tuple[str, float, str], Path]:
    if not APP.exists():
        raise SystemExit(f"missing specimen: {APP}")
    results: dict[tuple[str, float, str], Path] = {}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        for label, scale in SCALES:
            rest_img = None
            for state in STATES:
                png, _ = run_state(theme, scale, state)
                results[(theme, scale, state)] = png
                if state == "rest":
                    rest_img = read_png(png)
                    continue
                if rest_img is None:
                    raise SystemExit("rest must be captured first")
                mae, changed, _bbox = diff(rest_img, read_png(png))
                if changed < MIN_STATE_PIXELS:
                    raise SystemExit(
                        f"{theme}/{label}/{state}: only {changed} pixels differ from rest "
                        f"(mae {mae:.3f}); state did not apply"
                    )
            print(f"  captured {theme} {label}: {len(STATES)} states")
    return results


def update_baselines(results: dict[tuple[str, float, str], Path]) -> None:
    manifest = {
        "app": "examples/ui_golden_states.js",
        "platform": PLATFORM,
        "device": DEVICE,
        "states": STATES,
        "themes": THEMES,
        "scales": [label for label, _ in SCALES],
        "tolerance": {"max_mae": MAX_MAE, "max_changed": MAX_CHANGED},
        "files": {},
    }
    for (theme, scale, state), png in results.items():
        rel = Path(f"{theme}-{int(scale)}x") / f"{state}.png"
        dest = GOLDEN_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(png, dest)
        manifest["files"][rel.as_posix()] = hashlib.sha256(dest.read_bytes()).hexdigest()
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    (GOLDEN_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  baselines written: {GOLDEN_DIR}")


def check_baselines(results: dict[tuple[str, float, str], Path]) -> int:
    failures = 0
    for (theme, scale, state), png in results.items():
        rel = Path(f"{theme}-{int(scale)}x") / f"{state}.png"
        base = GOLDEN_DIR / rel
        if not base.exists():
            print(f"  MISSING {rel} (run `make ui-goldens-update`)")
            failures += 1
            continue
        mae, changed, bbox = diff(read_png(base), read_png(png))
        if mae > MAX_MAE or changed > MAX_CHANGED:
            print(
                f"  FAIL {rel}: mae={mae:.3f} changed={changed} bbox={bbox} "
                f"(limit {MAX_MAE} LSB / {MAX_CHANGED} px)"
            )
            failures += 1
        else:
            print(f"  ok   {rel}: mae={mae:.3f} changed={changed}")
    return failures


def tile(png: Path, target_w: int) -> tuple[int, int, bytes]:
    w, h, c, data = read_png(png)
    if w == target_w:
        if c == 3:
            rgba = bytearray()
            for i in range(0, len(data), 3):
                rgba += data[i : i + 3] + b"\xff"
            return w, h, bytes(rgba)
        return w, h, data
    factor = w // target_w
    if factor < 1:
        raise SystemExit(f"{png}: cannot scale to {target_w}")
    out = bytearray(target_w * (h // factor) * 4)
    o = 0
    for y in range(0, h - factor + 1, factor):
        for x in range(0, w - factor + 1, factor):
            acc = [0, 0, 0, 0]
            for dy in range(factor):
                for dx in range(factor):
                    i = ((y + dy) * w + x + dx) * c
                    acc[0] += data[i]
                    acc[1] += data[i + 1]
                    acc[2] += data[i + 2]
                    acc[3] += data[i + 3] if c == 4 else 255
            n = factor * factor
            out[o : o + 4] = bytes(v // n for v in acc)
            o += 4
    return target_w, h // factor, bytes(out)


def contact_sheet(results: dict[tuple[str, float, str], Path]) -> None:
    cell_w = 360
    gap = 8
    rows = [(theme, label, scale) for theme in THEMES for label, scale in SCALES]
    tiles: dict[tuple[str, float, str], tuple[int, int, bytes]] = {}
    cell_h = 0
    for theme, label, scale in rows:
        for state in STATES:
            w, h, rgba = tile(results[(theme, scale, state)], cell_w)
            tiles[(theme, scale, state)] = (w, h, rgba)
            cell_h = max(cell_h, h)
    width = cell_w * len(STATES) + gap * (len(STATES) + 1)
    height = cell_h * len(rows) + gap * (len(rows) + 1)
    canvas = bytearray(b"\x14\x14\x16\xff" * (width * height))
    for r, (theme, label, scale) in enumerate(rows):
        y0 = gap + r * (cell_h + gap)
        for c, state in enumerate(STATES):
            x0 = gap + c * (cell_w + gap)
            w, h, rgba = tiles[(theme, scale, state)]
            for y in range(h):
                src = y * w * 4
                dst = ((y0 + y) * width + x0) * 4
                canvas[dst : dst + w * 4] = rgba[src : src + w * 4]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "contact-sheet.png"
    write_png(out, width, height, bytes(canvas))
    manifest = {
        "columns": STATES,
        "rows": [
            {"theme": theme, "scale": label, "scale_factor": scale}
            for theme, label, scale in rows
        ],
        "cell": [cell_w, cell_h],
        "gap": gap,
        "image": str(out),
        "note": "2x tiles are box-filtered to 1x for review; diffs use the full-size PNGs.",
    }
    (OUT_DIR / "contact-sheet.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  contact sheet: {out} ({width}x{height})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="check",
        choices=["check", "update", "contact-only"],
        help="check baselines, rewrite them, or only rebuild the sheet",
    )
    parser.add_argument("--no-contact", action="store_true", help="skip the contact sheet")
    args = parser.parse_args()

    if args.mode == "contact-only":
        results = {
            (theme, scale, state): GOLDEN_DIR
            / f"{theme}-{int(scale)}x"
            / f"{state}.png"
            for theme in THEMES
            for _label, scale in SCALES
            for state in STATES
        }
        missing = [str(p) for p in results.values() if not p.exists()]
        if missing:
            raise SystemExit(f"missing goldens: {missing[0]} (run `make ui-goldens-update`)")
        print(f"ui-goldens: {PLATFORM}/{DEVICE}")
        contact_sheet(results)
        return 0

    print(f"ui-goldens: {PLATFORM}/{DEVICE} · {len(STATES)} states · "
          f"{len(THEMES)} themes · {len(SCALES)} DPIs")
    results = generate()
    if args.mode == "update":
        update_baselines(results)
        code = 0
    else:
        failures = check_baselines(results)
        print(f"ui-goldens: {len(results) - failures}/{len(results)} baselines within "
              f"{MAX_MAE} LSB")
        code = 1 if failures else 0
    if not args.no_contact:
        contact_sheet(results)
    return code


if __name__ == "__main__":
    sys.exit(main())
