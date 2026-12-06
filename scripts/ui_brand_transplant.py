#!/usr/bin/env python3
"""Brand-transplant gate: three accents x two typefaces (U7).

The screen is `examples/ui_brand_transplant.js`. Accents are injected by the
emulator (`--accent`) so the app never hardcodes a brand colour, and the
typeface axis uses the shipped sans/mono faces.

Assertions, per theme:

* every render audits with 0 errors / 0 warnings;
* for a fixed typeface, all three accent renders have identical audit rects
  (accent is a colour seed, never a layout input);
* sans and mono keep the same node-id topology and interactive-node count;
* the three accents produce distinct pixels (accent reaches the renderer);
* sans and mono produce distinct pixels (the typeface axis is real);
* each accent changes only a minority of the app pixels (brand neutrality).

The contact sheet is written to `target/ui-brand/contact-sheet.png`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "examples" / "ui_brand_transplant.js"
OUT = ROOT / "target" / "ui-brand"
PLATFORM = "android"
DEVICE = "budget-small"
ACCENTS = {
    "magenta": "#D946EF",
    "cyan": "#06B6D4",
    "amber": "#F59E0B",
}
THEMES = ["light", "dark"]
TYPEFACES = ["sans", "mono"]
# Brand colours should touch a small part of a neutral screen; this also
# catches an accidental full-screen accent wash.
MAX_CHANGED_FRACTION = 0.25


def read_png(path: Path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from ui_goldens import read_png as load

    return load(path)


def app_diff(a, b) -> tuple[float, int, tuple[int, int, int, int] | None]:
    sys.path.insert(0, str(ROOT / "scripts"))
    from ui_goldens import diff

    return diff(a, b)


def run(theme: str, typeface: str, name: str, hex_color: str) -> dict:
    png = OUT / f"{theme}-{typeface}-{name}.png"
    audit = OUT / f"{theme}-{typeface}-{name}.json"
    bin_path = os.environ.get("SOFUU_BIN") or str(ROOT / "target" / "debug" / "sofuu")
    cmd = [
        bin_path,
        "ui",
        "snapshot",
        str(APP),
        "--platform",
        PLATFORM,
        "--device",
        DEVICE,
        "--scale",
        "1",
        "--theme",
        theme,
        "--accent",
        hex_color,
        "--props",
        json.dumps({"typeface": typeface}),
        "--out",
        str(png),
        "--audit-json",
        str(audit),
        "--fail-on-error",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise SystemExit(
            f"brand {theme}/{typeface}/{name}: render failed\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
        )
    data = json.loads(audit.read_text())
    summary = data.get("summary") or {}
    if summary.get("errors") or summary.get("warnings"):
        raise SystemExit(
            f"brand {theme}/{typeface}/{name}: audit errors={summary.get('errors')} "
            f"warnings={summary.get('warnings')}\n"
            + "\n".join(str(i) for i in data.get("issues", [])[:6])
        )
    return {
        "png": png,
        "audit": data,
        "rects": {n["id"]: n["rect"] for n in data.get("nodes", [])},
        "interactive": summary.get("interactive_nodes", 0),
    }


def compose(results: dict) -> None:
    """Write a 3-column x 2-row sheet per theme, stacked vertically."""
    from ui_goldens import write_png

    width = 360 * len(ACCENTS) + 8 * (len(ACCENTS) + 1)
    cell_h = 640
    height = (cell_h + 8) * len(THEMES) * len(TYPEFACES) + 8
    canvas = bytearray(b"\x14\x14\x16\xff" * (width * height))
    row = 0
    for theme in THEMES:
        for typeface in TYPEFACES:
            y0 = 8 + row * (cell_h + 8)
            for col, name in enumerate(ACCENTS):
                x0 = 8 + col * (360 + 8)
                png = results[(theme, typeface, name)]["png"]
                w, h, c, data = read_png(png)
                if (w, h) != (360, 640):
                    raise SystemExit(f"{png}: expected 360x640, got {w}x{h}")
                for y in range(640):
                    src = y * 360 * c
                    dst = ((y0 + y) * width + x0) * 4
                    if c == 4:
                        canvas[dst : dst + 360 * 4] = data[src : src + 360 * 4]
                    else:
                        for x in range(360):
                            i = src + x * 3
                            j = dst + x * 4
                            canvas[j : j + 4] = data[i : i + 3] + b"\xff"
            row += 1
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "contact-sheet.png"
    write_png(out, width, height, bytes(canvas))
    manifest = {
        "columns": list(ACCENTS),
        "accents": ACCENTS,
        "rows": [f"{t}-{f}" for t in THEMES for f in TYPEFACES],
        "image": str(out),
    }
    (OUT / "contact-sheet.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  brand contact sheet: {out}")


def main() -> int:
    if not APP.exists():
        raise SystemExit(f"missing fixture: {APP}")
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for theme in THEMES:
        for typeface in TYPEFACES:
            for name, hex_color in ACCENTS.items():
                results[(theme, typeface, name)] = run(theme, typeface, name, hex_color)

    failures = 0
    for theme in THEMES:
        for typeface in TYPEFACES:
            rects = {name: results[(theme, typeface, name)]["rects"] for name in ACCENTS}
            baseline = rects[next(iter(ACCENTS))]
            for name in ACCENTS:
                if rects[name] != baseline:
                    diff = [k for k in baseline if baseline[k] != rects[name].get(k)]
                    print(f"  FAIL {theme}/{typeface}/{name}: accent moved layout: {diff[:4]}")
                    failures += 1
        # Topology must survive the typeface swap.
        sans = results[(theme, "sans", "magenta")]
        mono = results[(theme, "mono", "magenta")]
        if set(sans["rects"]) != set(mono["rects"]):
            print(f"  FAIL {theme}: typeface changed node ids")
            failures += 1
        if sans["interactive"] != mono["interactive"]:
            print(f"  FAIL {theme}: interactive count sans={sans['interactive']} "
                  f"mono={mono['interactive']}")
            failures += 1
        # Typeface must reach pixels.
        mae, changed, _ = app_diff(read_png(sans["png"]), read_png(mono["png"]))
        if changed < 500:
            print(f"  FAIL {theme}: sans/mono changed only {changed} px (mae {mae:.2f})")
            failures += 1
        else:
            print(f"  ok   {theme}: sans vs mono changed {changed} px")
        # Accents must reach pixels without washing the screen.
        for typeface in TYPEFACES:
            imgs = {name: read_png(results[(theme, typeface, name)]["png"]) for name in ACCENTS}
            names = list(ACCENTS)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    mae, changed, _ = app_diff(imgs[a], imgs[b])
                    total = imgs[a][0] * (imgs[a][1] - 72)  # minus chrome bands
                    if changed < 100:
                        print(f"  FAIL {theme}/{typeface}: {a} vs {b} changed {changed} px")
                        failures += 1
                    if changed > total * MAX_CHANGED_FRACTION:
                        print(f"  FAIL {theme}/{typeface}: {a} vs {b} recoloured "
                              f"{changed}/{total} px")
                        failures += 1
            print(f"  ok   {theme}/{typeface}: 3 accents distinct and neutral")

    compose(results)
    print(f"brand-transplant: {len(results)} renders, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
