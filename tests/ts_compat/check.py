#!/usr/bin/env python3
"""Verify TypeScript through the CLI, including precise refusal diagnostics."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


SUPPORTED = [
    ("interface Pair { left: number; right: number }\n"
     "const p: Pair = {left: 4, right: 5}; console.log(p.left + p.right);", "9"),
    ("function id<T>(v: T): T { return v; }\nconsole.log(id<string>('ok'));", "ok"),
    ("enum Color { Zebra = 4, Amber }\n"
     "console.log(JSON.stringify([Color.Amber, Color[4], Object.keys(Color)]));",
     '[5,"Zebra",["4","5","Zebra","Amber"]]'),
    ("const source = 'text;enum E {A}'; console.log(source);", "text;enum E {A}"),
]

REFUSED = [
    ("\n  @sealed class C {}", "line 2, col 3", "decorator"),
    ("export namespace Demo { export const value = 42; }", "line 1, col 8", "namespace"),
    ("\nenum E { A = compute() }", "line 2, col 1", "computed member"),
    ("/* @jsx other */\nconst view = <View />", "line 1, col 4", "JSX pragma"),
    ("const enum E { A }", "line 1, col 7", "const enum"),
    ("export = value;", "line 1, col 1", "module assignment"),
]


def run(binary, args, directory, env=None):
    return subprocess.run([str(binary), *args], cwd=directory, env=env,
                          capture_output=True, text=True, timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--external", choices=["esbuild", "oxc", "swc"])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sofuu-ts-compat-") as directory:
        source = Path(directory) / "input.ts"
        output = Path(directory) / "bundle.js"
        bundle = ["bundle", str(source), "-o", str(output)]
        for text, expected in SUPPORTED:
            source.write_text(text)
            built = run(args.binary, bundle, directory)
            if built.returncode:
                raise RuntimeError(built.stderr)
            result = run(args.binary, ["run", str(output)], directory)
            if result.returncode or result.stdout.strip() != expected:
                raise RuntimeError(f"unexpected result for {text!r}: {result.stdout} {result.stderr}")
            output.unlink()
        for text, location, construct in REFUSED:
            source.write_text(text)
            result = run(args.binary, bundle, directory)
            if not result.returncode or output.exists() or not all(
                word in result.stderr for word in ("E_INVALID", location, construct)
            ):
                raise RuntimeError(f"missing refusal for {text!r}: {result.stderr}")
        if args.external:
            source.write_text(REFUSED[1][0] + "\nconsole.log(Demo.value);")
            artifact = Path(directory) / "artifact"
            flag = f"--transpiler={args.external}"
            built = run(args.binary, ["compile", str(source), "-o", str(artifact), "--dev",
                                      "--base", str(args.binary), flag], directory)
            if built.returncode:
                raise RuntimeError(built.stderr)
            result = run(args.binary, ["inspect-binary", str(artifact), "--json"], directory)
            provider = json.loads(result.stdout)["manifest"]["transpiler"]
            expected = {"provider": args.external, "sha256": os.environ["SOFUU_TRANSPILER_SHA256"].lower()}
            if provider != expected:
                raise RuntimeError(f"incorrect transpiler metadata: {provider}")
            bad = run(args.binary, bundle + [flag], directory,
                      dict(os.environ, SOFUU_TRANSPILER_SHA256="0" * 64))
            if not bad.returncode or output.exists() or "does not match" not in bad.stderr:
                raise RuntimeError("transpiler accepted an incorrect pin")
    print(f"{len(SUPPORTED)} supported and {len(REFUSED)} refused TypeScript cases passed")


if __name__ == "__main__":
    main()
