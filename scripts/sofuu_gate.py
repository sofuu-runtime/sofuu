#!/usr/bin/env python3
"""scripts/sofuu_gate.py — one authoritative reliability, resource & test gate.

PLAN-UNIFIED-RELIABILITY-AND-TEST-GATE.md (Track 1, G0–G4).

Tiers (repeatable or comma-separated):
  0 / fast   static checks: cargo check, size cap, bytecode, ABI, error
             registry, panic/clippy ratchets, JS swallows, env knobs, Kaze
             boundary, mobile SDK sync, public surface, docs lint, git diff
             --check, Kaze drift
  1          functional: crate suites (core lib+bin, alloc, ffi, kernels,
             pqc, capi, web), dx_cli_e2e, contract matrix, UI v2 host,
             desktop native, boundary matrix (blocked until Track 2 lands)
  2          runtime/resource invariants I1–I6 via
             scripts/gate_tier2_runtime.py
  3          heavy: whole-system lifecycle, real-world gates, allocator
             retention, stability/endurance, sdk verify, ui-gates,
             sanitizers, fuzz, cross-OS CI matrix
  all        tiers 0+1+2+3

Every check ends in exactly one status: PASS | FAIL | BLOCKED(reason).
SKIP is banned: a check that cannot run on this host names its prerequisite.

Receipt: docs/plans/receipts/gate-<tier>-<UTC>.json (override with --out).
Exit: 0 no FAIL (BLOCKED allowed); 1 any FAIL; 2 BLOCKED and
--require-no-blocked (or --strict).

Rule: orchestrate the existing scripts, never duplicate or loosen them.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
RECEIPTS_DIR = ROOT / "docs" / "plans" / "receipts"
LOG_ROOT = ROOT / "target" / "gate-logs"
ANSI = re.compile(r"\x1b\[[0-9;]*m")

PASS, FAIL, BLOCKED = "PASS", "FAIL", "BLOCKED"
TIER_ALIASES = {
    "fast": [0],
    "gate": [0, 1, 2],
    "full": [0, 1, 2, 3],
    "all": [0, 1, 2, 3],
}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def iso(ts):
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp(ts):
    return ts.strftime("%Y-%m-%dT%H%M%SZ")


def plain(text):
    return ANSI.sub("", text or "")


def tail(text, n=8, limit=4000):
    lines = [ln.rstrip() for ln in plain(text).splitlines() if ln.strip()]
    out = "\n".join(lines[-n:])
    return out[-limit:]


def parse_tiers(raw):
    tiers = []
    for part in str(raw).split(","):
        part = part.strip().lower()
        if not part:
            continue
        if part in TIER_ALIASES:
            tiers.extend(TIER_ALIASES[part])
        elif part in ("0", "1", "2", "3"):
            tiers.append(int(part))
        else:
            raise SystemExit("sofuu_gate: unknown tier %r (use 0|1|2|3|fast|gate|full|all)" % part)
    if not tiers:
        raise SystemExit("sofuu_gate: no tier selected")
    return sorted(set(tiers))


def find_binary(explicit=""):
    for cand in (
        explicit,
        os.environ.get("SOFUU_BIN", ""),
        str(ROOT / "sofuu"),
        str(ROOT / "target" / "release" / "sofuu"),
        str(ROOT / "target" / "debug" / "sofuu"),
    ):
        if cand and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    return ""


def sha256_of(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def size_limit_bytes():
    try:
        text = (ROOT / "Makefile").read_text(errors="replace")
    except OSError:
        return 6291456
    m = re.search(r"^SIZE_LIMIT\s*\?=\s*([0-9]+)", text, re.MULTILINE)
    return int(m.group(1)) if m else 6291456


class Ctx:
    def __init__(self, args, tiers, tmp, run_stamp, binary):
        self.args = args
        self.tiers = tiers
        self.tmp = pathlib.Path(tmp)
        self.home = self.tmp / "home"
        self.tmpdir = self.tmp / "tmp"
        self.workspaces = self.tmp / "workspaces"
        for d in (self.home, self.tmpdir, self.workspaces):
            d.mkdir(parents=True, exist_ok=True)
        self.run_stamp = run_stamp
        self.binary = binary
        self.log_dir = LOG_ROOT / run_stamp
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def base_env(self, runtime=False):
        env = os.environ.copy()
        env["TMPDIR"] = str(self.tmpdir)
        env["SOFUU_GATE"] = "1"
        env["SOFUU_GATE_RUN"] = self.run_stamp
        if self.binary:
            env.setdefault("SOFUU_BIN", self.binary)
        if runtime:
            # Isolated HOME/XDG so runtime probes never touch the operator's
            # ~/.sofuu (or the local brain) and never depend on its state.
            env["HOME"] = str(self.home)
            env["SOFUU_HOME"] = str(self.home / ".sofuu")
            env["SOFUU_CONFIG_ROOT"] = str(self.home)
            env["XDG_CONFIG_HOME"] = str(self.home / ".config")
            env["XDG_CACHE_HOME"] = str(self.home / ".cache")
            env["XDG_DATA_HOME"] = str(self.home / ".local" / "share")
            env["SOFUU_ALLOW_LOOPBACK"] = "1"
        return env

    def inbound_dir(self, name):
        d = self.workspaces / name
        d.mkdir(parents=True, exist_ok=True)
        return d


def exec_cmd(cmd, env, timeout, cwd=ROOT):
    """Run one check in its own session; return (rc, output, timed_out)."""
    if os.name == "nt" and cmd and cmd[0] == "bash":
        for cand in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if os.path.isfile(cand):
                cmd = [cand] + list(cmd[1:])
                break
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        return 127, "command not found: %s" % exc, False
    except OSError as exc:
        return 126, "cannot execute %r: %s" % (cmd[:2], exc), False
    timed_out = False

    def kill_tree():
        try:
            if hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, PermissionError, OSError):
            pass

    try:
        out, _ = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        kill_tree()
        out, _ = proc.communicate()
        rc = 124
    finally:
        # Never leave a check's descendants behind.
        kill_tree()
    return rc, out or "", timed_out


def write_log(ctx, cid, output):
    if not output:
        return ""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", cid)
    path = ctx.log_dir / (safe + ".log")
    try:
        path.write_text(plain(output))
    except OSError:
        return ""
    return str(path.relative_to(ROOT))


# ── result constructors ─────────────────────────────────────────────────────


def result(status, reason="", detail="", log=""):
    return {"status": status, "reason": reason, "detail": detail, "log": log}


def cmd_check(ctx, cid, name, tier, cmd, timeout=900, runtime=False,
              env_extra=None, parse=None, missing=None, summary_lines=3):
    started = time.time()
    if missing:
        for m in missing:
            if not (ROOT / m).exists():
                return dict(id=cid, name=name, tier=tier, status=BLOCKED,
                            reason="missing_prerequisite:%s" % m,
                            detail="required path %s is absent" % m,
                            duration_ms=0, command=cmd, log="")
    env = ctx.base_env(runtime=runtime)
    if env_extra:
        env.update(env_extra)
    rc, out, timed_out = exec_cmd(cmd, env, timeout)
    duration_ms = int((time.time() - started) * 1000)
    log = write_log(ctx, cid, out)
    if timed_out:
        res = result(FAIL, "timeout after %ss" % timeout, tail(out))
    elif parse is not None:
        res = parse(rc, out)
    elif rc == 0:
        res = result(PASS, "", tail(out, summary_lines))
    elif rc == 2 and "BLOCKED" in out:
        block = next((ln for ln in plain(out).splitlines() if "BLOCKED" in ln), "")
        res = result(BLOCKED, block.strip()[:300] or "blocked prerequisite", tail(out))
    else:
        res = result(FAIL, "exit %d" % rc, tail(out))
    res.update(id=cid, name=name, tier=tier, duration_ms=duration_ms,
               command=[str(x) for x in cmd], log=log)
    return res


def blocked_check(cid, name, tier, reason, detail):
    return dict(id=cid, name=name, tier=tier, status=BLOCKED, reason=reason,
                detail=detail, duration_ms=0, command=[], log="")


# ── summary parsers ─────────────────────────────────────────────────────────


def last_match(out, pattern):
    hits = re.findall(pattern, plain(out), re.MULTILINE)
    return hits[-1] if hits else ""


def parse_test_result(rc, out):
    summary = last_match(out, r"^test result: .*$")
    if rc == 0:
        return result(PASS, "", summary or tail(out, 3))
    failed = last_match(out, r"^test result: FAILED\..*$")
    return result(FAIL, failed or "exit %d" % rc,
                  tail(out) + (("\n" + summary) if summary else ""))


def parse_contract(rc, out):
    text = plain(out)
    m = re.search(r"summary:\s*(\d+) cases\s*—\s*PASS (\d+)\s*·\s*FAIL (\d+)\s*·\s*BLOCKED (\d+)", text)
    if not m:
        if rc == 0:
            return result(PASS, "", tail(out, 4))
        return result(FAIL, "exit %d" % rc, tail(out))
    total, npass, nfail, nblock = map(int, m.groups())
    summary = "contract: PASS %d · FAIL %d · BLOCKED %d (of %d)" % (npass, nfail, nblock, total)
    if nfail > 0:
        return result(FAIL, "%d contract failure(s)" % nfail, summary + "\n" + tail(out, 12))
    if nblock > 0:
        blockers = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("- ") and ":" in ln]
        reason = "model_unset" if not os.environ.get("SOFUU_CONTRACT_MODEL") else "prerequisite"
        detail = summary
        if blockers:
            detail += "\n" + "\n".join(blockers[:6])
        return result(BLOCKED, "%d blocked case(s) (%s)" % (nblock, reason), detail)
    return result(PASS, "", summary)


def parse_dx(rc, out):
    m = re.search(r"PASS=(\d+)\s+FAIL=(\d+)\s+GAP=(\d+)\s+SKIP=(\d+)", plain(out))
    summary = m.group(0) if m else tail(out, 4)
    if rc == 0:
        return result(PASS, "", summary)
    failed = [ln.strip() for ln in plain(out).splitlines() if ln.startswith("FAIL")]
    return result(FAIL, summary, "\n".join(failed[:12]) or tail(out))


# ── Tier 0 — static, size, ABI & hygiene ────────────────────────────────────


def tier0_checks(ctx):
    specs = []
    bin_path = ctx.binary

    specs.append(("check", dict(
        cid="t0-cargo-check", name="cargo check --workspace --offline",
        cmd=["cargo", "check", "--workspace", "--offline"], timeout=1200,
        parse=parse_test_result)))

    specs.append(("fn", size_check, "t0-size-cap", "binary size cap"))
    specs.append(("fn", bc_check, "t0-bc-check", "driver bytecode snapshots match sources"))
    specs.append(("fn", abi_check, "t0-abi-check", "C-ABI symbol parity (63 baseline)"))

    specs.append(("check", dict(cid="t0-error-registry", name="error registry fresh",
                                 cmd=["python3", "scripts/gen-error-codes.py", "--check"], timeout=120)))
    specs.append(("check", dict(cid="t0-panic-ratchet", name="panic ratchet",
                                 cmd=["python3", "scripts/check-panic-ratchet.py"], timeout=180)))
    specs.append(("check", dict(cid="t0-clippy-ratchet", name="clippy ratchet",
                                 cmd=["bash", "scripts/check-clippy-ratchet.sh"], timeout=1200)))
    specs.append(("check", dict(cid="t0-js-swallow", name="JS empty-catch ratchet",
                                 cmd=["python3", "scripts/check-js-swallow.py"], timeout=120)))
    specs.append(("check", dict(cid="t0-ui-shaders", name="UI shader compile + SPIR-V drift gate",
                                 cmd=["bash", "scripts/check_ui_shaders.sh"], timeout=300)))
    specs.append(("check", dict(cid="t0-env-knobs", name="documented SOFUU_* knobs",
                                 cmd=["python3", "scripts/check-env-knobs.py"], timeout=120)))

    if bin_path:
        specs.append(("check", dict(
            cid="t0-kaze-js-boundary", name="Kaze embedded JS boundary",
            cmd=["python3", "scripts/test-kaze-js-boundaries.py", bin_path], timeout=300)))
    else:
        specs.append(("blocked", ("t0-kaze-js-boundary", "Kaze embedded JS boundary", 0,
                                  "binary_not_built", "no sofuu binary — run `make`")))

    specs.append(("check", dict(cid="t0-mobile-sdk-sync", name="mobile SDK sync",
                                 cmd=["bash", "scripts/check_mobile_sdk_sync.sh"], timeout=180)))
    specs.append(("check", dict(cid="t0-public-surface", name="public surface audit",
                                 cmd=["bash", "scripts/check-public-surface.sh"], timeout=180)))
    specs.append(("check", dict(cid="t0-docs-lint", name="docs metric freshness",
                                 cmd=["bash", "scripts/check-doc-metrics.sh"], timeout=300)))
    specs.append(("check", dict(cid="t0-git-diff-check", name="git diff --check",
                                 cmd=["git", "diff", "--check"], timeout=60)))
    specs.append(("check", dict(cid="t0-kaze-drift", name="Kaze snapshot drift lock",
                                 cmd=["bash", "scripts/kaze-drift-check.sh"], timeout=120)))
    return specs


def abi_check(ctx):
    lib = ""
    for cand in ("dist/libsofuu.dylib", "dist/libsofuu.so"):
        if (ROOT / cand).exists():
            lib = cand
            break
    if not lib:
        return blocked_check("t0-abi-check", "C-ABI symbol parity (63 baseline)", 0,
                             "libsofuu_not_built",
                             "dist/libsofuu.{dylib,so} absent — run `make libsofuu`")
    return cmd_check(ctx, "t0-abi-check", "C-ABI symbol parity (63 baseline)", 0,
                     ["bash", "scripts/check_abi.sh", lib], timeout=120)


def size_check(ctx):
    started = time.time()
    limit = size_limit_bytes()
    env = ctx.base_env()
    rc, out, timed_out = exec_cmd(["bash", "scripts/check-size-cap-sync.sh"], env, 120)
    log = write_log(ctx, "t0-size-cap", out)
    dur = lambda: int((time.time() - started) * 1000)
    if timed_out or rc != 0:
        return dict(id="t0-size-cap", name="binary size cap <= %d B" % limit, tier=0,
                    status=FAIL, reason="size-cap-sync failed",
                    detail=tail(out), duration_ms=dur(), command=[], log=log)
    if not ctx.binary or not os.path.exists(ctx.binary):
        return dict(id="t0-size-cap", name="binary size cap <= %d B" % limit, tier=0,
                    status=BLOCKED, reason="binary_not_built",
                    detail="no sofuu binary — run `make`", duration_ms=dur(),
                    command=[], log=log)
    size = os.path.getsize(ctx.binary)
    headroom = limit - size
    detail = "size %d B ≤ %d B (headroom %d B) · %s" % (size, limit, headroom, ctx.binary)
    if size > limit:
        return dict(id="t0-size-cap", name="binary size cap <= %d B" % limit, tier=0,
                    status=FAIL, reason="%d B exceeds cap by %d B" % (size, -headroom),
                    detail=detail, duration_ms=dur(), command=[], log=log)
    return dict(id="t0-size-cap", name="binary size cap <= %d B" % limit, tier=0,
                status=PASS, reason="", detail=detail, duration_ms=dur(),
                command=[], log=log)


def bc_check(ctx):
    started = time.time()
    if not ctx.binary or not os.path.exists(ctx.binary):
        return dict(id="t0-bc-check", name="driver bytecode snapshots match sources", tier=0,
                    status=BLOCKED, reason="binary_not_built",
                    detail="no sofuu binary — run `make`", duration_ms=0, command=[], log="")
    cmd = ["bash", "scripts/check-driver-bc.sh", ctx.binary]
    rc, out, timed_out = exec_cmd(cmd, ctx.base_env(), 300)
    log = write_log(ctx, "t0-bc-check", out)
    status = PASS if rc == 0 and not timed_out else FAIL
    reason = "" if status == PASS else ("timeout" if timed_out else "exit %d" % rc)
    return dict(id="t0-bc-check", name="driver bytecode snapshots match sources", tier=0,
                status=status, reason=reason, detail=tail(out),
                duration_ms=int((time.time() - started) * 1000),
                command=cmd, log=log)


# ── Tier 1 — functional, binary & contract matrix ───────────────────────────


def tier1_checks(ctx):
    specs = []
    loop = {"SOFUU_ALLOW_LOOPBACK": "1"}

    def add_test(cid, name, cmd, **kw):
        env_extra = kw.pop("env_extra", None) or {}
        env_extra = dict(env_extra)
        env_extra.update(loop)
        specs.append(("check", dict(cid=cid, name=name, cmd=cmd, timeout=2400,
                                    env_extra=env_extra, parse=parse_test_result, **kw)))

    add_test("t1-core-lib", "sofuu-core lib unit suite",
             ["cargo", "test", "--offline", "-p", "sofuu-core", "--lib"])
    add_test("t1-core-bin", "sofuu-core bin suite (chat + CLI tests)",
             ["cargo", "test", "--offline", "-p", "sofuu-core", "--bin", "sofuu"])
    for mode in ("system", "metered"):
        for variant, flags in (("", []), ("-features", ["--features", "counting,small-slab"])):
            add_test("t1-alloc-" + mode + variant, "sofuu-alloc " + mode + variant,
                     ["cargo", "test", "--offline", "-p", "sofuu-alloc", "--lib"] + flags,
                     env_extra={"SOFUU_ALLOC_MODE": mode})
    add_test("t1-ffi", "sofuu-ffi lib suite",
             ["cargo", "test", "--offline", "-p", "sofuu-ffi", "--lib"])
    add_test("t1-kernels", "sofuu-kernels lib suite",
             ["cargo", "test", "--offline", "-p", "sofuu-kernels", "--lib"])
    add_test("t1-pqc", "sofuu-pqc lib suite",
             ["cargo", "test", "--offline", "-p", "sofuu-pqc",
              "--features", "experimental-pqc-rust"])
    add_test("t1-capi", "sofuu-capi lib suite",
             ["cargo", "test", "--offline", "-p", "sofuu-capi", "--lib"])
    add_test("t1-web", "sofuu-web suite (serial)",
             ["cargo", "test", "--offline", "-p", "sofuu-web", "--", "--test-threads=1"])

    specs.append(("fn", dx_cli_check, "t1-dx-cli-e2e", "DX CLI end-to-end suite"))
    specs.append(("fn", contract_check, "t1-contract", "contract conformance matrix"))
    specs.append(("fn", ui_v2_host_check, "t1-ui-v2-host", "UI v2 host check"))
    specs.append(("fn", pqc_tls_check, "t1-pqc-tls", "strict hybrid TLS fallback"))
    specs.append(("check", dict(
        cid="t1-ts-compat", name="TypeScript compatibility matrix",
        cmd=[sys.executable, str(ROOT / "tests" / "ts_compat" / "check.py"),
             "--binary", ctx.binary or str(ROOT / "sofuu")],
        timeout=180, runtime=True)))
    specs.append(("check", dict(
        cid="t1-desktop-native", name="desktop native shell check",
        cmd=["make", "desktop-native-check"], timeout=1800)))
    specs.append(("fn", boundary_matrix_check, "t1-boundary-matrix",
                  "boundary-v1 recovery matrix + SOFUU_FAULT_INJECT"))
    return specs


def boundary_matrix_check(ctx):
    cid = "t1-boundary-matrix"
    name = "boundary-v1 recovery matrix + SOFUU_FAULT_INJECT"
    if os.name != "posix":
        return blocked_check(cid, name, 1, "posix_prerequisite", "needs Unix sockets and process groups")
    if not ctx.binary or not os.path.isfile(ctx.binary):
        return blocked_check(cid, name, 1, "binary_not_built", "build a lean sofuu CLI")
    return cmd_check(ctx, cid, name, 1, [
        sys.executable, "scripts/gate_hardening_h2.py", "--binary", ctx.binary,
        "--only", "fault", "--out", str(ctx.log_dir / "boundary-matrix.json"),
    ], timeout=180, runtime=True)


def dx_cli_check(ctx):
    script = ROOT / "tests" / "dx_cli_e2e.sh"
    if not script.exists():
        return blocked_check("t1-dx-cli-e2e", "DX CLI end-to-end suite", 1,
                             "local_tests_corpus_absent",
                             "tests/ is gitignored — a clean checkout has no dx_cli_e2e.sh")
    # The suite drives loopback fixture servers; SOFUU_ALLOW_LOOPBACK=1 is its
    # documented requirement (Makefile test-rust comment), never a bypass.
    return cmd_check(ctx, "t1-dx-cli-e2e", "DX CLI end-to-end suite", 1,
                     ["bash", "tests/dx_cli_e2e.sh"], timeout=900, runtime=True,
                     env_extra={"SOFUU_BIN": ctx.binary or str(ROOT / "sofuu")},
                     parse=parse_dx)


def contract_check(ctx):
    bin_path = ctx.binary or str(ROOT / "sofuu")
    env_extra = {"SOFUU_BIN": bin_path, "ALLOW_BLOCKED": "1"}
    lib = ""
    for cand in ("dist/libsofuu.dylib", "dist/libsofuu.so"):
        if (ROOT / cand).exists():
            lib = cand
            break
    if lib:
        env_extra["CONTRACT_LIBSOFUU"] = lib
    return cmd_check(ctx, "t1-contract", "contract conformance matrix", 1,
                     ["bash", "scripts/contract/run_contract_tests.sh"], timeout=1800,
                     runtime=True, env_extra=env_extra, parse=parse_contract)


def ui_v2_host_check(ctx):
    script = ROOT / "scripts" / "check_ui_v2_host.sh"
    if not script.exists():
        return blocked_check("t1-ui-v2-host", "UI v2 host check", 1,
                             "script_missing", "scripts/check_ui_v2_host.sh is absent")
    return cmd_check(ctx, "t1-ui-v2-host", "UI v2 host check", 1,
                     ["bash", "scripts/check_ui_v2_host.sh"], timeout=1200,
                     env_extra={"SOFUU_BIN": ctx.binary or str(ROOT / "sofuu")})


def pqc_tls_check(ctx):
    cid = "t1-pqc-tls"
    name = "strict hybrid TLS fallback"
    env_bin = os.environ.get("SOFUU_GATE_PQC_BIN")
    if env_bin:
        binary = pathlib.Path(env_bin)
    else:
        cand_pqc = ROOT / "dist" / "sofuu-pqc"
        cand_ent = ROOT / "dist" / "sofuu-enterprise"
        binary = cand_pqc if cand_pqc.is_file() else cand_ent
    if not binary.is_file():
        return blocked_check(cid, name, 1, "pqc_build_missing",
                             "run make release-pqc or make release-enterprise, or set SOFUU_GATE_PQC_BIN")
    cmd = [sys.executable, str(ROOT / "scripts" / "check_pqc_tls.py"),
           "--pqc-binary", str(binary),
           "--openssl", os.environ.get("SOFUU_GATE_OPENSSL", "openssl")]
    if ctx.binary and pathlib.Path(ctx.binary).resolve() != binary.resolve():
        cmd += ["--lean-binary", ctx.binary]
    return cmd_check(ctx, cid, name, 1, cmd, timeout=90, runtime=True)


# ── Tier 2 — runtime/resource invariants I1–I6 ──────────────────────────────


def tier2_checks(ctx):
    return [
        ("fn", lambda ctx: tier2_run(ctx, "system"), "t2-runtime-system",
         "Tier 2 runtime invariants I1–I6 (system allocator)"),
        ("fn", lambda ctx: tier2_run(ctx, "metered"), "t2-runtime-metered",
         "Tier 2 runtime invariants I1–I6 (metered allocator)"),
        ("fn", ui_contract_run, "t2-ui-contract",
         "UI contract matrix (5 profiles × DPR × IME, headless)"),
    ]


def tier2_run(ctx, mode):
    cid = "t2-runtime-" + mode
    name = "Tier 2 runtime invariants I1–I6 (" + mode + " allocator)"
    script = ROOT / "scripts" / "gate_tier2_runtime.py"
    if not script.exists():
        return blocked_check(cid, name, 2,
                             "tier2_harness_missing",
                             "scripts/gate_tier2_runtime.py is not installed")
    if not ctx.binary:
        return blocked_check(cid, name, 2,
                             "binary_not_built", "no sofuu binary — run `make`")
    report_path = ctx.tmp / (cid + ".json")
    cmd = [sys.executable, str(script), "--binary", ctx.binary,
           "--out", str(report_path), "--json"]
    baseline = ROOT / "scripts" / "gate-baseline.json"
    if baseline.exists():
        cmd += ["--baseline", str(baseline)]
    env = ctx.base_env(runtime=True)
    env["SOFUU_ALLOC_MODE"] = mode
    rc, out, timed_out = exec_cmd(cmd, env, 3600)
    log = write_log(ctx, cid, out)
    if timed_out:
        return dict(id=cid, name=name,
                    tier=2, status=FAIL, reason="timeout after 3600s",
                    detail=tail(out), duration_ms=3600000, command=cmd, log=log)
    try:
        doc = json.loads(report_path.read_text())
    except Exception as exc:  # noqa: BLE001 — harness crash is a gate failure
        return dict(id=cid, name=name,
                    tier=2, status=FAIL,
                    reason="tier2 harness produced no readable report (%s)" % exc,
                    detail=tail(out, 12), duration_ms=0, command=cmd, log=log)
    subs = []
    for ch in doc.get("checks", []):
        subs.append(dict(
            id=ch.get("id", "t2-unknown") + "-" + mode,
            name=ch.get("name", "tier2 scenario") + " (" + mode + " allocator)",
            tier=2,
            status=ch.get("status", FAIL),
            reason=ch.get("reason", ""),
            detail=ch.get("detail", ""),
            duration_ms=ch.get("duration_ms", 0),
            command=ch.get("command", []),
            log=log,
        ))
    if not subs:
        subs.append(dict(id=cid, name=name,
                         tier=2, status=FAIL, reason="tier2 report had no checks",
                         detail=tail(out, 8), duration_ms=0, command=cmd, log=log))
    return subs


def ui_contract_run(ctx):
    """EMU-REL-4: cross-profile headless sofuu-emu verification matrix."""
    cid = "t2-ui-contract"
    name = "UI contract matrix (5 profiles × DPR × IME, headless)"
    script = ROOT / "scripts" / "gate_ui_contract.py"
    if not script.exists():
        return blocked_check(cid, name, 2, "ui_contract_harness_missing",
                              "scripts/gate_ui_contract.py is not installed")
    emu = ""
    if ctx.binary:
        cand = pathlib.Path(ctx.binary).resolve().parent / "sofuu-emu"
        if cand.exists():
            emu = str(cand)
    if not emu and (ROOT / "sofuu-emu").exists():
        emu = str(ROOT / "sofuu-emu")
    if not emu:
        return blocked_check(cid, name, 2, "emu_binary_missing",
                              "sofuu-emu is not built — run `make`")
    report_path = ctx.tmp / "ui-contract-report.json"
    cmd = [sys.executable, str(script), "--emu", emu, "--out", str(report_path), "--json"]
    rc, out, timed_out = exec_cmd(cmd, ctx.base_env(runtime=True), 1800)
    log = write_log(ctx, cid, out)
    if timed_out:
        return dict(id=cid, name=name, tier=2, status=FAIL,
                    reason="timeout after 1800s", detail=tail(out),
                    duration_ms=1800000, command=cmd, log=log)
    try:
        doc = json.loads(report_path.read_text())
    except Exception as exc:  # noqa: BLE001 — harness crash is a gate failure
        return dict(id=cid, name=name, tier=2, status=FAIL,
                    reason="ui contract harness produced no readable report (%s)" % exc,
                    detail=tail(out, 12), duration_ms=0, command=cmd, log=log)
    subs = []
    for ch in doc.get("checks", []):
        subs.append(dict(
            id=ch.get("id", "t2-ui-unknown"),
            name="ui contract %s" % ch.get("id", "case"),
            tier=2,
            status=ch.get("status", FAIL),
            reason=ch.get("reason", ""),
            detail=ch.get("reason", ""),
            duration_ms=ch.get("duration_ms", 0),
            command=[emu, "render", "--strict"],
            log=log,
        ))
    if not subs:
        subs.append(dict(id=cid, name=name, tier=2, status=FAIL,
                         reason="ui contract report had no checks",
                         detail=tail(out, 8), duration_ms=0, command=cmd, log=log))
    return subs


# ── Tier 3 — deep, sanitizer, real-world & cross-OS ─────────────────────────


def tier3_checks(ctx):
    specs = []
    bin_path = ctx.binary or str(ROOT / "sofuu")

    specs.append(("check", dict(
        cid="t3-whole-system-lifecycle", name="whole-system lifecycle gate (strict)",
        cmd=["python3", "scripts/bench/whole_system_lifecycle_gate.py", "--strict"],
        timeout=3600)))
    specs.append(("fn", real_world_checks, "t3-real-world-gates", "real-world reliability gates"))
    specs.append(("check", dict(
        cid="t3-allocator-retention", name="allocator retention gate",
        cmd=["python3", "scripts/bench/allocator_retention.py",
             "--binary", bin_path], timeout=1800)))
    specs.append(("check", dict(
        cid="t3-stability-gates", name="stability gates (all regimes)",
        cmd=["python3", "scripts/bench/stability_gates.py", "--mode", "all",
             "--bin", bin_path, "--runs", "30", "--idle-seconds", "60",
             "--turns", "1000"], timeout=3600)))
    specs.append(("check", dict(
        cid="t3-endurance", name="1000-turn sawtooth endurance workload",
        cmd=[bin_path, "run", "scripts/bench/endurance_1000.js"], timeout=1800,
        runtime=True)))
    specs.append(("check", dict(
        cid="t3-sdk-verify", name="SDK / C-ABI integration gate",
        cmd=["bash", "scripts/sdk_verify.sh", "--binary", bin_path, "--capi"],
        timeout=900)))
    specs.append(("check", dict(
        cid="t3-ui-gates", name="embedded UI gates (goldens tracked)",
        cmd=["make", "ui-gates"], timeout=3600)))
    specs.append(("fn", asan_check, "t3-asan", "ASan / TSan sanitizer suite"))
    specs.append(("fn", fuzz_check, "t3-fuzz-simd", "cargo-fuzz SIMD bridge"))
    specs.append(("fn", wasm_fuzz_check, "t3-fuzz-wasm", "WASM plugin ASan fuzz"))
    specs.append(("fn", cross_os_ci_check, "t3-cross-os-ci", "cross-OS CI matrix"))
    return specs


def real_world_checks(ctx):
    bin_path = ctx.binary or str(ROOT / "sofuu")
    rc, out, timed_out = exec_cmd(
        ["python3", "scripts/bench/real_world_gates.py", "--binary", bin_path, "--json"],
        ctx.base_env(runtime=True), 2400)
    log = write_log(ctx, "t3-real-world-gates", out)
    if timed_out:
        return dict(id="t3-real-world-gates", name="real-world reliability gates",
                    tier=3, status=FAIL, reason="timeout",
                    detail=tail(out), duration_ms=0,
                    command=["real_world_gates.py"], log=log)
    doc = None
    try:
        start = out.find("{")
        doc = json.loads(out[start:]) if start >= 0 else None
    except Exception:  # noqa: BLE001
        doc = None
    if not doc or "gates" not in doc:
        return dict(id="t3-real-world-gates", name="real-world reliability gates",
                    tier=3, status=FAIL, reason="no JSON report (exit %d)" % rc,
                    detail=tail(out), duration_ms=0,
                    command=["real_world_gates.py"], log=log)
    subs = []
    for g in doc["gates"]:
        name = "t3-rw-%s" % g.get("name", "gate")
        st = g.get("status", FAIL)
        if st == "SKIP":
            status, reason = BLOCKED, g.get("note", "blocked prerequisite")
        elif st == "PASS":
            status, reason = PASS, ""
        else:
            status, reason = FAIL, g.get("note", "failed")
        subs.append(dict(
            id=name, name="real-world: %s" % g.get("name", "gate"), tier=3,
            status=status, reason=reason,
            detail=(g.get("note", "") or ""),
            duration_ms=int((g.get("seconds") or 0) * 1000),
            command=[], log=log))
    return subs


def asan_check(ctx):
    if platform.system() == "Darwin":
        return blocked_check("t3-asan", "ASan / TSan sanitizer suite", 3,
                             "asan_needs_linux_runner",
                             "macOS cannot inject the ASan runtime into rustc proc macros; run .github/workflows/asan.yml on Linux")
    return cmd_check(ctx, "t3-asan", "ASan / TSan sanitizer suite", 3,
                     ["make", "asan"], timeout=2400)


def fuzz_check(ctx):
    probe = subprocess.run(["cargo", "+nightly", "fuzz", "--version"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        return blocked_check("t3-fuzz-simd", "cargo-fuzz SIMD bridge", 3,
                             "cargo_fuzz_not_installed",
                             "cargo install cargo-fuzz (nightly) to run the fuzz gate")
    return cmd_check(ctx, "t3-fuzz-simd", "cargo-fuzz SIMD bridge", 3,
                     ["cargo", "+nightly", "fuzz", "run", "--fuzz-dir", "crates/fuzz",
                      "fuzz_simd_bridge", "--", "-max_total_time=30", "-max_len=64"],
                     timeout=600)


def wasm_fuzz_check(ctx):
    cid = "t3-fuzz-wasm"
    name = "WASM plugin ASan fuzz"
    probe = subprocess.run(["cargo", "+nightly", "fuzz", "--version"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        return blocked_check(cid, name, 3, "cargo_fuzz_not_installed",
                             "cargo install cargo-fuzz (nightly) to run the fuzz gate")
    corpus = ctx.tmp / "wasm-corpus"
    corpus.mkdir(exist_ok=True)
    return cmd_check(ctx, cid, name, 3,
                     ["cargo", "+nightly", "fuzz", "run", "--fuzz-dir", "crates/fuzz",
                      "--sanitizer", "address", "wasm_plugin", str(corpus), "--",
                      "-max_total_time=600", "-max_len=4096", "-rss_limit_mb=1800"],
                     timeout=2400)


def cross_os_ci_check(ctx):
    """Report honestly which OS runners the gate workflow declares."""
    wf_dir = ROOT / ".github" / "workflows"
    text = ""
    for path in sorted(wf_dir.glob("*.yml")) if wf_dir.exists() else []:
        if "sofuu_gate" in path.read_text(errors="replace") or "gate" in path.name:
            text += path.read_text(errors="replace")
            text += "\n"
    if not text:
        return blocked_check("t3-cross-os-ci", "cross-OS CI matrix", 3,
                             "no_gate_workflow",
                             "no .github/workflows gate definition runs scripts/sofuu_gate.py")
    wanted = {
        "macos-arm64": r"macos-(13|14|15|latest)",
        "linux-x86_64": r"ubuntu-24\.04(?!-arm)",
        "linux-arm64": r"ubuntu-24\.04-arm",
        "windows-x86_64": r"windows-(latest|2022)",
    }
    missing = [name for name, pat in wanted.items() if not re.search(pat, text)]
    # macOS-latest is arm64 on GitHub-hosted runners (documented in ci.yml).
    present = [name for name in wanted if name not in missing]
    if missing:
        return dict(id="t3-cross-os-ci", name="cross-OS CI matrix", tier=3,
                    status=BLOCKED, reason="no_runner:%s" % ",".join(missing),
                    detail="present: %s; missing runners: %s" % (", ".join(present), ", ".join(missing)),
                    duration_ms=0, command=[], log="")
    return dict(id="t3-cross-os-ci", name="cross-OS CI matrix", tier=3,
                status=PASS, reason="",
                detail="runners declared: " + ", ".join(present),
                duration_ms=0, command=[], log="")


# ── runner ──────────────────────────────────────────────────────────────────


TIER_BUILDERS = {0: tier0_checks, 1: tier1_checks, 2: tier2_checks, 3: tier3_checks}


def build_specs(ctx):
    """Normalize every tier manifest entry to a spec dict with a `cid`."""
    specs = []
    for tier in ctx.tiers:
        for entry in TIER_BUILDERS[tier](ctx):
            kind = entry[0]
            if kind == "check":
                d = dict(entry[1])
                d.setdefault("tier", tier)
                specs.append(d)
            elif kind == "blocked":
                cid, name, t, reason, detail = entry[1]
                specs.append({"cid": cid, "name": name, "tier": t,
                              "blocked": (reason, detail)})
            elif kind == "fn":
                fn = entry[1]
                cid = entry[2] if len(entry) > 2 else fn.__name__
                name = entry[3] if len(entry) > 3 else fn.__name__
                specs.append({"cid": cid, "name": name, "tier": tier, "fn": fn})
            else:
                raise SystemExit("sofuu_gate: unknown spec kind %r" % (kind,))
    return specs


def run_one(ctx, item):
    """Execute one spec; returns a list of result dicts (one per sub-check)."""
    if "blocked" in item:
        reason, detail = item["blocked"]
        return [blocked_check(item["cid"], item["name"], item["tier"], reason, detail)]
    if "fn" in item:
        started = time.time()
        try:
            nested = item["fn"](ctx)
        except Exception as exc:  # noqa: BLE001 — a crashing check is a failure
            return [dict(id=item["cid"], name=item["name"], tier=item["tier"],
                         status=FAIL, reason="%s: %s" % (type(exc).__name__, exc),
                         detail="", duration_ms=int((time.time() - started) * 1000),
                         command=[], log="")]
        produced = nested if isinstance(nested, list) else [nested]
        for r in produced:
            r.setdefault("id", item["cid"])
            r.setdefault("name", item["name"])
            r.setdefault("tier", item["tier"])
            r.setdefault("reason", "")
            r.setdefault("detail", "")
            r.setdefault("command", [])
            r.setdefault("log", "")
            r.setdefault("duration_ms", int((time.time() - started) * 1000))
        return produced
    return [cmd_check(ctx, item["cid"], item["name"], item["tier"], item["cmd"],
                      timeout=item.get("timeout", 900),
                      runtime=item.get("runtime", False),
                      env_extra=item.get("env_extra"),
                      parse=item.get("parse"),
                      missing=item.get("missing"))]


def print_check(r):
    icons = {PASS: "\033[32m✓ PASS\033[0m", FAIL: "\033[31m✗ FAIL\033[0m",
             BLOCKED: "\033[33m• BLOCK\033[0m"}
    detail = r.get("detail", "")
    if not isinstance(detail, str):
        detail = json.dumps(detail, sort_keys=True)
    note = r.get("reason") or (detail.splitlines() or [""])[0]
    print("  %s  %-28s %6.1fs  %s" % (
        icons.get(r["status"], r["status"]), r["id"],
        r.get("duration_ms", 0) / 1000.0, (note or "")[:160]))


def main(argv):
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--tier", default="0",
                    help="0|1|2|3|all|fast|gate|full or comma list (default 0)")
    ap.add_argument("--only", default="", help="comma-separated check-id prefixes")
    ap.add_argument("--out", default="", help="receipt path (default docs/plans/receipts/gate-<tier>-<stamp>.json)")
    ap.add_argument("--binary", default="", help="sofuu binary under test")
    ap.add_argument("--strict", action="store_true",
                    help="FAIL exits 1; BLOCKED exits 2")
    ap.add_argument("--require-no-blocked", action="store_true",
                    help="BLOCKED exits 2")
    ap.add_argument("--list", action="store_true", help="print the check manifest and exit")
    ap.add_argument("--keep", action="store_true", help="keep the isolated temp root")
    args = ap.parse_args(argv)

    tiers = parse_tiers(args.tier)
    binary = find_binary(args.binary)
    now = utc_now()
    run_stamp = stamp(now)
    tmp = tempfile.mkdtemp(prefix="sofuu-gate-")
    ctx = Ctx(args, tiers, tmp, run_stamp, binary)

    started = time.time()
    failures = []
    checks = []
    try:
        specs = build_specs(ctx)
        if args.only:
            prefixes = tuple(p.strip() for p in args.only.split(",") if p.strip())
            specs = [item for item in specs if item["cid"].startswith(prefixes)]
        if args.list:
            for item in specs:
                print("%-28s tier %s  %s" % (item["cid"], item["tier"], item["name"]))
            return 0

        tier_label = "-".join(str(t) for t in tiers)
        print("=== Sofuu Gate — tier %s — %s ===" % (tier_label, iso(now)))
        print("    binary: %s" % (binary or "(none)"))
        print("    root  : %s" % tmp)
        print("")

        for item in specs:
            produced = run_one(ctx, item)
            if isinstance(produced, dict):
                produced = [produced]
            for r in produced:
                checks.append(r)
                print_check(r)
                if r["status"] == FAIL:
                    failures.append(r)
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print("\nscratch kept: %s" % tmp)

    finished = time.time()
    totals = {
        "pass": sum(1 for c in checks if c["status"] == PASS),
        "fail": sum(1 for c in checks if c["status"] == FAIL),
        "blocked": sum(1 for c in checks if c["status"] == BLOCKED),
        "total": len(checks),
    }
    verdict = FAIL if totals["fail"] else (BLOCKED if totals["blocked"] else PASS)

    tier_label = "-".join(str(t) for t in tiers)
    out = args.out
    if not out:
        RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
        out = str(RECEIPTS_DIR / ("gate-%s-%s.json" % (tier_label, run_stamp)))

    receipt = {
        "schema": "sofuu-gate-receipt-v1",
        "tool": "scripts/sofuu_gate.py",
        "tiers": tiers,
        "started_at": iso(now),
        "finished_at": iso(utc_now()),
        "duration_ms": int((finished - started) * 1000),
        "host": {
            "system": platform.system(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "binary": {
            "path": binary,
            "size": os.path.getsize(binary) if binary and os.path.exists(binary) else 0,
            "sha256": sha256_of(binary) if binary else "",
        },
        "totals": totals,
        "verdict": verdict,
        "checks": checks,
    }
    try:
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out).write_text(json.dumps(receipt, indent=2) + "\n")
    except OSError as exc:
        print("sofuu_gate: cannot write receipt %s: %s" % (out, exc), file=sys.stderr)

    print("")
    print("  totals: %d PASS · %d FAIL · %d BLOCKED (%.1fs)" % (
        totals["pass"], totals["fail"], totals["blocked"], finished - started))
    if failures:
        print("  failures:")
        for r in failures:
            print("    - %s: %s" % (r["id"], r.get("reason", "")[:200]))
    if totals["blocked"]:
        print("  blocked (a coverage gap, never a pass):")
        for r in checks:
            if r["status"] == BLOCKED:
                print("    - %s: %s" % (r["id"], r.get("reason", "")[:200]))
    print("  receipt: %s" % out)
    print("  verdict: %s" % verdict)

    if totals["fail"]:
        return 1
    if totals["blocked"] and (args.require_no_blocked or args.strict):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
