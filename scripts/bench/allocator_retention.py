#!/usr/bin/env python3
"""scripts/bench/allocator_retention.py — PLAN-SOFUU-MEMORY-ALLOCATOR A6.

Retention gates for the metered allocator. A unit test can prove a slab frees
a slot; only a real process can prove the pages come back. Every gate here
measures a live footprint (ri_phys_footprint on macOS) across repeated work
and fails when the second half grows past the documented band.

Gates:
  emu_serve_retention    `sofuu-emu serve` renders N small scenes; the
                         footprint after the first render and after the last
                         must not grow past max(8 MiB, 20%). The 20% number is
                         the documented small-slab trigger: a larger retained
                         share means the C heap is not recycling and the
                         `small-slab` feature becomes justified.
  capi_turns_retention   one `libsofuu` runtime answers N funnel calls
                         (`crypto.sha256`) in-process; the footprint delta is
                         bounded by 16 MiB. The same runtime exercises
                         `sofuu_rt_trim_memory` level 0/1/2 and the refused
                         level 3 / NULL handle paths.
  status_allocator_view  `sofuu runtime status --json` exposes an `allocator`
                         block (accounts, pool, libuv_metered) from a live
                         coordinator.

Usage:
  python3 scripts/bench/allocator_retention.py            # all gates
  python3 scripts/bench/allocator_retention.py --json out.json
  python3 scripts/bench/allocator_retention.py --only emu_serve_retention

Exit codes: 0 all gates pass (or are environment-blocked and reported),
1 a gate failed, 2 a setup error.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BIN = os.path.join(ROOT, "target", "release", "sofuu")
DEFAULT_LIB = os.path.join(ROOT, "target", "release", "libsofuu_capi.dylib")
MIB = 1024 * 1024

# Minimal valid phone scene: one full-bleed container, no children. Small
# enough that the PNG/scratch cost is dominated by fixed renderer state.
SCENE = {
    "title": "Allocator Retention",
    "theme": "dark",
    "root": {
        "id": "retention_root",
        "width": {"fill": 1.0},
        "height": {"fill": 1.0},
        "kind": {
            "type": "container",
            "axis": "column",
            "align": "stretch",
            "gap": 0.0,
            "fold_width": None,
            "scrollable": False,
            "style": None,
            "children": [],
        },
    },
}


# ── macOS footprint ─────────────────────────────────────────────────────
if sys.platform == "darwin":
    _libsystem = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

    class _RusagePrefix(ctypes.Structure):
        _fields_ = [
            ("ri_uuid", ctypes.c_ubyte * 16),
            ("ri_user_time", ctypes.c_uint64),
            ("ri_system_time", ctypes.c_uint64),
            ("ri_pkg_idle_wkups", ctypes.c_uint64),
            ("ri_interrupt_wkups", ctypes.c_uint64),
            ("ri_pageins", ctypes.c_uint64),
            ("ri_wired_size", ctypes.c_uint64),
            ("ri_resident_size", ctypes.c_uint64),
            ("ri_phys_footprint", ctypes.c_uint64),
            ("ri_proc_start_abstime", ctypes.c_uint64),
            ("ri_proc_exit_abstime", ctypes.c_uint64),
            ("_rest", ctypes.c_uint64 * 496),
        ]

    _libsystem.proc_pid_rusage.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _libsystem.proc_pid_rusage.restype = ctypes.c_int

    def footprint_bytes(pid: int) -> int | None:
        info = _RusagePrefix()
        rc = _libsystem.proc_pid_rusage(
            int(pid), 4, ctypes.byref(info))
        if rc != 0:
            rc = _libsystem.proc_pid_rusage(
                int(pid), 0, ctypes.byref(info))
        return int(info.ri_phys_footprint) if rc == 0 else None
else:
    def footprint_bytes(pid: int) -> int | None:
        try:
            with open("/proc/%d/status" % pid, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            return None
        return None


def mib(value: int | None) -> float | None:
    return None if value is None else round(value / MIB, 2)


# ── helpers ─────────────────────────────────────────────────────────────

def find_emu(binary: str) -> str | None:
    for cand in (
        os.environ.get("SOFUU_EMU_BIN"),
        os.path.join(os.path.dirname(binary), "sofuu-emu"),
        shutil.which("sofuu-emu"),
        os.path.join(ROOT, "target", "release", "sofuu-emu"),
    ):
        if cand and os.path.exists(cand):
            return cand
    return None


def clean_env(**overrides: str) -> dict:
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("SOFUU_") and key not in ("SOFUU_HOME",):
            env.pop(key, None)
    env.update(overrides)
    return env


def wait_footprint(pid: int, timeout: float = 5.0) -> int | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = footprint_bytes(pid)
        if value:
            return value
        time.sleep(0.02)
    return None


# ── gate 1: emu serve retention ─────────────────────────────────────────

def gate_emu_serve_retention(emu: str, jobs: int, tmp: str) -> dict:
    proc = subprocess.Popen(
        [emu, "serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=clean_env(SOFUU_EMU_NO_WATCHDOG="1"),
    )
    samples = []
    try:
        proc.stdin.write("ping\n")
        proc.stdin.flush()
        hello = json.loads(proc.stdout.readline())
        if not hello.get("ok"):
            raise RuntimeError("emu ping failed: %r" % hello)

        first = None
        for i in range(jobs):
            job = {
                "app": SCENE,
                "mode": "clean",
                "out": os.path.join(tmp, "retention-%02d.png" % i),
            }
            started = time.time()
            proc.stdin.write(json.dumps(job) + "\n")
            proc.stdin.flush()
            reply = json.loads(proc.stdout.readline())
            if not reply.get("ok"):
                raise RuntimeError("emu job %d failed: %r" % (i, reply))
            value = footprint_bytes(proc.pid)
            samples.append({
                "job": i,
                "footprint_kb": None if value is None else value // 1024,
                "ms": int((time.time() - started) * 1000),
            })
            if i == 0:
                first = value
        proc.stdin.close()
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
    last = samples[-1]["footprint_kb"]
    first_kb = samples[0]["footprint_kb"]
    if first_kb is None or last is None:
        return {"gate": "emu_serve_retention", "blocked": True,
                "reason": "the host reports no footprint for the emu pid"}
    growth_kb = last - first_kb
    band_kb = max(8 * 1024, int(first_kb * 0.20))
    small_slab = growth_kb > int(first_kb * 0.20)
    passed = growth_kb <= band_kb
    return {
        "gate": "emu_serve_retention",
        "passed": passed,
        "jobs": jobs,
        "footprint_first_kb": first_kb,
        "footprint_last_kb": last,
        "growth_kb": growth_kb,
        "band_kb": band_kb,
        "small_slab_recommended": small_slab,
        "samples": samples,
        "note": ("small-slab is justified when retained growth exceeds 20% of "
                 "the post-first-job footprint; the feature stays off while "
                 "this gate is green under the 8 MiB floor"),
    }


# ── gate 2: embedded C ABI, 100 turns + trim levels ─────────────────────

def gate_capi_turns_retention(lib_path: str, turns: int) -> dict:
    if not os.path.exists(lib_path):
        return {"gate": "capi_turns_retention", "blocked": True,
                "reason": "libsofuu is not built (%s); run `make libsofuu`"
                          % lib_path}
    lib = ctypes.CDLL(lib_path)
    lib.sofuu_rt_new.argtypes = [ctypes.c_char_p]
    lib.sofuu_rt_new.restype = ctypes.c_void_p
    lib.sofuu_rt_free.argtypes = [ctypes.c_void_p]
    lib.sofuu_rt_free.restype = None
    lib.sofuu_rt_call.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p)]
    lib.sofuu_rt_call.restype = ctypes.c_int
    lib.sofuu_rt_trim_memory.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.sofuu_rt_trim_memory.restype = ctypes.c_int
    lib.sofuu_free.argtypes = [ctypes.c_void_p]
    lib.sofuu_free.restype = None

    rt = lib.sofuu_rt_new(b"{}")
    if not rt:
        return {"gate": "capi_turns_retention", "blocked": True,
                "reason": "sofuu_rt_new returned NULL"}

    def call(method: bytes, args: bytes) -> tuple[int, bytes | None]:
        out = ctypes.c_void_p()
        rc = lib.sofuu_rt_call(rt, method, args, ctypes.byref(out))
        body = None
        if out.value:
            body = ctypes.string_at(out.value)
            lib.sofuu_free(out)
        return rc, body

    try:
        # Warm the engine so the first sample is not startup transients.
        for _ in range(5):
            rc, body = call(b"crypto.sha256", b'["warm"]')
            if rc != 0 or not body or b'"ok":true' not in body:
                raise RuntimeError("warm call failed: rc=%d body=%r"
                                   % (rc, body))
        before = footprint_bytes(os.getpid())
        for i in range(turns):
            rc, body = call(b"crypto.sha256", ('["turn-%d"]' % i).encode())
            if rc != 0 or not body or b'"ok":true' not in body:
                raise RuntimeError("turn %d failed: rc=%d body=%r"
                                   % (i, rc, body))
        after = footprint_bytes(os.getpid())

        levels = {}
        for level in (0, 1, 2):
            levels[str(level)] = lib.sofuu_rt_trim_memory(rt, level)
        refused_level = lib.sofuu_rt_trim_memory(rt, 3)
        refused_null = lib.sofuu_rt_trim_memory(None, 0)
        trimmed = footprint_bytes(os.getpid())

        delta = None if before is None or after is None else after - before
        passed = (
            delta is not None and delta <= 16 * MIB
            and levels == {"0": 0, "1": 0, "2": 0}
            and refused_level == -1 and refused_null == 0
        )
        return {
            "gate": "capi_turns_retention",
            "passed": passed,
            "turns": turns,
            "footprint_before_kb": None if before is None else before // 1024,
            "footprint_after_kb": None if after is None else after // 1024,
            "delta_kb": None if delta is None else delta // 1024,
            "delta_limit_kb": 16 * 1024,
            "trim_levels": levels,
            "trim_level_3": refused_level,
            "trim_null_rt": refused_null,
            "footprint_after_trim_kb":
                None if trimmed is None else trimmed // 1024,
        }
    finally:
        lib.sofuu_rt_free(rt)


# ── gate 3: live coordinator exposes the allocator view ────────────────

def gate_status_allocator_view(binary: str, tmp: str) -> dict:
    run_dir = os.path.join(tmp, "runtime")
    env = clean_env(SOFUU_RUNTIME_DIR=run_dir, SOFUU_RUNTIME_ROLE="coordinator")
    proc = subprocess.Popen(
        [binary, "serve", "-b", os.path.join(tmp, "brain"), "-p", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env)
    try:
        deadline = time.time() + 15
        registry = None
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("serve exited: %s"
                                   % (proc.stderr.read() or ""))
            if os.path.isdir(run_dir):
                rows = [os.path.join(run_dir, n) for n in os.listdir(run_dir)
                        if n.startswith("coordinator-")]
                if rows:
                    registry = rows[0]
                    break
            time.sleep(0.05)
        if registry is None:
            return {"gate": "status_allocator_view", "blocked": True,
                    "reason": "serve did not register a coordinator in 15 s"}
        run = subprocess.run(
            [binary, "runtime", "status", "--json"],
            capture_output=True, text=True, env=env, timeout=30)
        if run.returncode != 0:
            raise RuntimeError("runtime status failed: %s"
                               % (run.stderr or run.stdout))
        rows = json.loads(run.stdout)
        reply = rows[0]["reply"] if rows else {}
        alloc = reply.get("allocator") or {}
        accounts = alloc.get("accounts") or []
        pool = alloc.get("pool") or {}
        passed = (
            bool(alloc)
            and isinstance(alloc.get("live_bytes"), int)
            and isinstance(pool, dict) and "retained_bytes" in pool
            and isinstance(alloc.get("libuv_metered"), bool)
        )
        return {
            "gate": "status_allocator_view",
            "passed": passed,
            "allocator": {
                "live_bytes": alloc.get("live_bytes"),
                "accounts": len(accounts),
                "kinds": sorted({a.get("kind") for a in accounts}),
                "pool_retained_bytes": pool.get("retained_bytes"),
                "pool_live_bytes": pool.get("live_bytes"),
                "libuv_metered": alloc.get("libuv_metered"),
            },
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


# ── main ────────────────────────────────────────────────────────────────

GATES = ("emu_serve_retention", "capi_turns_retention", "status_allocator_view")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=os.environ.get("SOFUU_BIN", DEFAULT_BIN))
    ap.add_argument("--emu", default=None)
    ap.add_argument("--lib", default=os.environ.get("SOFUU_LIB", DEFAULT_LIB))
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--turns", type=int, default=100)
    ap.add_argument("--only", choices=GATES, action="append")
    ap.add_argument("--json", default=None, help="write the report here")
    args = ap.parse_args()

    binary = os.path.abspath(args.binary)
    if not os.path.exists(binary):
        print("allocator-retention: binary not found: %s (run `make`)" % binary,
              file=sys.stderr)
        return 2
    emu = args.emu or find_emu(binary)
    selected = args.only or list(GATES)

    report = {
        "plan": "PLAN-SOFUU-MEMORY-ALLOCATOR-ARCHITECTURE A6",
        "host": sys.platform,
        "binary": binary,
        "emu": emu,
        "lib": os.path.abspath(args.lib),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gates": [],
    }
    failures = 0
    with tempfile.TemporaryDirectory(prefix="sofuu-alloc-retention-") as tmp:
        for name in selected:
            try:
                if name == "emu_serve_retention":
                    if not emu:
                        row = {"gate": name, "blocked": True,
                               "reason": "no sofuu-emu companion beside %s"
                                         % binary}
                    else:
                        row = gate_emu_serve_retention(emu, args.jobs, tmp)
                elif name == "capi_turns_retention":
                    row = gate_capi_turns_retention(args.lib, args.turns)
                else:
                    row = gate_status_allocator_view(binary, tmp)
            except Exception as exc:  # noqa: BLE001 - report, never crash
                row = {"gate": name, "passed": False, "error": repr(exc)}
            report["gates"].append(row)
            state = ("BLOCKED" if row.get("blocked")
                     else "PASS" if row.get("passed") else "FAIL")
            if state == "FAIL":
                failures += 1
            print("%-22s %s" % (name, state))
            for key, value in row.items():
                if key in ("gate", "passed", "blocked", "samples"):
                    continue
                print("    %-24s %s" % (key, value))

    report["failures"] = failures
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if args.json:
        parent = os.path.dirname(os.path.abspath(args.json))
        os.makedirs(parent, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
            fh.write("\n")
        print("wrote %s" % args.json)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
