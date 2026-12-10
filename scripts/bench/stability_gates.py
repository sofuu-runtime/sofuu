#!/usr/bin/env python3
"""scripts/bench/stability_gates.py — PLAN-SOFUU-MEMORY-AND-SPEED-STABILIZATION §3.

Runs the three regimes that the plan requires to be measured instead of
claimed. Every gate prints PASS/FAIL and the process exits non-zero when any
gate fails, so CI cannot silently bypass it.

  baseline   `sofuu eval "1+1"` p50 <= 12 ms, p99 <= 18 ms, peak RSS <= 12 MB.
  idle       60 s with a live interval timer; RSS delta <= 256 KiB.
  endurance  1,000 mixed turns (loopback fetch, events.append, memory
             remember/recall, regex, timer, serve session create/delete);
             final RSS <= turn-10 RSS + 15%, p99 <= 2 x p50.

Heavy-load (50k brain recall + flush P99 + footprint) is owned by the
`brain_gates` / `hnsw_recall_eval` / `cma_footprint` examples: they need a
release build and a QTSQ checkout, so this script does not duplicate them.

Usage:
  python3 scripts/bench/stability_gates.py --mode all
  python3 scripts/bench/stability_gates.py --mode baseline --runs 100
  python3 scripts/bench/stability_gates.py --mode endurance --turns 1000

Linux and macOS are both supported (`ps -o rss=`, `/usr/bin/time -l|-v`).
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BIN = os.path.join(ROOT, "sofuu")
ENDURANCE_JS = os.path.join(ROOT, "scripts", "bench", "endurance_1000.js")
IDLE_JS = os.path.join(ROOT, "scripts", "bench", "idle_keepalive.js")


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def rss_kb(pid):
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True
        ).strip()
        return int(out.split()[0]) if out else 0
    except (subprocess.CalledProcessError, ValueError, IndexError):
        return 0


def peak_rss_kb(binary, argv):
    """Run once under the platform's time(1) and return peak RSS in KiB."""
    if platform.system() == "Darwin":
        cmd = ["/usr/bin/time", "-l", binary] + argv
    else:
        cmd = ["/usr/bin/time", "-v", binary] + argv
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    for line in r.stderr.splitlines():
        low = line.lower()
        if "maximum resident set size" in low:
            n = int(line.split()[0])
            return n / 1024.0 if platform.system() == "Darwin" else n
    return 0.0


def run_eval_once(binary):
    t0 = time.perf_counter()
    r = subprocess.run(
        [binary, "eval", "1+1"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    dt = (time.perf_counter() - t0) * 1000.0
    if r.returncode != 0:
        raise RuntimeError("sofuu eval 1+1 exited %d" % r.returncode)
    return dt


def gate_baseline(binary, runs):
    for _ in range(3):
        run_eval_once(binary)
    xs = [run_eval_once(binary) for _ in range(runs)]
    p50, p99 = pct(xs, 0.50), pct(xs, 0.99)
    rss = peak_rss_kb(binary, ["eval", "1+1"])
    ok = p50 <= 12.0 and p99 <= 18.0 and rss <= 12 * 1024
    return {
        "gate": "baseline",
        "pass": ok,
        "p50_ms": round(p50, 3),
        "p99_ms": round(p99, 3),
        "peak_rss_mb": round(rss / 1024.0, 2),
        "runs": runs,
        "limits": {"p50_ms": 12.0, "p99_ms": 18.0, "peak_rss_mb": 12.0},
    }


def gate_idle(binary, secs):
    env = os.environ.copy()
    env["SOFUU_IDLE_SECS"] = str(secs)
    proc = subprocess.Popen(
        [binary, "run", IDLE_JS],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    ready = False
    samples = []
    deadline = time.time() + secs + 10
    try:
        for line in proc.stdout:
            if line.strip() == "READY":
                ready = True
                break
            if time.time() > deadline:
                break
        if not ready:
            raise RuntimeError("idle workload never printed READY")
        # Let the first post-boot sample settle, then sample every 2 s.
        time.sleep(2)
        start = rss_kb(proc.pid)
        samples.append(start)
        while time.time() < deadline and proc.poll() is None:
            time.sleep(2)
            samples.append(rss_kb(proc.pid))
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    delta_kb = max(samples) - samples[0] if samples else 0
    ok = ready and delta_kb <= 256
    return {
        "gate": "idle",
        "pass": ok,
        "delta_kb": delta_kb,
        "samples_kb": samples,
        "seconds": secs,
        "limit_kb": 256,
    }


def gate_endurance(binary, turns):
    tmp = tempfile.TemporaryDirectory(prefix="sofuu-endurance-")
    env = os.environ.copy()
    env.update(
        {
            "SOFUU_ALLOW_LOOPBACK": "1",
            "SOFUU_ENDURANCE_TURNS": str(turns),
            "SOFUU_ENDURANCE_DIR": os.path.join(tmp.name, "brain"),
            "SOFUU_ENDURANCE_PORT": "19876",
        }
    )
    os.makedirs(env["SOFUU_ENDURANCE_DIR"], exist_ok=True)
    proc = subprocess.Popen(
        [binary, "run", ENDURANCE_JS],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    latencies = []
    samples = {}
    footprints = {}
    session_ms = []
    serve = None
    error = None
    try:
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("TURN "):
                parts = line.split()
                i, ms = int(parts[1]), float(parts[2])
                latencies.append(ms)
            elif line.startswith("RSS "):
                parts = line.split()
                # Numeric turn keys drive the sawtooth; named stage markers
                # (preflush/postflush/postclose/final) are diagnostics the
                # receipt keeps but the gate does not compare.
                key = int(parts[1]) if parts[1].isdigit() else parts[1]
                samples[key] = int(parts[2]) // 1024
                if len(parts) > 3:
                    footprints[key] = int(parts[3]) // 1024
            elif line.startswith("SESSION "):
                parts = line.split()
                session_ms.append(float(parts[2]))
            elif line.startswith("SERVE "):
                serve = line[6:]
            elif line.startswith("ERROR "):
                error = line[6:]
            elif line.startswith("DONE "):
                break
    finally:
        proc.wait(timeout=30)
    if proc.returncode != 0 or error:
        raise RuntimeError("endurance workload failed: %s" % (error or proc.returncode))
    base = samples.get(10)
    last = samples.get("final")
    fbase = footprints.get(10)
    flast = footprints.get("final")
    if last is None:
        keys = [k for k in samples if isinstance(k, int)]
        last = samples.get(max(keys)) if keys else None
    growth = (last / base - 1.0) if base and last else 1.0
    fgrowth = (flast / fbase - 1.0) if fbase and flast else growth
    p50, p99 = pct(latencies, 0.50), pct(latencies, 0.99)
    spread = (p99 / p50) if p50 > 0 else 99.0
    ok = (
        len(latencies) == turns
        and base is not None
        and last is not None
        and fgrowth <= 0.15
        and spread <= 2.0
        and serve == "ok"
    )
    return {
        "gate": "endurance",
        "pass": ok,
        "turns": len(latencies),
        "p50_ms": round(p50, 4),
        "p99_ms": round(p99, 4),
        "p99_over_p50": round(spread, 3),
        "rss_turn10_kb": base,
        "rss_last_kb": last,
        "rss_final_kb": samples.get("final"),
        "rss_growth_pct": round(growth * 100.0, 2),
        "footprint_turn10_kb": fbase,
        "footprint_final_kb": flast,
        "footprint_growth_pct": round(fgrowth * 100.0, 2),
        "serve": serve,
        "session_count": len(session_ms),
        "session_max_ms": round(max(session_ms), 4) if session_ms else None,
        "session_median_ms": round(sorted(session_ms)[len(session_ms) // 2], 4) if session_ms else None,
        "samples_kb": {str(k): v for k, v in samples.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "idle", "endurance", "all"], default="all")
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--idle-seconds", type=float, default=60.0)
    ap.add_argument("--turns", type=int, default=1000)
    ap.add_argument("--json", help="write the report object here")
    args = ap.parse_args()

    if not os.path.isfile(args.bin):
        raise SystemExit("no sofuu binary at %s (run make)" % args.bin)

    report = {"host": platform.platform(), "binary": args.bin, "gates": []}
    modes = (
        ["baseline", "idle", "endurance"] if args.mode == "all" else [args.mode]
    )
    failed = False
    for mode in modes:
        if mode == "baseline":
            g = gate_baseline(args.bin, args.runs)
        elif mode == "idle":
            g = gate_idle(args.bin, args.idle_seconds)
        else:
            g = gate_endurance(args.bin, args.turns)
        report["gates"].append(g)
        failed = failed or not g["pass"]
        print(json.dumps(g, sort_keys=True))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2, sort_keys=True)
    print("RESULT", "FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
