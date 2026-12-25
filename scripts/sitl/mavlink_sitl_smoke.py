#!/usr/bin/env python3
"""Explicit ArduPilot SITL regression harness for the Sofuu MAVLink link (M6.5).

This harness is deliberately labelled and fail-closed: without a local
ArduPilot checkout (sim_vehicle.py) and a built ./sofuu binary it reports
BLOCKED and exits 2 rather than faking a SITL run. With SITL available it
starts ArduCopter with serial0 routed to UDP, runs `sofuu drone observe
--json` under a scoped observe-only policy, and stops the SITL processes it
started.

Usage:
  python3 scripts/sitl/mavlink_sitl_smoke.py [--json]
Env:
  ARDUPILOT_DIR (default $HOME/ardupilot), SOFUU_BIN (default ./sofuu),
  SITL_PORT (default 14550), SITL_VEHICLE (default ArduCopter).
Exit codes: 0 pass, 1 fail, 2 blocked prerequisite.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

POLICY_TEMPLATE = {
    "hardware": {
        "approval": "off",
        "bounds": {
            "geofenceRadiusM": 500,
            "maxAltRelM": 120,
            "maxSpeedMs": 15,
            "maxYawRateDs": 180,
        },
        "devices": {
            "allow": [{"class": "mavlink-udp", "path": "udp:127.0.0.1:14550"}],
            "mode": "allowlist",
        },
        "enabled": True,
        "mavlink": {
            "deny": ["PARAM_SET", "MAV_CMD_DO_MOTOR_TEST"],
            "mode": "observe",
            "rateLimits": {
                "COMMAND_*": "10Hz",
                "HEARTBEAT": "1Hz",
                "SET_POSITION_TARGET_*": "20Hz",
            },
            "send": ["HEARTBEAT"],
        },
    }
}


def _arducopter_pids(binary_dir: str) -> set:
    out = subprocess.run(
        ["pgrep", "-f", binary_dir], capture_output=True, text=True
    ).stdout
    return {int(x) for x in out.split() if x.strip().isdigit()}


def main() -> int:
    want_json = "--json" in sys.argv
    bin_path = Path(os.environ.get("SOFUU_BIN", str(ROOT / "sofuu")))
    if not bin_path.is_file():
        out = {"ok": False, "status": "BLOCKED", "reason": f"sofuu binary missing: {bin_path}"}
        print(json.dumps(out) if want_json else "[SITL] BLOCKED: " + out["reason"])
        return 2
    ardupilot = Path(os.environ.get("ARDUPILOT_DIR", str(Path.home() / "ardupilot")))
    sim = ardupilot / "Tools" / "autotest" / "sim_vehicle.py"
    if not sim.is_file():
        out = {"ok": False, "status": "BLOCKED",
               "reason": f"ArduPilot SITL not installed at {sim} (set ARDUPILOT_DIR)"}
        print(json.dumps(out) if want_json else "[SITL] BLOCKED: " + out["reason"])
        return 2
    port = os.environ.get("SITL_PORT", "14550")
    vehicle = os.environ.get("SITL_VEHICLE", "ArduCopter")
    policy = POLICY_TEMPLATE
    policy["hardware"]["devices"]["allow"][0]["path"] = f"udp:127.0.0.1:{port}"
    tmpdir = tempfile.mkdtemp(prefix="sofuu-sitl.")
    policy_path = Path(tmpdir) / "policy.json"
    policy_path.write_text(json.dumps(policy))
    binary_dir = str(ardupilot / "build" / "sitl" / "bin" / "arducopter")
    before = _arducopter_pids(binary_dir)
    proc = subprocess.Popen(
        [str(sim), "-v", vehicle, "-N", "--no-mavproxy",
         "-A", f"--serial0=udpclient:127.0.0.1:{port}"],
        cwd=str(ardupilot), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )
    try:
        time.sleep(float(os.environ.get("SITL_WARMUP_SECS", "10")))
        r = subprocess.run(
            [str(bin_path), "drone", "observe", "--policy", str(policy_path),
             "--device", f"udp:127.0.0.1:{port}", "--seconds", "3", "--json"],
            capture_output=True, text=True, timeout=40,
        )
        combined = r.stdout + "\n" + r.stderr
        ok = r.returncode == 0 and "heartbeat" in combined.lower()
        out = {"ok": ok, "status": "PASS" if ok else "FAIL",
               "vehicle": vehicle, "port": port, "exit": r.returncode,
               "output": combined[-1000:]}
        print(json.dumps(out) if want_json else f"[SITL] {out['status']} vehicle={vehicle} port={port} exit={r.returncode}")
        return 0 if ok else 1
    except Exception as e:
        out = {"ok": False, "status": "FAIL", "reason": str(e)}
        print(json.dumps(out) if want_json else "[SITL] FAIL: " + str(e))
        return 1
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        time.sleep(1)
        leftovers = _arducopter_pids(binary_dir) - before
        for pid in leftovers:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
        time.sleep(1)
        for pid in _arducopter_pids(binary_dir) - before:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
