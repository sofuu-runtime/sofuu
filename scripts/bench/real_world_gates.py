#!/usr/bin/env python3
"""scripts/bench/real_world_gates.py — PLAN-REAL-WORLD-RELIABILITY R1/R5.

The micro-gates (`sofuu eval "1+1"`) pass on a system that would buckle under
a real session. These gates drive the SHIPPED binary over its real HTTP
surface with a real QTSQ brain, then measure the whole process tree:

  serve_concurrency   concurrent /remember + /recall + /healthz, plus the auth
                      rejection path — every request real, no mock transport.
                      /healthz must stay fast while /remember writes.
  footprint_slope     300 real reads over a FIXED corpus; aggregate
                      ri_phys_footprint over the parent AND every child,
                      sampled every 25 turns. The resting footprint after an
                      idle drain must come back to within +15% of post-warmup.
  fd_bound            open descriptors across the tree stay within +4 of the
                      post-warmup baseline (a leaked handle shows up here, not
                      in a unit test).
  orphan_sweep        spawn a real tool subprocess, SIGKILL the server, and
                      require every descendant to be gone within 2 s.
  w1_agent_workflow   a compiled lean agent edits a workspace file through a
                      compiled micro MCP server, recalls QTSQ facts, is
                      SIGKILLed mid-session and recovers after restart.
  sse_disconnect      (SKIP today) mid-stream client disconnects need
                      in-process inference, and domains/infer is frozen.

The slope gate deliberately uses reads, not writes: a new `/remember` grows
the store by design, so a write workload would measure data rather than
overhead and could never fail.

Every gate prints PASS/FAIL, and the process exits non-zero when any fails.
A gate whose prerequisites are missing prints SKIP and is never counted as a
pass (`--strict` turns that into exit 2).

Nothing here touches `domains/infer/` and nothing downloads a model: the
brain's local embedding path is deterministic on-device, which is exactly the
configuration a host ships.

Usage: python3 scripts/bench/real_world_gates.py [--binary PATH] [--turns N]
       [--only a,b] [--json] [--strict] [--keep]
"""

import argparse
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOKEN = "gate-token"


# ── process-tree telemetry ────────────────────────────────────────────────


def tree_pids(root_pid):
    """Every live pid in root_pid's tree (breadth-first over ppid)."""
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid="], text=True, stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError:
        return [root_pid]
    children = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
    seen, queue = [], [root_pid]
    while queue:
        pid = queue.pop(0)
        if pid in seen:
            continue
        seen.append(pid)
        queue.extend(children.get(pid, []))
    return seen


def phys_footprint_kb(pid):
    """`ri_phys_footprint` as the kernel reports it (macOS `footprint`).

    Returns None where the tool is unavailable, so the caller can SKIP
    instead of pretending RSS is the same number. RSS is a poor substitute:
    it counts clean text pages and ignores compressed dirty pages, which is
    precisely what a QuickJS heap turns into under pressure.
    """
    if not shutil.which("footprint"):
        return None
    try:
        out = subprocess.check_output(
            ["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL, timeout=20
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    for line in out.splitlines():
        if "Footprint:" in line:
            # footprint picks its unit per process: sofuu prints KB, python MB.
            tail = line.split("Footprint:")[1].split("(")[0].strip()
            digits = "".join(ch for ch in tail if ch.isdigit() or ch == ".")
            if not digits:
                return None
            kb = float(digits)
            if "MB" in tail:
                kb *= 1024
            elif "GB" in tail:
                kb *= 1024 * 1024
            return int(kb)
    return None


def tree_footprint_kb(root_pid):
    total, measured = 0, 0
    for pid in tree_pids(root_pid):
        kb = phys_footprint_kb(pid)
        if kb:
            total += kb
            measured += 1
    return (total if measured else None), measured


def tree_fds(root_pid):
    total = 0
    for pid in tree_pids(root_pid):
        try:
            out = subprocess.check_output(
                ["lsof", "-p", str(pid), "-Fn"], text=True, stderr=subprocess.DEVNULL, timeout=20
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
        total += sum(1 for line in out.splitlines() if line.startswith("f"))
    return total


# ── HTTP against the real server ──────────────────────────────────────────


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port, method, path, body=None, token=TOKEN, timeout=30.0):
    """One real HTTP round-trip. Returns (status, body_text, seconds)."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, method=method)
    req.add_header("content-type", "application/json")
    if token:
        req.add_header("authorization", "Bearer " + token)
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace"), time.time() - started
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), time.time() - started


class Server:
    """A real `sofuu serve` on a scratch brain, stopped as a process group."""

    def __init__(self, binary, tmp, name):
        self.binary = binary
        self.tmp = os.path.join(tmp, name)
        os.makedirs(os.path.join(self.tmp, "home"), exist_ok=True)
        self.port = free_port()
        self.proc = None
        self.log_path = os.path.join(self.tmp, "serve.log")

    def start(self):
        env = os.environ.copy()
        env["HOME"] = os.path.join(self.tmp, "home")
        env["SOFUU_CONFIG_ROOT"] = env["HOME"]
        for knob in ("SOFUU_JS_HEAP_MB", "SOFUU_JS_GC_THRESHOLD_MB"):
            env.pop(knob, None)
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            [
                self.binary, "serve",
                "--brain", os.path.join(self.tmp, "brain.qtsq"),
                "--port", str(self.port), "--host", "127.0.0.1",
                "--token", TOKEN,
            ],
            cwd=self.tmp, env=env, stdout=self.log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("serve exited %s: %s" % (self.proc.returncode, self.tail()))
            try:
                status, _, _ = request(self.port, "GET", "/healthz", timeout=2.0)
                if status == 200:
                    return self
            except OSError:
                pass
            time.sleep(0.15)
        raise RuntimeError("serve never answered /healthz: %s" % self.tail())

    def tail(self, n=3):
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                return " | ".join(f.read().strip().splitlines()[-n:])
        except OSError:
            return ""

    def stop(self, sig=signal.SIGTERM):
        if self.proc is None:
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), sig)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=15)
        self.log.close()

    def remember(self, text):
        return request(self.port, "POST", "/remember", {"text": text})

    def recall(self, q, k=3):
        return request(self.port, "GET", "/recall?q=%s&k=%d" % (urllib.parse.quote(q), k))


# ── gates ─────────────────────────────────────────────────────────────────

GATES = []


class GateFailure(Exception):
    """A gate measured the system and found it wrong (never a SKIP)."""

    def __init__(self, note, detail=None):
        super().__init__(note)
        self.note = note
        self.detail = detail


def gate(fn):
    GATES.append(fn)
    return fn


def percentile(xs, q):
    if not xs:
        return 0.0
    xs = sorted(xs)
    idx = min(len(xs) - 1, max(0, int(round((len(xs) - 1) * q))))
    return xs[idx]


@gate
def serve_concurrency(ctx):
    """R1/W2: concurrent real requests; healthz must not queue behind fsync."""
    srv = Server(ctx["binary"], ctx["tmp"], "concurrency").start()
    try:
        status, body, _ = srv.remember("the sky is blue")
        assert status == 200, "warmup /remember -> %s %s" % (status, body[:200])
        srv.remember("the grass is green")

        # The auth contract: a wrong token is a structured 401, never a 200
        # and never a hang. This is the failure a mobile host actually hits.
        status, body, _ = request(srv.port, "POST", "/remember", {"text": "x"}, token="wrong")
        assert status == 401, "a wrong bearer token must be refused, got %s" % status
        err = json.loads(body).get("error", {})
        assert err.get("type") == "authentication_error", body[:200]
        assert err.get("code"), "the refusal must carry a stable code: %s" % body[:200]

        health, remember, recall = [], [], []
        errors = []
        stop = threading.Event()

        def worker(kind):
            i = 0
            while not stop.is_set():
                i += 1
                try:
                    if kind == "health":
                        st, _, dt = request(srv.port, "GET", "/healthz")
                        health.append(dt)
                    elif kind == "remember":
                        st, _, dt = request(
                            srv.port, "POST", "/remember", {"text": "fact %s-%d" % (kind, i)}
                        )
                        remember.append(dt)
                    else:
                        st, _, dt = request(
                            srv.port, "GET", "/recall?q=sky&k=3"
                        )
                        recall.append(dt)
                    if st != 200:
                        errors.append("%s -> %s" % (kind, st))
                except Exception as e:  # noqa: BLE001 - the gate reports it
                    errors.append("%s raised %s" % (kind, e))

        threads = [threading.Thread(target=worker, args=(k,)) for k in
                   ("health", "remember", "recall", "health", "remember", "recall")]
        for t in threads:
            t.start()
        time.sleep(ctx["concurrency_secs"])
        stop.set()
        for t in threads:
            t.join(timeout=60)

        assert not errors, "concurrent requests failed: %s" % errors[:5]
        assert len(health) > 10 and len(remember) > 5, (
            "not enough traffic to judge (%d health, %d remember)" % (len(health), len(remember))
        )
        h99 = percentile(health, 0.99)
        r50 = statistics.median(remember)
        # The failure this catches is structural, not jitter: a synchronous
        # fsync/Argon2id on the request path makes /healthz queue behind
        # writes (seconds, not milliseconds). A generous ceiling separates
        # "scheduled behind real work" from "blocked on disk".
        assert h99 <= 0.25, (
            "/healthz p99 was %.0f ms under load — the probe is queuing behind "
            "/remember's write path" % (h99 * 1000)
        )
        return {
            "health_p99_ms": round(h99 * 1000, 1),
            "remember_p50_ms": round(r50 * 1000, 1),
            "requests": len(health) + len(remember) + len(recall),
            "samples": {"health": len(health), "remember": len(remember), "recall": len(recall)},
        }, None
    finally:
        srv.stop()


@gate
def footprint_slope(ctx):
    """R5: repeated real reads must not staircase the resting footprint.

    The workload is deliberate: a FIXED warm corpus, then turns that only
    READ (/recall, /healthz). Writing a new memory every turn would grow the
    store by design — that is data, not a leak — and would make the gate
    unfalsifiable. This gate measures overhead: the runtime and its indexes
    answering 300 real reads must come back to the same place.
    """
    srv = Server(ctx["binary"], ctx["tmp"], "slope").start()
    try:
        if phys_footprint_kb(os.getpid()) is None:
            return None, "footprint(1) is unavailable on this host"
        for i in range(50):
            srv.remember("corpus fact %d about the sky, the grass and the sea" % i)
        time.sleep(1.0)
        base_fp, measured = tree_footprint_kb(srv.proc.pid)
        base_fd = tree_fds(srv.proc.pid)
        if base_fp is None:
            return None, "no process in the tree reported a footprint"

        samples = []
        turns = ctx["turns"]
        queries = ["sky", "grass", "sea", "blue", "green"]
        for i in range(turns):
            srv.recall(queries[i % len(queries)])
            if i % 5 == 0:
                request(srv.port, "GET", "/healthz")
            if (i + 1) % 25 == 0:
                time.sleep(0.2)
                fp, n = tree_footprint_kb(srv.proc.pid)
                fd = tree_fds(srv.proc.pid)
                samples.append({"turn": i + 1, "footprint_kb": fp, "pids": n, "fds": fd})

        time.sleep(2.0)  # idle drain
        rest_fp, n = tree_footprint_kb(srv.proc.pid)
        rest_fd = tree_fds(srv.proc.pid)
        assert rest_fp is not None, "the tree lost its footprint after the drain"
        growth = rest_fp / float(base_fp)
        fd_delta = rest_fd - base_fd
        detail = {
            "workload": "recall+healthz over a fixed 50-fact corpus",
            "baseline_kb": base_fp, "resting_kb": rest_fp,
            "growth": round(growth, 3), "pids": n,
            "fd_baseline": base_fd, "fd_resting": rest_fd, "fd_delta": fd_delta,
            "samples": samples,
        }
        if growth > 1.15:
            raise GateFailure(
                "resting footprint grew %.1f%% over post-warmup (%.1f MiB -> %.1f MiB); "
                "that is a leak staircase, not a plateau"
                % ((growth - 1) * 100, base_fp / 1024.0, rest_fp / 1024.0), detail)
        if fd_delta > 4:
            raise GateFailure(
                "descriptors leaked: %+d after %d turns" % (fd_delta, turns), detail)
        return detail, None
    finally:
        srv.stop()


@gate
def orphan_sweep(ctx):
    """R3.3: a real tool subprocess must not outlive a SIGKILL'd parent.

    The gate forces a genuine child (`bash` tool -> `sleep`), which is the
    cheapest way to make the sweep non-vacuous: a server with no children
    proves nothing about parent-death cleanup.
    """
    srv = Server(ctx["binary"], ctx["tmp"], "orphans").start()
    try:
        status, body, _ = srv.remember("a fact worth keeping")
        assert status == 200, "warmup /remember -> %s %s" % (status, body[:200])

        done = threading.Event()

        def call_tool():
            try:
                request(srv.port, "POST", "/v1/tools/bash/call",
                        {"args": {"command": "sleep 300"}}, timeout=30.0)
            except Exception:  # noqa: BLE001 - the parent is killed mid-call
                pass
            finally:
                done.set()

        threading.Thread(target=call_tool, daemon=True).start()

        def child_pids():
            return [p for p in tree_pids(srv.proc.pid)
                    if p != srv.proc.pid and _command_of(p).startswith("sleep 300")]

        deadline = time.time() + 20
        kids = []
        while time.time() < deadline:
            kids = child_pids()
            if kids:
                break
            time.sleep(0.1)
        if not kids:
            return None, "the server never spawned a tool subprocess to sweep"

        parent = srv.proc.pid
        killed = time.time()
        os.killpg(os.getpgid(parent), signal.SIGKILL)
        srv.proc.wait(timeout=15)
        survivors = []
        while time.time() - killed < 2.0:
            survivors = [p for p in kids if _alive(p)]
            if not survivors:
                break
            time.sleep(0.05)
        elapsed_ms = int((time.time() - killed) * 1000)
        detail = {
            "tool_children": len(kids),
            "survivors": survivors,
            "cleanup_ms": elapsed_ms,
        }
        if survivors:
            raise GateFailure(
                "%d tool subprocess(es) survived the parent's SIGKILL for >2s "
                "(%s) — there is no parent-death guard on this path"
                % (len(survivors), ", ".join(_command_of(p)[:40] for p in survivors)),
                detail,
            )
        # The brain must still be readable: a hard kill may not corrupt it.
        status, body = request_check_brain(ctx["binary"], srv.tmp)
        detail["brain_verify_exit"] = status
        assert status == 0, "brain verify failed after SIGKILL: %s" % body[:300]
        return detail, None
    finally:
        for p in tree_pids(srv.proc.pid) if srv.proc else []:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        srv.stop()


def _command_of(pid):
    try:
        return subprocess.check_output(
            ["ps", "-o", "command=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, ValueError):
        return ""


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def request_check_brain(binary, tmp):
    """`sofuu brain verify --json` on the store the killed server wrote."""
    proc = subprocess.run(
        [binary, "brain", "verify", os.path.join(tmp, "brain.qtsq"), "--json"],
        capture_output=True, text=True, timeout=120,
        env=_clean_env(tmp),
    )
    return proc.returncode, (proc.stdout or proc.stderr)


def _clean_env(tmp):
    env = os.environ.copy()
    env["HOME"] = os.path.join(tmp, "home")
    env["SOFUU_CONFIG_ROOT"] = env["HOME"]
    return env


@gate
def sse_disconnect(ctx):
    """R1/W2: a client that walks away mid-SSE must not leak a handle.

    `POST /v1/chat/completions` streams from `sofuu.ai.stream({provider:
    'local'})` (serve.js `streamChat`), so a real token stream on this path
    requires in-process inference — and `domains/infer/` is FROZEN. The gate
    therefore SKIPs with the reason instead of substituting a fake stream,
    which would be exactly the synthetic pass this plan forbids.
    """
    if os.environ.get("SOFUU_RUN_FROZEN_INFER") == "1":
        return None, (
            "inference is unfrozen in this shell, but this gate has no shipped "
            "GGUF path wired for it yet — exercise it under R1/W2 by hand"
        )
    return None, (
        "serve.js streams /v1/chat/completions from sofuu.ai.stream(provider:'local'); "
        "a real mid-stream disconnect needs in-process inference and domains/infer is "
        "FROZEN (set SOFUU_RUN_FROZEN_INFER=1 to allow it)"
    )


# ── W1: compiled agent + compiled micro MCP server ────────────────────────

_W1_HERE = os.path.dirname(os.path.abspath(__file__))


def _w1_processes(fragment):
    """Live PIDs whose command line mentions fragment."""
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,command="], text=True, stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError:
        return []
    hits = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or fragment not in parts[1]:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid != os.getpid():
            hits.append(pid)
    return hits


def _w1_result(stdout):
    for line in stdout.splitlines():
        if line.startswith("W1_RESULT "):
            try:
                return json.loads(line[len("W1_RESULT "):])
            except ValueError:
                return None
    return None


def _w1_fds():
    try:
        out = subprocess.check_output(
            ["lsof", "-p", str(os.getpid()), "-Fn"], text=True,
            stderr=subprocess.DEVNULL, timeout=20,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return sum(1 for line in out.splitlines() if line.startswith("f"))


def _w1_brain_verify(binary, base, brain):
    p = subprocess.run(
        [binary, "brain", "verify", brain, "--json"],
        capture_output=True, text=True, timeout=180, env=_clean_env(base),
    )
    return p.returncode, (p.stdout or p.stderr)


@gate
def w1_agent_workflow(ctx):
    """W1: compiled agent + compiled micro MCP server + QTSQ crash/restart.

    Drives the shipped artifacts: sofuu compile --profile micro builds the
    two-tool MCP server, --profile lean builds the agent that calls it. The
    agent edits a workspace file through the compiled server, writes five
    facts and a session event log, then is SIGKILLed and restarted: every
    pre-crash fact and the crash-durable fact must be recalled from the
    .qtsq store again. Assertions: child PIDs gone within 2 s of the hard
    kill, no leftover processes, brain verifies after run/crash/restart, and
    no fd/footprint growth on the gate process. diag.leakReport is a
    C-ABI/thread-scoped diagnostic with no CLI surface, so its observable
    proxies are asserted here (cargo test -p sofuu-capi covers the C API).
    """
    binary = ctx["binary"]
    base = os.path.join(ctx["tmp"], "w1")
    ws = os.path.join(base, "workspace")
    proj = os.path.join(base, "project")
    home = os.path.join(base, "home")
    for d in (ws, proj, home):
        os.makedirs(d, exist_ok=True)

    with open(os.path.join(ws, "task.md"), "w") as fh:
        fh.write("# W1-TASK\nEdit draft.md: change STATUS: TODO to STATUS: DONE.\n")
    with open(os.path.join(ws, "draft.md"), "w") as fh:
        fh.write("# Draft\nname: atlas\nSTATUS: TODO\n")

    brain = os.path.join(base, "brain.qtsq")
    mcp_bin = os.path.join(base, "w1-mcp")
    agent_bin = os.path.join(base, "w1-agent")
    env = _clean_env(base)
    env.update({
        "W1_WORKSPACE": ws,
        "W1_BRAIN": brain,
        "W1_PROJECT": proj,
        "W1_SID": "w1-workflow",
    })

    def compile_one(src, profile, out):
        started = time.time()
        proc = subprocess.run(
            [binary, "compile", src, "--profile", profile, "--no-policy", "-o", out],
            capture_output=True, text=True, timeout=300, env=env,
        )
        if proc.returncode != 0 or not os.access(out, os.X_OK):
            raise GateFailure(
                "sofuu compile --profile %s %s failed (exit %d): %s"
                % (profile, os.path.basename(src), proc.returncode,
                   (proc.stderr or proc.stdout).strip()[-400:]))
        return round(time.time() - started, 1)

    compile_secs = [
        compile_one(os.path.join(_W1_HERE, "w1_agent_workflow.js"), "lean", agent_bin),
        compile_one(os.path.join(_W1_HERE, "w1_mcp_tool_server.js"), "micro", mcp_bin),
    ]

    def run_phase(phase, sid, timeout=180):
        e = dict(env)
        e.update({"W1_PHASE": phase, "W1_SID": sid, "W1_MCP_BIN": mcp_bin})
        p = subprocess.Popen([agent_bin], env=e, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        peak = [0, 0]
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                if p.poll() is None:
                    kb, n = tree_footprint_kb(p.pid)
                    if kb and n:
                        peak[0] = max(peak[0], kb)
                        peak[1] += 1
                stop.wait(0.05)

        th = threading.Thread(target=sample, daemon=True)
        th.start()
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            raise GateFailure("W1 phase %s did not finish in %ds" % (phase, timeout))
        finally:
            stop.set()
            th.join(timeout=3)
        return p.returncode, out, err, peak[0], peak[1]

    before_kb = phys_footprint_kb(os.getpid())
    before_fds = _w1_fds()

    run_rc, out, err, run_peak, run_samples = run_phase("run", "w1-workflow")
    res = _w1_result(out)
    if run_rc != 0 or not res or not res.get("ok"):
        raise GateFailure(
            "W1 run phase failed (exit %s): %s" % (run_rc, (err or out)[-400:]))

    with open(os.path.join(ws, "draft.md")) as fh:
        draft_now = fh.read()
    if "STATUS: DONE" not in draft_now or "STATUS: TODO" in draft_now:
        raise GateFailure(
            "the compiled micro MCP server's edit never reached the workspace: %r"
            % draft_now[:200])

    events_path = os.path.join(proj, ".sofuu", "sessions", "w1-workflow",
                               "events.ndjson")
    if not os.path.isfile(events_path):
        raise GateFailure("W1 wrote no session event log at %s" % events_path)
    with open(events_path) as fh:
        evs = [json.loads(line) for line in fh if line.strip()]
    if [ev.get("seq") for ev in evs] != [1, 2, 3, 4, 5]:
        raise GateFailure("session event log seq is not 1..5: %r"
                          % ([ev.get("seq") for ev in evs],))
    if res.get("precision") != 1.0 or res.get("good") != 5:
        raise GateFailure("run-phase recall lost facts: %r" % (res,))
    if res.get("eventsWritten") != 5 or res.get("eventsRead") != 5:
        raise GateFailure("event log count mismatch: %r" % (res,))

    v_rc, v_body = _w1_brain_verify(binary, base, brain)
    if v_rc != 0:
        raise GateFailure("brain verify after run failed (exit %d): %s"
                          % (v_rc, v_body[-300:]))

    left = _w1_processes(mcp_bin)
    if left:
        raise GateFailure("MCP child outlived the agent's clean exit: %r" % left)

    # ── crash/restart: SIGKILL the agent mid-session, expect child sweep ──
    e = dict(env)
    e.update({"W1_PHASE": "crash", "W1_SID": "w1-crash", "W1_MCP_BIN": mcp_bin})
    p = subprocess.Popen([agent_bin], env=e, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    lines = []
    ready = threading.Event()

    def reader():
        for line in p.stdout:
            lines.append(line)
            if "W1_CRASH_READY" in line:
                ready.set()

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    if not ready.wait(120):
        p.kill()
        p.wait()
        raise GateFailure("compiled agent never reported W1_CRASH_READY (tail: %s)"
                          % "".join(lines)[-300:])

    crash_kids = [k for k in tree_pids(p.pid) if k != p.pid and _alive(k)]
    mcp_kids = [k for k in crash_kids if mcp_bin in _command_of(k)]
    if not mcp_kids:
        p.kill()
        p.wait()
        raise GateFailure(
            "crash phase has no live micro MCP server child to sweep: %r"
            % [_command_of(k)[:80] for k in crash_kids])

    killed = time.time()
    os.kill(p.pid, signal.SIGKILL)
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    th.join(timeout=5)

    survivors = list(crash_kids)
    while time.time() - killed < 2.0:
        survivors = [k for k in crash_kids if _alive(k)]
        if not survivors:
            break
        time.sleep(0.05)
    cleanup_ms = int((time.time() - killed) * 1000)
    if survivors:
        raise GateFailure(
            "%d child pid(s) survived the agent's SIGKILL for >2s: %s"
            % (len(survivors), [_command_of(k)[:60] for k in survivors]),
            {"crash_children": len(crash_kids), "survivors": survivors})
    still = _w1_processes(mcp_bin)
    if still:
        raise GateFailure("MCP server still running after crash cleanup: %r" % still)

    v_rc2, v_body2 = _w1_brain_verify(binary, base, brain)
    if v_rc2 != 0:
        raise GateFailure("brain verify after SIGKILL failed (exit %d): %s"
                          % (v_rc2, v_body2[-300:]))

    # ── restart: same brain, fresh process, pre-crash + crash facts ──────
    v_rcp, v_out, v_err, v_peak, v_samples = run_phase("verify", "w1-verify")
    vres = _w1_result(v_out)
    if v_rcp != 0 or not vres or not vres.get("ok"):
        raise GateFailure("restart verify phase failed (exit %s): %s"
                          % (v_rcp, (v_err or v_out)[-400:]))
    if not vres.get("crashFound"):
        raise GateFailure("restart did not recall the crash-durable fact: %r" % (vres,))
    if vres.get("precision") != 1.0 or vres.get("good") != 5:
        raise GateFailure("restart lost pre-crash facts: %r" % (vres,))

    v_rc3, v_body3 = _w1_brain_verify(binary, base, brain)
    if v_rc3 != 0:
        raise GateFailure("brain verify after restart failed (exit %d): %s"
                          % (v_rc3, v_body3[-300:]))

    after_kb = phys_footprint_kb(os.getpid())
    after_fds = _w1_fds()
    growth_pct = None
    if before_kb and after_kb:
        growth_pct = round((after_kb - before_kb) * 100.0 / before_kb, 1)
        if after_kb > before_kb * 1.2:
            raise GateFailure("gate process footprint grew %+.1f%% (%d -> %d KB)"
                              % (growth_pct, before_kb, after_kb))
    fd_delta = None
    if before_fds is not None and after_fds is not None:
        fd_delta = after_fds - before_fds
        if fd_delta > 4:
            raise GateFailure("gate process leaked %d fds (%d -> %d)"
                              % (fd_delta, before_fds, after_fds))

    leftover = _w1_processes(base)
    if leftover:
        raise GateFailure("processes still name the W1 scratch path: %s"
                          % [_command_of(k)[:80] for k in leftover])

    detail = {
        "compiled": {"agent": "lean", "mcp_server": "micro"},
        "compile_secs": compile_secs,
        "tools": res.get("tools"),
        "edited": True,
        "facts_recalled": res.get("good"),
        "facts_total": res.get("total"),
        "precision": res.get("precision"),
        "events": len(evs),
        "crash_children": len(crash_kids),
        "crash_cleanup_ms": cleanup_ms,
        "crash_fact_recovered": bool(vres.get("crashFound")),
        "restart_precision": vres.get("precision"),
        "brain_verify_exits": [v_rc, v_rc2, v_rc3],
        "agent_peak_kb": max(run_peak, v_peak),
        "agent_peak_samples": run_samples + v_samples,
        "gate_footprint_before_kb": before_kb,
        "gate_footprint_after_kb": after_kb,
        "footprint_growth_pct": growth_pct,
        "gate_fds_before": before_fds,
        "gate_fds_after": after_fds,
        "fd_delta": fd_delta,
        "orphans_after": 0,
        "leak_report": "diag.leakReport is C-ABI/thread-scoped only; covered by cargo test -p sofuu-capi",
    }
    return detail, None


# ── runner ────────────────────────────────────────────────────────────────

def main(argv):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--binary", default="")
    ap.add_argument("--turns", type=int, default=200)
    ap.add_argument("--concurrency-secs", type=float, default=3.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)

    binary = args.binary
    if not binary:
        for candidate in (os.path.join(ROOT, "sofuu"),
                          os.path.join(ROOT, "target", "release", "sofuu"),
                          os.path.join(ROOT, "target", "debug", "sofuu")):
            if os.access(candidate, os.X_OK):
                binary = candidate
                break
    if not binary or not os.access(binary, os.X_OK):
        print("real-world gates: no sofuu binary found (build it: make cargo-build)")
        return 2

    tmp = tempfile.mkdtemp(prefix="sofuu-realworld-")
    ctx = {
        "binary": os.path.abspath(binary),
        "tmp": tmp,
        "turns": args.turns,
        "concurrency_secs": args.concurrency_secs,
    }
    wanted = [s for s in args.only.split(",") if s] if args.only else None

    results = []
    failed = 0
    if not args.json:
        print("sofuu real-world gates — %s" % ctx["binary"])
        print("  scratch: %s\n" % tmp)
    for fn in GATES:
        name = fn.__name__
        if wanted and name not in wanted:
            continue
        started = time.time()
        try:
            detail, skip = fn(ctx)
        except GateFailure as e:
            failed += 1
            results.append({"name": name, "status": "FAIL", "detail": e.detail, "note": e.note})
            if not args.json:
                print("  \033[31m✗ FAIL\033[0m  %-18s %s" % (name, e.note))
            continue
        except Exception as e:  # noqa: BLE001 - a gate failure is the report
            failed += 1
            note = "%s: %s" % (type(e).__name__, e)
            results.append({"name": name, "status": "FAIL", "detail": None, "note": note})
            if not args.json:
                print("  \033[31m✗ FAIL\033[0m  %-18s %s" % (name, note))
            continue
        if skip:
            status = "SKIP"
            results.append({"name": name, "status": status, "detail": None, "note": skip})
            if not args.json:
                print("  \033[33m• SKIP\033[0m  %-18s %s" % (name, skip))
            continue
        elapsed = time.time() - started
        summary = _summary(name, detail)
        results.append({
            "name": name, "status": "PASS", "detail": detail,
            "note": summary, "seconds": round(elapsed, 1),
        })
        if not args.json:
            print("  \033[32m✓ PASS\033[0m  %-18s %s" % (name, summary))

    skipped = sum(1 for r in results if r["status"] == "SKIP")
    passed = sum(1 for r in results if r["status"] == "PASS")
    if args.json:
        print(json.dumps({
            "ok": failed == 0 and not (args.strict and skipped),
            "passed": passed, "failed": failed, "skipped": skipped,
            "binary": ctx["binary"], "gates": results,
        }, indent=2))
    else:
        print("\n  %d passed · %d failed · %d skipped" % (passed, failed, skipped))
        if skipped:
            print("  a SKIP is not a pass: the gate could not measure here.")
    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print("scratch kept: %s" % tmp)
    if failed:
        return 1
    if skipped and args.strict:
        return 2
    return 0


def _summary(name, detail):
    if not detail:
        return "ok"
    if name == "serve_concurrency":
        return "health p99 %.1f ms · remember p50 %.1f ms · %d requests" % (
            detail["health_p99_ms"], detail["remember_p50_ms"], detail["requests"])
    if name == "footprint_slope":
        return "resting %.1f MiB vs %.1f MiB baseline (%+.1f%%) · fds %+d" % (
            detail["resting_kb"] / 1024.0, detail["baseline_kb"] / 1024.0,
            (detail["growth"] - 1) * 100, detail["fd_delta"])
    if name == "orphan_sweep":
        return "%d descendants, all gone in %d ms · brain verify exit %d" % (
            detail["tool_children"], detail["cleanup_ms"], detail["brain_verify_exit"])
    if name == "w1_agent_workflow":
        return ("compiled agent + micro MCP · %d/%d facts · %d events · "
                "crash cleanup %d ms · brain verify %s") % (
            detail["facts_recalled"], detail["facts_total"], detail["events"],
            detail["crash_cleanup_ms"],
            "+".join(str(x) for x in detail["brain_verify_exits"]))
    return json.dumps(detail)[:120]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
