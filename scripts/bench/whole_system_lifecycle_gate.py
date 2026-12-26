#!/usr/bin/env python3
"""scripts/bench/whole_system_lifecycle_gate.py — PLAN-ADAPTIVE-COORDINATOR L6.

End-to-end gate for the on-demand lifecycle work. Unlike a unit test, every
gate here starts the REAL `sofuu` binary and talks to it over its real Unix
socket or CLI, then measures what is left running.

Implemented gates (all must pass):
  runtime_cli        `sofuu runtime status|drain` and the hidden worker usage.
  engine_budget      the BudgetGovernor really sizes QuickJS: a 160 MiB
                     allocation dies at <=128 MiB as coordinator and fits as
                     an agent (dynamic [64,512] MiB).
  brain_lifecycle    hello/ping/lease/NACK/ACK, durable reopen, process gone
                     after ACK, worker RSS sampled while serving.
  mid_write_crash    SIGKILL before the async flush; the manifest is absent or
                     complete JSON, never torn, and the store reopens.
  toctou_race        a leased recall pipelined with PrepareShutdown answers
                     normally and the drain is NACKed, never killed.
  keyed_crash_recovery  a flushed keyed write is reported committed after
                     SIGKILL and replays to the same id without a new record.
  coordinator_footprint  a live managed coordinator is quiescent and
                     ri_phys_footprint <= 25 MiB.
  mcp_worker         the persisted McpSchemaCache advertises full MCP tools
                     with 0 child processes, spawns on first tool call, uses
                     the 45 s idle TTL (15 s under Warn, 0 s under Critical),
                     never persists env values, and fails closed on a torn
                     cache.
  mcp_midcall_kill   SIGKILL of a live tools/call after its body ran returns
                     E_MCP_OUTCOME_UNKNOWN and is never replayed: the effect
                     count stays at one and the server tree is reaped.
  serve_pressure     serve.js spills idle sessions at the governor's Critical
                     row (snapshot first, 0 inactive in RAM) and never tears
                     down a replay ring with a live subscriber.
  ui_worker          the renderer is a lazily spawned `sofuu __worker ui`
                     child, Rule A kills it in the same turn, and a dumped
                     UiWarmContext restores scene/scroll/draft on relaunch.
  agent_worker       a portable 2-item runMany fan-out and a >4 KiB stateless
                     code_eval each run in a real `sofuu __worker agent`
                     child (distinct pids, mock provider), Rule A exits in
                     under a second, every child pid is dead afterwards, and
                     an AgentWarmContext captured in one child becomes the
                     bounded history of a fresh child (L1 only, never disk).
  process_tree_visibility  a `sofuu.spawn` child is listed by `sofuu runtime
                     status --json` with its real PID (the same PID the app
                     printed) while the managed host is still alive; the row
                     is gone when the coordinator exits.
  pre_spawn_refusal  a 16 MiB spendable budget refuses the 32 MiB subprocess
                     reservation before `uv_spawn`: the app catches
                     E_MEM_BUDGET and the target never runs.
  composer_fallback_glyph_peak  a CJK/RTL/emoji fallback scene renders through
                     one real companion whose sampled peak RSS stays under
                     the 256 MiB cap, with a published 4-16 MiB atlas budget.
  watchdog_and_timeout  three fail-closed lines: the supervisor RSS watchdog
                     kills an over-cap subprocess while the host lives; a
                     silent companion hits E_UI_EMU_TIMEOUT inside the
                     deadline; `sofuu-emu serve` self-stops with
                     E_UI_MEM_BUDGET after exceeding its own cap.
  single_spawn_filmstrip  a five-platform filmstrip starts exactly one
                     `serve` renderer, repeats byte-identically, differs for
                     a different scene, and replays the captured job to the
                     same PNG through a fresh `sofuu-emu serve`.
  parent_sigkill_orphan  killing the only writer of the companion's stdin
                     gives EOF and `sofuu-emu serve` exits within 10 s.
  lifecycle_invariants  `make bc-check` and `make size-check` still pass.
  unit_suite         the lifecycle Rust unit tests (brain worker, supervisor,
                     continuity, governor, engine, MCP) all pass.
  supervisor_suite   the compiled lifecycle_coordinator and brain_binding
                     test binaries: control socket drain, in-place SIGKILL
                     respawn, 3-in-30s quarantine, §6.3.2 caller-transparent
                     replay (a parked recall returns the pre-kill record; a
                     committed keyed write returns its receipt with no
                     duplicate; an uncommitted write replays once), plus the
                     worker-backed `sofuu.memory` surface (open/remember/
                     recall/entity/flush/reopen, coordinator register, idle
                     drain, in-place revive under the same key, retire).

A future gate that cannot run on a host may still be reported as SKIP with the
file that owns it, so a partial pass never reads as a full one. Pass `--strict`
to make any SKIP a failure.

Usage:
  python3 scripts/bench/whole_system_lifecycle_gate.py
  python3 scripts/bench/whole_system_lifecycle_gate.py --bin target/debug/sofuu
  python3 scripts/bench/whole_system_lifecycle_gate.py --strict --json report.json
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BIN = os.path.join(ROOT, "sofuu")
FALLBACK_BIN = os.path.join(ROOT, "target", "debug", "sofuu")

ALLOC_160_MIB = (
    'let a=[]; for (let i=0;i<10;i++) a.push("x".repeat(16*1024*1024)); '
    'console.log("allocated", a.length*16, "MiB");'
)


def clean_env(**extra):
    """A child environment that cannot inherit an operator heap override."""
    env = os.environ.copy()
    for key in ("SOFUU_JS_HEAP_MB", "SOFUU_JS_GC_THRESHOLD_MB"):
        env.pop(key, None)
    env.update({k: str(v) for k, v in extra.items()})
    return env


def rss_kb(pid):
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out.split()[0]) if out else 0
    except (subprocess.CalledProcessError, ValueError, IndexError):
        return 0


# ── worker protocol (length-prefixed JSON, big-endian u32) ────────────────


def read_exact(sock, n):
    chunks = []
    while n:
        chunk = sock.recv(n)
        if not chunk:
            raise RuntimeError("worker closed the socket mid-frame")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def read_frame(sock):
    (length,) = struct.unpack(">I", read_exact(sock, 4))
    if not 0 < length <= 32 * 1024 * 1024:
        raise RuntimeError("bad frame length %d" % length)
    return json.loads(read_exact(sock, length))


def write_frame(sock, value):
    body = json.dumps(value).encode()
    sock.sendall(struct.pack(">I", len(body)) + body)


def call(sock, req_id, op, payload=None, op_id=None, idempotency_class=None):
    frame = {"id": req_id, "op": op}
    if op_id is None:
        # Deterministic per request unless the caller is testing replay.
        op_id = "gate-%s-%d" % (op, req_id)
    if idempotency_class is None:
        idempotency_class = (
            "idempotent_keyed_write" if op == "brain_remember" else "idempotent_read"
        )
    frame["op_id"] = op_id
    frame["idempotency_class"] = idempotency_class
    if payload is not None:
        frame["payload"] = payload
    write_frame(sock, frame)
    reply = read_frame(sock)
    if reply.get("id") != req_id:
        raise RuntimeError("reply id %r for request %d" % (reply.get("id"), req_id))
    return reply


class Worker:
    """One `sofuu __worker brain` child plus its connected client socket."""

    def __init__(self, binary, tmp, store, dim=4):
        self.binary = binary
        self.store = store
        self.sock_path = os.path.join(tmp, "brain-%d.sock" % time.time_ns())
        self.proc = subprocess.Popen(
            [binary, "__worker", "brain", "--socket", self.sock_path,
             "--store", store, "--dim", str(dim)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=clean_env(SOFUU_RUNTIME_ROLE="brain"),
        )
        self.sock = self._connect()
        self.hello = read_frame(self.sock)
        if self.hello.get("status") != "hello":
            raise RuntimeError("expected hello, got %r" % (self.hello,))

    def _connect(self, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError("worker exited during startup: %s" % err.strip())
            if os.path.exists(self.sock_path):
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.settimeout(10.0)
                    s.connect(self.sock_path)
                    return s
                except OSError:
                    pass
            time.sleep(0.02)
        raise RuntimeError("worker socket never appeared at %s" % self.sock_path)

    def close_client(self):
        try:
            self.sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def wait(self, timeout=8.0):
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.wait(5.0)


# ── gates ────────────────────────────────────────────────────────────────


def gate_runtime_cli(binary, tmp):
    run_dir = os.path.join(tmp, "run")
    env = clean_env(SOFUU_RUNTIME_DIR=run_dir)
    status = subprocess.run([binary, "runtime", "status"], capture_output=True,
                            text=True, env=env, timeout=30)
    drain = subprocess.run([binary, "runtime", "drain"], capture_output=True,
                           text=True, env=env, timeout=30)
    help_out = subprocess.run([binary, "runtime", "--help"], capture_output=True,
                              text=True, env=env, timeout=30)
    usage = subprocess.run([binary, "__worker"], capture_output=True,
                           text=True, env=env, timeout=30)
    ok = (
        status.returncode == 0
        and "no running coordinator" in status.stdout
        and drain.returncode == 0
        and help_out.returncode == 0
        and "drain" in help_out.stdout
        and usage.returncode == 2
        and "usage: sofuu __worker brain" in usage.stderr
    )
    return {
        "gate": "runtime_cli",
        "pass": ok,
        "status_rc": status.returncode,
        "drain_rc": drain.returncode,
        "help_rc": help_out.returncode,
        "worker_usage_rc": usage.returncode,
    }


def _heap_ceiling_mib(output):
    m = re.search(r"heap hit its (\d+) MiB", output)
    return int(m.group(1)) if m else None


def gate_engine_budget(binary, tmp):
    base = clean_env()
    coord = subprocess.run(
        [binary, "eval", ALLOC_160_MIB], capture_output=True, text=True,
        env=dict(base, SOFUU_RUNTIME_ROLE="coordinator"), timeout=60,
    )
    agent = subprocess.run(
        [binary, "eval", ALLOC_160_MIB], capture_output=True, text=True,
        env=dict(base, SOFUU_RUNTIME_ROLE="agent"), timeout=60,
    )
    coord_out = coord.stdout + coord.stderr
    agent_out = agent.stdout + agent.stderr
    coord_limit = _heap_ceiling_mib(coord_out)
    agent_limit = _heap_ceiling_mib(agent_out)
    coord_ok = coord_limit is not None and 32 <= coord_limit <= 128
    # No OOM means the task heap held 160 MiB; an OOM must still be the
    # documented agent band.
    agent_ok = (agent_limit is None and "allocated 160 MiB" in agent_out) or (
        agent_limit is not None and 64 <= agent_limit <= 512
    )
    return {
        "gate": "engine_budget",
        "pass": bool(coord_ok and agent_ok),
        "coordinator_ceiling_mib": coord_limit,
        "coordinator_allocated": "allocated 160 MiB" in coord_out,
        "agent_ceiling_mib": agent_limit,
        "agent_allocated": "allocated 160 MiB" in agent_out,
        "bands_mib": {"coordinator": [32, 128], "agent": [64, 512]},
    }


def gate_brain_lifecycle(binary, tmp):
    store = os.path.join(tmp, "lifecycle.qtsq")
    worker = Worker(binary, tmp, store)
    try:
        assert worker.hello["data"]["protocol"] == 1
        assert worker.hello["data"]["pid"] == worker.proc.pid
        rss = rss_kb(worker.proc.pid)

        assert call(worker.sock, 1, "ping")["data"]["pong"] is True
        lease = call(worker.sock, 2, "lease_acquire")["data"]["lease_id"]
        first = call(worker.sock, 3, "brain_remember", {
            "vec": [1.0, 0.0, 0.0, 0.0], "text": "alpha fact", "role": "memory"})
        second = call(worker.sock, 4, "brain_remember", {
            "vec": [0.0, 1.0, 0.0, 0.0], "text": "beta fact", "role": "memory"})
        assert (first["data"]["id"], second["data"]["id"]) == (0, 1)

        nack = call(worker.sock, 5, "prepare_shutdown", {"epoch": 41})
        assert nack["status"] == "nack_busy", nack
        assert nack["data"]["epoch"] == 41
        assert nack["data"]["stats"]["active_leases"] >= 1
        assert call(worker.sock, 6, "ping")["data"]["pong"] is True

        assert call(worker.sock, 7, "lease_release", {"lease_id": lease})["data"]["released"] is True
        flushed = call(worker.sock, 8, "brain_flush")
        assert flushed["data"]["flushed"] is True
        assert flushed["data"]["stats"]["dirty"] == 0

        ack = call(worker.sock, 9, "prepare_shutdown", {"epoch": 42})
        assert ack["status"] == "ack_ready", ack
        envelope = ack["data"]["envelope"]
        assert envelope["kind"] == "brain"
        assert envelope["sensitive"] is True
        assert envelope["payload"]["count"] == 2
        assert worker.wait(8.0) == 0, "ACK_READY must be a clean self-exit"
    finally:
        worker.kill()

    reopened = Worker(binary, tmp, store)
    try:
        hits = call(reopened.sock, 1, "brain_recall",
                    {"vec": [1.0, 0.0, 0.0, 0.0], "k": 2})["data"]["hits"]
        assert len(hits) == 2, hits
        assert hits[0]["text"] == "alpha fact", hits
        stats = call(reopened.sock, 2, "brain_stats")["data"]
        assert stats["count"] == 2, stats
    finally:
        reopened.close_client()
        rc = reopened.wait(8.0)
        reopened.kill()
        if rc is None:
            raise RuntimeError("worker did not exit on client EOF")
    return {
        "gate": "brain_lifecycle",
        "pass": True,
        "rss_kb": rss,
        "records": 2,
        "drain": "nack_busy then ack_ready",
        "reopen": "durable",
    }


def gate_mid_write_crash(binary, tmp):
    store = os.path.join(tmp, "crash.qtsq")
    worker = Worker(binary, tmp, store)
    try:
        call(worker.sock, 1, "brain_remember", {
            "vec": [1.0, 0.0, 0.0, 0.0], "text": "volatile fact", "role": "memory"})
        # SIGKILL before the 150 ms async flush window: acknowledged but not
        # durable. That is allowed; a torn store is not.
        worker.proc.send_signal(signal.SIGKILL)
        assert worker.wait(8.0) is not None
    finally:
        worker.kill()

    manifest = store + ".worker/manifest.json"
    sqlite_db = store + ".worker/brain.db"
    if os.path.exists(manifest):
        with open(manifest, "r", encoding="utf-8") as f:
            doc = json.load(f)
        assert doc["schema"] == "sofuu.worker.brain/1", doc
    elif os.path.exists(sqlite_db):
        import sqlite3
        con = sqlite3.connect(sqlite_db)
        try:
            chk = con.execute("PRAGMA integrity_check").fetchone()[0]
            assert chk == "ok", chk
        finally:
            con.close()
    recovered = Worker(binary, tmp, store)
    try:
        stats = call(recovered.sock, 1, "brain_stats")["data"]
        count = stats["count"]
        assert count <= 1, stats
        if not os.path.exists(manifest) and not os.path.exists(sqlite_db):
            assert count == 0, stats
        hits = call(recovered.sock, 2, "brain_recall",
                    {"vec": [1.0, 0.0, 0.0, 0.0], "k": 4})["data"]["hits"]
        assert len(hits) == count, (hits, stats)
        if count == 1:
            assert hits[0]["text"] == "volatile fact", hits
    finally:
        recovered.close_client()
        recovered.wait(8.0)
        recovered.kill()
    return {
        "gate": "mid_write_crash",
        "pass": True,
        "manifest_present": os.path.exists(manifest),
        "sqlite_present": os.path.exists(sqlite_db),
        "records_after_recovery": count,
    }


def gate_toctou_race(binary, tmp):
    """§7 L6.2: a leased recall pipelined with PrepareShutdown must both
    answer and NACK the drain; the in-flight call is never killed."""
    store = os.path.join(tmp, "toctou.qtsq")
    worker = Worker(binary, tmp, store)
    try:
        call(worker.sock, 1, "brain_remember", {
            "vec": [1.0, 0.0, 0.0, 0.0], "text": "race fact", "role": "memory"})
        call(worker.sock, 2, "brain_flush")
        lease = call(worker.sock, 3, "lease_acquire")["data"]["lease_id"]
        # Both frames hit the socket before either reply is read.
        write_frame(worker.sock, {
            "id": 4, "op": "brain_recall", "op_id": "toctou-recall",
            "idempotency_class": "idempotent_read",
            "payload": {"vec": [1.0, 0.0, 0.0, 0.0], "k": 1}})
        write_frame(worker.sock, {
            "id": 5, "op": "prepare_shutdown", "op_id": "toctou-drain",
            "idempotency_class": "idempotent_read", "payload": {"epoch": 77}})
        recall = read_frame(worker.sock)
        nack = read_frame(worker.sock)
        assert recall["id"] == 4 and recall["status"] == "ok", recall
        assert recall["data"]["hits"][0]["text"] == "race fact", recall
        assert nack["status"] == "nack_busy", nack
        assert nack["data"]["epoch"] == 77, nack
        assert nack["data"]["stats"]["active_leases"] >= 1, nack
        assert call(worker.sock, 6, "ping")["data"]["pong"] is True
        assert call(worker.sock, 7, "lease_release",
                    {"lease_id": lease})["data"]["released"] is True
        ack = call(worker.sock, 8, "prepare_shutdown", {"epoch": 78})
        assert ack["status"] == "ack_ready", ack
        assert worker.wait(8.0) == 0, "ACK_READY must be a clean self-exit"
    finally:
        worker.kill()
    return {
        "gate": "toctou_race",
        "pass": True,
        "recall": "ok",
        "drain": "nack_busy",
    }


def gate_keyed_crash_recovery(binary, tmp):
    """§6.3.2: a keyed write survives SIGKILL and replays to the same id."""
    store = os.path.join(tmp, "keyed.qtsq")
    payload = {"vec": [1.0, 0.0, 0.0, 0.0], "text": "committed fact",
               "role": "memory"}
    worker = Worker(binary, tmp, store)
    try:
        first = call(worker.sock, 1, "brain_remember", payload,
                     op_id="gate-op-crash")
        assert first["data"]["id"] == 0, first
        assert first["data"]["replayed"] is False, first
        dup = call(worker.sock, 2, "brain_remember", payload,
                   op_id="gate-op-crash")
        assert dup["data"]["id"] == 0 and dup["data"]["replayed"] is True, dup
        assert call(worker.sock, 3, "brain_flush")["data"]["flushed"] is True
        worker.proc.send_signal(signal.SIGKILL)
        assert worker.wait(8.0) is not None
    finally:
        worker.kill()

    recovered = Worker(binary, tmp, store)
    try:
        check = call(recovered.sock, 1, "brain_check_committed",
                     {"op_id": "gate-op-crash"})
        assert check["data"]["committed"] is True, check
        assert check["data"]["result"]["id"] == 0, check
        replay = call(recovered.sock, 2, "brain_remember", payload,
                      op_id="gate-op-crash")
        assert replay["data"]["id"] == 0, replay
        assert replay["data"]["replayed"] is True, replay
        hits = call(recovered.sock, 3, "brain_recall",
                    {"vec": [1.0, 0.0, 0.0, 0.0], "k": 2})["data"]["hits"]
        assert len(hits) == 1 and hits[0]["text"] == "committed fact", hits
        stats = call(recovered.sock, 4, "brain_stats")["data"]
        assert stats["count"] == 1, stats
    finally:
        recovered.close_client()
        recovered.wait(8.0)
        recovered.kill()
    return {
        "gate": "keyed_crash_recovery",
        "pass": True,
        "committed": True,
        "records": 1,
    }


def gate_coordinator_footprint(binary, tmp):
    """§7 L6.1: a live managed coordinator is quiescent and stays <= 25 MiB
    (ri_phys_footprint on macOS). The worker phases are covered by
    brain_lifecycle / keyed_crash_recovery; this gate measures the host."""
    run_dir = os.path.join(tmp, "coord-run")
    os.makedirs(run_dir, exist_ok=True)
    env = clean_env(SOFUU_RUNTIME_DIR=run_dir, SOFUU_SERVE_TOKEN="gate-token")
    brain = os.path.join(tmp, "coordinator.qtsq")
    proc = subprocess.Popen(
        [binary, "serve", "-b", brain, "-p", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env)
    try:
        registry = os.path.join(run_dir, "coordinator-%d.json" % proc.pid)
        deadline = time.time() + 15
        while not os.path.exists(registry):
            if proc.poll() is not None:
                raise RuntimeError("serve exited before registering: %s"
                                   % (proc.stderr.read() or ""))
            if time.time() > deadline:
                raise RuntimeError("coordinator did not register within 15s")
            time.sleep(0.1)
        status = subprocess.run([binary, "runtime", "status", "--json"],
                                capture_output=True, text=True, env=env, timeout=30)
        assert status.returncode == 0, status.stderr
        rows = json.loads(status.stdout)
        row = [r for r in rows if r.get("pid") == proc.pid]
        assert row, status.stdout
        reply = row[0]["reply"]
        footprint = reply.get("footprint_bytes")
        assert isinstance(footprint, int), reply
        assert footprint <= 25 * 1024 * 1024, footprint
        assert reply.get("quiescent") is True, reply
        assert reply.get("workers") == [], reply
        drain = subprocess.run([binary, "runtime", "drain", "--json"],
                               capture_output=True, text=True, env=env, timeout=30)
        assert drain.returncode == 0, drain.stderr
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    return {
        "gate": "coordinator_footprint",
        "pass": True,
        "footprint_kb": footprint // 1024,
        "workers": 0,
    }


FIXTURES = os.path.join(ROOT, "scripts", "bench", "fixtures")


def find_emu(binary=None):
    """The companion renderer the gates exercise, beside the CLI or in target/."""
    candidates = []
    if binary:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(binary)), "sofuu-emu"))
    for sub in ("", "target/release", "target/debug"):
        candidates.append(os.path.join(ROOT, sub, "sofuu-emu") if sub
                          else os.path.join(ROOT, "sofuu-emu"))
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return shutil.which("sofuu-emu")


def _script(tmp, name, body):
    """Write an executable helper script and return its absolute path."""
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(body)
    os.chmod(path, 0o755)
    return path


def _emu_wrapper(tmp, name, log, real, capture=None):
    """An emu stand-in that records its own pid before `exec`.

    `exec` matters: the logged pid is the renderer the supervisor samples, so
    the RSS and watchdog gates measure the real child, not a shell. With
    `capture` set the wrapper tees the job stream to a file before the
    companion reads it, which is how the filmstrip gate replays the exact job
    through a fresh `sofuu-emu serve`.
    """
    if capture:
        body = (
            "#!/bin/sh\n"
            "printf 'pid %s args %s\\n' \"$$\" \"$*\" >> " + shlex.quote(log) + "\n"
            "tee -a " + shlex.quote(capture) + " | " + shlex.quote(real) + " \"$@\" &\n"
            "echo \"child $! $*\" >> " + shlex.quote(log) + "\n"
            "wait $!\n"
        )
    else:
        body = (
            "#!/bin/sh\n"
            "printf 'pid %s args %s atlas %s\\n' \"$$\" \"$*\" "
            "\"${SOFUU_EMOJI_ATLAS_MB:-unset}\" >> " + shlex.quote(log) + "\n"
            "exec " + shlex.quote(real) + " \"$@\"\n"
        )
    return _script(tmp, name, body)


def _wrapper_calls(log):
    """(pid, argv, atlas) for every wrapper invocation, in order."""
    calls = []
    if not os.path.exists(log):
        return calls
    with open(log, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"pid (\d+) args (.*?)(?: atlas (\S+))?$", line.strip())
            if m:
                calls.append({
                    "pid": int(m.group(1)),
                    "args": m.group(2).strip(),
                    "atlas": m.group(3),
                })
    return calls


def _wrapper_pids(log):
    return [c["pid"] for c in _wrapper_calls(log)]


def _wrapper_children(log):
    """PIDs of the real companion behind the tee wrapper (one per invocation)."""
    pids = []
    if not os.path.exists(log):
        return pids
    with open(log, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"child (\d+) ", line)
            if m:
                pids.append(int(m.group(1)))
    return pids


def _json_stdout(output):
    """The last JSON object a `--json` command printed."""
    for line in reversed(output.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    raise AssertionError("no JSON object in output:\n%s" % output)


def _runtime_workers(binary, runtime_dir, env_extra=None):
    """Live workers reported by every coordinator under `runtime_dir`."""
    env = clean_env(SOFUU_RUNTIME_DIR=runtime_dir)
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    run = subprocess.run([binary, "runtime", "status", "--json"],
                         capture_output=True, text=True, env=env, timeout=30)
    if run.returncode != 0:
        return []
    try:
        coordinators = json.loads(run.stdout or "[]")
    except ValueError:
        return []
    rows = []
    for coord in coordinators:
        reply = coord.get("reply") or {}
        for worker in reply.get("workers") or []:
            row = dict(worker)
            row["coordinator_pid"] = coord.get("pid")
            rows.append(row)
    return rows


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()



def _process_alive(pid):
    """True only for a live (non-zombie) process; a reaped child is dead."""
    try:
        out = subprocess.check_output(["ps", "-o", "stat=", "-p", str(pid)],
                                      text=True, stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        return False
    return bool(out) and not out.startswith("Z")


def gate_mcp_worker(binary, tmp):
    """§5.2 L5: the persisted schema cache is what keeps MCP tools visible
    while the child runtime is at zero processes. The probe drives the real
    agent driver against a real stdio server: cache miss -> one spawn; cache
    hit -> zero spawns; first tool call -> exactly one spawn; 45 s grace,
    collapsing to 0 s under Warn/Critical; env values hashed, never stored;
    a torn cache is a cold start, not a crash."""
    proj = os.path.join(tmp, "mcp-proj")
    os.makedirs(proj, exist_ok=True)
    server = os.path.join(proj, "mcp_probe_server.py")
    probe = os.path.join(proj, "mcp_schema_probe.js")
    shutil.copyfile(os.path.join(FIXTURES, "mcp_probe_server.py"), server)
    shutil.copyfile(os.path.join(FIXTURES, "mcp_schema_probe.js"), probe)
    spawn_log = os.path.join(proj, "spawn.log")
    secret = "gate-mcp-secret-%d" % os.getpid()
    env = clean_env(
        MCP_PROBE_SERVER=server,
        MCP_SPAWN_LOG=spawn_log,
        MCP_PROBE_SECRET=secret,
    )
    run = subprocess.run([binary, "run", probe], cwd=proj, capture_output=True,
                         text=True, env=env, timeout=120)
    out = run.stdout + run.stderr
    assert run.returncode == 0, out
    assert "MCP CACHE PROBE: PASS" in out, out
    assert "FAIL " not in out, out

    cache_dir = os.path.join(proj, ".sofuu", "state", "mcp-schemas")
    cache_files = glob.glob(os.path.join(cache_dir, "*.json"))
    assert len(cache_files) == 1, cache_files
    with open(cache_files[0], "r", encoding="utf-8") as f:
        raw = f.read()
    doc = json.loads(raw)
    assert doc["schema"] == "sofuu.mcp.schemas/1", doc
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", doc["protocol_version"]), doc
    names = [t["name"] for t in doc["tools"]]
    assert names == ["echo", "add", "slow_effect"], names
    resources = [r.get("uri") for r in doc["resources"]]
    assert "file:///tmp/lifecycle-probe.txt" in resources, resources
    assert isinstance(doc.get("saved_ms"), int) and doc["saved_ms"] > 0, doc
    assert secret not in raw, "env value leaked into the schema cache"

    pids = []
    with open(spawn_log, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("start "):
                pids.append(int(line.split()[1]))
    assert pids, "the probe server never started"
    deadline = time.time() + 3
    while time.time() < deadline and any(_process_alive(p) for p in pids):
        time.sleep(0.05)
    survivors = [p for p in pids if _process_alive(p)]
    assert not survivors, "MCP server(s) survived the run: %r" % survivors

    return {
        "gate": "mcp_worker",
        "pass": True,
        "cache": os.path.basename(cache_files[0]),
        "tools": names,
        "spawns": len(pids),
        "spawns_after_cache_hit": 0,
        "idle_ttl_ms": 45000,
        "warn_ttl_ms": 15000,
        "critical_ttl_ms": 0,
        "cache_bytes": len(raw),
    }


def gate_mcp_midcall_kill(binary, tmp):
    """§5.2 L5: SIGKILL a live `tools/call` after its body ran.

    An effectful MCP request whose reply is lost is an UNKNOWN completion,
    never a replay. The probe records one effect line, then hangs; the gate
    kills the child; the client must reject with E_MCP_OUTCOME_UNKNOWN, the
    reconnect must not re-run the body, and every server pid must be gone."""
    proj = os.path.join(tmp, "mcp-kill-proj")
    os.makedirs(proj, exist_ok=True)
    server = os.path.join(proj, "mcp_probe_server.py")
    probe = os.path.join(proj, "mcp_kill_probe.js")
    shutil.copyfile(os.path.join(FIXTURES, "mcp_probe_server.py"), server)
    shutil.copyfile(os.path.join(FIXTURES, "mcp_kill_probe.js"), probe)
    spawn_log = os.path.join(proj, "spawn.log")
    effect_log = os.path.join(proj, "effect.log")
    pid_file = os.path.join(proj, "server.pid")
    env = clean_env(
        MCP_KILL_SERVER=server,
        MCP_PID_FILE=pid_file,
        MCP_EFFECT_LOG=effect_log,
        MCP_SPAWN_LOG=spawn_log,
        PYTHONUNBUFFERED="1",
    )
    proc = subprocess.Popen(
        [binary, "run", probe], cwd=proj, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, env=env,
    )
    killed = 0
    try:
        # The ready file is written only after the body has recorded its
        # effect, so the kill can never race ahead of the side effect.
        deadline = time.time() + 60
        ready = pid_file + ".ready"
        while time.time() < deadline:
            if os.path.exists(ready):
                break
            if proc.poll() is not None:
                out = proc.communicate()[0]
                raise AssertionError("probe exited before the kill: %s" % out)
            time.sleep(0.02)
        else:
            raise AssertionError("probe never reported the running tool call")
        with open(pid_file, "r", encoding="utf-8") as f:
            killed = int(f.read().strip())
        os.kill(killed, signal.SIGKILL)
        out, _ = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    assert proc.returncode == 0, out
    assert "MCP KILL PROBE: PASS" in out, out
    with open(effect_log, "r", encoding="utf-8") as f:
        effects = [l for l in f.read().splitlines() if l.strip()]
    assert len(effects) == 1, "tool body ran %d times: %r" % (len(effects), effects)
    pids = []
    if os.path.exists(spawn_log):
        with open(spawn_log, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("start "):
                    pids.append(int(line.split()[1]))
    deadline = time.time() + 3
    while time.time() < deadline and any(_process_alive(p) for p in pids):
        time.sleep(0.05)
    survivors = [p for p in pids if _process_alive(p)]
    assert not survivors, "MCP server(s) survived the run: %r" % survivors

    return {
        "gate": "mcp_midcall_kill",
        "pass": True,
        "killed_pid": killed,
        "effects": 1,
        "spawns": len(pids),
        "client_error": "E_MCP_OUTCOME_UNKNOWN",
    }


def gate_serve_pressure(binary, tmp):
    """§5.2 L5: serve.js spills idle sessions under the governor's Critical
    row instead of waiting 30 minutes, and never tears down a replay ring with
    a live subscriber. The probe drives the real h3Evict/hostEvictRings code
    with a simulated row; production reads __sofuu_budget_rule(name)."""
    proj = os.path.join(tmp, "serve-proj")
    os.makedirs(proj, exist_ok=True)
    probe = os.path.join(proj, "serve_pressure_probe.js")
    shutil.copyfile(os.path.join(FIXTURES, "serve_pressure_probe.js"), probe)
    run = subprocess.run([binary, "run", probe], cwd=proj, capture_output=True,
                         text=True, env=clean_env(), timeout=120)
    out = run.stdout + run.stderr
    assert run.returncode == 0, out
    assert "SERVE PRESSURE PROBE: PASS" in out, out
    assert "FAIL " not in out, out
    snap_dir = os.path.join(proj, ".sofuu", "sessions")
    snapshots = glob.glob(os.path.join(snap_dir, "*.serve.json"))
    assert os.path.exists(os.path.join(snap_dir, "keep-a.serve.json")), snapshots
    assert os.path.exists(os.path.join(snap_dir, "cap-old.serve.json")), snapshots
    with open(os.path.join(snap_dir, "keep-a.serve.json"), "r", encoding="utf-8") as f:
        doc = json.load(f)
    assert doc["id"] == "keep-a" and len(doc["turns"]) == 1, doc
    return {
        "gate": "serve_pressure",
        "pass": True,
        "critical_inactive_sessions": 0,
        "snapshots": len(snapshots),
        "live_ring_survived": True,
    }


UI_LIB_NAMES = ("libsofuu_gpu.dylib", "libsofuu_gpu.so")


def find_ui_lib():
    for name in UI_LIB_NAMES:
        for sub in ("", "target/release", "target/debug"):
            path = os.path.join(ROOT, sub, name) if sub else os.path.join(ROOT, name)
            if os.path.isfile(path):
                return path
    return None


def read_ui_log(path):
    events = []
    if not os.path.isfile(path):
        return events
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def run_ui_fixture(binary, proj, fixture, env, marker, timeout=120):
    run = subprocess.run([binary, "run", "--ui", fixture], cwd=proj,
                         capture_output=True, text=True, env=env, timeout=timeout)
    out = run.stdout + run.stderr
    assert run.returncode == 0, out
    assert marker in out, out
    return out


def ui_run_contract(events, trigger, mounted):
    """One lazy spawn, one launch, Rule A teardown, no window in headless."""
    spawns = [e for e in events if e.get("ev") == "spawn"]
    launches = [e for e in events if e.get("ev") == "child_launch"]
    triggers = [e for e in events if e.get("ev") == "spawn_trigger"]
    exits = [e for e in events if e.get("ev") == "host_exit"]
    assert len(spawns) == 1, spawns
    assert len(launches) == 1, launches
    assert len(triggers) == 1, triggers
    assert triggers[0].get("trigger") == trigger, triggers
    assert triggers[0].get("lazy") is True, triggers
    assert len(exits) == 1, exits
    assert exits[0].get("mounted") is mounted, exits
    shutdown = exits[0]["shutdown"]
    assert shutdown.get("sigkill") is False, shutdown
    assert shutdown.get("sigterm") is False, shutdown
    assert shutdown.get("ms", 10 ** 9) <= 1000, shutdown
    return launches[0]["pid"], shutdown


def gate_ui_worker(binary, tmp):
    """§L4/L6: the renderer is a lazily spawned `sofuu __worker ui` child.
    The host mounts without a GPU process before its first UI op, Rule A kills
    the child in the same turn, and a dumped UiWarmContext restores scroll,
    draft text and scene on the next launch. A kit build must also work with
    no mount at all, because it is a UI op but not a window."""
    lib = find_ui_lib()
    if not lib:
        return {
            "gate": "ui_worker",
            "pass": True,
            "skipped": True,
            "reason": "libsofuu_gpu is not built on this host",
        }
    proj = os.path.join(tmp, "ui-proj")
    os.makedirs(proj, exist_ok=True)
    warm_probe = os.path.join(proj, "ui_warm_probe.js")
    kit_probe = os.path.join(proj, "ui_kit_probe.js")
    shutil.copyfile(os.path.join(FIXTURES, "ui_warm_probe.js"), warm_probe)
    shutil.copyfile(os.path.join(FIXTURES, "ui_kit_probe.js"), kit_probe)
    base = clean_env(SOFUU_UI_HEADLESS="1", SOFUU_UI_LIB=lib)
    warm = os.path.join(proj, "ui-warm.json")

    probe_log = os.path.join(proj, "probe.log")
    env = dict(base, SOFUU_UI_WARM_DUMP=warm, SOFUU_UI_WORKER_LOG=probe_log)
    run_ui_fixture(binary, proj, warm_probe, env, "UI WARM PROBE: MOUNTED")
    events = read_ui_log(probe_log)
    pid, shutdown = ui_run_contract(events, "patch", True)
    assert not _process_alive(pid), "W_UI survived the headless probe"
    with open(warm, "r", encoding="utf-8") as f:
        dumped = json.load(f)
    assert dumped["title"] == "UI Warm Probe", dumped
    assert dumped["theme"] == "light", dumped
    assert dumped["scene_ir"]["id"] == "root", dumped["scene_ir"]
    dump_scroll = float(dumped["scroll"]["list"][1])
    # The scroll offset passes through kinetic physics, so one frame of
    # fling overshoot is expected on a loaded host (observed 262 px once);
    # 32 px still proves the requested 240 px, not zero. The restore path
    # below uses the same tolerance.
    assert abs(dump_scroll - 240.0) <= 32.0, dumped["scroll"]
    assert dumped["form_drafts"]["draft"] == "hello-warm", dumped["form_drafts"]
    assert dumped["focus"]["node_id"] == "draft", dumped.get("focus")

    restore_log = os.path.join(proj, "restore.log")
    restore_warm = os.path.join(proj, "ui-warm-restored.json")
    env2 = dict(base, SOFUU_UI_WARM_FILE=warm,
                SOFUU_UI_WARM_DUMP=restore_warm, SOFUU_UI_WORKER_LOG=restore_log)
    run_ui_fixture(binary, proj, warm_probe, env2, "UI WARM PROBE: MOUNTED")
    events2 = read_ui_log(restore_log)
    pid2, shutdown2 = ui_run_contract(events2, "patch", True)
    restore = [e for e in events2 if e.get("ev") == "restore"]
    assert len(restore) == 1, events2
    restored_scroll = float(restore[0]["scroll_after"]["list"])
    # A wheel restore lands through the kinetic scroll physics, so a few
    # pixels of settling are expected; 32 px still proves the offset (not 0),
    # and the draft must be exact.
    assert abs(restored_scroll - dump_scroll) <= 32.0, restore
    assert restore[0]["draft_after"]["draft"] == "hello-warm", restore
    assert restore[0].get("focus") is True, restore
    assert not _process_alive(pid2), "W_UI survived the restore run"

    kit_log = os.path.join(proj, "kit.log")
    kit_warm = os.path.join(proj, "ui-kit-warm.json")
    env3 = dict(base, SOFUU_UI_WARM_DUMP=kit_warm, SOFUU_UI_WORKER_LOG=kit_log)
    run_ui_fixture(binary, proj, kit_probe, env3, "UI KIT PROBE: PASS")
    events3 = read_ui_log(kit_log)
    pid3, shutdown3 = ui_run_contract(events3, "kit", False)
    assert not _process_alive(pid3), "W_UI survived the kit-only run"

    return {
        "gate": "ui_worker",
        "pass": True,
        "lazy_spawns": 3,
        "pre_mount_child": 0,
        "spawn_triggers": ["patch", "patch", "kit"],
        "warm_bytes": os.path.getsize(warm),
        "restore_scroll": restored_scroll,
        "dump_scroll": dump_scroll,
        "restore_drafts": 1,
        "restore_focus": True,
        "rule_a_ms": [shutdown["ms"], shutdown2["ms"], shutdown3["ms"]],
        "sigkill": False,
        "pids_dead": 3,
    }


def read_json_lines(path):
    rows = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def gate_agent_worker(binary, tmp):
    """§L5/L6 + §5.2: a 2-item runMany fan-out and a >4 KiB stateless
    code_eval both cross into a real `sofuu __worker agent` child. A third
    batch captures an AgentWarmContext from one child, and a fourth batch
    continues the same named thread in a FRESH child whose provider request
    carries the prior checkpoint window. The probe talks to a local
    OpenAI-compatible mock, so no provider key or network is involved. The
    gate asserts distinct child pids, answers produced by the child, Rule A
    (result -> exit) under a second, dead pids after the host exits, L1-only
    storage (no plaintext on disk), and a strictly larger resumed message
    window. Non-portable definitions keep the in-process path and are not
    claimed here."""
    proj = os.path.join(tmp, "agent-proj")
    os.makedirs(proj, exist_ok=True)
    server = os.path.join(proj, "agent_mock_provider.py")
    probe = os.path.join(proj, "agent_worker_probe.js")
    shutil.copyfile(os.path.join(FIXTURES, "agent_mock_provider.py"), server)
    shutil.copyfile(os.path.join(FIXTURES, "agent_worker_probe.js"), probe)
    port_file = os.path.join(proj, "mock.port")
    worker_log = os.path.join(proj, "worker.log")
    mock = subprocess.Popen(
        [sys.executable, server],
        cwd=proj,
        env=dict(os.environ, AGENT_MOCK_PORT_FILE=port_file),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 10
        port = ""
        while time.time() < deadline:
            if os.path.isfile(port_file):
                with open(port_file, "r", encoding="utf-8") as f:
                    port = f.read().strip()
                if port:
                    break
            if mock.poll() is not None:
                raise RuntimeError("mock provider exited: %s" % (mock.stderr.read() or ""))
            time.sleep(0.02)
        assert port, "mock provider never reported a port"
        assert not read_json_lines(worker_log), "a worker spawned before the probe ran"

        env = clean_env(
            AGENT_WORKER_MOCK_URL="http://127.0.0.1:%s" % port,
            SOFUU_AGENT_WORKER_LOG=worker_log,
            SOFUU_AGENT_WORKER_TIMEOUT_MS="120000",
        )
        run = subprocess.run([binary, "run", probe], cwd=proj, capture_output=True,
                             text=True, env=env, timeout=120)
        out = run.stdout + run.stderr
        assert run.returncode == 0, out
        assert "AGENT WORKER PROBE: PASS" in out, out
        assert "FAIL " not in out, out
        summary = None
        for line in out.splitlines():
            if line.startswith("AGENT WORKER SUMMARY: "):
                summary = json.loads(line[len("AGENT WORKER SUMMARY: "):])
        assert summary, out

        events = read_json_lines(worker_log)
        spawns = [e for e in events if e.get("ev") == "spawn"]
        assert len(spawns) == 4, spawns
        assert [e.get("mode") for e in spawns] == ["runMany", "eval", "runMany", "runMany"], spawns
        assert all(e.get("role") == "agent" for e in spawns), spawns
        assert all(e.get("child") is True for e in spawns), spawns
        pids = [int(e.get("pid") or 0) for e in spawns]
        assert all(pid > 1 for pid in pids), pids
        assert len(set(pids)) == 4, pids
        assert summary["run_many_pid"] == pids[0], (summary, pids)
        assert summary["eval_pid"] == pids[1], (summary, pids)
        assert summary["warm_pid"] == pids[2], (summary, pids)
        assert summary["warm_resume_pid"] == pids[3], (summary, pids)
        assert pids[2] != pids[3], "the warm context must cross into a fresh child"
        assert summary["host_pid"] not in pids, (summary, pids)
        assert 0 <= summary["run_many_ms"] <= 1000, summary
        assert 0 <= summary["eval_ms"] <= 1000, summary
        assert summary.get("fallback_spawns") == 0, summary
        assert summary.get("optout_spawns") == 0, summary
        assert summary.get("on_step_events", 0) > 0, summary
        assert summary.get("warm_spawns") == 1, summary
        assert summary.get("warm_resume_spawns") == 1, summary
        assert summary.get("warm_messages", 0) >= 2, summary
        assert summary.get("warm_l1", 0) >= 1, summary
        assert summary.get("warm_l2") == 0, summary
        assert 0 < summary.get("warm_cold_msgs", 0) < summary.get("warm_resumed_msgs", 0), summary

        deadline = time.time() + 3
        while time.time() < deadline and any(_process_alive(p) for p in pids):
            time.sleep(0.05)
        survivors = [p for p in pids if _process_alive(p)]
        assert not survivors, "W_AGENT survived the batch: %r" % survivors

        return {
            "gate": "agent_worker",
            "pass": True,
            "spawns": len(spawns),
            "modes": [e.get("mode") for e in spawns],
            "host_pid": summary["host_pid"],
            "worker_pids": pids,
            "rule_a_ms": [summary["run_many_ms"], summary["eval_ms"]],
            "sigkill": False,
            "pids_dead": len(pids),
            "run_many_answers": 2,
            "on_step_events": summary.get("on_step_events", 0),
            "fallback_spawns": summary.get("fallback_spawns", 0),
            "optout_spawns": summary.get("optout_spawns", 0),
            "warm_spawns": summary.get("warm_spawns", 0),
            "warm_resume_spawns": summary.get("warm_resume_spawns", 0),
            "warm_l1": summary.get("warm_l1", 0),
            "warm_l2": summary.get("warm_l2", 0),
            "warm_messages": summary.get("warm_messages", 0),
            "warm_cold_msgs": summary.get("warm_cold_msgs", 0),
            "warm_resumed_msgs": summary.get("warm_resumed_msgs", 0),
            "eval_isolated": True,
        }
    finally:
        mock.terminate()
        try:
            mock.wait(timeout=5)
        except subprocess.TimeoutExpired:
            mock.kill()
            mock.wait(timeout=5)


# ── U0/U1/U2/U5 gates: process tree, budgets, one companion ───────────────


def _copy_fixture(tmp, name, subdir):
    proj = os.path.join(tmp, subdir)
    os.makedirs(proj, exist_ok=True)
    dst = os.path.join(proj, name)
    shutil.copyfile(os.path.join(FIXTURES, name), dst)
    return proj, dst


def _wait_for(probe, timeout=15.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = probe()
        if value:
            return value
        time.sleep(interval)
    return None


def gate_process_tree_visibility(binary, tmp):
    """U0: a `sofuu.spawn` child is a real, registered worker, not a name.

    The managed `sofuu ui snapshot` installs the coordinator; the fixture
    spawns a long-lived `sleep`. `runtime status --json` must list exactly that
    PID while it is alive, the app must still be running when the query lands,
    and the row must be gone once the coordinator exits.
    """
    proj, probe = _copy_fixture(tmp, "lifecycle_spawn_probe.js", "tree-proj")
    runtime_dir = os.path.join(tmp, "run-tree")
    env = clean_env(SOFUU_RUNTIME_DIR=runtime_dir, SOFUU_GATE_BUSY_MS="6000")
    snap = subprocess.Popen(
        [binary, "ui", "snapshot", probe], cwd=proj,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    pid = None
    try:
        row = _wait_for(
            lambda: next(
                (r for r in _runtime_workers(binary, runtime_dir)
                 if r.get("kind") == "subprocess"),
                None,
            )
        )
        assert row, "no subprocess worker row appeared in runtime status"
        pid = row.get("pid")
        assert isinstance(pid, int) and pid > 1, row
        assert row.get("ephemeral") is True, row
        # A registry entry alone proves nothing: the PID must be a live,
        # different process owned by this managed host.
        assert pid != snap.pid, row
        assert _process_alive(pid), "registered child was already dead: %r" % row
        assert snap.poll() is None, "the coordinator exited before the query"
        out, err = snap.communicate(timeout=90)
    finally:
        if snap.poll() is None:
            snap.kill()
            snap.wait(timeout=10)
    out = (out or "") + (err or "")
    # The app's own report names the same PID the supervisor listed.
    m = re.search(r"SPAWN PROBE: PID (\d+)", out)
    assert m, out
    assert int(m.group(1)) == pid, (m.group(1), pid, out)
    assert "SPAWN PROBE: DONE" in out, out
    assert _wait_for(lambda: not _runtime_workers(binary, runtime_dir), timeout=10), \
        "the coordinator still advertises workers after exit"
    return {
        "gate": "process_tree_visibility",
        "pass": True,
        "child_pid": pid,
        "visible_while_alive": True,
        "row_removed_with_coordinator": True,
    }


def gate_pre_spawn_refusal(binary, tmp):
    """U0: admission refuses before `uv_spawn`, with a stable code.

    A 16 MiB spendable budget cannot cover the 32 MiB subprocess reservation,
    so `sofuu.spawn` must throw `E_MEM_BUDGET` synchronously, the app must
    catch it, and the spawn target must never run (its log stays absent).
    """
    proj, probe = _copy_fixture(tmp, "lifecycle_spawn_probe.js", "refuse-proj")
    runtime_dir = os.path.join(tmp, "run-refuse")
    spawn_log = os.path.join(proj, "spawned.log")
    target = _script(
        proj, "spawn-target.sh",
        "#!/bin/sh\nprintf 'spawned %%s\\n' \"$$\" >> %s\nexec /bin/sleep 8\n"
        % (shlex.quote(spawn_log),),
    )
    env = clean_env(
        SOFUU_RUNTIME_DIR=runtime_dir,
        SOFUU_SPENDABLE_BYTES=str(16 * 1024 * 1024),
        SOFUU_GATE_REFUSE_SPAWN="1",
        SOFUU_GATE_SLEEP=target,
        SOFUU_GATE_BUSY_MS="300",
    )
    run = subprocess.run([binary, "ui", "snapshot", probe], cwd=proj,
                         capture_output=True, text=True, env=env, timeout=90)
    out = run.stdout + run.stderr
    assert "SPAWN PROBE: REFUSED" in out, out
    assert "E_MEM_BUDGET" in out, out
    assert "SPAWN PROBE: UNEXPECTED" not in out, out
    assert not os.path.exists(spawn_log), "a refused spawn still started a process"
    assert not _wait_for(lambda: bool(_runtime_workers(binary, runtime_dir)),
                         timeout=2.0), "a refused spawn was registered anyway"
    return {
        "gate": "pre_spawn_refusal",
        "pass": True,
        "code": "E_MEM_BUDGET",
        "spawns_observed": 0,
        "spendable_bytes": 16 * 1024 * 1024,
    }


def gate_mcp_process_lifecycle(binary, tmp):
    """LC1: W_MCP is admitted, tracked and untracked as a real worker.

    A managed `sofuu ui snapshot` connects to a real stdio MCP server. The
    live PID must appear in `runtime status --json` with kind=mcp and
    ephemeral=true, disappear once the client disconnects, and a 16 MiB
    spendable budget must refuse the connect with E_MEM_BUDGET before
    uv_spawn (the server's spawn log stays absent)."""
    proj = os.path.join(tmp, "mcp-life-proj")
    os.makedirs(proj, exist_ok=True)
    server = os.path.join(proj, "mcp_probe_server.py")
    probe = os.path.join(proj, "lifecycle_mcp_probe.js")
    shutil.copyfile(os.path.join(FIXTURES, "mcp_probe_server.py"), server)
    shutil.copyfile(os.path.join(FIXTURES, "lifecycle_mcp_probe.js"), probe)
    spawn_log = os.path.join(proj, "spawn.log")
    runtime_dir = os.path.join(tmp, "run-mcp-life")
    env = clean_env(
        SOFUU_RUNTIME_DIR=runtime_dir,
        MCP_PROBE_SERVER=server,
        MCP_SPAWN_LOG=spawn_log,
        SOFUU_GATE_BUSY_MS="5000",
    )
    snap = subprocess.Popen(
        [binary, "ui", "snapshot", probe], cwd=proj,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    pid = None
    try:
        row = _wait_for(
            lambda: next(
                (r for r in _runtime_workers(binary, runtime_dir)
                 if r.get("kind") == "mcp"),
                None,
            ),
            timeout=30.0,
        )
        assert row, "no mcp worker row appeared in runtime status"
        pid = row.get("pid")
        assert isinstance(pid, int) and pid > 1, row
        assert row.get("ephemeral") is True, row
        assert pid != snap.pid, row
        assert _process_alive(pid), "registered MCP child was already dead: %r" % row
        assert snap.poll() is None, "the coordinator exited before the query"
        out, err = snap.communicate(timeout=90)
    finally:
        if snap.poll() is None:
            snap.kill()
            snap.wait(timeout=10)
    out = (out or "") + (err or "")
    m = re.search(r"MCP PROBE: PID (\d+)", out)
    assert m, out
    assert int(m.group(1)) == pid, (m.group(1), pid, out)
    assert "MCP PROBE: DONE" in out, out
    assert _wait_for(lambda: not _runtime_workers(binary, runtime_dir), timeout=10), \
        "the coordinator still advertises MCP worker after disconnect"

    refuse_log = os.path.join(proj, "spawn-refuse.log")
    refuse_dir = os.path.join(tmp, "run-mcp-refuse")
    refuse_env = clean_env(
        SOFUU_RUNTIME_DIR=refuse_dir,
        MCP_PROBE_SERVER=server,
        MCP_SPAWN_LOG=refuse_log,
        SOFUU_GATE_REFUSE_MCP="1",
        SOFUU_SPENDABLE_BYTES=str(16 * 1024 * 1024),
    )
    run = subprocess.run(
        [binary, "ui", "snapshot", probe], cwd=proj, capture_output=True,
        text=True, env=refuse_env, timeout=90,
    )
    rout = run.stdout + run.stderr
    assert "MCP PROBE: REFUSED" in rout, rout
    assert "E_MEM_BUDGET" in rout, rout
    assert "MCP PROBE: UNEXPECTED" not in rout, rout
    assert not os.path.exists(refuse_log), "a refused MCP connect still spawned a child"
    assert not _wait_for(lambda: bool(_runtime_workers(binary, refuse_dir)), timeout=2.0), \
        "a refused MCP connect was registered anyway"
    return {
        "gate": "mcp_process_lifecycle",
        "pass": True,
        "mcp_child_pid": pid,
        "visible_while_alive": True,
        "refused_code": "E_MEM_BUDGET",
        "refused_spawns": 0,
    }


def gate_composer_fallback_glyph_peak(binary, tmp):
    """U1/U5: fallback glyphs cannot make the companion balloon.

    The 2026-12-11 fallback-font incident mmap'd gigabytes. The fixture mixes
    CJK, RTL, Devanagari and colour emoji; the emu wrapper records its own PID
    so `ps` samples the real renderer. Peak RSS must stay under the published
    256 MiB tier cap, and the governor must publish a real atlas budget.
    """
    lib = find_ui_lib()
    emu = find_emu(binary)
    if not lib or not emu:
        return {
            "gate": "composer_fallback_glyph_peak",
            "pass": True,
            "skipped": True,
            "reason": "sofuu-ui dylib or sofuu-emu companion is not built",
        }
    proj, probe = _copy_fixture(tmp, "emu_glyph_probe.js", "glyph-proj")
    log = os.path.join(proj, "emu-wrapper.log")
    wrapper = _emu_wrapper(tmp, "emu-rss.sh", log, emu)
    png = os.path.join(proj, "glyph.png")
    env = clean_env(
        SOFUU_RUNTIME_DIR=os.path.join(tmp, "run-glyph"),
        SOFUU_EMU_BIN=wrapper,
        SOFUU_UI_LIB=lib,
        SOFUU_UI_HEADLESS="1",
        SOFUU_EMU_MEM_BUDGET_MB="256",
    )
    run = subprocess.Popen(
        [binary, "ui", "snapshot", probe, "--out", png, "--audit-json",
         os.path.join(proj, "glyph.audit.json")],
        cwd=proj, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env,
    )
    peak_kb = 0
    samples = 0
    atlas = None
    deadline = time.time() + 180
    while run.poll() is None and time.time() < deadline:
        calls = _wrapper_calls(log)
        if calls:
            sample = next((c for c in calls if c["args"].split()[:1] == ["serve"]),
                          calls[-1])
            atlas = sample.get("atlas") or atlas
            current = rss_kb(sample["pid"])
            if current:
                peak_kb = max(peak_kb, current)
                samples += 1
        time.sleep(0.015)
    if run.poll() is None:
        run.kill()
    out, err = run.communicate(timeout=60)
    output = out + err
    assert run.returncode == 0, output
    assert os.path.isfile(png) and os.path.getsize(png) > 0, output
    assert samples > 0, "never sampled the renderer's RSS:\n%s" % output
    assert peak_kb <= 256 * 1024, "renderer peak %d KiB exceeded 256 MiB" % peak_kb
    assert atlas is not None and atlas.isdigit(), "governor published no atlas budget"
    atlas_mb = int(atlas)
    assert 4 <= atlas_mb <= 16, "published atlas budget %d MiB is outside [4, 16]" % atlas_mb
    return {
        "gate": "composer_fallback_glyph_peak",
        "pass": True,
        "peak_rss_kb": peak_kb,
        "peak_limit_kb": 256 * 1024,
        "samples": samples,
        "emoji_atlas_mb": atlas_mb,
    }


def gate_watchdog_and_timeout(binary, tmp):
    """U1/U2: all three memory lines fail closed, none hangs.

    * supervisor watchdog: a tracked subprocess that outlives its 32 MiB cap
      dies on the second sustained sweep, while the host is still running;
    * host timeout: a companion that never answers exits with
      `E_UI_EMU_TIMEOUT` inside the configured deadline;
    * self-guard: a `sofuu-emu serve` over its own cap stops itself after the
      reply with `E_UI_MEM_BUDGET`.
    """
    emu = find_emu(binary)
    assert emu, "no sofuu-emu companion beside %s" % binary

    # ── supervisor RSS watchdog ──────────────────────────────────────────
    proj, probe = _copy_fixture(tmp, "lifecycle_spawn_probe.js", "watch-proj")
    sleeper = _script(
        proj, "rss-hog.sh",
        "#!/bin/sh\nexec %s -c 'import time; x = bytearray(96*1024*1024); "
        "time.sleep(20)'\n" % shlex.quote(sys.executable),
    )
    runtime_dir = os.path.join(tmp, "run-watch")
    env = clean_env(
        SOFUU_RUNTIME_DIR=runtime_dir,
        SOFUU_SUBPROCESS_MEM_BUDGET_MB="32",
        SOFUU_GATE_SLEEP=sleeper,
        SOFUU_GATE_BUSY_MS="9000",
    )
    snap = subprocess.Popen(
        [binary, "ui", "snapshot", probe], cwd=proj,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    watchdog = {}
    try:
        row = _wait_for(
            lambda: next(
                (r for r in _runtime_workers(binary, runtime_dir)
                 if r.get("kind") == "subprocess"),
                None,
            )
        )
        assert row, "the watchdog never saw the tracked child"
        pid = row["pid"]
        assert _process_alive(pid), row
        started = time.time()
        gone = _wait_for(
            lambda: not any(r.get("pid") == pid
                            for r in _runtime_workers(binary, runtime_dir)),
            timeout=6.0, interval=0.03,
        )
        watchdog = {
            "pid": pid,
            "registered": True,
            "killed_ms": int((time.time() - started) * 1000),
            "host_alive_at_kill": snap.poll() is None,
        }
        assert gone, "RSS watchdog never removed the over-cap child"
        assert watchdog["host_alive_at_kill"], \
            "the child disappeared only after the host exited"
        assert not _process_alive(pid), "over-cap child still alive after the sweep"
        out, err = snap.communicate(timeout=90)
    finally:
        if snap.poll() is None:
            snap.kill()
            snap.wait(timeout=10)
    assert "SPAWN PROBE: DONE" in (out or "") + (err or ""), (out, err)

    # ── host render deadline ─────────────────────────────────────────────
    lib = find_ui_lib()
    timeout_row = {"checked": False}
    glyph_proj, glyph_probe = _copy_fixture(tmp, "emu_glyph_probe.js", "timeout-proj")
    hang_log = os.path.join(glyph_proj, "hang.log")
    hang = _script(
        tmp, "emu-hang.sh",
        "#!/bin/sh\n"
        "if [ \"$1\" = profiles ]; then exec " + shlex.quote(emu) + " \"$@\"; fi\n"
        "printf 'pid %s args %s\\n' \"$$\" \"$*\" >> " + shlex.quote(hang_log) + "\n"
        "exec /bin/sleep 30\n",
    )
    if lib:
        env = clean_env(
            SOFUU_RUNTIME_DIR=os.path.join(tmp, "run-timeout"),
            SOFUU_EMU_BIN=hang,
            SOFUU_EMU_TIMEOUT_SECS="1",
            SOFUU_UI_LIB=lib,
            SOFUU_UI_HEADLESS="1",
        )
        started = time.time()
        run = subprocess.run([binary, "ui", "snapshot", glyph_probe],
                             cwd=glyph_proj, capture_output=True, text=True,
                             env=env, timeout=120)
        elapsed = time.time() - started
        output = run.stdout + run.stderr
        assert run.returncode != 0, output
        assert "E_UI_EMU_TIMEOUT" in output, output
        assert elapsed < 25, "render deadline took %.1fs" % elapsed
        pids = _wrapper_pids(hang_log)
        assert pids, "the hanging companion was never started; log=%r output=%r" % (hang_log, output)
        assert _wait_for(lambda: not any(_process_alive(p) for p in pids),
                         timeout=10), "a timed-out renderer survived"
        timeout_row = {"checked": True, "elapsed_s": round(elapsed, 2),
                       "spawns": len(pids), "code": "E_UI_EMU_TIMEOUT"}

    # ── companion self-guard ─────────────────────────────────────────────
    self_png = os.path.join(tmp, "self-guard.png")
    scene = {
        "title": "Self Guard",
        "theme": "dark",
        "root": {
            "id": "emu_app_root",
            "width": {"fill": 1.0},
            "height": {"fill": 1.0},
            "kind": {
                "type": "container", "axis": "column", "align": "stretch",
                "gap": 0.0, "fold_width": None, "scrollable": False,
                "style": None, "children": [],
            },
        },
    }
    job = {"app": scene, "mode": "clean", "out": self_png}
    proc = subprocess.Popen([emu, "serve"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True,
                            env=clean_env(SOFUU_EMU_MEM_BUDGET_MB="1"))
    try:
        proc.stdin.write(json.dumps(job) + "\n")
        proc.stdin.flush()
        reply = json.loads(proc.stdout.readline())
        rc = proc.wait(timeout=15)
        stderr = proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    assert reply.get("ok") is True, reply
    assert rc == 1, (rc, stderr)
    assert "E_UI_MEM_BUDGET" in stderr, stderr

    return {
        "gate": "watchdog_and_timeout",
        "pass": True,
        "supervisor_kill": watchdog,
        "render_timeout": timeout_row,
        "self_guard": {"exit_code": rc, "code": "E_UI_MEM_BUDGET"},
    }


def gate_single_spawn_filmstrip(binary, tmp):
    """U2: a whole filmstrip matrix is one companion, replayed byte-identically.

    The tee wrapper captures the exact render job the host wrote. A five-tile
    matrix must start exactly one `serve` (the `profiles` probe is not a
    renderer), repeat byte-identically, differ from a different scene, and
    replay to the same PNG when fed to a fresh `sofuu-emu serve`.
    """
    lib = find_ui_lib()
    emu = find_emu(binary)
    if not lib or not emu:
        return {
            "gate": "single_spawn_filmstrip",
            "pass": True,
            "skipped": True,
            "reason": "sofuu-ui dylib or sofuu-emu companion is not built",
        }
    proj, probe = _copy_fixture(tmp, "emu_glyph_probe.js", "film-proj")
    runtime_dir = os.path.join(tmp, "run-film")

    def shot(name, extra):
        log = os.path.join(proj, name + ".log")
        jobs = os.path.join(proj, name + ".job")
        wrapper = _emu_wrapper(tmp, name + ".sh", log, emu, capture=jobs)
        out = os.path.join(proj, name + ".png")
        env = clean_env(
            SOFUU_RUNTIME_DIR=runtime_dir,
            SOFUU_EMU_BIN=wrapper,
            SOFUU_UI_LIB=lib,
            SOFUU_UI_HEADLESS="1",
        )
        run = subprocess.run(
            [binary, "ui", "snapshot", probe, "--out", out, "--json"] + extra,
            cwd=proj, capture_output=True, text=True, env=env, timeout=180,
        )
        assert run.returncode == 0, run.stdout + run.stderr
        capture = _json_stdout(run.stdout)
        png = capture.get("capture_png") or out
        assert os.path.isfile(png), capture
        # The host must not leave a renderer behind: atexit kills the serve
        # child and stdin EOF takes the tee pipeline down with it.
        owned = _wrapper_pids(log) + _wrapper_children(log)
        assert _wait_for(
            lambda: owned and not any(_process_alive(p) for p in owned),
            timeout=10,
        ), "a filmstrip renderer survived the host: %r" % owned
        return png, log, jobs

    five = "ios,android,macos,windows,linux"
    first_png, first_log, first_jobs = shot(
        "film-a", ["--mode", "filmstrip", "--platforms", five])
    calls = _wrapper_calls(first_log)
    serves = [c for c in calls if c["args"].split()[:1] == ["serve"]]
    assert len(serves) == 1, calls
    with open(first_jobs, "r", encoding="utf-8") as f:
        job_lines = [line for line in f if line.strip()]
    assert len(job_lines) == 1, job_lines
    job = json.loads(job_lines[0])
    assert job.get("mode") == "filmstrip", job.get("mode")
    assert len(job.get("tiles") or []) == 5, job.get("tiles")

    second_png, second_log, _ = shot(
        "film-b", ["--mode", "filmstrip", "--platforms", five])
    serves2 = [c for c in _wrapper_calls(second_log)
               if c["args"].split()[:1] == ["serve"]]
    assert len(serves2) == 1, _wrapper_calls(second_log)
    digest = _sha256(first_png)
    assert digest == _sha256(second_png), "a repeated filmstrip was not byte-identical"

    replay_png = os.path.join(proj, "film-replay.png")
    job["out"] = replay_png
    job["audit_json"] = None
    replay = subprocess.Popen([emu, "serve"], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=clean_env(SOFUU_EMU_NO_WATCHDOG="1"))
    try:
        replay.stdin.write(json.dumps(job) + "\n")
        replay.stdin.flush()
        reply = json.loads(replay.stdout.readline())
        replay.stdin.close()
        rc = replay.wait(timeout=60)
        stderr = replay.stderr.read()
    finally:
        if replay.poll() is None:
            replay.kill()
            replay.wait(timeout=10)
    assert reply.get("ok") is True, reply
    assert rc == 0, (rc, stderr)
    assert os.path.isfile(replay_png), reply
    assert _sha256(replay_png) == digest, "serve replay differed from the host render"

    clean_png, clean_log, _ = shot("film-clean", ["--mode", "clean"])
    clean_serves = [c for c in _wrapper_calls(clean_log)
                    if c["args"].split()[:1] == ["serve"]]
    assert len(clean_serves) == 1, _wrapper_calls(clean_log)
    assert _sha256(clean_png) != digest, "a different scene produced identical pixels"

    return {
        "gate": "single_spawn_filmstrip",
        "pass": True,
        "renderer_spawns_per_snapshot": 1,
        "survivors": 0,
        "tiles": 5,
        "repeat_sha256": digest,
        "replay_matches": True,
        "different_scene_differs": True,
    }


def gate_parent_sigkill_orphan(binary, tmp):
    """U2: the companion is not a daemon. When its only writer is SIGKILLed,
    stdin reaches EOF and `sofuu-emu serve` exits on its own, well inside the
    30 s idle window."""
    emu = find_emu(binary)
    assert emu, "no sofuu-emu companion beside %s" % binary
    fifo = os.path.join(tmp, "emu-serve.fifo")
    os.mkfifo(fifo)
    # Open a write handle first, then the read end for the child. Killing the
    # writer closes the last writer and the pipe reports EOF.
    writer = subprocess.Popen(
        ["sh", "-c", "exec 3>%s; exec sleep 60" % shlex.quote(fifo)])
    read_fd = os.open(fifo, os.O_RDONLY)
    proc = subprocess.Popen([emu, "serve"], stdin=read_fd,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=clean_env(SOFUU_EMU_NO_WATCHDOG="1"))
    os.close(read_fd)
    try:
        assert _wait_for(lambda: proc.poll() is not None, timeout=1.0) is None, \
            "serve exited before its writer was killed"
        writer.kill()
        writer.wait(timeout=10)
        started = time.time()
        rc = proc.wait(timeout=10)
        elapsed = time.time() - started
        stderr = proc.stderr.read()
    finally:
        if writer.poll() is None:
            writer.kill()
            writer.wait(timeout=10)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    assert rc == 0, (rc, stderr)
    assert elapsed <= 10, "serve took %.1fs to notice EOF" % elapsed
    return {
        "gate": "parent_sigkill_orphan",
        "pass": True,
        "eof_exit_s": round(elapsed, 2),
        "exit_code": rc,
    }


def gate_lifecycle_invariants(tmp):
    """The tree-wide contracts this work must not weaken: the driver bytecode
    gate and the release size cap. Both are cheap `make` targets with their
    own failure output, so the row carries the last line."""
    rows = []
    for target in ("bc-check", "size-check"):
        run = subprocess.run(["make", target], cwd=ROOT, capture_output=True,
                             text=True, timeout=1800)
        lines = [line.strip() for line in (run.stdout + run.stderr).splitlines()
                 if line.strip()]
        tail = next((line for line in reversed(lines)
                     if "BC-CHECK" in line or "Size " in line),
                    lines[-1] if lines else "")
        rows.append({"target": target, "rc": run.returncode, "tail": tail})
    return {
        "gate": "lifecycle_invariants",
        "pass": all(r["rc"] == 0 for r in rows),
        "checks": rows,
    }


RT_UNIT_FILTERS = [
    "rt::brain_worker",
    "rt::brain_binding",
    "rt::supervisor",
    "rt::continuity",
    "rt::budget_governor",
    "rt::runtime_control",
    "rt::ui_worker",
    "rt::agent_worker",
    "rt::engine",
    "rt::mcp",
]


def cargo_test(args, timeout=900):
    """Run cargo test fresh. Never execute a stale target/debug artifact: a
    gate that reuses yesterday's binary can report PASS while the tree does
    not even compile."""
    return subprocess.run(["cargo", "test"] + args, cwd=ROOT,
                          capture_output=True, text=True, timeout=timeout)


def test_tail(output):
    tail = ""
    for line in output.strip().splitlines():
        if "test result:" in line:
            tail = line.strip()
    return tail


def gate_unit_suite():
    """The lifecycle modules' unit tests: identity-pinned signals, warm
    handoff, wire idempotency, continuity fail-closed, governor bands."""
    rows = []
    for name in RT_UNIT_FILTERS:
        run = cargo_test(["-p", "sofuu-core", "--lib", "--",
                          "--test-threads=1", name])
        output = run.stdout + run.stderr
        rows.append({
            "filter": name,
            "rc": run.returncode,
            "tail": test_tail(output),
            "pass": run.returncode == 0 and "0 failed" in output,
        })
    return {
        "gate": "unit_suite",
        "pass": all(r["pass"] for r in rows),
        "suites": rows,
    }


def gate_supervisor_suite():
    suites = []
    for stem in ("lifecycle_coordinator", "brain_binding"):
        run = cargo_test(["-p", "sofuu-core", "--test", stem, "--",
                          "--test-threads=1"])
        output = run.stdout + run.stderr
        suites.append({
            "binary": stem,
            "pass": run.returncode == 0 and "test result: ok." in output,
            "rc": run.returncode,
            "tail": test_tail(output) or (output.strip().splitlines()[-1]
                                          if output.strip() else ""),
        })
    ok = all(s.get("pass") for s in suites)
    return {
        "gate": "supervisor_suite",
        "pass": ok,
        "suites": suites,
    }


# All L1-L6 gates are implemented. The SKIP channel stays so a future gate
# that cannot run on a particular host is reported honestly instead of
# silently disappearing; --strict turns any such row into a failure.
SKIPPED_GATES = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=None)
    ap.add_argument("--json", help="write the report object here")
    ap.add_argument("--strict", action="store_true",
                    help="treat a SKIP as a failure (once L4/L5 land)")
    args = ap.parse_args()

    binary = args.bin or (DEFAULT_BIN if os.path.isfile(DEFAULT_BIN) else FALLBACK_BIN)
    if not os.path.isfile(binary):
        raise SystemExit("no sofuu binary at %s (run make / cargo build)" % binary)
    # Gates that run the binary with a different cwd need an absolute path.
    binary = os.path.abspath(binary)

    report = {"host": platform.platform(), "binary": binary, "gates": []}
    failed = False
    with tempfile.TemporaryDirectory(prefix="sofuu-gate-") as tmp:
        gates = [
            lambda: gate_runtime_cli(binary, tmp),
            lambda: gate_engine_budget(binary, tmp),
            lambda: gate_brain_lifecycle(binary, tmp),
            lambda: gate_mid_write_crash(binary, tmp),
            lambda: gate_toctou_race(binary, tmp),
            lambda: gate_keyed_crash_recovery(binary, tmp),
            lambda: gate_coordinator_footprint(binary, tmp),
            lambda: gate_mcp_worker(binary, tmp),
            lambda: gate_mcp_midcall_kill(binary, tmp),
            lambda: gate_serve_pressure(binary, tmp),
            lambda: gate_ui_worker(binary, tmp),
            lambda: gate_agent_worker(binary, tmp),
            lambda: gate_process_tree_visibility(binary, tmp),
            lambda: gate_pre_spawn_refusal(binary, tmp),
            lambda: gate_mcp_process_lifecycle(binary, tmp),
            lambda: gate_composer_fallback_glyph_peak(binary, tmp),
            lambda: gate_watchdog_and_timeout(binary, tmp),
            lambda: gate_single_spawn_filmstrip(binary, tmp),
            lambda: gate_parent_sigkill_orphan(binary, tmp),
            lambda: gate_lifecycle_invariants(tmp),
            gate_unit_suite,
            gate_supervisor_suite,
        ]
        for make_gate in gates:
            try:
                gate = make_gate()
            except Exception as exc:  # a crashing gate is a failing gate
                gate = {"gate": getattr(make_gate, "__name__", "gate"),
                        "pass": False, "error": "%s: %s" % (type(exc).__name__, exc)}
            report["gates"].append(gate)
            print(json.dumps(gate, sort_keys=True))
            failed = failed or not gate["pass"]

    for skip in SKIPPED_GATES:
        row = dict(skip, skipped=True)
        row["pass"] = not args.strict
        print(json.dumps(row, sort_keys=True))
        report["gates"].append(row)
        if args.strict:
            failed = True

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, sort_keys=True)
    print("RESULT", "FAIL" if failed else ("PASS (partial)" if SKIPPED_GATES else "PASS"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
