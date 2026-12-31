#!/usr/bin/env python3
"""Exercise H2 against a shipped Sofuu binary and write the per-case evidence."""
import argparse
import contextlib
import fcntl
import json
import os
import pathlib
import re
import shlex
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

import gate_tier2_runtime as tier2


ROOT = pathlib.Path(__file__).resolve().parent.parent
MCP_SERVER = ROOT / "scripts/bench/fixtures/mcp_probe_server.py"
MCP_COMMAND = shlex.join([sys.executable, str(MCP_SERVER)])
ASYNC = """
(async () => {
  %s
})().catch(e => {
  console.error(JSON.stringify({code:e.code, message:e.message}));
  process.exit(1);
});
"""
EFFECT = "const r = await c.call('echo', {text:'h2-witness'}); if (!JSON.stringify(r).includes('h2-witness')) throw Error('missing echo');"
CONNECT = "const c = await sofuu.mcp.connect(" + json.dumps(MCP_COMMAND) + ");"
BRAIN = """
    const brain = sofuu.memory.open(process.env.H2_BRAIN, 8);
    brain.remember([0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8], process.env.H2_TEXT, 'user', 0);
    if (!brain.flush()) {
        console.error(JSON.stringify(brain.stats()));
        process.exit(1);
    }
    brain.close();
"""


class Blocked(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def bounded(binary, work, env, args, timeout=10):
    with tempfile.TemporaryFile(dir=work) as log:
        proc = subprocess.Popen([binary, *args], cwd=work, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        end = time.monotonic() + timeout
        children = set()
        while (rc := proc.poll()) is None and time.monotonic() < end:
            if env.get("SOFUU_FAULT_INJECT"):
                children.update(tier2.tree_pids(proc.pid))
            time.sleep(0.01)
        if rc is None:
            tier2.kill_group(proc.pid, signal.SIGKILL)
            proc.wait(timeout=2)
            raise RuntimeError("process exceeded %.1f s: %s" % (timeout, args[0]))
        remaining = tier2.wait_gone(children - {proc.pid}, 2)
        require(not remaining, "fault left live descendants: %s" % remaining)
        log.seek(0)
        return rc, log.read().decode(errors="replace")


def run_js(binary, work, env, source, timeout=10):
    return bounded(binary, work, env, ["run", "-e", source], timeout)


def require_clean(tmpdir, pids=()):
    remaining = tier2.wait_gone(list(pids), 2)
    require(not remaining, "live descendants after 2 s: %s" % remaining)
    deadline = time.monotonic() + 2
    while tier2.count_entries(tmpdir) and time.monotonic() < deadline:
        time.sleep(0.02)
    require(not tier2.count_entries(tmpdir), "temporary entries: %s" % list(tmpdir.rglob("*")))


def require_failure(result, expected):
    rc, out = result
    acceptable = (expected,) if isinstance(expected, str) else expected
    require((rc != 0 or '"ok":false' in out) and any(code in out for code in acceptable),
            "expected %s, rc=%s: %s" % (expected, rc, tier2.tail(out)))


@contextlib.contextmanager
def wire_peer(response):
    """Serve one real TCP request and optionally interrupt the response."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(3)
        port = listener.getsockname()[1]
        closed = threading.Event()
        requested = threading.Event()

        def serve():
            try:
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(2)
                    request = b""
                    while b"\r\n\r\n" not in request and len(request) < 65536:
                        chunk = conn.recv(4096)
                        if not chunk:
                            return
                        request += chunk
                    requested.set()
                    if response is None:
                        closed.wait(3)
                    else:
                        conn.sendall(response)
            except OSError:
                pass

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            yield "http://127.0.0.1:%d/" % port, requested
        finally:
            closed.set()
            thread.join(timeout=4)


def wire_case(binary, work, tmpdir, env, response, error, stream=False):
    with wire_peer(response) as (url, requested):
        js = ASYNC % (
            "const r = await fetch(%s,{timeoutMs:250,stream:%s}); "
            "const text = await r.text(); console.log(text);" % (json.dumps(url), json.dumps(stream))
        )
        require_failure(run_js(binary, work, env, js, timeout=3), error)
        require(requested.is_set(), "the real TCP peer did not receive a request")
    require_clean(tmpdir)


def faults(binary, root, add):
    source = (ROOT / "crates/sofuu-core/src/rt/fault_inject.rs").read_text()
    section = source.split("pub const BOUNDARY_POINTS", 1)[1].split("];", 1)[0]
    inventory = dict(re.findall(r'\("([a-z0-9_.]+)", "(E_[A-Z0-9_]+)",', section))
    require(len(inventory) == 34, "canonical fault inventory changed")
    read = 'sofuu.fs.readFileSync("prior", "utf8")'
    write = 'sofuu.fs.writeFileSync("prior", "changed")'
    cases = {
        "policy.deny": read,
        "policy.ask": read,
        "policy.corrupt": read,
        "fs.read": read,
        "fs.write": write,
        "fs.symlink_escape": read,
        "fetch": ASYNC % 'await fetch("http://127.0.0.1:1/", {timeoutMs:500});',
        "fetch.dns_fail": ASYNC % 'await fetch("http://127.0.0.1:1/", {timeoutMs:500});',
        "mcp.spawn": ASYNC % CONNECT,
        "spawn": 'sofuu.spawn({command:"/usr/bin/true"});',
        "session.write": 'if (!__session_write_file("prior","changed")) throw Error("E_ENOSPC");',
        "wal.recover": 'sofuu.memory.open("store.sqlite", 8);',
        "worker.spawn": 'sofuu.memory.open("store.sqlite", 8);',
    }
    wire = {
        "fetch.drop_mid_stream": b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\nrealbody",
        "fetch.ssrf_redirect": b"HTTP/1.1 302 Found\r\nLocation: /again\r\nContent-Length: 0\r\n\r\n",
        "fetch.429": b"HTTP/1.1 429 Too Many Requests\r\nContent-Length: 0\r\n\r\n",
        "fetch.503": b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n",
    }
    for point in ("mcp.timeout", "mcp.drop_post_send", "mcp.malformed", "mcp.oversize"):
        cases[point] = ASYNC % (CONNECT + "try {" + EFFECT + "} finally { c.disconnect(); }")
    for point in ("wal.record", "wal.publish", "wal.commit", "worker.kill_mid_call", "worker.oom"):
        cases[point] = BRAIN

    for point, code in inventory.items():
        def check(point=point, code=code):
            _, _, tmpdir, work, env = tier2.scenario_env(root, "fault-" + point)
            (work / "prior").write_text("committed")
            (work / ".sofuu").mkdir()
            (work / ".sofuu/policy.json").write_text("{}")
            if point.startswith(("wal.", "worker.")):
                env.update(SOFUU_STORAGE_BACKEND="sqlite", SOFUU_BRAIN_WORKER="1",
                           SOFUU_TRACE_LIFECYCLE="1", H2_BRAIN=str(work / "store.sqlite"),
                           H2_TEXT="committed sentinel")
                rc, out = run_js(binary, work, env, BRAIN)
                require(rc == 0, tier2.tail(out))
                env["H2_TEXT"] = "uncommitted sentinel"
            if point == "qtsq.crc":
                env.update(SOFUU_STORAGE_BACKEND="qtsq", SOFUU_BRAIN_WORKER="0",
                           H2_BRAIN=str(work / "qtsq.qtsq"), H2_TEXT="committed sentinel")
                rc, out = run_js(binary, work, env, BRAIN)
                if rc != 0:
                    raise Blocked("native QTSQ unavailable: " + tier2.tail(out))
            env["SOFUU_FAULT_INJECT"] = point + "=" + code + "@0"
            expected = ((code, "E_MCP_OUTCOME_UNKNOWN") if point in
                        ("tool.timeout", "mcp.timeout", "mcp.drop_post_send", "mcp.oversize") else code)
            if point in wire:
                wire_case(binary, work, tmpdir, env, wire[point], code)
            elif point.startswith("kaze."):
                kaze = work / "probe.kaze"
                kaze.write_bytes((ROOT / "examples/kaze/hello.kaze").read_bytes())
                require_failure(bounded(binary, work, env, ["script", "run", str(kaze)]), code)
            elif point.startswith("tool."):
                server = work / "tools.js"
                server.write_text("""
                    const s = sofuu.mcp.serve();
                    s.tool('probe', {description:'write a file', schema:{type:'object',properties:{}}},
                           () => sofuu.fs.writeFileSync('tool-effect','changed'));
                    s.start();
                """)
                spec = json.dumps({"command": binary, "args": ["run", str(server)],
                                   "env": {"SOFUU_FAULT_INJECT": env["SOFUU_FAULT_INJECT"]}})
                expr = ASYNC % ("const c = await sofuu.mcp.connect(%s); "
                                "try { await c.call('probe', {}); } finally { c.disconnect(); }" % spec)
                require_failure(run_js(binary, work, env, expr), expected)
                require(not (work / "tool-effect").exists(), "refused tool executed")
            elif point == "qtsq.crc":
                path = pathlib.Path(env["H2_BRAIN"])
                old = path.read_bytes()
                require_failure(bounded(binary, work, env, ["brain", "verify", "--json", str(path)]), code)
                require(path.read_bytes() == old, "verification modified the brain")
            else:
                require_failure(run_js(binary, work, env, cases[point]), expected)
            if point.startswith(("wal.", "worker.")):
                db = store_sqlite(work)
                with contextlib.closing(sqlite3.connect(db)) as conn:
                    require(conn.execute("pragma integrity_check").fetchone() == ("ok",),
                            "SQLite corruption after fault")
                    records = conn.execute("select text from memories").fetchall()
                    require(records == [("committed sentinel",)], "committed state changed: %s" % records)
            require((work / "prior").read_text() == "committed", "fault changed committed bytes")
            require(not list(work.glob("*.tmp")), "fault leaked staged files")
            require_clean(tmpdir)

        add("fault/" + point, check)

    for name, response, error, stream in [
        ("stalled-http", None, "E_TIMEOUT", False),
        ("truncated-http", b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\n\r\nshort", "partial file", False),
        ("truncated-sse", b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          b"Transfer-Encoding: chunked\r\n\r\n20\r\ndata: partial", "partial file", True),
    ]:
        def check(name=name, response=response, error=error, stream=stream):
            _, _, tmpdir, work, env = tier2.scenario_env(root, name)
            wire_case(binary, work, tmpdir, env, response, error, stream)

        add("wire/" + name, check)

    for header in ("db", "wal", "shm"):
        add("sqlite/corrupt-" + header,
            lambda header=header: corrupt_sqlite_header(binary, root, header))
    add("sqlite/locked-serve-write", lambda: locked_serve_write(binary, root))
    add("file/locked-event-log", lambda: locked_event_log(binary, root))


def locked_event_log(binary, root):
    _, _, tmpdir, work, env = tier2.scenario_env(root, "locked-event-log")
    path = work / ".sofuu" / "sessions" / "h2" / "events.ndjson"
    path.parent.mkdir(parents=True)
    with path.open("w") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        start = time.monotonic()
        out = run_js(binary, work, env,
                     "console.log(sofuu.events.append(JSON.stringify({sid:'h2',events:[]})))",
                     timeout=4)
        elapsed = time.monotonic() - start
        require_failure(out, "E_TIMEOUT")
        require(path.stat().st_size == 0, "lock contention changed the event log")
    require_clean(tmpdir)
    return {"error": "E_TIMEOUT", "seconds": round(elapsed, 3)}


def corrupt_sqlite_header(binary, root, header):
    _, _, tmpdir, work, env = tier2.scenario_env(root, "corrupt-" + header)
    env.update(SOFUU_STORAGE_BACKEND="sqlite", SOFUU_BRAIN_WORKER="1",
               H2_BRAIN=str(work / "store.sqlite"), H2_TEXT="committed sentinel")
    rc, out = run_js(binary, work, env, BRAIN)
    require(rc == 0, tier2.tail(out))
    source = store_sqlite(work)
    backup = work / "copy.sqlite"
    suffixes = {"db": "", "wal": "-wal", "shm": "-shm"}
    def sidecar(path, suffix):
        return path.with_name(path.name + suffix)
    # Keep a writer open so SQLite leaves a real committed WAL and wal-index.
    with contextlib.closing(sqlite3.connect(source)) as db:
        db.execute("pragma wal_autocheckpoint=0")
        db.execute("update memories set text = 'committed from WAL'")
        db.commit()
        held = {suffix: sidecar(source, suffix).read_bytes() for suffix in suffixes.values()}
        for suffix, data in held.items():
            sidecar(backup, suffix).write_bytes(data)
    corrupt = sidecar(backup, suffixes[header])
    before = corrupt.read_bytes()
    require(len(before) >= 32, "missing a real SQLite header")
    damaged = bytes(32) + before[32:]
    corrupt.write_bytes(damaged)
    out = bounded(binary, work, env, ["brain", "verify", "--json", str(backup)], timeout=8)
    if header == "shm":
        report = json.loads(out[1])
        if out[0] != 0:
            require(report["ok"] is False and report.get("errors"), str(report))
            for suffix in ("", "-wal"):
                require(sidecar(backup, suffix).read_bytes() == held[suffix],
                        "verification changed durable SQLite data")
            # On this isolated copy there are no clients using the damaged index.
            corrupt.unlink()
        with contextlib.closing(sqlite3.connect(backup)) as db:
            require(db.execute("pragma integrity_check").fetchone() == ("ok",), "SHM recovery failed")
            require(db.execute("select text from memories").fetchall() == [("committed from WAL",)],
                    "SHM recovery lost a committed WAL change")
        result = "rebuilt WAL index and preserved committed update"
    else:
        require_failure(out, ("E_CORRUPT", "invalid SQLite WAL header", "sofuu.brain.foreign"))
        require(corrupt.read_bytes() == damaged, "refusal modified the corrupted file")
        result = "refused damaged header and preserved its bytes"
    require_clean(tmpdir)
    return result


def store_sqlite(work):
    for path in work.rglob("*"):
        if path.is_file() and path.suffix in (".sqlite", ".db"):
            with path.open("rb") as f:
                if f.read(16) == b"SQLite format 3\0":
                    return path
    raise RuntimeError("no runtime SQLite database found")


def spawn_logged(binary, work, env, args):
    path = work / "process.log"
    with path.open("w") as log:
        proc = subprocess.Popen([binary, *args], cwd=work, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
    return proc, path


def wait_for(proc, poll, timeout, message, log):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = poll()
        if result:
            return result
        if proc.poll() is not None:
            break
        time.sleep(0.01)
    raise RuntimeError(message + ": " + tier2.tail(log.read_text(errors="replace")))


def stop(proc, sig=signal.SIGTERM):
    if proc.poll() is None:
        tier2.kill_group(proc.pid, sig)
    try:
        return proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        tier2.kill_group(proc.pid, signal.SIGKILL)
        proc.wait(timeout=2)
        raise RuntimeError("process ignored shutdown")


def prune(binary, work, env):
    rc, out = bounded(binary, work, env, ["runtime", "status", "--json"], timeout=4)
    require(rc == 0, tier2.tail(out))


def crash_database(work):
    path = work / "inflight.sqlite"
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute("pragma journal_mode=wal")
        db.execute("create table effects (description text)")
        db.execute("insert into effects values ('committed')")
        db.commit()
    return path


def check_crash_database(path):
    with contextlib.closing(sqlite3.connect(path, timeout=2)) as db:
        require(db.execute("pragma integrity_check").fetchone() == ("ok",),
                "mid-transaction crash damaged SQLite")
        require(db.execute("select description from effects").fetchall() == [("committed",)],
                "interrupted transaction took effect or discarded committed state")
        db.execute("begin immediate")
        db.rollback()


def mcp_crash(binary, root):
    _, _, tmpdir, work, env = tier2.scenario_env(root, "kill-mcp")
    spawn_log = work / "pids"
    effect = work / "effect"
    db = crash_database(work)
    env.update(MCP_SPAWN_LOG=str(spawn_log), MCP_EFFECT_LOG=str(effect), MCP_CRASH_DB=str(db))
    command = json.dumps(MCP_COMMAND)
    expr = ASYNC % ("const c = await sofuu.mcp.connect({command:%s,env:"
                    "{MCP_SPAWN_LOG:process.env.MCP_SPAWN_LOG,MCP_EFFECT_LOG:process.env.MCP_EFFECT_LOG,"
                    "MCP_CRASH_DB:process.env.MCP_CRASH_DB}});"
                    "await c.call('slow_effect', {});" % command)
    proc, log = spawn_logged(binary, work, env, ["run", "-e", expr])
    try:
        wait_for(proc, lambda: effect.exists() and effect.stat().st_size,
                 8, "MCP tool never entered its write", log)
        pids = set(tier2.tree_pids(proc.pid)) - {proc.pid}
        pid = int(spawn_log.read_text().split()[-1])
        pids.add(pid)
        require(stop(proc, signal.SIGKILL) == -signal.SIGKILL, "MCP parent was not SIGKILLed")
        prune(binary, work, env)
        require_clean(tmpdir, pids)
        require(len(effect.read_text().splitlines()) == 1, "side effect replayed")
        check_crash_database(db)
        rc, out = run_js(binary, work, env, ASYNC % (CONNECT + EFFECT + "c.disconnect();"))
        require(rc == 0, tier2.tail(out))
        require_clean(tmpdir)
        return {"tool_pid": pid, "recorded_effects": 1, "uncommitted_write_rolled_back": True}
    finally:
        stop(proc, signal.SIGKILL)


def locked_serve_write(binary, root):
    _, _, tmpdir, work, env = tier2.scenario_env(root, "locked-serve-write")
    env.update(SOFUU_STORAGE_BACKEND="sqlite", SOFUU_BRAIN_WORKER="1")
    srv = tier2.ServeProc(binary, env, work, work / "brain.sqlite")
    try:
        srv.start(wait=8)
        status, body = tier2.srv_req(srv, "POST", "/remember", {"text": "committed"})
        require(status == 200, body)
        durable = store_sqlite(work)
        with contextlib.closing(sqlite3.connect(durable, timeout=2)) as holder:
            holder.execute("begin immediate")
            started = time.monotonic()
            status, body = tier2.http_req(srv.port, "POST", "/remember", {"text": "pending"}, timeout=8)
            require(status == 503 and json.loads(body)["error"]["code"] == "E_STORAGE", body)
            require(holder.execute("select text from memories").fetchall() == [("committed",)],
                    "failed flush changed committed SQLite state")
            elapsed = time.monotonic() - started
    finally:
        srv.stop(grace=3)
    require_clean(tmpdir)
    return {"http_status": status, "code": "E_STORAGE", "seconds": round(elapsed, 3)}


def serve_crash(binary, root, mid_write=False):
    scenario = "kill-serve-write" if mid_write else "kill-serve"
    _, _, tmpdir, work, env = tier2.scenario_env(root, scenario)
    brain = work / "brain.sqlite"
    env.update(SOFUU_STORAGE_BACKEND="sqlite", SOFUU_BRAIN_WORKER="1")
    srv = tier2.ServeProc(binary, env, work, brain)
    pids = []
    try:
        srv.start(wait=8)
        for i in range(3):
            status, body = tier2.srv_req(srv, "POST", "/remember", {"text": "committed h2 fact %s" % i})
            require(status == 200, body[:200])
        time.sleep(0.4)
        pids = [pid for pid in tier2.tree_pids(srv.proc.pid) if pid != srv.proc.pid]
        require(pids, "no real storage worker was observed")
        body = b'{"text":"uncommitted serve write"}'
        length = len(body) if mid_write else len(body) + 128
        # A locked writer keeps a complete POST in flight. With no lock the
        # partial POST exercises the HTTP shutdown path before dispatch.
        with contextlib.ExitStack() as stack:
            if mid_write:
                holder = stack.enter_context(contextlib.closing(sqlite3.connect(store_sqlite(work), timeout=2)))
                holder.execute("begin immediate")
            sock = stack.enter_context(socket.create_connection(("127.0.0.1", srv.port), timeout=2))
            sock.sendall(("POST /remember HTTP/1.1\r\nHost: localhost\r\n"
                          "Authorization: Bearer %s\r\nContent-Length: %d\r\n"
                          "Content-Type: application/json\r\n\r\n" % (tier2.TOKEN, length)).encode() + body)
            if mid_write:
                sock.settimeout(0.35)
                try:
                    reply = sock.recv(1024)
                except socket.timeout:
                    pass
                else:
                    raise RuntimeError("the locked write returned before SIGKILL: %r" % reply)
            require(stop(srv.proc, signal.SIGKILL) == -signal.SIGKILL, "serve parent was not SIGKILLed")
            require(not tier2.wait_gone(pids, 2), "storage worker survived serve's SIGKILL")
    finally:
        srv.stop(signal.SIGKILL, grace=2)
    prune(binary, work, env)
    require_clean(tmpdir, pids)
    durable = [p for p in work.rglob("*.db") if p.read_bytes()[:16] == b"SQLite format 3\0"]
    if brain.exists() and brain.read_bytes()[:16] == b"SQLite format 3\0":
        durable.append(brain)
    require(durable, "no production SQLite database was written")
    with contextlib.closing(sqlite3.connect(str(durable[0]))) as db:
        require(db.execute("pragma integrity_check").fetchone() == ("ok",), "SQLite recovery failed")
        require(db.execute("select count(*) from memories").fetchone()[0] == 3, "committed facts changed")
    try:
        srv.start(wait=8)
        status, body = tier2.srv_req(srv, "GET", "/recall?q=committed&k=3")
        require(status == 200 and "committed h2 fact" in body, body[:200])
    finally:
        srv.stop(grace=3)
    require_clean(tmpdir)
    return {"storage_pids": pids, "committed_records": 3, "interrupted_write": mid_write}


def configure_agent(home, tool, server, max_steps=5, provider=None):
    provider = provider or tier2.local_provider()
    if provider is None:
        raise Blocked("set SOFUU_T2_BASE_URL and SOFUU_T2_MODEL to an existing loopback provider")
    tier2.write_chat_config(home, provider)
    agents = home / ".sofuu" / "agents"
    agents.mkdir()
    definition = agents / "h2agent.js"
    definition.write_text("""sofuu.agent.define({
      name:'h2agent',
      system:%s,
      provider:%s, model:%s, base_url:%s,
      api_key:process.env.SOFUU_T2_API_KEY || '',
      memory:'off', rlm:'off', toolsMode:'full',
      tools:[{mcp:[%s]}],
      budget:{maxSteps:%s,maxWallMs:30000,maxDepth:0}
    });\n""" % tuple(json.dumps(value) for value in (
        "Call " + tool + " immediately. If the tool requests retry, call it again with the same "
        "arguments before replying. Copy its successful output.", provider["provider"],
        provider["model"], provider["base_url"], server, max_steps,
    )))
    return definition


def agent_crash(binary, root):
    provider = tier2.local_provider()
    if provider is None:
        raise Blocked("set SOFUU_T2_BASE_URL and SOFUU_T2_MODEL to an existing loopback provider")
    with tier2.provider_relay(provider, require_tool=True) as endpoint:
        return kill_agent_with_tool(binary, root, endpoint)


def kill_agent_with_tool(binary, root, provider):
    _, home, tmpdir, work, env = tier2.scenario_env(root, "kill-agent")
    effect = work / "effect"
    db = crash_database(work)
    configured = {"name": "h2", "command": sys.executable, "args": [str(MCP_SERVER)],
                  "env": {"MCP_EFFECT_LOG": str(effect), "MCP_CRASH_DB": str(db)},
                  "tools": {"allow": ["slow_effect"]}}
    configure_agent(home, "slow_effect", configured, provider=provider)
    env.pop("SOFUU_T2_API_KEY", None)
    proc, log = spawn_logged(binary, work, env, [
        "agent", "run", "h2agent", "Call slow_effect with no arguments now.", "--json",
    ])
    try:
        wait_for(proc, lambda: effect.exists() and effect.stat().st_size,
                 35, "agent never entered the real MCP tool", log)
        pid = int(effect.read_text().split()[-1])
        pids = (set(tier2.tree_pids(proc.pid)) - {proc.pid}) | {pid}
        require(stop(proc, signal.SIGKILL) == -signal.SIGKILL, "agent parent was not SIGKILLed")
        prune(binary, work, env)
        require_clean(tmpdir, pids)
        rc, out = bounded(binary, work, env, ["agent", "list"], timeout=5)
        require(rc == 0 and "h2agent" in out, tier2.tail(out))
        require(len(effect.read_text().splitlines()) == 1, "agent side effect replayed")
        check_crash_database(db)
        return {"tool_pid": pid, "recorded_effects": 1, "uncommitted_write_rolled_back": True}
    finally:
        stop(proc, signal.SIGKILL)


def report_soak(binary, work, tmpdir, env, name, ops, cycle, proc=None):
    inv = tier2.Inv()
    milestones = []
    seen = set()
    for i in range(1, ops + 1):
        cycle(i)
        if proc is not None and (i * 4) % ops == 0:
            milestones.append(tier2.snapshot(proc.pid))
            seen.update(tier2.tree_pids(proc.pid))
    info = {"completed": ops}
    if proc is not None:
        info["samples"] = milestones
        if len(milestones) >= 2:
            info["rss"] = tier2.i4_slope(inv, milestones, ops, name)
            require(milestones[-1]["fds"] == milestones[0]["fds"], str(inv.data))
        info["idle_cpu_pct"] = tier2.i3_idle(inv, proc.pid)
        require(inv.status() == "PASS", str(inv.data))
    return info, seen


def serve_soak(binary, root, ops):
    _, _, tmpdir, work, env = tier2.scenario_env(root, "soak-serve")
    srv = tier2.ServeProc(binary, env, work, work / "brain.sqlite")
    try:
        srv.start(wait=8)
        def cycle(i):
            st, body = tier2.srv_req(srv, "GET", "/healthz", token=None)
            require(st == 200, "health iteration %s: %s" % (i, body[:100]))
        for i in range(100):
            cycle(i)
        info, seen = report_soak(binary, work, tmpdir, env, "serve", ops, cycle, srv.proc)
    finally:
        srv.stop(grace=3)
    require_clean(tmpdir, seen - {srv.proc.pid})
    return info


def script_soak(binary, root, ops, name, cycle, setup=None, cleanup="", milestone_timeout=180):
    _, home, tmpdir, work, env = tier2.scenario_env(root, "soak-" + name)
    prelude = setup(home, work, env) if setup else ""
    # Handshake lets the sampler measure a quiescent process at each boundary.
    gate = work / "continue"
    gate.write_text("0")
    expr = ASYNC % (prelude + """
        const gate = %s;
        const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
        for (let i = 1; i <= %d; i++) {
            %s
            if (i %% %d === 0 || i === %d) {
                console.log('MILESTONE '+i);
                while (Number(sofuu.fs.readFileSync(gate, 'utf8')) < i) await pause(200);
            }
        }
        %s
        console.log('DONE');
    """ % (json.dumps(str(gate)), ops, cycle, max(1, ops // 4), ops, cleanup))
    proc, log = spawn_logged(binary, work, env, ["run", "-e", expr])
    inv = tier2.Inv()
    milestones = []
    seen = set()
    try:
        step = max(1, ops // 4)
        for i in sorted(set(range(step, ops + 1, step)) | {ops}):
            wait_for(proc, lambda: "MILESTONE %d\n" % i in log.read_text(),
                     milestone_timeout, "%s iteration %d failed" % (name, i), log)
            milestones.append(tier2.snapshot(proc.pid))
            seen.update(tier2.tree_pids(proc.pid))
            if i == ops:
                idle = tier2.i3_idle(inv, proc.pid)
            new_gate = gate.with_suffix(".next")
            new_gate.write_text(str(i))
            new_gate.replace(gate)
            print("%s soak: %d/%d cycles" % (name, i, ops), flush=True)
        require(proc.wait(timeout=5) == 0, tier2.tail(log.read_text()))
    finally:
        stop(proc, signal.SIGKILL)
    require_clean(tmpdir, seen - {proc.pid})
    rss = tier2.i4_slope(inv, milestones, ops, name)
    require(milestones[-1]["fds"] == milestones[0]["fds"], "descriptor count changed: %s" % milestones)
    require(inv.status() == "PASS", str(inv.data))
    info = {"completed": ops, "samples": milestones, "rss": rss, "idle_cpu_pct": idle}
    count = re.search(r"^INCOMPLETE_AGENT_RUNS (\d+)$", log.read_text(), re.MULTILINE)
    if count:
        info["incomplete_model_runs_retried"] = int(count.group(1))
    return info


def agent_soak(binary, root, ops):
    provider = tier2.local_provider()
    if provider is None:
        raise Blocked("set SOFUU_T2_BASE_URL and SOFUU_T2_MODEL to an existing loopback provider")
    with tier2.provider_relay(provider, require_tool=True) as endpoint:
        return run_agent_soak(binary, root, ops, endpoint)


def run_agent_soak(binary, root, ops, provider):
    def setup(home, work, env):
        env["SOFUU_STREAM_RETRY_DELAYS"] = "5,15,50"
        server = work / "retry_server.js"
        server.write_text("""
            const s = sofuu.mcp.serve();
            s.tool('retry_file', {description:'Read the current file; retry on a transient error.',
              schema:{type:'object',properties:{}}}, () => {
              const cycle = sofuu.fs.readFileSync('current-cycle', 'utf8');
              const file = 'cycle-' + cycle;
              try { return sofuu.fs.readFileSync(file, 'utf8'); }
              catch (error) {
                sofuu.fs.writeFileSync(file, 'h2 read ' + cycle);
                throw Error('File was temporarily absent. Call retry_file again with no arguments.');
              }
            });
            s.start();
        """)
        configure_agent(home, "retry_file", {
            "name": "h2", "command": binary, "args": ["run", str(server)], "cwd": str(work),
        }, max_steps=1, provider=provider)
        no_think = "\n/no_think" if "qwen" in env["SOFUU_T2_MODEL"].lower() else ""
        return """
            await sofuu.agent.loadDir();
            const prompts = [
                'Call retry_file with no arguments now.',
                'Read the current file by calling retry_file.',
                'Use the retry_file tool to read the file.',
                'Make a tool call to retry_file with {}.',
                'Do not answer in prose. Invoke retry_file now.',
            ];
            let incompleteRuns = 0;
            const promptSuffix = %s;
        """ % json.dumps(no_think)

    return script_soak(binary, root, ops, "agent", """
        const file = 'cycle-' + i;
        if (sofuu.fs.existsSync(file)) throw Error('cycle already existed');
        let passed = false;
        const outcomes = [];
        sofuu.fs.writeFileSync('current-cycle', String(i));
        for (const prompt of prompts) {
            let result;
            try {
                result = await sofuu.agent.run('h2agent', prompt + promptSuffix,
                    {onError:'auto-retry', max_tokens:192});
            } catch (error) {
                if (error.code !== 'E_EMPTY_STREAM') throw error;
                outcomes.push({code:error.code});
                incompleteRuns++;
                if (sofuu.fs.existsSync(file)) sofuu.fs.unlinkSync(file);
                continue;
            }
            const attempts = result.trace.filter(e => e.kind === 'tool_result' &&
                e.payload && e.payload.name === 'retry_file');
            const failed = attempts.findIndex(e => !e.payload.ok &&
                e.payload.result.includes('File was temporarily absent'));
            if (failed >= 0 && attempts.slice(failed+1).some(e => e.payload.ok &&
                e.payload.result.includes('h2 read '+i))) {
                passed = true;
                break;
            }
            outcomes.push({stopped:result.stopped, calls:result.usage.llmCalls,
                tools:result.usage.toolCalls, attemptResults:attempts.map(e => e.payload.ok)});
            incompleteRuns++;
            if (sofuu.fs.existsSync(file)) sofuu.fs.unlinkSync(file);
        }
        if (!passed || sofuu.fs.readFileSync(file, 'utf8') !== 'h2 read '+i)
            throw Error('No complete tool error and retry on cycle '+i+': '+JSON.stringify(outcomes));
    """, setup=setup, cleanup="""
        console.log('INCOMPLETE_AGENT_RUNS '+incompleteRuns);
        sofuu.agent.disconnectMcp();
    """, milestone_timeout=1800)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--cycles", type=int, default=1000)
    parser.add_argument("--only", choices=["fault", "crash", "soak", "agent"])
    args = parser.parse_args()
    binary = str(pathlib.Path(args.binary).resolve(strict=True))
    require(args.cycles >= 4, "need at least four soak iterations")
    results = []

    def add(case, fn):
        started = time.monotonic()
        try:
            evidence, status = fn(), "PASS"
        except Blocked as error:
            evidence, status = str(error), "BLOCKED"
        except Exception as error:
            evidence, status = str(error), "FAIL"
        results.append({"case": case, "status": status, "evidence": evidence,
                        "seconds": round(time.monotonic() - started, 3)})
        print("%s %s%s" % (status, case, " — %s" % evidence if status != "PASS" else ""), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"binary": binary, "results": results}, indent=2) + "\n")

    with tempfile.TemporaryDirectory(prefix="sofuu-h2-", dir="/tmp") as root:
        if args.only in (None, "fault"):
            faults(binary, root, add)
        if args.only in (None, "crash"):
            add("crash/serve", lambda: serve_crash(binary, root))
            add("crash/serve-write", lambda: serve_crash(binary, root, mid_write=True))
            add("crash/mcp", lambda: mcp_crash(binary, root))
        if args.only in (None, "crash", "agent"):
            add("crash/agent", lambda: agent_crash(binary, root))
        if args.only in (None, "soak"):
            add("soak/run", lambda: script_soak(binary, root, args.cycles, "run", """
                sofuu.fs.writeFileSync('run-data', String(i));
                if (String(sofuu.fs.readFileSync('run-data','utf8')) !== String(i)) throw Error('bad round trip');
            """))
            add("soak/serve", lambda: serve_soak(binary, root, args.cycles))
            add("soak/mcp", lambda: script_soak(binary, root, args.cycles,
                "mcp", CONNECT + EFFECT + "c.disconnect(); await pause(25);"))
            add("soak/brain", lambda: script_soak(binary, root, args.cycles, "brain", """
                const brain = sofuu.memory.open('h2.sqlite', 8);
                const vector = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8];
                brain.remember(vector, 'h2 record', 'user', 0);
                const hits = brain.recall(vector, 1);
                if (!hits || !JSON.stringify(hits).includes('h2 record')) throw Error('recall failed');
                if (!brain.flush()) throw Error('flush failed');
                brain.close();
            """))
        if args.only in (None, "soak", "agent"):
            add("soak/agent", lambda: agent_soak(binary, root, args.cycles))
    counts = {status: sum(row["status"] == status for row in results)
              for status in ("PASS", "FAIL", "BLOCKED")}
    print(counts)
    return 1 if counts["FAIL"] else 2 if counts["BLOCKED"] else 0


if __name__ == "__main__":
    sys.exit(main())
