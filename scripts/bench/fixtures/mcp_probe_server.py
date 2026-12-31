#!/usr/bin/env python3
"""Stdio MCP server used by gate_mcp_worker.

Implements just enough of the wire (initialize / tools/list / resources/list /
tools/call) to prove the persisted schema cache, and appends one line per
process start to $MCP_SPAWN_LOG so the gate can count spawns.
"""
import json
import os
import sqlite3
import sys
import time

log = os.environ.get("MCP_SPAWN_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write("start %d\n" % os.getpid())
        f.flush()

TOOLS = [
    {
        "name": "echo",
        "description": "Echo the text back",
        "inputSchema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    },
    {
        "name": "add",
        "description": "Add two integers",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        },
    },
    {
        "name": "slow_effect",
        "description": "Record one effect, then hang until killed",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except ValueError:
        continue
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "protocolVersion": msg.get("params", {}).get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "lifecycle-probe", "version": "1.0.0"},
            },
        })
    elif method == "notifications/initialized":
        pass
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
    elif method == "resources/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"resources": [
            {"uri": "file:///tmp/lifecycle-probe.txt", "name": "probe"}]}})
    elif method == "tools/call":
        params = msg.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        if name == "echo":
            text = str(args.get("text", ""))
        elif name == "add":
            text = str(int(args.get("a", 0)) + int(args.get("b", 0)))
        elif name == "slow_effect":
            """A real side effect, recorded exactly once, with no reply.

            The gate SIGKILLs this process while the request is in flight:
            the caller must get E_MCP_OUTCOME_UNKNOWN and the reconnect must
            never re-run the body, so MCP_EFFECT_LOG stays at one line."""
            db_path = os.environ.get("MCP_CRASH_DB")
            if db_path:
                transaction = sqlite3.connect(db_path, timeout=2)
                transaction.execute("begin immediate")
                transaction.execute("insert into effects values ('uncommitted')")
            log_path = os.environ.get("MCP_EFFECT_LOG")
            if log_path:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write("effect %d\n" % os.getpid())
                    f.flush()
                    os.fsync(f.fileno())
            time.sleep(120)
            text = "unreachable"
        else:
            send({"jsonrpc": "2.0", "id": mid,
                  "result": {"content": [{"type": "text", "text": "unknown tool"}],
                             "isError": True}})
            continue
        send({"jsonrpc": "2.0", "id": mid,
              "result": {"content": [{"type": "text", "text": text}]}})
