#!/usr/bin/env python3
"""A real stdio MCP server that asks its CLIENT for sampling/elicitation/roots.

This is not a model and not a provider stand-in: it exercises the protocol
direction the runtime rarely sees (server -> client requests) over a real
subprocess pipe. The client's answers are echoed back in the tool result so
the harness can assert what actually crossed the wire.

Run: python3 mcp_sampling_server.py
"""
import json
import sys

NEXT_ID = 9001
PENDING = {}


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def result(rid, value):
    send({"jsonrpc": "2.0", "id": rid, "result": value})


def error(rid, code, message):
    send({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}})


def call_client(method, params):
    """Send one request to the client and block until its response arrives."""
    global NEXT_ID
    rid = NEXT_ID
    NEXT_ID += 1
    send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
    while True:
        line = sys.stdin.readline()
        if not line:
            return {"__error": {"code": -32000, "message": "client closed"}}
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("id") == rid and ("result" in msg or "error" in msg):
            if "error" in msg:
                err = msg["error"] or {}
                return {"__error": {"code": err.get("code"), "message": err.get("message")}}
            return msg.get("result")
        # Any other request that arrives while we wait is not expected in this
        # fixture; answer it so the pipe stays well-framed.
        if "method" in msg and "id" in msg:
            error(msg["id"], -32601, "fixture is busy")


def tool_result(rid, text):
    result(rid, {"content": [{"type": "text", "text": text}]})


def main():
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        method = msg.get("method")
        rid = msg.get("id")
        if method is None:
            continue
        if method == "initialize":
            result(rid, {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "sampling-fixture", "version": "1"},
            })
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            result(rid, {})
        elif method == "tools/list":
            result(rid, {"tools": [
                {"name": "ask_sampling", "description": "Ask the client to sample.",
                 "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
                {"name": "ask_elicitation", "description": "Ask the client for input.",
                 "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
                {"name": "ask_roots", "description": "Ask the client for its roots.",
                 "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
            ]})
        elif method == "tools/call":
            name = (msg.get("params") or {}).get("name")
            if name == "ask_sampling":
                out = call_client("sampling/createMessage", {
                    "messages": [{"role": "user", "content": {"type": "text", "text": "fixture prompt"}}],
                    "maxTokens": 8,
                })
                if out and "__error" in out:
                    tool_result(rid, "REFUSED:" + str(out["__error"].get("code")))
                else:
                    content = ((out or {}).get("content") or {})
                    tool_result(rid, "SAMPLE:" + str(content.get("text", "")))
            elif name == "ask_elicitation":
                out = call_client("elicitation/create", {
                    "message": "fixture asks for a value",
                    "requestedSchema": {"type": "object", "properties": {"answer": {"type": "string"}}},
                })
                if out and "__error" in out:
                    tool_result(rid, "REFUSED:" + str(out["__error"].get("code")))
                else:
                    tool_result(rid, "ELICIT:" + json.dumps(out))
            elif name == "ask_roots":
                out = call_client("roots/list", {})
                if out and "__error" in out:
                    tool_result(rid, "REFUSED:" + str(out["__error"].get("code")))
                else:
                    tool_result(rid, "ROOTS:" + json.dumps(out))
            else:
                error(rid, -32602, "unknown tool")
        else:
            if rid is not None:
                error(rid, -32601, "Method not found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
