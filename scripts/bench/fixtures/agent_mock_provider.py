#!/usr/bin/env python3
"""OpenAI-compatible SSE mock for gate_agent_worker.

Prints the bound port on stdout (one line), then answers every
`/v1/chat/completions` POST with a deterministic streamed completion:
`mock:` + the last user message content. No network access, no credentials.
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        raw = self.rfile.read(length) if length else b""
        count = 0
        answer = "mock:"
        try:
            doc = json.loads(raw.decode("utf-8"))
            messages = doc.get("messages") or []
            count = len(messages)
            last = ""
            for message in messages:
                if message.get("role") == "user":
                    last = str(message.get("content") or "")
            answer = "mock:%d:%s" % (count, last)
        except (ValueError, AttributeError):
            answer += "(unparsed)"
        frames = [
            {
                "id": "chatcmpl-gate",
                "object": "chat.completion.chunk",
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": answer},
                     "finish_reason": None}
                ],
            },
            {
                "id": "chatcmpl-gate",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            },
        ]
        body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
        body += "data: [DONE]\n\n"
        payload = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def log_message(self, *args):
        pass


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    port_file = os.environ.get("AGENT_MOCK_PORT_FILE")
    if port_file:
        with open(port_file, "w", encoding="utf-8") as f:
            f.write(str(port))
            f.flush()
    print(port, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
