#!/usr/bin/env python3
"""A scripted fake LLM server, for verifying pinchy's provider clients.

It speaks the two dialects pinchy supports — OpenAI-compatible
`POST /chat/completions` and Anthropic's `POST /v1/messages` — as
Server-Sent Events, one scripted turn per request, in the order the
requests arrive. Every request body and the headers that carried it are
appended to a JSONL log so the harness can assert what pinchy actually
put on the wire.

A scenario file is a JSON object:

    {
      "dialect": "openai",                  # or "anthropic"
      "turns": [
        {
          "chunks": ["data: {...}\\n\\n"],      # raw SSE bytes, any split
          "status": 200,                       # optional, default 200
          "delay_ms": 0                        # optional per-chunk pause
        },
        {"status": 429, "body": "{\\"error\\": {\\\"message\\\": \\\"slow down\\\"}}"}
      ]
    }

`--port 0` binds a spare port and prints the one it got, so two
verification runs never collide.

    python scripts/fake_provider.py --script scenario.json --log requests.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Scenario:
    def __init__(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
        self.dialect = document.get("dialect", "openai")
        self.turns = list(document.get("turns", []))
        # What `/models` answers, for provider discovery.
        self.models = list(document.get("models", []))
        self.lock = threading.Lock()
        self.served = 0

    def next_turn(self) -> dict | None:
        with self.lock:
            if not self.turns:
                return None
            self.served += 1
            return self.turns.pop(0)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    scenario: Scenario | None = None
    log_path: str | None = None

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return  # keep the harness output clean

    # --- helpers ---------------------------------------------------------
    def _read_body(self) -> object:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001 - logging a body is best-effort
            return raw.decode("utf-8", "replace")

    def _record(self, body: object) -> None:
        if not self.log_path:
            return
        record = {
            "n": self.scenario.served if self.scenario else 0,
            "method": self.command,
            "path": self.path,
            "headers": {key: value for key, value in self.headers.items()},
            "body": body,
        }
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def _chunk(self, payload: bytes) -> None:
        self.wfile.write(b"%X\r\n" % len(payload) + payload + b"\r\n")
        self.wfile.flush()

    def _finish_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _send_plain(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    # --- routes ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        if self.path == "/health":
            self._send_plain(200, b"ok", "text/plain")
            return
        if self.path == "/models":
            # The OpenAI-compatible models endpoint.
            payload = json.dumps(
                {
                    "object": "list",
                    "data": [{"id": model, "object": "model"} for model in self.scenario.models],
                }
            ).encode("utf-8")
            self._send_plain(200, payload, "application/json")
            return
        self._send_plain(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        body = self._read_body()
        dialect = self.scenario.dialect if self.scenario else "openai"
        expected = "/chat/completions" if dialect == "openai" else "/v1/messages"
        if self.path not in ("/chat/completions", "/v1/messages"):
            self._record(body)
            self._send_plain(404, b"not found", "text/plain")
            return
        self._record(body)
        turn = self.scenario.next_turn() if self.scenario else None
        if turn is None:
            self._send_plain(
                500,
                json.dumps({"error": {"message": "script exhausted"}}).encode(),
                "application/json",
            )
            return

        status = int(turn.get("status", 200))
        delay = float(turn.get("delay_ms", 0)) / 1000.0
        if status != 200:
            payload = turn.get("body", "").encode("utf-8")
            self._send_plain(status, payload, turn.get("content_type", "application/json"))
            return

        chunks = turn.get("chunks", [])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in chunks:
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            self._chunk(chunk)
            if delay:
                time.sleep(delay)
        self._finish_chunked()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", required=True, help="path to the scenario JSON")
    parser.add_argument("--log", default=None, help="path of the JSONL request log")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()

    Handler.scenario = Scenario(args.script)
    Handler.log_path = args.log
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    port = server.server_address[1]
    print(json.dumps({"port": port, "dialect": Handler.scenario.dialect}), flush=True)
    sys.stderr.write(f"fake provider on http://{args.host}:{port} ({Handler.scenario.dialect})\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())