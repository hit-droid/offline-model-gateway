#!/usr/bin/env python3
"""A stand-in OpenAI-compatible local server, for trying omgw without a real model.

    python examples/demo_upstream.py --port 8080
    omgw serve -c examples/gateway.toml
    curl http://127.0.0.1:8787/v1/chat/completions -H 'Content-Type: application/json' \
         -d '{"model":"demo-local","messages":[{"role":"user","content":"hi"}]}'
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "demo-upstream/0.1"

    def log_message(self, fmt, *args):
        print("[demo-upstream] " + fmt % args)

    def _json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": self.server.model_name, "object": "model"}]})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):  # noqa: N802
        if self.path not in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings"):
            return self._json(404, {"error": {"message": "not found"}})
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/v1/completions":
            prompt = str(body.get("prompt") or "")
            reply = f"[demo] completion for: {prompt}"
            return self._json(
                200,
                {
                    "id": "cmpl-" + uuid.uuid4().hex[:12],
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": body.get("model"),
                    "choices": [{"text": reply, "index": 0, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": max(1, len(prompt)), "completion_tokens": len(reply), "total_tokens": 0},
                },
            )
        if self.path == "/v1/embeddings":
            text = body.get("input") or ""
            if isinstance(text, list):
                text = " ".join(str(x) for x in text)
            seed = sum(ord(c) for c in str(text)) or 1
            return self._json(
                200,
                {
                    "object": "list",
                    "data": [{"object": "embedding", "index": 0, "embedding": [((seed * (i + 1)) % 97) / 97.0 for i in range(8)]}],
                    "model": body.get("model"),
                    "usage": {"prompt_tokens": max(1, len(str(text))), "total_tokens": 0},
                },
            )
        prompt = ""
        for m in reversed(body.get("messages") or []):
            if m.get("role") == "user":
                prompt = m.get("content") or ""
                break
        reply = f"[demo] you said: {prompt}"
        cid = "chatcmpl-" + uuid.uuid4().hex[:12]
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for i in range(0, len(reply), 8):
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": body.get("model"),
                    "choices": [{"index": 0, "delta": {"content": reply[i : i + 8]}, "finish_reason": None}],
                }
                self.wfile.write(b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(0.02)
            done = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": body.get("model"),
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            self.wfile.write(b"data: " + json.dumps(done, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        self._json(
            200,
            {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model"),
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": reply}}
                ],
                "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(reply), "total_tokens": 0},
            },
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model", default="demo-local")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    srv.model_name = args.model  # type: ignore[attr-defined]
    print(f"demo upstream on http://{args.host}:{args.port}  (model: {args.model})")
    print("routes: /v1/chat/completions (JSON + SSE), /v1/completions, /v1/embeddings")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
