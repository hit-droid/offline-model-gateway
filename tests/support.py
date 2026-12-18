"""Shared test helpers: a fake OpenAI-compatible upstream and a GGUF builder."""

from __future__ import annotations

import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def build_gguf_bytes(meta: dict) -> bytes:
    """Build a small valid GGUF v3 file with the given metadata (no tensors)."""
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, 0, len(meta))
    for key, value in meta.items():
        kb = key.encode("utf-8")
        out += struct.pack("<Q", len(kb)) + kb
        if isinstance(value, bool):
            out += struct.pack("<I", 7) + struct.pack("<?", value)
        elif isinstance(value, int):
            out += struct.pack("<I", 10) + struct.pack("<Q", value)
        elif isinstance(value, float):
            out += struct.pack("<I", 6) + struct.pack("<f", value)
        elif isinstance(value, str):
            vb = value.encode("utf-8")
            out += struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb
        elif isinstance(value, (list, tuple)):
            out += struct.pack("<I", 9) + struct.pack("<IQ", 8, len(value))
            for item in value:
                ib = str(item).encode("utf-8")
                out += struct.pack("<Q", len(ib)) + ib
        else:
            raise TypeError(f"unsupported metadata type for {key!r}: {type(value)!r}")
    return bytes(out)


def write_gguf(path: Path, meta: dict) -> Path:
    path.write_bytes(build_gguf_bytes(meta))
    return path


class FakeUpstream:
    """A tiny OpenAI-compatible upstream server with deterministic output.

    Non-stream: content is ``echo:<model field the upstream received>``.
    Stream: two delta chunks ``hel`` + ``lo``, a stop chunk, then ``[DONE]``.
    """

    def __init__(self, name: str = "fake-upstream"):
        self.name = name
        self.seen_models: list[str] = []
        self.seen_paths: list[str] = []
        self.calls = 0
        self.attempts = 0  # every POST that reached the server, failures included
        # fault injection knobs (mutate at runtime from tests)
        self.delay = 0.0            # seconds to sleep before answering each POST
        self.fail_status: int | None = None  # when set, answer POSTs with this status
        self.fail_remaining = 0     # how many upcoming POSTs fail; -1 = forever
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # noqa: D401 - silence test noise
                return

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
                return self._json(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                outer.attempts += 1
                if outer.delay:
                    time.sleep(outer.delay)
                if outer.fail_status is not None:
                    remaining = outer.fail_remaining
                    if remaining == -1 or remaining > 0:
                        if remaining > 0:
                            outer.fail_remaining -= 1
                        return self._json(
                            outer.fail_status,
                            {"error": {"message": "injected failure", "type": "server_error"}},
                        )
                outer.calls += 1
                outer.seen_models.append(body.get("model"))
                outer.seen_paths.append(self.path)
                if self.path == "/v1/completions":
                    return self._json(
                        200,
                        {
                            "id": "cmpl-fake",
                            "object": "text_completion",
                            "model": body.get("model"),
                            "choices": [{"text": "echo:" + str(body.get("model")), "index": 0, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
                        },
                    )
                if self.path == "/v1/embeddings":
                    return self._json(
                        200,
                        {
                            "object": "list",
                            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                            "model": body.get("model"),
                            "usage": {"prompt_tokens": 4, "total_tokens": 4},
                        },
                    )
                if self.path != "/v1/chat/completions":
                    return self._json(404, {"error": "not found"})
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    for piece in ("hel", "lo"):
                        chunk = {
                            "id": "chatcmpl-fake",
                            "object": "chat.completion.chunk",
                            "model": body.get("model"),
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                        self.wfile.flush()
                    done = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion.chunk",
                        "model": body.get("model"),
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(b"data: " + json.dumps(done).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                self._json(
                    200,
                    {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion",
                        "model": body.get("model"),
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "echo:" + str(body.get("model"))},
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    },
                )

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._srv.daemon_threads = True
        self.port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "FakeUpstream":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._srv.shutdown()
        self._srv.server_close()
