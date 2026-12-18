from __future__ import annotations

import http.client
import json
import os
import stat
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

from omgw.config import parse_config
from omgw.gateway import Gateway
from omgw.server import make_server
from support import write_gguf

FAKE_LLAMA_SERVER = textwrap.dedent(
    '''
    """A stand-in for llama-server: /health + /v1/chat/completions with deterministic output."""
    import argparse, json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    p = argparse.ArgumentParser()
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("-c", "--ctx-size", type=int, default=0)
    p.add_argument("-ngl", "--n-gpu-layers", type=int, default=0)
    p.add_argument("-t", "--threads", type=int, default=0)
    args, _unknown = p.parse_known_args()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            if self.path == "/health": return self._json(200, {"status": "ok"})
            self._json(404, {"error": "not found"})
        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            self._json(200, {
                "id": "x", "object": "chat.completion", "model": body.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "managed:" + args.model.split("/")[-1]}}],
            })
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()
    '''
)


class ManagedModelTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        d = Path(self.tmp.name)

        self.gguf = write_gguf(d / "tiny.gguf", {"general.architecture": "llama", "general.name": "tiny"})
        server_py = d / "fake_llama_server.py"
        server_py.write_text(FAKE_LLAMA_SERVER, encoding="utf-8")
        wrapper = d / "fake-llama-server"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{server_py}" "$@"\n', encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.wrapper = wrapper

    def _start(self):
        cfg = parse_config(
            {
                "gateway": {"host": "127.0.0.1", "port": 0, "quiet": True},
                "model": [
                    {
                        "id": "tiny",
                        "type": "managed",
                        "gguf": str(self.gguf),
                        "llama_server": str(self.wrapper),
                        "start_timeout": 20,
                        "idle_seconds": 30,
                    }
                ],
            }
        )
        gw = Gateway(cfg)
        srv = make_server(gw, "127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        def stop():
            srv.shutdown()
            srv.server_close()
            gw.shutdown()

        self.addCleanup(stop)
        return gw, srv.server_address[1]

    @staticmethod
    def _chat(port):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        body = json.dumps({"model": "tiny", "messages": [{"role": "user", "content": "hi"}]}).encode()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, json.loads(data)

    def test_spawn_reuse_reap_restart(self):
        gw, port = self._start()
        mp = gw._managed["tiny"]
        self.assertFalse(mp.running)

        status, obj = self._chat(port)
        self.assertEqual(status, 200)
        self.assertEqual(obj["choices"][0]["message"]["content"], "managed:tiny.gguf")
        self.assertEqual(obj["model"], "tiny")
        self.assertTrue(mp.running)
        self.assertEqual(mp.starts, 1)
        first_pid = mp.pid
        self.assertIsNotNone(first_pid)

        status, _ = self._chat(port)
        self.assertEqual(status, 200)
        self.assertEqual(mp.starts, 1, "second request must reuse the running process")
        self.assertEqual(mp.pid, first_pid)

        # idle reaper stops the process once idle_seconds elapse
        self.assertEqual(gw.reap_idle(now=time.monotonic() + 31), ["tiny"])
        self.assertFalse(mp.running)

        status, _ = self._chat(port)
        self.assertEqual(status, 200)
        self.assertEqual(mp.starts, 2, "model must be respawned after being reaped")


if __name__ == "__main__":
    unittest.main()
