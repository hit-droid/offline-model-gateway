from __future__ import annotations

import http.client
import json
import threading
import unittest

from omgw.config import parse_config
from omgw.gateway import Gateway
from omgw.server import make_server
from support import FakeUpstream


def _request(port, method, path, body=None, headers=None, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    payload = None
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    if body is not None:
        payload = body if isinstance(body, (bytes, str)) else json.dumps(body).encode()
    conn.request(method, path, body=payload, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read()
    status = resp.status
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return status, resp_headers, data


class GatewayServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = FakeUpstream().__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.upstream.__exit__()

    def _start(self, **overrides):
        models = overrides.pop(
            "models",
            [
                {"id": "test-model", "type": "openai", "base_url": self.upstream.base_url, "upstream": "fake-up"},
                {"id": "dead-model", "type": "openai", "base_url": "http://127.0.0.1:1"},
            ],
        )
        aliases = overrides.pop("aliases", {"auto": ["dead-model", "test-model"]})
        gw_block = {"host": "127.0.0.1", "port": 0, "quiet": True}
        gw_block.update(overrides)
        cfg = parse_config({"gateway": gw_block, "model": models, "aliases": aliases})
        gw = Gateway(cfg)
        srv = make_server(gw, "127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        def stop():
            srv.shutdown()
            srv.server_close()

        self.addCleanup(stop)
        return gw, srv.server_address[1]

    def test_health_and_models(self):
        gw, port = self._start()
        status, _, data = _request(port, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["status"], "ok")

        status, _, data = _request(port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        ids = [m["id"] for m in json.loads(data)["data"]]
        self.assertIn("test-model", ids)
        self.assertIn("auto", ids)

    def test_chat_rewrites_model_both_ways(self):
        self.upstream.seen_models.clear()
        gw, port = self._start()
        status, headers, data = _request(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        obj = json.loads(data)
        self.assertEqual(obj["model"], "test-model")
        self.assertEqual(obj["choices"][0]["message"]["content"], "echo:fake-up")
        self.assertEqual(headers.get("x-omgw-model"), "test-model")
        # the upstream must have received the *upstream* model name, not the gateway id
        self.assertEqual(self.upstream.seen_models[-1], "fake-up")

    def test_streaming_sse(self):
        gw, port = self._start()
        status, headers, data = _request(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "test-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("content-type", ""))
        text = data.decode()
        self.assertIn("data: [DONE]", text)
        self.assertIn('"content":"hel"', text)
        self.assertIn('"content":"lo"', text)
        self.assertIn('"model":"test-model"', text)
        self.assertNotIn("fake-up", text)

    def test_alias_falls_back_to_next_candidate(self):
        gw, port = self._start()
        status, headers, data = _request(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("x-omgw-model"), "test-model")
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "echo:fake-up")
        snap = gw.stats_snapshot()
        self.assertEqual(snap["requests"], 1)
        self.assertEqual(snap["by_model"]["auto"], 1)
        self.assertEqual(snap["requests"], 1)  # fallback must not double-count the request

    def test_unknown_model_404(self):
        gw, port = self._start()
        status, _, data = _request(port, "POST", "/v1/chat/completions", {"model": "nope", "messages": []})
        self.assertEqual(status, 404)
        self.assertIn("model not found", data.decode())

    def test_auth_required_when_configured(self):
        gw, port = self._start(api_key="s3cret")
        status, headers, _ = _request(port, "GET", "/v1/models")
        self.assertEqual(status, 401)
        self.assertIn("bearer", headers.get("www-authenticate", "").lower())
        status, _, _ = _request(port, "GET", "/v1/models", headers={"Authorization": "Bearer s3cret"})
        self.assertEqual(status, 200)

    def test_bad_json_400(self):
        gw, port = self._start()
        status, _, data = _request(port, "POST", "/v1/chat/completions", b"{not json")
        self.assertEqual(status, 400)
        self.assertIn("not valid JSON", data.decode())

    def test_missing_model_field_400(self):
        gw, port = self._start()
        status, _, data = _request(port, "POST", "/v1/chat/completions", {"messages": []})
        self.assertEqual(status, 400)
        self.assertIn("model", data.decode())

    def test_stats_endpoint(self):
        gw, port = self._start()
        _request(port, "POST", "/v1/chat/completions", {"model": "test-model", "messages": []})
        status, _, data = _request(port, "GET", "/stats")
        self.assertEqual(status, 200)
        snap = json.loads(data)
        self.assertGreaterEqual(snap["requests"], 1)
        self.assertEqual(snap["managed"], [])


if __name__ == "__main__":
    unittest.main()
