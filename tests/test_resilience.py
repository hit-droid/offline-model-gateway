"""v0.2 resilience / observability tests: pools, retries, breaker, metrics, reload, logs."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from omgw import __version__
from omgw.config import load_config, parse_config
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


def _wait_until(predicate, timeout=5.0, interval=0.02):
    """The server records metrics / access-log lines just after flushing the response."""
    deadline = time.time() + timeout
    while True:
        value = predicate()
        if value:
            return value
        if time.time() >= deadline:
            return value
        time.sleep(interval)


class ResilienceTest(unittest.TestCase):
    def _start(self, models, aliases=None, clock=None, **overrides):
        gw_block = {"host": "127.0.0.1", "port": 0, "quiet": True}
        gw_block.update(overrides)
        cfg = parse_config({"gateway": gw_block, "model": models, "aliases": aliases or {}})
        gw = Gateway(cfg, clock=clock) if clock else Gateway(cfg)
        srv = make_server(gw, "127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

        def stop():
            srv.shutdown()
            srv.server_close()

        self.addCleanup(stop)
        return gw, srv.server_address[1]

    # ---- endpoint pools ---------------------------------------------------
    def test_round_robin_across_endpoints(self):
        with FakeUpstream() as u1, FakeUpstream() as u2:
            gw, port = self._start(
                [{"id": "rr", "type": "openai", "base_urls": [u1.base_url, u2.base_url]}],
                retry_attempts=0,
            )
            for _ in range(4):
                status, _, _ = _request(
                    port, "POST", "/v1/chat/completions", {"model": "rr", "messages": []}
                )
                self.assertEqual(status, 200)
            self.assertEqual(u1.calls, 2)
            self.assertEqual(u2.calls, 2)

    def test_failover_when_first_endpoint_is_dead(self):
        with FakeUpstream() as live:
            dead = "http://127.0.0.1:9"
            gw, port = self._start(
                [{"id": "fo", "type": "openai", "base_urls": [dead, live.base_url]}],
                retry_attempts=0,
            )
            for _ in range(4):
                status, _, data = _request(
                    port, "POST", "/v1/chat/completions", {"model": "fo", "messages": []}
                )
                self.assertEqual(status, 200, data)
            self.assertEqual(live.calls, 4)
            eps = {e["url"]: e for e in gw.stats_snapshot()["endpoints"]}
            self.assertGreaterEqual(eps[dead]["failures"], 1)
            self.assertGreaterEqual(eps[live.base_url]["successes"], 1)

    # ---- retries ----------------------------------------------------------
    def test_retry_on_5xx_then_success(self):
        with FakeUpstream() as up:
            up.fail_status = 500
            up.fail_remaining = 1
            gw, port = self._start(
                [{"id": "flaky", "type": "openai", "base_url": up.base_url}],
                retry_attempts=2,
                retry_backoff=0.01,
            )
            status, _, _ = _request(
                port, "POST", "/v1/chat/completions", {"model": "flaky", "messages": []}
            )
            self.assertEqual(status, 200)
            self.assertEqual(up.attempts, 2)
            self.assertEqual(up.calls, 1)
            self.assertEqual(gw.stats_snapshot()["retries"], 1)
            self.assertEqual(gw.metrics.counter_value("omgw_retries_total", {"model": "flaky"}), 1)

    def test_client_error_is_not_retried(self):
        with FakeUpstream() as up:
            up.fail_status = 400
            up.fail_remaining = -1
            gw, port = self._start(
                [{"id": "bad", "type": "openai", "base_url": up.base_url}],
                retry_attempts=2,
                retry_backoff=0.0,
            )
            status, _, data = _request(
                port, "POST", "/v1/chat/completions", {"model": "bad", "messages": []}
            )
            self.assertEqual(status, 400)
            self.assertEqual(up.attempts, 1)
            self.assertEqual(gw.stats_snapshot()["retries"], 0)
            self.assertIn("injected failure", data.decode())

    # ---- circuit breaker --------------------------------------------------
    def test_circuit_breaker_opens_then_cools_down(self):
        with FakeUpstream() as bad, FakeUpstream() as good:
            bad.fail_status = 500
            bad.fail_remaining = -1
            clock = {"now": 1000.0}
            gw, port = self._start(
                [
                    {
                        "id": "cb",
                        "type": "openai",
                        "base_urls": [bad.base_url, good.base_url],
                    }
                ],
                retry_attempts=0,
                circuit_failures=1,
                circuit_cooldown=30.0,
                clock=lambda: clock["now"],
            )
            # request 1: rr starts at the bad endpoint -> fails -> breaker opens -> good answers
            status, _, _ = _request(
                port, "POST", "/v1/chat/completions", {"model": "cb", "messages": []}
            )
            self.assertEqual(status, 200)
            self.assertEqual(bad.attempts, 1)
            eps = {e["url"]: e for e in gw.stats_snapshot()["endpoints"]}
            self.assertTrue(eps[bad.base_url]["open"])
            self.assertFalse(eps[good.base_url]["open"])

            # while open, the bad endpoint is skipped entirely (only the good one is dialed)
            for _ in range(4):
                status, _, _ = _request(
                    port, "POST", "/v1/chat/completions", {"model": "cb", "messages": []}
                )
                self.assertEqual(status, 200)
            self.assertEqual(bad.attempts, 1)
            self.assertEqual(good.calls, 5)
            text = gw.render_metrics()
            self.assertIn(
                'omgw_endpoint_circuit_open{model="cb",url="%s"} 1' % bad.base_url, text
            )

            # after the cooldown the breaker is half-open: bad gets probed again
            clock["now"] += 31.0
            eps = {e["url"]: e for e in gw.stats_snapshot()["endpoints"]}
            self.assertFalse(eps[bad.base_url]["open"])
            for _ in range(2):
                status, _, _ = _request(
                    port, "POST", "/v1/chat/completions", {"model": "cb", "messages": []}
                )
                self.assertEqual(status, 200)
            self.assertGreaterEqual(bad.attempts, 2)  # probed again, failed again, re-opened
            eps = {e["url"]: e for e in gw.stats_snapshot()["endpoints"]}
            self.assertTrue(eps[bad.base_url]["open"])

    def test_breaker_fails_open_when_every_endpoint_is_tripped(self):
        with FakeUpstream() as only:
            only.fail_status = 500
            only.fail_remaining = -1
            gw, port = self._start(
                [{"id": "solo", "type": "openai", "base_url": only.base_url}],
                retry_attempts=0,
                circuit_failures=1,
                circuit_cooldown=600.0,
            )
            # trip the breaker: the upstream 500 is passed through verbatim
            status, _, data = _request(
                port, "POST", "/v1/chat/completions", {"model": "solo", "messages": []}
            )
            self.assertEqual(status, 500)
            self.assertIn("injected failure", data.decode())
            self.assertEqual(only.attempts, 1)
            self.assertTrue(gw.stats_snapshot()["endpoints"][0]["open"])
            # every endpoint is tripped -> fail open: the next request still reaches it
            only.fail_status = None
            status, _, _ = _request(
                port, "POST", "/v1/chat/completions", {"model": "solo", "messages": []}
            )
            self.assertEqual(status, 200)
            self.assertEqual(only.attempts, 2)
            self.assertFalse(gw.stats_snapshot()["endpoints"][0]["open"])

    # ---- metrics ----------------------------------------------------------
    def test_metrics_endpoint_prometheus_text(self):
        with FakeUpstream() as up:
            gw, port = self._start([{"id": "m1", "type": "openai", "base_url": up.base_url}])
            status, _, _ = _request(
                port, "POST", "/v1/chat/completions", {"model": "m1", "messages": []}
            )
            self.assertEqual(status, 200)
            def scrape():
                st, hd, body = _request(port, "GET", "/metrics")
                txt = body.decode()
                return (st, hd, txt) if 'omgw_requests_total{model="m1",route="chat"} 1' in txt else None

            status, headers, text = _wait_until(scrape)
            self.assertEqual(status, 200)
            self.assertIn("text/plain", headers.get("content-type", ""))
            self.assertIn(f'omgw_build_info{{version="{__version__}"}} 1', text)
            self.assertIn('omgw_requests_total{model="m1",route="chat"} 1', text)
            self.assertIn("omgw_request_duration_seconds_bucket", text)
            self.assertIn("omgw_request_duration_seconds_count", text)
            self.assertIn('omgw_tokens_total{kind="prompt",model="m1"} 1', text)
            self.assertIn('omgw_tokens_total{kind="completion",model="m1"} 1', text)
            self.assertIn("omgw_inflight_requests 0", text)
            self.assertIn("omgw_uptime_seconds", text)
            self.assertIn("omgw_endpoint_circuit_open", text)

    def test_metrics_requires_auth_when_api_key_set(self):
        with FakeUpstream() as up:
            gw, port = self._start(
                [{"id": "m1", "type": "openai", "base_url": up.base_url}], api_key="k"
            )
            status, _, _ = _request(port, "GET", "/metrics")
            self.assertEqual(status, 401)
            status, _, _ = _request(port, "GET", "/metrics", headers={"Authorization": "Bearer k"})
            self.assertEqual(status, 200)

    # ---- new OpenAI routes ------------------------------------------------
    def test_completions_and_embeddings_routes(self):
        with FakeUpstream() as up:
            gw, port = self._start(
                [{"id": "m", "type": "openai", "base_url": up.base_url, "upstream": "up-model"}]
            )
            status, headers, data = _request(
                port, "POST", "/v1/completions", {"model": "m", "prompt": "hi"}
            )
            self.assertEqual(status, 200)
            obj = json.loads(data)
            self.assertEqual(obj["model"], "m")
            self.assertEqual(obj["choices"][0]["text"], "echo:up-model")
            self.assertEqual(up.seen_paths[-1], "/v1/completions")
            self.assertEqual(headers.get("x-omgw-model"), "m")

            status, _, data = _request(
                port, "POST", "/v1/embeddings", {"model": "m", "input": "hi"}
            )
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(data)["model"], "m")
            self.assertEqual(up.seen_paths[-1], "/v1/embeddings")

            snap = gw.stats_snapshot()
            self.assertEqual(snap["prompt_tokens"], 6)  # 2 (completions) + 4 (embeddings)
            self.assertEqual(snap["completion_tokens"], 3)

    # ---- admin reload -----------------------------------------------------
    def test_admin_reload_hot_swaps_models(self):
        with FakeUpstream() as up, tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "gateway.json"
            base = {
                "gateway": {"host": "127.0.0.1", "port": 0, "quiet": True},
                "model": [{"id": "one", "type": "openai", "base_url": up.base_url}],
            }
            cfg_path.write_text(json.dumps(base), encoding="utf-8")
            gw = Gateway(load_config(str(cfg_path)))
            srv = make_server(gw, "127.0.0.1", 0)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
            port = srv.server_address[1]

            status, _, _ = _request(
                port, "POST", "/v1/chat/completions", {"model": "two", "messages": []}
            )
            self.assertEqual(status, 404)

            new = json.loads(json.dumps(base))
            new["model"].append({"id": "two", "type": "openai", "base_url": up.base_url})
            cfg_path.write_text(json.dumps(new), encoding="utf-8")

            status, _, data = _request(port, "POST", "/admin/reload", {})
            self.assertEqual(status, 200, data)
            obj = json.loads(data)
            self.assertTrue(obj["reloaded"])
            self.assertEqual(obj["models"], 2)

            status, _, _ = _request(
                port, "POST", "/v1/chat/completions", {"model": "two", "messages": []}
            )
            self.assertEqual(status, 200)
            ids = [m["id"] for m in _request(port, "GET", "/v1/models")[2] and json.loads(_request(port, "GET", "/v1/models")[2])["data"]]
            self.assertIn("two", ids)

    def test_admin_reload_bad_config_keeps_old_one(self):
        with FakeUpstream() as up, tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "gateway.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "gateway": {"host": "127.0.0.1", "port": 0, "quiet": True},
                        "model": [{"id": "one", "type": "openai", "base_url": up.base_url}],
                    }
                ),
                encoding="utf-8",
            )
            gw = Gateway(load_config(str(cfg_path)))
            srv = make_server(gw, "127.0.0.1", 0)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
            port = srv.server_address[1]

            bad = Path(td) / "broken.json"
            bad.write_text("{not json", encoding="utf-8")
            status, _, data = _request(port, "POST", "/admin/reload", {"path": str(bad)})
            self.assertEqual(status, 400)
            self.assertIn("reload failed", data.decode())
            status, _, _ = _request(
                port, "POST", "/v1/chat/completions", {"model": "one", "messages": []}
            )
            self.assertEqual(status, 200)  # the old config is still serving

    # ---- access log / request ids -----------------------------------------
    def test_access_log_and_request_id(self):
        with FakeUpstream() as up, tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "access.jsonl"
            gw, port = self._start(
                [{"id": "m", "type": "openai", "base_url": up.base_url}],
                access_log=str(log_path),
            )
            status, headers, _ = _request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": "m", "messages": []},
                headers={"X-Request-Id": "req-abc-123"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("x-request-id"), "req-abc-123")

            status, headers, _ = _request(port, "GET", "/health")
            self.assertEqual(status, 200)
            self.assertRegex(headers.get("x-request-id", ""), r"^[0-9a-f]{32}$")

            def read_recs():
                recs = [
                    json.loads(line)
                    for line in log_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                return recs if any(r["path"] == "/health" for r in recs) else None

            recs = _wait_until(read_recs)
            self.assertTrue(recs, "access log never recorded the /health request")
            chat = [r for r in recs if r["path"] == "/v1/chat/completions"]
            self.assertEqual(len(chat), 1)
            rec = chat[0]
            self.assertEqual(rec["request_id"], "req-abc-123")
            self.assertEqual(rec["status"], 200)
            self.assertEqual(rec["model"], "m")
            self.assertEqual(rec["resolved"], "m")
            self.assertEqual(rec["route"], "chat")
            self.assertGreater(rec["duration_ms"], 0)
            self.assertEqual(rec["stream"], False)
            self.assertIsNone(rec["error"])
            self.assertTrue(any(r["path"] == "/health" for r in recs))

    # ---- overload protection ---------------------------------------------
    def test_overload_returns_503_with_retry_after(self):
        with FakeUpstream() as up:
            up.delay = 0.5
            gw, port = self._start(
                [{"id": "slow", "type": "openai", "base_url": up.base_url}], max_inflight=1
            )
            result = {}

            def first():
                result["status"] = _request(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "slow", "messages": []},
                    timeout=10,
                )[0]

            t = threading.Thread(target=first)
            t.start()
            for _ in range(100):
                if gw.stats_snapshot().get("inflight", 0) >= 1:
                    break
                time.sleep(0.01)
            status, headers, data = _request(
                port, "POST", "/v1/chat/completions", {"model": "slow", "messages": []}
            )
            self.assertEqual(status, 503)
            self.assertEqual(headers.get("retry-after"), "1")
            self.assertEqual(headers.get("connection", "").lower(), "close")
            self.assertIn("overloaded", data.decode())
            t.join()
            self.assertEqual(result["status"], 200)
            self.assertEqual(gw.stats_snapshot()["inflight"], 0)

    # ---- streaming still works through the new layer ----------------------
    def test_streaming_keeps_request_id_and_counts_bytes(self):
        with FakeUpstream() as up, tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "access.jsonl"
            gw, port = self._start(
                [{"id": "m", "type": "openai", "base_url": up.base_url}],
                access_log=str(log_path),
            )
            status, headers, data = _request(
                port,
                "POST",
                "/v1/chat/completions",
                {"model": "m", "stream": True, "messages": []},
            )
            self.assertEqual(status, 200)
            self.assertIn("text/event-stream", headers.get("content-type", ""))
            self.assertTrue(headers.get("x-request-id"))
            self.assertIn(b"[DONE]", data)
            def read_stream_rec():
                for line in log_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["path"] == "/v1/chat/completions":
                        return r
                return None

            rec = _wait_until(read_stream_rec)
            self.assertIsNotNone(rec, "access log never recorded the streaming request")
            self.assertTrue(rec["stream"])
            self.assertEqual(rec["status"], 200)
            self.assertGreater(rec["bytes_out"], 0)


if __name__ == "__main__":
    unittest.main()
