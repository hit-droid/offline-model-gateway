"""HTTP layer: OpenAI-compatible endpoints on top of :class:`omgw.gateway.Gateway`.

Responsibilities kept in this module (all stdlib):

* routing of ``/v1/chat/completions``, ``/v1/completions``, ``/v1/embeddings``
* request ids (``X-Request-Id`` echo/generate), access log (JSONL), Prometheus ``/metrics``
* overload protection (``gateway.max_inflight`` -> 503 + Retry-After), ``/admin/reload``
* SSE passthrough with ``model`` rewriting, graceful SIGTERM shutdown
"""

from __future__ import annotations

import hmac
import json
import re
import signal
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from . import __version__
from .config import ConfigError, GatewayConfig
from .gateway import Gateway, GatewayError, rewrite_sse_line

MAX_BODY = 8 * 1024 * 1024  # 8 MiB

#: gateway path -> (route name used in metrics/access log, upstream path)
POST_ROUTES = {
    "/v1/chat/completions": ("chat", "/v1/chat/completions"),
    "/v1/completions": ("completions", "/v1/completions"),
    "/v1/embeddings": ("embeddings", "/v1/embeddings"),
}

_RID_SAFE = re.compile(r"[^A-Za-z0-9._:-]")


class GatewayHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, gateway: Gateway, host: str, port: int):
        self.gateway = gateway
        super().__init__((host, port), _Handler)


def make_server(gw: Gateway, host: str | None = None, port: int | None = None) -> GatewayHTTPServer:
    """Bind a gateway server. Pass port=0 in tests to get an ephemeral port."""
    return GatewayHTTPServer(gw, host or gw.cfg.host, gw.cfg.port if port is None else port)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "omgw/" + __version__
    server: GatewayHTTPServer

    # ---- plumbing -------------------------------------------------------
    @property
    def gw(self) -> Gateway:
        return self.server.gateway

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        if not self.gw.cfg.quiet:
            super().log_message(fmt, *args)

    # ---- request lifecycle ----------------------------------------------
    def _begin(self, method: str, path: str) -> None:
        self._t0 = time.perf_counter()
        self._t0_wall = time.time()
        self._method = method
        self._path = path
        self._route = "-"
        self._model = "-"
        self._resolved = "-"
        self._stream = False
        self._status = 0
        self._bytes = 0
        self._error: str | None = None
        rid = (self.headers.get("X-Request-Id") or "").strip()
        self._rid = _RID_SAFE.sub("", rid)[:64] or uuid.uuid4().hex

    def _finish(self) -> None:
        """Record access log + metrics after the response has been written."""
        dur = time.perf_counter() - self._t0
        gw = self.gw
        if self._route != "-" and self._status:
            labels = {"route": self._route, "model": self._resolved if self._resolved != "-" else self._model}
            gw.metrics.inc("omgw_requests_total", labels)
            gw.metrics.observe("omgw_request_duration_seconds", dur, labels)
            if self._status >= 400:
                gw.metrics.inc("omgw_request_errors_total", {**labels, "code": str(self._status)})
        try:
            gw.write_access(
                {
                    "ts": round(self._t0_wall, 3),
                    "request_id": self._rid,
                    "method": self._method,
                    "path": self._path,
                    "route": self._route,
                    "model": self._model,
                    "resolved": self._resolved,
                    "stream": self._stream,
                    "status": self._status,
                    "duration_ms": round(dur * 1000.0, 2),
                    "bytes_out": self._bytes,
                    "client": self.client_address[0] if self.client_address else "-",
                    "error": self._error,
                }
            )
        except OSError:  # access log must never take the gateway down
            pass

    # ---- response helpers -----------------------------------------------
    def _send_json(self, status: int, obj: dict, extra: dict | None = None) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._status = status
        self._bytes = len(body)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", self._rid)
        if self.close_connection:
            self.send_header("Connection", "close")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):  # pragma: no cover
            pass

    def _send_text(self, status: int, text: str, content_type: str) -> None:
        body = text.encode("utf-8")
        self._status = status
        self._bytes = len(body)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", self._rid)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):  # pragma: no cover
            pass

    def _send_error(self, exc: GatewayError) -> None:
        extra = {"WWW-Authenticate": 'Bearer realm="omgw"'} if exc.status == 401 else None
        if exc.status == 503 and exc.message.startswith("gateway overloaded"):
            extra = {"Retry-After": "1"}
        self._send_json(exc.status, exc.payload, extra)

    def _authorized(self) -> bool:
        key = self.gw.cfg.api_key
        if not key:
            return True
        header = self.headers.get("Authorization", "")
        return hmac.compare_digest(header, "Bearer " + key)

    def _read_body(self) -> bytes:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks: list[bytes] = []
            total = 0
            while True:
                line = self.rfile.readline().strip()
                if not line:
                    continue
                size = int(line.split(b";", 1)[0], 16)
                if size == 0:
                    while True:  # consume trailers up to the blank line
                        trailer = self.rfile.readline()
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                total += size
                if total > MAX_BODY:
                    raise GatewayError(413, "request body too large")
                chunks.append(self.rfile.read(size))
                self.rfile.readline()  # trailing CRLF of the chunk
            return b"".join(chunks)
        length = self.headers.get("Content-Length")
        if not length:
            return b""
        try:
            n = int(length)
        except ValueError:
            raise GatewayError(400, "invalid Content-Length") from None
        if n > MAX_BODY:
            raise GatewayError(413, "request body too large")
        return self.rfile.read(n) if n > 0 else b""

    # ---- verbs ----------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/") or "/"
        self._begin("GET", path)
        try:
            if path == "/health":
                snap = self.gw.stats_snapshot()
                return self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": __version__,
                        "models": len(self.gw.cfg.models),
                        "aliases": sorted(self.gw.cfg.aliases),
                        "uptime_seconds": snap["uptime_seconds"],
                        "inflight": snap.get("inflight", 0),
                    },
                )
            if not self._authorized():
                raise GatewayError(401, "invalid or missing API key")
            if path == "/v1/models":
                return self._send_json(200, self.gw.list_models())
            if path == "/stats":
                return self._send_json(200, self.gw.stats_snapshot())
            if path == "/metrics":
                return self._send_text(
                    200, self.gw.render_metrics(), "text/plain; version=0.0.4; charset=utf-8"
                )
            if path == "/":
                return self._send_json(
                    200,
                    {
                        "name": "omgw",
                        "version": __version__,
                        "endpoints": [
                            "/health",
                            "/v1/models",
                            "/v1/chat/completions",
                            "/v1/completions",
                            "/v1/embeddings",
                            "/stats",
                            "/metrics",
                            "/admin/reload",
                        ],
                    },
                )
            raise GatewayError(404, f"unknown path: {path}")
        except GatewayError as exc:
            self._error = exc.message
            self._send_error(exc)
        finally:
            self._finish()

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/") or "/"
        self._begin("POST", path)
        slot = False
        try:
            is_proxy = path in POST_ROUTES
            if is_proxy or path == "/admin/reload":
                slot = self.gw.enter()
                if not slot:
                    # reject before reading the body: close the connection so the unread
                    # bytes cannot desynchronise the next keep-alive request
                    self.close_connection = True
                    raise GatewayError(
                        503, "gateway overloaded: too many in-flight requests, retry shortly"
                    )
            raw = self._read_body()
            if not self._authorized():
                raise GatewayError(401, "invalid or missing API key")
            if path == "/admin/reload":
                return self._admin_reload(raw)
            route = POST_ROUTES.get(path)
            if route is None:
                raise GatewayError(404, f"unknown path: {path}")
            self._route, upstream_path = route
            return self._proxy(raw, upstream_path)
        except GatewayError as exc:
            self._error = exc.message
            self._send_error(exc)
        except (BrokenPipeError, ConnectionResetError):
            self._status = 499
            self.close_connection = True
        finally:
            if slot:
                self.gw.leave()
            self._finish()

    # ---- admin ----------------------------------------------------------
    def _admin_reload(self, raw: bytes) -> None:
        gw = self.gw
        self._route = "admin"
        path: str | None = None
        if raw:
            try:
                body = json.loads(raw)
            except ValueError:
                raise GatewayError(400, "request body is not valid JSON") from None
            if isinstance(body, dict) and body.get("path"):
                path = str(body["path"])
        if path is None:
            path = gw.cfg.source_path
        if not path:
            raise GatewayError(400, 'no config path known for this gateway; send {"path": "..."}')
        try:
            result = gw.reload_from_file(path)
        except ConfigError as exc:
            raise GatewayError(400, f"reload failed: {exc}") from None
        self._model = "-"
        return self._send_json(
            200, {"reloaded": True, "config": path, "version": __version__, **result}
        )

    # ---- proxy ----------------------------------------------------------
    def _proxy(self, raw: bytes, upstream_path: str) -> None:
        if not raw:
            raise GatewayError(400, "empty request body")
        try:
            body = json.loads(raw)
        except ValueError:
            raise GatewayError(400, "request body is not valid JSON") from None
        if not isinstance(body, dict):
            raise GatewayError(400, "request body must be a JSON object")

        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise GatewayError(400, "missing required field: model")
        stream = bool(body.get("stream")) and self._route != "embeddings"
        if stream:
            body["stream"] = True
        self._model = model
        self._stream = stream

        gw = self.gw
        candidates = gw.resolve(model)
        gw.bump("requests")
        gw.bump("by_model", model)

        upstream = None
        resp = None
        spec = None
        last_err: GatewayError | None = None
        for cand in candidates:
            try:
                upstream, resp = gw.open_request(cand, body, upstream_path)
                spec = cand
                break
            except GatewayError as exc:
                last_err = exc
                # 4xx (except 408/429) means the request itself is bad: don't try another model.
                if 400 <= exc.status < 500 and exc.status not in (408, 429):
                    break

        if upstream is None or resp is None or spec is None:
            gw.bump("errors")
            raise last_err or GatewayError(502, "no backend available")

        self._resolved = spec.id
        if stream:
            self._relay_stream(upstream, resp, spec)
            return

        try:
            data = resp.read()
        finally:
            upstream.close()
        try:
            obj = json.loads(data)
        except ValueError:
            gw.bump("errors")
            raise GatewayError(502, "upstream returned invalid JSON") from None
        if isinstance(obj, dict):
            obj["model"] = spec.id
            usage = obj.get("usage")
            if isinstance(usage, dict):
                gw.add_usage(spec.id, usage)
        self._send_json(200, obj, {"X-OMGW-Model": spec.id})

    def _relay_stream(self, upstream, resp, spec) -> None:
        self._status = 200
        self._bytes = 0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-OMGW-Model", spec.id)
        self.send_header("X-Request-Id", self._rid)
        self.end_headers()
        self.close_connection = True
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                out = rewrite_sse_line(line, spec.id)
                self.wfile.write(out)
                self.wfile.flush()
                self._bytes += len(out)
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            self.gw.bump("aborted")
        finally:
            upstream.close()


def serve(
    cfg: GatewayConfig,
    *,
    host: str | None = None,
    port: int | None = None,
    gw: Gateway | None = None,
    reaper: bool = True,
) -> None:
    """Run the gateway until Ctrl-C / SIGTERM."""
    gw = gw or Gateway(cfg)
    srv = make_server(gw, host, port)
    if reaper:
        gw.start_reaper()
    h, p = srv.server_address[0], srv.server_address[1]
    banner = f"omgw {__version__} listening on http://{h}:{p}"
    print(banner)
    print(f"models: {', '.join(m.id for m in cfg.models) or '(none)'}")
    if cfg.aliases:
        print("aliases: " + ", ".join(f"{k}->{'|'.join(v)}" for k, v in cfg.aliases.items()))
    if cfg.access_log:
        print(f"access log: {cfg.access_log}")

    def _stop(signum, frame):  # pragma: no cover - signal path
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _stop)
        except (ValueError, OSError):  # not in the main thread (embedded use / tests)
            pass

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        gw.shutdown()
