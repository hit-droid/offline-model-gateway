"""HTTP layer: OpenAI-compatible endpoints on top of :class:`omgw.gateway.Gateway`."""

from __future__ import annotations

import hmac
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from . import __version__
from .config import GatewayConfig
from .gateway import Gateway, GatewayError, rewrite_sse_line

MAX_BODY = 8 * 1024 * 1024  # 8 MiB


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

    def _send_json(self, status: int, obj: dict, extra: dict | None = None) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):  # pragma: no cover
            pass

    def _send_error(self, exc: GatewayError) -> None:
        extra = {"WWW-Authenticate": 'Bearer realm="omgw"'} if exc.status == 401 else None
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
        try:
            if path == "/health":
                return self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": __version__,
                        "models": len(self.gw.cfg.models),
                        "aliases": sorted(self.gw.cfg.aliases),
                    },
                )
            if not self._authorized():
                raise GatewayError(401, "invalid or missing API key")
            if path == "/v1/models":
                return self._send_json(200, self.gw.list_models())
            if path == "/stats":
                return self._send_json(200, self.gw.stats_snapshot())
            if path == "/":
                return self._send_json(
                    200,
                    {
                        "name": "omgw",
                        "version": __version__,
                        "endpoints": ["/health", "/v1/models", "/v1/chat/completions", "/stats"],
                    },
                )
            raise GatewayError(404, f"unknown path: {path}")
        except GatewayError as exc:
            self._send_error(exc)

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/") or "/"
        try:
            raw = self._read_body()
            if not self._authorized():
                raise GatewayError(401, "invalid or missing API key")
            if path == "/v1/chat/completions":
                return self._chat(raw)
            raise GatewayError(404, f"unknown path: {path}")
        except GatewayError as exc:
            self._send_error(exc)

    # ---- chat -----------------------------------------------------------
    def _chat(self, raw: bytes) -> None:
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
        stream = bool(body.get("stream"))

        gw = self.gw
        candidates = gw.resolve(model)

        self.gw.bump("requests")
        self.gw.bump("by_model", model)

        upstream = None
        resp = None
        spec = None
        last_err: GatewayError | None = None
        for cand in candidates:
            try:
                upstream, resp = gw.open_chat(cand, body)
                spec = cand
                break
            except GatewayError as exc:
                last_err = exc
                # 4xx (except 408/429) means the request itself is bad: don't try another model.
                if 400 <= exc.status < 500 and exc.status not in (408, 429):
                    break

        if upstream is None or resp is None or spec is None:
            self.gw.bump("errors")
            raise last_err or GatewayError(502, "no backend available")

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
            self.gw.bump("errors")
            raise GatewayError(502, "upstream returned invalid JSON") from None
        if isinstance(obj, dict):
            obj["model"] = spec.id
        self._send_json(200, obj, {"X-OMGW-Model": spec.id})

    def _relay_stream(self, upstream, resp, spec) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-OMGW-Model", spec.id)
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
        except (BrokenPipeError, ConnectionResetError, socket.timeout):
            self.gw.bump("aborted")
        finally:
            upstream.close()


def serve(cfg: GatewayConfig, *, host: str | None = None, port: int | None = None,
          gw: Gateway | None = None, reaper: bool = True) -> None:
    """Run the gateway until Ctrl-C."""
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
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()
        gw.shutdown()
