"""Routing, upstream forwarding and managed llama-server processes."""

from __future__ import annotations

import http.client
import json
import socket
import subprocess
import threading
import time
from urllib.parse import urlsplit

from . import __version__
from .config import GatewayConfig, ModelSpec


class GatewayError(Exception):
    """An error that maps onto an HTTP response for the client."""

    def __init__(self, status: int, message: str, payload: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.payload = payload or {
            "error": {"message": message, "type": "gateway_error", "code": status}
        }


def rewrite_sse_line(line: bytes, model_id: str) -> bytes:
    """Rewrite the `model` field of one SSE line; pass through everything else."""
    stripped = line.strip()
    if not stripped.startswith(b"data:"):
        return line
    data = stripped[5:].strip()
    if not data or data == b"[DONE]":
        return line
    try:
        obj = json.loads(data)
    except ValueError:
        return line
    if isinstance(obj, dict) and "model" in obj:
        obj["model"] = model_id
    return b"data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"


def _probe(host: str, port: int, path: str, timeout: float = 2.0) -> int | None:
    """GET a URL on 127.0.0.1-style host; return the HTTP status or None on any error."""
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        conn.request("GET", path)
        resp = conn.getresponse()
        resp.read()
        status = resp.status
        conn.close()
        return status
    except (OSError, http.client.HTTPException):
        return None


def _health_ok(host: str, port: int) -> bool:
    status = _probe(host, port, "/health")
    if status == 200:
        return True
    if status == 404:  # older llama-server without /health: fall back to /v1/models
        return _probe(host, port, "/v1/models") == 200
    return False


def _terminate(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


class ManagedProcess:
    """A llama-server child process started on demand for one GGUF model."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.last_used = 0.0
        self.starts = 0
        self.last_error: str | None = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self.running and self._proc is not None else None

    def _pick_port(self) -> int:
        if self.spec.port:
            return self.spec.port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((self.spec.host, 0))
            return int(s.getsockname()[1])

    def base_url(self) -> str:
        assert self.port is not None
        host = self.spec.host
        if ":" in host:  # IPv6 literal
            host = f"[{host}]"
        return f"http://{host}:{self.port}"

    def ensure_running(self) -> str:
        with self._lock:
            if self.running:
                self.last_used = time.monotonic()
                return self.base_url()
            self._spawn()
            return self.base_url()

    def _spawn(self) -> None:
        spec = self.spec
        port = self._pick_port()
        cmd = [spec.llama_server, "-m", str(spec.gguf), "--host", spec.host, "--port", str(port)]
        if spec.ctx_size:
            cmd += ["-c", str(spec.ctx_size)]
        if spec.n_gpu_layers is not None:
            cmd += ["-ngl", str(spec.n_gpu_layers)]
        if spec.threads:
            cmd += ["-t", str(spec.threads)]
        cmd += list(spec.extra_args)
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
            )
        except OSError as exc:
            self.last_error = str(exc)
            raise GatewayError(503, f"failed to start {spec.llama_server!r} for model {spec.id!r}: {exc}")

        deadline = time.monotonic() + spec.start_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                self.last_error = f"exited early with code {proc.returncode}"
                raise GatewayError(
                    503, f"llama-server exited early (code {proc.returncode}) for model {spec.id!r}"
                )
            if _health_ok(spec.host, port):
                self._proc = proc
                self.port = port
                self.starts += 1
                self.last_used = time.monotonic()
                self.last_error = None
                return
            time.sleep(0.25)

        _terminate(proc)
        self.last_error = "start timed out"
        raise GatewayError(
            504, f"llama-server for {spec.id!r} did not become healthy within {spec.start_timeout:.0f}s"
        )

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is not None:
                _terminate(proc)
            self.port = None


class ChatUpstream:
    """One request-scoped connection to an OpenAI-compatible upstream."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: float = 600.0):
        u = urlsplit(base_url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise GatewayError(500, f"invalid backend url: {base_url!r}")
        self._scheme = u.scheme
        self._host = u.hostname
        self._port = u.port or (443 if u.scheme == "https" else 80)
        self._base = (u.path or "").rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._conn: http.client.HTTPConnection | None = None

    def open(self, payload: dict) -> http.client.HTTPResponse:
        cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        conn = cls(self._host, self._port, timeout=self._timeout)
        self._conn = conn
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        if self._api_key:
            headers["Authorization"] = "Bearer " + self._api_key
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request("POST", self._base + "/v1/chat/completions", body, headers)
        return conn.getresponse()

    def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # pragma: no cover - best effort cleanup
                pass


class Gateway:
    """The routing core: model registry, stats, upstream forwarding, reaper."""

    def __init__(self, cfg: GatewayConfig, *, clock=time.monotonic):
        self.cfg = cfg
        self._clock = clock
        self._lock = threading.Lock()
        self._models: dict[str, ModelSpec] = cfg.by_id()
        self._managed: dict[str, ManagedProcess] = {
            m.id: ManagedProcess(m) for m in cfg.models if m.type == "managed"
        }
        self.stats: dict = {
            "requests": 0,
            "errors": 0,
            "aborted": 0,
            "by_model": {},
            "started_at": time.time(),
        }

    # ---- registry -------------------------------------------------------
    def resolve(self, name: str) -> list[ModelSpec]:
        try:
            return self.cfg.resolve(name)
        except KeyError:
            raise GatewayError(404, f"model not found: {name!r}") from None

    def model_state(self, model_id: str) -> str:
        mp = self._managed.get(model_id)
        if mp is None:
            return "remote"
        return "running" if mp.running else "idle"

    def list_models(self) -> dict:
        data = []
        for m in self.cfg.models:
            data.append(
                {
                    "id": m.id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "omgw",
                    "type": m.type,
                    "state": self.model_state(m.id),
                }
            )
        for name, targets in self.cfg.aliases.items():
            data.append(
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "omgw",
                    "type": "alias",
                    "alias_of": list(targets),
                }
            )
        return {"object": "list", "data": data}

    # ---- stats ----------------------------------------------------------
    def bump(self, key: str, sub: str | None = None) -> None:
        with self._lock:
            if sub is None:
                self.stats[key] = self.stats.get(key, 0) + 1
            else:
                table = self.stats.setdefault(key, {})
                table[sub] = table.get(sub, 0) + 1

    def stats_snapshot(self) -> dict:
        with self._lock:
            snap = dict(self.stats)
            snap["by_model"] = dict(self.stats.get("by_model", {}))
        snap["version"] = __version__
        snap["uptime_seconds"] = round(time.time() - snap.pop("started_at"), 1)
        snap["managed"] = [
            {
                "id": mid,
                "running": mp.running,
                "port": mp.port,
                "pid": mp.pid,
                "starts": mp.starts,
                "last_error": mp.last_error,
            }
            for mid, mp in self._managed.items()
        ]
        return snap

    # ---- forwarding -----------------------------------------------------
    def open_chat(self, spec: ModelSpec, body: dict) -> tuple[ChatUpstream, http.client.HTTPResponse]:
        payload = dict(body)
        payload["model"] = spec.upstream_model
        if spec.type == "managed":
            base_url = self._managed[spec.id].ensure_running()
        else:
            base_url = spec.base_url
        upstream = ChatUpstream(base_url or "", api_key=spec.api_key, timeout=self.cfg.upstream_timeout)
        try:
            resp = upstream.open(payload)
        except (OSError, http.client.HTTPException) as exc:
            upstream.close()
            raise GatewayError(502, f"upstream {base_url} unreachable: {exc}") from None
        if resp.status >= 400:
            raw = resp.read()
            upstream.close()
            payload_err = None
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload_err = parsed
            except ValueError:
                pass
            if payload_err is None:
                payload_err = {
                    "error": {
                        "message": raw.decode("utf-8", "replace")[:2000] or f"upstream HTTP {resp.status}",
                        "type": "upstream_error",
                        "code": resp.status,
                    }
                }
            raise GatewayError(resp.status, f"upstream returned HTTP {resp.status}", payload=payload_err)
        return upstream, resp

    # ---- managed lifecycle ---------------------------------------------
    def reap_idle(self, now: float | None = None) -> list[str]:
        now = self._clock() if now is None else now
        stopped = []
        for mid, mp in self._managed.items():
            if mp.running and now - mp.last_used > mp.spec.idle_seconds:
                mp.stop()
                stopped.append(mid)
        return stopped

    def start_reaper(self, interval: float = 5.0) -> threading.Thread:
        def loop() -> None:
            while True:
                time.sleep(interval)
                try:
                    self.reap_idle()
                except Exception:  # pragma: no cover - keep the reaper alive
                    pass

        t = threading.Thread(target=loop, name="omgw-reaper", daemon=True)
        t.start()
        return t

    def shutdown(self) -> None:
        for mp in self._managed.values():
            mp.stop()
