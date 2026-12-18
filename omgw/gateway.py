"""Routing, upstream forwarding, endpoint pools / retries / circuit breaker, managed processes."""

from __future__ import annotations

import http.client
import json
import socket
import subprocess
import threading
import time
from urllib.parse import urlsplit

from . import __version__
from .config import GatewayConfig, ModelSpec, load_config
from .metrics import Metrics


class GatewayError(Exception):
    """An error that maps onto an HTTP response for the client."""

    def __init__(self, status: int, message: str, payload: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.payload = payload or {
            "error": {"message": message, "type": "gateway_error", "code": status}
        }


def _escape_label(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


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


class Endpoint:
    """One upstream replica with a simple circuit breaker state."""

    __slots__ = ("url", "failures", "opened_at", "successes")

    def __init__(self, url: str):
        self.url = url
        self.failures = 0
        self.opened_at: float | None = None
        self.successes = 0

    def is_available(self, now: float, cooldown: float) -> bool:
        if self.opened_at is None:
            return True
        return (now - self.opened_at) >= cooldown


class EndpointPool:
    """Round-robin pool of upstream replicas with per-endpoint circuit breakers."""

    def __init__(self, urls: list[str], threshold: int, cooldown: float):
        self._eps = [Endpoint(u) for u in urls]
        self._rr = 0
        self._lock = threading.Lock()
        self.threshold = threshold
        self.cooldown = cooldown

    def order(self, now: float) -> list[Endpoint]:
        """Round-robin order, preferring healthy endpoints.

        Tripped endpoints (open circuit, cooldown not yet elapsed) are skipped
        while at least one healthy endpoint exists; if every endpoint is tripped
        we fail open and try them all anyway (better a probe than a hard 503).
        """
        with self._lock:
            n = len(self._eps)
            start = self._rr % n
            self._rr = (self._rr + 1) % n
            rotated = self._eps[start:] + self._eps[:start]
        healthy = [e for e in rotated if e.is_available(now, self.cooldown)]
        return healthy if healthy else rotated

    def record(self, ep: Endpoint, ok: bool, now: float) -> None:
        if ok:
            ep.failures = 0
            ep.opened_at = None
            ep.successes += 1
        else:
            ep.failures += 1
            if ep.failures >= self.threshold:
                ep.opened_at = now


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

    def open(self, payload: dict, path: str = "/v1/chat/completions") -> http.client.HTTPResponse:
        cls = http.client.HTTPSConnection if self._scheme == "https" else http.client.HTTPConnection
        conn = cls(self._host, self._port, timeout=self._timeout)
        self._conn = conn
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        if self._api_key:
            headers["Authorization"] = "Bearer " + self._api_key
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request("POST", self._base + path, body, headers)
        return conn.getresponse()

    def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.close()
            except Exception:  # pragma: no cover - best effort cleanup
                pass


class Gateway:
    """The routing core: model registry, stats, pools, forwarding, reload, reaper."""

    def __init__(self, cfg: GatewayConfig, *, clock=time.monotonic):
        self.cfg = cfg
        self._clock = clock
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._models: dict[str, ModelSpec] = cfg.by_id()
        self._managed: dict[str, ManagedProcess] = {
            m.id: ManagedProcess(m) for m in cfg.models if m.type == "managed"
        }
        self.metrics = Metrics()
        self.metrics.inc("omgw_build_info", {"version": __version__}, 1)
        self._pools: dict[str, EndpointPool] = {}
        self._rebuild_pools()
        self.stats: dict = {
            "requests": 0,
            "errors": 0,
            "aborted": 0,
            "retries": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "inflight": 0,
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

    # ---- in-flight accounting (backpressure) ------------------------------
    def enter(self) -> bool:
        """Reserve an in-flight slot; False when max_inflight is reached."""
        with self._lock:
            limit = self.cfg.max_inflight
            if limit and self.stats.get("inflight", 0) >= limit:
                return False
            self.stats["inflight"] = self.stats.get("inflight", 0) + 1
            self.metrics.set("omgw_inflight_requests", self.stats["inflight"])
            return True

    def leave(self) -> None:
        with self._lock:
            self.stats["inflight"] = max(0, self.stats.get("inflight", 0) - 1)
            self.metrics.set("omgw_inflight_requests", self.stats["inflight"])

    # ---- stats ----------------------------------------------------------
    def add_usage(self, model: str, usage: dict) -> None:
        """Account token usage reported by an upstream response."""
        try:
            prompt = int(usage.get("prompt_tokens") or 0)
            completion = int(usage.get("completion_tokens") or 0)
        except (TypeError, ValueError):
            return
        if prompt <= 0 and completion <= 0:
            return
        with self._lock:
            self.stats["prompt_tokens"] = self.stats.get("prompt_tokens", 0) + prompt
            self.stats["completion_tokens"] = self.stats.get("completion_tokens", 0) + completion
        if prompt:
            self.metrics.inc("omgw_tokens_total", {"model": model, "kind": "prompt"}, prompt)
        if completion:
            self.metrics.inc("omgw_tokens_total", {"model": model, "kind": "completion"}, completion)

    def render_metrics(self) -> str:
        """Prometheus text: registry contents + live gauges computed on scrape."""
        self.metrics.set("omgw_uptime_seconds", round(time.time() - self.stats["started_at"], 3))
        self.metrics.set("omgw_inflight_requests", self.stats.get("inflight", 0))
        now = self._clock()
        out = [self.metrics.render()]
        rows = [
            "# TYPE omgw_endpoint_circuit_open gauge",
        ]
        for mid in sorted(self._pools):
            pool = self._pools[mid]
            for ep in pool._eps:
                state = 0 if ep.is_available(now, pool.cooldown) else 1
                rows.append(
                    "omgw_endpoint_circuit_open{model=\"%s\",url=\"%s\"} %d"
                    % (_escape_label(mid), _escape_label(ep.url), state)
                )
        out.append("\n".join(rows) + "\n")
        return "".join(out)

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
        now = self._clock()
        snap["endpoints"] = [
            {
                "model": mid,
                "url": ep.url,
                "failures": ep.failures,
                "successes": ep.successes,
                "open": not ep.is_available(now, pool.cooldown),
            }
            for mid, pool in self._pools.items()
            for ep in pool._eps
        ]
        return snap

    # ---- access log -----------------------------------------------------
    def write_access(self, record: dict) -> None:
        path = self.cfg.access_log
        if not path:
            return
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._log_lock:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)

    # ---- pools / reload -------------------------------------------------
    def _rebuild_pools(self) -> None:
        old = getattr(self, "_pools", {})
        pools: dict[str, EndpointPool] = {}
        for m in self.cfg.models:
            if m.type == "managed":
                continue
            pool = EndpointPool(m.base_urls, self.cfg.circuit_failures, self.cfg.circuit_cooldown)
            prev = old.get(m.id)
            if prev is not None:
                by_url = {e.url: e for e in prev._eps}
                for ep in pool._eps:
                    p = by_url.get(ep.url)
                    if p is not None:
                        ep.failures = p.failures
                        ep.opened_at = p.opened_at
                        ep.successes = p.successes
            pools[m.id] = pool
        self._pools = pools

    def reload(self, cfg: GatewayConfig) -> dict:
        """Hot-swap the configuration: models, aliases, pools, managed processes."""
        with self._lock:
            self.cfg = cfg
            self._models = cfg.by_id()

            # stop managed processes whose model disappeared or changed gguf
            for mid in list(self._managed):
                mp = self._managed[mid]
                m = self._models.get(mid)
                if m is None or m.type != "managed":
                    self._managed.pop(mid).stop()
                elif m.gguf != mp.spec.gguf:
                    mp.stop()
                    mp.spec = m
                else:
                    mp.spec = m
            for m in cfg.models:
                if m.type == "managed" and m.id not in self._managed:
                    self._managed[m.id] = ManagedProcess(m)

            self._rebuild_pools()
            return {"models": len(self._models), "aliases": len(cfg.aliases)}

    def reload_from_file(self, path: str) -> dict:
        return self.reload(load_config(path))

    # ---- forwarding -----------------------------------------------------
    def open_request(
        self, spec: ModelSpec, body: dict, upstream_path: str = "/v1/chat/completions"
    ) -> tuple[ChatUpstream, http.client.HTTPResponse]:
        payload = dict(body)
        payload["model"] = spec.upstream_model

        pool: EndpointPool | None = None
        if spec.type == "managed":
            url = self._managed[spec.id].ensure_running()
            candidates: list[tuple[Endpoint, int]] = [(Endpoint(url), 1)]
        else:
            pool = self._pools.get(spec.id)
            if pool is None:
                raise GatewayError(500, f"no endpoint pool for model {spec.id!r}")
            candidates = [(ep, 1 + self.cfg.retry_attempts) for ep in pool.order(self._clock())]

        last_err: GatewayError | None = None
        for ep, attempts in candidates:
            for attempt in range(attempts):
                if attempt:
                    self.bump("retries")
                    self.metrics.inc("omgw_retries_total", {"model": spec.id})
                    if self.cfg.retry_backoff:
                        time.sleep(self.cfg.retry_backoff * attempt)

                upstream = ChatUpstream(ep.url, api_key=spec.api_key, timeout=self.cfg.upstream_timeout)
                try:
                    resp = upstream.open(payload, upstream_path)
                except (OSError, http.client.HTTPException) as exc:
                    upstream.close()
                    last_err = GatewayError(502, f"upstream {ep.url} unreachable: {exc}")
                    if pool is not None:
                        pool.record(ep, False, self._clock())
                    break  # connection-level failure: move on to the next endpoint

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
                                "message": raw.decode("utf-8", "replace")[:2000]
                                or f"upstream HTTP {resp.status}",
                                "type": "upstream_error",
                                "code": resp.status,
                            }
                        }
                    err = GatewayError(resp.status, f"upstream returned HTTP {resp.status}", payload=payload_err)
                    if resp.status in (408, 429) or resp.status >= 500:
                        last_err = err
                        if pool is not None:
                            pool.record(ep, False, self._clock())
                        continue  # transient: retry the same endpoint, then the next one
                    raise err  # client error: surface immediately, no retry, no breaker penalty

                if pool is not None:
                    pool.record(ep, True, self._clock())
                return upstream, resp

        raise last_err or GatewayError(502, "no backend available")

    def open_chat(self, spec: ModelSpec, body: dict) -> tuple[ChatUpstream, http.client.HTTPResponse]:
        """Backwards-compatible alias for chat completions."""
        return self.open_request(spec, body, "/v1/chat/completions")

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
