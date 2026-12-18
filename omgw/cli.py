"""Command line entry point: `omgw serve | scan | doctor | chat | bench`."""

from __future__ import annotations

import argparse
import http.client
import json
import math
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from . import __version__
from .config import ConfigError, GatewayConfig, load_config
from .gguf import GgufError, summarize
from .server import serve


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n}B"


def _local_url(cfg: GatewayConfig) -> str:
    host = cfg.host
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{cfg.port}"


def _split_url(url: str) -> tuple[str, int, str, type]:
    u = urlsplit(url)
    if not u.hostname:
        raise ValueError(f"invalid url: {url!r}")
    secure = u.scheme == "https"
    port = u.port or (443 if secure else 80)
    cls = http.client.HTTPSConnection if secure else http.client.HTTPConnection
    return u.hostname, port, (u.path or "").rstrip("/"), cls


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.host:
        cfg.host = args.host
    if args.port is not None:
        cfg.port = args.port
    serve(cfg)
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    root = Path(args.path)
    if not root.exists():
        print(f"error: {root} does not exist", file=sys.stderr)
        return 2
    files = sorted(root.rglob("*.gguf")) if root.is_dir() else [root]
    if not files:
        print(f"no .gguf files under {root}")
        return 0

    rows = []
    problems = []
    for f in files:
        try:
            rows.append(summarize(f))
        except (GgufError, OSError) as exc:
            problems.append((str(f), str(exc)))

    if args.json:
        print(json.dumps({"models": rows, "problems": problems}, ensure_ascii=False, indent=2))
        return 0

    if rows:
        hdr = f"{'FILE':<42} {'SIZE':>8} {'ARCH':<10} {'CTX':>7} {'QUANT':<9} NAME"
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            print(
                f"{r['file'][:41]:<42} {_human(r['size_bytes']):>8} "
                f"{str(r['architecture'])[:9]:<10} {str(r['context_length'] or '-'):>7} "
                f"{str(r['quantization'] or '-'):<9} {r['name']}"
            )
    for path, err in problems:
        print(f"skipped {path}: {err}", file=sys.stderr)
    return 0


def _probe_status(base_url: str, timeout: float = 1.5) -> str | None:
    u = urlsplit(base_url)
    if not u.hostname:
        return None
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    try:
        conn = conn_cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=timeout)
        conn.request("GET", (u.path or "").rstrip("/") + "/v1/models")
        resp = conn.getresponse()
        resp.read()
        status = resp.status
        conn.close()
        return str(status)
    except Exception:
        return None


def cmd_doctor(args: argparse.Namespace) -> int:
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    print(f"config: {args.config}")
    print(
        f"gateway: {_local_url(cfg)}  offline={cfg.offline}  auth={'on' if cfg.api_key else 'off'}"
        f"  retry={cfg.retry_attempts}  breaker={cfg.circuit_failures}/{cfg.circuit_cooldown:g}s"
        f"  max_inflight={cfg.max_inflight or 'unlimited'}"
    )
    ok = True
    for m in cfg.models:
        if m.type == "managed":
            exe = shutil.which(m.llama_server)
            if exe is None and Path(m.llama_server).is_file():
                exe = m.llama_server
            gguf_ok = Path(m.gguf or "").is_file()
            good = exe is not None and gguf_ok
            ok = ok and good
            print(
                f"  [{'ok' if good else '!!'}] {m.id:<24} managed  gguf={m.gguf}  "
                f"llama_server={exe or 'NOT FOUND'}"
            )
        else:
            urls = m.base_urls or ([m.base_url] if m.base_url else [])
            statuses = [_probe_status(u) for u in urls]
            good = any(s is not None and s.startswith("2") for s in statuses)
            ok = ok and good
            for i, (u, status) in enumerate(zip(urls, statuses)):
                up = status is not None and status.startswith("2")
                tag = m.id if i == 0 else ""
                print(
                    f"  [{'ok' if up else '!!'}] {tag:<24} {m.type:<8} {u}  -> {status or 'unreachable'}"
                )

    print("all checks passed" if ok else "some checks failed")
    return 0 if ok else 1


# ---- chat client ---------------------------------------------------------
def cmd_chat(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else None
    url = args.url or (_local_url(cfg) if cfg else "http://127.0.0.1:8787")
    api_key = args.api_key or (cfg.api_key if cfg else None)
    model = args.model or (
        next(iter(cfg.aliases), None) if cfg and cfg.aliases else (cfg.models[0].id if cfg and cfg.models else None)
    )
    if not model:
        print("error: no model given (--model) and no default in config", file=sys.stderr)
        return 2
    prompt = " ".join(args.prompt).strip() if args.prompt else sys.stdin.read().strip()
    if not prompt:
        print("error: empty prompt", file=sys.stderr)
        return 2
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": prompt})
    body = {"model": model, "messages": messages, "stream": bool(args.stream)}
    if args.max_tokens:
        body["max_tokens"] = args.max_tokens

    host, port, base, cls = _split_url(url)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    conn = cls(host, port, timeout=args.timeout)
    try:
        conn.request("POST", base + "/v1/chat/completions", json.dumps(body).encode(), headers)
        resp = conn.getresponse()
        if resp.status != 200:
            raw = resp.read()
            print(f"error: HTTP {resp.status}: {raw.decode('utf-8', 'replace')}", file=sys.stderr)
            return 1
        if args.stream:
            while True:
                line = resp.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text.startswith("data:"):
                    continue
                data = text[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        sys.stdout.write(piece)
                        sys.stdout.flush()
            sys.stdout.write("\n")
            return 0
        obj = json.loads(resp.read())
        choices = obj.get("choices") or []
        content = ""
        if choices:
            content = (choices[0].get("message") or {}).get("content") or choices[0].get("text") or ""
        print(content)
        if args.usage and obj.get("usage"):
            print(f"[usage] {json.dumps(obj['usage'])}", file=sys.stderr)
        return 0
    finally:
        conn.close()


# ---- benchmark -----------------------------------------------------------
def _pct(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    k = max(0, min(len(sorted_values) - 1, math.ceil(q / 100.0 * len(sorted_values)) - 1))
    return sorted_values[k]


def cmd_bench(args: argparse.Namespace) -> int:
    cfg = load_config(args.config) if args.config else None
    url = args.url or (_local_url(cfg) if cfg else "http://127.0.0.1:8787")
    api_key = args.api_key or (cfg.api_key if cfg else None)
    model = args.model or (
        next(iter(cfg.aliases), None) if cfg and cfg.aliases else (cfg.models[0].id if cfg and cfg.models else None)
    )
    if not model:
        print("error: pass --model or -c gateway.toml with at least one model", file=sys.stderr)
        return 2

    host, port, base, cls = _split_url(url)
    path = base + "/v1/chat/completions"
    total = max(1, args.requests)
    conc = max(1, min(args.concurrency, total))

    lock = threading.Lock()
    state = {"next": 0, "ok": 0, "failed": 0, "prompt": 0, "completion": 0}
    latencies: list[float] = []
    errors: list[str] = []

    def one_request(conn, idx: int) -> tuple[object, float, bool, int, int]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": f"{args.prompt} (#{idx})"}],
        }
        if args.stream:
            payload["stream"] = True
        if args.max_tokens:
            payload["max_tokens"] = args.max_tokens
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = "Bearer " + api_key
        data = json.dumps(payload).encode()
        t0 = time.perf_counter()
        conn.request("POST", path, data, headers)
        resp = conn.getresponse()
        raw = resp.read()
        dur = time.perf_counter() - t0
        ok = resp.status == 200
        pt = ct = 0
        if ok and args.stream:
            ok = b"[DONE]" in raw
        elif ok:
            try:
                obj = json.loads(raw)
                usage = obj.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
            except ValueError:
                ok = False
        if resp.will_close:
            conn.close()
            conn = None
        return conn, dur, ok, pt, ct, resp.status

    def worker() -> None:
        conn = None
        while True:
            with lock:
                if state["next"] >= total:
                    break
                idx = state["next"]
                state["next"] += 1
            attempts = 0
            while True:
                attempts += 1
                try:
                    if conn is None:
                        conn = cls(host, port, timeout=args.timeout)
                    conn, dur, ok, pt, ct, status = one_request(conn, idx)
                    with lock:
                        if ok:
                            state["ok"] += 1
                            latencies.append(dur)
                            state["prompt"] += pt
                            state["completion"] += ct
                        else:
                            state["failed"] += 1
                            errors.append(f"HTTP {status}")
                    break
                except Exception as exc:  # connection-level error: reconnect once
                    try:
                        if conn is not None:
                            conn.close()
                    except Exception:
                        pass
                    conn = None
                    if attempts < 2:
                        continue
                    with lock:
                        state["failed"] += 1
                        errors.append(f"{type(exc).__name__}: {exc}")
                    break
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    t_start = time.perf_counter()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t_start

    latencies.sort()
    ok = state["ok"]
    failed = state["failed"]
    lat = [v * 1000.0 for v in latencies]
    summary = {
        "model": model,
        "url": url,
        "requests": total,
        "concurrency": conc,
        "stream": bool(args.stream),
        "ok": ok,
        "failed": failed,
        "success_rate": round(ok / total * 100.0, 2) if total else 0.0,
        "wall_seconds": round(wall, 4),
        "rps": round(ok / wall, 2) if wall > 0 else 0.0,
        "latency_ms": {
            "min": round(lat[0], 2) if lat else 0.0,
            "p50": round(_pct(lat, 50), 2),
            "p90": round(_pct(lat, 90), 2),
            "p95": round(_pct(lat, 95), 2),
            "p99": round(_pct(lat, 99), 2),
            "max": round(lat[-1], 2) if lat else 0.0,
            "mean": round(sum(lat) / len(lat), 2) if lat else 0.0,
        },
        "prompt_tokens": state["prompt"],
        "completion_tokens": state["completion"],
        "tokens_per_second": round((state["prompt"] + state["completion"]) / wall, 1) if wall > 0 else 0.0,
        "sample_errors": errors[:5],
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if failed == 0 else 1

    lm = summary["latency_ms"]
    print(f"omgw bench  model={model}  url={url}")
    print(f"  requests    {total}  concurrency={conc}  stream={bool(args.stream)}")
    print(f"  ok          {ok} / {total}  ({summary['success_rate']:.1f}%)")
    print(f"  failed      {failed}")
    print(f"  wall        {summary['wall_seconds']:.3f} s")
    print(f"  throughput  {summary['rps']:.1f} req/s")
    print(
        f"  latency     p50={lm['p50']:.1f}ms  p90={lm['p90']:.1f}ms  p95={lm['p95']:.1f}ms  "
        f"p99={lm['p99']:.1f}ms  max={lm['max']:.1f}ms  mean={lm['mean']:.1f}ms"
    )
    if state["prompt"] or state["completion"]:
        print(
            f"  tokens      {state['prompt']} prompt / {state['completion']} completion  "
            f"({summary['tokens_per_second']:.1f} tok/s)"
        )
    for e in summary["sample_errors"]:
        print(f"  ! {e}", file=sys.stderr)
    return 0 if failed == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omgw", description="Offline-first, OpenAI-compatible gateway for local LLMs."
    )
    parser.add_argument("--version", action="version", version=f"omgw {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="run the gateway")
    p.add_argument("-c", "--config", default="gateway.toml")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("scan", help="list GGUF models under a directory (reads headers only)")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("doctor", help="validate config and check that backends are reachable")
    p.add_argument("-c", "--config", default="gateway.toml")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("chat", help="one-shot chat request against a running gateway")
    p.add_argument("prompt", nargs="*", help="prompt text (omit to read stdin)")
    p.add_argument("-c", "--config", help="gateway config (used for url/api_key/default model)")
    p.add_argument("--url", help="gateway base url, e.g. http://127.0.0.1:8787")
    p.add_argument("--api-key")
    p.add_argument("-m", "--model")
    p.add_argument("--system")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--usage", action="store_true", help="print token usage to stderr")
    p.add_argument("--timeout", type=float, default=600.0)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("bench", help="concurrent load test against a running gateway")
    p.add_argument("-c", "--config", help="gateway config (used for url/api_key/default model)")
    p.add_argument("--url", help="gateway base url, e.g. http://127.0.0.1:8787")
    p.add_argument("--api-key")
    p.add_argument("-m", "--model")
    p.add_argument("-n", "--requests", type=int, default=100, help="total requests (default 100)")
    p.add_argument("--concurrency", type=int, default=8, help="concurrent workers (default 8)")
    p.add_argument("--stream", action="store_true", help="use SSE streaming for every request")
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--prompt", default="Say hi in one word.", help="prompt text sent per request")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--json", action="store_true", help="print a machine-readable summary")
    p.set_defaults(func=cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
