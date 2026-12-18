"""Command line entry point: `omgw serve | scan | doctor`."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config
from .gguf import GgufError, summarize
from .server import serve


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n}B"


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
    import http.client
    from urllib.parse import urlsplit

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
    print(f"gateway: http://{cfg.host}:{cfg.port}  offline={cfg.offline}  auth={'on' if cfg.api_key else 'off'}")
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
                f"  [{'ok' if good else '!!'}] {m.id:<24} managed  gguf={m.gguf}  llama_server={exe or 'NOT FOUND'}"
            )
        else:
            status = _probe_status(m.base_url or "")
            good = status is not None and status.startswith("2")
            ok = ok and good
            print(f"  [{'ok' if good else '!!'}] {m.id:<24} {m.type:<8} {m.base_url}  -> {status or 'unreachable'}")

    print("all checks passed" if ok else "some checks failed")
    return 0 if ok else 1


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
