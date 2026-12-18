"""Configuration loading and validation for omgw.

A gateway config is a small TOML (or JSON) file:

    [gateway]
    host = "127.0.0.1"
    port = 8787

    [[model]]
    id = "qwen2.5-1.5b"
    type = "managed"            # spawn llama-server on demand
    gguf = "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"

    [[model]]
    id = "ollama/qwen3:8b"
    type = "ollama"             # OpenAI-compatible /v1 on a local Ollama
    base_url = "http://127.0.0.1:11434"
    upstream = "qwen3:8b"

    [aliases]
    auto = ["qwen2.5-1.5b", "ollama/qwen3:8b"]
"""

from __future__ import annotations

import ipaddress
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    tomllib = None  # type: ignore[assignment]

MODEL_TYPES = ("openai", "ollama", "managed")


class ConfigError(Exception):
    """Raised when a gateway config is missing or invalid."""


def is_loopback_url(url: str) -> bool:
    """True when the URL points at localhost / a loopback address."""
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass
class ModelSpec:
    id: str
    type: str
    upstream: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    gguf: str | None = None
    llama_server: str = "llama-server"
    host: str = "127.0.0.1"
    port: int | None = None
    ctx_size: int | None = None
    n_gpu_layers: int | None = None
    threads: int | None = None
    extra_args: list[str] = field(default_factory=list)
    start_timeout: float = 180.0
    idle_seconds: float = 600.0

    @property
    def upstream_model(self) -> str:
        return self.upstream or self.id


@dataclass
class GatewayConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    api_key: str | None = None
    offline: bool = True
    allow_remote_backends: bool = False
    upstream_timeout: float = 600.0
    quiet: bool = False
    models: list[ModelSpec] = field(default_factory=list)
    aliases: dict[str, list[str]] = field(default_factory=dict)

    def by_id(self) -> dict[str, ModelSpec]:
        return {m.id: m for m in self.models}

    def resolve(self, name: str) -> list[ModelSpec]:
        """Return the ordered candidates for a requested model/alias name."""
        table = self.by_id()
        if name in table:
            return [table[name]]
        if name in self.aliases:
            return [table[i] for i in self.aliases[name]]
        raise KeyError(name)


def _int(value: Any, where: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if not lo <= value <= hi:
        raise ConfigError(f"{where}: {value} is outside [{lo}, {hi}]")
    return value


def parse_config(raw: dict, *, base_dir: Path | None = None) -> GatewayConfig:
    """Validate a raw dict (already parsed from TOML/JSON) and build a config."""
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a table/object")

    g = raw.get("gateway", {}) or {}
    if not isinstance(g, dict):
        raise ConfigError("[gateway] must be a table")

    cfg = GatewayConfig()
    cfg.host = str(g.get("host", cfg.host))
    cfg.port = _int(g.get("port", cfg.port), "gateway.port", 0, 65535)
    cfg.api_key = (g.get("api_key") or None) and str(g.get("api_key"))
    cfg.offline = bool(g.get("offline", True))
    cfg.allow_remote_backends = bool(g.get("allow_remote_backends", False))
    cfg.upstream_timeout = float(g.get("upstream_timeout", 600.0))
    cfg.quiet = bool(g.get("quiet", False))

    models_raw = raw.get("model", raw.get("models", [])) or []
    if not isinstance(models_raw, list):
        raise ConfigError("[[model]] must be an array of tables")

    seen: set[str] = set()
    for i, m in enumerate(models_raw):
        if not isinstance(m, dict):
            raise ConfigError(f"model[{i}] must be a table")
        mid = m.get("id")
        if not isinstance(mid, str) or not mid.strip():
            raise ConfigError(f"model[{i}]: 'id' is required")
        if mid in seen:
            raise ConfigError(f"duplicate model id: {mid!r}")
        seen.add(mid)

        mtype = m.get("type")
        if mtype not in MODEL_TYPES:
            raise ConfigError(f"model {mid!r}: 'type' must be one of {MODEL_TYPES}, got {mtype!r}")

        spec = ModelSpec(id=mid, type=mtype)

        if mtype in ("openai", "ollama"):
            base = m.get("base_url")
            if not isinstance(base, str) or not base.startswith(("http://", "https://")):
                raise ConfigError(
                    f"model {mid!r} ({mtype}) requires base_url like http://127.0.0.1:8080"
                )
            if cfg.offline and not cfg.allow_remote_backends and not is_loopback_url(base):
                raise ConfigError(
                    f"model {mid!r}: offline mode only allows loopback backends, got {base!r} "
                    "(set gateway.allow_remote_backends = true to override)"
                )
            spec.base_url = base.rstrip("/")
            spec.upstream = m.get("upstream") or None
            spec.api_key = m.get("api_key") or None
        else:  # managed
            gguf = m.get("gguf")
            if not isinstance(gguf, str) or not gguf:
                raise ConfigError(f"model {mid!r} (managed) requires 'gguf'")
            p = Path(os.path.expanduser(gguf))
            if not p.is_absolute() and base_dir is not None:
                p = base_dir / p
            if not p.is_file():
                raise ConfigError(f"model {mid!r}: gguf file not found: {p}")
            spec.gguf = str(p)
            spec.llama_server = str(m.get("llama_server", "llama-server"))
            spec.host = str(m.get("host", "127.0.0.1"))
            if m.get("port") is not None:
                spec.port = _int(m["port"], f"model {mid!r}.port", 1, 65535)
            if m.get("ctx_size") is not None:
                spec.ctx_size = _int(m["ctx_size"], f"model {mid!r}.ctx_size", 128, 10_000_000)
            if m.get("n_gpu_layers") is not None:
                spec.n_gpu_layers = _int(m["n_gpu_layers"], f"model {mid!r}.n_gpu_layers", 0, 9999)
            if m.get("threads") is not None:
                spec.threads = _int(m["threads"], f"model {mid!r}.threads", 1, 256)
            spec.extra_args = [str(x) for x in (m.get("extra_args") or [])]
            spec.start_timeout = float(m.get("start_timeout", 180.0))
            spec.idle_seconds = float(m.get("idle_seconds", 600.0))

        cfg.models.append(spec)

    aliases_raw = raw.get("aliases", {}) or {}
    if not isinstance(aliases_raw, dict):
        raise ConfigError("[aliases] must be a table")
    for name, targets in aliases_raw.items():
        if isinstance(targets, str):
            targets = [targets]
        if not isinstance(targets, list) or not targets:
            raise ConfigError(f"alias {name!r} must map to a non-empty list of model ids")
        if name in seen:
            raise ConfigError(f"alias {name!r} collides with a model id")
        resolved: list[str] = []
        for t in targets:
            if t not in seen:
                raise ConfigError(f"alias {name!r} references unknown model {t!r}")
            resolved.append(str(t))
        cfg.aliases[str(name)] = resolved

    return cfg


def _read_raw(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if tomllib is None:
        raise ConfigError("Python 3.11+ is required for TOML configs; use a .json config instead")
    return tomllib.loads(text)


def load_config(path: str | os.PathLike[str]) -> GatewayConfig:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    try:
        raw = _read_raw(p)
    except (ValueError, OSError) as exc:  # tomllib.TOMLDecodeError is a ValueError
        raise ConfigError(f"cannot parse {p}: {exc}") from exc
    return parse_config(raw, base_dir=p.parent)
