from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from omgw.config import ConfigError, is_loopback_url, load_config, parse_config
from support import write_gguf


def _base(models=None, aliases=None, **gateway):
    gw = {"host": "127.0.0.1", "port": 8787}
    gw.update(gateway)
    raw = {"gateway": gw, "model": models or []}
    if aliases:
        raw["aliases"] = aliases
    return raw


class ConfigTest(unittest.TestCase):
    def test_remote_model_ok(self):
        cfg = parse_config(_base([{"id": "m1", "type": "ollama", "base_url": "http://127.0.0.1:11434", "upstream": "qwen3:8b"}]))
        self.assertEqual(cfg.models[0].upstream_model, "qwen3:8b")
        self.assertEqual(cfg.models[0].type, "ollama")

    def test_invalid_type_rejected(self):
        with self.assertRaises(ConfigError):
            parse_config(_base([{"id": "m1", "type": "bogus"}]))

    def test_duplicate_id_rejected(self):
        m = {"id": "dup", "type": "openai", "base_url": "http://127.0.0.1:8080"}
        with self.assertRaises(ConfigError):
            parse_config(_base([m, dict(m)]))

    def test_offline_mode_blocks_remote_backend(self):
        with self.assertRaises(ConfigError) as ctx:
            parse_config(_base([{"id": "m1", "type": "openai", "base_url": "http://192.168.1.20:8080"}]))
        self.assertIn("loopback", str(ctx.exception))

    def test_allow_remote_backends_overrides_offline(self):
        cfg = parse_config(
            _base(
                [{"id": "m1", "type": "openai", "base_url": "http://192.168.1.20:8080"}],
                allow_remote_backends=True,
            )
        )
        self.assertEqual(cfg.models[0].base_url, "http://192.168.1.20:8080")

    def test_alias_must_reference_known_model(self):
        with self.assertRaises(ConfigError):
            parse_config(
                _base([{"id": "m1", "type": "openai", "base_url": "http://127.0.0.1:1"}], {"auto": ["m1", "nope"]})
            )

    def test_alias_resolution_order(self):
        cfg = parse_config(
            _base(
                [
                    {"id": "a", "type": "openai", "base_url": "http://127.0.0.1:1"},
                    {"id": "b", "type": "openai", "base_url": "http://127.0.0.1:2"},
                ],
                {"auto": ["a", "b"]},
            )
        )
        self.assertEqual([m.id for m in cfg.resolve("auto")], ["a", "b"])
        self.assertEqual([m.id for m in cfg.resolve("b")], ["b"])

    def test_managed_requires_existing_gguf(self):
        with self.assertRaises(ConfigError):
            parse_config(_base([{"id": "m1", "type": "managed", "gguf": "/nonexistent/x.gguf"}]))

    def test_managed_relative_gguf_uses_base_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_gguf(d / "m.gguf", {"general.name": "m"})
            raw = _base([{"id": "m1", "type": "managed", "gguf": "m.gguf", "ctx_size": 2048, "n_gpu_layers": 99}])
            cfg = parse_config(raw, base_dir=d)
            self.assertEqual(Path(cfg.models[0].gguf), d / "m.gguf")
            self.assertEqual(cfg.models[0].ctx_size, 2048)
            self.assertEqual(cfg.models[0].n_gpu_layers, 99)

    def test_load_config_toml_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_gguf(d / "tiny.gguf", {"general.name": "tiny"})
            p = d / "gateway.toml"
            p.write_text(
                '[gateway]\nport = 9999\napi_key = "s3cret"\n\n'
                '[[model]]\nid = "tiny"\ntype = "managed"\ngguf = "tiny.gguf"\n\n'
                '[aliases]\nauto = ["tiny"]\n',
                encoding="utf-8",
            )
            cfg = load_config(p)
            self.assertEqual(cfg.port, 9999)
            self.assertEqual(cfg.api_key, "s3cret")
            self.assertEqual(cfg.aliases["auto"], ["tiny"])
            self.assertEqual(Path(cfg.models[0].gguf).name, "tiny.gguf")

    def test_missing_config_file(self):
        with self.assertRaises(ConfigError):
            load_config("/definitely/not/here.toml")

    def test_loopback_helper(self):
        self.assertTrue(is_loopback_url("http://127.0.0.1:8080"))
        self.assertTrue(is_loopback_url("http://localhost:11434"))
        self.assertTrue(is_loopback_url("http://[::1]:8080"))
        self.assertFalse(is_loopback_url("http://192.168.1.2:8080"))


if __name__ == "__main__":
    unittest.main()
