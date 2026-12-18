from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from omgw.gguf import GgufError, read_header, summarize
from support import build_gguf_bytes, write_gguf


class GgufTest(unittest.TestCase):
    def test_reads_scalar_and_string_metadata(self):
        meta = {
            "general.architecture": "llama",
            "general.name": "tiny-model",
            "general.file_type": 15,
            "llama.context_length": 4096,
            "llama.embedding_length": 2048,
            "llama.block_count": 24,
            "llama.rope.freq_base": 10000.0,
            "tokenizer.ggml.add_bos_token": True,
        }
        info = read_header(io.BytesIO(build_gguf_bytes(meta)))
        self.assertEqual(info["version"], 3)
        self.assertEqual(info["tensor_count"], 0)
        self.assertEqual(info["metadata"]["general.name"], "tiny-model")
        self.assertEqual(info["metadata"]["llama.context_length"], 4096)
        self.assertAlmostEqual(info["metadata"]["llama.rope.freq_base"], 10000.0)
        self.assertIs(info["metadata"]["tokenizer.ggml.add_bos_token"], True)

    def test_arrays_are_skipped_not_stored(self):
        meta = {"general.architecture": "llama", "tokenizer.ggml.tokens": ["a", "b", "c"], "general.name": "x"}
        info = read_header(io.BytesIO(build_gguf_bytes(meta)))
        self.assertNotIn("tokenizer.ggml.tokens", info["metadata"])
        self.assertEqual(info["metadata"]["general.name"], "x")

    def test_bad_magic_raises(self):
        with self.assertRaises(GgufError):
            read_header(io.BytesIO(b"NOPE" + b"\x00" * 32))

    def test_truncated_file_raises(self):
        data = build_gguf_bytes({"general.name": "x" * 50})
        with self.assertRaises(GgufError):
            read_header(io.BytesIO(data[: len(data) // 2]))

    def test_unsupported_version_raises(self):
        with self.assertRaises(GgufError):
            read_header(io.BytesIO(b"GGUF" + (1).to_bytes(4, "little")))

    def test_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gguf(
                Path(tmp) / "tiny-q4km.gguf",
                {
                    "general.architecture": "qwen2",
                    "general.name": "Tiny Qwen",
                    "general.file_type": 15,
                    "qwen2.context_length": 32768,
                },
            )
            s = summarize(p)
            self.assertEqual(s["file"], "tiny-q4km.gguf")
            self.assertEqual(s["architecture"], "qwen2")
            self.assertEqual(s["context_length"], 32768)
            self.assertEqual(s["quantization"], "Q4_K_M")
            self.assertEqual(s["size_bytes"], p.stat().st_size)


if __name__ == "__main__":
    unittest.main()
