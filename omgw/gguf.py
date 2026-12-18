"""Minimal, dependency-free GGUF metadata reader.

Only the header and the metadata key/value section are decoded. Tensor data is
never read, so scanning a 5 GB model costs a few kilobytes of I/O.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# GGUF metadata value types (see the gguf spec in ggml-org/ggml).
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STRING, _ARRAY, _U64, _I64, _F64 = range(13)

_SCALAR_FMT: dict[int, str] = {
    _U8: "<B",
    _I8: "<b",
    _U16: "<H",
    _I16: "<h",
    _U32: "<I",
    _I32: "<i",
    _F32: "<f",
    _BOOL: "<?",
    _U64: "<Q",
    _I64: "<q",
    _F64: "<d",
}

# Best-effort labels for general.file_type (llama.cpp's llama_ftype enum).
_FTYPE_LABELS: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
}


class GgufError(Exception):
    """Raised when a file is not a readable GGUF file."""


def _read_exact(f: BinaryIO, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise GgufError(f"unexpected end of file (wanted {n} bytes, got {len(b)})")
    return b


def _read_string(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    if n > 1 << 30:
        raise GgufError(f"string length {n} is implausible; not a GGUF file?")
    return _read_exact(f, n).decode("utf-8", "replace")


def _read_scalar(f: BinaryIO, vtype: int) -> Any:
    fmt = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]


def _skip_value(f: BinaryIO, vtype: int) -> None:
    if vtype in _SCALAR_FMT:
        f.seek(struct.calcsize(_SCALAR_FMT[vtype]), 1)
    elif vtype == _STRING:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        f.seek(n, 1)
    elif vtype == _ARRAY:
        elem, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem in _SCALAR_FMT:
            f.seek(struct.calcsize(_SCALAR_FMT[elem]) * count, 1)
        else:
            for _ in range(count):
                _skip_value(f, elem)
    else:
        raise GgufError(f"unknown metadata value type {vtype}")


def read_header(source: str | Path | BinaryIO) -> dict:
    """Parse the GGUF header + metadata. Returns {'version', 'tensor_count', 'kv_count', 'metadata'}."""
    close = False
    if isinstance(source, (str, Path)):
        f: BinaryIO = open(source, "rb")
        close = True
    else:
        f = source
    try:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise GgufError("not a GGUF file (bad magic)")
        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version not in SUPPORTED_VERSIONS:
            raise GgufError(f"unsupported GGUF version {version}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(f, 16))
        if kv_count > 1_000_000:
            raise GgufError(f"implausible metadata count {kv_count}")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            if vtype == _ARRAY:
                _skip_value(f, vtype)  # token lists etc. can be huge: skip, don't store
                continue
            if vtype not in _SCALAR_FMT and vtype != _STRING:
                raise GgufError(f"unknown metadata value type {vtype} for key {key!r}")
            metadata[key] = _read_string(f) if vtype == _STRING else _read_scalar(f, vtype)

        return {
            "version": version,
            "tensor_count": tensor_count,
            "kv_count": kv_count,
            "metadata": metadata,
        }
    finally:
        if close:
            f.close()


def summarize(source: str | Path) -> dict:
    """Return a compact description of a GGUF file (for `omgw scan`)."""
    path = Path(source)
    info = read_header(path)
    meta = info["metadata"]
    arch = meta.get("general.architecture")
    ftype = meta.get("general.file_type")
    quant = None
    if isinstance(ftype, int):
        quant = _FTYPE_LABELS.get(ftype, f"ftype({ftype})")
    return {
        "file": path.name,
        "path": str(path),
        "name": meta.get("general.name") or path.stem,
        "architecture": arch,
        "context_length": meta.get(f"{arch}.context_length") if arch else None,
        "embedding_length": meta.get(f"{arch}.embedding_length") if arch else None,
        "block_count": meta.get(f"{arch}.block_count") if arch else None,
        "quantization": quant,
        "tensor_count": info["tensor_count"],
        "gguf_version": info["version"],
        "size_bytes": path.stat().st_size,
    }
