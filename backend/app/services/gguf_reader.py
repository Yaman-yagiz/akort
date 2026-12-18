"""Reads the header of a GGUF file: architecture, sizes, quantization, parameter count.

Why it exists: when a local GGUF model enters the catalog, the capacity calculator
and the session engine must know the model's ARCHITECTURE (`hidden_size`, layer and
KV head counts, context). All of these are in the key-value section at the start
of the file; the weights are NOT READ (it stops after a header of a few MB).

Format (GGUF v2/v3, llama.cpp `gguf.md`): the "GGUF" magic word, version, tensor
count, key-value count; then the key-values and the tensor infos (name, dimensions,
type, offset). The parameter count is the sum of the products of the tensor
dimensions.

Security: the file comes from the user. Every counter and length is checked
against a ceiling; a corrupt or malicious header cannot bloat memory or cause an
endless loop. No value is executed.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from pathlib import Path
from typing import IO, Any

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = frozenset({2, 3})

# Ceilings: far above real files, low enough to stop a corrupt header.
MAX_KV_PAIRS = 100_000
MAX_TENSORS = 1_000_000
MAX_STRING_BYTES = 64 * 2**20
MAX_ARRAY_ITEMS = 50_000_000
MAX_TENSOR_DIMS = 8

# GGUF value types -> (struct format, bytes).
_SCALARS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
_STRING = 8
_ARRAY = 9

# llama.cpp `llama_ftype`: the file's dominant quantization (`general.file_type`).
FILE_TYPES: dict[int, str] = {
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
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4_MOE",
}

# Array values for which only the length is kept (vocabulary, merges): their
# contents are not needed for the catalog and can have hundreds of thousands of items.
_LENGTH_ONLY_ARRAYS = frozenset(
    {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.scores"}
)


class GgufError(ValueError):
    """The file is not GGUF, is an unsupported version or has a corrupt header."""


@dataclasses.dataclass(frozen=True)
class GgufInfo:
    version: int
    architecture: str
    name: str | None
    tensor_count: int
    param_count: int
    file_type: int | None
    quantization: str | None
    context_length: int | None
    embedding_length: int | None
    block_count: int | None
    head_count: int | None
    head_count_kv: int | None
    vocab_size: int | None
    chat_template: str | None
    license: str | None
    base_model_repo: str | None
    size_label: str | None
    split_count: int
    # Small scalar fields (for the UI and the record); large arrays only by length.
    metadata: dict[str, Any]


class _Reader:
    def __init__(self, handle: IO[bytes]) -> None:
        self.handle = handle

    def take(self, size: int) -> bytes:
        data = self.handle.read(size)
        if len(data) != size:
            raise GgufError("The GGUF header ended early (the file is truncated).")
        return data

    def unpack(self, fmt: str, size: int) -> Any:
        return struct.unpack(fmt, self.take(size))[0]

    def u32(self) -> int:
        return int(self.unpack("<I", 4))

    def u64(self) -> int:
        return int(self.unpack("<Q", 8))

    def string(self) -> str:
        length = self.u64()
        if length > MAX_STRING_BYTES:
            raise GgufError(f"Overly long string in the GGUF header ({length} bytes).")
        return self.take(length).decode("utf-8", errors="replace")

    def skip(self, size: int) -> None:
        self.handle.seek(size, 1)

    def value(self, kind: int, *, keep_array: bool) -> Any:
        if kind == _STRING:
            return self.string()
        if kind == _ARRAY:
            item_kind = self.u32()
            count = self.u64()
            if count > MAX_ARRAY_ITEMS:
                raise GgufError(f"Overly long array in the GGUF header ({count} items).")
            if item_kind == _STRING:
                items = [self.string() for _ in range(count)]
                return items if keep_array else _ArrayLength(count)
            if item_kind not in _SCALARS:
                raise GgufError(f"Unsupported GGUF array type: {item_kind}.")
            fmt, size = _SCALARS[item_kind]
            if not keep_array:
                self.skip(size * count)
                return _ArrayLength(count)
            return [struct.unpack(fmt, self.take(size))[0] for _ in range(count)]
        if kind not in _SCALARS:
            raise GgufError(f"Unsupported GGUF value type: {kind}.")
        fmt, size = _SCALARS[kind]
        return self.unpack(fmt, size)


@dataclasses.dataclass(frozen=True)
class _ArrayLength:
    count: int


# We keep small numeric arrays (such as per-layer head counts); we skip large ones.
_SMALL_ARRAY = 4096


def read_gguf(path: Path | str) -> GgufInfo:
    """Reads the header; does not touch the weights. `GgufError` on a format error."""
    with open(path, "rb") as handle:
        reader = _Reader(handle)
        if reader.take(4) != MAGIC:
            raise GgufError("The file is not GGUF (no 'GGUF' magic word).")
        version = reader.u32()
        if version not in SUPPORTED_VERSIONS:
            raise GgufError(f"GGUF version {version} is not supported (must be 2 or 3).")
        tensor_count = reader.u64()
        kv_count = reader.u64()
        if tensor_count > MAX_TENSORS or kv_count > MAX_KV_PAIRS:
            raise GgufError("The counters in the GGUF header are invalid.")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = reader.string()
            kind = reader.u32()
            keep = key not in _LENGTH_ONLY_ARRAYS
            value = reader.value(kind, keep_array=keep)
            if isinstance(value, list) and len(value) > _SMALL_ARRAY:
                value = _ArrayLength(len(value))
            metadata[key] = value

        param_count = 0
        for _ in range(tensor_count):
            reader.string()
            dims = reader.u32()
            if dims > MAX_TENSOR_DIMS:
                raise GgufError(f"GGUF tensor has {dims} dimensions; invalid.")
            shape = [reader.u64() for _ in range(dims)]
            reader.u32()  # type
            reader.u64()  # data offset
            param_count += math.prod(shape) if shape else 0

    return _info(version, tensor_count, param_count, metadata)


def _info(version: int, tensor_count: int, param_count: int, raw: dict[str, Any]) -> GgufInfo:
    architecture = _text(raw.get("general.architecture"))
    if not architecture:
        raise GgufError("The GGUF header has no `general.architecture`.")

    def arch(name: str) -> Any:
        return raw.get(f"{architecture}.{name}")

    tokens = raw.get("tokenizer.ggml.tokens")
    vocab = tokens.count if isinstance(tokens, _ArrayLength) else None
    vocab = vocab or _int(arch("vocab_size"))
    file_type = _int(raw.get("general.file_type"))
    return GgufInfo(
        version=version,
        architecture=architecture,
        name=_text(raw.get("general.name")),
        tensor_count=tensor_count,
        param_count=param_count,
        file_type=file_type,
        quantization=FILE_TYPES.get(file_type) if file_type is not None else None,
        context_length=_int(arch("context_length")),
        embedding_length=_int(arch("embedding_length")),
        block_count=_int(arch("block_count")),
        head_count=_int(arch("attention.head_count")),
        head_count_kv=_int(arch("attention.head_count_kv")),
        vocab_size=vocab,
        chat_template=_text(raw.get("tokenizer.chat_template")),
        license=_text(raw.get("general.license")),
        base_model_repo=_text(raw.get("general.base_model.0.repo_url")),
        size_label=_text(raw.get("general.size_label")),
        split_count=_int(raw.get("split.count")) or 1,
        metadata={
            key: value
            for key, value in raw.items()
            if isinstance(value, int | float | bool)
            or (isinstance(value, str) and len(value) <= 300)
        },
    )


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _int(value: Any) -> int | None:
    """A scalar or a per-layer array (largest value); bool does not count."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, list):
        numbers = [item for item in value if isinstance(item, int) and not isinstance(item, bool)]
        return max(numbers) if numbers else None
    return None
