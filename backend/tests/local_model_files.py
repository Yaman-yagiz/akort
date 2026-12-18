"""Small model files in the real format for tests (GGUF, safetensors, HF folder).

The files match the llama.cpp `gguf.md` and safetensors formats exactly: the reader
reads them as it reads the header of a real model. Zero bytes are written instead
of weight data; the reader never looks at the weights.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

# GGUF value types (gguf.md).
_U32, _I32, _F32, _BOOL, _STRING, _ARRAY, _U64 = 4, 5, 6, 7, 8, 9, 10


def _string(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _value(value: Any) -> tuple[int, bytes]:
    if isinstance(value, bool):
        return _BOOL, struct.pack("<?", value)
    if isinstance(value, int):
        return _U32, struct.pack("<I", value)
    if isinstance(value, float):
        return _F32, struct.pack("<f", value)
    if isinstance(value, str):
        return _STRING, _string(value)
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            body = b"".join(_string(item) for item in value)
            return _ARRAY, struct.pack("<IQ", _STRING, len(value)) + body
        body = b"".join(struct.pack("<i", int(item)) for item in value)
        return _ARRAY, struct.pack("<IQ", _I32, len(value)) + body
    raise TypeError(value)


def write_gguf(
    path: Path,
    *,
    architecture: str = "qwen2",
    name: str | None = "Test Model",
    file_type: int | None = 15,
    context_length: int = 32768,
    embedding_length: int = 64,
    block_count: int = 2,
    head_count: int | list[int] = 4,
    head_count_kv: int = 2,
    vocab: int = 10,
    chat_template: str | None = "{% for m in messages %}{{ m.content }}{% endfor %}",
    tensors: list[tuple[str, list[int]]] | None = None,
    extra: dict[str, Any] | None = None,
    version: int = 3,
) -> Path:
    """The header is real GGUF; tensor data is empty (the reader does not read it)."""
    metadata: dict[str, Any] = {"general.architecture": architecture}
    if name:
        metadata["general.name"] = name
    if file_type is not None:
        metadata["general.file_type"] = file_type
    metadata.update(
        {
            f"{architecture}.context_length": context_length,
            f"{architecture}.embedding_length": embedding_length,
            f"{architecture}.block_count": block_count,
            f"{architecture}.attention.head_count": head_count,
            f"{architecture}.attention.head_count_kv": head_count_kv,
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": [f"t{index}" for index in range(vocab)],
        }
    )
    if chat_template:
        metadata["tokenizer.chat_template"] = chat_template
    metadata.update(extra or {})
    tensors = tensors if tensors is not None else [("token_embd.weight", [embedding_length, vocab])]

    body = bytearray(b"GGUF")
    body += struct.pack("<I", version)
    body += struct.pack("<QQ", len(tensors), len(metadata))
    for key, value in metadata.items():
        kind, payload = _value(value)
        body += _string(key) + struct.pack("<I", kind) + payload
    offset = 0
    for tensor_name, shape in tensors:
        body += _string(tensor_name) + struct.pack("<I", len(shape))
        body += b"".join(struct.pack("<Q", dim) for dim in shape)
        body += struct.pack("<IQ", 12, offset)  # Q4_K
        offset += 32
    body += b"\0" * 64
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(body))
    return path


def write_safetensors(path: Path, tensors: dict[str, list[int]], dtype: str = "F16") -> Path:
    """A valid safetensors file: JSON header + zero weights."""
    width = {"F16": 2, "BF16": 2, "F32": 4}[dtype]
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for tensor_name, shape in tensors.items():
        size = width
        for dim in shape:
            size *= dim
        header[tensor_name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)
    return path


# A small Qwen2 configuration: the architecture is on the platform's allowlist.
QWEN2_CONFIG: dict[str, Any] = {
    "model_type": "qwen2",
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "max_position_embeddings": 4096,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}


def write_hf_dir(
    path: Path,
    *,
    config: dict[str, Any] | None = None,
    chat_template: str | None = "{{ messages }}",
    shards: int = 1,
) -> Path:
    """`config.json` + safetensors + tokenizer_config.json."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config or QWEN2_CONFIG), encoding="utf-8")
    tokenizer: dict[str, Any] = {"model_max_length": 4096}
    if chat_template:
        tokenizer["chat_template"] = chat_template
    (path / "tokenizer_config.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    for index in range(shards):
        name = (
            "model.safetensors"
            if shards == 1
            else f"model-{index + 1:05d}-of-{shards:05d}.safetensors"
        )
        write_safetensors(
            path / name, {f"layer{index}.weight": [64, 128], f"layer{index}.bias": [64]}
        )
    return path
