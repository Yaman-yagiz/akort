"""GGUF dosyasinin basligini okur: mimari, boyutlar, nicemleme, parametre sayisi.

Neden var: yerel bir GGUF modeli kataloga girerken kapasite hesaplayicisi ve
oturum motoru modelin MIMARISINI bilmek zorundadir (`hidden_size`, katman ve
KV kafa sayisi, baglam). Bunlarin hepsi dosyanin basindaki anahtar-deger
bolumundedir; agirliklar OKUNMAZ (birkac MB'lik basliktan sonra durulur).

Bicim (GGUF v2/v3, llama.cpp `gguf.md`): "GGUF" sihirli sozcugu, surum,
tensor sayisi, anahtar-deger sayisi; sonra anahtar-degerler ve tensor bilgileri
(ad, boyutlar, tip, konum). Parametre sayisi tensor boyutlarinin carpimlarinin
toplamidir.

Guvenlik: dosya kullanicidan gelir. Her sayac ve uzunluk bir tavana karsi
denetlenir; bozuk ya da kotu niyetli bir baslik bellegi sisiremez ve sonsuz
donguye sokamaz. Hicbir deger calistirilmaz.
"""

from __future__ import annotations

import dataclasses
import math
import struct
from pathlib import Path
from typing import IO, Any

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = frozenset({2, 3})

# Tavanlar: gercek dosyalarin cok uzerinde, bozuk basligi durduracak kadar dusuk.
MAX_KV_PAIRS = 100_000
MAX_TENSORS = 1_000_000
MAX_STRING_BYTES = 64 * 2**20
MAX_ARRAY_ITEMS = 50_000_000
MAX_TENSOR_DIMS = 8

# GGUF deger tipleri -> (struct bicimi, bayt).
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

# llama.cpp `llama_ftype`: dosyanin baskin nicemlemesi (`general.file_type`).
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

# Dizi degerlerinden yalnizca uzunlugu tutulanlar (sozluk, birlestirmeler):
# icerikleri katalog icin gereksizdir ve yuz binlerce oge olabilir.
_LENGTH_ONLY_ARRAYS = frozenset(
    {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.scores"}
)


class GgufError(ValueError):
    """Dosya GGUF degil, desteklenmeyen surumde ya da basligi bozuk."""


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
    # Kucuk skaler alanlar (arayuz ve kayit icin); buyuk diziler yalnizca uzunlukla.
    metadata: dict[str, Any]


class _Reader:
    def __init__(self, handle: IO[bytes]) -> None:
        self.handle = handle

    def take(self, size: int) -> bytes:
        data = self.handle.read(size)
        if len(data) != size:
            raise GgufError("GGUF basligi beklenenden once bitti (dosya kesik).")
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
            raise GgufError(f"GGUF basliginda asiri uzun bir metin ({length} bayt).")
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
                raise GgufError(f"GGUF basliginda asiri uzun bir dizi ({count} oge).")
            if item_kind == _STRING:
                items = [self.string() for _ in range(count)]
                return items if keep_array else _ArrayLength(count)
            if item_kind not in _SCALARS:
                raise GgufError(f"Desteklenmeyen GGUF dizi tipi: {item_kind}.")
            fmt, size = _SCALARS[item_kind]
            if not keep_array:
                self.skip(size * count)
                return _ArrayLength(count)
            return [struct.unpack(fmt, self.take(size))[0] for _ in range(count)]
        if kind not in _SCALARS:
            raise GgufError(f"Desteklenmeyen GGUF deger tipi: {kind}.")
        fmt, size = _SCALARS[kind]
        return self.unpack(fmt, size)


@dataclasses.dataclass(frozen=True)
class _ArrayLength:
    count: int


# Kucuk sayisal dizileri (katman basina kafa sayisi gibi) tutariz; buyukleri atlariz.
_SMALL_ARRAY = 4096


def read_gguf(path: Path | str) -> GgufInfo:
    """Basligi okur; agirliklara dokunmaz. Bicim hatasinda `GgufError`."""
    with open(path, "rb") as handle:
        reader = _Reader(handle)
        if reader.take(4) != MAGIC:
            raise GgufError("Dosya GGUF degil (sihirli sozcuk 'GGUF' yok).")
        version = reader.u32()
        if version not in SUPPORTED_VERSIONS:
            raise GgufError(f"GGUF surumu {version} desteklenmiyor (2 ya da 3 olmali).")
        tensor_count = reader.u64()
        kv_count = reader.u64()
        if tensor_count > MAX_TENSORS or kv_count > MAX_KV_PAIRS:
            raise GgufError("GGUF basligindaki sayaclar gecersiz.")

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
                raise GgufError(f"GGUF tensoru {dims} boyutlu; gecersiz.")
            shape = [reader.u64() for _ in range(dims)]
            reader.u32()  # tip
            reader.u64()  # veri konumu
            param_count += math.prod(shape) if shape else 0

    return _info(version, tensor_count, param_count, metadata)


def _info(version: int, tensor_count: int, param_count: int, raw: dict[str, Any]) -> GgufInfo:
    architecture = _text(raw.get("general.architecture"))
    if not architecture:
        raise GgufError("GGUF basliginda `general.architecture` yok.")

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
    """Skaler ya da katman basina dizi (en buyuk deger); bool sayilmaz."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, list):
        numbers = [item for item in value if isinstance(item, int) and not isinstance(item, bool)]
        return max(numbers) if numbers else None
    return None
