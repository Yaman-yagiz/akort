"""Cihaz ve dtype secimi - CUDA, Apple MPS ve saf CPU icin ortak kural.

Neden ayri bir modul: egitim betikleri modeli `torch_dtype` ile yukler ama
gercek karma hassasiyet (autocast + GradScaler) yalnizca CUDA'da acilir
(`TrainingArguments(bf16=... and torch.cuda.is_available())`). Bu ikisi
birbirinden bagimsiz yazilirsa CUDA disinda agirliklar yarim hassasiyette
kalir ve optimizer fp32 ana kopya olmadan onlari gunceller:

  - CPU'da fp16: torch'un CPU cekirdeklerinin buyuk kismi fp16 desteklemez,
    egitim `RuntimeError` ile duser.
  - MPS'te bf16: calisir ama autocast olmadan gradyan birikimi 8 bit
    mantisla yapilir; kucuk ogrenme oranlarinda guncellemeler yutulur.

Bu yuzden CUDA disinda model fp32 yuklenir. CUDA yolunda davranis
degismez: bf16/fp16 + tek GPU yerlesimi.
"""

from __future__ import annotations

from typing import Any

import torch


def has_cuda() -> bool:
    return torch.cuda.is_available()


def has_mps() -> bool:
    return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()


def accelerator() -> str:
    """Egitimin uzerinde kosacagi hizlandirici: cuda | mps | cpu."""
    if has_cuda():
        return "cuda"
    if has_mps():
        return "mps"
    return "cpu"


def device_map() -> dict[str, int] | None:
    """`from_pretrained(device_map=...)` degeri.

    CUDA'da modeli tek GPU'ya sabitler. MPS/CPU'da None doner; yerlesimi
    Trainer yapar (accelerate MPS'i kendisi secer).
    """
    return {"": 0} if has_cuda() else None


def model_dtype(config: dict[str, Any], *, half: torch.dtype | None = None) -> torch.dtype:
    """Modelin yuklenecegi dtype.

    CUDA disinda daima fp32 (modul aciklamasindaki gerekce). CUDA'da
    `config["bf16"]` true ise bfloat16, degilse `half` (varsayilan fp16).
    """
    if not has_cuda():
        return torch.float32
    if bool(config.get("bf16", True)):
        return torch.bfloat16
    return half or torch.float16


def describe() -> str:
    """Loglara yazilacak tek satirlik cihaz ozeti."""
    kind = accelerator()
    if kind == "cuda":
        return f"cuda: {torch.cuda.get_device_name(0)}"
    if kind == "mps":
        return "mps: Apple Metal (birlesik bellek)"
    return f"cpu: {torch.get_num_threads()} is parcacigi"


def dtype_kwarg(dtype: torch.dtype) -> dict[str, Any]:
    """`from_pretrained` icin dogru dtype anahtarini uretir.

    transformers 4.56'ya kadar anahtar `torch_dtype`, sonrasinda `dtype`.
    Eski surumde `dtype=` TypeError verir; yeni surumde `torch_dtype=`
    calisir ama her model yuklemesinde kullanimdan kalkma uyarisi basar
    ve bu uyari egitim loglarini kirletir. Kurulu surume gore secilir.
    """
    import transformers

    parts = transformers.__version__.split(".")
    major = int(parts[0]) if parts[0].isdigit() else 0
    minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    return {key: dtype}


def full_precision_kwarg() -> dict[str, Any]:
    """Tum agirliklari egitilen (tam ince ayar) modeller icin fp32 yukleme.

    transformers 5'te `from_pretrained` varsayilani `dtype="auto"`: agirliklar
    dosyada hangi tipte saklandiysa o tipte yuklenir. microsoft/deberta-v3-base
    fp16 saklanir; ana kopya fp16 kalinca AdamW'nin ikinci momenti ve eps'i
    (1e-8) fp16'da sifira yuvarlanir, 0/0 gradyan normunu NaN yapar (canli,
    2026-10-09: bf16 acikken de kapaliyken de 5. adimda NaN). Karma
    hassasiyeti Trainer'in autocast'i saglar; ana kopya her zaman fp32 olmali.
    """
    return dtype_kwarg(torch.float32)


def attn_kwarg() -> dict[str, str]:
    """Dikkat (attention) uygulamasi icin `from_pretrained` argumani.

    MPS'te PyTorch'un `scaled_dot_product_attention` cekirdegi DROPOUT'u
    desteklemiyor:

        NotImplementedError: scaled_dot_product_attention for MPS does not
        support dropout

    Dikkat dropout'u sifirdan buyuk olan modeller (wav2vec2, Whisper)
    egitimin ilk adiminda duser. `eager` uygulamasi ayni matematigi acik
    islemlerle yapar; MPS'te calisir, CUDA'dan yavastir.

    Bu yuzden yalnizca MPS'te degistirilir. CUDA ve CPU yolunda bos sozluk
    doner ve transformers kendi varsayilanini (SDPA) secer.
    """
    return {"attn_implementation": "eager"} if has_mps() else {}
