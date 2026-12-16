"""VRAM on-ucus kontrolu (Bolum 8).

Kaba analitik tahmin; mukemmel olmasi beklenmiyor. `BaseModel.vram_profile_json`
o model icin olculmus gercek degerleri tutar ve bir run tamamlandiginda
olculen peak VRAM buraya geri yazilarak tahmin zamanla kalibre olur.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from app.services.hardware import fallback_profile

Zone = Literal["green", "yellow", "red"]

# Quantization basina parametre basi bayt (agirliklar).
BYTES_PER_PARAM = {"4bit-nf4": 0.55, "8bit": 1.05, "none": 2.0}
# bf16 hesaplayan cihazlar; digerlerinde egitim fp32'dir.
CUDA_DEVICES = frozenset({"cuda", "rocm"})


def _device_class(device: str) -> str:
    return "cuda" if device in CUDA_DEVICES else device


# Optimizer durumu: LoRA parametresi basina bayt.
BYTES_PER_OPTIMIZER_STATE = {
    "paged_adamw_8bit": 2.0,  # 2 moment x 1 bayt
    "adamw_8bit": 2.0,
    "adamw_torch": 8.0,  # 2 moment x fp32
    "adafactor": 4.0,
}

# CUDA context, cuBLAS calisma alani, fragmentasyon.
BASE_OVERHEAD_MB = 800
# Katman basina tutulan aktivasyon, hidden boyutunun kati olarak (olculdu,
# bkz. _activation_mb). Decoder dil modeli (SwiGLU MLP, bf16 agirlik).
ACTIVATION_HIDDEN_PER_LAYER = 36.0
# Encoder (BERT, ViT, wav2vec2, Whisper): MLP hidden'in 4 kati (GELU), fp32
# agirlik + bf16 autocast. Olculdu (Arch, 8 GB NVIDIA, 2026-10-07, tam ince
# ayar, SDPA): BERT-base 21,8 x hidden, ViT-base 20,8 x hidden. Decoder
# katsayisi (36) bu sablonlarda tahmini 1,7 kat sisiriyor ve ViT-base'in
# varsayilan ayarini (gercekte 2,4 GB) 8 GB kartta reddediyordu.
ENCODER_ACTIVATION_HIDDEN_PER_LAYER = 22.0
# Goruntu: yama kenari (piksel). ViT-B/16 224 pikselde 14 x 14 yama + [CLS].
# ConvNeXt gibi evrisimli modellerde de ayni sayi olculenle uyumlu (ayni
# girdide 17 x hidden'a denk).
IMAGE_PATCH_PIXELS = 16
# Ses: wav2vec2/HuBERT ozellik kodlayicisi 16 kHz'de 320 ornekte bir kare
# uretir (saniyede 50 kare).
AUDIO_FRAMES_PER_SECOND = 50
# Ham dalga uzerindeki evrisim katmanlarinin aktivasyonu (MB / ses saniyesi).
# Olculdu: wav2vec2-base, checkpointing acik, saniye basina toplam 25 MB;
# transformer katmanlarinin payi (~2,5 MB) dusuldu. Tepe bellek yalnizca
# batch'teki toplam ses suresine bagli ve dogrusal (10-160 sn).
AUDIO_FEATURE_ENCODER_MB_PER_SECOND = 23.0
# Whisper kodlayicisi her ornegi 30 saniyeye doldurur: 3000 mel karesi,
# evrisim adimi 2 -> 1500 konum. Kod cozucu etiket uzunlugu kadardir.
WHISPER_ENCODER_POSITIONS = 1500
# Gomme egitiminde bir ornek birden cok metindir ve her biri ayri kodlanir:
# anchor + positive + (varsa) negative. Veride negative olup olmadigi on
# kontrolde bilinmez; en kotu durum uctur. Olculdu (multilingual-e5-small,
# 256 token): ornek basina uc metinde 145 MB, ikide 97 MB; tek dizi sayan
# eski tahmin batch 32'de 4,8 GB diyordu, kosu 7,5 GB tuttu.
EMBEDDING_TEXTS_PER_EXAMPLE = 3
EMBEDDING_TEXTS_BY_LOSS = {"cosine": 2}
# Dikkat matrisini acikca tutan (SDPA'siz) aileler. DeBERTa'nin ayrik
# (disentangled) dikkati SDPA'yi desteklemez: skor, softmax, dropout ve
# goreli konum (c2p, p2c) matrisleri katman basina kafa x seq^2 x ~18 bayt
# tutar. Olculdu (DeBERTa-v3-base, 256 token): ornek basina 263 MB, ayni
# boyuttaki BERT-base'de 98 MB. Bu terim yokken tahmin 6,0 GB, kosu 7,3 GB.
EAGER_ATTENTION_FAMILIES = frozenset({"deberta", "deberta-v2"})
EAGER_ATTENTION_BYTES = 18.0
# 4/8-bit'te gomme matrisi nicemlenmez. Hugging Face yolunda
# `prepare_model_for_kbit_training` onu (norm katmanlariyla birlikte) fp32'ye
# cevirir (4 bayt) ve autocast matris carpiminda bf16 kopyasini tutar (2
# bayt). Sozlugu buyuk modelde bu agirliklarin onemli bir kismidir. Olculdu
# (Arch, RTX 4060, HF 4-bit, tam uzunluk): batch'e gore egim formulle tutar,
# sabit kisim Qwen2.5 0.5B'de ~300 MB, 1.5B'de ~400 MB eksik kaliyordu (bf16
# kopya 272 ve 467 MB); 1.5B'de tahmin 5.087, kosu kartta 5.248 MB tuttu.
# Tek matris sayilir (gomme ile cikis katmani paylasilir); paylasmayan buyuk
# sozluklu modelde cikis katmani eksik kalir, ilk kosunun olcumu tahmini
# yukseltir. Unsloth gommeyi bf16 tutar.
EMBEDDING_KBIT_BYTES = 6.0
# 4/8-bit Hugging Face yolunda artik akis (katman sinirlari) fp32'dir:
# `prepare_model_for_kbit_training` norm katmanlarini fp32'ye cevirir; Qwen'in
# RMSNorm'u sonucu fp32 agirlikla carptigi icin katman ciktisi fp32'ye yukselir.
# Gradient checkpointing'in sakladigi sinirlar 2 degil 4 bayt. Olculdu (Spark,
# 2026-10-14, LoRA, paketli tam uzunluk): ayni dizide 4-bit'in aktivasyonu
# bf16'nin ~1,4 kati (7B 16k 18,2'ye karsi 13,1 GB; 7B 32k 33,6'ya karsi 25,2;
# 14B 32k 58,7'ye karsi 39,3) ve fark dizi uzunluguyla dogrusal. Bu terim yokken
# tahmin tepenin 1,26-1,52 kati altinda kaliyordu (32B 4-bit 32k: 66,1'e karsi
# 97,5 GB); birden fazla is yan yana kosarken bellek defteri buna guvenir.
KBIT_RESIDUAL_BYTES = 4.0
# 8-bit'te (LLM.int8) agirliklar yuklenirken bf16 parcalar GPU'ya gelir ve
# nicemlenir; birakilan bloklar torch ayiricisinda kalir ve tepe bf16 agirlik
# kadardir. Olculdu (Spark, Qwen2.5-7B LoRA, 4.096 token): torch ayirici tepesi
# 8-bit'te 23,8 GB, bf16'da 17,8 GB; 1,05 bayt sayan tahmin 18,2 GB diyordu,
# tepe 27,0 GB. Tahmin agirligi bf16 kadar sayar.
KBIT8_LOAD_BYTES_PER_PARAM = 2.0

# --- Unsloth (4-bit QLoRA, `use_gradient_checkpointing="unsloth"`) ---------
# Olculdu (Arch, RTX 4060, 2026-10-08, batch 1, tam uzunlukta dizi, her
# baglam uzunlugu ayri surecte): Unsloth katman sinirlarini host RAM'e tasir;
# GPU'da yalnizca geri yayilimda yeniden hesaplanan katmanin ara tensorleri
# kalir. Token basina GPU maliyeti katmanin genisligiyle (katman parametresi /
# hidden ~ dikkat + MLP ara boyutlari) orantili. Hugging Face yolunun formulu
# (36 x hidden x katman + tam logit) Unsloth'ta 4-16 kat fazla cikiyordu: 8 GB
# kart 1.7B'yi 16K tokende egitirken on kontrol 3K'yi reddediyordu.
#
# `lora_dropout` 0 iken Unsloth birlesik LoRA cekirdeklerini kullanir: token
# basina Qwen2.5-3B 132 kB (formul 135), Qwen3-4B 137 kB (142), Phi-3.5-mini
# 117 kB (133), Qwen3-1.7B 65-88 kB (108), Qwen2.5-0.5B 26 kB (60).
UNSLOTH_TOKEN_BYTES_PER_LAYER_WIDTH = 3.6
# Dropout > 0 (platform varsayilani 0,05) cekirdekleri kapatir ve token basina
# maliyet 2,5-3,6 kat artar: Qwen2.5-0.5B 128 kB (genisligin 7,7 kati),
# Qwen3-1.7B 234 kB (7,8), Qwen3-4B 350 kB (8,9). Dropout bilinmiyorsa bu
# katsayi kullanilir.
UNSLOTH_DROPOUT_TOKEN_BYTES_PER_LAYER_WIDTH = 9.0
# Birlesik kayip (fused CE) logitleri parca parca uretir; parca boyu bos
# bellege gore secilir. Ust sinir: 1.024 tokenlik parca, fp32.
UNSLOTH_LOGIT_CHUNK_TOKENS = 1024
UNSLOTH_LOGIT_BYTES = 4.0
# Unsloth gomme ve cikis katmanini bf16 tutar (nicemlemez).
UNSLOTH_EMBEDDING_BYTES = 2.0
# Host RAM: surecin kendisi ve katman sinirlarinin kopyasi. Olculdu (cgroup
# anonim + pinned bellek, Qwen2.5-0.5B, Qwen3-1.7B, Qwen3-4B; is konteynerinin
# `MALLOC_MMAP_THRESHOLD_`'u ile): surec 1,7 GB (modelden bagimsiz; torch,
# Unsloth, derlenen cekirdekler) + 62 MB pinned + katman sinirlari. Sinirlar
# katman basina bir pinned tampondadir (batch x seq x hidden, bf16) ve PyTorch
# pinned ayiricisi her tamponu bir sonraki 2'nin kuvvetine yuvarlar: Qwen3-4B
# 4.096 tokende 20 MB'lik tampon 32 MB tutar (36 katmanda 1.152 MB). Platform
# isinde (veri, izleme, degerlendirme) surec ~160 MB daha buyuk: Qwen3-1.7B
# 1.024 tokende 2.266, 8.192'de 3.063 MB olculdu. Taban 2,3 GB.
UNSLOTH_HOST_BASE_MB = 2300.0
# Hugging Face yolunda dil modeli LoRA'sinin host RAM'i: surec (torch, CUDA
# baglami, tokenizer, bellekteki veri) ve degerlendirme/ornekleme. Agirliklar
# dogrudan GPU'ya yuklenir; tepe model boyutuyla belirgin degismez. Olculdu
# (2026-10-13, RTX 4060, Qwen2.5-1.5B bf16 LoRA, cgroup anon + shmem): 40 adim
# 1.914 MB, tam kosu (degerlendirme + ornekleme) 2.344 MB. Otomatik is siniri
# (bos bellek - 1,5 GB) masaustunde bunun altina dusunce is 4,5 dakika sonra
# OOMKilled oldu; on kontrol bunu soylemiyordu.
HF_LLM_HOST_BASE_MB = 2400.0
UNSLOTH_HOST_OFFLOAD_BYTES = 2.0


# Hugging Face yolunda SFT ve surekli on egitim parcali kayip kullanir
# (training/common/chunked_loss.py): lm_head yalnizca etiketli token'larda,
# 256'lik parcalarla ve parca basina gradient checkpointing'le hesaplanir. Tepe
# logit bellegi bir parcanin fp32 logit'i, log-softmax'i ve gradyanidir.
# Olculdu (2026-10-13, RTX 4060, Qwen2.5-1.5B bf16 LoRA, Turkce Dolly): isin
# payi 5.452 MB'tan 4.340 MB'a indi.
CHUNKED_LOSS_TEMPLATES = frozenset({"llm-sft-lora", "llm-continued-pretrain"})
CHUNKED_LOGIT_TOKENS = 256
CHUNKED_LOGIT_BYTES = 12.0


def logit_bytes(dtype_bytes: float) -> float:
    """Logit tensorunun oge basina egitim maliyeti (bayt).

    Logit ve gradyani model dtype'inda (2 x dtype); kayip fp32'de hesaplanir:
    yarim hassasiyetli modelde fp32 kopya (4) ve log-softmax (4), fp32 modelde
    yalnizca log-softmax (4).
    """
    return 2 * dtype_bytes + (8.0 if dtype_bytes < 4 else 4.0)


SAFETY_FACTOR = 1.15
YELLOW_THRESHOLD = 0.85


@dataclass(slots=True)
class VramBreakdown:
    model_weights_mb: float = 0.0
    lora_params_mb: float = 0.0
    gradients_mb: float = 0.0
    optimizer_state_mb: float = 0.0
    activations_mb: float = 0.0
    overhead_mb: float = float(BASE_OVERHEAD_MB)

    def subtotal(self) -> float:
        return (
            self.model_weights_mb
            + self.lora_params_mb
            + self.gradients_mb
            + self.optimizer_state_mb
            + self.activations_mb
            + self.overhead_mb
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "model_weights_mb": round(self.model_weights_mb, 1),
            "lora_params_mb": round(self.lora_params_mb, 1),
            "gradients_mb": round(self.gradients_mb, 1),
            "optimizer_state_mb": round(self.optimizer_state_mb, 1),
            "activations_mb": round(self.activations_mb, 1),
            "overhead_mb": round(self.overhead_mb, 1),
        }


@dataclass(slots=True)
class VramEstimate:
    total_mb: float
    capacity_mb: int
    zone: Zone
    breakdown: VramBreakdown
    utilization: float
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    calibrated_from: dict[str, Any] | None = None
    method: str = "analytic"
    # Tahminin ait oldugu egitim arka ucu (hf | unsloth).
    backend: str = "hf"
    # Isin host RAM ihtiyaci (MB); yalnizca Unsloth'ta hesaplanir (katman
    # sinirlari host'a tasinir). None = tahmin yok.
    host_ram_mb: float | None = None
    # Host RAM tahminini yukselten olcum (kosunun cgroup tepesi) ve orani.
    host_ram_calibrated_from: dict[str, Any] | None = None

    @property
    def fits(self) -> bool:
        return self.zone != "red"

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_mb": round(self.total_mb),
            "capacity_mb": self.capacity_mb,
            "zone": self.zone,
            "utilization": round(self.utilization, 4),
            "fits": self.fits,
            "breakdown": self.breakdown.to_dict(),
            "suggestions": self.suggestions,
            "calibrated_from": self.calibrated_from,
            "method": self.method,
            "backend": self.backend,
            "host_ram_mb": None if self.host_ram_mb is None else round(self.host_ram_mb),
            "host_ram_calibrated_from": self.host_ram_calibrated_from,
        }

    @property
    def host_ram_ratio(self) -> float:
        """Host RAM formulunun olcumle carpildigi oran (kalibrasyon yoksa 1)."""
        return float((self.host_ram_calibrated_from or {}).get("ratio") or 1.0)


@dataclass(frozen=True, slots=True)
class ActivationShape:
    """Bir ornegin aktivasyonunu belirleyen boyutlar (sablonun girdisine gore).

    Dil modelinde ucu de dizi uzunluguyla aynidir. Goruntude konum sayisi
    yamalar, seste ses kareleri, Whisper'da kodlayicinin sabit 1500 konumu
    arti etiketlerdir; logit yalnizca kod cozucunun etiketlerinde vardir.
    """

    positions: int
    """Katmanlardan gecen konum sayisi (token, yama, ses karesi)."""
    logit_positions: int
    """Sozcuk dagarcigi boyutunda logit ureten konum sayisi (0 = yok)."""
    hidden_per_layer: float = ACTIVATION_HIDDEN_PER_LAYER
    extra_mb: float = 0.0
    """Katmanlarin disinda kalan aktivasyon (ses evrisim kodlayicisi), MB."""
    sequences: int = 1
    """Ornek basina ayri kodlanan dizi sayisi (gommede anchor, positive, negative)."""


def activation_shape(
    task_type: str,
    config: Mapping[str, Any],
    *,
    seq_len: int,
    causal_lm: bool,
) -> ActivationShape:
    """Sablonun girdisinden ornek basina aktivasyon boyutlari.

    Eskiden her sablonda `max_seq_length` kullaniliyordu; goruntu ve ses
    sablonlarinda bu alan yoktur ve 512'ye dusuyordu (ViT-224: 197 yama).
    En kotu durum varsayilir: her ornek azami sure ve etiket uzunlugundadir
    (toplayici batch'i en uzun ornege doldurur).
    """
    if causal_lm:
        return ActivationShape(positions=seq_len, logit_positions=seq_len)
    encoder = ENCODER_ACTIVATION_HIDDEN_PER_LAYER
    if task_type == "image-classification":
        side = max(1, int(config.get("image_size") or 224) // IMAGE_PATCH_PIXELS)
        return ActivationShape(
            positions=side * side + 1, logit_positions=0, hidden_per_layer=encoder
        )
    if task_type == "audio-classification":
        seconds = float(config.get("max_duration_seconds") or 10.0)
        return ActivationShape(
            positions=math.ceil(seconds * AUDIO_FRAMES_PER_SECOND),
            logit_positions=0,
            hidden_per_layer=encoder,
            extra_mb=seconds * AUDIO_FEATURE_ENCODER_MB_PER_SECOND,
        )
    if task_type == "asr":
        labels = int(config.get("max_label_length") or 448)
        return ActivationShape(
            positions=WHISPER_ENCODER_POSITIONS + labels,
            logit_positions=labels,
            hidden_per_layer=encoder,
        )
    if task_type == "embedding":
        texts = EMBEDDING_TEXTS_BY_LOSS.get(
            str(config.get("loss") or ""), EMBEDDING_TEXTS_PER_EXAMPLE
        )
        return ActivationShape(
            positions=seq_len, logit_positions=0, hidden_per_layer=encoder, sequences=texts
        )
    # Metin encoder'lari: siniflandirma, varlik tanima, gomme, yeniden siralama.
    return ActivationShape(positions=seq_len, logit_positions=0, hidden_per_layer=encoder)


@dataclass(slots=True)
class ModelShape:
    param_count: int
    hidden_size: int
    num_layers: int
    vocab_size: int = 32000
    num_attention_heads: int = 32
    num_key_value_heads: int | None = None
    """Grouped-query attention'da KV kafa sayisi. None ise MHA varsayilir.

    KV cache boyutu icin kritiktir: GQA kullanan modellerde cache, kafa
    sayisi oraninda kucuktur (or. Llama 3 8B: 32 kafa, 8 KV kafasi).
    """

    context_length: int = 0
    """Modelin destekledigi en buyuk baglam; 0 ise bilinmiyor."""

    eager_attention: bool = False
    """Dikkat matrisi acikca tutulur (SDPA yok, `EAGER_ATTENTION_FAMILIES`)."""

    tied_embeddings: bool | None = None
    """Gomme ve cikis katmani ayni matris mi. None ise bilinmiyor: ayri sayilir."""

    def embedding_params(self) -> int:
        """Gomme + cikis katmaninin parametre sayisi (paylasiliyorsa tek matris)."""
        matrices = 1 if self.tied_embeddings else 2
        return min(self.param_count, self.vocab_size * self.hidden_size * matrices)


def _lora_parameter_count(shape: ModelShape, lora_r: int, target_modules: list[str]) -> int:
    """LoRA parametre sayisi ~ 2 * r * (d_in + d_out) * katman * modul sayisi.

    Basitlestirme: attention projeksiyonlarinda d_in = d_out = hidden_size;
    MLP projeksiyonlarinda ara boyut ~ 2.7 * hidden (SwiGLU ailesi icin tipik).
    """

    hidden = shape.hidden_size
    intermediate = int(hidden * 2.7)
    per_layer = 0
    attention_like = {"q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value", "dense"}
    mlp_like = {"gate_proj", "up_proj", "down_proj", "fc1", "fc2"}

    modules = target_modules or ["q_proj", "v_proj"]
    if modules == ["all-linear"]:
        modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    for module in modules:
        if module in attention_like:
            per_layer += lora_r * (hidden + hidden)
        elif module in mlp_like:
            per_layer += lora_r * (hidden + intermediate)
        else:
            per_layer += lora_r * (hidden + hidden)
    return per_layer * shape.num_layers


def _activation_mb(
    shape: ModelShape,
    *,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    dtype_bytes: float = 2.0,
    vocab_logits: bool = True,
    activation: ActivationShape | None = None,
    chunked_logits: bool = False,
    residual_bytes: float | None = None,
) -> float:
    """Aktivasyon bellegi tahmini.

    `chunked_logits`: kayip parcali (`CHUNKED_LOSS_TEMPLATES`); logit tensoru
    dizinin tamami yerine tek parca kadardir.

    `residual_bytes`: katman sinirlarinin (artik akis) oge boyu model dtype'indan
    buyukse (4/8-bit HF yolunda fp32, `KBIT_RESIDUAL_BYTES`) fark eklenir.

    Katsayilar OLCULDU (Arch, 8 GB NVIDIA, 2026-10-07; Qwen2.5-0.5B bf16 LoRA r4,
    512 token, torch.cuda.max_memory_allocated). Eski katsayilar (katman basina
    10 x hidden, logit basina dtype x 1,5) gercegin ~4'te biriydi; on kontrol
    6,1 GB dedigi isi kuyruga aldi, is ~14 GB isteyip OOM ile dustu.

    - Checkpointing KAPALI: her katman ara tensorlerini tutar, katman basina
      ~36 x hidden (Qwen'in MLP'si hidden'in 5,4 kati; SwiGLU kapisi, yukari
      ve asagi izdusumler, fp32 norm kopyalari). Olculen 3,18 MB/token.
    - Checkpointing ACIK: katman sinirlari (L x hidden) + geri yayilimda
      yeniden hesaplanan TEK katman (36 x hidden). Olculen 1,80 MB/token.
    - Logit: model dtype'inda logit + gradyani (2 x dtype), kayip icin fp32'ye
      cevrilmis kopya ve log-softmax (fp32 modelde cevirme kopyasi yok).
      bf16'da 12 bayt/oge; olculen 11,6.

    `vocab_logits`: model sozcuk dagarcigi boyutunda logit uretiyor mu
    (dil modeli / konusma tanima). Siniflandirma basligi olan encoder'da
    logit tensoru sinif sayisi kadardir; vocab x token terimi eklemek
    tahmini sisirir.

    `activation`: sablonun girdisine gore konum sayilari ve katsayi
    (`activation_shape`). Verilmezse dil modeli varsayilir: konum = logit
    konumu = `seq_len`.
    """
    if activation is None:
        activation = ActivationShape(
            positions=seq_len, logit_positions=seq_len if vocab_logits else 0
        )
    per_layer = activation.hidden_per_layer
    if gradient_checkpointing:
        hidden_units = shape.num_layers + per_layer
    else:
        hidden_units = shape.num_layers * per_layer
    sequences = batch_size * activation.sequences
    positions = sequences * activation.positions
    activation_bytes = positions * shape.hidden_size * dtype_bytes * hidden_units
    if residual_bytes is not None and residual_bytes > dtype_bytes:
        activation_bytes += (
            positions * shape.hidden_size * shape.num_layers * (residual_bytes - dtype_bytes)
        )
    if shape.eager_attention:
        # Checkpointing acikken yalnizca yeniden hesaplanan katmaninki tutulur.
        attention_layers = 1 if gradient_checkpointing else shape.num_layers
        activation_bytes += (
            sequences
            * shape.num_attention_heads
            * activation.positions**2
            * EAGER_ATTENTION_BYTES
            * attention_layers
        )
    # Logit tensoru: vocab buyukse baskin olabilir (Qwen: 152 bin).
    logit_positions = batch_size * activation.logit_positions
    if chunked_logits and logit_positions:
        logits_bytes = (
            min(logit_positions, CHUNKED_LOGIT_TOKENS) * shape.vocab_size * CHUNKED_LOGIT_BYTES
        )
    else:
        logits_bytes = logit_positions * shape.vocab_size * logit_bytes(dtype_bytes)
    return (activation_bytes + logits_bytes) / (1024 * 1024) + batch_size * activation.extra_mb


def _unsloth_layer_width(shape: ModelShape) -> float:
    """Katman parametresi / hidden: bir katmanin ara tensorlerinin toplam genisligi."""
    body = max(0, shape.param_count - shape.embedding_params())
    return body / max(1, shape.num_layers) / max(1, shape.hidden_size)


def _unsloth_activation_mb(
    shape: ModelShape,
    *,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    activation: ActivationShape | None,
    lora_dropout: float | None,
) -> float:
    """Unsloth'ta GPU'daki aktivasyon (MB); bkz. `UNSLOTH_TOKEN_BYTES_PER_LAYER_WIDTH`.

    Checkpointing kapaliysa katmanlar GPU'da kalir: Hugging Face formulu,
    logit haric. Logit her iki durumda birlesik kaybin parcasi kadardir.
    """
    positions = activation.positions if activation is not None else seq_len
    tokens = batch_size * positions
    if gradient_checkpointing:
        fused = lora_dropout is not None and lora_dropout == 0
        per_width = (
            UNSLOTH_TOKEN_BYTES_PER_LAYER_WIDTH
            if fused
            else UNSLOTH_DROPOUT_TOKEN_BYTES_PER_LAYER_WIDTH
        )
        layers = tokens * per_width * _unsloth_layer_width(shape)
        layers_mb = layers / (1024 * 1024)
    else:
        layers_mb = _activation_mb(
            shape,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=False,
            vocab_logits=False,
            activation=ActivationShape(positions=positions, logit_positions=0),
        )
    logits = min(tokens, UNSLOTH_LOGIT_CHUNK_TOKENS) * shape.vocab_size * UNSLOTH_LOGIT_BYTES
    return layers_mb + logits / (1024 * 1024)


def unsloth_offload_mb(shape: ModelShape, *, tokens: int) -> float:
    """Unsloth checkpointing'inin host RAM'e tasidigi katman sinirlari (MB).

    Katman basina bir pinned tampon; ayirici boyutu 2'nin kuvvetine yuvarlar.
    """
    buffer = max(1, tokens * shape.hidden_size * int(UNSLOTH_HOST_OFFLOAD_BYTES))
    return shape.num_layers * (1 << (buffer - 1).bit_length()) / (1024 * 1024)


UNSLOTH_HOST_SEQ_STEP = 256
UNSLOTH_HOST_SEQ_MAX = 1 << 17


def unsloth_host_ram_mb(shape: ModelShape, *, tokens: int, gradient_checkpointing: bool) -> float:
    """Unsloth isinin host RAM formulu (MB): sabit pay arti tasinan katman sinirlari."""
    offload = unsloth_offload_mb(shape, tokens=tokens) if gradient_checkpointing else 0.0
    return UNSLOTH_HOST_BASE_MB + offload


def unsloth_host_seq_limit(shape: ModelShape, *, budget_mb: float, batch_size: int) -> int:
    """Host RAM butcesine sigan en uzun dizi (256'nin kati); 0 = hicbiri sigmaz."""
    room = budget_mb - UNSLOTH_HOST_BASE_MB
    best = 0
    seq = UNSLOTH_HOST_SEQ_STEP
    while seq <= UNSLOTH_HOST_SEQ_MAX:
        if unsloth_offload_mb(shape, tokens=seq * max(1, batch_size)) > room:
            break
        best = seq
        seq += UNSLOTH_HOST_SEQ_STEP
    return best


# Tam ince ayarda agirliklar ve gradyanlar fp32 tutulur: encoder betikleri
# modeli fp32 yukler, karma hassasiyet (varsa) yalnizca hesaplamadadir.
FULL_FINETUNE_WEIGHT_BYTES = 4.0
FULL_FINETUNE_GRADIENT_BYTES = 4.0


def _peak_int(value: Any, fallback: int) -> int:
    """Olculmus bir tepe kaydindaki sayiyi guvenle okur.

    Ses, ASR ve gorsel sablonlarinin konfigurasyonunda `max_seq_length`
    ALANI YOKTUR; kosu sonunda profile yazilan kayit bu yuzden
    `"seq": null` tasir. `dict.get(k, default)` anahtar VARSA varsayilana
    DUSMEZ, `None` dondurur - ve `int(None)` bir TypeError'dir.

    Bu, tek bir ses/gorsel kosusunun o model icin on-ucusu kalici olarak
    500'e dusurmesine yol aciyordu. Deger uydurulmaz: olculmemis alan
    cagiranin istegiyle doldurulur.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return fallback
    return int(value)


# Boyutu eksik bir olcum kaydinin uzakligina eklenen ceza. Eksik alan
# cagiranin degeriyle doldurulur; ceza olmazsa uzaklik SIFIR cikar ve
# bozuk kayit "kusursuz eslesme" gibi gorunup gecerli olcumu yener.
MISSING_DIMENSION_PENALTY = 1_000_000


def _peak_distance(peak: dict[str, Any], seq_len: int, batch_size: int) -> int:
    """Istenen (seq, batch) ile olculmus kayit arasindaki uzaklik.

    Eksik boyut tasiyan kayitlar EN SONA itilir: tam kayit varken
    yarim kayit kullanilmaz.
    """
    penalty = sum(
        MISSING_DIMENSION_PENALTY
        for key, fallback in (("seq", seq_len), ("batch", batch_size))
        if _peak_int(peak.get(key), fallback) is not peak.get(key)
    )
    return (
        abs(_peak_int(peak.get("seq"), seq_len) - seq_len)
        + abs(_peak_int(peak.get("batch"), batch_size) - batch_size) * 100
        + penalty
    )


def estimate_vram(
    *,
    shape: ModelShape,
    quantization: str,
    lora_r: int,
    target_modules: list[str],
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    optim: str,
    capacity_mb: int | None = None,
    profile: dict[str, Any] | None = None,
    full_finetune: bool = False,
    vocab_logits: bool = True,
    backend: str = "hf",
    device: str = "cuda",
    activation: ActivationShape | None = None,
    unified_memory: bool = False,
    lora_dropout: float | None = None,
    chunked_logits: bool = False,
    hf_host_ram: bool = False,
) -> VramEstimate:
    # Kapasite cagirandan gelir (olculen dugum ya da etkin profil, M6).
    # Verilmezse ayar degeri DEGIL, acikca "varsayim" olarak isaretli yedek
    # profil kullanilir: GPU_VRAM_TOTAL_MB burada ikinci bir kaynak olamaz.
    capacity = capacity_mb or fallback_profile().usable_memory_mb
    profile = profile or {}
    bytes_per_param = dict(BYTES_PER_PARAM)
    bytes_per_param.update(profile.get("bytes_per_param") or {})
    overhead = float(profile.get("overhead_mb", BASE_OVERHEAD_MB))
    safety = float(profile.get("safety_factor", SAFETY_FACTOR))

    breakdown = VramBreakdown(overhead_mb=overhead)
    # CUDA disinda (Apple Silicon, CPU) egitim modeli fp32 yukler
    # (training/common/device.model_dtype): agirlik, LoRA, gradyan ve
    # aktivasyon 2 degil 4 bayt. Eskiden Mac'te tahmin yarisi kadar cikiyordu.
    compute_bytes = 2.0 if device in CUDA_DEVICES else 4.0
    if full_finetune:
        # Quantization yok; agirliklar fp32 ana kopya olarak tutulur.
        weight_bytes = FULL_FINETUNE_WEIGHT_BYTES
    elif quantization == "none" and device not in CUDA_DEVICES:
        weight_bytes = compute_bytes
    else:
        weight_bytes = bytes_per_param.get(quantization, BYTES_PER_PARAM["none"])
    kbit_hf = (
        quantization in {"4bit-nf4", "8bit"}
        and backend == "hf"
        and not full_finetune
        and device in CUDA_DEVICES
    )
    if kbit_hf and quantization == "8bit":
        weight_bytes = max(weight_bytes, KBIT8_LOAD_BYTES_PER_PARAM)
    # Unsloth formulu yalnizca dil modeli LoRA'sinda (Unsloth'un destekledigi
    # tek is) gecerli.
    unsloth = backend == "unsloth" and vocab_logits and not full_finetune
    breakdown.model_weights_mb = shape.param_count * weight_bytes / (1024 * 1024)
    if unsloth:
        embedding = shape.embedding_params()
        breakdown.model_weights_mb = (
            (shape.param_count - embedding) * weight_bytes
            + embedding * max(weight_bytes, UNSLOTH_EMBEDDING_BYTES)
        ) / (1024 * 1024)
    elif quantization in {"4bit-nf4", "8bit"} and backend == "hf" and not full_finetune:
        embedding = min(shape.param_count, shape.vocab_size * shape.hidden_size)
        breakdown.model_weights_mb += (
            embedding * max(0.0, EMBEDDING_KBIT_BYTES - weight_bytes) / (1024 * 1024)
        )

    if full_finetune:
        trainable = shape.param_count
        breakdown.lora_params_mb = 0.0
        gradient_bytes = FULL_FINETUNE_GRADIENT_BYTES
    else:
        trainable = _lora_parameter_count(shape, lora_r, target_modules)
        breakdown.lora_params_mb = trainable * compute_bytes / (1024 * 1024)
        gradient_bytes = compute_bytes

    breakdown.gradients_mb = trainable * gradient_bytes / (1024 * 1024)
    optimizer_bytes = BYTES_PER_OPTIMIZER_STATE.get(optim, 8.0)
    breakdown.optimizer_state_mb = trainable * optimizer_bytes / (1024 * 1024)
    host_ram_mb: float | None = None
    if unsloth:
        breakdown.activations_mb = _unsloth_activation_mb(
            shape,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=gradient_checkpointing,
            activation=activation,
            lora_dropout=lora_dropout,
        )
        tokens = batch_size * (activation.positions if activation is not None else seq_len)
        host_ram_mb = unsloth_host_ram_mb(
            shape, tokens=tokens, gradient_checkpointing=gradient_checkpointing
        )
        if unified_memory:
            # Birlesik bellekte host'a tasinan katman sinirlari ayni havuzdadir.
            breakdown.activations_mb += host_ram_mb - UNSLOTH_HOST_BASE_MB
    else:
        breakdown.activations_mb = _activation_mb(
            shape,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=gradient_checkpointing,
            dtype_bytes=compute_bytes,
            vocab_logits=vocab_logits,
            activation=activation,
            chunked_logits=chunked_logits and vocab_logits and not full_finetune,
            residual_bytes=KBIT_RESIDUAL_BYTES if kbit_hf else None,
        )
        if hf_host_ram:
            host_ram_mb = HF_LLM_HOST_BASE_MB
            if unified_memory:
                # Birlesik bellekte egitim sureci (CUDA baglami, Python, veri)
                # ayni havuzdadir; olculen tepe (cihaz kullanimindaki artis) onu
                # da icerir ve tahmini kalibre eder. Canli (2026-10-14, Spark,
                # Qwen2.5-1.5B bf16 LoRA): tahmin 5.117 MB, olculen tepe
                # 7.427 MB, isin host tepesi 3.100 MB.
                breakdown.overhead_mb += HF_LLM_HOST_BASE_MB

    total = breakdown.subtotal() * safety
    method = "analytic"
    calibrated_from: dict[str, Any] | None = None

    # Olculmus degerlerle kalibrasyon: ayni quantization icin en yakin
    # (seq, batch) olcumune gore oranlama.
    measured = profile.get("measured_peaks") or []
    # Arka uca gore: Unsloth olcumu Hugging Face tahminini kucultmemeli (HF
    # kosusu OOM olurdu); eski olcumler arka uc tasimaz ve HF'tir.
    # Cihaza gore de: Mac'teki fp32 olcum CUDA'daki bf16 tahmini (ve tersi)
    # kalibre etmez. Cihazi yazilmamis eski olcumler CUDA sayilir (katalogdaki
    # olcumler RTX 4060'ta alindi).
    # Kayip yontemine gore de: tam logitli eski olcum (alani olmayan kayit)
    # parcali kaybin tahminini kalibre etmez; logit terimi 5-15 kat farklidir.
    loss = "chunked_nll" if chunked_logits and vocab_logits and not full_finetune else "nll"
    candidates = [
        m
        for m in measured
        if m.get("quantization") == quantization
        and str(m.get("backend") or "hf") == backend
        and _device_class(str(m.get("device") or "cuda")) == _device_class(device)
        and (backend != "hf" or str(m.get("loss") or "nll") == loss)
    ]
    if candidates:
        reference = min(candidates, key=lambda m: _peak_distance(m, seq_len, batch_size))
        reference_estimate = estimate_vram(
            shape=shape,
            quantization=quantization,
            lora_r=lora_r,
            target_modules=target_modules,
            batch_size=_peak_int(reference.get("batch"), batch_size),
            seq_len=_peak_int(reference.get("seq"), seq_len),
            gradient_checkpointing=gradient_checkpointing,
            optim=optim,
            capacity_mb=capacity,
            profile={**profile, "measured_peaks": []},
            # Referans tahmini AYNI formulle yapilmali; aksi halde oran
            # LoRA formuluyle tam ince ayar olcumu arasinda kurulur.
            full_finetune=full_finetune,
            vocab_logits=vocab_logits,
            backend=backend,
            device=device,
            activation=activation,
            unified_memory=unified_memory,
            lora_dropout=lora_dropout,
            chunked_logits=chunked_logits,
            hf_host_ram=hf_host_ram,
        )
        if reference_estimate.total_mb > 0:
            raw_ratio = float(reference["peak_mb"]) / reference_estimate.total_mb
            # Olcum tahmini YALNIZCA YUKSELTIR (en fazla 1,6 kat). Formul en
            # kotu durum icin olculerek kuruldu (her ornek azami uzunlukta);
            # kosunun tepesi ise veriye baglidir. Kosu `max_seq_length`ten
            # kisa orneklerle bittiyse ayni ayardaki tam uzunluk tahminini
            # asagi cekmek, sonraki uzun verili isi OOM'a goturur (Arch,
            # RTX 4060: 2048 x 2 ayarli bir kosu kisa veriyle 4,7 GB'ta bitti;
            # ayni ayar tam uzunlukta 8 GB karta sigmiyor). Eskiden oran 0,6'ya
            # kadar dusebiliyordu.
            ratio = max(1.0, min(1.6, raw_ratio))
            total *= ratio
            method = "calibrated"
            calibrated_from = {
                **reference,
                "ratio": round(ratio, 3),
                "measured_ratio": round(raw_ratio, 3),
            }

    host_calibrated_from: dict[str, Any] | None = None
    host_measured = [m for m in candidates if _peak_int(m.get("host_ram_peak_mb"), 0) > 0]
    if host_ram_mb is not None and host_measured:
        # Ayni kural: olcum host RAM tahminini YALNIZCA YUKSELTIR (en fazla
        # 1,6 kat). Ornekler 5 sn arayla alinir; kisa bir sicrama olcume
        # girmeyebilir, ama tahmini asan bir tepe gercektir.
        host_ref = min(host_measured, key=lambda m: _peak_distance(m, seq_len, batch_size))
        ref_tokens = _peak_int(host_ref.get("batch"), batch_size) * _peak_int(
            host_ref.get("seq"), seq_len
        )
        ref_host_mb = (
            unsloth_host_ram_mb(
                shape, tokens=ref_tokens, gradient_checkpointing=gradient_checkpointing
            )
            if unsloth
            else HF_LLM_HOST_BASE_MB
        )
        raw_host_ratio = _peak_int(host_ref.get("host_ram_peak_mb"), 0) / ref_host_mb
        host_ratio = max(1.0, min(1.6, raw_host_ratio))
        host_ram_mb *= host_ratio
        host_calibrated_from = {
            **host_ref,
            "ratio": round(host_ratio, 3),
            "measured_ratio": round(raw_host_ratio, 3),
        }

    utilization = total / capacity if capacity else 1.0
    if utilization > 1.0:
        zone: Zone = "red"
    elif utilization >= YELLOW_THRESHOLD:
        zone = "yellow"
    else:
        zone = "green"

    estimate = VramEstimate(
        total_mb=total,
        capacity_mb=capacity,
        zone=zone,
        breakdown=breakdown,
        utilization=utilization,
        calibrated_from=calibrated_from,
        method=method,
        backend=backend,
        host_ram_mb=host_ram_mb,
        host_ram_calibrated_from=host_calibrated_from,
    )
    estimate.suggestions = build_suggestions(
        estimate,
        quantization=quantization,
        batch_size=batch_size,
        seq_len=seq_len,
        gradient_checkpointing=gradient_checkpointing,
        optim=optim,
        lora_r=lora_r,
        lora_dropout=lora_dropout,
    )
    return estimate


def build_suggestions(
    estimate: VramEstimate,
    *,
    quantization: str,
    batch_size: int,
    seq_len: int,
    gradient_checkpointing: bool,
    optim: str,
    lora_r: int,
    lora_dropout: float | None = None,
) -> list[dict[str, Any]]:
    """Kapasite asildiginda SOMUT oneriler uretir (Bolum 8.1)."""
    if estimate.zone == "green":
        return []

    suggestions: list[dict[str, Any]] = []
    if estimate.backend == "unsloth" and gradient_checkpointing and lora_dropout != 0:
        # En buyuk etki: birlesik LoRA cekirdekleri acilir, token basina
        # aktivasyon 2,5-3,6 kat duser (bkz. UNSLOTH_DROPOUT_...).
        suggestions.append(
            {
                "code": "unsloth_zero_dropout",
                "message": "lora_dropout'u 0 yapin (Unsloth'un birlesik LoRA cekirdekleri).",
                "field": "lora_dropout",
                "value": 0.0,
            }
        )
    if quantization != "4bit-nf4":
        suggestions.append(
            {
                "code": "use_4bit",
                "message": "4-bit NF4 quantization'a gecin.",
                "field": "quantization",
                "value": "4bit-nf4",
            }
        )
    if not gradient_checkpointing:
        suggestions.append(
            {
                "code": "enable_grad_checkpointing",
                "message": "gradient_checkpointing'i acin.",
                "field": "gradient_checkpointing",
                "value": True,
            }
        )
    if batch_size > 1:
        suggestions.append(
            {
                "code": "reduce_batch",
                "message": (
                    f"per_device_batch_size'i {batch_size} yerine 1 yapip "
                    f"gradient_accumulation_steps'i {batch_size} katina cikarin "
                    "(efektif batch degismez)."
                ),
                "field": "per_device_batch_size",
                "value": 1,
            }
        )
    if seq_len > 512:
        target = 512 if seq_len > 1024 else max(256, int(seq_len * 0.75))
        suggestions.append(
            {
                "code": "reduce_seq_len",
                "message": f"max_seq_length'i {target}'e dusurun.",
                "field": "max_seq_length",
                "value": target,
            }
        )
    if optim not in {"paged_adamw_8bit", "adamw_8bit"}:
        suggestions.append(
            {
                "code": "use_paged_optimizer",
                "message": "optim='paged_adamw_8bit' kullanin.",
                "field": "optim",
                "value": "paged_adamw_8bit",
            }
        )
    if lora_r > 16:
        suggestions.append(
            {
                "code": "reduce_lora_r",
                "message": f"lora_r'i {lora_r} yerine 16 yapin.",
                "field": "lora_r",
                "value": 16,
            }
        )
    if not suggestions:
        suggestions.append(
            {
                "code": "smaller_model",
                "message": (
                    "Bu konfigurasyon bu GPU icin fazla. Daha kucuk bir taban "
                    "model secin (or. 1.5B siniftan)."
                ),
                "field": "base_model",
                "value": None,
            }
        )
    return suggestions


def downscale_config(
    config: dict[str, Any], *, during_load: bool = False, kbit_supported: bool = True
) -> tuple[dict[str, Any], str] | None:
    """OOM sonrasi otomatik dusurme (Bolum 8.3).

    1) batch yariya iner, grad accumulation iki katina cikar (efektif batch sabit)
    2) batch zaten 1 ise max_seq_length %25 azalir

    Bellek model YUKLENIRKEN yetmediyse (`during_load`) batch ve dizi uzunlugu
    yuklemeyi kucultmez: tek care agirliklari 4-bit yuklemektir. Canli (Spark,
    2026-10-14, CUDA tavani 12 GB): 7B bf16 "14,19 GiB ayirmaya calisti" ile
    dustu, yeniden deneme max_seq_length 1024 -> 768 ile ayni hatayla dustu.
    Nicemleme yoksa ya da zaten nicemliyse yeniden deneme acilmaz.
    """

    updated = dict(config)
    if during_load:
        if not kbit_supported or str(updated.get("quantization") or "none") != "none":
            return None
        if "quantization" not in updated:
            return None
        updated["quantization"] = "4bit-nf4"
        return updated, (
            "quantization none -> 4bit-nf4 (model yuklenirken bellek yetmedi; batch ve "
            "dizi uzunlugu yuklemeyi kucultmez)"
        )
    batch = int(updated.get("per_device_batch_size", 1))
    accumulation = int(updated.get("gradient_accumulation_steps", 1))

    if batch > 1:
        new_batch = max(1, batch // 2)
        new_accumulation = min(64, accumulation * (batch // new_batch))
        updated["per_device_batch_size"] = new_batch
        updated["gradient_accumulation_steps"] = new_accumulation
        note = (
            f"per_device_batch_size {batch} -> {new_batch}, "
            f"gradient_accumulation_steps {accumulation} -> {new_accumulation}"
        )
        return updated, note

    seq_len = int(updated.get("max_seq_length", 0))
    if seq_len >= 256:
        new_seq = max(128, int(seq_len * 0.75) // 8 * 8)
        if new_seq < seq_len:
            updated["max_seq_length"] = new_seq
            return updated, f"max_seq_length {seq_len} -> {new_seq}"
    return None


# --- On-ucus kalibrasyonu ------------------------------------------------

# Tahmin ile olcum arasindaki goreli farkin hangi noktadan sonra
# "tahmin tuttu" sayilmayacagi. %20 keyfi degil: bu hatanin altinda
# oneri motoru (bkz. `build_suggestions`) ayni oneriyi verir.
CALIBRATION_TOLERANCE = 0.20


def _host_ram_report(estimate: dict[str, Any], peak_mb: int | None) -> dict[str, Any] | None:
    """Host RAM tahmini (yalnizca Unsloth) ile isin olculen cgroup tepesi.

    Ikisi de yoksa None. Sapma yalnizca iki sayi da varsa hesaplanir.
    """
    estimated = estimate.get("host_ram_mb")
    if not isinstance(estimated, int | float):
        estimated = None
    if estimated is None and not peak_mb:
        return None
    block: dict[str, Any] = {
        "estimated_mb": None if estimated is None else round(float(estimated)),
        "measured_peak_mb": peak_mb or None,
        "calibrated_from": estimate.get("host_ram_calibrated_from"),
    }
    if estimated and peak_mb:
        block["error_ratio"] = round((peak_mb - float(estimated)) / float(estimated), 4)
        block["error_mb"] = round(peak_mb - float(estimated))
    return block


def calibration_report(
    *,
    estimate: dict[str, Any] | None,
    peak_vram_mb: int | None,
    config: dict[str, Any] | None,
    capacity_mb: int | None = None,
    peak_host_ram_mb: int | None = None,
) -> dict[str, Any]:
    """Tahmin edilen VRAM ile OLCULEN tepe degeri ayni raporda.

    Platform tahmini kosudan once uretiyor (`vram_estimate_json`), tepe
    degeri kosu sirasinda olcuyor (`peak_vram_mb`) ve olcumu bir sonraki
    tahmini kalibre etmek icin taban model profiline geri yaziyordu.
    Dongu calisiyordu ama KAPALI kutuydu: kullanici tahminin tutup
    tutmadigini hicbir yerde goremiyordu.

    Gorulmesi gereken sey su: tahmin dustuyse bir sonraki kosuda daha
    buyuk batch denenebilir; tahmin astiysa yesil bolge yaniltici
    demektir ve OOM riski gercek olandan dusuk gosterilmistir.

    Tahminin hangi KOSULLAR icin yapildigi da ayni raporda durur
    (seq / batch / quantization). Bu ucu olmadan iki kosunun sapmasi
    karsilastirilamaz - farkli seq uzunluklarinda farkli sapma normaldir.
    """
    config = config or {}
    estimate = estimate or {}
    estimated_mb = estimate.get("total_mb")
    conditions = {
        "quantization": config.get("quantization", "none"),
        "optim": config.get("optim"),
        "gradient_checkpointing": config.get("gradient_checkpointing"),
    }
    # Olculmeyen boyut UYDURULMAZ; kayittan cikarilir (bkz.
    # runner._write_back_vram_profile ile ayni kural).
    for config_field, key in (
        ("max_seq_length", "seq_len"),
        ("per_device_batch_size", "batch_size"),
    ):
        value = config.get(config_field)
        if isinstance(value, int) and not isinstance(value, bool):
            conditions[key] = value

    report: dict[str, Any] = {
        "estimated_mb": round(float(estimated_mb))
        if isinstance(estimated_mb, int | float)
        else None,
        "measured_peak_mb": peak_vram_mb,
        "capacity_mb": capacity_mb or estimate.get("capacity_mb"),
        "method": estimate.get("method"),
        "calibrated_from": estimate.get("calibrated_from"),
        "predicted_zone": estimate.get("zone"),
        "conditions": conditions,
        "breakdown": estimate.get("breakdown"),
        "host_ram": _host_ram_report(estimate, peak_host_ram_mb),
    }

    if report["estimated_mb"] is None or not peak_vram_mb:
        # Iki sayidan biri yoksa sapma HESAPLANMAZ. Sifir yazmak
        # "tahmin tam tuttu" demek olurdu.
        report["measured"] = False
        report["reason"] = (
            "Tahmin yok; is bu alan eklenmeden once olusturulmus olabilir."
            if report["estimated_mb"] is None
            else "Tepe VRAM olculemedi; bu host GPU bellegini raporlamiyor olabilir."
        )
        return report

    estimated = float(report["estimated_mb"])
    measured = float(peak_vram_mb)
    error = (measured - estimated) / estimated
    report["measured"] = True
    report["error_ratio"] = round(error, 4)
    report["error_mb"] = round(measured - estimated)
    report["within_tolerance"] = abs(error) <= CALIBRATION_TOLERANCE
    report["direction"] = "under" if error > 0 else ("over" if error < 0 else "exact")

    capacity = report["capacity_mb"]
    if isinstance(capacity, int | float) and capacity:
        report["measured_utilization"] = round(measured / float(capacity), 4)
        report["measured_zone"] = (
            "red"
            if measured > capacity
            else ("yellow" if measured / capacity >= YELLOW_THRESHOLD else "green")
        )
        # Bolge kaymasi sapmanin kendisinden daha onemlidir: yesil
        # gosterilen bir yapilandirma sarida kostuysa kullaniciya
        # verilen guvence yanlisti.
        report["zone_shifted"] = report["measured_zone"] != report.get("predicted_zone")

    if report["within_tolerance"]:
        report["note"] = "Tahmin olculen tepe degerle uyumlu."
    elif report["direction"] == "under":
        report["note"] = (
            "Tahmin OLCULENDEN DUSUKTU: bu yapilandirma icin gosterilen bolge "
            "gercekte olandan iyimserdi. Ayni kosulda batch buyutmeden once "
            "bu sapma dikkate alinmali."
        )
    else:
        report["note"] = (
            "Tahmin OLCULENDEN YUKSEKTI: donanim gereginden fazla dolu gosterildi; "
            "ayni kosulda daha buyuk batch denenebilir."
        )
    return report
