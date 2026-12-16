"""Donanima uygun egitim varsayilanlari ve on-ucus duzeltmeleri (R6).

Iki sorunun tek kaynagi:

1. *Varsayilan ne olmali?* Sablon semasinin varsayilanlari CUDA icin
   yazilmistir (4-bit NF4 + paged optimizer = QLoRA). bitsandbytes olmayan
   bir dugumde (Apple Silicon, CPU) bu varsayilanlar ILK denemede on-ucusu
   dusurur. Varsayilanlar burada dugumun yetenegine gore duzeltilir ve
   nedeni yanitta tasinir.
2. *Bu sorunu hangi config yamasi giderir?* On-ucus mesaji cozumu yazi
   olarak biliyordu ("quantization='none' ve optim='adamw_torch' secin"),
   ama arayuz onu uygulayamiyordu. Yamalar burada YAPISAL olarak uretilir.

Kullanicinin acik secimi sessizce DEGISTIRILMEZ: yama yalnizca onerilir,
uygulamak kullanicinin tikidir. Dugum bilinmiyorsa hicbir varsayilan
degistirilmez (tahminle is reddedilmez, tahminle ayar da degistirilmez).
"""

from __future__ import annotations

import copy
from typing import Any

from app.services import nodes

# bitsandbytes olmayan dugumde kullanilan karsiliklar. "none" + fp32
# durumlu AdamW: bf16 LoRA. Adapter yine bf16/fp16 egitilir.
UNQUANTIZED = "none"
PORTABLE_OPTIMIZER = "adamw_torch"

# Tercih sirasi: bitsandbytes varsa bellek dostu olan once gelir.
_QUANTIZATION_PREFERENCE = ("4bit-nf4", "8bit", UNQUANTIZED)

# LLM sablonlarinin varsayilani (`LlmQuantizationConfig`): on kontrol cozer.
AUTO_QUANTIZATION = "auto"
QLORA = "4bit-nf4"
# `auto`un nedeni (`quantization_auto` bulgusunun `variant`i).
AUTO_FITS = "fits"
AUTO_TOO_LARGE = "too_large"
AUTO_MODEL_REQUIRES = "model_requires"
AUTO_NO_BITSANDBYTES = "no_bitsandbytes"


def auto_quantization_start(supported: list[str], node: Any | None) -> tuple[str, str | None]:
    """`auto`un bellek tahmininden ONCE belli olan kismi: (aday, kesin neden).

    Neden None ise aday bf16 LoRA'dir ve karari VRAM tahmini verir
    (`auto_quantization_finish`). Iki aday da (none, 4bit-nf4) Unsloth'ta
    kosar; arka uc karari adaya gore degismez.
    """
    if not nodes.supports_bitsandbytes(node):
        return UNQUANTIZED, AUTO_NO_BITSANDBYTES
    if supported and not quantization_allowed(UNQUANTIZED, supported):
        for option in _QUANTIZATION_PREFERENCE:
            if quantization_allowed(option, supported):
                return option, AUTO_MODEL_REQUIRES
    return UNQUANTIZED, None


def auto_quantization_finish(zone: str, supported: list[str]) -> tuple[str, str]:
    """bf16 LoRA tahmininin bolgesine gore son secim: sigiyorsa bf16, degilse QLoRA.

    Sari bolge (sigiyor ama sinirda) bf16 kalir: kalite sunulan modelle
    ayni hassasiyettedir; OOM olursa otomatik yeniden deneme batch'i kucultur.
    """
    if zone == "red" and (not supported or quantization_allowed(QLORA, supported)):
        return QLORA, AUTO_TOO_LARGE
    return UNQUANTIZED, AUTO_FITS


def auto_quantization_message(
    reason: str, quantization: str, *, model_name: str, estimate_mb: int | None, capacity_mb: int
) -> str:
    """`quantization_auto` bulgusunun ASCII Turkce cumlesi (arayuz koddan cevirir)."""
    if reason == AUTO_FITS:
        return (
            f"Otomatik secim: bf16 LoRA. Model bf16'ya sigiyor (tahmin {estimate_mb} MB / "
            f"{capacity_mb} MB); sunulan modelle ayni hassasiyette egitilir."
        )
    if reason == AUTO_TOO_LARGE:
        return (
            f"Otomatik secim: QLoRA (4-bit NF4). bf16 LoRA bu kartta sigmiyor (tahmin "
            f"{estimate_mb} MB / {capacity_mb} MB). Adaptor sunumda bf16 tabana takilir; "
            "degerlendirme sunulan hassasiyetle olcer."
        )
    if reason == AUTO_MODEL_REQUIRES:
        return f"Otomatik secim: {quantization}; '{model_name}' yalnizca quantize yuklenebilir."
    return "Otomatik secim: bf16 LoRA; bu makinede bitsandbytes yok."


def is_unquantized(value: str) -> bool:
    """`none`, `none-bf16`, `none-fp16`, `none-fp32` -> "quantization yok"."""
    return value == UNQUANTIZED or value.startswith("none-")


def quantization_allowed(quantization: str, supported: list[str]) -> bool:
    """Katalogdaki iki kelime dagarcigini (`none` / `none-bf16`) denk sayar."""
    if quantization in supported:
        return True
    if is_unquantized(quantization):
        return any(is_unquantized(value) for value in supported)
    return False


def _field_default(config_model: Any, name: str) -> Any:
    field = getattr(config_model, "model_fields", {}).get(name)
    if field is None:
        return None
    return field.default


def enum_options(config_model: Any, name: str) -> list[str]:
    """Bir Literal alanin secenekleri (JSON semasindan okunur)."""
    schema = config_model.model_json_schema()
    prop = (schema.get("properties") or {}).get(name) or {}
    options = prop.get("enum")
    if isinstance(options, list):
        return [str(option) for option in options]
    return []


def hardware_defaults(spec: Any, node: Any | None) -> dict[str, Any]:
    """Sablon varsayilanlarinin bu dugumde degismesi gereken kismi.

    Donus: `{}` (degisiklik yok / dugum bilinmiyor) ya da
    `{"overrides": {...}, "backend": ..., "gpu_model": ..., "message": ...}`.
    """
    if node is None or nodes.supports_bitsandbytes(node):
        return {}
    config_model = spec.config_model
    overrides: dict[str, Any] = {}
    quantization = _field_default(config_model, "quantization")
    # `auto` de buraya girer: bitsandbytes'siz dugumde zaten bf16'ya cozulur;
    # form bunu "Otomatik" yerine dogrudan gostersin.
    if (
        quantization is not None
        and (
            str(quantization) in nodes.BITSANDBYTES_QUANTIZATIONS
            or quantization == AUTO_QUANTIZATION
        )
        and UNQUANTIZED in enum_options(config_model, "quantization")
    ):
        overrides["quantization"] = UNQUANTIZED
    optimizer = _field_default(config_model, "optim")
    if (
        optimizer is not None
        and nodes.needs_bitsandbytes({"optim": optimizer})
        and PORTABLE_OPTIMIZER in enum_options(config_model, "optim")
    ):
        overrides["optim"] = PORTABLE_OPTIMIZER
    if not overrides:
        return {}
    backend = str(getattr(node, "backend", "") or "")
    gpu_model = getattr(node, "gpu_model", None)
    return {
        "overrides": overrides,
        "backend": backend,
        "gpu_model": gpu_model,
        "message": (
            f"Bu makinede '{backend}' arka ucu var"
            + (f" ({gpu_model})" if gpu_model else "")
            + "; bitsandbytes CUDA gerektirir. 4-bit/8-bit quantization ve paged "
            "optimizer yerine bf16 LoRA varsayilan secildi."
        ),
    }


def fill_hardware_defaults(
    spec: Any, raw_config: dict[str, Any], node: Any | None
) -> dict[str, Any]:
    """Istemcinin GONDERMEDIGI alanlari dugume uygun varsayilanla doldurur.

    `/templates` bu makine icin duzeltilmis varsayilanlari gosterir; ama
    eksik config ile gelen bir API istemcisi (ornegin "Kodu al" ciktisi)
    sema varsayilanini (4-bit NF4) aliyordu ve bitsandbytes olmayan dugumde
    on-ucustan dusuyordu. Ayni istek iki farkli varsayilan gormemeli.
    Gonderilen alan - acik secim - DEGISTIRILMEZ.
    """
    overrides = hardware_defaults(spec, node).get("overrides") or {}
    missing = {key: value for key, value in overrides.items() if key not in raw_config}
    if not missing:
        return raw_config
    return {**missing, **raw_config}


def apply_schema_defaults(schema: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Sema kopyasinin `default` degerlerini yamalar; girdi degismez."""
    if not overrides:
        return schema
    patched = copy.deepcopy(schema)
    properties = patched.get("properties") or {}
    for key, value in overrides.items():
        if key in properties:
            properties[key]["default"] = value
    return patched


# --- On-ucus duzeltmeleri -------------------------------------------------


def bitsandbytes_fix(
    fields: list[str], supported_quantizations: list[str]
) -> dict[str, Any] | None:
    """bitsandbytes gerektiren alanlari tasinabilir karsiliklarina ceker.

    Model yalnizca 4-bit/8-bit destekliyorsa (or. 7B yalnizca NF4 ile
    kataloglanmis) config degistirerek cozum YOKTUR: daha kucuk bir model
    secmek gerekir. Bu durumda yama uretilmez; yanlis bir "Uygula"
    dugmesi kullaniciyi ikinci bir hataya goturur.
    """
    fix: dict[str, Any] = {}
    if "quantization" in fields:
        if supported_quantizations and not any(
            is_unquantized(value) for value in supported_quantizations
        ):
            return None
        fix["quantization"] = UNQUANTIZED
    if "optim" in fields:
        fix["optim"] = PORTABLE_OPTIMIZER
    return fix or None


def quantization_fix(
    *,
    template_options: list[str],
    supported: list[str],
    node: Any | None,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    """Model tarafindan desteklenen VE bu dugumde calisan ilk quantization."""
    bnb_ok = nodes.supports_bitsandbytes(node)
    for candidate in _QUANTIZATION_PREFERENCE:
        if candidate not in template_options:
            continue
        if not quantization_allowed(candidate, supported):
            continue
        if not bnb_ok and candidate in nodes.BITSANDBYTES_QUANTIZATIONS:
            continue
        fix: dict[str, Any] = {"quantization": candidate}
        # Tasinabilir quantization'a gecerken paged optimizer da birakilir;
        # aksi halde yama ikinci bir hata uretirdi.
        if not bnb_ok and nodes.needs_bitsandbytes({"optim": config.get("optim")}):
            fix["optim"] = PORTABLE_OPTIMIZER
        return fix
    return None


def usable_suggestions(
    suggestions: list[dict[str, Any]],
    *,
    config_fields: set[str],
    node: Any | None,
    supported_quantizations: list[str],
) -> list[dict[str, Any]]:
    """VRAM onerilerinden bu sablon ve bu dugumde UYGULANABILIR olanlar.

    Oneri motoru donanimi bilmez: Apple Silicon'da "4-bit NF4'e gecin"
    onerisi uygulanirsa on-ucus bitsandbytes hatasi verir; sablonda
    olmayan bir alana (or. siniflandirma sablonunda `optim`) yazilan
    deger ise config'i gecersiz kilar. Bilgi amacli oneriler (alan yok,
    or. "daha kucuk model secin") korunur.
    """
    bnb_ok = nodes.supports_bitsandbytes(node)
    kept: list[dict[str, Any]] = []
    for suggestion in suggestions:
        field = suggestion.get("field")
        value = suggestion.get("value")
        if field and value is not None:
            if field not in config_fields:
                continue
            if not bnb_ok and nodes.needs_bitsandbytes({str(field): value}):
                continue
            if (
                field == "quantization"
                and supported_quantizations
                and not quantization_allowed(str(value), supported_quantizations)
            ):
                continue
        kept.append(suggestion)
    return kept


def suggestion_fix(
    suggestions: list[dict[str, Any]],
    config: dict[str, Any],
    config_fields: set[str],
) -> dict[str, Any] | None:
    """Ilk uygulanabilir oneriyi config yamasina cevirir.

    `reduce_batch` tek alanla ifade edilemez: batch 1'e inerken birikim
    ayni oranda artmazsa efektif batch (ve dolayisiyla ogrenme dinamigi)
    sessizce degisir.
    """
    for suggestion in suggestions:
        field = suggestion.get("field")
        value = suggestion.get("value")
        if not field or value is None or field not in config_fields:
            continue
        if suggestion.get("code") == "reduce_batch":
            batch = int(config.get("per_device_batch_size") or 1)
            fix: dict[str, Any] = {"per_device_batch_size": 1}
            if "gradient_accumulation_steps" in config_fields:
                accumulation = int(config.get("gradient_accumulation_steps") or 1)
                fix["gradient_accumulation_steps"] = min(64, accumulation * batch)
            return fix
        return {str(field): value}
    return None
