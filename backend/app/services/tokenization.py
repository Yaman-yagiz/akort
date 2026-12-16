"""Tokenizasyon ve label-mask onizlemesi (Bolum 7.3b).

Egitim baslatilmadan once secilen dataset'ten ornekler icin:
  - uygulanmis chat template'in ham metni,
  - tokenize edilmis girdi (token id + decode edilmis parcalar),
  - hangi token'larin loss'a dahil oldugu (label mask).

Bu onizleme onaylanmadan job kuyruga GIRMEZ. SFT'de en sik yapilan
hatalarin cogunu bu tek ekran onler.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.errors import ValidationError
from app.core.logging import get_logger
from app.services.credentials import get_hf_token

log = get_logger(__name__)

MAX_PREVIEW_TOKENS = 2048

# Onizlemeye ULASABILEN her veri seti formati burada siniflandirilmak
# zorundadir. Siniflandirma, o formatin egitim betiginde GERCEKTEN nasil
# islendigini yansitir:
#
#   chat       -> tokenizer.apply_chat_template ile render edilir
#   plain      -> ham metin; sohbet sablonu YOKTUR, tum token'lar loss'a girer
#   completion -> istem + tamamlama duz birlestirilir; istem maskelenir
#
# Bir sablon `requires_tokenization_preview=True` ile yeni bir format kabul
# ederse ve buraya yazilmazsa, `assert_previewable` NEDENIYLE birlikte
# reddeder. Eskiden boyle bir format sessizce bos mesaj listesi uretiyor ve
# `apply_chat_template([])` IndexError ile 500 donuyordu.
CHAT_FORMATS = frozenset({"instruction", "messages", "sharegpt"})
PLAIN_FORMATS = frozenset({"raw-text"})
COMPLETION_FORMATS = frozenset({"preference"})
PREVIEWABLE_FORMATS = CHAT_FORMATS | PLAIN_FORMATS | COMPLETION_FORMATS


def assert_previewable(dataset_format: str) -> None:
    """Bu format icin onizleme uretilebilir mi? Degilse NEDENINI soyler."""
    if dataset_format not in PREVIEWABLE_FORMATS:
        raise ValidationError(
            (
                f"'{dataset_format}' formati icin tokenizasyon onizlemesi "
                "tanimli degil. Onizleme, egitim betiginin veriyi nasil "
                "isledigini gostermek zorundadir; tanimsiz bir format icin "
                "uretilen cikti yaniltici olurdu."
            ),
            code="preview_format_unsupported",
            detail={
                "dataset_format": dataset_format,
                "supported": sorted(PREVIEWABLE_FORMATS),
            },
        )


@dataclass(slots=True)
class TokenView:
    index: int
    id: int
    text: str
    in_loss: bool
    is_special: bool = False


@dataclass(slots=True)
class SamplePreview:
    source_index: int
    rendered_text: str
    token_count: int
    loss_token_count: int
    truncated: bool
    tokens: list[TokenView] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_index": self.source_index,
            "rendered_text": self.rendered_text,
            "token_count": self.token_count,
            "loss_token_count": self.loss_token_count,
            "loss_ratio": round(self.loss_token_count / max(1, self.token_count), 4),
            "truncated": self.truncated,
            "messages": self.messages,
            "warnings": self.warnings,
            "tokens": [
                {
                    "index": t.index,
                    "id": t.id,
                    "text": t.text,
                    "in_loss": t.in_loss,
                    "is_special": t.is_special,
                }
                for t in self.tokens
            ],
        }


@dataclass(slots=True)
class TokenizationPreview:
    base_model: str
    chat_template_source: str
    pad_token: str | None
    eos_token: str | None
    bos_token: str | None
    padding_side: str
    vocab_size: int
    max_seq_length: int
    train_on_completions_only: bool
    samples: list[SamplePreview] = field(default_factory=list)
    length_stats: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    # Kullanicinin onayladigi onizlemeyi baglayan parmak izi.
    fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "chat_template_source": self.chat_template_source,
            "pad_token": self.pad_token,
            "eos_token": self.eos_token,
            "bos_token": self.bos_token,
            "padding_side": self.padding_side,
            "vocab_size": self.vocab_size,
            "max_seq_length": self.max_seq_length,
            "train_on_completions_only": self.train_on_completions_only,
            "samples": [s.to_dict() for s in self.samples],
            "length_stats": self.length_stats,
            "warnings": self.warnings,
            "fingerprint": self.fingerprint,
        }


@lru_cache(maxsize=8)
def _load_tokenizer(model_ref: str, token: str | None = None, revision: str = "main") -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_ref,
        revision=revision,
        token=token or None,
        # HF_HOME/hub: is konteynerlerinin ve egress kapisinin baktigi yer.
        cache_dir=str(Path(settings.hf_home) / "hub"),
        trust_remote_code=False,
    )


async def load_tokenizer(model_ref: str) -> Any:
    # Token arayuzden girilmis olabilir; onbellek anahtarinin parcasidir,
    # boylece token degisince kapali depolar yeniden denenir.
    token = await get_hf_token()
    try:
        return await asyncio.to_thread(_load_tokenizer, model_ref, token)
    except Exception as exc:
        raise ValidationError(
            (
                f"Tokenizer yuklenemedi: {model_ref}. Model kapali bir depo olabilir "
                "veya Hugging Face token'i tanimli olmayabilir "
                "(Ayarlar > Kimlik bilgileri)."
            ),
            code="tokenizer_load_failed",
            detail={"model": model_ref, "error": str(exc)[:400]},
        ) from exc


def data_text(messages: list[dict[str, str]]) -> str:
    """Mesajlarda VERI SATIRINDAN gelen metin; bos icerik kontrolu buna bakar.

    Sohbet sablonu icerik olmasa da yapisal token'lar uretir (rol
    basliklari, `<|im_end|>`). Bu yuzden "loss token'i var mi" kontrolu
    bos icerigi YAKALAMAZ; icerigin kendisine bakmak gerekir. Sistem istemi
    sayilmaz: sabittir, satirdan metin geldigini gostermez. Eskiden
    sayiliyordu; sistem istemi ayarliyken alanlari uyusmayan veri seti
    `empty_content` uyarisi almiyordu.
    """
    return " ".join(
        (message.get("content") or "").strip()
        for message in messages
        if message.get("role") != "system"
    ).strip()


def lengths_are_uniform(lengths: list[int], *, minimum_samples: int = 6) -> bool:
    """Tum orneklerin token sayisi ayni mi?

    Dogal metinde beklenmez; genellikle icerigin hic gelmedigini ve
    yalnizca sablon iskeletinin sayildigini gosterir.
    """
    return len(lengths) >= minimum_samples and min(lengths) == max(lengths)


def build_messages(
    row: dict[str, Any], dataset_format: str, system_prompt: str | None
) -> list[dict[str, str]]:
    """Bir veri satirini sohbet mesajlarina donusturur (Bolum 6.3)."""
    messages: list[dict[str, str]] = []
    if dataset_format == "instruction":
        # Satirin kendi `system` alani once gelir (egitim betigiyle ayni kural).
        system = str(row.get("system") or "").strip() or system_prompt
        if system:
            messages.append({"role": "system", "content": system})
        user_content = str(row.get("instruction", "")).strip()
        extra = row.get("input")
        if extra:
            user_content = f"{user_content}\n\n{str(extra).strip()}"
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": str(row.get("output", "")).strip()})
        return messages

    raw = row.get("messages") or row.get("conversations") or []
    for item in raw:
        if "role" in item:
            messages.append({"role": str(item["role"]), "content": str(item.get("content", ""))})
        else:
            mapping = {
                "human": "user",
                "gpt": "assistant",
                "system": "system",
                "tool": "tool",
                "function": "tool",
            }
            messages.append(
                {
                    "role": mapping.get(str(item.get("from")), "user"),
                    "content": str(item.get("value", "")),
                }
            )
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


def _render(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
    custom_template: str | None = None,
) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if custom_template:
        kwargs["chat_template"] = custom_template
    rendered = tokenizer.apply_chat_template(messages, **kwargs)
    return rendered if isinstance(rendered, str) else str(rendered)


def _encode(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def compute_label_mask(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    train_on_completions_only: bool,
    custom_template: str | None,
) -> tuple[list[int], list[bool], str]:
    """(token_ids, loss_mask, rendered_text) dondurur.

    Cok donuslu konusmalarda HER assistant donusunun token'lari loss'a dahil
    edilir; kullanici/system donusleri maskelenir.
    """

    full_text = _render(tokenizer, messages, custom_template=custom_template)
    full_ids = _encode(tokenizer, full_text)

    if not train_on_completions_only:
        return full_ids, [True] * len(full_ids), full_text

    mask = [False] * len(full_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix_text = _render(
            tokenizer,
            messages[:index],
            add_generation_prompt=True,
            custom_template=custom_template,
        )
        upto_text = _render(tokenizer, messages[: index + 1], custom_template=custom_template)
        start = len(_encode(tokenizer, prefix_text))
        end = len(_encode(tokenizer, upto_text))
        for position in range(start, min(end, len(mask))):
            mask[position] = True
    return full_ids, mask, full_text


@dataclass(slots=True)
class RenderedSample:
    """Bir veri satirinin egitime giren hali.

    `text` gercekten tokenize edilen metin, `mask` her token'in loss'a girip
    girmedigi. Sohbet olmayan formatlarda `messages` bostur; arayuz zaten
    `rendered_text` ve token maskesini gosterir.
    """

    text: str
    token_ids: list[int]
    mask: list[bool]
    messages: list[dict[str, str]]
    content: str
    warnings: list[dict[str, Any]] = field(default_factory=list)


def _render_plain(tokenizer: Any, row: dict[str, Any], *, append_eos: bool) -> RenderedSample:
    """raw-text: devam egitimi (CPT).

    `training/llm_continued_pretrain/train.py` ile birebir ayni: `text`
    alani okunur, `append_eos` ise eos eklenir, `add_special_tokens=False`
    ile tokenize edilir. Betigin collator'i (`CausalLmCollator`) etiketleri
    dikkat maskesinden kurar: eklenen EOS dahil TUM token'lar loss'a girer,
    yalnizca dolgu maskelenir. (Eskiden `DataCollatorForLanguageModeling`
    pad = eos oldugunda EOS'u da maskeliyordu - S7.)
    """
    content = str(row.get("text", "") or "")
    text = content
    eos = getattr(tokenizer, "eos_token", None)
    if append_eos and eos:
        text = f"{text}{eos}"
    token_ids = _encode(tokenizer, text)
    return RenderedSample(
        text=text,
        token_ids=token_ids,
        mask=[True] * len(token_ids),
        messages=[],
        content=content,
    )


def _render_completion(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    system_prompt: str | None,
    custom_template: str | None = None,
) -> RenderedSample:
    """preference: tercih optimizasyonu (ORPO/DPO/KTO).

    `training/llm_orpo_lora/train.py` ile birebir ayni kural:

      - Tokenizer'in (ya da ozel) sohbet sablonu VARSA satirlar mesaj
        olarak verilir ve TRL istemi `add_generation_prompt=True` ile,
        tamamlamayi "istem + yanit" render'inin istemden sonraki kismi
        olarak uretir (`trl.data_utils.apply_chat_template`).
      - Sablon YOKSA istem ve tamamlama duz metindir; sistem metni istemin
        basina iki satir sonuyla eklenir.

    Eskiden egitim her zaman duz metin kullaniyordu ve onizleme de oyle
    gosteriyordu; ornekleyici ise sohbet sablonunu kullaniyordu (S5).

    Gosterilen dizi (istem + secilen); reddedilen yanit ayni istem maskesiyle
    ayrica tokenize edilir ve token sayisi uyari olarak bildirilir.
    """
    raw_prompt = str(row.get("prompt", "") or "").strip()
    system = row.get("system") or system_prompt
    raw_chosen = str(row.get("chosen", "") or "").strip()
    raw_rejected = str(row.get("rejected", "") or "").strip()
    template = custom_template or getattr(tokenizer, "chat_template", None)
    if template:
        kwargs: dict[str, Any] = {"tokenize": False}
        if custom_template:
            kwargs["chat_template"] = custom_template
        messages = [{"role": "system", "content": str(system)}] if system else []
        messages.append({"role": "user", "content": raw_prompt})
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **kwargs)
        chosen_full = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": raw_chosen}], **kwargs
        )
        rejected_full = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": raw_rejected}], **kwargs
        )
        chosen = chosen_full[len(prompt) :]
        rejected = rejected_full[len(prompt) :]
    else:
        prompt = raw_prompt
        if system:
            prompt = f"{str(system).strip()}\n\n{prompt}"
        chosen = raw_chosen
        rejected = raw_rejected

    prompt_ids = _encode(tokenizer, prompt)
    chosen_ids = _encode(tokenizer, chosen)
    token_ids = [*prompt_ids, *chosen_ids]
    # Istem HER ZAMAN maskelidir: tercih optimizasyonunda loss yalnizca
    # tamamlama uzerinden hesaplanir, bu ayar kullanicinin secimi degildir.
    mask = [False] * len(prompt_ids) + [True] * len(chosen_ids)

    rejected_tokens = len(_encode(tokenizer, rejected))
    warnings: list[dict[str, Any]] = [
        {
            "code": "preference_pair_preview",
            "message": (
                "Gosterilen dizi: istem + secilen yanit. Reddedilen yanit "
                f"({rejected_tokens} token) ayni istem "
                "maskesiyle ayrica tokenize edilir. Istem her zaman maskelidir."
            ),
            # Arayuz uyariyi kendi dilinde kurar; sayi olmadan Ingilizce arayuz
            # sunucunun Turkce metnini gosteriyordu.
            "detail": {"rejected_tokens": rejected_tokens},
        }
    ]
    if not rejected:
        warnings.append(
            {
                "code": "missing_rejected",
                "message": "Bu satirda 'rejected' alani bos; tercih cifti eksik.",
            }
        )

    return RenderedSample(
        text=f"{prompt}{chosen}",
        token_ids=token_ids,
        mask=mask,
        messages=[],
        # Bos kontrolu veriye bakar: sablonlu istem rol basliklari tasir ve
        # satir bos olsa da bos gorunmez; sistem metni de satirdan gelmez.
        content=f"{raw_prompt} {raw_chosen}".strip(),
        warnings=warnings,
    )


def render_row(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    dataset_format: str,
    system_prompt: str | None,
    train_on_completions_only: bool,
    custom_template: str | None,
    append_eos: bool,
) -> RenderedSample:
    """Bir satiri, formatinin egitim betigindeki islenisine gore render eder."""
    assert_previewable(dataset_format)

    if dataset_format in PLAIN_FORMATS:
        return _render_plain(tokenizer, row, append_eos=append_eos)

    if dataset_format in COMPLETION_FORMATS:
        return _render_completion(
            tokenizer, row, system_prompt=system_prompt, custom_template=custom_template
        )

    messages = build_messages(row, dataset_format, system_prompt)
    token_ids, mask, text = compute_label_mask(
        tokenizer,
        messages,
        train_on_completions_only=train_on_completions_only,
        custom_template=custom_template,
    )
    content = data_text(messages)
    return RenderedSample(
        text=text,
        token_ids=token_ids,
        mask=mask,
        messages=messages,
        content=content,
    )


def _fingerprint(payload: dict[str, Any]) -> str:
    import json

    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Onizlemenin ciktisini belirleyen konfigurasyon alanlari. Onizleme bu
# alanlarla (ve veri seti versiyonu + taban modelle) uretildiyse onay
# gecerlidir. `max_seq_length` BILEREK disarida: yalnizca kesme noktasini
# degistirir (render ve label maskesi ayni kalir) ve taramalar tam da bu
# alani dener; her deger icin ayri onizleme istemek taramayi imkansiz kilardi.
PREVIEW_BINDING_FIELDS = (
    "dataset_format",
    "chat_template_source",
    "custom_chat_template",
    "system_prompt",
    "train_on_completions_only",
    "pad_token",
    "eos_token",
    "padding_side",
    "append_eos",
    "packing",
)


def preview_binding(
    *,
    template_key: str,
    dataset_version_id: Any,
    base_model_id: Any,
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "template": template_key,
        "dataset_version_id": str(dataset_version_id) if dataset_version_id else None,
        "base_model_id": str(base_model_id) if base_model_id else None,
        "config": {name: config.get(name) for name in PREVIEW_BINDING_FIELDS if name in config},
    }


def preview_fingerprint(
    *,
    template_key: str,
    dataset_version_id: Any,
    base_model_id: Any,
    config: dict[str, Any],
) -> str:
    """Onizleme onayinin SUNUCU tarafindan dogrulanabilir kimligi.

    Eskiden parmak izi yalnizca istemciye donuyordu; `POST /training/jobs`
    herhangi bir dizeyi ("bogus") onay sayiyordu - "onizleme zorunlu"
    kurali yalnizca arayuzdeydi (BUG-5).

    Parmak izi, onizlemeyi belirleyen girdilerin (sablon, veri seti
    versiyonu, taban model, render ayarlari) sunucu sirriyla imzalanmis
    ozetidir. Durum tutulmaz: is olusturulurken ayni girdilerden yeniden
    hesaplanir ve karsilastirilir. Sirri bilmeyen istemci uretemez;
    baska bir veri seti ya da ayar icin alinmis onay gecmez.
    """
    import hmac
    import json

    from app.core.config import settings

    canonical = json.dumps(
        preview_binding(
            template_key=template_key,
            dataset_version_id=dataset_version_id,
            base_model_id=base_model_id,
            config=config,
        ),
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    from app.core.crypto import hkdf

    # Oturum imzasindan ayri alt anahtar; onizleme onayi kisa omurludur,
    # anahtar degisince kullanici onizlemeyi yeniden onaylar.
    key = hkdf(
        settings.secret_key.get_secret_value().encode("utf-8"), b"mtp.tokenization-preview.v1"
    )
    return hmac.new(key, f"tokenization-preview:{canonical}".encode(), "sha256").hexdigest()


def assert_preview_fingerprint(
    fingerprint: str,
    *,
    template_key: str,
    dataset_version_id: Any,
    base_model_id: Any,
    config: dict[str, Any],
) -> None:
    """Parmak izi bu is icin gercekten uretilmis bir onizlemeden mi geliyor."""
    import hmac

    from app.core.errors import PreconditionError

    expected = preview_fingerprint(
        template_key=template_key,
        dataset_version_id=dataset_version_id,
        base_model_id=base_model_id,
        config=config,
    )
    if not hmac.compare_digest(expected, (fingerprint or "").strip()):
        raise PreconditionError(
            (
                "Tokenizasyon onizlemesi onayi bu is icin gecerli degil: ya "
                "onizleme hic calistirilmadi ya da onizlemeden sonra veri seti, "
                "taban model veya sohbet sablonu/format ayarlari degisti. "
                "Onizlemeyi yeniden calistirip onaylayin."
            ),
            code="tokenization_preview_invalid",
            detail={"bound_fields": list(PREVIEW_BINDING_FIELDS)},
        )


async def build_preview(
    *,
    model_ref: str,
    rows: list[dict[str, Any]],
    dataset_format: str,
    max_seq_length: int,
    chat_template_source: str,
    custom_chat_template: str | None,
    system_prompt: str | None,
    train_on_completions_only: bool,
    pad_token: str | None,
    eos_token: str | None,
    padding_side: str,
    sample_count: int = 3,
    all_rows_for_stats: list[dict[str, Any]] | None = None,
    append_eos: bool = True,
    packing: bool = False,
) -> TokenizationPreview:
    # Format siniflandirilmamissa BURADA durulur: asagidaki her adim
    # formatin nasil render edildigini bilmek zorundadir.
    assert_previewable(dataset_format)
    tokenizer = await load_tokenizer(model_ref)
    is_chat = dataset_format in CHAT_FORMATS

    template_override: str | None = None
    if chat_template_source == "custom":
        template_override = custom_chat_template

    warnings: list[dict[str, Any]] = []
    # Sohbet sablonu YALNIZCA sohbet formatlarinda gerekir. Devam egitimi
    # (raw-text) ve tercih optimizasyonu (preference) sablonu hic kullanmaz;
    # bu kontrol oralarda gecerli bir taban modeli bosuna reddederdi.
    if is_chat and getattr(tokenizer, "chat_template", None) is None and not template_override:
        raise ValidationError(
            (
                "Secilen taban modelin chat template'i yok. "
                "chat_template_source='custom' secip bir template girin."
            ),
            code="missing_chat_template",
            detail={"model": model_ref},
        )

    effective_pad = pad_token or tokenizer.pad_token or tokenizer.eos_token
    effective_eos = eos_token or tokenizer.eos_token
    if tokenizer.pad_token is None and not pad_token:
        warnings.append(
            {
                "code": "pad_token_defaulted",
                "message": (
                    f"Tokenizer'da pad_token yok; eos_token ('{effective_eos}') "
                    "pad olarak kullanilacak."
                ),
            }
        )

    samples: list[SamplePreview] = []
    for position, row in enumerate(rows[:sample_count]):
        sample = render_row(
            tokenizer,
            row,
            dataset_format=dataset_format,
            system_prompt=system_prompt,
            train_on_completions_only=train_on_completions_only,
            custom_template=template_override,
            append_eos=append_eos,
        )
        messages, token_ids, mask, rendered = (
            sample.messages,
            sample.token_ids,
            sample.mask,
            sample.text,
        )
        truncated = len(token_ids) > max_seq_length
        visible = token_ids[: min(len(token_ids), MAX_PREVIEW_TOKENS)]
        special_ids = set(tokenizer.all_special_ids or [])
        tokens = [
            TokenView(
                index=i,
                id=int(token_id),
                text=tokenizer.decode([token_id], skip_special_tokens=False),
                in_loss=bool(mask[i]) and i < max_seq_length,
                is_special=int(token_id) in special_ids,
            )
            for i, token_id in enumerate(visible)
        ]
        sample_warnings: list[dict[str, Any]] = list(sample.warnings)
        # Mesaj icerigi bos: satirlar var ama beklenen alanlar bulunamamis.
        # Bu durumda sablon yine de yapisal token'lari uretir (rol basliklari,
        # `<|im_end|>`), yani `loss_tokens > 0` olur ve "hic loss yok"
        # kontrolu bu hatayi YAKALAMAZ. Cikti gecerli gorunur ama model
        # bos bir cevabi ezberlemekten baska bir sey ogrenmez.
        # Sohbet olmayan formatlarda `messages` bostur; bosluk kontrolu
        # render edilen icerigin kendisine bakar.
        if not sample.content.strip():
            sample_warnings.append(
                {
                    "code": "empty_content",
                    "message": (
                        "Bu satirdan metin cikarilamadi; mesaj icerigi bos. "
                        "Veri setinin alan adlari secilen formatla uyusmuyor olabilir."
                    ),
                }
            )
        loss_tokens = sum(1 for i, flag in enumerate(mask) if flag and i < max_seq_length)
        if loss_tokens == 0:
            sample_warnings.append(
                {
                    "code": "no_loss_tokens",
                    "message": (
                        "Bu ornekte loss'a dahil edilen hicbir token yok. "
                        "max_seq_length cok kisa veya template uyumsuz olabilir."
                    ),
                }
            )
        if truncated:
            sample_warnings.append(
                {
                    "code": "sample_truncated",
                    "message": (
                        f"Ornek {len(token_ids)} token; max_seq_length "
                        f"({max_seq_length}) sonrasi kesilecek."
                    ),
                }
            )
        samples.append(
            SamplePreview(
                source_index=position,
                rendered_text=rendered,
                token_count=len(token_ids),
                loss_token_count=loss_tokens,
                truncated=truncated,
                tokens=tokens,
                messages=messages,
                warnings=sample_warnings,
            )
        )

    # Tum veri seti uzerinde uzunluk dagilimi (Bolum 6.3).
    stats_rows = all_rows_for_stats if all_rows_for_stats is not None else rows
    lengths: list[int] = []
    # Cevabi `max_seq_length`te TAMAMEN kesilen satirlar: kayba giren tek token
    # kalmaz (0/0 = NaN). Egitim betigi bunlari cikarir; cogunluktaysa durur.
    no_loss = 0
    for row in stats_rows[:2000]:
        rendered_row = render_row(
            tokenizer,
            row,
            dataset_format=dataset_format,
            system_prompt=system_prompt,
            train_on_completions_only=train_on_completions_only,
            custom_template=template_override,
            append_eos=append_eos,
        )
        lengths.append(len(rendered_row.token_ids))
        if train_on_completions_only and is_chat and not any(rendered_row.mask[:max_seq_length]):
            no_loss += 1

    over_limit = sum(1 for n in lengths if n > max_seq_length)
    ordered = sorted(lengths)

    def _pct(p: int) -> int:
        if not ordered:
            return 0
        index = min(len(ordered) - 1, max(0, int(p / 100 * len(ordered)) - 1))
        return ordered[index]

    length_stats: dict[str, Any] = {
        "sampled_rows": len(lengths),
        "min": min(lengths) if lengths else 0,
        "max": max(lengths) if lengths else 0,
        "mean": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "p50": _pct(50),
        "p90": _pct(90),
        "p95": _pct(95),
        "p99": _pct(99),
        "over_max_seq_length_count": over_limit,
        "over_max_seq_length_ratio": round(over_limit / max(1, len(lengths)), 4),
        "no_loss_count": no_loss,
        "no_loss_ratio": round(no_loss / max(1, len(lengths)), 4),
        "histogram": _token_histogram(lengths),
    }
    if no_loss:
        warnings.append(
            {
                "code": "completions_truncated",
                "message": (
                    f"Incelenen {len(lengths)} satirin {no_loss} tanesinde cevap "
                    f"max_seq_length ({max_seq_length}) sinirinda tamamen kesiliyor; bu "
                    "satirlar egitimden cikarilir. Oran %50'yi asarsa egitim baslamaz."
                ),
                "detail": {
                    "rows": no_loss,
                    "sampled": len(lengths),
                    "ratio": round(no_loss / max(1, len(lengths)), 4),
                    "max_seq_length": max_seq_length,
                },
            }
        )
    if dataset_format in PLAIN_FORMATS:
        warnings.append(
            {
                "code": "all_tokens_in_loss",
                "message": (
                    "Devam egitiminde sohbet sablonu yoktur ve TUM token'lar "
                    "loss'a girer; maskeleme uygulanmaz."
                ),
            }
        )
        if packing:
            warnings.append(
                {
                    "code": "packing_enabled",
                    "message": (
                        f"`packing` acik: egitimde belgeler birlestirilip "
                        f"{max_seq_length} token'lik bloklara bolunur. Asagidaki "
                        "uzunluklar BELGE basinadir, blok basina degil; "
                        "kesilme uyarilari bu nedenle gecerli olmayabilir."
                    ),
                }
            )

    empty_samples = sum(
        1
        for sample in samples
        if any(warning["code"] == "empty_content" for warning in sample.warnings)
    )
    if empty_samples:
        warnings.append(
            {
                "code": "empty_content_samples",
                "message": (
                    f"Gosterilen {len(samples)} ornegin {empty_samples} tanesinde metin yok. "
                    "Veri seti formati ile sablonun bekledigi alanlar uyusmuyor olabilir."
                ),
            }
        )
    # Tum orneklerin token sayisi ayni olmasi dogal metinde beklenmez;
    # genellikle icerigin hic gelmedigini ve yalnizca sablon iskeletinin
    # sayildigini gosterir.
    if lengths_are_uniform(lengths):
        warnings.append(
            {
                "code": "uniform_token_length",
                "message": (
                    f"Tum orneklerin uzunlugu ayni ({length_stats['min']} token). "
                    "Dogal metinde bu beklenmez; icerik gelmiyor olabilir."
                ),
            }
        )
    if length_stats["over_max_seq_length_ratio"] > 0.1:
        warnings.append(
            {
                "code": "many_truncated_samples",
                "message": (
                    f"Orneklerin %{length_stats['over_max_seq_length_ratio'] * 100:.1f}'i "
                    f"max_seq_length ({max_seq_length}) uzerinde ve kesilecek."
                ),
            }
        )

    preview = TokenizationPreview(
        base_model=model_ref,
        chat_template_source=chat_template_source,
        pad_token=effective_pad,
        eos_token=effective_eos,
        bos_token=getattr(tokenizer, "bos_token", None),
        padding_side=padding_side,
        vocab_size=int(getattr(tokenizer, "vocab_size", 0) or 0),
        max_seq_length=max_seq_length,
        train_on_completions_only=train_on_completions_only,
        samples=samples,
        length_stats=length_stats,
        warnings=warnings,
    )
    preview.fingerprint = _fingerprint(
        {
            "model": model_ref,
            "format": dataset_format,
            "template": chat_template_source,
            "custom": custom_chat_template,
            "system": system_prompt,
            "completions_only": train_on_completions_only,
            "max_seq": max_seq_length,
            "samples": [s.rendered_text for s in samples],
        }
    )
    return preview


def _token_histogram(lengths: list[int], bins: int = 14) -> list[dict[str, Any]]:
    if not lengths:
        return []
    low, high = min(lengths), max(lengths)
    if low == high:
        return [{"from": low, "to": high, "count": len(lengths)}]
    width = (high - low) / bins
    counts = [0] * bins
    for value in lengths:
        counts[min(bins - 1, int((value - low) / width))] += 1
    return [
        {
            "from": int(low + i * width),
            "to": int(low + (i + 1) * width),
            "count": counts[i],
        }
        for i in range(bins)
    ]
