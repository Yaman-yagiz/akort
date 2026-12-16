"""Hugging Face Hub'dan taban model katalogu icin metadata cekme.

Neden var: kapasite hesaplayici ve on-ucus kontrolu modelin MIMARISINI
bilmek zorunda (`hidden_size`, `num_layers`, KV kafa sayisi, `vocab_size`).
Katalogda yalnizca bir repo adi tutmak yetmez; o alanlar olmadan VRAM
tahmini uretilemez. Bunlarin hepsi repodaki `config.json` icindedir ve
AGIRLIKLAR INDIRILMEDEN okunabilir (birkac KB).

Guvenlik sinirlari:
  - Repo kimligi bir KOMUT DEGIL, veridir. Egitim betikleri onu yalnizca
    `from_pretrained(...)` cagrisinda kullanir ve `trust_remote_code=False`
    ile calisir; yani HF'ten gelen bir repo KOD CALISTIRAMAZ.
  - `model_type` allowlist'e karsi dogrulanir: platformun sablonlarinin
    egitemeyecegi bir mimari kataloga hic girmez.
  - Cekilen tek dosya `config.json`'dur. Ne agirlik ne de betik indirilir.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from typing import Any, NoReturn

from app.core.errors import AppError, ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.models.enums import Modality, TaskType

log = get_logger(__name__)

# `namespace/name` veya tek parcali resmi repo adi.
REPO_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$"
)

# HF `model_type` -> (modality, platformun bu mimariyi egitebildigi gorevler).
#
# Liste SABLONLARIN gercekten destekledigi mimarilerle sinirlidir. Buraya
# eklenmemis bir mimari kataloga giremez: "eklendi ama egitim duser" durumu
# yarim teslim edilmis bir ozelliktir.
ARCHITECTURE_SUPPORT: dict[str, tuple[Modality, tuple[TaskType, ...]]] = {
    # --- Causal LM (SFT / tercih / devam egitimi) ---
    **{
        name: (Modality.TEXT, (TaskType.LLM_SFT, TaskType.LLM_PREFERENCE, TaskType.LLM_PRETRAIN))
        for name in (
            "llama",
            "mistral",
            "qwen2",
            "qwen3",
            "gemma",
            "gemma2",
            "gemma3_text",
            "phi3",
            "phi",
            "stablelm",
            "starcoder2",
            "gpt_neox",
            "gpt2",
            "falcon",
            "olmo2",
            "cohere",
        )
    },
    # --- Encoder (siniflandirma / NER / yeniden siralama / gomme) ---
    **{
        name: (
            Modality.TEXT,
            (
                TaskType.TEXT_CLASSIFICATION,
                TaskType.TOKEN_CLASSIFICATION,
                TaskType.RERANKING,
                TaskType.EMBEDDING,
            ),
        )
        for name in (
            "bert",
            "roberta",
            "xlm-roberta",
            "distilbert",
            "electra",
            "deberta-v2",
            "deberta",
            "mpnet",
            "camembert",
            "modernbert",
        )
    },
    # --- Gorme ---
    **{
        name: (Modality.IMAGE, (TaskType.IMAGE_CLASSIFICATION,))
        for name in ("vit", "convnext", "convnextv2", "swin", "siglip", "deit", "dinov2")
    },
    # --- Ses ---
    "whisper": (Modality.AUDIO, (TaskType.ASR,)),
    **{
        name: (Modality.AUDIO, (TaskType.AUDIO_CLASSIFICATION,))
        for name in ("wav2vec2", "hubert", "wavlm", "ast")
    },
}

# Bu alan adlari mimariden mimariye degisir; ilk bulunan kullanilir.
_HIDDEN_KEYS = ("hidden_size", "d_model", "n_embd", "hidden_dim")
_LAYER_KEYS = ("num_hidden_layers", "num_layers", "n_layer", "encoder_layers")
_HEAD_KEYS = ("num_attention_heads", "n_head", "encoder_attention_heads")
_KV_HEAD_KEYS = ("num_key_value_heads", "num_kv_heads")
_CONTEXT_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "max_source_positions",
    "seq_length",
)


def _first_int(config: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    # Bazi modeller (ornegin whisper) alanlari alt sozlukte tutar.
    for nested_key in ("text_config", "encoder", "decoder"):
        nested = config.get(nested_key)
        if isinstance(nested, dict):
            found = _first_int(nested, keys)
            if found is not None:
                return found
    return None


def validate_repo_id(value: str) -> str:
    candidate = value.strip()
    if not REPO_ID_PATTERN.match(candidate):
        raise ValidationError(
            "Gecersiz repo kimligi. Beklenen bicim: 'kullanici/model-adi'.",
            code="invalid_repo_id",
        )
    return candidate


def slug_from_repo(repo_id: str) -> str:
    """`Qwen/Qwen2.5-0.5B-Instruct` -> `qwen2.5-0.5b-instruct`."""
    name = repo_id.split("/")[-1].lower()
    return re.sub(r"[^a-z0-9._-]+", "-", name).strip("-")[:160]


# `QuantizationConfig` yalnizca bu gorevlerin sablonlarinda vardir. Encoder
# (siniflandirma, NER, gomme, yeniden siralama), gorme ve ses siniflandirma
# sablonlari quantization ALMAZ; onlara 4-bit sunmak, egitim formunda
# secilemeyen bir secenek gostermek olurdu.
QUANTIZABLE_TASKS = frozenset(
    {TaskType.LLM_SFT, TaskType.LLM_PREFERENCE, TaskType.LLM_PRETRAIN, TaskType.ASR}
)

# Gorme sablonlari hassasiyeti quantization yerine dtype olarak secer.
VISION_PRECISIONS = ["none-bf16", "none-fp16"]


def _quantizations_for(modality: Modality, task_types: tuple[TaskType, ...]) -> list[str]:
    if any(task in QUANTIZABLE_TASKS for task in task_types):
        return ["4bit-nf4", "8bit", "none"]
    if modality is Modality.IMAGE:
        return list(VISION_PRECISIONS)
    return ["none"]


# Bu mimariler egitilebilir ama VRAM hesabimiz onlarda YANLIS olur:
# dikkat (attention) yerine durum-uzayi/lineer dikkat kullanirlar, yani
# KV cache formulu gecersizdir. Kataloga alinmazlar.
NON_ATTENTION_TYPES = frozenset({"mamba", "mamba2", "falcon_mamba", "rwkv", "recurrent_gemma"})


def _installed_transformers_version() -> str:
    import transformers

    return str(transformers.__version__)


def _auto_mapping_support(model_type: str) -> tuple[Modality, tuple[TaskType, ...]] | None:
    """Destegi transformers'IN KENDISINDEN turetir.

    Elle tutulan liste kacinilmaz olarak geride kalir: kutuphane 91 causal
    mimari taniyor, listede 20 tanesi vardi. Bu fonksiyon kurulu surumun
    auto-mapping'lerine bakar, boylece liste ile gerceklik ayrisamaz.
    """
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES,
    )

    if model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return (
            Modality.TEXT,
            (TaskType.LLM_SFT, TaskType.LLM_PREFERENCE, TaskType.LLM_PRETRAIN),
        )
    if model_type in MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES:
        return (
            Modality.TEXT,
            (
                TaskType.TEXT_CLASSIFICATION,
                TaskType.TOKEN_CLASSIFICATION,
                TaskType.RERANKING,
                TaskType.EMBEDDING,
            ),
        )
    return None


def _has_vision_tower(config: dict[str, Any]) -> bool:
    return bool(config.get("vision_config")) or config.get("image_token_id") is not None


def _version_tuple(value: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in value.split(".")[:3]:
        digits = "".join(character for character in chunk if character.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _raise_unknown(model_type: str, config: dict[str, Any]) -> NoReturn:
    """Mimari bilinmiyor. Sebebi ayirt edip SOYLER.

    Cogu zaman sebep surum farkidir: repo daha yeni bir transformers ile
    yazilmistir. "Desteklenmiyor" demek kullaniciyi "neden" sorusuyla bas
    basa birakiyordu.
    """
    required = str(config.get("transformers_version") or "").strip()
    installed = _installed_transformers_version()
    if required and _version_tuple(required) > _version_tuple(installed):
        raise ConflictError(
            f"'{model_type}' mimarisi transformers {required} ile yazilmis; "
            f"platform {installed} kullaniyor ve bu mimariyi tanimiyor. "
            "Ayni aileden daha eski bir surum deneyin.",
            code="transformers_too_old",
            detail={"required": required, "installed": installed},
        )
    raise ConflictError(
        f"'{model_type or 'bilinmeyen'}' mimarisi platformun sablonlariyla "
        "egitilemiyor; katalog disinda birakildi.",
        code="unsupported_architecture",
        detail={"installed_transformers": installed},
    )


def resolve_support(
    model_type: str, config: dict[str, Any]
) -> tuple[Modality, tuple[TaskType, ...]]:
    """Mimariyi modalite + gorevlere cozer; cozemezse NEDENINI soyler.

    Tek bir "desteklenmiyor" mesaji kullaniciya yardimci olmuyordu. Uc
    farkli durum ayri ayri raporlanir: gorsel-dil modeli, kurulu
    transformers'tan yeni mimari, ve gercekten bilinmeyen mimari.
    """
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    # Curated liste yalnizca GOREV/MODALITE eslemesini keskinlestirir; destegi
    # O VERMEZ. Kurulu transformers mimariyi tanimiyorsa model kataloga
    # girmemelidir: `qwen3` elle listeye eklenmisti ama 4.47.1 onu tanimiyor,
    # yani kataloga girip egitim aninda duserdi. Kapi burasi.
    curated = ARCHITECTURE_SUPPORT.get(model_type)
    if model_type not in CONFIG_MAPPING_NAMES:
        if _has_vision_tower(config):
            raise ConflictError(
                f"'{model_type}' bir gorsel-dil modeli. Platformun metin sablonlari "
                "yalnizca metin veri setleriyle calisir ve goruntu kulesini "
                "egitemez; katalog disinda birakildi.",
                code="multimodal_unsupported",
            )
        _raise_unknown(model_type, config)

    if curated is not None:
        return curated

    if _has_vision_tower(config):
        raise ConflictError(
            f"'{model_type}' bir gorsel-dil modeli. Platformun metin sablonlari "
            "yalnizca metin veri setleriyle calisir ve goruntu kulesini "
            "egitemez; katalog disinda birakildi.",
            code="multimodal_unsupported",
        )

    if model_type in NON_ATTENTION_TYPES:
        raise ConflictError(
            f"'{model_type}' klasik dikkat yerine durum-uzayi/lineer dikkat "
            "kullaniyor. VRAM hesaplayicisi KV cache formulune dayandigi icin "
            "bu mimaride yanlis sonuc uretir; katalog disinda birakildi.",
            code="non_attention_architecture",
        )

    support = _auto_mapping_support(model_type)
    if support is not None:
        return support

    _raise_unknown(model_type, config)


# `tie_word_embeddings` config'te yazili degilse transformers'in mimari
# varsayilani gecerlidir (Gemma'nin config.json'u alani hic yazmaz).
_TIE_DEFAULTS = {
    "gemma": True,
    "gemma2": True,
    "gemma3": True,
    "gemma3_text": True,
    "llama": False,
    "mistral": False,
    "mixtral": False,
    "qwen2": False,
    "qwen3": False,
    "phi3": False,
}


def _tie_word_embeddings(config: dict[str, Any]) -> bool | None:
    """Gomme ve cikis katmani paylasiliyor mu; bilinmiyorsa None.

    Once config (ya da cok kipli modelde `text_config`), sonra bilinen
    mimarinin varsayilani. Bilinmeyen mimaride tahmin edilmez: bellek
    tahmini cikis katmanini ayri sayar (yuksek tarafta kalir).
    """
    text_config = config.get("text_config")
    sources = [config, text_config] if isinstance(text_config, dict) else [config]
    for source in sources:
        value = source.get("tie_word_embeddings")
        if isinstance(value, bool):
            return value
    for source in reversed(sources):
        default = _TIE_DEFAULTS.get(str(source.get("model_type") or ""))
        if default is not None:
            return default
    return None


# Katalogda `tokenizer_info_json` icindeki anahtar: sohbet sablonu dusunme modunu
# destekliyorsa oturumun varsayilan dusunce ayristiricisi (services/inference).
REASONING_PARSER_KEY = "reasoning_parser"


def reasoning_parser_for_template(template: str | None) -> str | None:
    """Sohbet sablonu dusunme blogu (`<think>`) uretiyorsa vLLM ayristiricisi; yoksa None.

    Aile adi yetmez: Qwen3-8B'nin sablonu dusunme blogu yazar, ayni ailedeki
    Qwen3-4B-Instruct-2507'ninki yazmaz. Ayristirici etiketsiz cevabin tamamini
    dusunce sayar (Spark, 2026-10-14: Instruct-2507'de cevap bos kaldi); bu yuzden
    yalnizca sablonu etiket iceren modellere onerilir.
    """
    if not template or "<think>" not in template:
        return None
    return "deepseek_r1" if "<｜Assistant｜>" in template else "qwen3"


def build_catalog_fields(
    repo_id: str,
    config: dict[str, Any],
    info: dict[str, Any],
    *,
    chat_template: str | None = None,
) -> dict[str, Any]:
    """`config.json` + repo bilgisini katalog satirina cevirir."""
    model_type = str(config.get("model_type") or "").lower()
    modality, task_types = resolve_support(model_type, config)

    heads = _first_int(config, _HEAD_KEYS)
    # GQA yoksa KV kafa sayisi dikkat kafasi sayisina esittir; KV cache
    # hesabi bu varsayimla dogru sonuc verir.
    kv_heads = _first_int(config, _KV_HEAD_KEYS) or heads

    return {
        "key": slug_from_repo(repo_id),
        "display_name": repo_id.split("/")[-1],
        "hf_id": repo_id,
        "family": model_type,
        "modality": str(modality),
        "task_types": [str(task) for task in task_types],
        "param_count": int(info.get("param_count") or 0),
        "context_length": _first_int(config, _CONTEXT_KEYS) or 0,
        "hidden_size": _first_int(config, _HIDDEN_KEYS),
        "num_layers": _first_int(config, _LAYER_KEYS),
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "vocab_size": _first_int(config, ("vocab_size",)),
        "tie_word_embeddings": _tie_word_embeddings(config),
        "license": info.get("license"),
        "license_url": f"https://huggingface.co/{repo_id}",
        # Ozel (private) depo da token ister; ise token yalnizca bu bayrakla
        # verilir (P8, services/hf_access).
        "requires_hf_token": bool(info.get("gated")) or bool(info.get("private")),
        "supported_quantizations": _quantizations_for(modality, task_types),
        # Bu makinede olculmedi: dogrulama yalnizca gercek bir kosudan sonra
        # true olur, yoksa kullaniciya olculmemis bir guven satilmis olur.
        "is_verified_on_this_gpu": False,
        "verified_configs_json": [],
        "tokenizer_info_json": (
            {REASONING_PARSER_KEY: parser}
            if (parser := reasoning_parser_for_template(chat_template))
            else {}
        ),
        "vram_profile_json": {},
        "notes": None,
    }


# VRAM tahmini bu alanlar olmadan uretilemez. Eksikse kullanici bunu
# KATALOGA EKLEMEDEN once gorur; sonradan "hesaplayici calismiyor" demek
# yerine.
VRAM_REQUIRED_FIELDS = ("hidden_size", "num_layers", "num_attention_heads", "vocab_size")


def missing_vram_fields(fields: dict[str, Any]) -> list[str]:
    return [name for name in VRAM_REQUIRED_FIELDS if not fields.get(name)]


def _gated_error(repo_id: str, token: str | None) -> ConflictError:
    """Kisitli depo icin NEDENE gore ayrilmis mesaj.

    Iki farkli durum ayni hataya duser ve cozumleri baskadir:
    token hic yoksa girilmeli; token varsa depo sahibinden erisim
    ISTENMELIDIR (Llama gibi depolarda onay gerekir).
    """
    link = f"https://huggingface.co/{repo_id}"
    if not token:
        return ConflictError(
            f"'{repo_id}' kisitli (gated) bir depo ve tanimli bir Hugging Face "
            "token'i yok. Ayarlar > Kimlik bilgileri bolumunden okuma yetkili "
            "bir token girin.",
            code="gated_repo",
            detail={"repo_id": repo_id, "url": link, "reason": "token_missing"},
        )
    return ConflictError(
        f"'{repo_id}' kisitli (gated) bir depo ve tanimli token bu depoya "
        f"erisemiyor. Erisim depo sahibinin onayina baglidir: {link} "
        "adresinden istekte bulunun. Onay verildikten sonra tekrar deneyin.",
        code="gated_repo_access_denied",
        detail={"repo_id": repo_id, "url": link, "reason": "not_authorized"},
    )


# Kapali depoya erisim sonucu kisa sure tutulur: egitim formu on-ucusu sik
# cagirilir; her seferinde Hub'a gidilmez. Hub'a ulasilamayan sonuc daha kisa.
_ACCESS_TTL_SECONDS = 600.0
_UNKNOWN_TTL_SECONDS = 60.0
_access_cache: dict[tuple[str, str], tuple[float, bool | None]] = {}


def _probe_access(repo_id: str, token: str) -> bool | None:
    """`config.json` icin HEAD istegi (indirme yok). None: Hub'a ulasilamadi."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.utils import GatedRepoError

    try:
        get_hf_file_metadata(hf_hub_url(repo_id, "config.json"), token=token, timeout=10)
    except GatedRepoError:
        return False
    except Exception:  # ag/Hub hatasi: karar verilemez, engellenmez
        return None
    return True


async def gated_access_error(repo_id: str, token: str | None) -> ConflictError | None:
    """Kapali depoya bu token'la erisilemiyorsa nedeni; erisilebiliyorsa None.

    Canli testte bulundu: erisim izni olmayan kapali modelle (Llama 3.2) oturum
    ve egitim kuyruga giriyor, indirme sirasinda dusuyordu; kullanici yalnizca
    "motor hazir olmadan kapandi" goruyordu. Simdi baslatilmadan once soylenir.
    Hub'a ulasilamazsa (kapali ag, kesinti) engellenmez: model onbellekte
    olabilir; karar indirme anina kalir.
    """
    if not token:
        return _gated_error(repo_id, None)
    key = (repo_id, hashlib.sha256(token.encode("utf-8")).hexdigest()[:16])
    now = time.monotonic()
    cached = _access_cache.get(key)
    if cached is not None:
        checked_at, allowed = cached
        ttl = _UNKNOWN_TTL_SECONDS if allowed is None else _ACCESS_TTL_SECONDS
        if now - checked_at < ttl:
            return _gated_error(repo_id, token) if allowed is False else None
    allowed = await asyncio.to_thread(_probe_access, repo_id, token)
    _access_cache[key] = (now, allowed)
    return _gated_error(repo_id, token) if allowed is False else None


# Hub'a giden istekteki gecici ag kopmalari (Wi-Fi, Hub'in baglantiyi
# kapatmasi, 5xx). Eskiden yakalanmiyordu: inceleme "Beklenmeyen bir hata"
# (500) donuyordu (Arch, 2026-10-07: `RemoteDisconnected`). Indirmede ag
# kopunca huggingface_hub `LocalEntryNotFoundError` atar; o
# `EntryNotFoundError`un alt sinifi oldugu icin "repoda config.json yok"
# diye yanlis raporlaniyordu. Bir kez yeniden denenir; olmazsa acik bir 502.
HUB_ATTEMPTS = 2
HUB_RETRY_DELAY_SECONDS = 1.0


def _is_transient_hub_error(exc: BaseException) -> bool:
    import httpx
    import requests
    from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError

    # huggingface_hub 1.x istekleri httpx ile yapar (0.x requests ile yapiyordu;
    # requests hatalari baska kutuphanelerden gelebilir diye taninmaya devam eder).
    network = (
        LocalEntryNotFoundError,
        httpx.TimeoutException,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
    )
    if isinstance(exc, network):
        return True
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return isinstance(status, int) and status >= 500
    return False


def _hub_call(repo_id: str, call: Any) -> Any:
    """Hub cagrisi; gecici ag hatasinda bir kez yeniden dener."""
    for attempt in range(HUB_ATTEMPTS):
        try:
            return call()
        except Exception as exc:
            if not _is_transient_hub_error(exc):
                raise
            if attempt + 1 < HUB_ATTEMPTS:
                time.sleep(HUB_RETRY_DELAY_SECONDS)
                continue
            raise AppError(
                "Hugging Face'e ulasilamadi; ag baglantisini kontrol edip yeniden deneyin.",
                code="hub_unreachable",
                status_code=502,
                detail={"repo_id": repo_id, "error": type(exc).__name__},
            ) from exc
    raise AssertionError("ulasilmaz")  # pragma: no cover


async def fetch_model_metadata(repo_id: str, token: str | None) -> dict[str, Any]:
    """HF'ten `config.json` ve repo bilgisini ceker. Agirlik indirilmez."""
    repo_id = validate_repo_id(repo_id)

    def _fetch() -> tuple[dict[str, Any], dict[str, Any]]:
        from huggingface_hub import HfApi, hf_hub_download
        from huggingface_hub.utils import (
            EntryNotFoundError,
            GatedRepoError,
            RepositoryNotFoundError,
        )

        api = HfApi(token=token)
        try:
            model_info = _hub_call(repo_id, lambda: api.model_info(repo_id, files_metadata=False))
        except GatedRepoError as exc:
            raise _gated_error(repo_id, token) from exc
        except RepositoryNotFoundError as exc:
            raise NotFoundError(f"Hugging Face'te '{repo_id}' bulunamadi.") from exc

        try:
            config_path = _hub_call(
                repo_id, lambda: hf_hub_download(repo_id, "config.json", token=token)
            )
        except EntryNotFoundError as exc:
            raise ConflictError(
                "Repoda `config.json` yok; mimari okunamadigi icin VRAM " "hesabi yapilamaz.",
                code="config_missing",
            ) from exc
        except GatedRepoError as exc:
            # Kisitli depoda `model_info` GECER (ust veri herkese acik) ama
            # dosya indirme 403 doner. Ayni hata ust cagrida yakalaniyordu,
            # burada yakalanmiyordu: kullanici "Beklenmeyen bir hata olustu"
            # goruyordu.
            raise _gated_error(repo_id, token) from exc
        except RepositoryNotFoundError as exc:
            raise NotFoundError(f"Hugging Face'te '{repo_id}' bulunamadi.") from exc

        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
        info_extra = {"chat_template": _chat_template(repo_id, token, hf_hub_download)}

        safetensors = getattr(model_info, "safetensors", None)
        card = getattr(model_info, "card_data", None)
        return config, {
            "param_count": getattr(safetensors, "total", None) if safetensors else None,
            "license": (getattr(card, "license", None) if card else None),
            "gated": bool(getattr(model_info, "gated", False)),
            "private": bool(getattr(model_info, "private", False)),
            "downloads": getattr(model_info, "downloads", None),
            "last_modified": str(getattr(model_info, "last_modified", "") or ""),
            "tags": list(getattr(model_info, "tags", []) or [])[:20],
        } | info_extra

    config, info = await asyncio.to_thread(_fetch)
    log.info("hf_import.fetched", repo_id=repo_id, model_type=config.get("model_type"))
    template = info.pop("chat_template", None)
    return build_catalog_fields(repo_id, config, info, chat_template=template) | {"hub": info}


def _chat_template(repo_id: str, token: str | None, download: Any) -> str | None:
    """Deponun sohbet sablonu (`chat_template.jinja` ya da `tokenizer_config.json`).

    Yalnizca dusunce ayristiricisi ipucu icin okunur; okunamazsa ipucu verilmez
    ve katalog eklemesi durmaz.
    """
    for filename in ("chat_template.jinja", "tokenizer_config.json"):
        try:
            path = download(repo_id, filename, token=token)
        except Exception as exc:  # dosya yok ya da erisim yok: sonraki aday
            log.info(
                "hf_import.chat_template_missing",
                repo_id=repo_id,
                file=filename,
                error=str(exc)[:200],
            )
            continue
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        if filename.endswith(".jinja"):
            return text
        try:
            template = json.loads(text).get("chat_template")
        except ValueError:
            return None
        if isinstance(template, list):  # adlandirilmis sablonlar
            template = next(
                (t.get("template") for t in template if t.get("name") == "default"), None
            )
        return template if isinstance(template, str) else None
    return None
