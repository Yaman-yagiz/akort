"""Uzak kaynaklardan veri seti cekme (Hugging Face, Kaggle).

Tasarim karari: cekilen veri platformun KENDI dogrulama hattina girer.
Uzak kaynak yalnizca satirlari saglar; format dogrulamasi, split, sizinti
taramasi ve dataset card ayni kod yolundan gecer. Boylece "disaridan gelen
veri" ayricalikli bir yol acmaz.

Bagimlilik notu: `datasets` kutuphanesi KULLANILMAZ (pyarrow ile birlikte
API imajini birkac yuz MB sismanlatirdi). Hugging Face icin resmi
datasets-server REST API'si, Kaggle icin de resmi indirme ucu yeterlidir.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import zipfile
from typing import Any

import httpx

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.models.enums import DatasetFormat

log = get_logger(__name__)

HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
# datasets-server hiz siniri: canli (2026-10-04) 4.000 satirlik OpenOrca
# aktarimi 31. sayfada 429 aldi ve is tumden dustu. Gecici yanitlar
# (429, 502-504) `Retry-After`'a uyularak, yoksa artan beklemeyle yeniden
# denenir; toplam bekleme ~2 dakikayi gecmez.
HF_RETRY_STATUSES = frozenset({429, 502, 503, 504})
HF_RETRY_DELAYS = (2.0, 4.0, 8.0, 16.0, 32.0, 60.0)
HF_RETRY_AFTER_MAX = 60.0
_sleep = asyncio.sleep
KAGGLE_API = "https://www.kaggle.com/api/v1"

# `namespace/name`. Hugging Face'te ad alansiz eski takma adlar
# (`imdb` gibi) datasets-server'da 404 doner; tam ad zorunlu tutulur.
REMOTE_REF_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
)

PREVIEW_ROW_LIMIT = 20
# Tek seferde cekilecek ust sinir: bir import isi diski doldurmamali.
MAX_IMPORT_ROWS = 200_000
HF_PAGE_SIZE = 100

# Platform formatlarinin ZORUNLU alanlari. Esleme bu alanlari doldurmak
# zorundadir; eksikse import baslamadan reddedilir.
REQUIRED_FIELDS: dict[DatasetFormat, tuple[str, ...]] = {
    DatasetFormat.TEXT_CLASSIFICATION: ("text", "label"),
    DatasetFormat.INSTRUCTION: ("instruction", "output"),
    DatasetFormat.PREFERENCE: ("prompt", "chosen", "rejected"),
    DatasetFormat.RAW_TEXT: ("text",),
    DatasetFormat.EMBEDDING_TRIPLET: ("anchor", "positive", "negative"),
    DatasetFormat.RERANK_PAIR: ("query", "document", "label"),
    DatasetFormat.TABULAR: ("label",),
}

# Bu formatlarda eslenmeyen kolonlar OLDUGU GIBI aktarilir: tablo verisinde
# ozellik kolonlarinin adlari onceden bilinemez ve her birini tek tek
# eslemek anlamsiz olurdu. Dogrulayici en az bir ozellik kolonu bekler.
PASSTHROUGH_FORMATS = frozenset({DatasetFormat.TABULAR})

# Alan eslemesi TANIMLI OLMAYAN formatlar ve nedenleri. Sessizce bos satir
# uretmek yerine acikca reddedilirler: `map_rows` bu formatlarda eslemesiz
# calisinca her satir `{}` oluyordu ve hata ancak dogrulama hattinda,
# nedeni belirsiz bicimde goruluyordu.
UNSUPPORTED_IMPORT_REASONS: dict[DatasetFormat, str] = {
    DatasetFormat.MESSAGES: (
        "Ic ice sohbet yapisi ister; duz kolon eslemesiyle uretilemez. "
        "Once 'instruction' olarak alip donusturun."
    ),
    DatasetFormat.SHAREGPT: (
        "Ic ice sohbet yapisi ister; duz kolon eslemesiyle uretilemez. "
        "Once 'instruction' olarak alip donusturun."
    ),
    DatasetFormat.TOKEN_CLASSIFICATION: (
        "Token ve etiket dizileri hizali olmak zorunda; duz kolon "
        "eslemesi bu hizalamayi koruyamaz."
    ),
    DatasetFormat.ASR_MANIFEST: "Ses dosyalari gerekir; uzak import yalnizca metin satiri alir.",
    DatasetFormat.AUDIO_CLASSIFICATION: (
        "Ses dosyalari gerekir; uzak import yalnizca metin satiri alir."
    ),
    DatasetFormat.IMAGE_CLASSIFICATION: (
        "Goruntu dosyalari gerekir; uzak import yalnizca metin satiri alir."
    ),
}


def assert_importable(target: DatasetFormat) -> None:
    """Format uzak import ile uretilebilir mi? Degilse NEDENINI soyler."""
    reason = UNSUPPORTED_IMPORT_REASONS.get(target)
    if reason is not None:
        raise ValidationError(
            f"'{target}' formati uzak kaynaktan iceri aktarilamaz. {reason}",
            code="format_not_importable",
            detail={"dataset_format": str(target)},
        )
    if target not in REQUIRED_FIELDS:
        # Yeni bir format eklenip buraya yazilmadiysa sessizce bos satir
        # uretmek yerine durulur.
        raise ValidationError(
            f"'{target}' formati icin alan eslemesi tanimli degil.",
            code="format_not_importable",
            detail={"dataset_format": str(target)},
        )


# Zorunlu olmayan ama desteklenen alanlar.
OPTIONAL_FIELDS: dict[DatasetFormat, tuple[str, ...]] = {
    DatasetFormat.INSTRUCTION: ("input", "system"),
    DatasetFormat.TEXT_CLASSIFICATION: ("tags",),
}

# Uzak kolon adi -> platform alani icin ipuclari. Yalnizca ONERI uretir;
# kullanici eslemeyi arayuzde degistirebilir.
FIELD_HINTS: dict[str, tuple[str, ...]] = {
    "text": (
        "text",
        "sentence",
        "content",
        "body",
        "document",
        "review",
        "comment",
        "metin",
        "cumle",
        "icerik",
        "yorum",
    ),
    "label": (
        "label",
        "labels",
        "class",
        "category",
        "target",
        "sentiment",
        "etiket",
        "sinif",
        "kategori",
        "duygu",
    ),
    "instruction": (
        "instruction",
        "prompt",
        "question",
        "query",
        "input_text",
        "talimat",
        "soru",
        "istem",
        "komut",
    ),
    "input": ("input", "context", "passage", "girdi", "baglam"),
    # Talimat koruma karisimi (services/instruction_mix.py) satirin kendi sistem
    # istemini kullanir; OpenOrca `system_prompt` kolonuyla gelir.
    "system": ("system", "system_prompt", "system_message", "sistem", "sistem_istemi"),
    "output": (
        "output",
        "response",
        "answer",
        "completion",
        "target_text",
        "cevap",
        "yanit",
        "cikti",
    ),
    "prompt": ("prompt", "question", "instruction", "istem", "soru", "talimat"),
    "chosen": ("chosen", "preferred", "response_a", "better", "secilen", "tercih_edilen"),
    "rejected": ("rejected", "dispreferred", "response_b", "worse", "reddedilen"),
    "anchor": ("anchor", "query", "question", "sorgu", "soru"),
    "positive": ("positive", "pos", "relevant", "pozitif", "ilgili"),
    "negative": ("negative", "neg", "irrelevant", "negatif", "ilgisiz"),
    "query": ("query", "question", "anchor", "sorgu", "soru"),
    "document": ("document", "passage", "text", "context", "belge", "metin", "pasaj", "baglam"),
}

_TURKISH_ASCII = str.maketrans("çğıöşüâîûÇĞİÖŞÜ", "cgiosuaiucgiosu")


def _column_key(name: str) -> str:
    """Eslestirme anahtari: Turkce harfler ASCII'ye, kucuk harf, bosluk/tire -> `_`.

    "Soru", "SORU", "yanıt", "Cevap Metni" gibi Turkce kolon adlari da ipuclariyla
    eslesir; eskiden yalnizca Ingilizce adlar taniniyordu ve Turkce veri setinde
    zorunlu alanlar bos onerilirken yalnizca `context` -> `input` oneriliyordu.
    """
    return "_".join(name.translate(_TURKISH_ASCII).lower().replace("-", " ").split())


def validate_remote_ref(value: str) -> str:
    candidate = value.strip()
    if not REMOTE_REF_PATTERN.match(candidate):
        raise ValidationError(
            "Gecersiz kaynak kimligi. Beklenen bicim: 'sahip/veri-seti-adi'.",
            code="invalid_source_ref",
        )
    return candidate


def suggest_mapping(columns: list[str], target: DatasetFormat) -> dict[str, str]:
    """Uzak kolon adlarindan platform alanlarina ON ONERI uretir.

    Tam esitlik once denenir; bulunamazsa ipucu listesindeki adlar aranir.
    Emin olunamayan alan BOS birakilir - yanlis bir esleme sessizce
    kabul edilmektense kullaniciya sorulur.
    """
    lowered: dict[str, str] = {}
    for column in columns:
        lowered.setdefault(_column_key(column), column)
    wanted = (*REQUIRED_FIELDS.get(target, ()), *OPTIONAL_FIELDS.get(target, ()))
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for field in wanted:
        for candidate in FIELD_HINTS.get(field, (field,)):
            match = lowered.get(candidate)
            if match and match not in used:
                mapping[field] = match
                used.add(match)
                break
    return mapping


def check_keep_columns(
    keep_columns: list[str], *, mapping: dict[str, str], target: DatasetFormat
) -> list[str]:
    """Korunacak kolonlar: tekrarsiz, eslenmemis, sema alaniyla cakismayan.

    Sema alani adini tasiyan bir kolon (or. `output`) korunursa eslenen
    degerin USTUNE yazilirdi; eslenmis bir kolon korunursa ayni metin iki
    kez yazilirdi. Ikisi de sessiz bir veri bozulmasi olurdu, bu yuzden reddedilir.
    """
    schema = set(REQUIRED_FIELDS.get(target, ())) | set(OPTIONAL_FIELDS.get(target, ()))
    used = {column for column in mapping.values() if column}
    unique = list(dict.fromkeys(column.strip() for column in keep_columns if column.strip()))
    clashing = sorted(column for column in unique if column in schema or column.startswith("__"))
    if clashing:
        raise ValidationError(
            f"Bu kolonlar korunamaz, sema alaniyla cakisiyor: {', '.join(clashing)}",
            code="keep_column_clashes",
            detail={"columns": clashing},
        )
    mapped = sorted(column for column in unique if column in used)
    if mapped:
        raise ValidationError(
            f"Bu kolonlar zaten eslendi; ayrica korunmalari ayni metni iki kez yazardi: "
            f"{', '.join(mapped)}",
            code="keep_column_mapped",
            detail={"columns": mapped},
        )
    return unique


def drop_duplicate_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Birebir ayni satirlarin ilkini tutar; cikarilan sayisini doner.

    Ornek: hukuk veri setinde 13.954 soru yalnizca 240 kanun metnine dayanir;
    `context` kolonundan korpus kurarken her metin ortalama 58 kez gelirdi ve
    arama ilk 5 sonucu ayni metnin kopyalarina harcardi.
    """
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        key = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique, len(rows) - len(unique)


def map_rows(
    rows: list[dict[str, Any]],
    *,
    mapping: dict[str, str],
    target: DatasetFormat,
    keep_columns: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Uzak satirlari platform formatina cevirir.

    Zorunlu alani bos kalan satir ATLANIR ve sayisi bildirilir: bos alanla
    yazmak dogrulama hattinda anlamsiz hata yigini uretirdi. `keep_columns`
    kolonlari kendi adlariyla ek alan olarak kopyalanir (bkz. `check_keep_columns`).
    """
    assert_importable(target)
    required = REQUIRED_FIELDS.get(target, ())
    missing = [field for field in required if not mapping.get(field)]
    if missing:
        raise ValidationError(
            f"Su alanlar eslenmeden import baslatilamaz: {', '.join(missing)}",
            code="mapping_incomplete",
        )

    passthrough = target in PASSTHROUGH_FORMATS
    used_columns = {column for column in mapping.values() if column}

    mapped: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        entry: dict[str, Any] = {}
        if passthrough:
            entry.update(
                {
                    key: value
                    for key, value in row.items()
                    # Eslenmis kolonlar asagida hedef adiyla yazilir;
                    # ikisini birden tutmak kolonu iki kez sayardi.
                    if key not in used_columns and not key.startswith("__")
                }
            )
        for field, column in mapping.items():
            if not column:
                continue
            value = row.get(column)
            if value is None:
                continue
            entry[field] = value if isinstance(value, list | dict) else str(value).strip()
        for column in keep_columns or ():
            value = row.get(column)
            if value is not None:
                entry[column] = value.strip() if isinstance(value, str) else value
        if any(not entry.get(field) for field in required):
            skipped += 1
            continue
        mapped.append(entry)
    return mapped, skipped


# --- Hugging Face ------------------------------------------------------------


def _hf_headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _retry_after(response: httpx.Response, fallback: float) -> float:
    """`Retry-After` (saniye) varsa o, ust sinirla; yoksa artan bekleme."""
    raw = response.headers.get("Retry-After", "")
    try:
        return min(max(float(raw), 0.0), HF_RETRY_AFTER_MAX)
    except ValueError:
        return fallback


async def _hf_request(client: httpx.AsyncClient, url: str, token: str | None) -> httpx.Response:
    """Tek istek. Baglanti hatasi (`httpx.TransportError`) `_hf_get`'te yeniden denenir.

    Canli (2026-10-06): 300 satirlik bir aktarim ilk istekte `ConnectError`
    ile dustu; kullaniciya yalnizca "ConnectError" yaziyordu.
    """
    return await client.get(url, headers=_hf_headers(token), timeout=60)


async def _hf_get(client: httpx.AsyncClient, path: str, token: str | None) -> dict[str, Any]:
    url = f"{HF_DATASETS_SERVER}{path}"
    response: httpx.Response | None = None
    error: httpx.TransportError | None = None
    for delay in (*HF_RETRY_DELAYS, None):
        try:
            response, error = await _hf_request(client, url, token), None
        except httpx.TransportError as exc:  # baglanti, zaman asimi
            response, error = None, exc
        if response is not None and response.status_code not in HF_RETRY_STATUSES:
            break
        if delay is None:
            break
        wait = _retry_after(response, delay) if response is not None else delay
        log.warning(
            "hf.retry",
            status=response.status_code if response is not None else type(error).__name__,
            wait_seconds=wait,
            path=path[:120],
        )
        await _sleep(wait)
    if response is None:
        raise ConflictError(
            f"Hugging Face'e ulasilamadi ({type(error).__name__}); baglantiyi kontrol edip "
            "yeniden deneyin.",
            code="hf_unreachable",
            detail={"error": type(error).__name__},
        )
    if response.status_code in HF_RETRY_STATUSES:
        raise ConflictError(
            f"Hugging Face istekleri gecici olarak sinirladi (HTTP {response.status_code}); "
            "birkac dakika sonra yeniden deneyin.",
            code="hf_rate_limited",
            detail={"status": response.status_code},
        )
    if response.status_code == 404:
        raise NotFoundError(
            "Hugging Face veri seti bulunamadi veya onizleme (datasets-server) "
            "bu veri seti icin acik degil. Kisitli (gated) bir depoysa Hugging Face'te "
            "kosullari kabul edip yetkili bir token girin."
        )
    if response.status_code in (401, 403):
        if not token or response.status_code == 401:
            # 401 belirsizdir: Hugging Face olmayan depo icin de 401 doner (token'siz
            # istekte, ve kapsami dar bir token'la da: Mac, 2026-10-25; Spark ayni ada
            # 404 aliyordu). Yazim hatali bir ada "veri seti kisitli" deniyordu; iki
            # olasilik birden soylenir. 403 ise token gecerli ama erisim yok demektir.
            raise ConflictError(
                "Hugging Face veri seti bulunamadi ya da kisitli. Once adi kontrol edin "
                "(bicim: sahip/veri-seti); kisitli bir depoysa Ayarlar > Kimlik bilgileri "
                "bolumunden erisim yetkisi olan bir Hugging Face token'i girin.",
                code="hf_not_found_or_gated",
            )
        raise ConflictError(
            "Veri seti kisitli. Ayarlar > Kimlik bilgileri bolumunden erisim "
            "yetkisi olan bir Hugging Face token'i girin.",
            code="gated_dataset",
        )
    response.raise_for_status()
    return dict(response.json())


def choose_hf_split(
    splits: list[dict[str, Any]], *, config: str | None, split: str | None
) -> dict[str, Any]:
    """Istenen config/split'i secer; YOKSA acik hata verir.

    Eskiden olmayan bir split (or. `validation`) istendiginde sessizce ilk
    split'e (`train`) dusuluyordu: kullanici baska bir veriyi incelediginin
    farkinda olmuyordu. Belirtilmeyen alan icin secim inspect ve import'ta
    AYNIDIR: config yoksa ilk config, split yoksa `train` (yoksa ilki).
    """
    if not splits:
        raise ConflictError("Veri setinde okunabilir bir split yok.", code="no_splits")
    configs = list(dict.fromkeys(str(item["config"]) for item in splits))
    if config is not None and config not in configs:
        raise ValidationError(
            f"'{config}' config'i bu veri setinde yok. Mevcut: {', '.join(configs[:20])}",
            code="config_not_found",
            detail={"available_configs": configs[:50]},
        )
    chosen_config = config if config is not None else configs[0]
    in_config = [item for item in splits if str(item["config"]) == chosen_config]
    names = [str(item["split"]) for item in in_config]
    if split is not None:
        if split not in names:
            raise ValidationError(
                f"'{split}' split'i '{chosen_config}' config'inde yok. Mevcut: {', '.join(names)}",
                code="split_not_found",
                detail={"config": chosen_config, "available_splits": names},
            )
        chosen_split = split
    else:
        chosen_split = "train" if "train" in names else names[0]
    return {"config": chosen_config, "split": chosen_split}


async def _hf_split_rows(
    client: httpx.AsyncClient, ref: str, chosen: dict[str, str], token: str | None
) -> int | None:
    """Secilen config/split'in toplam satir sayisi (datasets-server `/size`).

    Ice aktarma diyalogu "tumunu al" secenegini bu sayiyla sunar. Uc
    yanit vermezse (eski ya da buyuk veri seti) None: diyalog sayisiz calisir.
    """
    try:
        payload = await _hf_get(client, f"/size?dataset={ref}", token)
    except Exception:
        return None
    for entry in (payload.get("size") or {}).get("splits") or []:
        if entry.get("config") == chosen["config"] and entry.get("split") == chosen["split"]:
            rows = entry.get("num_rows")
            return int(rows) if isinstance(rows, int) else None
    return None


async def inspect_huggingface(
    ref: str, *, config: str | None, split: str | None, token: str | None
) -> dict[str, Any]:
    """Split listesini, kolonlari ve ornek satirlari doner. Indirme yapmaz."""
    ref = validate_remote_ref(ref)
    async with httpx.AsyncClient() as client:
        splits_payload = await _hf_get(client, f"/splits?dataset={ref}", token)
        splits = splits_payload.get("splits") or []
        chosen = choose_hf_split(splits, config=config, split=split)
        rows_payload = await _hf_get(
            client,
            f"/first-rows?dataset={ref}&config={chosen['config']}&split={chosen['split']}",
            token,
        )

        total_rows = await _hf_split_rows(client, ref, chosen, token)

    columns = [feature["name"] for feature in rows_payload.get("features", [])]
    rows = [entry.get("row", {}) for entry in rows_payload.get("rows", [])][:PREVIEW_ROW_LIMIT]
    return {
        "source_type": "huggingface",
        "ref": ref,
        "config": chosen["config"],
        "split": chosen["split"],
        "total_rows": total_rows,
        "available": [{"config": s["config"], "split": s["split"]} for s in splits],
        "columns": columns,
        "rows": rows,
    }


async def fetch_huggingface_rows(
    ref: str, *, config: str | None, split: str | None, limit: int, token: str | None
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Satirlari sayfa sayfa ceker. `datasets` kutuphanesi gerektirmez.

    Donen ikinci deger GERCEKTEN kullanilan config/split'tir: kart ve koken
    kaydi tahmini degil, cekilen kaynagi yazar.
    """
    collected: list[dict[str, Any]] = []
    limit = min(limit, MAX_IMPORT_ROWS)
    async with httpx.AsyncClient() as client:
        splits_payload = await _hf_get(client, f"/splits?dataset={ref}", token)
        chosen = choose_hf_split(splits_payload.get("splits") or [], config=config, split=split)
        config, split = chosen["config"], chosen["split"]
        while len(collected) < limit:
            length = min(HF_PAGE_SIZE, limit - len(collected))
            payload = await _hf_get(
                client,
                f"/rows?dataset={ref}&config={config}&split={split}"
                f"&offset={len(collected)}&length={length}",
                token,
            )
            page = [entry.get("row", {}) for entry in payload.get("rows", [])]
            if not page:
                break
            collected.extend(page)
    return collected, {"config": chosen["config"], "split": chosen["split"]}


# --- Kaggle ------------------------------------------------------------------


def _kaggle_headers(token: str | None) -> dict[str, str]:
    # Kaggle'in herkese acik veri setleri token'siz de iner; token yalnizca
    # ozel veri setleri ve yarismalar icin gereklidir.
    return {"Authorization": f"Bearer {token}"} if token else {}


# Kaggle yarisma kimlikleri (`c/<ad>` ya da `competitions/<ad>`).
_KAGGLE_COMPETITION_OWNERS = frozenset({"c", "competitions"})


async def _kaggle_download(ref: str, token: str | None) -> bytes:
    ref = validate_remote_ref(ref)
    if ref.split("/", 1)[0].lower() in _KAGGLE_COMPETITION_OWNERS:
        # Kod yalnizca `datasets/download` cagirir; yarismalarin indirme
        # yolu ve kurallari farklidir. Token girilse de calismaz - bunu
        # soylemek, kullaniciyi token aramaya yollamaktan iyidir.
        raise ConflictError(
            "Kaggle yarismalari (c/...) iceri aktarilamiyor; yalnizca Kaggle veri setleri "
            "(sahip/veri-seti) desteklenir. Token girmek bunu degistirmez: yarisma "
            "verisini Kaggle'dan indirip dosya olarak yukleyin.",
            code="kaggle_competition_unsupported",
        )
    # Canli (Arch, 2026-12-15): ag yokken `ConnectError` yakalanmiyor ve
    # kullanici "Beklenmeyen bir hata" (500) goruyordu; HF yolu ayni durumu
    # `hf_unreachable` ile soyluyordu.
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=300) as client:
            response = await client.get(
                f"{KAGGLE_API}/datasets/download/{ref}", headers=_kaggle_headers(token)
            )
    except httpx.TransportError as exc:  # baglanti, DNS, zaman asimi
        raise ConflictError(
            f"Kaggle'a ulasilamadi ({type(exc).__name__}); baglantiyi kontrol edip "
            "yeniden deneyin.",
            code="kaggle_unreachable",
            detail={"error": type(exc).__name__},
        ) from exc
    if response.status_code == 404:
        raise NotFoundError(
            f"Kaggle'da '{ref}' bulunamadi. Kimligi kontrol edin (bicim: sahip/veri-seti).",
            code="kaggle_not_found",
        )
    if response.status_code in (401, 403):
        if not token:
            # Kaggle token'siz isteklere hem olmayan hem ozel veri setleri
            # icin 403 doner: iki olasilik da soylenir, yalnizca "token
            # girin" demek yazim hatasi yapan kullaniciyi yaniltiyordu.
            raise ConflictError(
                f"Kaggle'da '{ref}' bulunamadi ya da ozel. Once kimligi kontrol edin "
                "(bicim: sahip/veri-seti); ozel bir veri setiyse Ayarlar > Kimlik "
                "bilgileri bolumunden bir Kaggle token'i girin.",
                code="kaggle_not_found_or_private",
            )
        raise ConflictError(
            f"Kaggle '{ref}' icin erisimi reddetti: tanimli token'in bu veri setine erisimi "
            "yok ya da veri setinin kurallarini Kaggle'da kabul etmeniz gerekiyor.",
            code="kaggle_forbidden",
        )
    if response.status_code >= 400:
        # 429 ve 5xx: Kaggle tarafinda gecici bir sorun; 500 degil, nedeniyle soylenir.
        raise ConflictError(
            f"Kaggle istegi yanitlamadi (HTTP {response.status_code}); birkac dakika "
            "sonra yeniden deneyin.",
            code="kaggle_unavailable",
            detail={"status": response.status_code},
        )
    return bytes(response.content)


_INT_PATTERN = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_FLOAT_PATTERN = re.compile(r"^[+-]?(?:(?:0|[1-9]\d*)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _column_kind(values: list[str]) -> str:
    """Bir kolonun bos olmayan TUM degerleri sayi mi?

    Bastaki sifirlar (posta kodu "01234", kimlik "007") metin kalir: sayiya
    cevirmek bilgi kaybidir.
    """
    present = [value.strip() for value in values if value.strip()]
    if not present:
        return "text"
    if all(_INT_PATTERN.match(value) for value in present):
        return "int"
    if all(_FLOAT_PATTERN.match(value) for value in present):
        return "float"
    return "text"


def _infer_types(columns: list[str], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """CSV hucrelerini tipine cevirir: sayilar sayi, bos hucre None.

    Eskiden tum degerler metin kaliyordu: tablo sablonu `Age`, `Fare` gibi
    kolonlari KATEGORIK sayiyor ("22" bir kategori), bos hucreyi de eksik
    deger yerine "" diye bir kategori olarak ogreniyordu.
    """
    kinds = {
        column: _column_kind([str(row.get(column) or "") for row in rows]) for column in columns
    }
    typed: list[dict[str, Any]] = []
    for row in rows:
        entry: dict[str, Any] = {}
        for key, value in row.items():
            if key is None:
                # Basliktan fazla hucre: csv modulu `None` anahtarina toplar.
                continue
            text = "" if value is None else str(value)
            if not text.strip():
                entry[key] = None
                continue
            kind = kinds.get(key, "text")
            if kind == "int":
                entry[key] = int(text.strip())
            elif kind == "float":
                entry[key] = float(text.strip())
            else:
                entry[key] = text
        typed.append(entry)
    return typed


def _detect_delimiter(text: str, filename: str | None) -> str:
    """Ayirici: `.tsv` sekme; degilse baslik satirindaki en sik aday."""
    if filename and filename.lower().endswith(".tsv"):
        return "\t"
    header = text.split("\n", 1)[0]
    candidates = {",": header.count(","), "\t": header.count("\t"), ";": header.count(";")}
    best = max(candidates, key=lambda key: candidates[key])
    return best if candidates[best] > 0 else ","


def _read_csv(
    data: bytes, limit: int | None, *, filename: str | None = None
) -> tuple[list[str], list[dict[str, Any]]]:
    text = data.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text), delimiter=_detect_delimiter(text, filename))
    columns = list(reader.fieldnames or [])
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(reader):
        if limit is not None and index >= limit:
            break
        rows.append(dict(row))
    return columns, _infer_types(columns, rows)


def _count_csv_rows(data: bytes, *, filename: str | None = None) -> int:
    """CSV'deki veri satiri sayisi (baslik haric; tirnak icindeki satir sonlari tek satir)."""
    text = data.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text), delimiter=_detect_delimiter(text, filename))
    return max(0, sum(1 for _ in reader) - 1)


def _pick_csv(archive: zipfile.ZipFile, filename: str | None) -> str:
    """Arsivden okunacak CSV/TSV. Belirtilmemisse ilki (inspect ve import ayni)."""
    all_files = [name for name in archive.namelist() if not name.endswith("/")]
    names = [name for name in all_files if name.lower().endswith((".csv", ".tsv"))]
    if not names:
        raise ConflictError(
            "Arsivde CSV dosyasi yok; su an yalnizca CSV/TSV iceren Kaggle "
            "veri setleri iceri aktarilabiliyor.",
            code="no_csv_in_archive",
        )
    if filename:
        if filename in all_files and filename not in names:
            raise NotFoundError(
                f"'{filename}' arsivde var ama CSV/TSV degil; yalnizca CSV/TSV dosyalari "
                f"iceri aktarilabilir. Secenekler: {', '.join(names[:10])}",
                code="file_not_csv",
            )
        if filename not in names:
            raise NotFoundError(f"Arsivde '{filename}' yok. Secenekler: {', '.join(names[:10])}")
        return filename
    return names[0]


async def inspect_kaggle(ref: str, *, filename: str | None, token: str | None) -> dict[str, Any]:
    payload = await _kaggle_download(ref, token)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = [name for name in archive.namelist() if not name.endswith("/")]
        chosen = _pick_csv(archive, filename)
        with archive.open(chosen) as handle:
            data = handle.read()
        columns, rows = _read_csv(data, PREVIEW_ROW_LIMIT, filename=chosen)
        total_rows = _count_csv_rows(data, filename=chosen)
    return {
        "source_type": "kaggle",
        "ref": ref,
        "file": chosen,
        "total_rows": total_rows,
        "available_files": files[:50],
        "columns": columns,
        "rows": rows,
    }


async def fetch_kaggle_rows(
    ref: str, *, filename: str | None, limit: int, token: str | None
) -> tuple[list[dict[str, Any]], str]:
    """Satirlari ve GERCEKTEN okunan dosya adini doner.

    `filename` bossa inspect'teki ile ayni dosya (ilk CSV) secilir; eskiden
    import arsivde `''` adli dosyayi arayip dusuyordu.
    """
    payload = await _kaggle_download(ref, token)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        chosen = _pick_csv(archive, filename or None)
        with archive.open(chosen) as handle:
            _, rows = _read_csv(handle.read(), min(limit, MAX_IMPORT_ROWS), filename=chosen)
    return rows, chosen


# `json.dumps(..., ensure_ascii=False)` bu uc karakteri HAM birakir; oysa
# bircok okuyucu (Python'un `str.splitlines()` dahil) onlari satir sonu
# sayar ve gecerli bir JSONL satirini ikiye boler. Yazarken kacisli
# bicime cevrilirler; icerik degismez, yalnizca gosterimi guvenli olur.
_LINE_SEPARATORS = {"\u0085": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}


def to_jsonl(rows: list[dict[str, Any]]) -> bytes:
    lines: list[str] = []
    for row in rows:
        line = json.dumps(row, ensure_ascii=False)
        for raw, escaped in _LINE_SEPARATORS.items():
            if raw in line:
                line = line.replace(raw, escaped)
        lines.append(line)
    return ("\n".join(lines) + "\n").encode("utf-8")
