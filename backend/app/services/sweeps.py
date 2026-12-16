"""Hiperparametre taramasi: arama uzayindan deneme uretimi ve siralama.

Tasarim karari: **ayri bir kosturucu yoktur.** Bir deneme, normal bir
egitim isidir. Boylece her deneme on-ucustan, VRAM kapisindan, disk
esiginden, kuyruktan ve retention politikasindan AYNEN gecer; tek-GPU
kisiti da kendiliginden korunur (denemeler sirayla kosar).

Alternatif -- Optuna gibi bir kutuphane ve kendi yurutme dongusu --
platformun butun kapilarini ikinci kez, farkli bir yoldan uygulamak
zorunda birakirdi. Bir kapinin iki yerde tutulmasi, bu projede defalarca
ayni hataya yol acti: biri guncellenir, digeri unutulur.

Arama TAHMIN YURUTMEZ. Grid tam capraz carpimdir, random ise seed'li
ornektir. Bayesian arama (Optuna TPE gibi) daha az denemeyle daha iyi
sonuc bulur ama bir surrogate model tasir; onu eklemek, eklenen seyin
ne kadar guvenilir oldugunu da olcmeyi gerektirir. Su anki hali
DURUSTTUR: ne buldugunu ve nasil buldugunu aciklayabilir.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import re
from typing import Any

from app.core.errors import ValidationError

# Tek bir taramada kuyruga alinabilecek en fazla deneme. Tek GPU'da
# denemeler SIRAYLA kosar; 50 deneme x 5 dakika = 4 saatten fazla eder.
# Sinir, kazayla gunluk bir kuyruk olusturmayi engeller.
MAX_TRIALS = 50

# Bir alan icin en fazla kac deger. Uc alan x 5 deger = 125 kombinasyon;
# capraz carpim hizla buyur.
MAX_VALUES_PER_FIELD = 10

STRATEGIES = frozenset({"grid", "random"})

# Aralik tanimi anahtarlari. Taninmayan anahtar (or. `steps`) sessizce
# yok sayilsaydi kullanicinin istedigi aralik degil varsayilan uretilirdi.
RANGE_KEYS = frozenset({"min", "max", "count", "scale"})


def _number(field: str, spec: dict[str, Any], key: str) -> float:
    """Aralik sinirinin sayisal degeri; sayi degilse 422 (eskiden 500 donuyordu)."""
    value = spec.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValidationError(
            f"'{field}' araliginda {key} bir sayi olmalidir.",
            code="sweep_range_invalid",
            detail={"field": field},
        )
    return float(value)


def _range_values(field: str, spec: dict[str, Any]) -> list[Any]:
    """`{"min", "max", "count", "scale"}` araligini esit bolen degerler.

    `scale: "log"` buyukluk mertebesi taranan alanlar icindir (ogrenme orani):
    1e-5 ile 1e-3 arasi dogrusal bolununce 1e-5, 5.05e-4, 1e-3 cikar ve
    ortadaki buyukluk hic denenmez; logaritmik bolmede 1e-5, 1e-4, 1e-3.
    """
    unknown = sorted(set(spec) - RANGE_KEYS)
    if unknown:
        raise ValidationError(
            f"'{field}' araliginda taninmayan anahtar(lar): {', '.join(unknown)}. "
            f"Kabul edilenler: {', '.join(sorted(RANGE_KEYS))}.",
            code="sweep_space_invalid",
            detail={"field": field},
        )
    low, high = _number(field, spec, "min"), _number(field, spec, "max")
    raw_count = spec.get("count", 3)
    if (
        isinstance(raw_count, bool)
        or not isinstance(raw_count, int | float)
        or raw_count != int(raw_count)
    ):
        raise ValidationError(
            f"'{field}' araliginda count bir tam sayi olmalidir.",
            code="sweep_range_invalid",
            detail={"field": field},
        )
    count = int(raw_count)
    if count < 2:
        raise ValidationError(
            f"'{field}' araliginda count en az 2 olmalidir.",
            code="sweep_range_invalid",
            detail={"field": field},
        )
    if count > MAX_VALUES_PER_FIELD:
        raise ValidationError(
            f"'{field}' icin en fazla {MAX_VALUES_PER_FIELD} deger denenebilir; {count} istendi.",
            code="sweep_space_too_wide",
            detail={"field": field},
        )
    if not low < high:
        raise ValidationError(
            f"'{field}' araliginda min < max olmalidir.",
            code="sweep_range_invalid",
            detail={"field": field},
        )
    scale = spec.get("scale", "linear")
    if scale not in {"linear", "log"}:
        raise ValidationError(
            f"'{field}' araliginda scale 'linear' ya da 'log' olmalidir.",
            code="sweep_space_invalid",
            detail={"field": field},
        )
    if scale == "log":
        if low <= 0:
            raise ValidationError(
                f"'{field}' logaritmik araliginda min sifirdan buyuk olmalidir.",
                code="sweep_range_invalid",
                detail={"field": field},
            )
        ratio = high / low
        values = [float(f"{low * ratio ** (i / (count - 1)):.6g}") for i in range(count)]
    else:
        step = (high - low) / (count - 1)
        values = [round(low + step * i, 10) for i in range(count)]
    # Tam sayi sinirlari verildiyse tam sayi uretilir; aksi halde
    # `lora_r: 8.0` gibi degerler sablon dogrulamasina takilir.
    if isinstance(spec["min"], int) and isinstance(spec["max"], int):
        values = sorted({int(round(v)) for v in values})
    return values


def _values(field: str, spec: Any) -> list[Any]:
    """Bir alanin denenecek degerleri.

    Iki bicim kabul edilir:
      - liste: dogrudan denenecek degerler,
      - {"min", "max", "count", "scale"}: araligi esit (ya da logaritmik) bolen
        sayisal degerler.
    """
    if isinstance(spec, list):
        values = spec
    elif isinstance(spec, dict) and {"min", "max"} <= set(spec):
        values = _range_values(field, spec)
    else:
        raise ValidationError(
            f"'{field}' icin arama uzayi bir liste ya da {{min, max, count}} olmalidir.",
            code="sweep_space_invalid",
            detail={"field": field},
        )

    if not values:
        raise ValidationError(
            f"'{field}' icin deger verilmedi.", code="sweep_space_empty", detail={"field": field}
        )
    if len(values) > MAX_VALUES_PER_FIELD:
        raise ValidationError(
            f"'{field}' icin en fazla {MAX_VALUES_PER_FIELD} deger denenebilir; "
            f"{len(values)} verildi.",
            code="sweep_space_too_wide",
            detail={"field": field},
        )
    # Ayni deger iki kez: ayni deneme iki kez kosar, GPU saati bosa gider ve
    # siralamada ayni konfigurasyon iki satir olur.
    seen: set[str] = set()
    for value in values:
        key = json.dumps(value, sort_keys=True, default=str)
        if key in seen:
            raise ValidationError(
                f"'{field}' icin {key} degeri birden fazla kez verildi.",
                code="sweep_duplicate_values",
                detail={"field": field, "value": key},
            )
        seen.add(key)
    return values


def assert_fields_exist(template_key: str, search_space: dict[str, Any]) -> None:
    """Aranan alanlar sablonun KABUL ETTIGI alanlar mi.

    Olmayan bir alan tarandiginda her deneme `extra="forbid"` yuzunden
    tek tek reddediliyor, tarama "failed" olarak olusuyor ama yanit
    yine de 201 donuyordu: kullanici "tarama basladi" gorup sonuc
    bekliyordu. Uretilecek hicbir deneme calismayacaksa tarama HIC
    OLUSTURULMAMALIDIR.
    """
    from app.templates import get_template

    spec = get_template(template_key)
    allowed = set(spec.config_model.model_fields)
    unknown = sorted(set(search_space) - allowed)
    if unknown:
        raise ValidationError(
            f"'{template_key}' sablonunda olmayan alan(lar) taranamaz: {', '.join(unknown)}. "
            f"Kabul edilen alanlar: {', '.join(sorted(allowed))}",
            code="sweep_unknown_field",
            detail={"unknown": unknown, "available": sorted(allowed)},
        )


def _field_adapter(spec: Any, field: str) -> Any:
    """Alanin sablondaki tipi VE sinirlari (ge/le) ile dogrulayici."""
    from typing import Annotated

    from pydantic import TypeAdapter

    info = spec.config_model.model_fields[field]
    annotation = info.annotation
    if info.metadata:
        annotation = Annotated[annotation, *info.metadata]
    return TypeAdapter(annotation)


def _is_integer_field(spec: Any, field: str) -> bool:
    """Alan tam sayi mi (`int` ya da `int | None`); bool degil."""
    from typing import get_args

    annotation = spec.config_model.model_fields[field].annotation
    options = get_args(annotation) or (annotation,)
    kinds = {option for option in options if option is not type(None)}
    return kinds == {int}


def normalize_ranges(template_key: str, search_space: dict[str, Any]) -> dict[str, Any]:
    """Aralik sinirlarini alanin TIPINE gore duzeltir.

    `_range_values` iki sinir da tam sayi yazildiysa tam sayi uretir. Arayuz
    `0` ve `1`'i JSON'da tam sayi gonderdigi icin ondalikli bir alanda
    (`weight_decay` 0-1, 3 deger) 0, 0.5, 1 yerine yalnizca 0 ve 1
    deneniyordu. Ondalikli alanda sinirlar float'a, tam sayi alanda
    (`lora_r: 8.0`) int'e cevrilir; liste bicimi ve bilinmeyen alanlar
    oldugu gibi kalir.
    """
    from app.templates import get_template

    spec = get_template(template_key)
    normalized: dict[str, Any] = {}
    for field, value in search_space.items():
        bounded = (
            isinstance(value, dict)
            and {"min", "max"} <= set(value)
            and field in spec.config_model.model_fields
            and all(
                isinstance(value[key], int | float) and not isinstance(value[key], bool)
                for key in ("min", "max")
            )
        )
        if not bounded:
            normalized[field] = value
            continue
        if _is_integer_field(spec, field):
            if all(float(value[key]).is_integer() for key in ("min", "max")):
                value = {**value, "min": int(value["min"]), "max": int(value["max"])}
        else:
            value = {**value, "min": float(value["min"]), "max": float(value["max"])}
        normalized[field] = value
    return normalized


def assert_values_valid(template_key: str, search_space: dict[str, Any]) -> None:
    """Her denenecek deger alanin tipine ve sinirina uyuyor mu.

    Eskiden gecersiz deger (`learning_rate: "hizli"`, `lora_r: -1`) her
    denemede ayri ayri "Sablon konfigurasyonu gecersiz" diye reddediliyor,
    hangi alanin hangi degerinin sorun oldugu soylenmiyordu.
    """
    from pydantic import ValidationError as PydanticValidationError

    from app.templates import get_template

    spec = get_template(template_key)
    for field in sorted(search_space):
        adapter = _field_adapter(spec, field)
        for value in _values(field, search_space[field]):
            try:
                adapter.validate_python(value)
            except PydanticValidationError as exc:
                reason = exc.errors()[0].get("msg", "") if exc.errors() else str(exc)
                shown = json.dumps(value, default=str)
                raise ValidationError(
                    f"'{field}' icin {shown} degeri gecersiz: {reason}",
                    code="sweep_value_invalid",
                    detail={"field": field, "value": shown},
                ) from exc


def assert_base_config(template_key: str, base_config: dict[str, Any]) -> None:
    """Sabit ayarlar sablonun alanlari mi.

    Taninmayan bir anahtar her denemeyi `extra="forbid"` ile dusururdu;
    tarama "hicbir deneme kuyruga alinamadi" diye reddedilir ama neden
    anlasilmazdi.
    """
    from app.templates import get_template

    spec = get_template(template_key)
    unknown = sorted(set(base_config) - set(spec.config_model.model_fields))
    if unknown:
        raise ValidationError(
            f"Sabit ayarlarda '{template_key}' sablonunda olmayan alan(lar) var: "
            f"{', '.join(unknown)}.",
            code="sweep_base_config_invalid",
            detail={"unknown": unknown},
        )


def assert_not_preview_bound(template_key: str, search_space: dict[str, Any]) -> None:
    """Tokenizasyon onizlemesini belirleyen alanlar taranamaz.

    Onizleme onayi veri seti + taban model + bu alanlara baglidir; tarama
    TEK onay tasir. Bu alanlardan biri denemeden denemeye degisirse onay
    hicbirine uymaz ve her deneme `tokenization_preview_invalid` ile
    reddedilirdi.
    """
    from app.services.tokenization import PREVIEW_BINDING_FIELDS
    from app.templates import get_template

    if not get_template(template_key).requires_tokenization_preview:
        return
    bound = sorted(set(search_space) & set(PREVIEW_BINDING_FIELDS))
    if bound:
        raise ValidationError(
            "Tokenizasyon onizlemesini belirleyen alanlar taranamaz: "
            f"{', '.join(bound)}. Bu alanlari sabit ayarlarda belirleyin; tek onizleme "
            "onayi butun denemeleri kapsar.",
            code="sweep_preview_bound_field",
            detail={"fields": bound},
        )


def prepare(
    template_key: str,
    search_space: dict[str, Any],
    base_config: dict[str, Any],
    *,
    strategy: str,
    max_trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Taramayi sablona gore dogrular ve denemeleri acar.

    Uretilecek hicbir deneme calismayacaksa ya da sorun degerin kendisinde
    ise (tip, sinir, tekrar) tarama HIC OLUSTURULMAZ ve hangi alan oldugu
    soylenir; denemeye ozgu redler (VRAM, erken durdurma) ise taramaya
    gerekcesiyle yazilir.
    """
    assert_fields_exist(template_key, search_space)
    assert_base_config(template_key, base_config)
    assert_not_preview_bound(template_key, search_space)
    search_space = normalize_ranges(template_key, search_space)
    combinations = expand(search_space, strategy=strategy, max_trials=max_trials, seed=seed)
    assert_values_valid(template_key, search_space)
    return combinations


# --- Siralama metrigi ---------------------------------------------------------

# Sablonun degerlendirmede GERCEKTEN raporladigi metrikler; ilki varsayilan
# siralama metrigidir (`metric_semantics._TEMPLATE_PRIMARY` ile ayni sira).
# Eskiden metrik serbest metindi ve varsayilan `eval/loss` idi: tablo
# sablonu `eval/loss` uretmez (`eval/logloss`), yanlis yazilan bir ad da
# kabul ediliyordu. Tarama bitiyor, hicbir deneme siralanmiyordu.
SWEEP_METRICS: dict[str, tuple[str, ...]] = {
    "text-classification": (
        "eval/f1_macro",
        "eval/f1_micro",
        "eval/accuracy",
        "eval/pr_auc",
        "eval/loss",
    ),
    "token-classification": (
        "eval/f1_micro",
        "eval/f1_macro",
        "eval/precision",
        "eval/recall",
        "eval/accuracy",
        "eval/loss",
    ),
    "vision-classification": ("eval/f1_macro", "eval/accuracy", "eval/loss"),
    "audio-classification": ("eval/f1_macro", "eval/accuracy", "eval/loss"),
    "tabular-classification": (
        "eval/pr_auc",
        "eval/f1_macro",
        "eval/roc_auc",
        "eval/accuracy",
        "eval/f1_micro",
        "eval/logloss",
    ),
    "asr-whisper-lora": (
        "eval/wer_normalized",
        "eval/cer_normalized",
        "eval/wer_raw",
        "eval/cer_raw",
        "eval/loss",
    ),
    "cross-encoder-rerank": (
        "eval/ndcg_at_10",
        "eval/mrr_at_10",
        "eval/ndcg_at_5",
        "eval/mrr_at_5",
        "eval/pair_accuracy",
        "eval/pair_f1",
        "eval/loss",
    ),
    "embedding-finetune": (
        "eval/mrr",
        "eval/recall@10",
        "eval/recall@5",
        "eval/recall@1",
        "eval/loss",
    ),
    "llm-sft-lora": ("eval/loss", "eval/perplexity"),
    "llm-continued-pretrain": ("eval/perplexity", "eval/loss"),
    "llm-orpo-lora": (
        "eval/rewards/accuracies",
        "eval/rewards/margins",
        "eval/loss",
        "eval/nll_loss",
    ),
}

# k'si yapilandirilabilen metrik aileleri (degerlendirme k listesi config'te).
_METRIC_FAMILIES: dict[str, tuple[re.Pattern[str], ...]] = {
    "cross-encoder-rerank": (re.compile(r"^eval/(ndcg|mrr)_at_\d+$"),),
    "embedding-finetune": (re.compile(r"^eval/recall@\d+$"),),
}


def metric_options(template_key: str) -> list[str]:
    return list(SWEEP_METRICS.get(template_key, ("eval/loss",)))


def normalize_metric_key(template_key: str, key: str | None) -> str:
    """Siralama metrigini `eval/<ad>` bicimine getirir; sablon uretmiyorsa 422.

    `f1_macro`, `eval_f1_macro` ve `eval/f1_macro` ayni metriktir. Bos ise
    sablonun dogal metrigi secilir.
    """
    from app.services.metric_semantics import strip_prefix

    options = metric_options(template_key)
    raw = (key or "").strip()
    if not raw:
        return options[0]
    candidate = f"eval/{strip_prefix(raw)}"
    if candidate in options or any(
        pattern.match(candidate) for pattern in _METRIC_FAMILIES.get(template_key, ())
    ):
        return candidate
    raise ValidationError(
        f"'{raw}' metrigi '{template_key}' sablonunun raporladigi metrikler arasinda degil. "
        f"Secenekler: {', '.join(options)}.",
        code="sweep_metric_unknown",
        detail={"metric": raw, "available": ", ".join(options)},
    )


def metric_value(metrics: dict[str, Any], key: str) -> float | None:
    """Denemenin son metriklerinde siralama metrigi (`eval/x` ya da `eval_x`)."""
    for candidate in (key, key.replace("eval/", "eval_", 1)):
        value = metrics.get(candidate)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    return None


def reported_metrics(metrics_by_trial: list[dict[str, Any]]) -> list[str]:
    """Denemelerin gercekten urettigi degerlendirme metrikleri (sistem sayilari haric)."""
    from app.services.metric_semantics import is_system_metric

    found: set[str] = set()
    for metrics in metrics_by_trial:
        for key, value in metrics.items():
            if not key.startswith("eval/") or is_system_metric(key):
                continue
            if isinstance(value, int | float) and not isinstance(value, bool):
                found.add(key)
    return sorted(found)


def expand(
    search_space: dict[str, Any],
    *,
    strategy: str = "grid",
    max_trials: int = MAX_TRIALS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Arama uzayini deneme konfigurasyonlarina acar.

    `grid` tam capraz carpimdir ve siniri asarsa REDDEDILIR - sessizce
    kirpmak, kullanicinin istedigi taramayi yapmadigimiz halde yaptik
    demek olurdu. `random` ise seed'li ve TEKRARSIZ ornektir.
    """
    if strategy not in STRATEGIES:
        raise ValidationError(
            f"Bilinmeyen strateji: '{strategy}'. Secenekler: {', '.join(sorted(STRATEGIES))}.",
            code="sweep_strategy_unknown",
        )
    if not search_space:
        raise ValidationError("Arama uzayi bos.", code="sweep_space_empty")
    if not 1 <= max_trials <= MAX_TRIALS:
        raise ValidationError(
            f"max_trials 1 ile {MAX_TRIALS} arasinda olmalidir.", code="sweep_trials_invalid"
        )

    fields = sorted(search_space)
    grids = [_values(field, search_space[field]) for field in fields]
    total = 1
    for values in grids:
        total *= len(values)

    if strategy == "grid":
        if total > max_trials:
            raise ValidationError(
                f"Tam capraz carpim {total} deneme uretir, sinir {max_trials}. "
                "Arama uzayini daraltin ya da strategy='random' secin.",
                code="sweep_grid_too_large",
            )
        combinations = list(itertools.product(*grids))
    else:
        rng = random.Random(seed)
        combinations = list(itertools.product(*grids))
        rng.shuffle(combinations)
        combinations = combinations[:max_trials]

    return [dict(zip(fields, combo, strict=True)) for combo in combinations]


# Henuz karara baglanmamis deneme durumlari. `orphaned` da buradadir:
# kosturucu geri gelip isi tamamlayabilir; tarama erkenden "bitti" denmez.
_UNDECIDED_TRIAL_STATUSES = frozenset({"queued", "preparing", "running", "orphaned"})


def final_sweep_status(trial_statuses: list[str]) -> str | None:
    """Butun denemeler karara baglandiysa taramanin son durumu; yoksa None.

    En az bir deneme tamamlandiysa `completed` (arama bir sonuc verdi;
    dusenler ozetin `failures` bolumunde sayilir), hicbiri tamamlanmadiysa
    `failed`.
    """
    if not trial_statuses or any(s in _UNDECIDED_TRIAL_STATUSES for s in trial_statuses):
        return None
    return "completed" if "completed" in trial_statuses else "failed"


async def refresh_status(session: Any, sweep_id: Any) -> str | None:
    """Denemeler bittiyse taramanin durumunu gunceller (BUG-18).

    Durum eskiden yalnizca olusturmada yaziliyordu: butun denemeler
    bittikten sonra da tarama `running` gorunuyordu. Bir deneme her terminal
    duruma gectiginde (kosturucu hukmu, kuyrukta iptal) cagrilir.
    """
    from sqlalchemy import select

    from app.db.base import utcnow
    from app.models.sweep import HyperparameterSweep
    from app.models.training import TrainingJob

    sweep = (
        await session.execute(select(HyperparameterSweep).where(HyperparameterSweep.id == sweep_id))
    ).scalar_one_or_none()
    if sweep is None:
        return None
    rows = await session.execute(select(TrainingJob.status).where(TrainingJob.sweep_id == sweep_id))
    statuses = [str(status) for status in rows.scalars()]
    final = final_sweep_status(statuses)
    if final is None:
        # Bitmis taramaya yeni deneme girdi (OOM sonrasi kucultulmus yeniden
        # deneme): tarama yeniden acilir, deneme bitince yeniden karara baglanir.
        if sweep.status in {"completed", "failed"}:
            sweep.status = "running"
            sweep.finished_at = None
        return str(sweep.status)
    if sweep.status != final:
        sweep.status = final
        sweep.finished_at = utcnow()
    return final


def rank_trials(trials: list[dict[str, Any]], metric_key: str) -> list[dict[str, Any]]:
    """Denemeleri metrige gore siralar; yon `registry.is_better`ten gelir.

    Metrigi olmayan denemeler LISTEDEN ATILMAZ, sona konur ve `rank`
    almazlar: "kotu sonuc" ile "sonuc yok" ayni sey degildir.
    """
    from app.services.metric_semantics import lower_is_better as _lower

    lower_is_better = _lower(metric_key)
    scored = [t for t in trials if isinstance(t.get("metric_value"), int | float)]
    unscored = [t for t in trials if not isinstance(t.get("metric_value"), int | float)]
    scored.sort(key=lambda t: float(t["metric_value"]), reverse=not lower_is_better)
    for index, trial in enumerate(scored, start=1):
        trial["rank"] = index
    for trial in unscored:
        trial["rank"] = None
    return scored + unscored


# Kazananin farki, denemeler arasi yayiliminin bu oranindan kucukse
# siralama bir sonraki seed'de degisebilir.
NARROW_MARGIN_RATIO = 0.10


def summarize(
    trials: list[dict[str, Any]],
    metric_key: str,
    *,
    sweep: Any | None = None,
) -> dict[str, Any]:
    """Taramanin ozeti: ne bulundu, NE KADARA bulundu, ne kadar kesin.

    En iyi denemeyi soylemek yetmez. Uc sey daha gerekir:

    **Butce.** Tarama kac deneme istedi, kacini kuyruga alabildi, kaci
    dustu ve toplam ne kadar surdu. Bu sayilar olmadan "en iyi
    konfigurasyon bu" cumlesi, aramanin ne kadarinin gerceklestigini
    gizler. Yarisi OOM ile dusmus bir taramanin kazanani, aramanin
    kazanani degil AYAKTA KALANIN kazananidir.

    **Tekrarlanabilirlik.** Strateji ve seed yazili olmadan ayni tarama
    ikinci kez uretilemez. `random` stratejisinde seed dogrudan hangi
    kombinasyonlarin denendigini belirler.

    **Belirsizlik.** Kazanan ile ikinci arasindaki fark, denemeler arasi
    yayilimin yaninda kucukse siralama gurultu olabilir. Bu zaten
    `margin_is_narrow` ile soyleniyordu; simdi buna "kac deneme
    kazananin farkindan daha yakin" sayisi eklendi - dar bir farkta
    kac adayin gercekte ayirt edilemedigini gosterir.
    """
    ranked = rank_trials(trials, metric_key)
    scored = [t for t in ranked if t.get("rank")]
    statuses: dict[str, int] = {}
    for trial in trials:
        statuses[str(trial.get("status"))] = statuses.get(str(trial.get("status")), 0) + 1

    # Dusen denemeler SESSIZCE gecilmez: kac tanesi ve NEDEN. Kullanicinin
    # iptal ettigi deneme dusmus sayilmaz; durum sayimlarinda gorunur.
    failures: dict[str, int] = {}
    for trial in trials:
        code = trial.get("error_code")
        if code and code != "cancelled":
            failures[str(code)] = failures.get(str(code), 0) + 1

    durations = [
        float(t["duration_seconds"])
        for t in trials
        if isinstance(t.get("duration_seconds"), int | float)
    ]

    from app.services.comparison import lower_is_better

    summary: dict[str, Any] = {
        "metric_key": metric_key,
        # Yon backend'den gelir; arayuz kendi listesini tutsaydi ikisi
        # zamanla ayrisirdi.
        "lower_is_better": lower_is_better(metric_key),
        "trial_count": len(trials),
        "scored_count": len(scored),
        "statuses": statuses,
        "best": scored[0] if scored else None,
        "trials": ranked,
        "budget": {
            # Olculmeyen sure UYDURULMAZ; kac denemede olculdugu yazilir.
            "measured_trials": len(durations),
            "total_seconds": round(sum(durations)) if durations else None,
            "mean_seconds": round(sum(durations) / len(durations)) if durations else None,
            "max_seconds": round(max(durations)) if durations else None,
        },
        "failures": {
            "count": sum(failures.values()),
            "by_code": failures,
            # Puani olmayan ama dusmemis denemeler: hala kosuyor ya da
            # metrigi uretmemis olabilirler. "Kotu sonuc" ile "sonuc yok"
            # ayni sey degildir.
            "unscored_count": len(trials) - len(scored),
        },
    }

    if sweep is not None:
        summary["reproduction"] = {
            "strategy": getattr(sweep, "strategy", None),
            "seed": getattr(sweep, "seed", None),
            "requested_trials": getattr(sweep, "requested_trials", None),
            "queued_trials": getattr(sweep, "queued_trials", None),
            "search_space": getattr(sweep, "search_space_json", None),
            # On-ucusun reddettigi kombinasyonlar: aramanin
            # GERCEKLESMEYEN kismi.
            "rejected": list(getattr(sweep, "rejected_json", None) or []),
        }
        requested = getattr(sweep, "requested_trials", 0) or 0
        queued = getattr(sweep, "queued_trials", 0) or 0
        summary["reproduction"]["coverage"] = (
            round(len(scored) / requested, 4) if requested else None
        )
        summary["reproduction"]["rejected_count"] = max(0, requested - queued)

    if len(scored) >= 2:
        first = float(scored[0]["metric_value"])
        second = float(scored[1]["metric_value"])
        spread = [float(t["metric_value"]) for t in scored]
        margin = abs(first - second)
        value_range = max(spread) - min(spread)
        summary["margin"] = round(margin, 6)
        summary["range"] = round(value_range, 6)
        summary["margin_is_narrow"] = value_range > 0 and margin < value_range * NARROW_MARGIN_RATIO
        # Kazanandan, kazananin farkindan DAHA YAKIN olan denemeler.
        # Bunlar pratikte ayirt edilemeyen adaylardir; "kazanan" tek
        # basina sunulursa bu adaylar gorunmez olur.
        summary["indistinguishable_count"] = sum(
            1 for value in spread[1:] if abs(value - first) <= margin
        )
        if summary["margin_is_narrow"]:
            summary["margin_note"] = (
                f"Kazananin farki ({margin:.6g}) denemeler arasi yayiliminin "
                f"({value_range:.6g}) %{NARROW_MARGIN_RATIO * 100:.0f}'inden kucuk. "
                "Bu siralama bir sonraki seed'de degisebilir; kazanani kalici "
                "bir karar olarak almayin."
            )
    return summary
