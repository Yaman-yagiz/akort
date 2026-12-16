"""LLM-as-judge: rubrikli puanlama ve yargicin KENDI guvenilirligi.

Neden gerekli
-------------
Uretken gorevlerde `exact_match` neredeyse her zaman sifirdir ve ROUGE-L
kelime ortusmesini olcer, talimat takibini degil. Iki cevaptan hangisinin
DAHA IYI oldugunu bu metrikler soylemez.

Neden dikkatli olmak gerekiyor
------------------------------
Yargic da bir modeldir. Kendi belirsizligini, kendi onyargisini ve kendi
hatasini tasir. Bir sayi uretmesi, o sayinin bir sey olctugu anlamina
gelmez. Bu yuzden burada uc sey ZORUNLUDUR:

1. **Deterministiklik.** Sicaklik sifir, ornekleme kapali. Ayni cevap
   iki kez puanlandiginda ayni sayi cikmalidir; aksi halde iki kez
   bakilan bir rapor iki farkli sonuc gosterir.

2. **Kimlik.** Hangi model, hangi rubrik, hangi olcek. Yargic
   degistiginde puanlar KARSILASTIRILAMAZ; bunu bilmek icin neyin
   kullanildigi yazili olmalidir.

3. **Gecerlilik kontrolu.** Yargicin kendisi olculur:
   - `parse_failure_rate`: kac cevabi okunamadi,
   - puan dagilimi: her seye 5 veren bir yargic hicbir sey soylemez,
   - **referans kontrolu**: altin cevabin kendisi puanlanir. Iyi bir
     yargic onu modelin cevabindan YUKSEK puanlamalidir. Aradaki fark
     kapaliysa yargic ayirt etmiyordur ve puanina guvenilmez.
   - **pozisyon takasi**: iki cevap IKI SIRAYLA da karsilastirilir.
     Ayrintisi asagida.

Determinizm neden yetmiyor
--------------------------
Yukaridaki birinci madde (determinizm) olculuyordu ve tutuyordu. Ama
21 yargic, 9 saglayici ve yaklasik 541.000 yargi uzerinde yapilan
sistematik calisma (arXiv 2606.19544) su bulguyu veriyor:

    Tekrar-testi guvenilirligi >0.95 olan IKI URETIM YARGICINDA,
    ciddi pozisyon yanliligi (>0.10) ayni anda bulundu.

Bizim olctugumuz sey tam olarak tekrar-testi guvenilirligiydi. Yani
"guvenilir" dedigimiz bir yargic pozisyon yanlisi olabilir ve bunu
goremiyorduk.

Pozisyon takasi ayni ciftin iki cevabini iki SIRAYLA da sorar. Yargic
icerige bakiyorsa iki sirada da ayni cevabi secer. Pozisyona bakiyorsa
ikisinde de AYNI KONUMU secer ve iki yanit birbiriyle celisir. Olcum
bu celiskiyi sayar; sayilan sey bir goru degil, gozlemdir.

Tasarim notu: istem (prompt) sablonu BURADA uretilir ve spec icinde
kosturucuya gonderilir. Kosturucu yalnizca yerine koyar. Boylece rubrik
bicimi tek yerde tanimlidir; iki kopya birbirinden ayrilamaz.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from app.core.errors import ValidationError

# Rubrik olcegi. Alt sinir 1'dir: 0, "puanlanamadi" icin ayrilmistir ve
# ikisi karistirilirsa ortalama sessizce asagi kayar.
MIN_SCALE = 1
MAX_SCALE = 10
DEFAULT_SCALE = (1, 5)

# Yargic yalnizca bir sayi yazmalidir; uzun gerekce hem yavastir hem de
# ayristirmayi zorlastirir.
DEFAULT_MAX_NEW_TOKENS = 8

# Pozisyon takasinin AYRI butcesi var ve daha genis.
#
# Canli olculdu: 8 token ile Qwen2.5-1.5B takas isteminde "**DAHA IYI
# CEV" yazip butceyi tuketiyor ve rakama hic gelmiyordu. Sekiz ciftin
# sekizi de okunamadi.
#
# Neden ayri: puanlama istemi TEK BIR SAYI istiyor ve modeller ona
# dogrudan rakamla yanit veriyor. Takas istemi bir SECIM istiyor ve
# modeller once basligi tekrarlayip sonra secimi yaziyor. Iki farkli
# cikti bicimi, iki farkli butce demektir; tek butce paylasmalari
# olcumun kendisini dusuruyordu.
DEFAULT_PAIRWISE_MAX_NEW_TOKENS = 24

# En fazla kac olcut. Uzun rubrik istemi sisirir ve kucuk modeller
# sonunu gormez.
MAX_CRITERIA = 6

# Referans kontrolu icin ornek sayisi. Tum sette yapmak maliyeti iki
# katina cikarir; ayirt etme yetisini olcmek icin bir ornek yeterlidir.
DEFAULT_REFERENCE_PROBE = 20

# Pozisyon takasi icin ornek sayisi. Her ornek IKI cagri demektir
# (iki sira), yani 20 ornek 40 cagri eder. Tum sette yapmak puanlama
# maliyetini ikiye katlardi ve yanliligi olcmek icin gerekmiyor:
# yanlilik yargicin ozelligidir, ornegin degil.
DEFAULT_POSITION_PROBE = 20

# Bu sayinin altinda pozisyon oraninin kendisi gurultudur. 20 ornekte
# +-0.10'luk bir sapma ~%37 olasilikla sanstan cikar; olcum yapilir ama
# "az ornek" olarak isaretlenir.
MIN_POSITION_PROBE = 20

# Literaturdeki ciddi yanlilik esigi: ilk konumun secilme oraninin
# 0.5'ten sapmasi. arXiv 2606.19544 bu esigi asan iki URETIM yargici
# buldu - ve ikisi de tekrar-testi guvenilirliginden gecmisti.
POSITION_BIAS_THRESHOLD = 0.10

# Iki siranin birbiriyle celisme orani. Bunun uzeri, yargicin ayni
# ciftte iki farkli karar verdigi anlamina gelir.
CONFLICT_RATE_THRESHOLD = 0.20

PROMPT_TEMPLATE = """Sen tarafsiz bir degerlendiricisin.
Asagidaki cevabi verilen olcute gore puanla.

OLCUT: {criterion}
{criterion_description}

SORU:
{prompt}

BEKLENEN CEVAP:
{reference}

DEGERLENDIRILECEK CEVAP:
{answer}

{low}-{high} arasinda TEK BIR TAM SAYI yaz. Baska hicbir sey yazma.
PUAN:"""

# Pozisyon takasi istemi. Puanlama isteminden AYRIDIR ve puanlari
# etkilemez: burada sorulan sey "kac puan" degil, "hangisi daha iyi".
#
# Beraberlik secenegi BILINCLI OLARAK yok. Ucuncu bir secenek,
# kararsiz bir yargicin her iki sirada da "beraberlik" diyerek
# yanliligini gizlemesine izin verirdi; zorunlu secim, yanliligi
# gorunur kilar.
PAIRWISE_TEMPLATE = """Sen tarafsiz bir degerlendiricisin.
Asagidaki iki cevaptan hangisi verilen olcute gore DAHA IYI?

OLCUT: {criterion}
{criterion_description}

SORU:
{prompt}

CEVAP 1:
{answer_a}

CEVAP 2:
{answer_b}

Yalnizca 1 ya da 2 yaz. Baska hicbir sey yazma.
DAHA IYI CEVAP:"""


def _criterion_list(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise ValidationError(
            "Yargic rubrigi en az bir olcut icermelidir.", code="judge_rubric_empty"
        )
    if len(raw) > MAX_CRITERIA:
        raise ValidationError(
            f"Rubrik en fazla {MAX_CRITERIA} olcut icerebilir; {len(raw)} verildi.",
            code="judge_rubric_too_long",
        )
    criteria: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValidationError(
                "Her olcut {key, description} biciminde olmalidir.", code="judge_rubric_invalid"
            )
        key = str(item.get("key") or "").strip()
        description = str(item.get("description") or "").strip()
        if not key or not description:
            raise ValidationError(
                "Her olcut bir 'key' ve bir 'description' tasimalidir.",
                code="judge_rubric_invalid",
            )
        if key in seen:
            raise ValidationError(
                f"Rubrikte tekrarlanan olcut: '{key}'.", code="judge_rubric_duplicate"
            )
        seen.add(key)
        criteria.append({"key": key, "description": description})
    return criteria


def resolve(
    config: dict[str, Any], *, model_ref: str | None, runtime: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Suite yapilandirmasindan cozumlenmis yargic blogu.

    Yargic kapaliysa None doner. Acikken model referansi YOKSA hata
    verilir: sessizce kapatmak, kullanicinin istedigi olcumu yapmadan
    rapor uretmek olurdu.
    """
    raw = config.get("judge")
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return None

    if not model_ref:
        raise ValidationError(
            "LLM-as-judge acik ama yargic modeli secilmedi. "
            "metric_config.judge.base_model_id veya judge.model_ref verin.",
            code="judge_model_required",
        )

    criteria = _criterion_list(raw.get("rubric"))
    scale = raw.get("scale") or list(DEFAULT_SCALE)
    if (
        not isinstance(scale, list)
        or len(scale) != 2
        or not all(isinstance(v, int) for v in scale)
        or not (MIN_SCALE <= scale[0] < scale[1] <= MAX_SCALE)
    ):
        raise ValidationError(
            f"Olcek [alt, ust] biciminde ve {MIN_SCALE}..{MAX_SCALE} araliginda olmalidir.",
            code="judge_scale_invalid",
        )

    probe = int(raw.get("reference_probe", DEFAULT_REFERENCE_PROBE))
    if probe < 0:
        raise ValidationError("reference_probe negatif olamaz.", code="judge_probe_invalid")

    position_probe = int(raw.get("position_probe", DEFAULT_POSITION_PROBE))
    if position_probe < 0:
        raise ValidationError("position_probe negatif olamaz.", code="judge_probe_invalid")

    resolved = {
        "model_ref": model_ref,
        "rubric": criteria,
        "scale": list(scale),
        "max_new_tokens": int(raw.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
        # Sicaklik AYARLANAMAZ. Rastgelelik, ayni cevabin iki kez farkli
        # puan almasi demektir; rapor tekrar edilebilir olmazdi.
        "deterministic": True,
        "prompt_template": PROMPT_TEMPLATE,
        "reference_probe": probe,
        "pairwise_template": PAIRWISE_TEMPLATE,
        "pairwise_max_new_tokens": int(
            raw.get("pairwise_max_new_tokens", DEFAULT_PAIRWISE_MAX_NEW_TOKENS)
        ),
        "position_probe": position_probe,
        "quantization": raw.get("quantization", "none"),
    }
    if runtime:
        # Yargic bir cikarim oturumunda calisiyor: motor ve agirlik bicimi puanlari
        # etkiler (bf16 transformers ile NVFP4 vLLM ayni yargic degildir).
        resolved["runtime"] = runtime
    resolved["fingerprint"] = fingerprint(resolved)
    return resolved


def fingerprint(resolved: dict[str, Any]) -> str:
    """Yargicin kimligi: model + rubrik + olcek + istem.

    Bunlardan biri degisirse puanlar ONCEKILERLE KARSILASTIRILAMAZ.
    Parmak izi, trend grafiginde elma ile armut kiyaslanmasini onler.
    """
    # Pozisyon takasi istemi BILINCLI OLARAK parmak izinin disindadir.
    # Parmak izi puanlarin karsilastirilabilirligini isaretler; takas
    # istemi puan uretmez, yargicin kendisini olcer. Iceri alinsaydi
    # bu olcumun eklenmesi TUM gecmis puanlari karsilastirilamaz
    # gosterirdi - oysa puanlar degismedi.
    payload = {
        "model_ref": resolved["model_ref"],
        "rubric": resolved["rubric"],
        "scale": resolved["scale"],
        "prompt_template": resolved["prompt_template"],
    }
    # Oturumda calisan yargicin motoru kimlige girer; konteyner yargicinin parmak
    # izi (alan yokken) eskisiyle aynidir.
    runtime = resolved.get("runtime")
    if runtime:
        payload["runtime"] = {k: runtime.get(k) for k in ("engine", "quantization")}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def summarize_position_probe(pairs: Any) -> dict[str, Any] | None:
    """Pozisyon takasi gozlemlerinden yanlilik olcusu uretir.

    `pairs`: konteynerin yazdigi ham gozlemler. Her oge iki karar
    tasir - `first_order` (cevap 1 = model, cevap 2 = altin) ve
    `second_order` (sira ters). Degerler 1, 2 ya da okunamadiysa None.

    Hesap NEDEN burada
    ------------------
    Gozlem konteynerden gelir, hesap backend'de yapilir. Ayni ayrim
    puanlarda da var (`score_judge` sayilari tahminlerden yeniden
    hesaplar). Nedeni: konteyner bir sayi yazsaydi, o sayinin nasil
    uretildigi kontrol edilemezdi ve konteyner surumleri arasinda
    sessizce degisebilirdi.

    Uc olcu
    -------
    `first_position_rate`: iki cagrinin toplaminda ILK konumun secilme
    orani. Icerige bakan bir yargicta 0.5'tir - ayni icerik bir kez
    birinci, bir kez ikinci siradadir. Sapma dogrudan pozisyon
    yanliligidir.

    `conflict_rate`: iki siranin FARKLI icerigi secme orani. Yargic
    tutarliysa sifirdir.

    `reference_win_rate`: iki sirada da ayni karari veren orneklerde
    altin cevabin kazanma orani. Bu bir dogruluk sinyalidir: altin
    cevap modelin cevabindan genellikle iyidir; yargic bunu bulamiyorsa
    ayirt etmiyordur.
    """
    if not isinstance(pairs, list) or not pairs:
        return None

    considered = 0
    unreadable = 0
    first_position_picks = 0
    decisions = 0
    conflicts = 0
    consistent = 0
    reference_wins = 0

    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        considered += 1
        first = pair.get("first_order")
        second = pair.get("second_order")
        if first not in (1, 2) or second not in (1, 2):
            # Okunamayan karar bir tercih DEGILDIR; orana katilmaz ama
            # sayilir - yuksek oran yargicin bu ise uygun olmadigini
            # gosterir.
            unreadable += 1
            continue
        decisions += 2
        first_position_picks += (1 if first == 1 else 0) + (1 if second == 1 else 0)

        # Ilk sirada 1 = model, 2 = altin. Ikinci sirada ters.
        chose_model_first = first == 1
        chose_model_second = second == 2
        if chose_model_first != chose_model_second:
            conflicts += 1
        else:
            consistent += 1
            if not chose_model_first:
                reference_wins += 1

    if decisions == 0:
        # Olcum yapilamadi: NEDENINI gosterebilmek icin yargicin ham
        # cevaplarindan birkac ornek tasinir. "Okunamadi" demek yetmez -
        # yargic sustu mu, baska bir sey mi yazdi, olcek disina mi cikti
        # sorusuna yanit vermeyen bir rapor duzeltilemez.
        samples = [
            str(pair.get("first_raw") or pair.get("second_raw") or "")[:200]
            for pair in pairs
            if isinstance(pair, dict) and (pair.get("first_raw") or pair.get("second_raw"))
        ]
        return {
            "measured": False,
            "pair_count": considered,
            "unreadable_count": unreadable,
            "reason": "Yargic hicbir ciftte okunabilir bir tercih belirtmedi.",
            # Arayuz metni bu koddan kendi dilinde kurar; `reason` API
            # istemcileri icin ASCII Turkce yedektir.
            "reason_code": "position_no_decision",
            "samples": samples[:3],
        }

    pair_count = decisions // 2
    first_position_rate = first_position_picks / decisions
    conflict_rate = conflicts / pair_count
    bias = abs(first_position_rate - 0.5)

    summary: dict[str, Any] = {
        "measured": True,
        "pair_count": pair_count,
        "unreadable_count": unreadable,
        "first_position_rate": round(first_position_rate, 4),
        "position_bias": round(bias, 4),
        "conflict_rate": round(conflict_rate, 4),
        "consistent_count": consistent,
        "reference_win_rate": (round(reference_wins / consistent, 4) if consistent else None),
        "bias_threshold": POSITION_BIAS_THRESHOLD,
        "conflict_threshold": CONFLICT_RATE_THRESHOLD,
        # Az ornekte oranin kendisi gurultudur; olcum yapilir ama
        # uzerine karar kurulmaz.
        "underpowered": pair_count < MIN_POSITION_PROBE,
    }
    summary["position_biased"] = bias > POSITION_BIAS_THRESHOLD
    summary["inconsistent"] = conflict_rate > CONFLICT_RATE_THRESHOLD

    # Her uyari iki bicimde tasinir: `warnings` (ASCII Turkce metin; API
    # istemcileri ve eski arayuz icin) ve `warning_items` (makine okunur
    # kod + metni kurmaya yeten sayilar; arayuz cumleyi kendi dilinde
    # kurar). Ikisi ayni dongude uretilir ki birbirinden sapmasin.
    warnings: list[str] = []
    items: list[dict[str, Any]] = []
    if summary["position_biased"]:
        first_preferred = first_position_rate > 0.5
        preferred = "ilk" if first_preferred else "ikinci"
        warnings.append(
            f"Yargic {preferred} siradaki cevabi sistematik olarak tercih ediyor "
            f"(ilk konum orani {first_position_rate:.2f}, tarafsiz deger 0.50). "
            "Puanlari karsilastirmada kullanmadan once rubrigi ya da yargic "
            "modelini degistirin."
        )
        items.append(
            {
                "code": "position_biased",
                "params": {
                    "variant": "first" if first_preferred else "second",
                    "first_position_rate": round(first_position_rate, 2),
                },
            }
        )
    if summary["inconsistent"]:
        warnings.append(
            f"Ayni ciftte iki sirada iki farkli karar verilmis "
            f"(celiski orani {conflict_rate:.2f}). Yargic tutarli bir tercih uretmiyor."
        )
        items.append(
            {"code": "position_inconsistent", "params": {"conflict_rate": round(conflict_rate, 2)}}
        )
    if summary["underpowered"]:
        warnings.append(
            f"Yalnizca {pair_count} cift karsilastirildi; bu sayida oranin kendisi "
            f"gurultudur. En az {MIN_POSITION_PROBE} cift onerilir."
        )
        items.append(
            {
                "code": "position_underpowered",
                "params": {"pair_count": pair_count, "minimum_pairs": MIN_POSITION_PROBE},
            }
        )
    if warnings:
        summary["warnings"] = warnings
        summary["warning_items"] = items
    return summary
