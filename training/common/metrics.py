"""Degerlendirme metrikleri - `backend/app/services/metrics_compute.py` KOPYASI.

Bu dosya elle duzenlenmez. Tek dogruluk kaynagi backend'deki modul'dur;
`scripts/sync_metrics.py` ile senkronize edilir ve
`backend/tests/test_metrics_parity.py` iki dosyanin ayni oldugunu dogrular.
Boylece egitim container'i ile backend ayni mantigi kullanir.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

import numpy as np

# --- Siniflandirma ---------------------------------------------------------


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> list[list[int]]:
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for actual, predicted in zip(y_true, y_pred, strict=True):
        if actual in index and predicted in index:
            matrix[index[actual]][index[predicted]] += 1
    return matrix


def per_class_scores(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for label in labels:
        tp = sum(1 for a, p in zip(y_true, y_pred, strict=True) if a == label and p == label)
        fp = sum(1 for a, p in zip(y_true, y_pred, strict=True) if a != label and p == label)
        fn = sum(1 for a, p in zip(y_true, y_pred, strict=True) if a == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": tp + fn,
        }
    return out


def f1_scores(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, float]:
    """F1 (makro, mikro, agirlikli) ve accuracy.

    Mikro F1 accuracy ile AYNI SEY DEGILDIR; ikisi yalnizca her tahmin
    `labels` icindeyken esittir. Etiket kumesi disindaki bir tahmin
    (ornegin ayristirilamayan bir cevap) accuracy'de yalnizca "yanlis"
    sayilir; mikro F1'de hicbir sinifin yanlis pozitifi DEGILDIR ama
    gercek sinifin yanlis negatifidir. Eskiden `f1_micro = accuracy`
    varsayiliyordu: sklearn 0.8256 derken biz 0.7967 diyorduk. Artik
    TP/FP/FN'den hesaplanir (sklearn `labels=...` ile ayni tanim).
    """
    per_class = per_class_scores(y_true, y_pred, labels)
    macro = sum(v["f1"] for v in per_class.values()) / max(1, len(per_class))
    total_support = sum(v["support"] for v in per_class.values()) or 1
    weighted = sum(v["f1"] * v["support"] for v in per_class.values()) / total_support
    label_set = set(labels)
    tp = fp = fn = 0
    for actual, predicted in zip(y_true, y_pred, strict=True):
        if actual == predicted:
            if actual in label_set:
                tp += 1
            continue
        if predicted in label_set:
            fp += 1
        if actual in label_set:
            fn += 1
    micro = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 0.0
    correct = sum(1 for a, p in zip(y_true, y_pred, strict=True) if a == p)
    accuracy = correct / max(1, len(y_true))
    return {
        "f1_macro": round(macro, 6),
        "f1_micro": round(micro, 6),
        "f1_weighted": round(weighted, 6),
        "accuracy": round(accuracy, 6),
    }


def _binary_clf_curve(
    y_true: list[int], y_score: list[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FARKLI esik basina birikimli (yanlis pozitif, dogru pozitif, esik).

    Esit skorlar TEK esikte gruplanir. Eskiden her ornek ayri bir esikti:
    esit skorlu orneklerin sirasi `argsort`'a bagliydi, ayni veri
    karistirilinca AUC degisiyordu (0.7291 -> 0.7382) ve sabit skorda AUC
    0.44 cikiyordu (dogrusu 0.50). Artik egrideki her (FPR, TPR) noktasi
    `skor >= esik` kuraliyla GERCEKTEN elde edilebilen bir noktadir.
    """
    score = np.asarray(y_score, dtype=float)
    truth = np.asarray(y_true, dtype=int)
    # Kararli siralama: esit skorlar zaten gruplanir; kararlilik yalnizca
    # ciktinin tekrar uretilebilir olmasi icindir.
    order = np.argsort(-score, kind="mergesort")
    score = score[order]
    truth = truth[order]
    distinct = np.where(np.diff(score))[0]
    threshold_index = np.r_[distinct, truth.size - 1]
    tps = np.cumsum(truth)[threshold_index]
    fps = 1 + threshold_index - tps
    return fps, tps, score[threshold_index]


def roc_curve(y_true: list[int], y_score: list[float]) -> dict[str, list[float]]:
    """ROC egrisi; noktalar azalan esik sirasinda, esit skorlar gruplu.

    Ilk nokta (0, 0) "hicbir ornek pozitif degil" durumudur; esigi en
    yuksek skorun bir fazlasidir (JSON'a yazilabilsin diye sonsuz degil).
    Iki sinif birden yoksa egri tanimsizdir ve bos doner.
    """
    truth = np.asarray(y_true, dtype=int)
    positives = int(truth.sum())
    negatives = int(truth.size - positives)
    if positives == 0 or negatives == 0:
        return {"fpr": [], "tpr": [], "thresholds": []}
    fps, tps, thresholds = _binary_clf_curve(y_true, y_score)
    tpr = (tps / positives).tolist()
    fpr = (fps / negatives).tolist()
    start = float(thresholds[0]) + 1.0
    return {
        "fpr": [0.0, *fpr],
        "tpr": [0.0, *tpr],
        "thresholds": [start, *thresholds.tolist()],
    }


# `np.trapezoid` NumPy 2.0'da geldi; `np.trapz` 2.0'da kaldirildi.
# Bu kod iki farkli ortamda kosar: API/worker imaji numpy 1.26 ile,
# egitim sanal ortami numpy 2.1 ile. Tek isimle yazmak birinde
# AttributeError verirdi - gercek bir kosuda ROC-AUC hesabi duserdi.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def auc(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    return float(_trapezoid(np.asarray(y), np.asarray(x)))


def precision_recall_curve(y_true: list[int], y_score: list[float]) -> dict[str, list[float]]:
    """PR egrisi; noktalar azalan esik (artan recall) sirasinda, esit skorlar gruplu."""
    truth = np.asarray(y_true, dtype=int)
    positives = int(truth.sum())
    if positives == 0:
        return {"precision": [], "recall": [], "thresholds": []}
    fps, tps, thresholds = _binary_clf_curve(y_true, y_score)
    precision = (tps / (tps + fps)).tolist()
    recall = (tps / positives).tolist()
    return {"precision": precision, "recall": recall, "thresholds": thresholds.tolist()}


def average_precision(y_true: list[int], y_score: list[float]) -> float:
    """Ortalama kesinlik: sum (R_n - R_{n-1}) * P_n, esikler gruplu (sklearn ile ayni).

    Esit skorlar gruplanmadan hesaplandiginda sert etiketli (0/1 skorlu)
    bir siniflandiricida AP 0.7194 cikiyordu; dogrusu 0.6853.
    """
    curve = precision_recall_curve(y_true, y_score)
    if not curve["recall"]:
        return 0.0
    recall = [0.0, *curve["recall"]]
    precision = [1.0, *curve["precision"]]
    total = 0.0
    for i in range(1, len(recall)):
        total += (recall[i] - recall[i - 1]) * precision[i]
    return float(total)


def fpr_at_tpr(
    y_true: list[int], y_score: list[float], targets: list[float]
) -> list[dict[str, float]]:
    """Sabit TPR'lerde FPR (Bolum 12.2, siber guvenlik zorunlu gostergesi).

    Her hedef icin TPR'yi saglayan EN YUKSEK esik secilir; raporlanan
    (FPR, TPR) cifti o esikle `skor >= esik` uygulandiginda birebir elde
    edilir. Eskiden esit skorlar ayri noktalar sayildigi icin rapor
    "FPR 0.911 @ esik 0.1" diyordu, esik uygulaninca FPR 0.942 cikiyordu.

    Esik YUVARLANMAZ: yuvarlanmis bir esik bir skorun ustune cikip o
    ornegi disarida birakabilir ve rapor yine elde edilemez olur.
    Iki sinif birden yoksa egri tanimsizdir ve bos liste doner.
    """
    curve = roc_curve(y_true, y_score)
    if not curve["fpr"]:
        return []
    points = list(zip(curve["fpr"], curve["tpr"], curve["thresholds"], strict=True))
    out: list[dict[str, float]] = []
    for target in targets:
        # Egri azalan esikte ilerler; FPR ve TPR azalmaz. Hedefi saglayan
        # ILK nokta, en dusuk FPR'yi veren en yuksek esiktir. Son noktanin
        # TPR'si her zaman 1'dir; hedef [0, 1] icindeyse bir nokta bulunur.
        fpr, tpr, threshold = next(
            ((f, t, th) for f, t, th in points[1:] if t >= target), points[-1]
        )
        out.append(
            {
                "target_tpr": target,
                "tpr": round(tpr, 6),
                "fpr": round(fpr, 6),
                "threshold": float(threshold),
            }
        )
    return out


def alarm_volume(y_score: list[float], threshold: float, *, per_samples: int = 1000) -> float:
    """Verilen esikte 1000 ornek basina pozitif sayisi (Bolum 12.2)."""
    if not y_score:
        return 0.0
    positives = sum(1 for s in y_score if s >= threshold)
    return round(positives / len(y_score) * per_samples, 2)


def brier_score(y_true: list[int], y_prob: list[float]) -> float:
    if not y_true:
        return 0.0
    truth = np.asarray(y_true, dtype=float)
    prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((prob - truth) ** 2))


def reliability_diagram(
    y_true: list[int], y_prob: list[float], bins: int = 10
) -> list[dict[str, float]]:
    """Kalibrasyon diyagrami verisi (Bolum 12.2, saglik)."""
    if not y_true:
        return []
    truth = np.asarray(y_true, dtype=float)
    prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    out: list[dict[str, float]] = []
    for i in range(bins):
        low, high = edges[i], edges[i + 1]
        mask = (prob >= low) & (prob < high if i < bins - 1 else prob <= high)
        count = int(mask.sum())
        out.append(
            {
                "bin_low": round(float(low), 4),
                "bin_high": round(float(high), 4),
                "count": count,
                "mean_predicted": round(float(prob[mask].mean()), 6) if count else 0.0,
                "observed_rate": round(float(truth[mask].mean()), 6) if count else 0.0,
            }
        )
    return out


def expected_calibration_error(y_true: list[int], y_prob: list[float], bins: int = 10) -> float:
    diagram = reliability_diagram(y_true, y_prob, bins)
    total = sum(b["count"] for b in diagram) or 1
    return round(
        sum(b["count"] / total * abs(b["mean_predicted"] - b["observed_rate"]) for b in diagram),
        6,
    )


def recall_oriented_threshold(
    y_true: list[int], y_score: list[float], target_recall: float
) -> dict[str, float]:
    """Duyarlilik oncelikli esik secimi araci (Bolum 12.2, saglik)."""
    points = fpr_at_tpr(y_true, y_score, [target_recall])
    return points[0] if points else {}


# --- Embedding -------------------------------------------------------------


def retrieval_metrics(
    ranked_relevance: list[list[int]],
    k_values: list[int],
    relevant_counts: list[int | None] | None = None,
) -> dict[str, float]:
    """MRR, hit_rate@k ve (toplam ilgili sayisi biliniyorsa) recall@k, nDCG@k.

    `ranked_relevance`: her sorgu icin GETIRILEN siralamanin ilgililik
    (1/0) listesi. `relevant_counts`: her sorgunun TOPLAM ilgili belge
    sayisi (getirilmeyenler dahil).

    Eskiden `recall@k` aslinda hit-rate'ti (ilk k'da EN AZ BIR ilgili var
    mi) ve ideal DCG yalnizca GETIRILEN ilgililerden kuruluyordu. 3 ilgili
    belgeden 1'i ilk sirada gelince recall@3 = 1.0 ve nDCG@3 = 1.0
    diyorduk; dogrusu 0.333 ve 0.469. Toplam ilgili sayisi bilinmeden
    recall ve nDCG HESAPLANAMAZ: tahmin edilmez, raporlanmaz. Yalnizca
    siralamadan hesaplanabilen MRR ve hit_rate@k doner.

    Ilgilisi olmayan sorgular (toplam 0) ortalamaya girmez: onlar icin
    getirme basarisi tanimsizdir (RAG degerlendirmesiyle ayni kural).
    """
    out: dict[str, float] = {}
    if relevant_counts is not None and len(relevant_counts) != len(ranked_relevance):
        raise ValueError("relevant_counts, ranked_relevance ile ayni uzunlukta olmali.")
    totals: list[int] | None = None
    if relevant_counts is not None and all(isinstance(c, int) for c in relevant_counts):
        totals = [
            max(int(count or 0), sum(1 for value in relevance if value))
            for count, relevance in zip(relevant_counts, ranked_relevance, strict=True)
        ]
        ranked_relevance = [r for r, total in zip(ranked_relevance, totals, strict=True) if total]
        totals = [total for total in totals if total]
    queries = len(ranked_relevance) or 1

    reciprocal = 0.0
    for relevance in ranked_relevance:
        for rank, value in enumerate(relevance, start=1):
            if value:
                reciprocal += 1 / rank
                break
    out["mrr"] = round(reciprocal / queries, 6)

    for k in k_values:
        hits = sum(1 for relevance in ranked_relevance if any(relevance[:k]))
        out[f"hit_rate@{k}"] = round(hits / queries, 6)
        if totals is None:
            continue

        recall_total = 0.0
        ndcg_total = 0.0
        for relevance, total in zip(ranked_relevance, totals, strict=True):
            top = relevance[:k]
            recall_total += sum(1 for value in top if value) / total
            dcg = sum(
                (1 if value else 0) / math.log2(rank + 1) for rank, value in enumerate(top, start=1)
            )
            ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, total) + 1))
            ndcg_total += dcg / ideal
        out[f"recall@{k}"] = round(recall_total / queries, 6)
        out[f"ndcg@{k}"] = round(ndcg_total / queries, 6)
    return out


# --- ASR -------------------------------------------------------------------

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")

TURKISH_NUMBERS = {
    "0": "sifir",
    "1": "bir",
    "2": "iki",
    "3": "uc",
    "4": "dort",
    "5": "bes",
    "6": "alti",
    "7": "yedi",
    "8": "sekiz",
    "9": "dokuz",
    "10": "on",
    "20": "yirmi",
    "30": "otuz",
    "40": "kirk",
    "50": "elli",
    "60": "altmis",
    "70": "yetmis",
    "80": "seksen",
    "90": "doksan",
    "100": "yuz",
    "1000": "bin",
}


def normalize_turkish(text: str) -> str:
    """Turkce ASR normalizasyon kurallari (Bolum 11.4).

    Kurallar acikca tanimlidir: Unicode NFKC, kucuk harf (Turkce I/i
    duzeltmesiyle), noktalama temizligi, sayi okunusu, fazla bosluk.
    """

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("I", "ı").replace("İ", "i")
    normalized = normalized.lower()
    normalized = _PUNCT_RE.sub(" ", normalized)
    tokens = []
    for token in normalized.split():
        tokens.append(TURKISH_NUMBERS.get(token, token))
    return _WS_RE.sub(" ", " ".join(tokens)).strip()


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    if not reference:
        return len(hypothesis)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, start=1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, start=1):
            cost = 0 if ref_token == hyp_token else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def word_error_rate(references: list[str], hypotheses: list[str]) -> float | None:
    """Derlem duzeyinde WER: toplam duzenleme mesafesi / toplam referans kelime.

    Referansta HIC kelime yoksa WER TANIMSIZDIR ve None doner. Eskiden
    0.0 donuyordu: bos referansa ne yazilirsa yazilsin "kusursuz" gorunurdu.
    """
    total_errors = 0
    total_words = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        ref_tokens = reference.split()
        total_errors += _edit_distance(ref_tokens, hypothesis.split())
        total_words += len(ref_tokens)
    return round(total_errors / total_words, 6) if total_words else None


def character_error_rate(references: list[str], hypotheses: list[str]) -> float | None:
    """Derlem duzeyinde CER; referansta hic karakter yoksa TANIMSIZ (None)."""
    total_errors = 0
    total_chars = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        total_errors += _edit_distance(list(reference), list(hypothesis))
        total_chars += len(reference)
    return round(total_errors / total_chars, 6) if total_chars else None


def normalize_generic(text: str) -> str:
    """Dile bagli OLMAYAN normalizasyon: NFKC, kucuk harf, noktalama, bosluk.

    Turkce kurallari (I/i duzeltmesi, sayi okunusu) uygulanmaz. Turkce
    olmayan bir veri setinde `normalize_turkish` yanlis is yapar:
    "I" harfini "ı" yapar ve Ingilizce metinde her "I" bozulur.
    """
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = _PUNCT_RE.sub(" ", normalized)
    return _WS_RE.sub(" ", normalized).strip()


def asr_metrics(
    references: list[str],
    hypotheses: list[str],
    *,
    audio_seconds: float | None = None,
    processing_seconds: float | None = None,
    normalize: bool = True,
    turkish: bool = True,
) -> dict[str, Any]:
    """Ham ve normalize edilmis WER/CER AYRI raporlanir (Bolum 11.4).

    `turkish`: Turkce'ye ozgu kurallar (I/i, sayi okunusu) uygulansin mi.
    Sablonda `turkish_normalization` alani vardi ve buraya hic
    ULASMIYORDU: Ingilizce bir veri setinde kapatilsa bile Turkce
    kurallar kosuyor ve WER yapay olarak bozuluyordu.
    """
    values: dict[str, float | None] = {
        "wer_raw": word_error_rate(references, hypotheses),
        "cer_raw": character_error_rate(references, hypotheses),
    }
    if normalize:
        normalizer = normalize_turkish if turkish else normalize_generic
        normalized_refs = [normalizer(r) for r in references]
        normalized_hyps = [normalizer(h) for h in hypotheses]
        values["wer_normalized"] = word_error_rate(normalized_refs, normalized_hyps)
        values["cer_normalized"] = character_error_rate(normalized_refs, normalized_hyps)
    result: dict[str, Any] = {key: value for key, value in values.items() if value is not None}
    result["sample_count"] = len(references)
    # Tanimsiz metrikler (bos referans) SIFIR yazilmaz, anahtar hic
    # uretilmez ve nedeni ayrica soylenir.
    undefined = [key for key, value in values.items() if value is None]
    if undefined:
        result["undefined_metrics"] = {
            key: "Referans metin bos; hata orani tanimsiz (0 = kusursuz DEGIL)."
            for key in undefined
        }
    if audio_seconds and processing_seconds:
        result["rtf"] = round(processing_seconds / audio_seconds, 6)
    return result


# --- LLM -------------------------------------------------------------------


def perplexity(mean_loss: float) -> float:
    try:
        return round(float(math.exp(mean_loss)), 6)
    except OverflowError:
        return float("inf")


_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Dilden bagimsiz yanit normalizasyonu (normalize ROUGE-L / tam eslesme).

    NFKC, I/İ/ı'nin hepsi "i" (Turkce buyuk harf sorunu: `"I".lower()` "i"
    verir, Turkcede "ı" olmali; ikisini de katlamak Ingilizcede "It"/"it"
    eslesmesini bozmaz), kucuk harf, noktalama silinir, bosluk tek. Ham puan
    buyuk/kucuk harfe ve noktalamaya duyarlidir ("Ankara." ile "ankara" eslesmez).
    """
    folded = unicodedata.normalize("NFKC", text)
    folded = folded.replace("İ", "i").replace("I", "i").replace("ı", "i").lower()
    return _SPACE.sub(" ", _PUNCT.sub(" ", folded)).strip()


def exact_match(references: list[str], hypotheses: list[str]) -> float:
    if not references:
        return 0.0
    matches = sum(
        1
        for reference, hypothesis in zip(references, hypotheses, strict=True)
        if reference.strip() == hypothesis.strip()
    )
    return round(matches / len(references), 6)


def rouge_l_scores(references: list[str], hypotheses: list[str]) -> list[float]:
    """ORNEK BASINA ROUGE-L F1 puanlari.

    `rouge_l` bunlarin ortalamasidir. Puanlarin ayri ayri erisilebilir
    olmasi bootstrap icin gereklidir: ortalama metriklerde yeniden
    ornekleme puanlarin uzerinde yapilabilir ve LCS'in kuadratik maliyeti
    1000 kez tekrarlanmaz. Sonuc ayni, maliyet toplama islemi kadardir.
    """

    def lcs(a: list[str], b: list[str]) -> int:
        table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                table[i][j] = (
                    table[i - 1][j - 1] + 1
                    if a[i - 1] == b[j - 1]
                    else max(table[i - 1][j], table[i][j - 1])
                )
        return table[-1][-1]

    scores: list[float] = []
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        ref_tokens = reference.split()
        hyp_tokens = hypothesis.split()
        if not ref_tokens or not hyp_tokens:
            scores.append(0.0)
            continue
        common = lcs(ref_tokens, hyp_tokens)
        precision = common / len(hyp_tokens)
        recall = common / len(ref_tokens)
        scores.append(
            2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        )
    return scores


def rouge_l(references: list[str], hypotheses: list[str]) -> float:
    """ROUGE-L F1 (en uzun ortak alt dizi tabanli)."""
    if not references:
        return 0.0
    scores = rouge_l_scores(references, hypotheses)
    return round(sum(scores) / len(scores), 6)
