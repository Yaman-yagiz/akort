"""Evaluation metrics (Section 12).

Metrics are computed here, in one place. The evaluation container only produces
predictions (`predictions.jsonl`); scoring is done in the backend. So the
metric logic is testable and consistent across all task types.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

import numpy as np

# --- Classification --------------------------------------------------------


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
    """F1 (macro, micro, weighted) and accuracy.

    Micro F1 is NOT THE SAME THING as accuracy; the two are equal only when every
    prediction is in `labels`. A prediction outside the label set
    (for example an answer that could not be parsed) only counts as "wrong" in
    accuracy; in micro F1 it is NOT a false positive of any class but
    a false negative of the true class. Previously `f1_micro = accuracy`
    was assumed: sklearn said 0.8256 while we said 0.7967. Now it is
    computed from TP/FP/FN (same definition as sklearn with `labels=...`).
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
    """Cumulative (false positives, true positives, threshold) per DISTINCT threshold.

    Equal scores are grouped at a SINGLE threshold. Previously each sample was its
    own threshold: the order of equal-score samples depended on `argsort`, shuffling
    the same data changed the AUC (0.7291 -> 0.7382) and a constant score gave an AUC
    of 0.44 (correct: 0.50). Now every (FPR, TPR) point on the curve is a point that
    can ACTUALLY be reached with the `score >= threshold` rule.
    """
    score = np.asarray(y_score, dtype=float)
    truth = np.asarray(y_true, dtype=int)
    # Stable sort: equal scores are grouped anyway; stability is only there
    # to make the output reproducible.
    order = np.argsort(-score, kind="mergesort")
    score = score[order]
    truth = truth[order]
    distinct = np.where(np.diff(score))[0]
    threshold_index = np.r_[distinct, truth.size - 1]
    tps = np.cumsum(truth)[threshold_index]
    fps = 1 + threshold_index - tps
    return fps, tps, score[threshold_index]


def roc_curve(y_true: list[int], y_score: list[float]) -> dict[str, list[float]]:
    """ROC curve; points in decreasing threshold order, equal scores grouped.

    The first point (0, 0) is the "no sample is positive" case; its threshold is
    the highest score plus one (not infinity, so it can be written to JSON).
    If both classes are not present the curve is undefined and empty is returned.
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


# `np.trapezoid` arrived in NumPy 2.0; `np.trapz` was removed in 2.0.
# This code runs in two different environments: the API/worker image with numpy 1.26,
# the training virtualenv with numpy 2.1. Writing it with a single name would raise
# AttributeError in one of them - the ROC-AUC computation would fail in a real run.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def auc(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    return float(_trapezoid(np.asarray(y), np.asarray(x)))


def precision_recall_curve(y_true: list[int], y_score: list[float]) -> dict[str, list[float]]:
    """PR curve; points in decreasing threshold (increasing recall) order, equal scores grouped."""
    truth = np.asarray(y_true, dtype=int)
    positives = int(truth.sum())
    if positives == 0:
        return {"precision": [], "recall": [], "thresholds": []}
    fps, tps, thresholds = _binary_clf_curve(y_true, y_score)
    precision = (tps / (tps + fps)).tolist()
    recall = (tps / positives).tolist()
    return {"precision": precision, "recall": recall, "thresholds": thresholds.tolist()}


def average_precision(y_true: list[int], y_score: list[float]) -> float:
    """Average precision: sum (R_n - R_{n-1}) * P_n, thresholds grouped (same as sklearn).

    When computed without grouping equal scores, a classifier with hard labels
    (0/1 scores) got an AP of 0.7194; the correct value is 0.6853.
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
    """FPR at fixed TPRs (Section 12.2, a mandatory cybersecurity indicator).

    For each target the HIGHEST threshold that reaches the TPR is picked; the reported
    (FPR, TPR) pair is reached exactly when `score >= threshold` is applied with that
    threshold. Previously equal scores were counted as separate points, so the report
    said "FPR 0.911 @ threshold 0.1" while applying the threshold gave FPR 0.942.

    The threshold is NOT ROUNDED: a rounded threshold can rise above a score and
    leave that sample out, and the report becomes unreachable again.
    If both classes are not present the curve is undefined and an empty list is returned.
    """
    curve = roc_curve(y_true, y_score)
    if not curve["fpr"]:
        return []
    points = list(zip(curve["fpr"], curve["tpr"], curve["thresholds"], strict=True))
    out: list[dict[str, float]] = []
    for target in targets:
        # The curve advances with decreasing threshold; FPR and TPR do not decrease. The
        # FIRST point that reaches the target is the highest threshold with the lowest FPR.
        # The last point's TPR is always 1; if the target is in [0, 1] a point is found.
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
    """Number of positives per 1000 samples at the given threshold (Section 12.2)."""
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
    """Calibration diagram data (Section 12.2, healthcare)."""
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
    """Sensitivity-first threshold selection tool (Section 12.2, healthcare)."""
    points = fpr_at_tpr(y_true, y_score, [target_recall])
    return points[0] if points else {}


# --- Embedding -------------------------------------------------------------


def retrieval_metrics(
    ranked_relevance: list[list[int]],
    k_values: list[int],
    relevant_counts: list[int | None] | None = None,
) -> dict[str, float]:
    """MRR, hit_rate@k and (if the total number of relevant items is known) recall@k, nDCG@k.

    `ranked_relevance`: for each query, the relevance (1/0) list of the RETRIEVED
    ranking. `relevant_counts`: the TOTAL number of relevant documents of each
    query (including those not retrieved).

    Previously `recall@k` was really hit-rate (is there AT LEAST ONE relevant item
    in the first k) and the ideal DCG was built only from RETRIEVED relevant items.
    When 1 of 3 relevant documents came first we said recall@3 = 1.0 and
    nDCG@3 = 1.0; the correct values are 0.333 and 0.469. Without the total number
    of relevant items recall and nDCG CANNOT BE COMPUTED: they are not guessed and
    not reported. Only MRR and hit_rate@k, which can be computed from the ranking,
    are returned.

    Queries with no relevant items (total 0) are left out of the average: retrieval
    success is undefined for them (same rule as the RAG evaluation).
    """
    out: dict[str, float] = {}
    if relevant_counts is not None and len(relevant_counts) != len(ranked_relevance):
        raise ValueError("relevant_counts must have the same length as ranked_relevance.")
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
    """Turkish ASR normalization rules (Section 11.4).

    The rules are defined explicitly: Unicode NFKC, lowercase (with the Turkish
    I/i fix), punctuation removal, spoken numbers, extra whitespace.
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
    """Corpus-level WER: total edit distance / total reference words.

    If the reference has NO words, WER is UNDEFINED and None is returned. It
    used to return 0.0: whatever was written for an empty reference looked "perfect".
    """
    total_errors = 0
    total_words = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        ref_tokens = reference.split()
        total_errors += _edit_distance(ref_tokens, hypothesis.split())
        total_words += len(ref_tokens)
    return round(total_errors / total_words, 6) if total_words else None


def character_error_rate(references: list[str], hypotheses: list[str]) -> float | None:
    """Corpus-level CER; UNDEFINED (None) if the reference has no characters."""
    total_errors = 0
    total_chars = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        total_errors += _edit_distance(list(reference), list(hypothesis))
        total_chars += len(reference)
    return round(total_errors / total_chars, 6) if total_chars else None


def normalize_generic(text: str) -> str:
    """Language-INDEPENDENT normalization: NFKC, lowercase, punctuation, whitespace.

    Turkish rules (I/i fix, spoken numbers) are not applied. On a non-Turkish
    dataset `normalize_turkish` does the wrong thing:
    it turns "I" into "ı" and every "I" in English text gets corrupted.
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
    """Raw and normalized WER/CER are reported SEPARATELY (Section 11.4).

    `turkish`: whether Turkish-specific rules (I/i, spoken numbers) apply.
    The template had a `turkish_normalization` field and it never
    REACHED here: even when turned off on an English dataset the Turkish
    rules ran and WER got artificially worse.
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
    # Undefined metrics (empty reference) are not written as ZERO; the key is not
    # produced at all and the reason is reported separately.
    undefined = [key for key, value in values.items() if value is None]
    if undefined:
        result["undefined_metrics"] = dict.fromkeys(
            undefined,
            "The reference text is empty; the error rate is undefined (0 is NOT perfect).",
        )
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
    """Language-independent answer normalization (normalized ROUGE-L / exact match).

    NFKC, I/İ/ı all become "i" (the Turkish uppercase issue: `"I".lower()` gives "i",
    in Turkish it should be "ı"; folding both does not break the "It"/"it" match in
    English), lowercase, punctuation removed, single whitespace. The raw score is
    case- and punctuation-sensitive ("Ankara." and "ankara" do not match).

    Text already lowercased by Python's `"İ".lower()` or JavaScript's
    `toLowerCase()` carries "i" + U+0307 (combining dot above). NFKC has no
    single character for that pair, and the punctuation filter would turn the dot
    into a space ("i stanbul"); the pair is folded to "i" as well.
    """
    folded = unicodedata.normalize("NFKC", text)
    folded = folded.replace("İ", "i").replace("I", "i").replace("ı", "i").lower()
    folded = folded.replace("i\u0307", "i")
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
    """PER-SAMPLE ROUGE-L F1 scores.

    `rouge_l` is their average. The scores must be accessible one by one
    for the bootstrap: for mean metrics, resampling can be done on the scores
    and the quadratic cost of LCS is not repeated 1000 times. Same result,
    the cost is just that of a sum.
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
    """ROUGE-L F1 (based on the longest common subsequence)."""
    if not references:
        return 0.0
    scores = rouge_l_scores(references, hypotheses)
    return round(sum(scores) / len(scores), 6)
