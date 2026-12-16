"""Metrik anlami: yon (dusuk mu iyi, yuksek mi), tur (kalite mi sistem mi) ve birincil metrik.

Neden bu modul var
------------------
"Dusuk deger daha iyi" kurali dort ayri yerde, dort farkli bicimde yazilmisti
(registry, panel, checkpoint secimi, saklama). Biri `fpr`'yi, biri `brier`'i
bilmiyordu; hepsi alt-dizgi eslesmesi kullaniyordu, yani `answer_relevance`
icinde "wer" gectigi icin ters yonde siralanirdi. En iyi checkpoint'i secen
kural ile panelde "en iyi"yi gosteren kural ayrisinca kullanici iki farkli
"en iyi" gorur.

Arayuz de metrik yonunu ve birincil metrigi tahmin ediyordu (Registry'de
"Metrikler" sutunu `epoch 3,00` gosteriyordu). Birincil metrik artik sunucuda,
bu modulde belirlenir ve API yanitlarinda `primary_metric` olarak doner.

Kurallar `docs/contracts/metric_semantics_cases.json` icindeki vakalarla hem
burada hem frontend'de (`frontend/src/lib/metrics.ts`) test edilir.
"""

from __future__ import annotations

import re
from typing import Any

_PREFIXES = ("eval/", "train/", "test/", "eval_", "train_", "test_")
_TOKEN = re.compile(r"[/_@.\-]+")

# Olculen niceligin kendisi bu adlardan biriyse DUSUK deger daha iyidir.
_LOWER_FIRST = frozenset(
    {
        "loss",
        "logloss",
        "nll",
        "perplexity",
        "ppl",
        "wer",
        "cer",
        "brier",
        "fpr",
        "ece",
        "mae",
        "mse",
        "rmse",
        "error",
        "latency",
        "rtf",
    }
)

# Kalite degil, kosunun kendisi hakkinda sayilar: sure, hiz, sayac, iyilestirici durumu.
_SYSTEM_KEYS = frozenset(
    {
        "epoch",
        "step",
        "global_step",
        "runtime",
        "total_flos",
        "flos",
        "learning_rate",
        "lr",
        "grad_norm",
        "sample_count",
        "evaluated_queries",
        "estimators_used",
        "train_runtime",
        "num_tokens",
        "memory",
        "gpu_memory",
    }
)

# Sablon -> birincil metrik adaylari (sirayla). Onek olmadan yazilir.
_TEMPLATE_PRIMARY: dict[str, tuple[str, ...]] = {
    "text-classification": ("f1_macro", "pr_auc", "accuracy"),
    "vision-classification": ("f1_macro", "accuracy"),
    "audio-classification": ("f1_macro", "accuracy"),
    "token-classification": ("f1_micro", "f1_macro", "f1"),
    "tabular-classification": ("pr_auc", "f1_macro", "roc_auc", "accuracy"),
    "asr-whisper-lora": ("wer_normalized", "wer", "cer_normalized"),
    "cross-encoder-rerank": ("ndcg_at_10", "mrr_at_10", "pair_accuracy"),
    "embedding-finetune": ("mrr", "recall@10", "recall@5"),
    "llm-sft-lora": ("loss", "perplexity"),
    "llm-continued-pretrain": ("perplexity", "loss"),
    "llm-orpo-lora": ("rewards/accuracies", "loss"),
}

# Model gorev tipleri (FineTunedModel.task_type) sablon anahtarlarindan farkli adlanir.
_TASK_ALIASES = {
    "llm-sft": "llm-sft-lora",
    "llm-pretrain": "llm-continued-pretrain",
    "llm-preference": "llm-orpo-lora",
    "image-classification": "vision-classification",
    "reranking": "cross-encoder-rerank",
    "embedding": "embedding-finetune",
    "asr": "asr-whisper-lora",
}

# Sablon bilinmiyorsa (or. degerlendirme sonuclari) denenecek genel sira.
_GENERIC_PRIMARY = (
    "f1_macro",
    "pr_auc",
    "f1_micro",
    "f1",
    "accuracy",
    "ndcg_at_10",
    "ndcg@10",
    "mrr",
    "recall@5",
    "recall@10",
    "wer_normalized",
    "wer",
    "cer",
    "perplexity",
    "loss",
)

# Sablonun `metric_for_best_model` adlari -> metrik anahtari.
_BEST_MODEL_ALIASES = {"eval_loss": "loss"}


def strip_prefix(key: str) -> str:
    """`eval/f1_macro` -> `f1_macro`; `eval_loss` -> `loss`."""
    lowered = key.strip().lower()
    for prefix in _PREFIXES:
        if lowered.startswith(prefix):
            return lowered[len(prefix) :]
    return lowered


def _tokens(key: str) -> list[str]:
    return [token for token in _TOKEN.split(strip_prefix(key)) if token]


def lower_is_better(key: str) -> bool:
    """Metrigin DUSUK degeri mi daha iyidir.

    Olculen nicelik anahtarin ILK parcasidir: `fpr_at_tpr_95` bir FPR'dir
    (dusuk iyi), `tpr_at_fpr_1` bir TPR'dir (yuksek iyi). Herhangi bir parca
    `loss` ise (or. `nll_loss`) dusuk iyidir. Alt-dizgi eslesmesi YOKTUR:
    `answer_relevance` icinde "wer" gecmesi onu ters cevirmez.
    """
    tokens = _tokens(key)
    if not tokens:
        return False
    return tokens[0] in _LOWER_FIRST or "loss" in tokens or "logloss" in tokens or "error" in tokens


def is_system_metric(key: str) -> bool:
    """Sure, hiz, sayac ya da iyilestirici durumu: kalite olcusu degil."""
    bare = strip_prefix(key)
    if bare in _SYSTEM_KEYS:
        return True
    return bare.endswith(("_per_second", "runtime", "_flos")) or bare.startswith("train_")


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict) and isinstance(value.get("value"), int | float):
        return float(value["value"])
    return None


def _find(metrics: dict[str, Any], candidate: str) -> str | None:
    """Adayi onekli ya da oneksiz bicimde bulur; degerlendirme oneki onceliklidir."""
    wanted = candidate.lower()
    for prefix in ("eval/", "test/", "eval_", ""):
        key = f"{prefix}{wanted}"
        for existing in metrics:
            if existing.lower() == key and _numeric(metrics[existing]) is not None:
                return existing
    return None


def primary_metric_key(
    metrics: dict[str, Any],
    *,
    template_key: str | None = None,
    preferred: str | None = None,
) -> str | None:
    """Bir sonuc sozlugunun birincil metriginin ANAHTARI (yoksa None).

    Oncelik: kullanicinin sectigi `metric_for_best_model` -> sablonun dogal
    metrigi -> genel sira -> ilk sistem-disi degerlendirme metrigi.
    """
    if not metrics:
        return None
    candidates: list[str] = []
    if preferred:
        candidates.append(_BEST_MODEL_ALIASES.get(preferred, preferred))
    resolved = _TASK_ALIASES.get(template_key or "", template_key or "")
    candidates.extend(_TEMPLATE_PRIMARY.get(resolved, ()))
    candidates.extend(_GENERIC_PRIMARY)
    for candidate in candidates:
        found = _find(metrics, candidate)
        if found:
            return found
    for key, value in metrics.items():
        if (
            _numeric(value) is not None
            and not is_system_metric(key)
            and not key.startswith(("train/", "train_"))
        ):
            return key
    return None


def primary_metric(
    metrics: dict[str, Any] | None,
    *,
    template_key: str | None = None,
    preferred: str | None = None,
) -> dict[str, Any] | None:
    """`{"key", "value", "lower_is_better"}` ya da None — API yanitlari icin."""
    metrics = metrics or {}
    key = primary_metric_key(metrics, template_key=template_key, preferred=preferred)
    if key is None:
        return None
    value = _numeric(metrics[key])
    if value is None:
        return None
    return {"key": key, "value": value, "lower_is_better": lower_is_better(key)}


def is_better(key: str, candidate: float, incumbent: float) -> bool:
    return candidate < incumbent if lower_is_better(key) else candidate > incumbent
