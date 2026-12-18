"""Metric meaning: direction (is lower or higher better), kind (quality or system), primary metric.

Why this module exists
----------------------
The "lower is better" rule was written in four places, in four different forms
(registry, panel, checkpoint selection, retention). One did not know `fpr`, one
did not know `brier`; all used substring matching, so `answer_relevance`
was sorted in the reverse direction because it contains "wer". When the rule that
picks the best checkpoint and the rule that shows the "best" in the panel diverge,
the user sees two different "bests".

The UI also guessed the metric direction and the primary metric (in the Registry
the "Metrics" column showed `epoch 3,00`). The primary metric is now decided on the
server, in this module, and returned in API responses as `primary_metric`.

The rules are tested both here and in the frontend (`frontend/src/lib/metrics.ts`)
with the cases in `docs/contracts/metric_semantics_cases.json`.
"""

from __future__ import annotations

import re
from typing import Any

_PREFIXES = ("eval/", "train/", "test/", "eval_", "train_", "test_")
_TOKEN = re.compile(r"[/_@.\-]+")

# If the measured quantity itself is one of these names, LOWER is better.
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

# Numbers about the run itself, not quality: duration, speed, counter, optimizer state.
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

# Template -> primary metric candidates (in order). Written without a prefix.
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

# Model task types (FineTunedModel.task_type) are named differently from template keys.
_TASK_ALIASES = {
    "llm-sft": "llm-sft-lora",
    "llm-pretrain": "llm-continued-pretrain",
    "llm-preference": "llm-orpo-lora",
    "image-classification": "vision-classification",
    "reranking": "cross-encoder-rerank",
    "embedding": "embedding-finetune",
    "asr": "asr-whisper-lora",
}

# General order to try if the template is unknown (e.g. evaluation results).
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

# Template `metric_for_best_model` names -> metric key.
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
    """Is a LOWER value of the metric better.

    The measured quantity is the FIRST part of the key: `fpr_at_tpr_95` is an FPR
    (lower is better), `tpr_at_fpr_1` is a TPR (higher is better). If any part
    is `loss` (e.g. `nll_loss`) lower is better. There is NO substring matching:
    "wer" appearing in `answer_relevance` does not flip it.
    """
    tokens = _tokens(key)
    if not tokens:
        return False
    return tokens[0] in _LOWER_FIRST or "loss" in tokens or "logloss" in tokens or "error" in tokens


def is_system_metric(key: str) -> bool:
    """Duration, speed, counter or optimizer state: not a quality measure."""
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
    """Finds the candidate with or without a prefix; the evaluation prefix wins."""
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
    """KEY of the primary metric of a results dict (None if none).

    Priority: the user's chosen `metric_for_best_model` -> the template's natural
    metric -> general order -> the first non-system evaluation metric.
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
    """`{"key", "value", "lower_is_better"}` or None — for API responses."""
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
