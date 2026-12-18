"""Evidence row: everything that must stand next to a number.

Why this module exists
----------------------
The platform produced correct numbers, but the CONTEXT of the number was
scattered. Measured in a live evaluation: `rouge_l`, `eval_loss`, `perplexity`,
`exact_match`, `judge_score` were there; the confidence interval block was
there too. But `split_hash` and the suite identity were NOT in the result.

The consequence: when you put two evaluations side by side, it COULD NOT BE
PROVEN that they were measured on the same data. The sentence "this model is
better than the previous one" could be said, but not backed up.

The evidence row ties this to a single contract. Every metric carries these
fields:

    value | n | unit | denominator | CI method | CI interval |
    split hash | suite version | source (measured / derived)

If one is missing the row is marked INCOMPLETE and the UI shows "missing
evidence". Hiding the gap is the same as presenting an unmeasured number as
measured.

Why two separate fields: `n` and `denominator`
----------------------------------------------
`n` is the number of resampled/counted units; `denominator` is the metric's OWN
ratio. They differ for WER: n is the number of utterances, the denominator is
the number of reference words. For `judge_score` n is NOT the total number of
examples but the number of scorable examples - if the judge produced unreadable
answers, the average represents only the parseable minority, and that must be
visible.

When a new metric is added
--------------------------
If the table is not updated the metric does NOT disappear SILENTLY: every
number with an unknown denominator produces a row with incomplete evidence and
is flagged in the UI. This is a deliberate choice - the recurring bug class in
this repository is a hand-maintained mapping drifting from the schema. Here the
drift becomes VISIBLE.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

# The evidence row contract. Completeness is computed from this tuple: when a
# field is added here, all rows missing it are marked incomplete automatically.
EVIDENCE_FIELDS = (
    "value",
    "sample_count",
    "unit",
    "denominator",
    "ci_method",
    "ci",
    "split_hash",
    "suite_version",
    "source",
)

SOURCE_MEASURED = "measured"
SOURCE_DERIVED = "derived"
SOURCE_ESTIMATED = "estimated"

# Fields that describe the measurement ITSELF, not a measurement. They do not
# count as metrics: they say nothing about the model, they say how many
# examples were looked at.
BOOKKEEPING_KEYS = frozenset(
    {
        "support",
        "sample_count",
        "error_count",
        "scored_count",
        "unscored_count",
    }
)


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """What a metric is: what it counts, what it divides by, where it comes from."""

    unit: str
    denominator: str
    source: str = SOURCE_MEASURED
    # Which field `n` is read from. Dotted path; defaults to the total example count.
    n_from: str = "support"


_ORNEK = "ornek"
_SOZCE = "sozce"
_SORGU = "sorgu"

METRIC_SPECS: dict[str, MetricSpec] = {
    # --- Classification ---
    "accuracy": MetricSpec(_ORNEK, "dogru tahmin / toplam ornek"),
    "f1_micro": MetricSpec(
        _ORNEK, "2TP / (2TP + FP + FN), siniflar uzerinden (etiket disi tahmin yoksa = accuracy)"
    ),
    "f1_macro": MetricSpec(_ORNEK, "sinif basina F1'in duz ortalamasi"),
    "f1_weighted": MetricSpec(_ORNEK, "sinif basina F1'in destek agirlikli ortalamasi"),
    "pr_auc": MetricSpec(_ORNEK, "precision-recall egrisi altinda kalan alan"),
    "roc_auc": MetricSpec(_ORNEK, "ROC egrisi altinda kalan alan"),
    "brier_score": MetricSpec(_ORNEK, "(olasilik - sonuc)^2 toplami / toplam ornek"),
    "expected_calibration_error": MetricSpec(
        _ORNEK, "bin basina |guven - dogruluk| farkinin agirlikli ortalamasi"
    ),
    # --- Generation / LLM ---
    "eval_loss": MetricSpec(
        _ORNEK, "ornek basina yanit-token kaybinin ortalamasi (istem tokenlari maskeli)"
    ),
    "perplexity": MetricSpec(_ORNEK, "exp(eval_loss)", source=SOURCE_DERIVED),
    # The old runner's loss: the whole sequence INCLUDING the prompt. Not comparable
    # with eval/loss from training, so it does NOT CARRY the same name.
    "eval_loss_full_sequence": MetricSpec(
        _ORNEK, "ornek basina tum dizi (istem dahil) kaybinin ortalamasi"
    ),
    "perplexity_full_sequence": MetricSpec(
        _ORNEK, "exp(eval_loss_full_sequence)", source=SOURCE_DERIVED
    ),
    "exact_match": MetricSpec(_ORNEK, "birebir eslesen yanit / toplam ornek"),
    "rouge_l": MetricSpec(_ORNEK, "ornek basina ROUGE-L F1'in ortalamasi"),
    "exact_match_normalized": MetricSpec(
        _ORNEK, "normalize metinde birebir eslesen yanit / toplam ornek"
    ),
    "rouge_l_normalized": MetricSpec(
        _ORNEK, "normalize metinde ornek basina ROUGE-L F1'in ortalamasi"
    ),
    # The judge score is divided by the SCORABLE examples, not the TOTAL examples.
    # Unreadable answers are left out of the average; n must show this.
    "judge_score": MetricSpec(
        "puanlanan ornek",
        "rubrik puanlarinin ortalamasi",
        n_from="judge.scored_count",
    ),
    # --- ASR ---
    "wer_raw": MetricSpec(_SOZCE, "duzenleme mesafesi / referans kelime sayisi"),
    "wer_normalized": MetricSpec(
        _SOZCE, "duzenleme mesafesi / referans kelime sayisi (normalize metin)"
    ),
    "cer_raw": MetricSpec(_SOZCE, "duzenleme mesafesi / referans karakter sayisi"),
    "cer_normalized": MetricSpec(
        _SOZCE, "duzenleme mesafesi / referans karakter sayisi (normalize metin)"
    ),
    "rtf": MetricSpec(_SOZCE, "toplam isleme suresi / toplam ses suresi"),
    # --- Retrieval / embedding ---
    "mrr": MetricSpec(
        _SORGU, "ilk ilgili sonucun sira sayisinin tersi, sorgular uzerinde ortalama"
    ),
}

# Keys that depend on k, such as `recall@5`, `ndcg@10`. They cannot go in the
# exact-match table because k is chosen by the user.
PREFIX_SPECS: tuple[tuple[str, MetricSpec], ...] = (
    (
        "recall@",
        MetricSpec(
            _SORGU, "ilk k icinde getirilen ilgili / toplam ilgili, sorgular uzerinde ortalama"
        ),
    ),
    (
        "hit_rate@",
        MetricSpec(_SORGU, "ilk k icinde en az bir ilgili sonuc bulunan sorgu / toplam sorgu"),
    ),
    (
        "ndcg@",
        MetricSpec(
            _SORGU, "DCG@k / ideal DCG@k (ideal: toplam ilgili sayisindan), sorgular uzerinde"
        ),
    ),
)


def spec_for(key: str) -> MetricSpec | None:
    spec = METRIC_SPECS.get(key)
    if spec is not None:
        return spec
    for prefix, prefix_spec in PREFIX_SPECS:
        if key.startswith(prefix):
            return prefix_spec
    return None


def spec_code(key: str) -> str | None:
    """Stable code that names the metric definition (the denominator description).

    `denominator` is an ASCII Turkish sentence; the UI builds the description in
    its own language from this code. On an exact match the code is the metric key;
    for k-dependent keys (`recall@5`) it is the prefix + `_at_k` (`recall_at_k`).
    """
    if key in METRIC_SPECS:
        return key
    for prefix, _spec in PREFIX_SPECS:
        if key.startswith(prefix):
            return f"{prefix.rstrip('@')}_at_k"
    return None


def metric_keys(results: dict[str, Any]) -> list[str]:
    """The METRIC keys in the report.

    The evidence rows and the `EvaluationMetric` rows written to the database
    must have the same source; otherwise one drifts from the other and a metric
    without evidence shows up in the UI.
    """
    return [
        key
        for key, value in results.items()
        if isinstance(value, int | float)
        and not isinstance(value, bool)
        and key not in BOOKKEEPING_KEYS
    ]


def _read_path(results: dict[str, Any], path: str) -> Any:
    node: Any = results
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


SUITE_FINGERPRINT_PREFIX = "sv1"


def suite_version(
    *,
    task_type: str,
    modality: str,
    dataset_version_id: str | None,
    metric_config: dict[str, Any] | None,
) -> str:
    """The suite's IDENTITY: the same version means comparable results.

    It is not a hand-incremented version number but a fingerprint computed from
    the content. The reason is the recurring bug class in this repository: a
    hand-maintained field drifts from what it represents. If someone changes the
    gold set's metric configuration and forgets to bump the version, two
    different measurements carry the same version and are ASSUMED comparable.

    If the fingerprint changes, the results are not comparable; that is not a
    flaw but the correct answer.
    """
    payload = json.dumps(
        {
            "task_type": task_type,
            "modality": modality,
            "dataset_version_id": dataset_version_id,
            "metric_config": metric_config or {},
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"{SUITE_FINGERPRINT_PREFIX}-{digest}"


def build_line(
    key: str,
    value: float,
    *,
    results: dict[str, Any],
    split_hash: str | None,
    suite_version_value: str | None,
) -> dict[str, Any]:
    """Evidence row of a single metric."""
    spec = spec_for(key)
    confidence = results.get("confidence")
    confidence = confidence if isinstance(confidence, dict) else {}
    intervals = confidence.get("intervals") or {}
    methods = confidence.get("methods") or {}
    interval = intervals.get(key)

    sample_count: int | None = None
    if spec is not None:
        raw_n = _read_path(results, spec.n_from)
        if isinstance(raw_n, int) and not isinstance(raw_n, bool):
            sample_count = raw_n
    if sample_count is None:
        fallback = results.get("support") or results.get("sample_count")
        if isinstance(fallback, int) and not isinstance(fallback, bool):
            sample_count = fallback

    line: dict[str, Any] = {
        "key": key,
        "value": float(value),
        "sample_count": sample_count,
        "unit": spec.unit if spec else None,
        "denominator": spec.denominator if spec else None,
        # Machine-readable counterpart of `denominator`; not part of the evidence
        # contract (EVIDENCE_FIELDS), does not affect completeness.
        "denominator_code": spec_code(key) if spec else None,
        "ci_method": methods.get(key) if interval else None,
        "ci": list(interval) if interval else None,
        "split_hash": split_hash,
        "suite_version": suite_version_value,
        "source": spec.source if spec else None,
        "level": confidence.get("level") if interval else None,
    }
    line["missing"] = [field for field in EVIDENCE_FIELDS if line.get(field) in (None, [])]
    line["complete"] = not line["missing"]
    return line


def build(
    results: dict[str, Any],
    *,
    split_hash: str | None,
    content_hash: str | None,
    dataset_version_id: str | None,
    suite_version_value: str | None,
    row_count: int | None = None,
    split: str | None = None,
    split_row_count: int | None = None,
    evaluated_count: int | None = None,
) -> dict[str, Any]:
    """Evidence block for the whole report.

    Stored as `results["evidence"]`; the UI and the export read the same block.
    `split`: the name of the MEASURED split; `split_row_count` is that split's
    row count, `evaluated_count` the number of measured examples (may be
    truncated by max_samples).
    """
    lines = {
        key: build_line(
            key,
            float(results[key]),
            results=results,
            split_hash=split_hash,
            suite_version_value=suite_version_value,
        )
        for key in metric_keys(results)
    }
    incomplete = sorted(key for key, line in lines.items() if not line["complete"])
    return {
        "schema": "evidence/1",
        "context": {
            "suite_version": suite_version_value,
            "split_hash": split_hash,
            "content_hash": content_hash,
            "dataset_version_id": dataset_version_id,
            "row_count": row_count,
            "split": split,
            "split_row_count": split_row_count,
            "evaluated_count": evaluated_count,
        },
        "lines": lines,
        "complete": not incomplete,
        "incomplete_keys": incomplete,
    }
