"""Ek veri seti format dogrulayicilari (Faz 9 sablonlari).

Metin/ses disindaki modaliteler ve yeni gorev tipleri icin. Ana kayit
`dataset_validation.VALIDATORS` icinden bu modul de taranir.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from app.models.enums import DatasetFormat
from app.services.dataset_validation import (
    MIN_TEXT_LENGTH,
    ValidationReport,
    _length_stats,
    _multi_label_value,
    add_multi_label_summary,
)


def validate_preference(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"prompt": str, "chosen": str, "rejected": str, "system": str|null}

    ORPO/DPO/KTO icin tercih verisi.
    """
    report = ValidationReport(format=str(DatasetFormat.PREFERENCE))
    chosen_lengths: list[int] = []
    rejected_lengths: list[int] = []
    identical = 0
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        prompt = row.get("prompt")
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        system = row.get("system")

        if not isinstance(prompt, str) or len(prompt.strip()) < MIN_TEXT_LENGTH:
            report.add_error(line, "missing_prompt", "'prompt' bos olamaz.")
            continue
        if not isinstance(chosen, str) or not chosen.strip():
            report.add_error(line, "missing_chosen", "'chosen' bos olamaz.")
            continue
        if not isinstance(rejected, str) or not rejected.strip():
            report.add_error(line, "missing_rejected", "'rejected' bos olamaz.")
            continue
        if system is not None and not isinstance(system, str):
            report.add_error(line, "invalid_system", "'system' metin veya null olmalidir.")
            continue
        if chosen.strip() == rejected.strip():
            report.add_error(
                line,
                "identical_pair",
                "'chosen' ve 'rejected' ayni; tercih sinyali yok.",
            )
            identical += 1
            continue

        chosen_lengths.append(len(chosen.strip()))
        rejected_lengths.append(len(rejected.strip()))
        valid.append(
            {
                "prompt": prompt.strip(),
                "chosen": chosen.strip(),
                "rejected": rejected.strip(),
                "system": (system or "").strip() or None,
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "chosen_length": _length_stats(chosen_lengths),
        "rejected_length": _length_stats(rejected_lengths),
        "identical_pairs": identical,
        "mean_length_gap": (
            round((sum(chosen_lengths) - sum(rejected_lengths)) / max(1, len(valid)), 2)
        ),
    }

    # Uzunluk yanliligi: model "uzun olani sec" diye ogrenebilir.
    if valid:
        longer = sum(1 for c, r in zip(chosen_lengths, rejected_lengths, strict=True) if c > r)
        ratio = longer / len(valid)
        if ratio > 0.8 or ratio < 0.2:
            report.warnings.append(
                {
                    "code": "length_bias",
                    "message": (
                        f"Orneklerin %{ratio * 100:.0f}'inde tercih edilen yanit daha "
                        "uzun. Model icerik yerine uzunluk ogrenebilir."
                    ),
                    "longer_chosen_ratio": round(ratio, 4),
                }
            )
    return report


def validate_raw_text(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"text": str} — devam egitimi (continued pretraining) icin."""
    report = ValidationReport(format=str(DatasetFormat.RAW_TEXT))
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        text = row.get("text")
        if not isinstance(text, str):
            report.add_error(line, "missing_text", "'text' alani zorunludur.")
            continue
        stripped = text.strip()
        if len(stripped) < 32:
            report.add_error(
                line, "text_too_short", "Devam egitimi icin metin en az 32 karakter olmalidir."
            )
            continue
        lengths.append(len(stripped))
        valid.append({"text": stripped, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    total_chars = sum(lengths)
    report.stats = {
        "char_length": _length_stats(lengths),
        "total_characters": total_chars,
        # Kaba tahmin: Turkce/Ingilizce karisik metinde ~3.5 karakter/token.
        "approx_tokens": int(total_chars / 3.5),
    }
    if total_chars < 500_000:
        report.warnings.append(
            {
                "code": "small_corpus",
                "message": (
                    "Korpus 500 bin karakterin altinda; devam egitiminin etkisi sinirli olabilir."
                ),
            }
        )
    return report


def validate_token_classification(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"tokens": [str], "tags": [str]} — NER ve benzeri."""
    report = ValidationReport(format=str(DatasetFormat.TOKEN_CLASSIFICATION))
    tags: Counter[str] = Counter()
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []
    entity_count = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        tokens = row.get("tokens")
        row_tags = row.get("tags")

        if not isinstance(tokens, list) or not tokens:
            report.add_error(line, "missing_tokens", "'tokens' bos olmayan bir dizi olmalidir.")
            continue
        if not isinstance(row_tags, list):
            report.add_error(line, "missing_tags", "'tags' dizisi zorunludur.")
            continue
        if len(tokens) != len(row_tags):
            report.add_error(
                line,
                "length_mismatch",
                f"'tokens' ({len(tokens)}) ve 'tags' ({len(row_tags)}) ayni uzunlukta olmalidir.",
            )
            continue
        if not all(isinstance(t, str) and t for t in tokens):
            report.add_error(line, "invalid_token", "Tum token'lar bos olmayan metin olmalidir.")
            continue
        if not all(isinstance(t, str) and t for t in row_tags):
            report.add_error(line, "invalid_tag", "Tum etiketler bos olmayan metin olmalidir.")
            continue

        for tag in row_tags:
            tags[tag] += 1
            if tag != "O" and tag.startswith("B-"):
                entity_count += 1
        lengths.append(len(tokens))
        valid.append({"tokens": list(tokens), "tags": list(row_tags), "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    scheme = "BIO" if any(t.startswith(("B-", "I-")) for t in tags) else "duz"
    report.stats = {
        "tag_count": len(tags),
        "tag_distribution": dict(tags.most_common()),
        "sequence_length": _length_stats(lengths),
        "scheme": scheme,
        "entity_count": entity_count,
        "outside_ratio": round(tags.get("O", 0) / max(1, sum(tags.values())), 4),
    }

    # BIO tutarliligi: I- etiketi kendi turunde bir B- ile baslamalidir.
    if scheme == "BIO":
        broken = 0
        for row in valid:
            previous = "O"
            for tag in row["tags"]:
                if tag.startswith("I-"):
                    entity = tag[2:]
                    if previous not in {f"B-{entity}", f"I-{entity}"}:
                        broken += 1
                previous = tag
        if broken:
            report.warnings.append(
                {
                    "code": "broken_bio_sequence",
                    "message": (
                        f"{broken} adet 'I-' etiketi karsilik gelen 'B-' olmadan "
                        "basliyor. BIO semasi tutarsiz."
                    ),
                }
            )
    return report


def validate_rerank_pair(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"query": str, "document": str, "label": float|int}

    Cross-encoder yeniden siralama. `label` ikili (0/1) veya dereceli
    (0.0-1.0) olabilir.
    """
    report = ValidationReport(format=str(DatasetFormat.RERANK_PAIR))
    labels: list[float] = []
    query_lengths: list[int] = []
    document_lengths: list[int] = []
    queries: Counter[str] = Counter()
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        query = row.get("query")
        document = row.get("document")
        label = row.get("label")

        if not isinstance(query, str) or not query.strip():
            report.add_error(line, "missing_query", "'query' bos olamaz.")
            continue
        if not isinstance(document, str) or not document.strip():
            report.add_error(line, "missing_document", "'document' bos olamaz.")
            continue
        if not isinstance(label, int | float) or isinstance(label, bool):
            report.add_error(line, "missing_label", "'label' sayisal olmalidir.")
            continue
        if not 0.0 <= float(label) <= 1.0:
            report.add_error(line, "label_out_of_range", "'label' 0 ile 1 arasinda olmalidir.")
            continue

        labels.append(float(label))
        query_lengths.append(len(query.strip()))
        document_lengths.append(len(document.strip()))
        queries[query.strip()] += 1
        valid.append(
            {
                "query": query.strip(),
                "document": document.strip(),
                "label": float(label),
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    positives = sum(1 for label in labels if label >= 0.5)
    report.stats = {
        "unique_queries": len(queries),
        "pairs_per_query": round(len(valid) / max(1, len(queries)), 2),
        "positive_ratio": round(positives / max(1, len(valid)), 4),
        "query_length": _length_stats(query_lengths),
        "document_length": _length_stats(document_lengths),
    }
    if valid and positives == len(valid):
        report.warnings.append(
            {
                "code": "no_negatives",
                "message": "Hicbir negatif ornek yok; yeniden siralama ogrenilemez.",
            }
        )
    if queries and len(valid) / max(1, len(queries)) < 2:
        report.warnings.append(
            {
                "code": "too_few_pairs_per_query",
                "message": (
                    "Sorgu basina ortalama 2'den az belge var; karsilastirmali ogrenme zayif olur."
                ),
            }
        )
    return report


def validate_image_classification(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"image_path": str, "label": str | [str, ...], "width": int?, "height": int?}

    Liste etiket cok etiketlidir (`problem_type = multi_label`); egitim
    betigi bu bicimi okur. Eskiden liste reddediliyordu: sablonda secilebilen
    cok etiketli gorsel siniflandirma hic kullanilamiyordu.
    """
    report = ValidationReport(format=str(DatasetFormat.IMAGE_CLASSIFICATION))
    labels: Counter[str] = Counter()
    seen: set[str] = set()
    valid: list[dict[str, Any]] = []
    dimensions: list[int] = []
    multi_rows = 0
    label_total = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        image_path = row.get("image_path")
        label = row.get("label")

        if not isinstance(image_path, str) or not image_path.strip():
            report.add_error(line, "missing_image_path", "'image_path' bos olamaz.")
            continue
        if image_path.startswith("/") or ".." in image_path:
            report.add_error(
                line, "unsafe_image_path", "'image_path' veri seti koklu goreli olmalidir."
            )
            continue
        if image_path in seen:
            report.add_error(line, "duplicate_image_path", "Ayni gorsel birden fazla kez.")
            continue
        normalized: str | list[str]
        if isinstance(label, list):
            multi = _multi_label_value(label)
            if multi is None:
                report.add_error(
                    line,
                    "invalid_label_list",
                    "Cok etiketli satirda 'label' bos olmayan metin/sayi listesi olmalidir.",
                )
                continue
            normalized = multi
        elif label is None or not isinstance(label, str | int):
            report.add_error(line, "missing_label", "'label' zorunludur.")
            continue
        else:
            normalized = str(label)

        seen.add(image_path)
        if isinstance(normalized, list):
            multi_rows += 1
            labels.update(normalized)
            label_total += len(normalized)
        else:
            labels[normalized] += 1
            label_total += 1
        width, height = row.get("width"), row.get("height")
        if isinstance(width, int) and isinstance(height, int):
            dimensions.append(min(width, height))
        valid.append(
            {
                "image_path": image_path,
                "label": normalized,
                "width": width,
                "height": height,
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    total = max(1, len(valid))
    report.stats = {
        "label_count": len(labels),
        "label_distribution": dict(labels.most_common()),
        "label_ratio": {k: round(v / total, 4) for k, v in labels.most_common()},
        "min_dimension": _length_stats(dimensions) if dimensions else {},
    }
    add_multi_label_summary(report, multi_rows=multi_rows, label_total=label_total, total=total)
    if len(labels) < 2:
        report.warnings.append({"code": "single_class", "message": "Tek sinif var."})
    if labels:
        minority = min(labels.values()) / total
        if minority < 0.02:
            report.warnings.append(
                {
                    "code": "severe_class_imbalance",
                    "message": "Azinlik sinifi orani %2'nin altinda.",
                    "minority_ratio": round(minority, 5),
                }
            )
    return report


def validate_tabular(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"<ozellik>": sayi|metin, ..., "label": str|int}

    Tablo verisi. Ozellik kolonlari satirlardan cikarilir; tum satirlarin ayni
    kolon kumesini tasimasi beklenir.
    """
    report = ValidationReport(format=str(DatasetFormat.TABULAR))
    labels: Counter[str] = Counter()
    valid: list[dict[str, Any]] = []
    column_sets: Counter[frozenset[str]] = Counter()
    numeric_columns: dict[str, list[float]] = {}
    missing_counts: Counter[str] = Counter()

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        payload = {k: v for k, v in row.items() if not k.startswith("__")}
        label = payload.get("label")
        if label is None:
            report.add_error(line, "missing_label", "'label' kolonu zorunludur.")
            continue
        features = {k: v for k, v in payload.items() if k != "label"}
        if not features:
            report.add_error(line, "no_features", "En az bir ozellik kolonu gerekir.")
            continue

        column_sets[frozenset(features)] += 1
        for name, value in features.items():
            if value is None:
                missing_counts[name] += 1
            elif isinstance(value, int | float) and not isinstance(value, bool):
                numeric_columns.setdefault(name, []).append(float(value))
        labels[str(label)] += 1
        valid.append({**payload, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    total = max(1, len(valid))
    dominant = column_sets.most_common(1)[0][0] if column_sets else frozenset()
    report.stats = {
        "feature_count": len(dominant),
        "features": sorted(dominant),
        "label_count": len(labels),
        "label_distribution": dict(labels.most_common()),
        "label_ratio": {k: round(v / total, 4) for k, v in labels.most_common()},
        "numeric_features": sorted(numeric_columns),
        "missing_values": dict(missing_counts.most_common()),
        "column_variants": len(column_sets),
    }
    if len(column_sets) > 1:
        report.warnings.append(
            {
                "code": "inconsistent_columns",
                "message": (
                    f"{len(column_sets)} farkli kolon kumesi var; eksik kolonlar "
                    "bos deger olarak islenecek."
                ),
            }
        )
    if len(labels) < 2:
        report.warnings.append({"code": "single_class", "message": "Tek sinif var."})
    return report


EXTENDED_VALIDATORS = {
    DatasetFormat.PREFERENCE: validate_preference,
    DatasetFormat.RAW_TEXT: validate_raw_text,
    DatasetFormat.TOKEN_CLASSIFICATION: validate_token_classification,
    DatasetFormat.RERANK_PAIR: validate_rerank_pair,
    DatasetFormat.IMAGE_CLASSIFICATION: validate_image_classification,
    DatasetFormat.TABULAR: validate_tabular,
}
