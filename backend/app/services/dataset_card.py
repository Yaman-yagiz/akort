"""Dataset card generation (Section 5.2).

Generated automatically; the user can edit it by hand. The edited text is
stored in the `edited_markdown` field and automatic generation does not overwrite it.
"""

from __future__ import annotations

from typing import Any

from app.models.dataset import Dataset, DatasetVersion
from app.services import dataset_facts

_CLASSIFICATION_LABELS = {
    "public": "Herkese acik",
    "internal": "Kurum ici",
    "confidential": "Gizli",
    "restricted": "Kisitli",
}


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


def _table(rows: list[tuple[str, str]]) -> str:
    lines = ["| Alan | Deger |", "|---|---|"]
    lines.extend(f"| {name} | {value} |" for name, value in rows)
    return "\n".join(lines)


_SOURCE_LABELS = {
    "huggingface": "Hugging Face",
    "kaggle": "Kaggle",
    "upload": "Dosya yukleme",
}


def _provenance_section(dataset: Dataset, version: DatasetVersion) -> list[str]:
    """Where the data comes from: remote source, version it was derived from, labeling.

    The model comment (`models/dataset.py`) said the provenance would be written
    to the card, but the card never wrote it: the card of a dataset taken from HF
    did not show the source repo.
    """
    rows: list[tuple[str, str]] = []
    source_type = dataset.source_type or "upload"
    meta: dict[str, Any] = dataset.source_meta_json or {}
    if source_type != "upload":
        rows.append(("Kaynak", _SOURCE_LABELS.get(source_type, source_type)))
        if dataset.source_ref:
            rows.append(("Kaynak kimligi", f"`{dataset.source_ref}`"))
        for key, label in (("config", "Config"), ("split", "Split"), ("file", "Dosya")):
            if meta.get(key):
                rows.append((label, f"`{meta[key]}`"))
        if meta.get("imported_rows") is not None:
            rows.append(("Alinan satir", _fmt_int(meta.get("imported_rows"))))
        if meta.get("skipped_rows") is not None:
            rows.append(("Atlanan satir (zorunlu alan bos)", _fmt_int(meta.get("skipped_rows"))))
        if meta.get("drop_duplicates"):
            rows.append(("Cikarilan tekrar satir", _fmt_int(meta.get("duplicate_rows") or 0)))
        kept = meta.get("keep_columns") or []
        if isinstance(kept, list) and kept:
            rows.append(("Korunan ek kolonlar", ", ".join(f"`{column}`" for column in kept)))
        mapping = meta.get("mapping") or {}
        if isinstance(mapping, dict) and mapping:
            rows.append(
                (
                    "Alan eslemesi",
                    ", ".join(f"{field} <- {column}" for field, column in sorted(mapping.items())),
                )
            )
    lineage: dict[str, Any] = version.lineage_json or {}
    if lineage.get("source_dataset_version_id"):
        rows.append(("Turetildigi versiyon", f"`{lineage['source_dataset_version_id']}`"))
    if lineage.get("label_project_id"):
        rows.append(("Etiketleme projesi", f"`{lineage['label_project_id']}`"))
        if lineage.get("annotated_rows") is not None:
            rows.append(("Etiketlenen satir", _fmt_int(lineage.get("annotated_rows"))))
    if not rows:
        return []
    return ["## Koken", "", _table(rows), ""]


def generate_dataset_card(dataset: Dataset, version: DatasetVersion) -> str:
    # Measured facts come from a single reader (see dataset_facts).
    stats: dict[str, Any] = version.stats_json or {}
    aggregate: dict[str, Any] = dataset_facts.aggregate(version)
    split: dict[str, Any] = stats.get("split") or {}
    leakage: dict[str, Any] = stats.get("leakage") or {}

    parts: list[str] = [f"# {dataset.name}", ""]
    if dataset.description:
        parts += [dataset.description, ""]

    parts += [
        "## Ozet",
        "",
        _table(
            [
                ("Modalite", dataset.modality),
                ("Gorev tipi", dataset.task_type),
                ("Format", dataset.dataset_format),
                ("Versiyon", f"v{version.version_no}"),
                ("Satir sayisi", _fmt_int(version.row_count)),
                ("Boyut", f"{(version.size_bytes or 0) / 1_048_576:.2f} MB"),
                ("Lisans", dataset.license or "Belirtilmemis"),
                (
                    "Siniflandirma",
                    _CLASSIFICATION_LABELS.get(dataset.classification, dataset.classification),
                ),
                ("content_hash", f"`{(version.content_hash or '')[:16]}`"),
                ("split_hash", f"`{(version.split_hash or '')[:16]}`"),
            ]
        ),
        "",
    ]

    parts += _provenance_section(dataset, version)

    counts = split.get("counts") or {}
    if counts:
        parts += [
            "## Split",
            "",
            _table(
                [
                    ("train", _fmt_int(counts.get("train"))),
                    ("validation", _fmt_int(counts.get("validation"))),
                    ("test", _fmt_int(counts.get("test"))),
                    ("Yontem", str(split.get("source", "-"))),
                    ("Seed", str((split.get("config") or {}).get("seed", "-"))),
                ]
            ),
            "",
            (
                "> Split'ler versiyon olusturulurken bir kez hesaplanir ve "
                "`split_hash` ile sabitlenir. Ayni `content_hash` + `split_hash` "
                "tasiyan run'lar karsilastirilabilir."
            ),
            "",
        ]

    label_distribution = aggregate.get("label_distribution")
    if isinstance(label_distribution, dict) and label_distribution:
        parts += ["## Sinif dagilimi", "", "| Etiket | Adet | Oran |", "|---|---|---|"]
        ratios = aggregate.get("label_ratio") or {}
        for label, count in label_distribution.items():
            ratio = ratios.get(label, 0)
            parts.append(f"| {label} | {_fmt_int(count)} | %{ratio * 100:.2f} |")
        parts.append("")

    char_length = aggregate.get("char_length")
    if isinstance(char_length, dict) and char_length:
        parts += [
            "## Uzunluk istatistikleri (karakter)",
            "",
            _table(
                [
                    ("Min", _fmt_int(char_length.get("min"))),
                    ("Ortalama", str(char_length.get("mean", "-"))),
                    ("p50", str(char_length.get("p50", "-"))),
                    ("p95", str(char_length.get("p95", "-"))),
                    ("Max", _fmt_int(char_length.get("max"))),
                ]
            ),
            "",
        ]

    duration = aggregate.get("total_duration_hours")
    if duration is not None:
        parts += [
            "## Ses istatistikleri",
            "",
            _table(
                [
                    ("Toplam sure (saat)", str(duration)),
                    ("Konusmaci sayisi", str(aggregate.get("speaker_count", "-"))),
                    (
                        "Sample rate dagilimi",
                        str(aggregate.get("sample_rate_distribution", "-")),
                    ),
                ]
            ),
            "",
        ]

    if leakage:
        pair_count = int(leakage.get("pair_count", 0))
        status = (
            "Tespit edilmedi."
            if pair_count == 0
            else (
                f"**{pair_count} yakin kopya cifti bulundu** "
                f"(esik {leakage.get('threshold')}). Degerlendirme sonuclari "
                "iyimser olabilir."
            )
        )
        parts += ["## Sizinti taramasi", "", status, ""]

    # Datasheet: the DECLARED half. It sits under a heading separate from the
    # measured facts so that the reader does not confuse which is measurement
    # and which is declaration.
    from app.services import datasheet, questionnaire

    answers = dict(dataset.datasheet_json or {})
    state = questionnaire.completeness(datasheet.QUESTIONS, answers)
    parts += ["## Datasheet (beyan)", ""]
    current_section = None
    for entry in questionnaire.describe(datasheet.QUESTIONS, answers):
        if entry["section"] != current_section:
            current_section = entry["section"]
            parts += [f"### {current_section}", ""]
        if entry["answer"]:
            prefix = "_Uygulanmaz:_ " if entry["not_applicable"] else ""
            parts += [f"**{entry['question']}**", "", prefix + entry["answer"], ""]
        elif entry["required"]:
            parts += [f"**{entry['question']}**", "", "> Yanitlanmadi.", ""]
    if not state["complete"]:
        parts += [
            f"> Datasheet eksik: {len(state['missing'])} zorunlu soru yanitsiz. "
            "Bu veriyle egitilen modellerin uyum dosyasi tamamlanamaz.",
            "",
        ]

    parts += [
        "## Saklama ve sorumluluk",
        "",
        dataset.retention_note or "Saklama notu girilmemis.",
        "",
    ]
    if dataset.deidentified is not None:
        marker = "yapildi" if dataset.deidentified else "YAPILMADI"
        parts.append(f"- Anonimlestirme / de-identification: **{marker}**")
    parts += [
        (
            "- Platform otomatik anonimlestirme yapmaz; bu sorumluluk veri setini "
            "yukleyen kullanicidadir."
        ),
        "",
        "---",
        "",
        "_Bu kart otomatik uretilmistir. Duzenlemeleriniz korunur._",
    ]
    return "\n".join(parts)
