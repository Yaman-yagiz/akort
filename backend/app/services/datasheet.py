"""Dataset datasheet (Gebru et al., "Datasheets for Datasets").

Why this module exists
----------------------
The dataset card had everything that is MEASURED: row count, split, leakage
scan, class distribution, content hash. What cannot be measured but must be
known was missing: WHY the data was collected, HOW it was collected, whether
there is consent, whether it contains personal data, which groups are not
represented.

The EU AI Act Annex XI 2(c) asks for exactly these: "the type and PROVENANCE
of data, CURATION methodologies (cleaning, filtering), the number of data
points, their scope and main characteristics; how the data was obtained and
SELECTED". The measured part comes from the platform, the declared part from
here.

The two parts are NOT MIXED. In the datasheet an answer is always shown as
"declared"; a measured fact always as "measured". Presenting something
declared as if it were measured is what this project avoids most.
"""

from __future__ import annotations

from typing import Any

from app.models.dataset import Dataset, DatasetVersion
from app.services import dataset_facts
from app.services.questionnaire import Question, Section

MOTIVATION = Section("motivation", "Motivasyon")
COMPOSITION = Section("composition", "Bilesim")
COLLECTION = Section("collection", "Toplama sureci")
PREPROCESSING = Section("preprocessing", "On isleme ve etiketleme")
USES = Section("uses", "Kullanim")
MAINTENANCE = Section("maintenance", "Bakim")

QUESTIONS: tuple[Question, ...] = (
    Question("purpose", MOTIVATION, "Veri seti hangi amacla olusturuldu?", annex_xi="2c"),
    Question("creators", MOTIVATION, "Kim olusturdu, kimin adina?", annex_xi="2c"),
    Question(
        "instances",
        COMPOSITION,
        "Her ornek neyi temsil ediyor (belge, olay, konusma...)?",
        annex_xi="2c",
    ),
    Question(
        "sampling",
        COMPOSITION,
        "Tum populasyon mu, bir orneklem mi? Orneklem ise nasil secildi?",
        annex_xi="2c",
    ),
    Question(
        "sensitive_content",
        COMPOSITION,
        "Kisisel veri ya da hassas icerik (saglik, kimlik, konum...) iceriyor mu?",
        annex_xi="2c",
    ),
    Question(
        "known_gaps",
        COMPOSITION,
        "Bilinen eksikler neler? Hangi gruplar, durumlar ya da diller temsil edilmiyor?",
        annex_xi="2c",
    ),
    Question(
        "collection_process",
        COLLECTION,
        "Veri nasil toplandi (kaynak, arac, kisi)?",
        annex_xi="2c",
    ),
    Question(
        "consent",
        COLLECTION,
        "Veri sahiplerinden riza ya da baska bir hukuki dayanak var mi?",
        annex_xi="2c",
    ),
    Question("collection_period", COLLECTION, "Hangi zaman araliginda toplandi?", required=False),
    Question(
        "cleaning",
        PREPROCESSING,
        "Hangi temizleme ve filtreleme adimlari uygulandi?",
        annex_xi="2c",
    ),
    Question(
        "labeling", PREPROCESSING, "Etiketler nasil ve kim tarafindan uretildi?", annex_xi="2c"
    ),
    Question("intended_uses", USES, "Hangi kullanimlar icin uygun?", required=False),
    Question("unsuitable_uses", USES, "Hangi kullanimlar icin UYGUN DEGIL?", required=False),
    Question(
        "maintainer", MAINTENANCE, "Bakimi kim yapiyor, hatalar nereye bildirilir?", required=False
    ),
)


def measured_facts(dataset: Dataset, version: DatasetVersion | None) -> dict[str, Any]:
    """The MEASURED half of the datasheet. Not a declaration; the platform's record."""
    facts: dict[str, Any] = {
        "source_type": dataset.source_type,
        "source_ref": dataset.source_ref,
        "license": dataset.license,
        "classification": dataset.classification,
        "deidentified": dataset.deidentified,
        "modality": dataset.modality,
        "task_type": dataset.task_type,
        "format": dataset.dataset_format,
    }
    if version is not None:
        facts.update(
            {
                "version_no": version.version_no,
                "row_count": version.row_count,
                "content_hash": version.content_hash,
                "split_hash": version.split_hash,
                "split_counts": dataset_facts.split_counts(version),
                "split_method": dataset_facts.split_method(version),
                "leakage": dataset_facts.leakage(version),
                "class_balance": dataset_facts.class_balance(version),
                "label_distribution": dataset_facts.label_distribution(version),
                "warnings": dataset_facts.warnings(version),
            }
        )
    return facts


async def labeling_provenance(session: Any, version: DatasetVersion | None) -> dict[str, Any]:
    """Was this version produced from a labeling project on the platform?

    If so, the labeling itself is also a MEASURED fact: were the guidelines
    written, what was the accuracy on gold samples. Next to the declared
    answer to "how were the labels produced" stands the answer the platform
    recorded.
    """
    if version is None:
        return {"measured": False}
    from sqlalchemy import select

    from app.models.labeling import LabelProject
    from app.services import labeling

    project = (
        await session.execute(
            select(LabelProject).where(LabelProject.exported_dataset_version_id == version.id)
        )
    ).scalar_one_or_none()
    if project is None:
        return {"measured": False, "reason": "Bu versiyon platformda etiketlenmedi."}
    progress = await labeling.progress(session, project.id)
    return {
        "measured": True,
        "label_project_id": str(project.id),
        "kind": project.kind,
        "guideline_written": bool((project.guideline_md or "").strip()),
        "annotated": progress.get("annotated"),
        "total": progress.get("total"),
        "golden": progress.get("golden"),
    }
