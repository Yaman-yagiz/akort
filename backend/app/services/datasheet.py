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

MOTIVATION = Section("motivation", "Motivation")
COMPOSITION = Section("composition", "Composition")
COLLECTION = Section("collection", "Collection process")
PREPROCESSING = Section("preprocessing", "Preprocessing and labeling")
USES = Section("uses", "Uses")
MAINTENANCE = Section("maintenance", "Maintenance")

QUESTIONS: tuple[Question, ...] = (
    Question("purpose", MOTIVATION, "For what purpose was the dataset created?", annex_xi="2c"),
    Question("creators", MOTIVATION, "Who created it, and on whose behalf?", annex_xi="2c"),
    Question(
        "instances",
        COMPOSITION,
        "What does each instance represent (document, event, conversation...)?",
        annex_xi="2c",
    ),
    Question(
        "sampling",
        COMPOSITION,
        "Is it the whole population or a sample? If a sample, how was it selected?",
        annex_xi="2c",
    ),
    Question(
        "sensitive_content",
        COMPOSITION,
        "Does it contain personal data or sensitive content (health, identity, location...)?",
        annex_xi="2c",
    ),
    Question(
        "known_gaps",
        COMPOSITION,
        "What are the known gaps? Which groups, situations or languages are not represented?",
        annex_xi="2c",
    ),
    Question(
        "collection_process",
        COLLECTION,
        "How was the data collected (source, tool, people)?",
        annex_xi="2c",
    ),
    Question(
        "consent",
        COLLECTION,
        "Is there consent from the data subjects or another legal basis?",
        annex_xi="2c",
    ),
    Question(
        "collection_period", COLLECTION, "Over what time period was it collected?", required=False
    ),
    Question(
        "cleaning",
        PREPROCESSING,
        "Which cleaning and filtering steps were applied?",
        annex_xi="2c",
    ),
    Question(
        "labeling", PREPROCESSING, "How were the labels produced, and by whom?", annex_xi="2c"
    ),
    Question("intended_uses", USES, "Which uses is it suitable for?", required=False),
    Question("unsuitable_uses", USES, "Which uses is it NOT suitable for?", required=False),
    Question(
        "maintainer",
        MAINTENANCE,
        "Who maintains it, and where should errors be reported?",
        required=False,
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
        return {"measured": False, "reason": "This version was not labeled on the platform."}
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
