"""Veri seti datasheet'i (Gebru ve ark., "Datasheets for Datasets").

Neden bu modul var
------------------
Dataset card'da OLCULEN her sey vardi: satir sayisi, split, sizinti
taramasi, sinif dagilimi, icerik hash'i. Olculemeyen ama bilinmesi
gereken seyler yoktu: veri NEDEN toplandi, NASIL toplandi, riza var mi,
kisisel veri iceriyor mu, hangi gruplar temsil edilmiyor.

AB Yapay Zeka Yasasi Ek XI 2(c) tam olarak bunlari istiyor: "verinin
turu ve KOKENI, KURATORLUK yontemleri (temizleme, filtreleme), veri
noktasi sayisi, kapsam ve temel ozellikler; verinin nasil elde edildigi
ve SECILDIGI". Olculen kisim platformdan gelir, beyan edilen kisim
buradan.

Iki kisim KARISTIRILMAZ. Datasheet'te bir cevap her zaman "beyan"
olarak gosterilir; olculen bir olgu her zaman "olculdu" olarak. Beyan
edilen bir seyi olculmus gibi sunmak, bu projenin en cok kactigi
seydir.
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
    """Datasheet'in OLCULEN yarisi. Beyan degil, platformun kaydi."""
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
    """Bu versiyon platformdaki bir etiketleme projesinden mi uretildi.

    Uretildiyse etiketlemenin kendisi de OLCULMUS bir olgudur: yonerge
    yazili miydi, altin orneklerde isabet neydi. "Etiketler nasil
    uretildi" sorusunun beyan edilen cevabinin yaninda, platformun
    kaydettigi cevap durur.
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
