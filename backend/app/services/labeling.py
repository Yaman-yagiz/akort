"""Etiketleme (Bolum 10).

Minimal, in-house, yalnizca iki goreve odakli: metin siniflandirma ve
transcript duzeltme. Etiketli cikti YENI ve IMMUTABLE bir DatasetVersion
uretir; kaynak versiyonun uzerine yazmaz.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.dataset import Dataset, DatasetFile, DatasetVersion
from app.models.enums import (
    DatasetFileRole,
    DatasetVersionStatus,
    LabelProjectStatus,
    LabelTaskKind,
    LabelTaskStatus,
)
from app.models.labeling import LabelAnnotation, LabelProject, LabelTask
from app.services import datasets as dataset_service
from app.services import storage

log = get_logger(__name__)

MAX_TASKS = 100_000


async def create_label_project(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    name: str,
    description: str | None,
    kind: LabelTaskKind,
    source_dataset_version_id: uuid.UUID,
    label_schema: dict[str, Any],
    user_id: uuid.UUID,
    guideline_md: str | None = None,
    golden_examples: list[dict[str, Any]] | None = None,
    rows: list[dict[str, Any]] | None = None,
    source_eval_run_id: uuid.UUID | None = None,
) -> LabelProject:
    """Etiketleme projesi olusturur ve gorev kuyrugunu doldurur.

    `guideline_md`: etiketleyiciye gosterilen yonerge. Yazili olmayan
    bir yonerge, her etiketleyicinin kafasindaki FARKLI bir yonergedir;
    etiketler arasindaki tutarsizligin en yaygin kaynagi budur.

    `golden_examples`: dogru cevabi bilinen gorevler,
    `{"source_row_index": int, "expected": {...}}` biciminde. Kuyruga
    siradan gorevlerden ayirt edilemeyecek sekilde karisirlar. Olculen
    sey etiketleyicinin dikkati degil, YONERGENIN anlasilir olup
    olmadigidir: herkesin ayni altin ornekte yanildigi bir proje, kotu
    etiketleyicilere degil belirsiz bir yonergeye isaret eder.

    `rows` verilirse kaynak versiyondan okuma YAPILMAZ. Yargic referans
    kumesi boyle uretilir: gorevler veri seti satirlarindan degil, bir
    degerlendirmenin tahminlerinden gelir.
    """
    version = await dataset_service.get_version(session, source_dataset_version_id)
    if version.status != str(DatasetVersionStatus.READY):
        raise ConflictError("Kaynak versiyon 'ready' degil.", code="source_version_not_ready")
    _validate_schema(kind, label_schema)
    if rows is None:
        # Gorevler kaynak satirlardan uretilecekse format gorev tipine
        # uymalidir. Eskiden instruction verisinden metin siniflandirma
        # projesi aciliyor ve her gorev BOS metinle geliyordu.
        source_dataset = await dataset_service.get_dataset(session, version.dataset_id)
        assert_kind_matches_format(kind, source_dataset.dataset_format)

    label_project = LabelProject(
        project_id=project_id,
        name=name,
        description=description,
        kind=str(kind),
        source_dataset_version_id=source_dataset_version_id,
        label_schema_json=label_schema,
        guideline_md=guideline_md,
        source_eval_run_id=source_eval_run_id,
        status=str(LabelProjectStatus.ACTIVE),
        created_by_id=user_id,
    )
    session.add(label_project)
    await session.flush()

    if rows is None:
        rows = await _read_source_rows(session, version)
    if len(rows) > MAX_TASKS:
        total = max(len(rows), int(version.row_count or 0))
        raise ValidationError(
            f"Kaynak versiyon {total} satir; ust sinir {MAX_TASKS}.",
            code="too_many_rows",
        )

    expected_by_index: dict[int, dict[str, Any]] = {}
    for entry in golden_examples or []:
        index = entry.get("source_row_index")
        expected = entry.get("expected")
        if not isinstance(index, int) or not isinstance(expected, dict):
            raise ValidationError(
                "Altin ornek {source_row_index, expected} biciminde olmalidir.",
                code="invalid_golden_example",
            )
        if not 0 <= index < len(rows):
            raise ValidationError(
                f"Altin ornek satir {index} kaynakta yok (0..{len(rows) - 1}).",
                code="golden_example_out_of_range",
            )
        # Beklenen cevap semadan gecmelidir; gecmeyen bir altin ornek,
        # etiketleyiciyi ASLA gecemeyecegi bir olcute karsi olcerdi.
        _validate_annotation(kind, label_schema, expected)
        expected_by_index[index] = expected

    for index, row in enumerate(rows):
        session.add(
            LabelTask(
                label_project_id=label_project.id,
                order_index=index,
                source_row_index=index,
                payload_json=_task_payload(kind, row),
                status=str(LabelTaskStatus.PENDING),
                is_golden=index in expected_by_index,
                expected_value_json=expected_by_index.get(index, {}),
            )
        )
    await session.flush()
    log.info(
        "labeling.project_created",
        label_project_id=str(label_project.id),
        tasks=len(rows),
        golden=len(expected_by_index),
    )
    return label_project


# Gorev tipi -> kaynak olarak kabul edilen veri seti formatlari. Etiketli
# cikti AYNI veri setine yeni versiyon olarak yazilir; bu yuzden formatin
# ciktiyi tasiyabilmesi (text + label / audio_path + text) gerekir.
KIND_SOURCE_FORMATS: dict[LabelTaskKind, frozenset[str]] = {
    LabelTaskKind.TEXT_CLASSIFICATION: frozenset({"text-classification"}),
    LabelTaskKind.TRANSCRIPT_CORRECTION: frozenset({"asr-manifest"}),
}


def assert_kind_matches_format(kind: LabelTaskKind, dataset_format: str) -> None:
    allowed = KIND_SOURCE_FORMATS.get(kind)
    if allowed is None or dataset_format in allowed:
        return
    raise ValidationError(
        f"'{kind}' gorevi '{dataset_format}' formatindaki bir veri setinden olusturulamaz; "
        f"kaynak format su olmali: {', '.join(sorted(allowed))}. Etiketli cikti ayni veri "
        "setine yeni versiyon olarak yazildigi icin formatin gorevle uyumlu olmasi gerekir.",
        code="kind_format_mismatch",
        detail={"kind": str(kind), "dataset_format": dataset_format, "allowed": sorted(allowed)},
    )


def _validate_schema(kind: LabelTaskKind, schema: dict[str, Any]) -> None:
    if kind == LabelTaskKind.TEXT_CLASSIFICATION:
        labels = schema.get("labels")
        if not isinstance(labels, list) or len(labels) < 2:
            raise ValidationError(
                "Etiket semasi en az iki etiket icermelidir.", code="invalid_label_schema"
            )
        if len(labels) > 30:
            raise ValidationError(
                "En fazla 30 etiket desteklenir (klavye kisayollari 1-9 + gezinme).",
                code="too_many_labels",
            )
        if schema.get("multi_label") not in (True, False):
            raise ValidationError("'multi_label' alani zorunludur.", code="invalid_label_schema")
    elif kind == LabelTaskKind.TRANSCRIPT_CORRECTION:
        if not isinstance(schema.get("language"), str):
            raise ValidationError("'language' alani zorunludur.", code="invalid_label_schema")
    elif kind == LabelTaskKind.JUDGE_SCORE:
        scale = schema.get("scale")
        if (
            not isinstance(scale, list)
            or len(scale) != 2
            or not all(isinstance(v, int) for v in scale)
            or scale[0] >= scale[1]
        ):
            raise ValidationError(
                "'scale' [alt, ust] biciminde iki tam sayi olmalidir.",
                code="invalid_label_schema",
            )
        # Olcek yargicinkiyle AYNI olmalidir; kappa ancak ayni kategori
        # kumesi uzerinde hesaplanabilir. Farkli olcek, iki tarafi
        # karsilastirilamaz kilar.
        if not isinstance(schema.get("criterion"), str) or not schema["criterion"].strip():
            raise ValidationError(
                "'criterion' alani zorunludur: insan hangi olcute gore puanliyor.",
                code="invalid_label_schema",
            )


async def _read_source_rows(session: AsyncSession, version: DatasetVersion) -> list[dict[str, Any]]:
    # Yalnizca satir dosyalari okunur: medya varliklari (WAV/PNG) eskiden
    # tek tek indirilip JSONL diye cozuluyordu. Ust sinirin bir fazlasi
    # okunur ki "cok fazla satir" hatasi tum dosyayi okumadan verilsin.
    return await dataset_service.read_version_rows(session, version, limit=MAX_TASKS + 1)


def _task_payload(kind: LabelTaskKind, row: dict[str, Any]) -> dict[str, Any]:
    clean = {k: v for k, v in row.items() if not k.startswith("__")}
    if kind == LabelTaskKind.JUDGE_SCORE:
        # Yargicin puani BILINCLI OLARAK yuke konmaz. Insana gosterilseydi
        # verdigi puan ona demirlenir ve iki taraf bagimsiz olmazdi;
        # kappa o durumda uyum degil, etkiyi olcerdi.
        return {
            "text": str(clean.get("text", "")),
            "reference": str(clean.get("y_true", "")),
            "answer": str(clean.get("y_pred", "")),
            "prediction_id": clean.get("id"),
        }
    if kind == LabelTaskKind.TEXT_CLASSIFICATION:
        return {
            "text": str(clean.get("text", "")),
            "existing_label": clean.get("label"),
            "raw": clean,
        }
    return {
        "audio_path": str(clean.get("audio_path", "")),
        "text": str(clean.get("text", "")),
        "duration": clean.get("duration"),
        "speaker_id": clean.get("speaker_id"),
        "raw": clean,
    }


async def next_task(
    session: AsyncSession, label_project_id: uuid.UUID, *, after_index: int | None = None
) -> LabelTask | None:
    stmt = select(LabelTask).where(
        LabelTask.label_project_id == label_project_id,
        LabelTask.status == str(LabelTaskStatus.PENDING),
    )
    if after_index is not None:
        stmt = stmt.where(LabelTask.order_index > after_index)
    return (
        await session.execute(stmt.order_by(LabelTask.order_index).limit(1))
    ).scalar_one_or_none()


async def annotate(
    session: AsyncSession,
    *,
    task: LabelTask,
    value: dict[str, Any],
    duration_ms: int | None,
    is_uncertain: bool,
    user_id: uuid.UUID,
) -> LabelAnnotation:
    label_project = (
        await session.execute(select(LabelProject).where(LabelProject.id == task.label_project_id))
    ).scalar_one()
    if label_project.status != str(LabelProjectStatus.ACTIVE):
        raise ConflictError("Bu etiketleme projesi kapali.", code="label_project_closed")

    _validate_annotation(LabelTaskKind(label_project.kind), label_project.label_schema_json, value)

    existing = (
        await session.execute(
            select(LabelAnnotation).where(LabelAnnotation.label_task_id == task.id)
        )
    ).scalar_one_or_none()
    if existing is not None:
        existing.value_json = value
        existing.duration_ms = duration_ms
        existing.is_uncertain = is_uncertain
        existing.annotator_id = user_id
        existing.annotated_at = utcnow()
        annotation = existing
    else:
        annotation = LabelAnnotation(
            label_task_id=task.id,
            label_project_id=label_project.id,
            annotator_id=user_id,
            value_json=value,
            duration_ms=duration_ms,
            is_uncertain=is_uncertain,
            schema_version=str(label_project.label_schema_json.get("version", "1")),
            annotated_at=utcnow(),
        )
        session.add(annotation)

    task.status = str(LabelTaskStatus.UNCERTAIN if is_uncertain else LabelTaskStatus.ANNOTATED)
    await session.flush()
    return annotation


def _validate_annotation(
    kind: LabelTaskKind, schema: dict[str, Any], value: dict[str, Any]
) -> None:
    if kind == LabelTaskKind.TEXT_CLASSIFICATION:
        allowed = set(schema.get("labels", []))
        multi = bool(schema.get("multi_label"))
        labels = value.get("labels")
        if multi:
            if not isinstance(labels, list) or not labels:
                raise ValidationError("En az bir etiket secilmelidir.", code="no_label")
            unknown = [label for label in labels if label not in allowed]
        else:
            if not isinstance(labels, list) or len(labels) != 1:
                raise ValidationError(
                    "Tek etiketli projede tam olarak bir etiket secilmelidir.",
                    code="single_label_required",
                )
            unknown = [label for label in labels if label not in allowed]
        if unknown:
            raise ValidationError(
                f"Semada olmayan etiket: {', '.join(map(str, unknown))}",
                code="unknown_label",
                detail={"allowed": sorted(allowed)},
            )
    elif kind == LabelTaskKind.JUDGE_SCORE:
        low, high = int(schema["scale"][0]), int(schema["scale"][1])
        score = value.get("score")
        if not isinstance(score, int) or isinstance(score, bool):
            raise ValidationError("Puan tam sayi olmalidir.", code="invalid_score")
        if not low <= score <= high:
            raise ValidationError(
                f"Puan {low} ile {high} arasinda olmalidir.", code="score_out_of_range"
            )
    else:
        if not isinstance(value.get("text"), str):
            raise ValidationError("Duzeltilmis metin zorunludur.", code="missing_text")


async def skip_task(session: AsyncSession, task: LabelTask) -> LabelTask:
    # Atlama, etiketleme ile ayni kurallara uyar. Eskiden kapanmis (disa
    # aktarilmis) projede de gorevler degisiyordu; etiketlenmis bir gorev
    # atlaninca ilerleme onu "atlandi" sayiyor, disa aktarim etiketini yine
    # aliyordu.
    label_project = (
        await session.execute(select(LabelProject).where(LabelProject.id == task.label_project_id))
    ).scalar_one()
    if label_project.status != str(LabelProjectStatus.ACTIVE):
        raise ConflictError("Bu etiketleme projesi kapali.", code="label_project_closed")
    if task.status in {str(LabelTaskStatus.ANNOTATED), str(LabelTaskStatus.UNCERTAIN)}:
        raise ConflictError(
            "Etiketlenmis gorev atlanamaz; etiketi degistirmek icin yeniden etiketleyin.",
            code="task_already_annotated",
        )
    task.status = str(LabelTaskStatus.SKIPPED)
    await session.flush()
    return task


async def progress(session: AsyncSession, label_project_id: uuid.UUID) -> dict[str, Any]:
    rows = (
        await session.execute(
            select(LabelTask.status, func.count(LabelTask.id))
            .where(LabelTask.label_project_id == label_project_id)
            .group_by(LabelTask.status)
        )
    ).all()
    counts = {str(status): int(count) for status, count in rows}
    total = sum(counts.values())
    done = counts.get(str(LabelTaskStatus.ANNOTATED), 0) + counts.get(
        str(LabelTaskStatus.UNCERTAIN), 0
    )
    return {
        "total": total,
        "counts": counts,
        "annotated": done,
        "progress": round(done / total, 4) if total else 0.0,
        "golden": await golden_accuracy(session, label_project_id),
    }


async def golden_accuracy(session: AsyncSession, label_project_id: uuid.UUID) -> dict[str, Any]:
    """Altin orneklerde etiketleyicilerin isabeti.

    Dusuk isabet iki sey anlatabilir ve ikisi de rapor edilir cunku
    ayrimi yapan sey SAYININ KENDISI degildir:

    - Etiketleyiciler farkli altin orneklerde yaniliyorsa sorun
      dikkattir.
    - Herkes AYNI altin ornekte yaniliyorsa sorun yonergededir; o ornek
      yonergeden cikarilamayan bir karar isteyen ornektir.

    Ikinci durum daha onemlidir ve daha sik goz ardi edilir: kotu
    etiketleyici aranirken belirsiz yonerge gozden kacar. Bu yuzden
    yanlis cevap alan ornekler TEK TEK dondurulur.
    """
    pairs = (
        await session.execute(
            select(LabelTask, LabelAnnotation)
            .join(LabelAnnotation, LabelAnnotation.label_task_id == LabelTask.id)
            .where(
                LabelTask.label_project_id == label_project_id,
                LabelTask.is_golden.is_(True),
            )
            .order_by(LabelTask.order_index)
        )
    ).all()

    total_golden = int(
        (
            await session.execute(
                select(func.count(LabelTask.id)).where(
                    LabelTask.label_project_id == label_project_id,
                    LabelTask.is_golden.is_(True),
                )
            )
        ).scalar_one()
    )
    if not total_golden:
        return {"measured": False, "total": 0, "reason": "Bu projede altin ornek yok."}
    if not pairs:
        return {
            "measured": False,
            "total": total_golden,
            "answered": 0,
            "reason": "Altin orneklerin hicbiri henuz etiketlenmedi.",
        }

    correct = 0
    misses: list[dict[str, Any]] = []
    for task, annotation in pairs:
        expected = task.expected_value_json or {}
        actual = annotation.value_json or {}
        if _values_match(expected, actual):
            correct += 1
        else:
            misses.append(
                {
                    "order_index": task.order_index,
                    "expected": expected,
                    "actual": actual,
                    "annotator_id": (
                        str(annotation.annotator_id) if annotation.annotator_id else None
                    ),
                }
            )
    answered = len(pairs)
    return {
        "measured": True,
        "total": total_golden,
        "answered": answered,
        "correct": correct,
        "accuracy": round(correct / answered, 4),
        # Yanlis cevaplanan ornekler tek tek durur: hepsi AYNI ornekse
        # sorun yonergededir, dagilmissa dikkattedir.
        "misses": misses[:50],
    }


def _values_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """Beklenen cevapla verilen cevap ayni mi.

    Etiket listelerinde SIRA onemsizdir: `["a","b"]` ile `["b","a"]`
    ayni cevaptir. Duz esitlik bunu yanlis sayar ve isabeti oldugundan
    dusuk gosterirdi.
    """
    for key, want in expected.items():
        got = actual.get(key)
        if isinstance(want, list) and isinstance(got, list):
            if sorted(map(str, want)) != sorted(map(str, got)):
                return False
        elif want != got:
            return False
    return True


# --- Label Studio uyumlulugu (Bolum 10.3) ----------------------------------


async def export_label_studio(
    session: AsyncSession,
    label_project: LabelProject,
    *,
    limit: int = MAX_TASKS,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Label Studio JSON formatinda disa aktarim (sayfalanabilir)."""
    tasks = list(
        (
            await session.execute(
                select(LabelTask)
                .where(LabelTask.label_project_id == label_project.id)
                .order_by(LabelTask.order_index)
                .limit(limit)
                .offset(offset)
            )
        ).scalars()
    )
    task_ids = [task.id for task in tasks]
    annotations = {
        a.label_task_id: a
        for a in (
            await session.execute(
                select(LabelAnnotation).where(
                    LabelAnnotation.label_project_id == label_project.id,
                    LabelAnnotation.label_task_id.in_(task_ids or [uuid.uuid4()]),
                )
            )
        ).scalars()
    }

    kind = LabelTaskKind(label_project.kind)
    out: list[dict[str, Any]] = []
    for task in tasks:
        annotation = annotations.get(task.id)
        payload = task.payload_json or {}
        data = (
            {"text": payload.get("text", "")}
            if kind == LabelTaskKind.TEXT_CLASSIFICATION
            else {"audio": payload.get("audio_path", ""), "text": payload.get("text", "")}
        )
        item: dict[str, Any] = {
            "id": task.order_index + 1,
            "data": data,
            "meta": {"platform_task_id": str(task.id), "status": task.status},
            "annotations": [],
        }
        if annotation is not None:
            if kind == LabelTaskKind.TEXT_CLASSIFICATION:
                result = [
                    {
                        "from_name": "label",
                        "to_name": "text",
                        "type": "choices",
                        "value": {"choices": list(annotation.value_json.get("labels", []))},
                    }
                ]
            else:
                result = [
                    {
                        "from_name": "transcription",
                        "to_name": "audio",
                        "type": "textarea",
                        "value": {"text": [str(annotation.value_json.get("text", ""))]},
                    }
                ]
            item["annotations"].append(
                {
                    "id": str(annotation.id),
                    "created_at": annotation.annotated_at.isoformat(),
                    "lead_time": (annotation.duration_ms or 0) / 1000,
                    "completed_by": str(annotation.annotator_id or ""),
                    "was_cancelled": False,
                    "result": result,
                }
            )
        out.append(item)
    return out


async def import_label_studio(
    session: AsyncSession,
    label_project: LabelProject,
    payload: list[dict[str, Any]],
    *,
    user_id: uuid.UUID,
) -> dict[str, Any]:
    """Label Studio JSON'undan annotation'lari ice aktarir."""
    tasks = {
        task.order_index: task
        for task in (
            await session.execute(
                select(LabelTask).where(LabelTask.label_project_id == label_project.id)
            )
        ).scalars()
    }
    kind = LabelTaskKind(label_project.kind)
    imported = 0
    skipped = 0
    errors: list[dict[str, Any]] = []

    for item in payload:
        try:
            order_index = int(item.get("id", 0)) - 1
        except (TypeError, ValueError):
            skipped += 1
            continue
        task = tasks.get(order_index)
        if task is None:
            skipped += 1
            continue
        annotations = item.get("annotations") or []
        if not annotations:
            skipped += 1
            continue
        result = (annotations[0].get("result") or [{}])[0]
        value = result.get("value", {})
        parsed: dict[str, Any]
        try:
            if kind == LabelTaskKind.TEXT_CLASSIFICATION:
                parsed = {"labels": list(value.get("choices", []))}
            else:
                texts = value.get("text") or [""]
                parsed = {"text": str(texts[0])}
            await annotate(
                session,
                task=task,
                value=parsed,
                duration_ms=int(float(annotations[0].get("lead_time", 0)) * 1000) or None,
                is_uncertain=False,
                user_id=user_id,
            )
            imported += 1
        except ValidationError as exc:
            errors.append({"id": item.get("id"), "error": exc.message})
    return {"imported": imported, "skipped": skipped, "errors": errors[:50]}


# --- Etiketli cikti -> yeni DatasetVersion ---------------------------------


async def export_to_dataset_version(
    session: AsyncSession, label_project: LabelProject, *, user_id: uuid.UUID
) -> DatasetVersion:
    """Etiketli ciktiyi yeni, immutable bir DatasetVersion olarak uretir.

    Proje bir kez disa aktarilinca `completed` olur ve etiketleme kapanir;
    ikinci disa aktarim AYNI icerikte kopya bir versiyon uretirdi.
    """
    kind = LabelTaskKind(label_project.kind)
    if kind == LabelTaskKind.JUDGE_SCORE:
        raise ConflictError(
            "Yargic referans projeleri veri seti versiyonu uretmez; sonuc degerlendirmeye "
            "yazilir (judge-agreement).",
            code="export_not_supported",
        )
    if (
        label_project.status == str(LabelProjectStatus.COMPLETED)
        or label_project.exported_dataset_version_id is not None
    ):
        raise ConflictError(
            "Bu etiketleme projesi zaten disa aktarildi; ayni icerikle ikinci bir versiyon "
            "uretilmez. Uretilen versiyonu kullanin.",
            code="label_project_already_exported",
            detail={
                "exported_dataset_version_id": (
                    str(label_project.exported_dataset_version_id)
                    if label_project.exported_dataset_version_id
                    else None
                )
            },
        )
    source_version = await dataset_service.get_version(
        session, label_project.source_dataset_version_id
    )
    dataset = await dataset_service.get_dataset(session, source_version.dataset_id)

    tasks = list(
        (
            await session.execute(
                select(LabelTask)
                .where(LabelTask.label_project_id == label_project.id)
                .order_by(LabelTask.order_index)
            )
        ).scalars()
    )
    annotations = {
        a.label_task_id: a
        for a in (
            await session.execute(
                select(LabelAnnotation).where(LabelAnnotation.label_project_id == label_project.id)
            )
        ).scalars()
    }

    lines: list[str] = []
    annotated_count = 0
    referenced_assets: set[str] = set()
    for task in tasks:
        annotation = annotations.get(task.id)
        if annotation is None or annotation.is_uncertain:
            continue
        payload = task.payload_json or {}
        # Kaynak satirin ek alanlari (kaynak belge, kullanici...) korunur:
        # kaynak versiyonun `group_by` ayari yeni versiyona da tasinir ve
        # alan yoksa dogrulama "veride bulunamadi" ile duserdi.
        raw = dict(payload.get("raw") or {})
        row: dict[str, Any]
        if kind == LabelTaskKind.TEXT_CLASSIFICATION:
            labels = [str(label) for label in annotation.value_json.get("labels", [])]
            if not labels:
                continue
            # Cok etiketli projede `label` bir listedir; dogrulayici ve
            # egitim sablonu (`problem_type=multi_label`) bu bicimi okur.
            multi = bool(label_project.label_schema_json.get("multi_label"))
            row = {**raw, "text": payload.get("text", ""), "label": labels if multi else labels[0]}
        else:
            raw["text"] = str(annotation.value_json.get("text", ""))
            row = raw
            audio_path = str(row.get("audio_path") or "")
            if audio_path:
                referenced_assets.add(audio_path.rsplit("/", 1)[-1])
        lines.append(json.dumps(row, ensure_ascii=False))
        annotated_count += 1

    if not lines:
        raise ConflictError("Disa aktarilacak tamamlanmis annotation yok.", code="no_annotations")

    new_version = await dataset_service.create_version(
        session,
        dataset,
        user_id=user_id,
        notes=f"'{label_project.name}' etiketleme projesinden uretildi.",
        derived_from=source_version,
        lineage={
            "source_dataset_version_id": str(source_version.id),
            "label_project_id": str(label_project.id),
            "label_schema": label_project.label_schema_json,
            "annotated_rows": annotated_count,
            "total_tasks": len(tasks),
            "exported_at": utcnow().isoformat(),
        },
    )

    content = ("\n".join(lines) + "\n").encode("utf-8")
    await dataset_service.upload_single_file(
        session,
        dataset,
        new_version,
        filename="labeled.jsonl",
        role=DatasetFileRole.RAW,
        content=content,
    )
    if referenced_assets:
        # Transcript duzeltmenin ciktisi ses dosyalariyla birlikte egitilebilir
        # olmali. Eskiden yalnizca `labeled.jsonl` yaziliyordu ve yeni versiyon
        # `asset_not_found` ile gecersiz kaliyordu. Kopya sunucu tarafindadir.
        await _copy_assets(session, dataset, source_version, new_version, referenced_assets)
    new_version.split_config_json = {
        **(source_version.split_config_json or {}),
        "leakage_threshold": 0.8,
    }
    new_version.status = str(DatasetVersionStatus.VALIDATING)
    label_project.exported_dataset_version_id = new_version.id
    label_project.status = str(LabelProjectStatus.COMPLETED)
    await session.flush()
    log.info(
        "labeling.exported",
        label_project_id=str(label_project.id),
        new_version_id=str(new_version.id),
        rows=annotated_count,
    )
    return new_version


async def _copy_assets(
    session: AsyncSession,
    dataset: Dataset,
    source: DatasetVersion,
    target: DatasetVersion,
    names: set[str],
) -> int:
    """Kaynak versiyondaki medya dosyalarini yeni versiyona kopyalar."""
    prefix = dataset_service.version_prefix(dataset.project_id, dataset.id, target.version_no)
    copied = 0
    for file_row in await dataset_service.version_files(session, source.id):
        if file_row.role != str(DatasetFileRole.ASSET) or file_row.filename not in names:
            continue
        key = f"{prefix}/{file_row.filename}"
        await storage.copy_object(settings.s3_bucket_datasets, file_row.s3_key, key)
        session.add(
            DatasetFile(
                dataset_version_id=target.id,
                s3_key=key,
                filename=file_row.filename,
                size_bytes=file_row.size_bytes,
                sha256=file_row.sha256,
                role=file_row.role,
                content_type=file_row.content_type,
            )
        )
        target.size_bytes = int(target.size_bytes or 0) + int(file_row.size_bytes or 0)
        copied += 1
    await session.flush()
    return copied


async def get_label_project(session: AsyncSession, label_project_id: uuid.UUID) -> LabelProject:
    row = (
        await session.execute(select(LabelProject).where(LabelProject.id == label_project_id))
    ).scalar_one_or_none()
    if row is None:
        raise NotFoundError("Etiketleme projesi bulunamadi.")
    return row
