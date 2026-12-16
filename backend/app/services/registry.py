"""Model registry: ModelVersion durum makinesi ve promote kapisi (Bolum 12.4).

MLflow Model Registry KULLANILMAZ; tek dogruluk kaynagi bu tablodur.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, NotFoundError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.enums import EvaluationStatus, ModelVersionStatus
from app.models.evaluation import EvaluationRun, EvaluationSuite
from app.models.model import FineTunedModel, ModelVersion
from app.models.training import TrainingRun
from app.schemas.model import PromoteGateResult

log = get_logger(__name__)

ALLOWED_STATUS_TRANSITIONS: dict[ModelVersionStatus, frozenset[ModelVersionStatus]] = {
    ModelVersionStatus.DRAFT: frozenset(
        {ModelVersionStatus.VALIDATED, ModelVersionStatus.ARCHIVED}
    ),
    ModelVersionStatus.VALIDATED: frozenset(
        {ModelVersionStatus.PROMOTED, ModelVersionStatus.DRAFT, ModelVersionStatus.ARCHIVED}
    ),
    ModelVersionStatus.PROMOTED: frozenset({ModelVersionStatus.ARCHIVED}),
    ModelVersionStatus.ARCHIVED: frozenset({ModelVersionStatus.DRAFT}),
}


def is_better(key: str, candidate: float, incumbent: float) -> bool:
    # Yon kurali tek yerde: metric_semantics (panel, checkpoint secimi ve
    # saklama ayni kurali kullanir).
    from app.services.metric_semantics import is_better as _is_better

    return _is_better(key, candidate, incumbent)


async def get_version(session: AsyncSession, version_id: uuid.UUID) -> ModelVersion:
    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model versiyonu bulunamadi.")
    return version


async def project_id_for_version(session: AsyncSession, version: ModelVersion) -> uuid.UUID:
    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()
    return model.project_id


async def create_version(
    session: AsyncSession,
    *,
    fine_tuned_model_id: uuid.UUID,
    source_run_id: uuid.UUID,
    source_checkpoint_id: uuid.UUID | None,
    notes: str | None,
) -> ModelVersion:
    run = (
        await session.execute(select(TrainingRun).where(TrainingRun.id == source_run_id))
    ).scalar_one_or_none()
    if run is None:
        raise NotFoundError("Kaynak run bulunamadi.")

    last_no = (
        await session.execute(
            select(func.max(ModelVersion.version_no)).where(
                ModelVersion.fine_tuned_model_id == fine_tuned_model_id
            )
        )
    ).scalar_one() or 0

    version = ModelVersion(
        fine_tuned_model_id=fine_tuned_model_id,
        version_no=int(last_no) + 1,
        source_run_id=source_run_id,
        source_checkpoint_id=source_checkpoint_id or run.best_checkpoint_id,
        status=str(ModelVersionStatus.DRAFT),
        metrics_snapshot_json=dict(run.final_metrics_json or {}),
        is_mock=run.is_mock,
        notes=notes,
    )
    session.add(version)
    await session.flush()
    return version


async def gold_suite(session: AsyncSession, project_id: uuid.UUID) -> EvaluationSuite | None:
    return (
        await session.execute(
            select(EvaluationSuite).where(
                EvaluationSuite.project_id == project_id,
                EvaluationSuite.is_gold.is_(True),
            )
        )
    ).scalar_one_or_none()


async def current_promoted(
    session: AsyncSession, fine_tuned_model_id: uuid.UUID
) -> ModelVersion | None:
    return (
        await session.execute(
            select(ModelVersion).where(
                ModelVersion.fine_tuned_model_id == fine_tuned_model_id,
                ModelVersion.status == str(ModelVersionStatus.PROMOTED),
            )
        )
    ).scalar_one_or_none()


def _latency_delta(candidate: dict[str, Any], incumbent: dict[str, Any]) -> dict[str, Any]:
    """Iki degerlendirmenin gecikme farki.

    Olculmediyse uydurulmaz: `measured: False` doner ve arayuz bunu
    "olculmedi" diye gosterir.
    """
    left = candidate.get("latency") or {}
    right = incumbent.get("latency") or {}
    if not (left.get("measured") and right.get("measured")):
        return {"measured": False}

    result: dict[str, Any] = {"measured": True}
    for key in ("p50_ms", "p95_ms", "mean_ms"):
        new_value, old_value = left.get(key), right.get(key)
        if not isinstance(new_value, int | float) or not isinstance(old_value, int | float):
            continue
        result[key] = {
            "candidate": new_value,
            "incumbent": old_value,
            "delta": round(new_value - old_value, 3),
            "relative": round((new_value - old_value) / old_value, 4) if old_value else None,
        }
    return result


def _significance(
    candidate: dict[str, Any], incumbent: dict[str, Any], metric: str
) -> dict[str, Any]:
    """Iki sonuc arasindaki fark olcum belirsizliginden buyuk mu?

    Iki sinyal birlikte verilir:

      - `intervals_overlap`: guven araliklari kesisiyorsa fark tek basina
        kanit degildir.
      - `below_detectable`: gold set bu buyuklukte bir farki ayirt
        edemeyecek kadar kucukse, fark her halukarda gurultudur.

    Karar DEGISTIRILMEZ - kapi yine birincil metrige gore calisir. Burada
    yapilan, kullaniciya farkin ne kadar guvenilir oldugunu SOYLEMEKTIR.
    """
    result: dict[str, Any] = {"metric": metric}
    candidate_confidence = candidate.get("confidence") or {}
    incumbent_confidence = incumbent.get("confidence") or {}

    sample_counts = [
        int(c["sample_count"])
        for c in (candidate_confidence, incumbent_confidence)
        if isinstance(c.get("sample_count"), int)
    ]
    if sample_counts:
        result["sample_count"] = min(sample_counts)
        result["underpowered"] = any(
            bool(c.get("underpowered")) for c in (candidate_confidence, incumbent_confidence)
        )

    # Esik iki taraftan HANGISINDE varsa oradan okunur. Eski bir
    # degerlendirme (bu ozellik eklenmeden once kosmus) `confidence`
    # tasimaz; tek tarafli veri yuzunden anlamlilik sessizce
    # hesaplanmamasindansa, var olan taraf kullanilir.
    detectable = candidate_confidence.get(
        "minimum_detectable_difference"
    ) or incumbent_confidence.get("minimum_detectable_difference")
    candidate_value = metric_value(candidate, metric)
    incumbent_value = metric_value(incumbent, metric)
    if isinstance(detectable, int | float) and None not in (candidate_value, incumbent_value):
        difference = abs(float(candidate_value) - float(incumbent_value))  # type: ignore[arg-type]
        result["minimum_detectable_difference"] = detectable
        result["observed_difference"] = round(difference, 6)
        result["below_detectable"] = difference < float(detectable)

    left = (candidate_confidence.get("intervals") or {}).get(metric)
    right = (incumbent_confidence.get("intervals") or {}).get(metric)
    from app.services.comparison import intervals_overlap

    # Ortusme TEK yerde tanimli; karsilastirma ekrani da ayni fonksiyonu
    # kullanir. Iki ayri tanim ayni iki sonuca iki farkli hukum verebilirdi.
    overlap = intervals_overlap(left, right)
    if overlap is not None:
        result["candidate_interval"] = left
        result["incumbent_interval"] = right
        result["intervals_overlap"] = overlap

    return result


def _reason(code: str, **params: Any) -> dict[str, Any]:
    """Kapi gerekcesinin kodlu cumlesi: arayuz `promoteGate.<kod>`dan kurar."""
    return {"code": code, "params": params}


async def evaluate_promote_gate(session: AsyncSession, version: ModelVersion) -> PromoteGateResult:
    """Terfi kapisi: gold set sonucu VE uyum dosyasi.

    Iki kapi birlikte degerlendirilir. Gold set kapisi "bu versiyon
    oncekinden iyi mi" sorusunu, kanit kapisi "bu versiyonun nasil
    uretildigi belgelenmis mi" sorusunu yanitlar. Ikincisi eksikse
    terfi ENGELLENIR; kullanici gerekce yazarak gecebilir ve gerekce
    hem denetim kaydina hem uyum dosyasinin terfi kaydina duser.

    "Olculmedi" sessizce gecilmez: eskiden gold set tanimli degilse
    kapi hic uygulanmiyordu ve hicbir kanit istenmeden terfi oluyordu.
    """
    from app.services import dossier as dossier_service

    result = await _evaluate_gold_gate(session, version)
    if version.is_mock:
        return result

    built = await dossier_service.build(session, version)
    dossier_gate = dossier_service.gate(built)
    result.dossier = dossier_gate
    if dossier_gate["complete"]:
        return result

    missing = ", ".join(dossier_gate["missing_items"])
    gap_reason = f"Uyum dosyasi eksik ({missing}); eksik kanitla terfi edilemez."
    if result.allowed:
        return result.model_copy(
            update={
                "allowed": False,
                "reason": gap_reason,
                "reason_parts": [_reason("dossier_incomplete", missing_items=missing)],
                "requires_override": True,
            }
        )
    # Gold kapisi zaten engelliyorsa iki gerekce BIRLIKTE yazilir; birini
    # gizlemek, override yazan kisiyi eksik bilgiyle karar vermeye iter.
    return result.model_copy(
        update={
            "reason": f"{result.reason} Ayrica: {gap_reason}",
            "reason_parts": [
                *result.reason_parts,
                _reason("dossier_incomplete", missing_items=missing, variant="also"),
            ],
            "requires_override": result.requires_override,
        }
    )


async def _evaluate_gold_gate(session: AsyncSession, version: ModelVersion) -> PromoteGateResult:
    """Gold set kapisi (Bolum 12.4).

    Mevcut `promoted` versiyondan kotu sonuc promote'u ENGELLER; kullanici
    gerekce yazarak override edebilir (audit log'a duser).
    """

    if version.is_mock:
        return PromoteGateResult(
            allowed=False,
            reason=("Mock (DEMO) run'dan tureyen versiyonlar registry'ye promote edilemez."),
            reason_parts=[_reason("mock_version")],
            requires_override=False,
        )

    project_id = await project_id_for_version(session, version)
    suite = await gold_suite(session, project_id)
    if suite is None:
        return PromoteGateResult(
            allowed=True,
            reason="Projede gold set tanimli degil; kapi uygulanmadi.",
            reason_parts=[_reason("no_gold_suite")],
        )

    candidate_run = (
        await session.execute(
            select(EvaluationRun)
            .where(
                EvaluationRun.suite_id == suite.id,
                EvaluationRun.model_version_id == version.id,
                EvaluationRun.status == str(EvaluationStatus.COMPLETED),
            )
            .order_by(EvaluationRun.finished_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if candidate_run is None:
        return PromoteGateResult(
            allowed=False,
            reason=(
                "Bu versiyon gold set uzerinde degerlendirilmemis. "
                "Once gold set degerlendirmesini calistirin."
            ),
            reason_parts=[_reason("not_evaluated_on_gold")],
            gold_suite_id=suite.id,
            requires_override=True,
        )

    incumbent = await current_promoted(session, version.fine_tuned_model_id)
    if incumbent is None:
        return PromoteGateResult(
            allowed=True,
            reason="Mevcut promoted versiyon yok; ilk promote.",
            reason_parts=[_reason("first_promote")],
            gold_suite_id=suite.id,
            candidate_metrics=dict(candidate_run.results_json or {}),
        )

    incumbent_run = (
        await session.execute(
            select(EvaluationRun)
            .where(
                EvaluationRun.suite_id == suite.id,
                EvaluationRun.model_version_id == incumbent.id,
                EvaluationRun.status == str(EvaluationStatus.COMPLETED),
            )
            .order_by(EvaluationRun.finished_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if incumbent_run is None:
        return PromoteGateResult(
            allowed=True,
            reason="Mevcut versiyonun gold set sonucu yok; karsilastirma yapilamadi.",
            reason_parts=[_reason("incumbent_not_evaluated")],
            gold_suite_id=suite.id,
            candidate_metrics=dict(candidate_run.results_json or {}),
        )

    from app.services.evaluation import precision_mismatch

    mismatch = precision_mismatch(suite, candidate_run, incumbent_run)
    if mismatch is not None:
        # 4-bit tabanla olculen eski bir sonuc bf16 olcumle kiyaslanamaz
        # (QLoRA adaptoru 4-bit tabanda 1,000, bf16'da 0,470 aldi).
        return PromoteGateResult(
            allowed=False,
            reason=(
                "Aday ve mevcut versiyon farkli hassasiyetle olculdu "
                f"({mismatch['candidate']} / {mismatch['other'] or 'kayitsiz'}); "
                "karsilastirma gecersiz. Mevcut versiyonu gold set uzerinde yeniden "
                "degerlendirin."
            ),
            reason_parts=[
                _reason(
                    "precision_mismatch",
                    candidate=mismatch["candidate"],
                    **(
                        {"incumbent": mismatch["other"]}
                        if mismatch["other"]
                        else {"variant": "unrecorded"}
                    ),
                )
            ],
            gold_suite_id=suite.id,
            candidate_metrics=dict(candidate_run.results_json or {}),
            incumbent_metrics=dict(incumbent_run.results_json or {}),
            requires_override=True,
        )

    primary_key = str(
        (suite.metric_config_json or {}).get("primary_metric")
        or guess_primary_metric(candidate_run.results_json or {})
    )
    candidate_metrics = dict(candidate_run.results_json or {})
    incumbent_metrics = dict(incumbent_run.results_json or {})
    candidate_value = metric_value(candidate_metrics, primary_key)
    incumbent_value = metric_value(incumbent_metrics, primary_key)

    comparison = {
        "primary_metric": primary_key,
        "candidate": candidate_value,
        "incumbent": incumbent_value,
        "incumbent_version_id": str(incumbent.id),
        "incumbent_version_no": incumbent.version_no,
        # Kalite tek basina karar verdirmez. Terfi ekraninda "dogruluk
        # artti ama gecikme de artti" gorulebilsin diye maliyet de tasinir.
        "latency": _latency_delta(candidate_metrics, incumbent_metrics),
        # Fark GURULTU mu? Kapi eskiden iki sayiyi karsilastirip karar
        # veriyor, aradaki farkin olcum belirsizliginden buyuk olup
        # olmadigini SOYLEMIYORDU. 51 orneklik bir gold set'te %5'lik bir
        # fark ayirt edilemez; kapi onu "iyi" sayip terfi ettiriyordu.
        "significance": _significance(candidate_metrics, incumbent_metrics, primary_key),
    }

    if candidate_value is None or incumbent_value is None:
        return PromoteGateResult(
            allowed=True,
            reason=f"'{primary_key}' metrigi karsilastirilamadi; kapi uygulanmadi.",
            reason_parts=[_reason("metric_not_comparable", metric=primary_key)],
            gold_suite_id=suite.id,
            candidate_metrics=candidate_metrics,
            incumbent_metrics=incumbent_metrics,
            comparison=comparison,
        )

    better = is_better(primary_key, candidate_value, incumbent_value)
    comparison["is_better"] = better
    comparison["delta"] = round(candidate_value - incumbent_value, 6)
    # Fark olcum belirsizliginden kucukse bu SOYLENIR. Terfi yine mumkun;
    # engellenen sey sessizce "iyi" denmesidir.
    significance = comparison["significance"]
    noise = isinstance(significance, dict) and bool(
        significance.get("below_detectable") or significance.get("intervals_overlap")
    )
    caveat = (
        " Ancak fark olcum belirsizliginden kucuk: bu gold set'te "
        "bu buyuklukte bir fark gurultuden ayrilamaz."
        if noise
        else ""
    )
    values = {"metric": primary_key, "candidate": candidate_value, "incumbent": incumbent_value}
    if better:
        return PromoteGateResult(
            allowed=True,
            reason=(
                f"Gold set '{primary_key}' metriginde mevcut versiyondan iyi "
                f"({candidate_value} / {incumbent_value})." + caveat
            ),
            reason_parts=[
                _reason("better", **values),
                *([_reason("noise_caveat")] if noise else []),
            ],
            gold_suite_id=suite.id,
            candidate_metrics=candidate_metrics,
            incumbent_metrics=incumbent_metrics,
            comparison=comparison,
        )
    # Iki deger BIREBIR ayniysa "kotu" demek yanlistir; fark yoktur.
    # Fark olcum esiginin altindaysa da "kotu" demek, olculemeyen bir seyi
    # olculmus gibi gostermektir. Ikisinde de promote ENGELLENIR (kanit
    # yoksa terfi yok) ama gerekce dogru yazilir.
    difference = abs(candidate_value - incumbent_value)
    if difference == 0:
        blocked_reason = (
            f"Gold set '{primary_key}' metriginde fark YOK "
            f"({candidate_value}). Daha iyi oldugu gosterilmedigi icin promote edilmedi."
        )
        blocked_part = _reason("no_difference", metric=primary_key, candidate=candidate_value)
    elif noise:
        blocked_reason = (
            f"Gold set '{primary_key}' metriginde fark olcum belirsizliginin ALTINDA "
            f"({candidate_value} / {incumbent_value}). Bu gold set'te "
            f"({significance.get('sample_count') if isinstance(significance, dict) else '?'} "
            "ornek) bu buyuklukte "
            "bir fark gurultuden ayrilamaz; promote edilmedi."
        )
        sample_count = significance.get("sample_count") if isinstance(significance, dict) else None
        blocked_part = _reason(
            "below_detectable",
            metric=primary_key,
            candidate=candidate_value,
            incumbent=incumbent_value,
            sample_count=sample_count if sample_count is not None else "?",
        )
    else:
        blocked_reason = (
            f"Gold set '{primary_key}' metriginde mevcut promoted versiyondan KOTU "
            f"({candidate_value} / {incumbent_value}). Promote engellendi."
        )
        blocked_part = _reason("worse", **values)
    return PromoteGateResult(
        allowed=False,
        reason=blocked_reason,
        reason_parts=[blocked_part],
        gold_suite_id=suite.id,
        candidate_metrics=candidate_metrics,
        incumbent_metrics=incumbent_metrics,
        comparison=comparison,
        requires_override=True,
    )


def guess_primary_metric(results: dict[str, Any]) -> str:
    from app.services.metric_semantics import primary_metric_key

    key = primary_metric_key(results)
    if key is not None:
        return key
    return next(iter(results), "eval_loss")


def metric_value(results: dict[str, Any], key: str) -> float | None:
    value = results.get(key)
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict) and isinstance(value.get("value"), int | float):
        return float(value["value"])
    return None


async def change_status(
    session: AsyncSession,
    version: ModelVersion,
    *,
    target: ModelVersionStatus,
    user_id: uuid.UUID,
    override_reason: str | None = None,
) -> tuple[ModelVersion, PromoteGateResult | None]:
    current = ModelVersionStatus(version.status)
    if target not in ALLOWED_STATUS_TRANSITIONS.get(current, frozenset()):
        raise ConflictError(
            f"Gecersiz durum gecisi: {current} -> {target}",
            code="invalid_model_status_transition",
            detail={
                "allowed": sorted(
                    str(s) for s in ALLOWED_STATUS_TRANSITIONS.get(current, frozenset())
                )
            },
        )

    gate: PromoteGateResult | None = None
    if target == ModelVersionStatus.PROMOTED:
        gate = await evaluate_promote_gate(session, version)
        if not gate.allowed and (not gate.requires_override or not override_reason):
            await _emit_gate_blocked(session, version, gate="promote", reason=gate.reason)
        if not gate.allowed:
            if not gate.requires_override:
                raise ConflictError(gate.reason, code="promote_blocked")
            if not override_reason:
                raise ConflictError(
                    gate.reason + " Devam etmek icin gerekce yazmalisiniz.",
                    code="promote_gate_override_required",
                    detail={"gate": gate.model_dump()},
                )
        # Ayni model icin yalnizca tek promoted versiyon.
        incumbent = await current_promoted(session, version.fine_tuned_model_id)
        if incumbent is not None and incumbent.id != version.id:
            incumbent.status = str(ModelVersionStatus.ARCHIVED)
            incumbent.archived_at = utcnow()

        version.promoted_at = utcnow()
        version.promoted_by_id = user_id

    if target == ModelVersionStatus.ARCHIVED:
        version.archived_at = utcnow()
    else:
        # Arsivden donen versiyon yeniden canlidir. Eskiden arsiv zamani
        # kaliyordu: checkpoint silme kapisi yalnizca `archived_at` bos
        # versiyonlari "kullanimda" saydigi icin taslaga donmus versiyonun
        # agirliklari silinebiliyor, pano da onu sayimdan dusuruyordu.
        version.archived_at = None

    version.status = str(target)
    await session.flush()
    return version, gate


async def _emit_gate_blocked(
    session: AsyncSession, version: ModelVersion, *, gate: str, reason: str
) -> None:
    """Kapi takildiginda webhook. Hata yukselmeden ONCE ve ayri oturumda:
    istegin geri alinmasi bildirimi silmez."""
    from app.services import webhooks

    await webhooks.emit(
        "gate.blocked",
        project_id=await project_id_for_version(session, version),
        data={
            "gate": gate,
            "model_version_id": str(version.id),
            "version_no": version.version_no,
            "reason": reason,
        },
    )


async def set_gold_suite(
    session: AsyncSession, suite: EvaluationSuite, *, is_gold: bool
) -> EvaluationSuite:
    if is_gold:
        existing = await gold_suite(session, suite.project_id)
        if existing is not None and existing.id != suite.id:
            existing.is_gold = False
            # Kismi tekil indeks ertelenemez: eski gold once yazilmali,
            # yoksa ayni flush'ta iki gold gorulur.
            await session.flush()
    suite.is_gold = is_gold
    await session.flush()
    return suite
