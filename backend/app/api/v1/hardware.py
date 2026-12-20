"""Hardware profiles, quantization catalogs and capacity calculation.

Endpoints that answer "Which model can I train, and which can I run, on this
hardware?".
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    get_project_for_user,
)
from app.core.errors import NotFoundError, ValidationError
from app.models.model import BaseModelCatalog
from app.schemas.hardware import (
    ActiveHardwareOut,
    CapacityRequest,
    CapacityResponse,
    CompatibilityMatrix,
    CustomHardwareIn,
    ExportQuantizationOut,
    HardwareProfileOut,
    HostMetricsOut,
    InferenceFeasibilityOut,
    MakeOrBuyRequest,
    MakeOrBuyResponse,
    ModelCompatibilityRow,
    QuantizationOut,
    TrainingFeasibilityOut,
)
from app.services import make_or_buy as make_or_buy_service
from app.services.capacity import (
    evaluate_inference,
    evaluate_training,
    find_feasible_training_config,
    summarize_quantization_options,
)
from app.services.hardware import (
    DETECTED_PROFILE_KEYS,
    PROFILES,
    ComputeBackend,
    HardwareProfile,
    active_accelerator_name,
    custom_profile,
    get_profile,
    measured_profile,
    resolve_active_profile,
    verified_on_active_gpu,
)
from app.services.host_metrics import collect_host_metrics
from app.services.quantization import (
    EXPORT_QUANTIZATIONS,
    TRAINING_QUANTIZATIONS,
    export_quantizations_for_target,
    training_quantizations_for,
)
from app.services.vram import ModelShape
from app.templates.common_config import PRESET_TARGET_MODULES

router = APIRouter(prefix="/hardware", tags=["hardware"])


async def _resolve_profile(key: str | None, custom: CustomHardwareIn | None) -> HardwareProfile:
    """The hardware the calculation is made for.

    Without an explicit key it falls back to the machine's MEASURED hardware; if
    there is no measurement either, to a clearly marked fallback profile. No fixed
    reference card is assumed - a user working on another machine must see its
    own capacity.
    """
    if custom is not None:
        return custom_profile(
            name=custom.name,
            backend=ComputeBackend(custom.backend),
            accelerator_memory_mb=custom.accelerator_memory_mb,
            system_ram_mb=custom.system_ram_mb,
            cpu_cores=custom.cpu_cores,
            unified_memory=custom.unified_memory,
            memory_bandwidth_gbps=custom.memory_bandwidth_gbps,
            compute_capability=custom.compute_capability,
        )
    if key in DETECTED_PROFILE_KEYS:
        # The measured hardware is resolved ON THE SERVER; the client does not send
        # measured values as "custom hardware" (it used to, and the profile could
        # be labeled as "entered by hand").
        from app.services.host_metrics import detected_profile

        measured = measured_profile(await detected_profile() or {})
        if measured is not None:
            return measured
        active, _source = await resolve_active_profile()
        return active
    profile: HardwareProfile | None
    if key:
        profile = get_profile(key)
    else:
        profile, _source = await resolve_active_profile()
    if profile is None:
        raise NotFoundError(
            f"Unknown hardware profile: {key}",
            code="unknown_hardware_profile",
            detail={"available": [p.key for p in PROFILES]},
        )
    return profile


async def _resolve_shape(
    session: DbSession, request: CapacityRequest
) -> tuple[ModelShape, str | None, dict[str, Any]]:
    """Resolve the model shape from the catalog or from the fields given directly."""
    if request.base_model_id is not None:
        model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == request.base_model_id)
            )
        ).scalar_one_or_none()
        if model is None:
            raise NotFoundError("Base model not found.")
        shape = ModelShape(
            param_count=int(model.param_count),
            hidden_size=int(model.hidden_size or 2048),
            num_layers=int(model.num_layers or 24),
            vocab_size=int(model.vocab_size or 32000),
            num_attention_heads=int(model.num_attention_heads or 32),
            num_key_value_heads=(
                int(model.num_key_value_heads) if model.num_key_value_heads else None
            ),
            context_length=int(model.context_length or 0),
        )
        return shape, model.display_name, dict(model.vram_profile_json or {})

    if request.param_count is None:
        raise ValidationError(
            "Either base_model_id or param_count must be given.",
            code="model_shape_required",
        )
    shape = ModelShape(
        param_count=request.param_count,
        hidden_size=request.hidden_size or 2048,
        num_layers=request.num_layers or 24,
        vocab_size=request.vocab_size or 32000,
        num_attention_heads=request.num_attention_heads or 32,
        num_key_value_heads=request.num_key_value_heads,
        context_length=request.context_length or 0,
    )
    return shape, None, {}


@router.get(
    "/profiles",
    response_model=list[HardwareProfileOut],
    summary="Hardware profiles",
    dependencies=[Allow("authenticated")],
)
async def list_profiles(_user: CurrentUser) -> list[HardwareProfileOut]:
    return [HardwareProfileOut(**p.to_dict()) for p in PROFILES]


@router.get(
    "/quantizations/training",
    response_model=list[QuantizationOut],
    summary="Training quantization catalog",
    dependencies=[Allow("authenticated")],
)
async def list_training_quantizations(
    _user: CurrentUser,
    backend: str | None = Query(default=None, description="cuda | mps | rocm | cpu — filters"),
) -> list[QuantizationOut]:
    specs = (
        training_quantizations_for(ComputeBackend(backend)) if backend else TRAINING_QUANTIZATIONS
    )
    return [QuantizationOut(**spec.to_dict()) for spec in specs]


@router.get(
    "/quantizations/export",
    response_model=list[ExportQuantizationOut],
    summary="Export / inference quantization catalog",
    dependencies=[Allow("authenticated")],
)
async def list_export_quantizations(
    _user: CurrentUser,
    target: str | None = Query(default=None, description="gguf | gptq | awq | mlx | ..."),
) -> list[ExportQuantizationOut]:
    specs = export_quantizations_for_target(target) if target else list(EXPORT_QUANTIZATIONS)
    return [ExportQuantizationOut(**spec.to_dict()) for spec in specs]


@router.get(
    "/metrics",
    response_model=HostMetricsOut,
    summary="Actual hardware measurement (with its source)",
    dependencies=[Allow("infrastructure:read")],
)
async def host_metrics(_user: CurrentUser) -> HostMetricsOut:
    from app.services.host_metrics import worker_gpus

    metrics = await collect_host_metrics()
    payload = metrics.to_dict()
    if not payload.get("gpus"):
        # The API container cannot see the GPU; the card is the GPU worker's NVML measurement.
        payload["gpus"] = await worker_gpus()
    return HostMetricsOut(**payload)


@router.get(
    "/detected",
    response_model=HardwareProfileOut | None,
    summary="Profile derived from the measured hardware",
    dependencies=[Allow("infrastructure:read")],
)
async def detected(_user: CurrentUser) -> HardwareProfileOut | None:
    """Profile of the measured hardware; a value that cannot be measured is not made up.

    Missing memory used to be filled in as 8192 MB and missing cores as 4, and
    shown with the "Measured" label.
    """
    from app.services.host_metrics import detected_profile

    profile = measured_profile(await detected_profile() or {})
    return HardwareProfileOut(**profile.to_dict()) if profile is not None else None


@router.get(
    "/active",
    response_model=ActiveHardwareOut,
    summary="The hardware profile jobs are planned with, and its source",
    dependencies=[Allow("infrastructure:read")],
)
async def active(_user: CurrentUser) -> ActiveHardwareOut:
    """The measured hardware; without a measurement the installation's profile
    (DEFAULT_HARDWARE_PROFILE); without that the fallback assumption.

    The preflight plans with this profile. The Hardware page starts on it, so a
    server that cannot be measured but is configured (e.g. a DGX Spark) does not show
    the 8 GB assumption while its jobs are planned for another machine.
    """
    profile, source = await resolve_active_profile()
    return ActiveHardwareOut(source=source, profile=HardwareProfileOut(**profile.to_dict()))


@router.post(
    "/capacity",
    response_model=CapacityResponse,
    summary="Training and inference capacity on this hardware",
    dependencies=[Allow("authenticated")],
)
async def capacity(
    payload: CapacityRequest, session: DbSession, _user: CurrentUser
) -> CapacityResponse:
    profile = await _resolve_profile(payload.hardware_profile, payload.custom_hardware)
    shape, model_name, vram_profile = await _resolve_shape(session, payload)
    target_modules = PRESET_TARGET_MODULES[payload.target_modules_preset]

    optim = payload.optim
    if not profile.capabilities.paged_optimizers and optim.startswith("paged_"):
        optim = "adamw_torch"

    training = evaluate_training(
        profile=profile,
        shape=shape,
        quantization=payload.quantization,
        lora_r=payload.lora_r,
        target_modules=target_modules,
        batch_size=payload.per_device_batch_size,
        seq_len=payload.max_seq_length,
        gradient_checkpointing=payload.gradient_checkpointing,
        optim=optim,
        vram_profile=vram_profile,
        full_finetune=payload.full_finetune,
    )
    inference = evaluate_inference(
        profile=profile,
        shape=shape,
        quantization=payload.inference_quantization,
        context_tokens=payload.inference_context_tokens,
        concurrent_sequences=payload.concurrent_sequences,
    )
    recommended = find_feasible_training_config(
        profile=profile, shape=shape, target_modules=target_modules, vram_profile=vram_profile
    )
    matrix = summarize_quantization_options(
        profile=profile,
        shape=shape,
        lora_r=payload.lora_r,
        target_modules=target_modules,
        seq_len=payload.max_seq_length,
        batch_size=payload.per_device_batch_size,
        vram_profile=vram_profile,
    )

    training_out = TrainingFeasibilityOut(**training.to_dict())
    training_out.recommended_config = recommended
    return CapacityResponse(
        hardware=HardwareProfileOut(**profile.to_dict()),
        model_name=model_name,
        training=training_out,
        inference=InferenceFeasibilityOut(**inference.to_dict()),
        quantization_matrix=matrix,
        recommended_config=recommended,
    )


@router.post(
    "/compatibility",
    response_model=CompatibilityMatrix,
    summary="Compatibility of every catalog model with this hardware",
    dependencies=[Allow("authenticated")],
)
async def compatibility(
    payload: CapacityRequest,
    session: DbSession,
    _user: CurrentUser,
    modality: str | None = Query(default=None),
) -> CompatibilityMatrix:
    profile = await _resolve_profile(payload.hardware_profile, payload.custom_hardware)
    target_modules = PRESET_TARGET_MODULES[payload.target_modules_preset]

    stmt = select(BaseModelCatalog).where(BaseModelCatalog.is_enabled.is_(True))
    if modality:
        stmt = stmt.where(BaseModelCatalog.modality == modality)
    models = list((await session.execute(stmt.order_by(BaseModelCatalog.param_count))).scalars())
    # "Verified on this GPU" is not read from the stored flag; the same definition
    # (`verified_on_active_gpu`) and the same measurement as the base model list.
    # Even if the chosen profile is another card, the claim belongs to THIS machine.
    active_gpu = await active_accelerator_name()

    rows: list[ModelCompatibilityRow] = []
    for model in models:
        shape = ModelShape(
            param_count=int(model.param_count),
            hidden_size=int(model.hidden_size or 2048),
            num_layers=int(model.num_layers or 24),
            vocab_size=int(model.vocab_size or 32000),
            num_attention_heads=int(model.num_attention_heads or 32),
            num_key_value_heads=(
                int(model.num_key_value_heads) if model.num_key_value_heads else None
            ),
            context_length=int(model.context_length or 0),
        )
        vram_profile = dict(model.vram_profile_json or {})
        recommended = find_feasible_training_config(
            profile=profile,
            shape=shape,
            target_modules=target_modules,
            vram_profile=vram_profile,
        )
        quantization = recommended["quantization"] if recommended else payload.quantization
        optim = "paged_adamw_8bit" if profile.capabilities.paged_optimizers else "adamw_torch"
        training = evaluate_training(
            profile=profile,
            shape=shape,
            quantization=quantization,
            lora_r=recommended["lora_r"] if recommended else payload.lora_r,
            target_modules=target_modules,
            batch_size=(
                recommended["per_device_batch_size"]
                if recommended
                else payload.per_device_batch_size
            ),
            seq_len=(recommended["max_seq_length"] if recommended else payload.max_seq_length),
            gradient_checkpointing=True,
            optim=optim,
            vram_profile=vram_profile,
        )
        inference = evaluate_inference(
            profile=profile,
            shape=shape,
            quantization=payload.inference_quantization,
            context_tokens=payload.inference_context_tokens,
            concurrent_sequences=payload.concurrent_sequences,
        )
        rows.append(
            ModelCompatibilityRow(
                base_model_id=model.id,
                key=model.key,
                display_name=model.display_name,
                param_count=int(model.param_count),
                family=model.family,
                modality=model.modality,
                license=model.license,
                requires_hf_token=model.requires_hf_token,
                is_verified_on_this_gpu=verified_on_active_gpu(
                    model.verified_gpu_model, active_gpu
                ),
                trainable=bool(recommended),
                training_zone=training.zone,
                training_estimate_mb=round(training.estimate_mb),
                best_training_quantization=quantization if recommended else None,
                recommended_config=recommended,
                inferable=inference.feasible,
                inference_zone=inference.zone,
                inference_estimate_mb=round(inference.total_mb),
                max_context_tokens=inference.max_context_tokens,
                estimated_tokens_per_sec=inference.estimated_tokens_per_sec,
                blockers=[b.to_dict() for b in training.blockers],
            )
        )

    return CompatibilityMatrix(
        hardware=HardwareProfileOut(**profile.to_dict()),
        rows=rows,
        trainable_count=sum(1 for r in rows if r.trainable),
        inferable_count=sum(1 for r in rows if r.inferable),
    )


@router.get(
    "/cloud-options",
    response_model=list[dict[str, Any]],
    summary="Reference cloud prices used in the make-or-buy calculation",
    dependencies=[Allow("authenticated")],
)
async def cloud_options(_user: CurrentUser) -> list[dict[str, Any]]:
    """Prices are returned with their date; they are a reference, not a quote."""
    return [
        {
            "key": o.key,
            "name": o.name,
            "kind": o.kind,
            "price": o.price,
            "note": o.note,
            "as_of": o.as_of,
        }
        for o in make_or_buy_service.CLOUD_OPTIONS
    ]


@router.post(
    "/make-or-buy",
    response_model=MakeOrBuyResponse,
    summary="Does this hardware pay for itself",
    dependencies=[Allow("authenticated")],
)
async def make_or_buy(
    payload: MakeOrBuyRequest, session: DbSession, user: CurrentUser
) -> MakeOrBuyResponse:
    """Not the price of a single run but the decision on RECURRING volume.

    The electricity of one run is measured in cents and decides nothing. What
    decides is the upfront hardware cost divided by the monthly volume: on your
    own machine most of the cost is SUNK, in the cloud it is marginal.

    Throughput is NOT TAKEN from the user - it is measured from the platform's
    own runs. If there are no runs, no calculation is made.
    """
    if payload.project_id is not None:
        # The measured speed comes from the project's runs: project access is required.
        await get_project_for_user(session, payload.project_id, user)
    throughput = await make_or_buy_service.measured_throughput(
        session,
        project_id=payload.project_id,
        base_model_id=payload.base_model_id,
        gpu_model=await active_accelerator_name(),
    )
    tokens_per_second = payload.tokens_per_second_override or throughput.get("tokens_per_second")
    if not tokens_per_second:
        raise ValidationError(
            "There is no measured training speed on this platform yet. Run a training "
            "first; the calculation is not done without a real measurement.",
            code="throughput_not_measured",
        )

    power_watts = payload.power_watts
    profile = await _resolve_profile(payload.hardware_profile, None)
    if power_watts is None:
        power_watts = float(profile.tdp_watts) if profile.tdp_watts else None
    if power_watts is None:
        raise ValidationError(
            f"There is no manufacturer-reported power value for '{profile.name}'; enter "
            "the power draw (W) by hand.",
            code="power_not_known",
            detail={"profile": profile.key, "profile_name": profile.name},
        )

    result = make_or_buy_service.analyze(
        tokens_per_second=float(tokens_per_second),
        tokens_per_month=payload.tokens_per_month,
        hardware_price=payload.hardware_price,
        amortization_months=payload.amortization_months,
        electricity_price_per_kwh=payload.electricity_price_per_kwh,
        power_watts=float(power_watts),
        currency=payload.currency,
        cloud_relative_speed=payload.cloud_relative_speed,
    )
    result["throughput_source"] = {
        **throughput,
        "overridden": payload.tokens_per_second_override is not None,
        # Code + value: the UI builds the text in its own language (it used to be an
        # ASCII Turkish string).
        "power_source": "user" if payload.power_watts is not None else "profile_tdp",
        "power_watts": float(power_watts),
        # If power was entered by hand, the profile name is not used (a machine entered
        # by hand has no profile; the active profile's name would mislead).
        "power_profile": profile.name if payload.power_watts is None else None,
    }
    return MakeOrBuyResponse(**result)
