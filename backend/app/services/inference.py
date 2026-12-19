"""Development inference sessions (ADR-0014, "Inference for development").

A session opens a model on a TEMPORARY OpenAI-compatible server:

- NVIDIA (`local-docker`): vLLM, with the flags from the DGX Spark guide.
- Apple Silicon (`local-process`): transformers, on MPS
  (training/inference/hf_server.py). One request at a time, in order.

A session does NOT LOCK the GPU lane; it permanently holds a share of memory
(`memory_fraction`). The CUDA cap of later jobs drops by that share
(`job_memory_cap`): the "inference + one job" layout. It is not a service for
organizations: access stays within the team, via the Akort API and an API token.
"""

from __future__ import annotations

import json
import re
import shlex
import uuid
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.base import utcnow
from app.models.enums import ArtifactType, ExportStatus, ExportTarget
from app.models.inference import InferenceSession
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Artifact, Checkpoint, ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.schemas.inference import (
    REASONING_PARSERS,
    DeviceOption,
    InferenceOptions,
    PresetOut,
    SessionConfig,
    SessionCreate,
)
from app.services import inference_engines

if TYPE_CHECKING:
    from app.services.inference_capacity import VllmEstimate

QUEUED = "queued"


def start_job_id(session_id: uuid.UUID | str) -> str:
    """Queue id of the start job: fixed, so the session's queue position can be read."""
    return f"inference-start:{session_id}"


STARTING = "starting"
READY = "ready"
STOPPING = "stopping"
STOPPED = "stopped"
FAILED = "failed"
# Sessions that hold (or are about to hold) memory.
RESIDENT = frozenset({STARTING, READY, STOPPING})
ACTIVE = frozenset({QUEUED, STARTING, READY, STOPPING})
TERMINAL = frozenset({STOPPED, FAILED})

# Port the engine listens on inside the container/process (local-docker).
CONTAINER_PORT = 8000
# Job (container/process) names follow the same rule as supervision and the provider.
CONTAINER_PREFIX = "akort-run-"

# Text-generating (causal LM) tasks and models catalogued for inference only
# (e.g. NVFP4 quantized: cannot be trained on this stack, served with vLLM).
CAUSAL_TASKS = frozenset({"llm-sft", "llm-preference", "llm-pretrain"})
INFERENCE_ONLY_TASK = "inference"
# Chat with documents: embedding and reranking models are served by the `pooling`
# engine (training/rag_index/serve_pooling.py; same library as the index).
POOLING_MODES = {"embedding": "embed", "reranking": "rerank"}
POOLING_ENGINE = "pooling"


def pooling_mode(tasks: set[str] | frozenset[str]) -> str | None:
    """Mode of a model that embeds/reranks instead of generating text; otherwise None."""
    if tasks & CAUSAL_TASKS:
        return None
    for task, mode in POOLING_MODES.items():
        if task in tasks:
            return mode
    return None


# Share kept for the operating system and the control plane on unified memory.
UNIFIED_JOB_MARGIN = 0.05


def engine_for(provider_kind: str) -> str | None:
    """Which engine opens a session on this provider; None if none can."""
    if provider_kind == "local-docker":
        return "vllm"
    if provider_kind == "local-process":
        return "transformers"
    return None


def unsupported_reason(provider_kind: str) -> str | None:
    if engine_for(provider_kind) is not None:
        return None
    return (
        "Inference sessions cannot be opened on the demo (mock) provider: no real model "
        "is loaded. NVIDIA needs local-docker (vLLM); a Mac needs local-process."
    )


# --- Presets ------------------------------------------------------------------------

DEFAULT_PRESET = "default"
SPARK_QWEN_PRESET = "spark-qwen36-nvfp4"


def presets(*, unified_memory: bool) -> list[PresetOut]:
    # "Inference + one job": the default share leaves room for one job next to it
    # (on unified memory 0.4, as in the vLLM recipe; half on a discrete GPU). A user
    # who wants the whole GPU raises the share themselves.
    default_fraction = 0.4 if unified_memory else 0.5
    items = [
        PresetOut(
            key=DEFAULT_PRESET,
            engine="vllm",
            config=SessionConfig(
                max_model_len=4096,
                gpu_memory_utilization=default_fraction,
                max_num_seqs=8,
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
            ),
        ),
        # DGX Spark deployment guide, Phase 8: with deliberate deviations from the
        # official recipe (127.0.0.1 and image pinning are the platform's job; only
        # engine flags here).
        PresetOut(
            key=SPARK_QWEN_PRESET,
            engine="vllm",
            base_model_hf_id="nvidia/Qwen3.6-35B-A3B-NVFP4",
            source="DGX Spark deployment guide, Phase 8",
            config=SessionConfig(
                max_model_len=32768,
                gpu_memory_utilization=0.4,
                max_num_seqs=4,
                max_num_batched_tokens=8192,
                kv_cache_dtype="fp8",
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
                async_scheduling=True,
                language_model_only=True,
                trust_remote_code=True,
                attention_backend="flashinfer",
                moe_backend="marlin",
                speculative_mtp_tokens=3,
                load_format="fastsafetensors",
                reasoning_parser="qwen3",
                tool_call_parser="qwen3_xml",
                enable_auto_tool_choice=True,
            ),
        ),
    ]
    return items


def resolve_config(
    preset: str | None, config: SessionConfig | None, *, unified_memory: bool
) -> SessionConfig:
    """Requested setting; otherwise from the preset. Unknown preset is 422."""
    if config is not None:
        return config
    key = preset or DEFAULT_PRESET
    for item in presets(unified_memory=unified_memory):
        if item.key == key:
            return item.config
    raise ValidationError(
        f"Unknown preset: {key}.",
        code="inference_unknown_preset",
        detail={"known": [p.key for p in presets(unified_memory=unified_memory)]},
    )


# --- vLLM flags ----------------------------------------------------------------------

# Flags the container accepts (training/inference/serve.py checks the same
# list). A flag missing here never reaches the engine.
VLLM_FLAGS = frozenset(
    {
        "--max-model-len",
        "--gpu-memory-utilization",
        "--max-num-seqs",
        "--max-num-batched-tokens",
        "--dtype",
        "--kv-cache-dtype",
        "--enable-prefix-caching",
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        "--async-scheduling",
        "--enforce-eager",
        "--language-model-only",
        "--trust-remote-code",
        "--attention-backend",
        "--moe-backend",
        "--speculative-config",
        "--load-format",
        "--reasoning-parser",
        "--tool-call-parser",
        "--enable-auto-tool-choice",
        # Added by the container on unified memory (training/inference/serve.py,
        # `unified_kv_args`); not generated from the typed settings.
        "--kv-cache-memory-bytes",
    }
)


def vllm_args(config: SessionConfig) -> list[str]:
    """Turns typed settings into a vLLM argument list (no shell, no concatenation)."""
    args = [
        "--max-model-len",
        str(config.max_model_len),
        "--gpu-memory-utilization",
        f"{config.gpu_memory_utilization:g}",
        "--max-num-seqs",
        str(config.max_num_seqs),
        "--dtype",
        config.dtype,
        "--kv-cache-dtype",
        config.kv_cache_dtype,
        "--load-format",
        config.load_format,
    ]
    if config.max_num_batched_tokens is not None:
        args += ["--max-num-batched-tokens", str(config.max_num_batched_tokens)]
    args.append(
        "--enable-prefix-caching" if config.enable_prefix_caching else "--no-enable-prefix-caching"
    )
    flags = (
        (config.enable_chunked_prefill, "--enable-chunked-prefill"),
        (config.async_scheduling, "--async-scheduling"),
        (config.enforce_eager, "--enforce-eager"),
        (config.language_model_only, "--language-model-only"),
        (config.trust_remote_code, "--trust-remote-code"),
        (config.enable_auto_tool_choice, "--enable-auto-tool-choice"),
    )
    args += [flag for enabled, flag in flags if enabled]
    if config.attention_backend:
        args += ["--attention-backend", config.attention_backend]
    if config.moe_backend:
        args += ["--moe-backend", config.moe_backend]
    if config.speculative_mtp_tokens:
        args += [
            "--speculative-config",
            json.dumps(
                {
                    "method": "mtp",
                    "num_speculative_tokens": config.speculative_mtp_tokens,
                    "moe_backend": "triton",
                },
                separators=(",", ":"),
            ),
        ]
    if config.reasoning_parser:
        args += ["--reasoning-parser", config.reasoning_parser]
    if config.tool_call_parser:
        args += ["--tool-call-parser", config.tool_call_parser]
    unknown = [arg for arg in args if arg.startswith("--") and arg not in VLLM_FLAGS]
    if unknown:  # pragma: no cover - if the schema and the list diverge
        raise RuntimeError(f"Generated a vLLM flag that is not in the list: {unknown}")
    return args


# --- TensorRT-LLM flags -----------------------------------------------------------------

# `trtllm-serve` flags and LLM API settings the container accepts
# (training/inference/serve.py checks the same list).
TRTLLM_FLAGS = frozenset(
    {
        "--max_seq_len",
        "--max_batch_size",
        "--max_num_tokens",
        "--trust_remote_code",
        "--reasoning_parser",
        "--enable_chunked_prefill",
    }
)
TRTLLM_OPTION_KEYS = frozenset({"kv_cache_config", "dtype"})
# Platform parser names -> TensorRT-LLM names.
TRTLLM_REASONING_PARSERS = {"qwen3": "qwen3", "deepseek_r1": "deepseek-r1"}


def trtllm_args(config: SessionConfig) -> list[str]:
    """Turns typed settings into `trtllm-serve` flags.

    If `max_num_batched_tokens` is not given, at most `max_model_len` tokens are
    processed per step (the benchmark setting). vLLM-specific settings never get
    here: they are rejected when the session opens
    (services/inference_engines.unsupported_settings).
    """
    args = [
        "--max_seq_len",
        str(config.max_model_len),
        "--max_batch_size",
        str(config.max_num_seqs),
        "--max_num_tokens",
        str(config.max_num_batched_tokens or config.max_model_len),
    ]
    if config.enable_chunked_prefill:
        args.append("--enable_chunked_prefill")
    if config.trust_remote_code:
        args.append("--trust_remote_code")
    if config.reasoning_parser:
        args += ["--reasoning_parser", TRTLLM_REASONING_PARSERS[config.reasoning_parser]]
    unknown = [arg for arg in args if arg.startswith("--") and arg not in TRTLLM_FLAGS]
    if unknown:  # pragma: no cover - if the list and the generator diverge
        raise RuntimeError(f"Generated a TensorRT-LLM flag that is not in the list: {unknown}")
    return args


def trtllm_options(config: SessionConfig, *, kv_cache_max_tokens: int | None) -> dict[str, Any]:
    """LLM API settings (the `--extra_llm_api_options` YAML).

    The KV cache fits in the session's share: the token cap is what is left of
    the share after weights and workspace (`inference_engines.kv_cache_tokens`).
    If no estimate can be made, the share's fraction of free memory is used.
    """
    kv: dict[str, Any] = {"enable_block_reuse": config.enable_prefix_caching}
    if kv_cache_max_tokens:
        kv["max_tokens"] = int(kv_cache_max_tokens)
        kv["free_gpu_memory_fraction"] = 0.9
    else:
        kv["free_gpu_memory_fraction"] = config.gpu_memory_utilization
    if config.kv_cache_dtype == "fp8":
        kv["dtype"] = "fp8"
    options: dict[str, Any] = {"kv_cache_config": kv}
    if config.dtype != "auto":
        options["dtype"] = config.dtype
    return options


# --- Memory share ----------------------------------------------------------------------


async def resident_fraction(
    session: AsyncSession,
    *,
    exclude: uuid.UUID | None = None,
    statuses: frozenset[str] = RESIDENT,
    device_index: int | None = None,
) -> float:
    """Total memory share held by sessions.

    Default: those holding memory RIGHT NOW (job caps follow this). For admitting
    a new session `ACTIVE` is passed: a queued session will soon hold memory too.
    `device_index`: only sessions on that card (the share is relative to that
    card's memory); an old session without card info counts on card 0.
    """
    stmt = select(func.coalesce(func.sum(InferenceSession.memory_fraction), 0.0)).where(
        InferenceSession.status.in_(statuses)
    )
    if exclude is not None:
        stmt = stmt.where(InferenceSession.id != exclude)
    if device_index is not None:
        stmt = stmt.where(func.coalesce(InferenceSession.device_index, 0) == device_index)
    return float((await session.execute(stmt)).scalar_one() or 0.0)


# Upper bound on the sum of session shares on unified memory when the memory ledger is on.
UNIFIED_ADMISSION_SESSION_CAP = 0.8


def session_fraction_cap(*, unified_memory: bool) -> float:
    """Upper bound on the total share of sessions.

    On unified memory the vLLM recipe's cap (0.5; `VLLM_GPU_MEMORY_UTILIZATION`)
    is a TOTAL across all sessions: the host (Docker, operating system, control
    plane) draws from the same 128 GB. On a discrete GPU, 0.9 of GPU memory.

    With multiple slots (memory ledger on) the real limit is the ledger: a session
    must fit in the job budget together with the reservations of running jobs
    (`admission`). The share total is then only an outer guard; sessions are not
    limited to half of the pool.
    """
    if unified_memory:
        from app.services import admission

        if admission.enabled():
            return UNIFIED_ADMISSION_SESSION_CAP
        return min(0.5, settings.vllm_gpu_memory_utilization)
    return 0.9


def job_memory_cap(configured: float, reserved: float, *, unified_memory: bool) -> float | None:
    """CUDA memory cap of a job while session(s) are open.

    `configured`: the cap from settings (0 = off). With no session the setting is
    returned as is (None if off). If the remaining share is below
    `INFERENCE_MIN_JOB_FRACTION`, `ConflictError`: the job does not start and the
    reason is given.
    """
    if reserved <= 0:
        return configured if configured > 0 else None
    margin = UNIFIED_JOB_MARGIN if unified_memory else 0.02
    available = round(1.0 - reserved - margin, 4)
    if available < settings.inference_min_job_fraction:
        raise ConflictError(
            f"Open inference sessions hold {round(reserved * 100)}% of memory; there is no room "
            f"left for this job ({max(0, round(available * 100))}% remaining). Stop a session or "
            "lower its memory share.",
            code="inference_memory_reserved",
            detail={"reserved": reserved, "available": max(0.0, available)},
        )
    return min(configured, available) if configured > 0 else available


# --- Source ----------------------------------------------------------------------------


# Turkish letters to their ASCII equivalent: "eğitim" must not become "e-itim" (the
# served model name goes into the `model` field of OpenAI-compatible clients).
_ASCII_FOLD = str.maketrans("çğıöşüâîûÇĞİÖŞÜÂÎÛ", "cgiosuaiuCGIOSUAIU")


def _safe_name(text: str) -> str:
    folded = text.translate(_ASCII_FOLD)
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", folded).strip("-").lower()
    return cleaned[:120] or "model"


# Export targets that produce a merged model: both write a full HF directory
# (`merged-model` artifact); `vllm-ready` also validates it with vLLM.
MERGED_TARGETS = (str(ExportTarget.MERGED_SAFETENSORS), str(ExportTarget.VLLM_READY))
MANIFEST_NAME = "_manifest.json"


async def merged_export(
    session: AsyncSession, version_id: uuid.UUID
) -> tuple[ExportJob, Artifact] | None:
    """The version's latest completed merged export and its directory artifact.

    A merged model does not apply LoRA at runtime: in the benchmark (RTX 4060,
    vLLM 0.28, 8 concurrent requests) it was 17% faster than serving with an
    adapter (docs/benchmarks.tr.md).
    """
    rows = (
        await session.execute(
            select(ExportJob, Artifact)
            .join(Artifact, Artifact.export_job_id == ExportJob.id)
            .where(
                ExportJob.model_version_id == version_id,
                ExportJob.target.in_(MERGED_TARGETS),
                ExportJob.status == str(ExportStatus.COMPLETED),
                Artifact.type == str(ArtifactType.MERGED_MODEL),
                Artifact.s3_key.like(f"%/{MANIFEST_NAME}"),
            )
            .order_by(ExportJob.finished_at.desc().nulls_last(), ExportJob.created_at.desc())
        )
    ).first()
    if rows is None:
        return None
    job, artifact = rows
    return job, artifact


def merged_prefix(artifact: Artifact) -> str:
    """Prefix of a directory artifact: `<prefix>/_manifest.json` -> `<prefix>`."""
    return artifact.s3_key[: -len(MANIFEST_NAME)].rstrip("/")


async def _version_weights(
    session: AsyncSession,
    version: ModelVersion,
    *,
    weights: str | None,
    requested: str,
    pooling: bool,
) -> dict[str, Any]:
    """Resolves the requested weights choice: source fields of the merged export,
    or an empty dict (the checkpoint is served as is). A choice that cannot apply is 422."""
    if requested == "auto":
        if pooling or weights == "full":
            return {}
    elif pooling or weights == "full":
        raise ValidationError(
            "This version's weights are a full model (no adapter); a weights choice applies "
            "only to LoRA versions."
            if not pooling
            else "Embedding and reranking sessions have no weights choice.",
            code="inference_weights_not_applicable",
            detail={"weights": weights, "requested": requested},
        )
    if requested == "adapter":
        return {}
    found = await merged_export(session, version.id)
    if found is None:
        if requested == "merged":
            raise ValidationError(
                "This version has no completed merged export. First run a "
                "'merged-safetensors' or 'vllm-ready' export, or open the session "
                "with the adapter.",
                code="inference_no_merged_export",
            )
        return {}
    job, artifact = found
    return {
        "weights": "merged",
        "merged_export_id": str(job.id),
        "merged_target": job.target,
        "merged_prefix": merged_prefix(artifact),
        "merged_bucket": artifact.bucket,
    }


GGUF = "gguf"
# Same as LLAMACPP_FLAGS in training/inference/serve.py (tests/test_llamacpp_engine.py checks).
LLAMACPP_FLAGS = frozenset(
    {
        "--ctx-size",
        "--parallel",
        "--n-gpu-layers",
        "--jinja",
        "--cache-type-k",
        "--cache-type-v",
        "--reasoning-format",
        "--batch-size",
        "--ubatch-size",
    }
)


def gguf_source(base: BaseModelCatalog) -> dict[str, Any]:
    """Fields written to the source for the GGUF session's memory estimate (file + arch)."""
    return {
        "weights_format": GGUF,
        "weights_bytes": base.weights_bytes,
        "weights_quantization": base.weights_quantization,
        "num_layers": base.num_layers,
        "num_attention_heads": base.num_attention_heads,
        "num_key_value_heads": base.num_key_value_heads,
        "hidden_size": base.hidden_size,
        "vocab_size": base.vocab_size,
    }


def llamacpp_args(config: SessionConfig) -> list[str]:
    """`llama-server` flags.

    So that each sequence can carry `max_model_len` tokens as in vLLM, the total
    context is `max_model_len x max_num_seqs` (llama.cpp splits the context into
    slots). All layers run on the accelerator; the chat template is the GGUF's own
    Jinja template (otherwise llama.cpp's default).
    """
    return [
        "--ctx-size",
        str(config.max_model_len * config.max_num_seqs),
        "--parallel",
        str(config.max_num_seqs),
        "--n-gpu-layers",
        "999",
        "--jinja",
    ]


async def resolve_source(
    session: AsyncSession, payload: SessionCreate
) -> tuple[dict[str, Any], str]:
    """(source_json, served_model_name). 422 if the model cannot be served."""
    if payload.base_model_id is not None:
        base = await session.get(BaseModelCatalog, payload.base_model_id)
        if base is None or not base.is_enabled:
            raise NotFoundError("Base model not found.", code="base_model_not_found")
        tasks = set(base.task_types or [])
        mode = pooling_mode(tasks)
        if mode is None and not tasks & (CAUSAL_TASKS | {INFERENCE_ONLY_TASK}):
            raise ValidationError(
                f"'{base.display_name}' is not a text-generating model "
                f"({', '.join(sorted(tasks)) or '-'}); it cannot be served in a session.",
                code="inference_model_not_servable",
                detail={"model_tasks": sorted(tasks)},
            )
        ref = base.local_path or base.hf_id
        if not ref:
            raise ValidationError(
                "The base model has no repository or local path.",
                code="inference_model_not_servable",
            )
        return (
            {
                "kind": "base_model",
                "label": base.display_name,
                "base_model_ref": ref,
                "inference_only": INFERENCE_ONLY_TASK in tasks and not tasks & CAUSAL_TASKS,
                # The architecture decides which engine can load it
                # (inference_engines.assert_engine_loads).
                "family": base.family,
                "param_count": base.param_count,
                **({"pooling_mode": mode, "hf_id": base.hf_id} if mode else {}),
                **(gguf_source(base) if base.weights_format == GGUF else {}),
            },
            _safe_name(base.key),
        )

    version = await session.get(ModelVersion, payload.model_version_id)
    if version is None:
        raise NotFoundError("Model version not found.", code="model_version_not_found")
    model = await session.get(FineTunedModel, version.fine_tuned_model_id)
    if model is None or model.project_id != payload.project_id:
        raise ValidationError(
            "The model version is not in this project.",
            code="target_project_mismatch",
        )
    mode = POOLING_MODES.get(str(model.task_type))
    if model.task_type not in CAUSAL_TASKS and mode is None:
        raise ValidationError(
            f"'{model.name}' is a '{model.task_type}' model; sessions serve only text-generating "
            "(LLM) models.",
            code="inference_model_not_servable",
            detail={"model_task": model.task_type},
        )
    checkpoint = (
        await session.get(Checkpoint, version.source_checkpoint_id)
        if version.source_checkpoint_id
        else None
    )
    if checkpoint is None:
        raise ValidationError(
            "The model version has no source checkpoint; there are no weights to serve.",
            code="inference_no_weights",
        )
    base = await session.get(BaseModelCatalog, model.base_model_id) if model.base_model_id else None
    base_ref = (base.local_path or base.hf_id) if base is not None else None
    weights = checkpoint_weights(checkpoint.manifest_json)
    merged = await _version_weights(
        session, version, weights=weights, requested=payload.weights, pooling=mode is not None
    )
    lora_rank = None
    if weights == "lora" and not merged:
        job_config: dict[str, Any] = (
            await session.execute(
                select(TrainingJob.config_json)
                .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
                .where(TrainingRun.id == checkpoint.run_id)
            )
        ).scalar_one_or_none() or {}
        lora_rank = job_config.get("lora_r")
    return (
        {
            "kind": "model_version",
            "label": f"{model.name} v{version.version_no}",
            "base_model_ref": base_ref,
            "checkpoint_prefix": checkpoint.s3_prefix,
            "checkpoint_run_id": str(checkpoint.run_id),
            # For the report command: no LoRA flag for full weights; for LoRA the
            # rank is given to vLLM (serve.py reads it from the adapter in the container).
            **({"weights": weights} if weights else {}),
            **({"lora_rank": lora_rank} if isinstance(lora_rank, int) else {}),
            # If a merged export was chosen, the weights are its directory
            # (`weights: merged`); the checkpoint prefix stays as a trace of the source.
            **merged,
            "weights_requested": payload.weights,
            "param_count": base.param_count if base is not None else None,
            **({"pooling_mode": mode, "model_version_id": str(version.id)} if mode else {}),
        },
        _safe_name(f"{model.name}-v{version.version_no}"),
    )


async def unified_memory(session: AsyncSession) -> bool:
    from app.services import nodes

    node = await nodes.current_node(session)
    return bool(getattr(node, "unified_memory", False)) if node is not None else False


def _ledger_fractions(budget: Any | None) -> dict[str, float | None]:
    if budget is None or budget.total_mb <= 0:
        return {"jobs_reserved_fraction": None, "memory_budget_fraction": None}
    return {
        "jobs_reserved_fraction": round(budget.held_mb / budget.total_mb, 4),
        "memory_budget_fraction": round(budget.budget_mb / budget.total_mb, 4),
    }


@dataclass(slots=True)
class DeviceRoom:
    """Free room on one card for a session (services/gpu_devices)."""

    index: int
    name: str
    total_mb: int
    resident_fraction: float
    budget: Any | None
    free_mb: float


async def device_rooms(session: AsyncSession, node: Any | None) -> list[DeviceRoom]:
    """With several cards, each card's session share and (if the ledger is on) budget.

    Free room: share left up to the session cap x the card's memory; if the ledger
    is on, the reservations of running jobs are subtracted too. Empty list for a
    single card.
    """
    from app.services import admission, gpu_devices

    devices = gpu_devices.node_devices(node)
    if len(devices) <= 1:
        return []
    cap = session_fraction_cap(unified_memory=bool(getattr(node, "unified_memory", False)))
    fractions = await gpu_devices.session_fractions(session, statuses=ACTIVE)
    budgets = (
        {b.device_index: b for b in await admission.snapshots(session)}
        if admission.enabled()
        else {}
    )
    rooms: list[DeviceRoom] = []
    for device in devices:
        total = int(device.memory_total_mb or 0)
        resident = fractions.get(device.index, 0.0)
        free = max(0.0, cap - resident) * total
        budget = budgets.get(device.index)
        if budget is not None:
            free = min(free, float(max(0, budget.free_mb)))
        rooms.append(
            DeviceRoom(
                index=device.index,
                name=device.name,
                total_mb=total,
                resident_fraction=resident,
                budget=budget,
                free_mb=free,
            )
        )
    return rooms


def best_room(rooms: list[DeviceRoom]) -> DeviceRoom | None:
    """Card picked automatically: the one with the most free room; ties go to the lower index."""
    if not rooms:
        return None
    return min(rooms, key=lambda r: (-r.free_mb, r.index))


async def options(session: AsyncSession) -> InferenceOptions:
    from app.services import admission, nodes

    unified = await unified_memory(session)
    engine = engine_for(settings.compute_provider)
    rooms = await device_rooms(session, await nodes.current_node(session))
    best = best_room(rooms)
    ledger = _ledger_fractions(
        (best.budget if best else await admission.snapshot(session))
        if admission.enabled()
        else None
    )
    devices = [
        DeviceOption(
            index=room.index,
            name=room.name,
            memory_total_mb=room.total_mb or None,
            resident_fraction=round(room.resident_fraction, 4),
            **_ledger_fractions(room.budget),
        )
        for room in rooms
    ]
    return InferenceOptions(
        supported=engine is not None,
        engine=engine,
        reason=unsupported_reason(settings.compute_provider),
        unified_memory=unified,
        memory_fraction_cap=session_fraction_cap(unified_memory=unified),
        resident_fraction=(
            round(best.resident_fraction, 4)
            if best
            else await resident_fraction(session, statuses=ACTIVE)
        ),
        default_ttl_minutes=settings.inference_default_ttl_minutes,
        max_ttl_minutes=settings.inference_max_ttl_minutes,
        presets=presets(unified_memory=unified),
        engines=await inference_engines.available_engines(session),
        servable_tasks=sorted(CAUSAL_TASKS | {INFERENCE_ONLY_TASK} | set(POOLING_MODES)),
        min_job_fraction=settings.inference_min_job_fraction,
        devices=devices,
        **ledger,
    )


async def _source_base(session: AsyncSession, payload: SessionCreate) -> BaseModelCatalog | None:
    """Base model of the session: the chosen base or the base the version was trained on."""
    if payload.base_model_id is not None:
        return await session.get(BaseModelCatalog, payload.base_model_id)
    if payload.model_version_id is not None:
        version = await session.get(ModelVersion, payload.model_version_id)
        model = await session.get(FineTunedModel, version.fine_tuned_model_id) if version else None
        if model is not None and model.base_model_id is not None:
            return await session.get(BaseModelCatalog, model.base_model_id)
    return None


def _template_reasoning_parser(
    config: SessionConfig,
    payload: SessionCreate,
    base: BaseModelCatalog | None,
    engine: str,
    source: dict[str, Any],
) -> SessionConfig:
    """Default reasoning parser for a model whose chat template writes a thinking block.

    Without a parser, a Qwen3 fine-tune shows an empty `<think></think>` at the
    start of the chat answer (Spark, 2026-10-14). If the user set it explicitly
    (empty included) it is left alone; the hint comes from the catalog template.
    """
    from app.services.hf_import import REASONING_PARSER_KEY

    explicit = payload.config is not None and "reasoning_parser" in payload.config.model_fields_set
    if (
        engine not in inference_engines.GENERATION_ENGINES
        or config.reasoning_parser is not None
        or explicit
        or base is None
    ):
        return config
    hinted = (base.tokenizer_info_json or {}).get(REASONING_PARSER_KEY)
    if hinted not in REASONING_PARSERS:
        return config
    source["reasoning_parser_from"] = "chat_template"
    return config.model_copy(update={"reasoning_parser": hinted})


async def _require_hub_access(session: AsyncSession, base: BaseModelCatalog | None) -> None:
    """If the source (or the base of a LoRA version) is in a gated repo, check that
    the configured token can access it before the session is queued."""
    from app.services import hf_import
    from app.services.credentials import get_hf_token

    if base is None or not base.requires_hf_token or base.local_path or not base.hf_id:
        return
    denied = await hf_import.gated_access_error(base.hf_id, await get_hf_token())
    if denied is not None:
        raise denied


def fraction_explicit(payload: SessionCreate) -> bool:
    """Was the memory share given MANUALLY in the request (not from a preset or the default)."""
    config = payload.config
    return config is not None and "gpu_memory_utilization" in config.model_fields_set


async def _vllm_estimate(
    session: AsyncSession,
    base: BaseModelCatalog | None,
    *,
    source: dict[str, Any],
    config: SessionConfig,
    device_total_mb: int | None = None,
) -> VllmEstimate | None:
    """Memory estimate of a vLLM session; None if it cannot be estimated.

    The weight size of pre-quantized models (NVFP4, FP8: `weights_quantization`) is
    not parameters x dtype; if the card's total memory is unknown (no heartbeat) no
    fraction can be computed. With several cards the share is relative to the
    memory of the session's card (`device_total_mb`). An inference-only model with
    full weights (a vision-language model such as Gemma 4) is estimated like any
    other: live (RTX 4060 8 GB, 2026-12-20) Gemma 4 E2B's 10 GB of BF16 weights
    were admitted unchecked and vLLM ran out of memory while building the model.
    """
    from app.services import nodes
    from app.services.inference_capacity import estimate_vllm_session

    if source.get("inference_only") and (base is None or base.weights_quantization):
        return None
    node = await nodes.current_node(session)
    total_mb = device_total_mb or (
        (node.accelerator_memory_mb or node.vram_total_mb) if node is not None else None
    )
    return estimate_vllm_session(base, config.model_dump(), total_mb=total_mb)


async def _llamacpp_engine(session: AsyncSession, requested: str) -> str:
    """Engine of a GGUF session: llama.cpp; another requested engine or a missing one is 422."""
    if requested not in {inference_engines.AUTO, inference_engines.LLAMACPP}:
        raise ValidationError(
            f"A GGUF model is served only by llama.cpp; {requested} cannot open GGUF. "
            "Choose the 'Automatic' engine or llama.cpp.",
            code="inference_engine_needs_llamacpp",
            detail={"engine": requested, "available": [inference_engines.LLAMACPP]},
        )
    available = await inference_engines.available_engines(session)
    if inference_engines.LLAMACPP not in available:
        raise ValidationError(
            "The llama.cpp engine is not available in this installation: on NVIDIA build the "
            "image on the GPU node (make build-inference-llamacpp); on a Mac install it on the "
            "host (brew install llama.cpp) or set LLAMA_SERVER_BIN in .env, then restart the "
            "host worker.",
            code="inference_engine_unavailable",
            detail={"engine": inference_engines.LLAMACPP, "available": available},
        )
    return inference_engines.LLAMACPP


async def _llamacpp_fraction(
    session: AsyncSession,
    *,
    source: dict[str, Any],
    config: SessionConfig,
    device_total_mb: int | None,
    cap: float,
    label: str,
) -> float:
    """Share of a GGUF session: estimated need / card memory (rounded to the step).

    If no estimate can be made (file size or card memory unknown), the preset's
    share stays. If it does not fit under the cap the session is not queued; the
    message says what to shrink.
    """
    from app.services import nodes
    from app.services.inference_capacity import estimate_llamacpp_session

    node = await nodes.current_node(session)
    total_mb = device_total_mb or (
        (node.accelerator_memory_mb or node.vram_total_mb) if node is not None else None
    )
    if not total_mb:
        return config.gpu_memory_utilization
    estimate = estimate_llamacpp_session(source, config.model_dump(), total_mb=total_mb)
    if estimate is None:
        return config.gpu_memory_utilization
    required = estimate.fraction
    if required > cap + 1e-9:
        raise ValidationError(
            f"'{label}' cannot be served in a session on this GPU: an estimated "
            f"{estimate.needed_mb} MB is needed (GGUF {estimate.weights_mb} MB, KV cache "
            f"{estimate.kv_cache_mb} MB, workspace {estimate.runtime_mb} MB); sessions can be "
            f"given at most {int(cap * estimate.total_mb)} MB ({round(cap * 100)}%). Lower "
            "max_model_len or the number of concurrent sequences, or choose a smaller quantized "
            "GGUF.",
            code="inference_model_too_large",
            detail={
                "model": label,
                "needed_mb": estimate.needed_mb,
                "weights_mb": estimate.weights_mb,
                "cap_mb": int(cap * estimate.total_mb),
                "cap_percent": round(cap * 100),
                "total_mb": estimate.total_mb,
            },
        )
    return max(required, 0.05)


async def _place_session(
    session: AsyncSession, requested: int | None, engine: str
) -> tuple[DeviceRoom | None, int | None]:
    """The session's card: (free room of the card with several cards, container's card).

    422 if the requested card does not exist. An automatic session goes to the card
    with the most free room; on a single-card machine that is the card. Only engines
    that take a GPU (vLLM, TensorRT-LLM, embedding in a container) are placed; the
    others get (None, None).
    """
    from app.services import gpu_devices, nodes

    node = await nodes.current_node(session)
    gpu_devices.validate_request(node, requested)
    gpu_engine = engine in inference_engines.GENERATION_ENGINES or (
        engine in {POOLING_ENGINE, inference_engines.LLAMACPP}
        and settings.compute_provider == "local-docker"
    )
    if not gpu_engine:
        if requested is not None and gpu_devices.is_multi_gpu(node):
            raise ValidationError(
                f"This session opens with the {engine} engine and no GPU card can be chosen.",
                code="gpu_device_not_applicable",
                detail={"engine": engine, "requested": requested},
            )
        return None, None
    rooms = await device_rooms(session, node)
    if rooms:
        room = (
            next((r for r in rooms if r.index == requested), None)
            if requested is not None
            else best_room(rooms)
        )
        return room, room.index if room is not None else None
    devices = gpu_devices.node_devices(node)
    return None, devices[0].index if devices else None


async def create_session(
    session: AsyncSession, payload: SessionCreate, *, user_id: uuid.UUID
) -> InferenceSession:
    engine = engine_for(settings.compute_provider)
    if engine is None:
        raise ValidationError(
            unsupported_reason(settings.compute_provider) or "",
            code="inference_not_supported",
        )
    unified = await unified_memory(session)
    config = resolve_config(payload.preset, payload.config, unified_memory=unified)
    if payload.config is not None and not fraction_explicit(payload):
        # Settings given but no share: the share comes from the preset (0.5 on a
        # discrete GPU), not from the schema default. If the slider is untouched the
        # form does not send the share; the server may raise it to the model's need.
        preset_config = resolve_config(payload.preset, None, unified_memory=unified)
        config = config.model_copy(
            update={"gpu_memory_utilization": preset_config.gpu_memory_utilization}
        )
    source, served_name = await resolve_source(session, payload)
    gguf = source.get("weights_format") == GGUF
    if gguf:
        # Local GGUF model (GitHub #4): only llama.cpp opens it.
        engine = await _llamacpp_engine(session, payload.engine)
        source["engine_decision"] = inference_engines.EngineDecision(
            engine, payload.engine, inference_engines.REASON_GGUF
        ).to_dict()
    elif payload.engine == inference_engines.LLAMACPP:
        raise ValidationError(
            "llama.cpp serves only the GGUF models in the catalog; this model opens "
            f"with {engine}. Leave the engine on 'Automatic'.",
            code="inference_engine_needs_gguf",
            detail={"engine": payload.engine, "available": [engine]},
        )
    if source.get("pooling_mode"):
        # Embedding/reranking: not vLLM, the same library as the index.
        engine = POOLING_ENGINE
    if engine == inference_engines.VLLM:
        # Text-generating session on NVIDIA: vLLM or (if its image exists) TensorRT-LLM.
        decision = await inference_engines.choose(
            session,
            requested=payload.engine,
            source=source,
            config=config,
            base_model_id=payload.base_model_id,
            model_version_id=payload.model_version_id,
        )
        engine = decision.engine
        inference_engines.assert_engine_loads(engine, source)
        source["engine_decision"] = decision.to_dict()
    elif not gguf and payload.engine != inference_engines.AUTO:
        raise ValidationError(
            f"This session opens with the {engine} engine; an engine choice applies only to "
            "text-generating models on an NVIDIA installation.",
            code="inference_engine_unavailable",
            detail={"engine": payload.engine, "available": [engine]},
        )
    base = await _source_base(session, payload)
    config = _template_reasoning_parser(config, payload, base, engine, source)
    if source.get("weights") != "merged":
        # The merged model is downloaded from the platform's storage; the base
        # model's Hub repo (even if gated) is not needed.
        await _require_hub_access(session, base)
    if source.get("inference_only") and engine not in {
        *inference_engines.GENERATION_ENGINES,
        inference_engines.LLAMACPP,
    }:
        raise ValidationError(
            f"'{source['label']}' is served only by vLLM (NVIDIA, local-docker). This "
            f"installation's engine: {engine}.",
            code="inference_engine_mismatch",
        )

    fraction = (
        config.gpu_memory_utilization if engine in inference_engines.GENERATION_ENGINES else 0.0
    )
    config_requested = fraction
    # Session's card on a machine with several GPUs (services/gpu_devices): the share
    # is computed against that card's memory and checked on that card.
    room, placed_device = await _place_session(session, payload.device_index, engine)
    # Share check: with several cards, only the sessions on the session's card.
    device_index = room.index if room is not None else None
    if engine == "transformers" or (
        engine in {POOLING_ENGINE, inference_engines.LLAMACPP}
        and settings.compute_provider == "local-process"
    ):
        # Engine that reserves no share: admitted against measured free memory (Mac).
        from app.services.inference_capacity import assert_host_capacity

        await assert_host_capacity(session, source=source, config=config.model_dump())
    if engine == inference_engines.LLAMACPP and settings.compute_provider == "local-docker":
        # llama.cpp reserves what it needs: share from the GGUF + KV estimate (checked below).
        fraction = await _llamacpp_fraction(
            session,
            source=source,
            config=config,
            device_total_mb=room.total_mb if room is not None else None,
            cap=session_fraction_cap(unified_memory=unified),
            label=str(source.get("label") or served_name),
        )
        config = config.model_copy(update={"gpu_memory_utilization": fraction})
        config_requested = fraction
    if fraction > 0:
        cap = session_fraction_cap(unified_memory=unified)
        estimate = await _vllm_estimate(
            session,
            base,
            source=source,
            config=config,
            device_total_mb=room.total_mb if room is not None else None,
        )
        if estimate is not None:
            from app.services.inference_capacity import assert_vllm_fraction

            fraction = assert_vllm_fraction(
                estimate,
                requested=fraction,
                explicit=fraction_explicit(payload),
                cap=cap,
                label=str(source.get("label") or served_name),
            )
            config = config.model_copy(update={"gpu_memory_utilization": fraction})
            if unified:
                # Unified memory: KV only as needed, the session holds only what it needs.
                kv_mb, reserved = inference_engines.unified_memory_plan(
                    estimate, fraction, config, explicit=fraction_explicit(payload)
                )
                if reserved < fraction:
                    fraction = reserved
                    config = config.model_copy(update={"gpu_memory_utilization": fraction})
                if kv_mb is not None and engine == inference_engines.VLLM:
                    from app.services.inference_capacity import MIB

                    # vLLM takes KV as bytes, not as a measured fraction.
                    source["engine_decision"]["kv_cache_bytes"] = int(kv_mb * MIB)
                elif kv_mb is not None and estimate.kv_cache_mb > 0:
                    per_token = estimate.kv_cache_mb / max(1, estimate.context_tokens)
                    source["engine_decision"]["kv_cache_max_tokens"] = int(kv_mb / per_token)
            elif engine == inference_engines.TRTLLM:
                # In TensorRT-LLM the share is not a fraction: the KV cache is the
                # tokens that fit in what is left of the share after weights and workspace.
                tokens = inference_engines.kv_cache_tokens(estimate, fraction)
                if tokens is not None:
                    source["engine_decision"]["kv_cache_max_tokens"] = tokens
        reserved = await resident_fraction(session, statuses=ACTIVE, device_index=device_index)
        if reserved + fraction > cap + 1e-9:
            # If the share was raised for the model, the user must know: the share
            # they asked for fit, the model's need does not.
            raised = fraction > config_requested + 1e-9
            raise ConflictError(
                "The total memory share of sessions"
                + (f" on GPU {room.index}" if room else "")
                + f" cannot exceed {round(cap * 100)}%: open sessions "
                f"{round(reserved * 100)}%, requested {round(fraction * 100)}%"
                + (" (the model needs this share)." if raised else "."),
                code="inference_memory_cap",
                detail={
                    "cap": cap,
                    "reserved": reserved,
                    "requested": fraction,
                    "raised_for_model": raised,
                    "device_index": device_index,
                },
            )
        # With multiple slots: the session must fit together with running jobs' reservations.
        from app.services import admission

        await admission.assert_session_fits(
            session,
            fraction=fraction,
            label=str(source.get("label") or served_name),
            device_index=device_index,
        )

    ttl = payload.ttl_minutes or settings.inference_default_ttl_minutes
    if ttl > settings.inference_max_ttl_minutes:
        raise ValidationError(
            f"A session can live for at most {settings.inference_max_ttl_minutes} minutes.",
            code="inference_ttl_too_long",
            detail={"max": settings.inference_max_ttl_minutes},
        )
    record = InferenceSession(
        project_id=payload.project_id,
        name=payload.name.strip(),
        base_model_id=payload.base_model_id,
        model_version_id=payload.model_version_id,
        source_json=source,
        engine=engine,
        provider_kind=settings.compute_provider,
        config_json=config.model_dump(),
        served_model_name=served_name,
        status=QUEUED,
        ttl_minutes=ttl,
        memory_fraction=fraction,
        requested_device_index=payload.device_index,
        device_index=placed_device,
        created_by_id=user_id,
    )
    session.add(record)
    await session.flush()
    return record


async def assert_export_not_loading(session: AsyncSession, export_id: uuid.UUID) -> None:
    """Not deleted if a queued or loading session will download this export.

    A ready session has already loaded the weights into memory; deleting the
    export does not break it.
    """
    loading = (
        await session.execute(
            select(InferenceSession.name).where(
                InferenceSession.status.in_([QUEUED, STARTING]),
                InferenceSession.source_json["merged_export_id"].as_string() == str(export_id),
            )
        )
    ).scalars()
    names = list(loading)
    if names:
        raise ConflictError(
            f"An inference session is loading this export's weights ({names[0]}); "
            "the export can be deleted once the session is ready or stopped.",
            code="export_in_use",
            detail={"sessions": names},
        )


async def get_session(session: AsyncSession, session_id: uuid.UUID) -> InferenceSession:
    record = await session.get(InferenceSession, session_id)
    if record is None:
        raise NotFoundError("Inference session not found.", code="inference_session_not_found")
    return record


async def request_stop_for_project(session: AsyncSession, project_id: uuid.UUID) -> list[uuid.UUID]:
    """Requests a stop for the open sessions of an archived project.

    Otherwise a session would hold its memory share until its TTL; nobody wants
    to keep it open for an archived project. The caller enqueues
    `stop_inference_session` for each id AFTER the record is committed.
    """
    rows = (
        (
            await session.execute(
                select(InferenceSession).where(
                    InferenceSession.project_id == project_id,
                    InferenceSession.status.in_(ACTIVE),
                )
            )
        )
        .scalars()
        .all()
    )
    now = utcnow()
    for row in rows:
        row.stop_requested_at = row.stop_requested_at or now
    return [row.id for row in rows]


def expires_after_ready(record: InferenceSession) -> Any:
    return utcnow() + timedelta(minutes=record.ttl_minutes)


# --- Addresses -----------------------------------------------------------------------


def container_name(session_id: uuid.UUID | str) -> str:
    return f"{CONTAINER_PREFIX}{session_id}"


def api_base_url(record: InferenceSession) -> str:
    """Address at which the API reaches the engine (from the API in Docker)."""
    if record.provider_kind == "local-process":
        return f"http://{settings.inference_host_alias}:{record.endpoint_port}"
    return f"http://{container_name(record.id)}:{CONTAINER_PORT}"


def job_base_url(record: InferenceSession) -> str:
    """Where jobs (worker, evaluation container) reach the engine.

    local-docker: workers and job containers are on the SAME network as the
    session (compose `egress` / `isolated`); the container name is the DNS name.
    local-process: all on the same host, the engine bound only to 127.0.0.1.
    """
    if record.provider_kind == "local-process":
        return f"http://127.0.0.1:{record.endpoint_port}"
    return f"http://{container_name(record.id)}:{CONTAINER_PORT}"


def require_ready(record: InferenceSession) -> None:
    if record.status != READY:
        raise ConflictError(
            f"The session is not ready (status: {record.status}).",
            code="inference_not_ready",
            detail={"status": record.status},
        )


def require_engine(record: InferenceSession, *, pooling: bool) -> None:
    """Chat and measurements need a text-generating session; embedding endpoints a pooling one."""
    is_pooling = record.engine == POOLING_ENGINE
    if is_pooling != pooling:
        raise ConflictError(
            "This session serves an embedding/reranking model; for chat, open a "
            "text-generating model."
            if is_pooling
            else "This session serves a text-generating model; for embedding/reranking, open a "
            "session with the matching model.",
            code="inference_wrong_engine",
            detail={"engine": record.engine},
        )


def snapshot(record: InferenceSession) -> dict[str, Any]:
    """Session id written to measurements (readable even after the session is deleted)."""
    return {
        "session_id": str(record.id),
        "name": record.name,
        "engine": record.engine,
        "provider_kind": record.provider_kind,
        "served_model_name": record.served_model_name,
        "source": record.source_json,
        "config": record.config_json,
        "memory_fraction": record.memory_fraction,
    }


# LoRA ranks vLLM accepts (same as training/inference/serve.py).
VLLM_LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)


def checkpoint_weights(manifest: dict[str, Any] | None) -> str | None:
    """Weight kind of a checkpoint: `lora` (adapter), `full` (full model) or None.

    The manifest written by the runner carries the file list; without a list (old
    or demo checkpoint) the kind is unknown.
    """
    files = {str(name).rsplit("/", 1)[-1] for name in (manifest or {}).get("files") or []}
    if "adapter_config.json" in files:
        return "lora"
    if "config.json" in files:
        return "full"
    return None


def vllm_lora_rank(rank: Any) -> int | None:
    """Nearest rank at or above the adapter's that vLLM accepts; None if unknown."""
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        return None
    return next((value for value in VLLM_LORA_RANKS if value >= rank), VLLM_LORA_RANKS[-1])


def serve_command(record: InferenceSession) -> str:
    """Engine command of the session (for the report): to open it on another machine.

    A SINGLE line that runs in a shell (`shlex.join`). For a transformers session the
    vLLM equivalent is written too: the report is the starting point for opening the
    model on NVIDIA with the same settings. For a model version the adapter directory
    is the local path of the downloaded checkpoint; its source is in a comment line.
    """
    source = record.source_json or {}
    model = str(source.get("base_model_ref") or "<model>")
    config = SessionConfig.model_validate(record.config_json or {})
    if record.engine == inference_engines.TRTLLM:
        return _trtllm_command(source, config)
    if record.engine == inference_engines.LLAMACPP:
        argv = [
            "llama-server",
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--alias",
            record.served_model_name,
            *llamacpp_args(config),
        ]
        return f"# GGUF: {model}\n{shlex.join(argv)}\n"
    argv = ["vllm", "serve", model, "--host", "127.0.0.1", "--port", "8000"]
    lines: list[str] = []
    if record.engine != "vllm":
        lines.append(
            "# This session was opened with the transformers engine (Mac, development); the "
            "line below is the vLLM equivalent of the same settings."
        )
    if source.get("weights") == "merged":
        # Merged export: full model directory, no LoRA.
        lines.append(
            f"# Merged export: {source.get('merged_prefix')} (download it to a local directory)"
        )
        argv[2] = "./merged"
        argv += ["--served-model-name", record.served_model_name]
    elif source.get("checkpoint_prefix") and source.get("weights") == "full":
        # Full-weight version: the model is the checkpoint directory itself, no LoRA.
        lines.append(
            f"# Checkpoint: {source['checkpoint_prefix']} (download it to a local directory)"
        )
        argv[2] = "./checkpoint"
        argv += ["--served-model-name", record.served_model_name]
    elif source.get("checkpoint_prefix"):
        lines.append(
            f"# Checkpoint: {source['checkpoint_prefix']} (download it to a local directory)"
        )
        argv += [
            "--served-model-name",
            f"{record.served_model_name}-base",
            "--enable-lora",
            "--lora-modules",
            f"{record.served_model_name}=./checkpoint",
        ]
        # vLLM default is 16; an adapter with a larger rank does not load without it.
        rank = vllm_lora_rank(source.get("lora_rank"))
        if rank is not None:
            argv += ["--max-lora-rank", str(rank)]
    else:
        argv += ["--served-model-name", record.served_model_name]
    argv += vllm_args(config)
    lines.append(shlex.join(argv))
    return "\n".join(lines) + "\n"


def _trtllm_command(source: dict[str, Any], config: SessionConfig) -> str:
    """Command of a TensorRT-LLM session; LLM API settings in comment lines (YAML)."""
    options = trtllm_options(
        config,
        kv_cache_max_tokens=(source.get("engine_decision") or {}).get("kv_cache_max_tokens"),
    )
    lines = [
        "# TensorRT-LLM (PyTorch backend). Write the LLM API settings to extra-llm-api.yaml:",
        f"#   {json.dumps(options, separators=(',', ':'))}",
    ]
    model = str(source.get("base_model_ref") or "<model>")
    if source.get("weights") == "merged":
        lines.append(
            f"# Merged export: {source.get('merged_prefix')} (download it to a local directory)"
        )
        model = "./merged"
    elif source.get("checkpoint_prefix"):
        lines.append(
            f"# Checkpoint: {source['checkpoint_prefix']} (download it to a local directory)"
        )
        model = "./checkpoint"
    argv = [
        "trtllm-serve",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--backend",
        "pytorch",
        *trtllm_args(config),
        "--extra_llm_api_options",
        "extra-llm-api.yaml",
    ]
    lines.append(shlex.join(argv))
    return "\n".join(lines) + "\n"
