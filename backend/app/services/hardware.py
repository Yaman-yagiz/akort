"""Hardware profiles and compute backends.

The platform runs on a SINGLE accelerator but is not tied to a SPECIFIC card.
The active hardware is resolved in this order (see `resolve_active_profile`):

  1. The user's explicit choice in the request
  2. The hardware MEASURED on the machine: the host agent; without an agent, the
     GPU worker's NVML measurement (`host_metrics.worker_measured_profile`)
  3. Without a measurement, the installation's profile (`DEFAULT_HARDWARE_PROFILE`;
     the Spark layer gives the GB10 profile)
  4. If none of these, a fallback profile explicitly marked as an "assumption"

The last step is NOT A MEASUREMENT and is not presented as one: in the capacity
response its source shows as `fallback`. Showing made-up hardware as if it were
measured is exactly what this platform avoids.

Capacity can be computed for any hardware: a discrete NVIDIA GPU, Apple Silicon
unified memory, ROCm or CPU only.

Each backend has different CAPABILITIES, and the difference is real:
  - bitsandbytes 4-bit/8-bit in practice works only on CUDA; there is NO QLoRA
    on Apple Silicon.
  - On Apple Silicon memory is shared with the CPU (unified); the usable share is
    limited by the operating system.
  - Docker on macOS cannot reach the GPU; MPS can only be used with the host
    process runner (see `app/compute/local_process.py`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ComputeBackend(StrEnum):
    CUDA = "cuda"
    MPS = "mps"
    ROCM = "rocm"
    CPU = "cpu"


class HardwareClass(StrEnum):
    DISCRETE_GPU = "discrete-gpu"
    UNIFIED_MEMORY = "unified-memory"
    CPU_ONLY = "cpu-only"


@dataclass(frozen=True, slots=True)
class ProfileNote:
    """A single note belonging to a hardware profile or a backend.

    `text` is the server's sentence: it is published verbatim in the `notes`
    list as a fallback for API clients and the old UI. The UI builds the sentence
    in its own language from `code` and the numbers in `detail` (`note_items`).
    """

    code: str
    text: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.text, "detail": dict(self.detail)}


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """The real capabilities of a compute backend."""

    bitsandbytes: bool
    """4-bit/8-bit bnb quantization (QLoRA) support."""

    paged_optimizers: bool
    """Paged optimizers such as paged_adamw_8bit."""

    flash_attention: bool
    bf16: bool
    fp16: bool
    fp8: bool
    gradient_checkpointing: bool
    torch_compile: bool
    mlx: bool
    """Apple MLX framework (Apple Silicon only)."""

    llama_cpp: bool
    """Local inference with GGUF."""

    vllm: bool
    container_gpu_passthrough: bool
    """Whether the GPU can be passed through to a Docker container."""

    notes: tuple[ProfileNote, ...] = field(default=())


CAPABILITIES: dict[ComputeBackend, BackendCapabilities] = {
    ComputeBackend.CUDA: BackendCapabilities(
        bitsandbytes=True,
        paged_optimizers=True,
        flash_attention=True,
        bf16=True,
        fp16=True,
        fp8=False,  # Supported on Ada hardware; not stable in training stacks
        gradient_checkpointing=True,
        torch_compile=True,
        mlx=False,
        llama_cpp=True,
        vllm=True,
        container_gpu_passthrough=True,
    ),
    ComputeBackend.MPS: BackendCapabilities(
        bitsandbytes=False,
        paged_optimizers=False,
        flash_attention=False,
        bf16=True,
        fp16=True,
        fp8=False,
        gradient_checkpointing=True,
        torch_compile=False,
        mlx=True,
        llama_cpp=True,
        vllm=False,
        container_gpu_passthrough=False,
        notes=(
            ProfileNote(
                "mps_no_bitsandbytes",
                "bitsandbytes depends on CUDA, so 4-bit/8-bit QLoRA is not available on "
                "Apple Silicon. Small models can be trained with LoRA without quantization; "
                "the model loads in fp32 (4 bytes per parameter).",
            ),
            ProfileNote(
                "mps_no_docker_gpu",
                "Docker cannot reach the GPU on macOS; training runs with the host process runner.",
            ),
            ProfileNote(
                "mps_shared_memory",
                "Memory is shared with the CPU; with large models the system starts "
                "swapping and speed drops sharply.",
            ),
        ),
    ),
    ComputeBackend.ROCM: BackendCapabilities(
        bitsandbytes=False,
        paged_optimizers=False,
        flash_attention=True,
        bf16=True,
        fp16=True,
        fp8=False,
        gradient_checkpointing=True,
        torch_compile=True,
        mlx=False,
        llama_cpp=True,
        vllm=True,
        container_gpu_passthrough=True,
        notes=(
            ProfileNote(
                "rocm_unverified",
                "ROCm support is not verified in this release; the capacity calculation is "
                "informational.",
            ),
        ),
    ),
    ComputeBackend.CPU: BackendCapabilities(
        bitsandbytes=False,
        paged_optimizers=False,
        flash_attention=False,
        bf16=True,
        fp16=False,
        fp8=False,
        gradient_checkpointing=True,
        torch_compile=False,
        mlx=False,
        llama_cpp=True,
        vllm=False,
        container_gpu_passthrough=True,
        notes=(
            ProfileNote(
                "cpu_slow",
                "CPU training is only for very small models and validation; it is "
                "20-100 times slower than a GPU.",
                {"slowdown_min": 20, "slowdown_max": 100},
            ),
        ),
    ),
}


# Share of memory that can be given to the model - the SINGLE source (M6). The
# Hardware page (profile) and the training preflight (measured node) use the same
# share; previously the preflight counted 100% of memory on a discrete GPU, the
# capacity calculation 94%, and the same job could look like "fits" on one screen
# and "does not fit" on the other.
#
# Discrete GPU: the driver and display share is subtracted.
DISCRETE_USABLE_FRACTION = 0.94
# Unified memory (Apple Silicon, NVIDIA GB10): the operating system and the CPU use
# the same pool. Apple's `iogpu.wired_limit_pct` default is ~75%; the same
# assumption is used for GB10 and must be measured on the machine.
UNIFIED_USABLE_FRACTION = 0.75


def usable_fraction(*, unified_memory: bool) -> float:
    return UNIFIED_USABLE_FRACTION if unified_memory else DISCRETE_USABLE_FRACTION


def usable_memory_mb(total_mb: int, *, unified_memory: bool) -> int:
    """Usable share of the measured total memory for model + activations."""
    return int(total_mb * usable_fraction(unified_memory=unified_memory))


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """The hardware the capacity calculation is done for."""

    key: str
    name: str
    backend: ComputeBackend
    hardware_class: HardwareClass

    accelerator_memory_mb: int
    """VRAM on a discrete GPU; total system memory with unified memory."""

    system_ram_mb: int | None
    """The machine's RAM. None in the catalog's discrete card profiles: the card
    catalog cannot know the RAM of the machine the card is installed in (32 GB used
    to be written for every card and the Hardware page showed it as the machine's
    value)."""
    cpu_cores: int | None

    unified_memory: bool = False
    usable_memory_fraction: float = DISCRETE_USABLE_FRACTION
    """Share of memory that can be given to the model.

    On a discrete GPU the driver and display share is subtracted; with unified
    memory the operating system's share (Apple's `iogpu.wired_limit_pct` default
    is about 75%).
    """

    compute_capability: str | None = None
    memory_bandwidth_gbps: float | None = None

    tdp_watts: int | None = None
    """Peak power draw REPORTED by the manufacturer - NOT a measurement.

    Used only in the make-or-buy calculation for the question "how much
    electricity per month with this card"; the energy of a real run is
    integrated from telemetry (see `services/resources.py`). Manufacturers do
    not publish such a value for Apple SoCs, so it is left None, not made up.
    """

    vendor: str = ""
    notes: tuple[ProfileNote, ...] = field(default=())
    is_fallback: bool = False
    """Whether this is the fallback profile used when the hardware CANNOT BE MEASURED.

    It is NOT a "target hardware" marker. The platform has no fixed reference
    card; this flag only answers "what did we base the calculation on without a
    measurement" and stays visible in the response.
    """

    @property
    def capabilities(self) -> BackendCapabilities:
        return CAPABILITIES[self.backend]

    @property
    def usable_memory_mb(self) -> int:
        """Memory that is really usable for model + activations."""
        return int(self.accelerator_memory_mb * self.usable_memory_fraction)

    def to_dict(self) -> dict[str, Any]:
        caps = self.capabilities
        return {
            "key": self.key,
            "name": self.name,
            "backend": str(self.backend),
            "hardware_class": str(self.hardware_class),
            "accelerator_memory_mb": self.accelerator_memory_mb,
            "usable_memory_mb": self.usable_memory_mb,
            "system_ram_mb": self.system_ram_mb,
            "cpu_cores": self.cpu_cores,
            "unified_memory": self.unified_memory,
            "usable_memory_fraction": self.usable_memory_fraction,
            "compute_capability": self.compute_capability,
            "memory_bandwidth_gbps": self.memory_bandwidth_gbps,
            "tdp_watts": self.tdp_watts,
            "vendor": self.vendor,
            "is_fallback": self.is_fallback,
            # `notes` is the old format (text only); `note_items` carries the same
            # notes in the same order with codes + numbers.
            "notes": [note.text for note in (*self.notes, *caps.notes)],
            "note_items": [note.to_dict() for note in (*self.notes, *caps.notes)],
            "capabilities": {
                "bitsandbytes": caps.bitsandbytes,
                "paged_optimizers": caps.paged_optimizers,
                "flash_attention": caps.flash_attention,
                "bf16": caps.bf16,
                "fp16": caps.fp16,
                "fp8": caps.fp8,
                "gradient_checkpointing": caps.gradient_checkpointing,
                "torch_compile": caps.torch_compile,
                "mlx": caps.mlx,
                "llama_cpp": caps.llama_cpp,
                "vllm": caps.vllm,
                "container_gpu_passthrough": caps.container_gpu_passthrough,
            },
        }


def _nvidia(
    key: str,
    name: str,
    vram_gb: int,
    *,
    capability: str,
    bandwidth: float | None,
    tdp: int | None = None,
) -> HardwareProfile:
    return HardwareProfile(
        key=key,
        name=name,
        backend=ComputeBackend.CUDA,
        hardware_class=HardwareClass.DISCRETE_GPU,
        accelerator_memory_mb=vram_gb * 1024,
        # A discrete card's profile does not describe the machine: RAM and cores are unknown.
        system_ram_mb=None,
        cpu_cores=None,
        usable_memory_fraction=DISCRETE_USABLE_FRACTION,
        compute_capability=capability,
        memory_bandwidth_gbps=bandwidth,
        tdp_watts=tdp,
        vendor="NVIDIA",
    )


def _apple(
    key: str, name: str, memory_gb: int, cores: int, *, bandwidth: float | None
) -> HardwareProfile:
    # If bandwidth was not measured it is not made up (Section 0.2). Instead the
    # profile carries the reason; the calculator suppresses the token/s estimate.
    notes: tuple[ProfileNote, ...] = ()
    if bandwidth is None:
        notes = (
            ProfileNote(
                "bandwidth_unmeasured",
                "Memory bandwidth has not been measured, so no tokens/s estimate is given. "
                "Measure it on your own machine with `make agent-once`.",
            ),
        )
    return HardwareProfile(
        key=key,
        name=name,
        backend=ComputeBackend.MPS,
        hardware_class=HardwareClass.UNIFIED_MEMORY,
        accelerator_memory_mb=memory_gb * 1024,
        system_ram_mb=memory_gb * 1024,
        cpu_cores=cores,
        unified_memory=True,
        # Apple default: wired memory that can be given to the GPU ~75%.
        usable_memory_fraction=UNIFIED_USABLE_FRACTION,
        memory_bandwidth_gbps=bandwidth,
        vendor="Apple",
        notes=notes,
    )


# Fallback used when no measurement can be made. It is NOT a specific product:
# 8 GB is a conservative approximation of a consumer-class CUDA card and is marked
# with `is_fallback` in the response. If a user's card is bigger, the calculation
# underestimates it - better to promise less than too much.
FALLBACK_PROFILE = HardwareProfile(
    key="fallback-8gb",
    name="Unmeasured hardware (assumed: 8 GB)",
    backend=ComputeBackend.CUDA,
    hardware_class=HardwareClass.DISCRETE_GPU,
    accelerator_memory_mb=8 * 1024,
    system_ram_mb=16 * 1024,
    cpu_cores=8,
    usable_memory_fraction=DISCRETE_USABLE_FRACTION,
    vendor="",
    notes=(
        ProfileNote(
            "fallback_assumed",
            "Hardware could not be measured; this profile is an ASSUMPTION. For real "
            "values run the host agent with `make agent`, or pick a profile on the "
            "Hardware page.",
            {"assumed_memory_gb": 8},
        ),
    ),
    is_fallback=True,
)


PROFILES: list[HardwareProfile] = [
    FALLBACK_PROFILE,
    # --- Common NVIDIA cards ------------------------------------------------
    _nvidia(
        "rtx-4060-8gb",
        "NVIDIA GeForce RTX 4060 (8 GB)",
        8,
        capability="8.9",
        bandwidth=272.0,
        tdp=115,
    ),
    _nvidia(
        "rtx-3060-12gb",
        "NVIDIA GeForce RTX 3060 (12 GB)",
        12,
        capability="8.6",
        bandwidth=360.0,
        tdp=170,
    ),
    _nvidia(
        "rtx-4070-12gb",
        "NVIDIA GeForce RTX 4070 (12 GB)",
        12,
        capability="8.9",
        bandwidth=504.0,
        tdp=200,
    ),
    _nvidia(
        "rtx-4080-16gb",
        "NVIDIA GeForce RTX 4080 (16 GB)",
        16,
        capability="8.9",
        bandwidth=717.0,
        tdp=320,
    ),
    _nvidia(
        "rtx-4090-24gb",
        "NVIDIA GeForce RTX 4090 (24 GB)",
        24,
        capability="8.9",
        bandwidth=1008.0,
        tdp=450,
    ),
    _nvidia(
        "rtx-5090-32gb",
        "NVIDIA GeForce RTX 5090 (32 GB)",
        32,
        capability="12.0",
        bandwidth=1792.0,
        tdp=575,
    ),
    _nvidia("a100-40gb", "NVIDIA A100 (40 GB)", 40, capability="8.0", bandwidth=1555.0, tdp=250),
    # SXM5 version: 3.35 TB/s and 700 W. Previously the SXM bandwidth was written
    # together with the PCIe TDP (350 W); two different cards had been mixed up.
    _nvidia(
        "h100-80gb", "NVIDIA H100 SXM (80 GB)", 80, capability="9.0", bandwidth=3350.0, tdp=700
    ),
    # --- NVIDIA unified memory (Grace Blackwell) -----------------------------
    # DGX Spark differs from discrete GPUs in two ways: memory is SHARED with the
    # CPU (LPDDR5X) and the CPU is aarch64. The first affects the capacity
    # calculation and is modelled here. The second affects the TRAINING IMAGES:
    # the default base (`pytorch/pytorch`) is linux/amd64 only; on Spark the
    # images are built on the NGC base (`make build-training-spark`,
    # docs/hardware/dgx-spark.tr.md).
    #
    # Memory: the product is 128 GB; the total the operating system sees (MemTotal)
    # is 124,542 MiB on DGX OS 7.6 (121.6 GiB; measured 2026-10-15, ~119.7 GiB on
    # the old kernel). The real value is MEASURED by the worker NVML fallback
    # (MemTotal) or the host agent; this profile is used only without a measurement.
    HardwareProfile(
        key="dgx-spark-gb10-128gb",
        name="NVIDIA DGX Spark — GB10 (128 GB unified)",
        backend=ComputeBackend.CUDA,
        hardware_class=HardwareClass.UNIFIED_MEMORY,
        accelerator_memory_mb=124_542,
        system_ram_mb=124_542,
        cpu_cores=20,
        unified_memory=True,
        # With unified memory the operating system and the CPU use the same pool.
        # The same assumption as the ratio in the Apple profiles is used; the real
        # value must be measured on the machine.
        usable_memory_fraction=UNIFIED_USABLE_FRACTION,
        compute_capability="12.1",
        # LPDDR5X bandwidth reported by the manufacturer. It does not give the same
        # throughput as GDDR/HBM on discrete GPUs; the speed estimate may be optimistic.
        memory_bandwidth_gbps=273.0,
        # SYSTEM power budget reported by the manufacturer (the box, not the card).
        tdp_watts=240,
        vendor="NVIDIA",
        notes=(
            ProfileNote(
                "spark_unified_memory",
                "Unified memory: 128 GB is shared between CPU and GPU (the operating "
                "system sees ~121.6 GiB); the usable share is an unmeasured "
                "assumption.",
                {"total_gb": 128, "visible_gib": 121.6},
            ),
            ProfileNote(
                "spark_arm64_images",
                "The CPU is aarch64. The default training images are linux/amd64; this "
                "machine needs NGC-based arm64 images: make build-training-spark.",
            ),
            ProfileNote(
                "spark_host_lockup",
                "Running out of memory can lock up the host instead of raising a Python "
                "OOM; TRAINING_CUDA_MEMORY_FRACTION sets a per-process cap "
                "(docs/hardware/dgx-spark.tr.md).",
            ),
            ProfileNote(
                "spark_bandwidth_reported",
                "Bandwidth is the manufacturer's reported value, not a measurement. "
                "To measure it on your own machine: make agent-once",
            ),
        ),
    ),
    # --- Apple Silicon ------------------------------------------------------
    _apple("apple-m1-8gb", "Apple M1 (8 GB)", 8, 8, bandwidth=68.3),
    _apple("apple-m1-16gb", "Apple M1 (16 GB)", 16, 8, bandwidth=68.3),
    _apple("apple-m2-16gb", "Apple M2 (16 GB)", 16, 8, bandwidth=100.0),
    _apple("apple-m2-pro-32gb", "Apple M2 Pro (32 GB)", 32, 12, bandwidth=200.0),
    _apple("apple-m3-pro-36gb", "Apple M3 Pro (36 GB)", 36, 12, bandwidth=150.0),
    _apple("apple-m3-max-48gb", "Apple M3 Max (48 GB)", 48, 16, bandwidth=400.0),
    _apple("apple-m4-pro-48gb", "Apple M4 Pro (48 GB)", 48, 14, bandwidth=273.0),
    _apple("apple-m4-max-64gb", "Apple M4 Max (64 GB)", 64, 16, bandwidth=546.0),
    _apple("apple-m4-max-128gb", "Apple M4 Max (128 GB)", 128, 16, bandwidth=546.0),
    # M5 family: we have no verified bandwidth value; instead of making one up we
    # leave None. If the host agent runs with measurement (make agent; measurement
    # is on by default) the real value is written to the profile and a token/s
    # estimate is produced.
    _apple("apple-m5-24gb", "Apple M5 (24 GB)", 24, 10, bandwidth=None),
    _apple("apple-m5-pro-48gb", "Apple M5 Pro (48 GB)", 48, 14, bandwidth=None),
    _apple("apple-m5-max-64gb", "Apple M5 Max (64 GB)", 64, 16, bandwidth=None),
    _apple("apple-m5-max-128gb", "Apple M5 Max (128 GB)", 128, 16, bandwidth=None),
    # --- CPU ----------------------------------------------------------------
    HardwareProfile(
        key="cpu-16gb",
        name="CPU only (16 GB RAM)",
        backend=ComputeBackend.CPU,
        hardware_class=HardwareClass.CPU_ONLY,
        accelerator_memory_mb=16 * 1024,
        system_ram_mb=16 * 1024,
        cpu_cores=8,
        usable_memory_fraction=0.70,
        vendor="Generic",
    ),
    HardwareProfile(
        key="cpu-32gb",
        name="CPU only (32 GB RAM)",
        backend=ComputeBackend.CPU,
        hardware_class=HardwareClass.CPU_ONLY,
        accelerator_memory_mb=32 * 1024,
        system_ram_mb=32 * 1024,
        cpu_cores=16,
        usable_memory_fraction=0.70,
        vendor="Generic",
    ),
]

PROFILE_INDEX: dict[str, HardwareProfile] = {p.key: p for p in PROFILES}
# Key that asks for the measured hardware (the UI used to send `__detected__`).
DETECTED_PROFILE_KEYS = frozenset({"detected", "__detected__"})

# From the measured accelerator name to the catalog profile: the name NVML gives is
# not exactly the catalog name ("NVIDIA GB10" / "NVIDIA DGX Spark — GB10").
CATALOG_ALIASES: dict[str, str] = {
    "nvidia gb10": "dgx-spark-gb10-128gb",
    "nvidia h100 80gb hbm3": "h100-80gb",
    "nvidia a100-pcie-40gb": "a100-40gb",
}


def _normalized_name(name: str) -> str:
    text = name.split("(", 1)[0].lower().replace("geforce", " ").replace("—", " ")
    return " ".join(text.split())


def catalog_profile_for(name: str | None, memory_mb: int | None = None) -> HardwareProfile | None:
    """The catalog counterpart of the measured card (for manufacturer values); else None.

    Even if the name matches, it is not mapped if the memory differs from the catalog
    by more than 20% (e.g. the 16 GB version of the same name): better than writing
    the wrong card's bandwidth.
    """
    if not name:
        return None
    normalized = _normalized_name(name)
    profile = PROFILE_INDEX.get(CATALOG_ALIASES.get(normalized, ""))
    if profile is None:
        profile = next(
            (p for p in PROFILES if not p.is_fallback and _normalized_name(p.name) == normalized),
            None,
        )
    if profile is None:
        return None
    if memory_mb and profile.accelerator_memory_mb:
        ratio = memory_mb / profile.accelerator_memory_mb
        if not 0.8 <= ratio <= 1.25:
            return None
    return profile


def get_profile(key: str) -> HardwareProfile | None:
    return PROFILE_INDEX.get(key)


async def active_accelerator_name() -> str | None:
    """Name of the accelerator on this machine. None if it cannot be measured.

    Not made up: saying "unknown" without a measurement is better than writing a
    wrong card name. The verification records in the catalog answer the question
    "was it verified on your GPU" based on this name.
    """
    from app.core.config import settings

    configured = (settings.gpu_name or "").strip()
    if configured:
        return configured

    from app.services.host_metrics import collect_host_metrics

    metrics = await collect_host_metrics()
    if not metrics.is_trustworthy:
        # Without an agent, the GPU worker's NVML measurement
        # (host_metrics.worker_measured_profile).
        from app.services.host_metrics import worker_measured_profile

        worker = await worker_measured_profile()
        return str(worker["name"]) if worker else None
    for gpu in metrics.gpus or []:
        name = str(gpu.get("name") or "").strip()
        if name:
            return name
    return None


def verified_on_active_gpu(measured_on: str | None, active_gpu: str | None) -> bool:
    """The ONE definition of the "verified on this GPU" claim.

    The catalog's `is_verified_on_this_gpu` column only means "there is a
    measurement record"; the claim is built by comparing the hardware the
    measurement was made on (`verified_gpu_model`) with the machine's CURRENT
    accelerator. The list, detail, filtering and the compatibility matrix use the
    same rule; if one reads the stored flag while another computes it, the same
    model shows as "verified" on one screen and "not verified" on the other.
    """
    measured = (measured_on or "").strip()
    return bool(measured and active_gpu and measured == active_gpu.strip())


def fallback_profile() -> HardwareProfile:
    """The profile used without a measurement. It is NOT a "target hardware"."""
    return FALLBACK_PROFILE


async def resolve_active_profile(
    key: str | None = None,
) -> tuple[HardwareProfile, str]:
    """The active hardware profile and its SOURCE.

    Order: explicit choice -> measured hardware -> fallback assumption. The source
    is carried in the response; the distinction between "measured" and "assumed"
    is not hidden from the user.

    The platform has NO fixed reference card. Previously the RTX 4060 was taken as
    the default, and a user running on another machine saw the capacity of someone
    else's card, not their own.
    """
    from app.core.config import settings

    if key:
        chosen = get_profile(key)
        if chosen is not None:
            return chosen, "configured"

    from app.services.host_metrics import detected_profile

    detected = await detected_profile()
    if detected:
        source = str(detected.get("source") or "detected")
        matched = get_profile(str(detected.get("key") or ""))
        if matched is not None:
            return matched, source
        profile = measured_profile(detected)
        if profile is not None:
            return profile, source
        # A profile is NOT MADE UP from an incomplete measurement; it falls back to
        # the installation's profile or the fallback.

    # The installation's profile is used WHEN THERE IS NO MEASUREMENT (the Spark layer
    # gives the GB10 profile). Previously it took precedence over the measurement: on
    # Spark the Hardware page used the profile's 122,570 MiB, the preflight the
    # measured 124,542 MiB.
    configured = (settings.default_hardware_profile or "").strip()
    if configured:
        chosen = get_profile(configured)
        if chosen is not None:
            return chosen, "configured"

    return FALLBACK_PROFILE, "fallback"


def measured_profile(detected: dict[str, Any]) -> HardwareProfile | None:
    """Profile from a measurement: memory, cores and RAM are measured; bandwidth and TDP,
    if not measured, are the MANUFACTURER value of the same card in the catalog (and
    this is noted).

    A profile is not made up from an incomplete measurement: None if there is no memory.
    """
    try:
        memory = int(detected["accelerator_memory_mb"])
    except (KeyError, TypeError, ValueError):
        return None
    if memory <= 0:
        return None
    name = str(detected.get("name") or "")
    spec = catalog_profile_for(name, memory)
    bandwidth = detected.get("memory_bandwidth_gbps")
    bandwidth_measured = bandwidth is not None
    if bandwidth is None and spec is not None:
        bandwidth = spec.memory_bandwidth_gbps
    try:
        backend = ComputeBackend(str(detected.get("backend") or "cpu"))
    except ValueError:
        return None
    return custom_profile(
        name=name or "Measured hardware",
        backend=backend,
        accelerator_memory_mb=memory,
        system_ram_mb=int(detected["system_ram_mb"]) if detected.get("system_ram_mb") else None,
        cpu_cores=int(detected["cpu_cores"]) if detected.get("cpu_cores") else None,
        unified_memory=bool(detected.get("unified_memory")),
        memory_bandwidth_gbps=bandwidth,
        # Keep the measured compute capability (BUG-DEPLOY-15; e.g. GB10: 12.1).
        compute_capability=detected.get("compute_capability")
        or (spec.compute_capability if spec else None),
        tdp_watts=spec.tdp_watts if spec else None,
        spec_profile=spec,
        spec_fields=_spec_fields(spec, bandwidth_from_spec=not bandwidth_measured),
        measured=True,
    )


def _spec_fields(spec: HardwareProfile | None, *, bandwidth_from_spec: bool) -> tuple[str, ...]:
    """Fields that were not measured and come from the catalog card's manufacturer value."""
    if spec is None:
        return ()
    fields: list[str] = []
    if bandwidth_from_spec and spec.memory_bandwidth_gbps is not None:
        fields.append("bandwidth")
    if spec.tdp_watts is not None:
        fields.append("tdp")
    return tuple(fields)


def custom_profile(
    *,
    name: str,
    backend: ComputeBackend,
    accelerator_memory_mb: int,
    system_ram_mb: int | None,
    cpu_cores: int | None,
    unified_memory: bool = False,
    memory_bandwidth_gbps: float | None = None,
    compute_capability: str | None = None,
    tdp_watts: int | None = None,
    spec_profile: HardwareProfile | None = None,
    spec_fields: tuple[str, ...] = (),
    measured: bool = False,
) -> HardwareProfile:
    """Hardware defined by hand or measured on the machine.

    `measured`: the values were measured on the machine ("Measured" on the Hardware
    page). Hand-entered custom hardware is not labelled as measured (it used to be).
    `spec_profile`: the catalog card the unmeasured fields (bandwidth, TDP) are taken
    from; written as a note.
    """
    hardware_class = (
        HardwareClass.UNIFIED_MEMORY
        if unified_memory
        else HardwareClass.CPU_ONLY
        if backend == ComputeBackend.CPU
        else HardwareClass.DISCRETE_GPU
    )
    return HardwareProfile(
        key="custom",
        name=name,
        backend=backend,
        hardware_class=hardware_class,
        accelerator_memory_mb=accelerator_memory_mb,
        system_ram_mb=system_ram_mb,
        cpu_cores=cpu_cores,
        unified_memory=unified_memory,
        usable_memory_fraction=usable_fraction(unified_memory=unified_memory),
        memory_bandwidth_gbps=memory_bandwidth_gbps,
        compute_capability=compute_capability,
        tdp_watts=tdp_watts,
        vendor="Measured" if measured else "Custom",
        notes=_custom_notes(measured=measured, spec_profile=spec_profile, spec_fields=spec_fields),
    )


def _custom_notes(
    *, measured: bool, spec_profile: HardwareProfile | None, spec_fields: tuple[str, ...]
) -> tuple[ProfileNote, ...]:
    notes: list[ProfileNote] = []
    if measured:
        notes.append(
            ProfileNote(
                "measured_profile", "This profile was built from values MEASURED on your machine."
            )
        )
    else:
        notes.append(
            ProfileNote(
                "custom_profile",
                "This profile was built from values entered by hand; it was not measured on "
                "the machine.",
            )
        )
    if spec_profile is not None and spec_fields:
        labels = {"bandwidth": "bandwidth", "tdp": "TDP"}
        fields = " and ".join(labels[name] for name in spec_fields)
        notes.append(
            ProfileNote(
                "spec_from_catalog",
                f"{fields[:1].upper()}{fields[1:]}: the manufacturer's reported value "
                f"({spec_profile.name}), not measured. Memory, cores and RAM were measured on "
                "this machine.",
                {
                    "profile": spec_profile.key,
                    "profile_name": spec_profile.name,
                    "variant": "_".join(spec_fields),
                },
            )
        )
    return tuple(notes)
