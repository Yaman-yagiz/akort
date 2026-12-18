#!/usr/bin/env python3
"""Smoke test of the container training path (M7): `make smoke-train-docker`.

Why: `scripts/smoke_train.py` runs the training scripts in the host Python;
it NEVER tries the container path (Docker-out-of-Docker). That is why none of the
five blockers in the Arch/DGX Spark evaluation (MinIO image, socket group, job
directory path, HF cache, allowlist) had been seen.

This script runs INSIDE the `worker-gpu` container of the RUNNING stack and
uses the platform's OWN provider (`LocalDockerProvider`); it prepares a tiny
training with the same functions as the runner (`build_container_payload`,
template schema):

- access to the Docker socket (M4), the image present locally and in the allowlist (M5),
  the training network, the job directory volume / Docker API >= 1.45 (M2), the HF cache (M3)
  and (if a GPU is requested) the NVIDIA runtime are checked FIRST;
- a 5-step LoRA SFT container is started with tiny-random Llama (with Unsloth,
  SmolLM2-135M: the xformers kernels do not accept a small head size);
- it verifies that the container sees the `config.json` written by the worker and
  writes output where the worker will see it (M2), and that the model lands in
  the shared cache (M3); the artifacts written to S3 are deleted afterwards.

Usage (at the repository root):
    make smoke-train-docker                 # GPU, llm-sft-lora
    make smoke-train-docker CPU=1           # without a GPU (no quantization)
    make smoke-train-docker SPARK=1         # with the DGX Spark overlay
    # or directly:
    docker compose ... exec -T worker-gpu python - [--cpu] [--keep] < scripts/smoke_train_docker.py

Exit code: 0 = passed, 1 = run failed, 2 = prerequisite missing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TINY_CAUSAL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
# Unsloth's attention kernels (xformers) need a head size that is a multiple of 8;
# tiny-random Llama has 4, and the run fails on the first step with `No operator found
# for memory_efficient_attention_forward` (Arch, RTX 4060,
# 2026-10-07). SmolLM2-135M has the Llama architecture, head size 64, ~270 MB.
SMALL_UNSLOTH_CAUSAL = "HuggingFaceTB/SmolLM2-135M-Instruct"
# In the worker image the demo data is here (backend/Dockerfile).
DEMO_DATA_DIRS = (Path("/srv/scripts/demo_data"), Path("scripts/demo_data"))

CASES: dict[str, dict[str, Any]] = {
    "llm-sft-lora": {
        "template": "llm-sft-lora",
        "data": "cyber_sft_instruction.jsonl",
        "rows": 40,
        "model": TINY_CAUSAL,
        "unsloth_model": SMALL_UNSLOTH_CAUSAL,
        "dataset": {"format": "instruction", "modality": "text", "task_type": "llm-sft"},
        # Goes through the template schema (`parse_config`): every field not sent
        # takes the platform default. Only the sizes are reduced.
        "config": {
            "num_epochs": 1,
            "max_steps": 5,
            "max_seq_length": 128,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "logging_every_n_steps": 1,
            "save_every_n_steps": 5,
            "eval_every_n_steps": 5,
            "dataset_format": "instruction",
            "sample_prompts": ["Bu log satirinda hangi saldiri var?"],
            "sample_every_n_steps": 5,
            "sample_max_new_tokens": 16,
        },
        # Run without a GPU: bitsandbytes and bf16 need CUDA.
        "cpu_config": {"quantization": "none", "optim": "adamw_torch", "bf16": False},
    },
    # No GPU and small (python:3.11-slim + LightGBM): tries the container path and the
    # hardening also on machines that cannot build the CUDA image (Mac, CPU server).
    # `make build-training-tabular`; `--case tabular-classification --cpu`.
    "tabular-classification": {
        "template": "tabular-classification",
        "data": "network_flows_tabular.jsonl",
        "rows": 300,
        "model": None,
        "dataset": {
            "format": "tabular",
            "modality": "tabular",
            "task_type": "tabular-classification",
        },
        "config": {"algorithm": "lightgbm", "n_estimators": 40, "early_stopping_rounds": 10},
    },
}


@dataclass(slots=True)
class Facts:
    """Facts collected by the prerequisite check (interpreted by a pure function)."""

    provider: str
    docker_error: str | None = None
    image: str = ""
    image_allowed: bool = False
    image_present: bool = False
    network: str = ""
    network_present: bool = False
    workspace_volume: str = ""
    workspace_volume_present: bool = True
    api_version: str | None = None
    hf_cache: str = ""
    hf_cache_present: bool = True
    wants_gpu: bool = True
    nvidia_runtime: bool = False
    # Whether this worker (it gets the GPU through the compose device request) sees the GPU.
    # Even without an `nvidia` runtime entry in Docker, `--gpus` works through the NVIDIA
    # Container Toolkit hook (DGX OS 7.4, Spark, 2026-10-14);
    # the worker's GPU is the proof of that.
    gpu_visible: bool = False
    notes: list[str] = field(default_factory=list)


def version_tuple(raw: str | None) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in str(raw).split("."))
    except (TypeError, ValueError):
        return None


def prerequisite_problems(facts: Facts) -> list[str]:
    """What must be fixed before starting the run (empty = ready)."""
    problems: list[str] = []
    if facts.provider != "local-docker":
        problems.append(
            f"COMPUTE_PROVIDER={facts.provider}; bu test local-docker ister "
            "(make up-gpu / make up-spark)."
        )
    if facts.docker_error:
        problems.append(
            f"Docker API'ye erisilemiyor ({facts.docker_error}). Worker Docker'a "
            "docker-proxy hizmetiyle baglanir: ./scripts/compose.sh up -d docker-proxy "
            "worker-gpu worker-cpu."
        )
        return problems
    if not facts.image_allowed:
        problems.append(f"{facts.image} allowlist'te degil (local_docker.allowed_images).")
    if not facts.image_present:
        problems.append(
            f"{facts.image} bu makinede yok. Derleyin: make build-training "
            "(DGX Spark: make build-training-spark)."
        )
    if not facts.network_present:
        problems.append(f"Egitim agi yok: {facts.network} (TRAINING_NETWORK).")
    if facts.workspace_volume:
        if not facts.workspace_volume_present:
            problems.append(f"Is dizini volume'u yok: {facts.workspace_volume}.")
        version = version_tuple(facts.api_version)
        if version is None or version < (1, 45):
            problems.append(
                f"Docker API {facts.api_version or '?'} < 1.45: volume alt dizini "
                "desteklenmez. Docker Engine >= 26'ya yukseltin ya da "
                "infra/docker-compose.datadir.yml kullanin."
            )
    if facts.hf_cache and not facts.hf_cache_present:
        problems.append(f"HF onbellegi yok: {facts.hf_cache} (TRAINING_HF_CACHE_VOLUME).")
    if facts.wants_gpu and not (facts.nvidia_runtime or facts.gpu_visible):
        problems.append(
            "Docker'da NVIDIA GPU erisimi yok: ne `nvidia` calisma zamani kaydi var ne de "
            "worker GPU'yu goruyor (NVIDIA Container Toolkit; nvidia-ctk runtime configure "
            "--runtime=docker). GPU'suz denemek icin: CPU=1."
        )
    return problems


def case_model(case: dict[str, Any], backend: str = "hf") -> str | None:
    """Base model of the case; with Unsloth, the small model with a suitable head size."""
    if backend == "unsloth" and case.get("unsloth_model"):
        return str(case["unsloth_model"])
    return case["model"]


def hf_cache_entry(model_id: str) -> str:
    """Name of the huggingface_hub cache directory: `models--org--name`."""
    return "models--" + model_id.replace("/", "--")


def demo_file(name: str) -> Path:
    for base in DEMO_DATA_DIRS:
        candidate = base / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Demo verisi bulunamadi: {name}")


def case_config(case: dict[str, Any], *, gpu: bool) -> dict[str, Any]:
    """Configuration after passing through the platform's template schema."""
    from app.templates import get_template

    overrides = dict(case["config"])
    if not gpu:
        overrides.update(case.get("cpu_config") or {})
    spec = get_template(case["template"])
    config = dict(spec.parse_config(overrides).model_dump())
    if config.get("quantization") == "auto":
        # The platform resolves `auto` in the preflight check with a memory estimate; the
        # smoke test skips preflight. On a GPU, try the bitsandbytes path too: 4-bit.
        config["quantization"] = "4bit-nf4" if gpu else "none"
    return config


def build_workspace(
    workspace: Path, case: dict[str, Any], run_id: str, *, gpu: bool, backend: str = "hf"
) -> dict:
    """Does what the runner does: data/, _splits.jsonl and config.json."""
    from app.services.run_preview import build_container_payload

    for sub in ("data", "output", "cache/hf", "logs"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)

    lines = demo_file(case["data"]).read_text(encoding="utf-8").splitlines()
    rows = [line for line in lines if line.strip()][: case["rows"]]
    (workspace / "data" / case["data"]).write_text("\n".join(rows) + "\n", encoding="utf-8")

    indexes = list(range(len(rows)))
    random.Random(42).shuffle(indexes)
    cut = max(1, int(len(rows) * 0.85))
    split = {index: ("train" if pos < cut else "validation") for pos, index in enumerate(indexes)}
    with (workspace / "data" / "_splits.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(len(rows)):
            handle.write(json.dumps({"index": index, "split": split[index]}) + "\n")

    config = case_config(case, gpu=gpu)
    # On the platform, preflight fills empty fields per backend (lora_dropout);
    # the smoke test goes through the same step.
    from app.services import training_backend as backend_defaults

    backend_defaults.fill_backend_defaults(config, backend)
    payload = build_container_payload(
        run_id=run_id,
        mlflow_run_id=None,
        template_key=case["template"],
        config=config,
        dataset_meta={
            **case["dataset"],
            "row_count": len(rows),
            "files": [{"filename": case["data"], "role": "raw", "rows": len(rows)}],
            "asset_count": 0,
            "split_manifest": "_splits.jsonl",
        },
        base_model_meta={"hf_id": model} if (model := case_model(case, backend)) else {},
        total_steps=int(config.get("max_steps") or 5),
        resume_prefix=None,
        training_backend=backend,
    )
    # Keep smoke test artifacts apart from real runs; they are deleted afterwards.
    payload["artifact_prefix"] = f"smoke/{run_id}"
    (workspace / "config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def evaluate(
    *, exit_code: int, output_files: list[str], cache_hit: bool | None
) -> tuple[bool, list[str]]:
    """Interprets the run result: (passed or not, explanations)."""
    messages: list[str] = []
    ok = True
    if exit_code != 0:
        ok = False
        messages.append(f"Konteyner {exit_code} koduyla cikti.")
    if not output_files:
        ok = False
        messages.append(
            "Is dizininde cikti yok: egitim konteyneri worker'in dizinini gormuyor "
            "(Docker-out-of-Docker yol eslemesi, M2)."
        )
    else:
        messages.append(f"Is dizininde {len(output_files)} cikti dosyasi (M2 tamam).")
    if cache_hit is False:
        ok = False
        messages.append("Model paylasilan HF onbellegine inmedi (M3).")
    elif cache_hit:
        messages.append("Model paylasilan HF onbellegine indi (M3 tamam).")
    return ok, messages


async def collect_facts(provider: Any, image: str, *, gpu: bool) -> Facts:
    from app.compute.local_docker import allowed_images
    from app.core.config import settings

    facts = Facts(
        provider=settings.compute_provider,
        image=image,
        image_allowed=image in allowed_images(),
        network=settings.training_network,
        workspace_volume=settings.training_workspace_volume.strip(),
        hf_cache=settings.training_hf_cache_volume.strip(),
        wants_gpu=gpu,
    )
    try:
        client = provider._docker()
        await asyncio.to_thread(client.ping)
    except Exception as exc:
        facts.docker_error = f"{type(exc).__name__}: {exc}"[:200]
        return facts

    def _exists(fn: Any, name: str) -> bool:
        try:
            fn(name)
            return True
        except Exception:
            return False

    facts.image_present = await asyncio.to_thread(_exists, client.images.get, image)
    facts.network_present = await asyncio.to_thread(_exists, client.networks.get, facts.network)
    if facts.workspace_volume:
        facts.workspace_volume_present = await asyncio.to_thread(
            _exists, client.volumes.get, facts.workspace_volume
        )
    if facts.hf_cache and not facts.hf_cache.startswith("/"):
        facts.hf_cache_present = await asyncio.to_thread(
            _exists, client.volumes.get, facts.hf_cache
        )
    facts.api_version = getattr(getattr(client, "api", None), "api_version", None)
    info = await asyncio.to_thread(client.info)
    facts.nvidia_runtime = "nvidia" in (info.get("Runtimes") or {})
    facts.gpu_visible = worker_sees_gpu()
    return facts


def worker_sees_gpu() -> bool:
    """Whether this process (the GPU worker) sees an NVIDIA GPU (whether NVML opens)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            return int(pynvml.nvmlDeviceGetCount()) > 0
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return False


def hardening_problems(host_config: dict[str, Any], *, read_only_expected: bool) -> list[str]:
    """Whether the P7 hardening is really applied to the run container (docker inspect)."""
    problems: list[str] = []
    if host_config.get("IpcMode") == "host":
        problems.append("Konteyner host IPC'sini paylasiyor (ipc_mode=host).")
    if "ALL" not in (host_config.get("CapDrop") or []):
        problems.append(f"Linux yetkileri dusurulmemis: CapDrop={host_config.get('CapDrop')}.")
    if not any("no-new-privileges" in opt for opt in host_config.get("SecurityOpt") or []):
        problems.append("no-new-privileges yok.")
    if not host_config.get("PidsLimit"):
        problems.append("Surec tavani (PidsLimit) yok.")
    if host_config.get("Privileged"):
        problems.append("Konteyner ayricalikli (privileged).")
    if read_only_expected and not host_config.get("ReadonlyRootfs"):
        problems.append("Kok dosya sistemi salt okunur degil.")
    return problems


def unsloth_problems(workspace: Path, model_id: str) -> list[str]:
    """Evidence of an Unsloth run: the backend record and the model name kept as is."""
    problems: list[str] = []
    versions_path = workspace / "output" / "versions.json"
    versions = json.loads(versions_path.read_text()) if versions_path.is_file() else {}
    if versions.get("training_backend") != "unsloth" or not versions.get("unsloth"):
        problems.append(f"versions.json Unsloth kosusunu gostermiyor: {versions or 'dosya yok'}")
    adapter = workspace / "output" / "final" / "adapter_config.json"
    if adapter.is_file():
        base = json.loads(adapter.read_text()).get("base_model_name_or_path")
        # By default Unsloth redirects to the `unsloth/...-bnb-4bit` repo;
        # the platform turns this off (use_exact_model_name=True).
        if base != model_id:
            problems.append(f"Adaptorun taban modeli {base!r}; beklenen {model_id!r}.")
    else:
        problems.append("output/final/adapter_config.json yok.")
    return problems


async def run(case_name: str, *, gpu: bool, keep: bool, backend: str = "hf") -> int:
    from app.compute.base import RunSpec
    from app.compute.local_docker import LocalDockerProvider
    from app.core.config import settings
    from app.services import storage, training_backend
    from app.templates import get_template

    case = CASES[case_name]
    template = get_template(case["template"])
    provider = LocalDockerProvider()
    if backend == "unsloth" and (
        not gpu or case["template"] not in training_backend.UNSLOTH_TEMPLATES
    ):
        print("Unsloth yalnizca GPU'lu LLM LoRA sablonlarinda denenir.")
        return 2
    image = training_backend.image_for(template.key, backend)

    print(f"== Onkosullar ({case_name}, {'GPU' if gpu else 'CPU'}, {backend})", flush=True)
    facts = await collect_facts(provider, image, gpu=gpu)
    problems = prerequisite_problems(facts)
    if problems:
        for problem in problems:
            print(f"  EKSIK: {problem}")
        return 2
    print("  hazir: Docker, imaj, ag, is dizini, onbellek" + (", NVIDIA" if gpu else ""))

    run_id = str(uuid.uuid4())
    workspace = Path(settings.host_workspace_root) / f"smoke-{run_id}"
    payload = build_workspace(workspace, case, run_id, gpu=gpu, backend=backend)
    # Like the runner: a temporary S3 credential allowed only for this run's prefix
    # (`smoke/<run>/`) (S3_CREDENTIAL_MODE=scoped); the provider rejects a spec
    # without credentials. If no credential can be issued, STS is part of the smoke test too.
    from app.services import scoped_credentials as sc

    s3_credentials = (
        await sc.issue(
            sc.S3Scope(
                "training",
                run_id,
                (sc.Grant(settings.s3_bucket_artifacts, payload["artifact_prefix"], "write"),),
            )
        )
        if sc.wanted(provider.kind)
        else None
    )
    spec = RunSpec(
        job_id=uuid.UUID(run_id),
        run_id=uuid.UUID(run_id),
        template_key=template.key,
        image_ref=image,
        entrypoint=template.entrypoint,
        config=payload["config"],
        workspace_path=str(workspace),
        job_token="smoke",  # noqa: S106 - no events reported, token unused
        reports_events=False,
        gpu_required=gpu,
        allow_egress=True,
        s3_credentials=s3_credentials,
    )

    print(f"== Kosu: {image}", flush=True)
    started = time.monotonic()
    lines: list[str] = []
    launch = await provider.launch(spec)
    inspected = await asyncio.to_thread(
        provider._docker().api.inspect_container, launch.container_id
    )
    hardening = hardening_problems(
        inspected.get("HostConfig") or {}, read_only_expected=settings.job_read_only_rootfs
    )

    async def _collect() -> None:
        async for line in provider.stream_logs(launch.container_id):
            lines.append(line)

    collector = asyncio.create_task(_collect())
    try:
        outcome = await provider.wait(launch.container_id)
        await asyncio.sleep(1)
    finally:
        collector.cancel()
        await provider.cleanup(launch.container_id)
    duration = time.monotonic() - started

    output_dir = workspace / "output"
    output_files = sorted(
        p.relative_to(workspace).as_posix() for p in output_dir.rglob("*") if p.is_file()
    )
    cache_hit: bool | None = None
    model_id = case_model(case, backend)
    if settings.training_hf_cache_volume.strip() and model_id:
        cache_hit = (Path(settings.hf_home) / "hub" / hf_cache_entry(model_id)).exists()
    ok, messages = evaluate(
        exit_code=outcome.exit_code, output_files=output_files, cache_hit=cache_hit
    )
    if hardening:
        ok = False
        messages.extend(f"Sikilastirma (P7): {problem}" for problem in hardening)
    else:
        messages.append(
            "Sikilastirma (P7) uygulanmis: ozel IPC, yetkiler dusuk, no-new-privileges, "
            "surec tavani" + (", salt okunur kok." if settings.job_read_only_rootfs else ".")
        )
    if backend == "unsloth" and outcome.exit_code == 0:
        problems = unsloth_problems(workspace, str(model_id))
        ok = ok and not problems
        messages.extend(problems or ["Unsloth kosusu kanitlandi (versions.json, adaptor tabani)."])

    print(f"  sure: {duration:.1f} sn, cikis: {outcome.exit_code}")
    for message in messages:
        print(f"  {message}")
    if not ok:
        print("  --- konteyner ciktisinin sonu ---")
        for line in lines[-40:]:
            print(f"  {line}")

    try:
        removed = await storage.delete_prefix(settings.s3_bucket_artifacts, f"smoke/{run_id}/")
        print(f"  S3: {removed} duman testi nesnesi silindi.")
    except Exception as exc:
        print(f"  UYARI: S3 temizligi yapilamadi: {exc}")
    if keep:
        print(f"  Is dizini birakildi: {workspace}")
    else:
        shutil.rmtree(workspace, ignore_errors=True)

    print("GECTI" if ok else "DUSTU")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Konteyner egitim yolunun duman testi (M7)")
    parser.add_argument("--case", default="llm-sft-lora", choices=sorted(CASES))
    parser.add_argument("--cpu", action="store_true", help="GPU istemeden kostur")
    parser.add_argument("--keep", action="store_true", help="Is dizinini silme")
    parser.add_argument(
        "--backend", default="hf", choices=("hf", "unsloth"), help="Egitim arka ucu"
    )
    args = parser.parse_args(argv)
    return asyncio.run(run(args.case, gpu=not args.cpu, keep=args.keep, backend=args.backend))


if __name__ == "__main__":
    sys.exit(main())
