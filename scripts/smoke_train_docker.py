#!/usr/bin/env python3
"""Konteyner egitim yolunun duman testi (M7): `make smoke-train-docker`.

Neden: `scripts/smoke_train.py` egitim betiklerini host Python'unda kosturur;
konteyner yolunu (Docker-out-of-Docker) HIC denemez. Arch/DGX Spark
degerlendirmesindeki bes engelleyicinin (MinIO imaji, soket grubu, is dizini
yolu, HF onbellegi, allowlist) hicbiri bu yuzden gorulmemisti.

Bu betik CALISAN yigindaki `worker-gpu` konteynerinin ICINDE calisir ve
platformun KENDI saglayicisini (`LocalDockerProvider`) kullanir; kosturucu ile
ayni fonksiyonlarla (`build_container_payload`, sablon semasi) minik bir
egitim hazirlar:

- Docker soketine erisim (M4), imaj yerelde ve allowlist'te (M5),
  egitim agi, is dizini volume'u / Docker API >= 1.45 (M2), HF onbellegi (M3)
  ve (GPU istenirse) NVIDIA runtime'i ONCE denetlenir;
- tiny-random Llama ile 5 adimlik LoRA SFT konteyneri baslatilir (Unsloth
  ile SmolLM2-135M: xformers cekirdekleri kucuk kafa boyutunu kabul etmez);
- konteynerin worker'in yazdigi `config.json`'u gordugu ve worker'in
  gorecegi yere cikti yazdigi (M2), modelin paylasilan onbellege indigi (M3)
  dogrulanir; S3'e yazilan artifact'ler sonra silinir.

Kullanim (depo kokunde):
    make smoke-train-docker                 # GPU, llm-sft-lora
    make smoke-train-docker CPU=1           # GPU'suz (quantization yok)
    make smoke-train-docker SPARK=1         # DGX Spark overlay'iyle
    # ya da dogrudan:
    docker compose ... exec -T worker-gpu python - [--cpu] [--keep] < scripts/smoke_train_docker.py

Cikis kodu: 0 = gecti, 1 = kosu dustu, 2 = onkosul eksik.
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
# Unsloth'un dikkat cekirdekleri (xformers) kafa boyutunun 8'in kati olmasini
# ister; tiny-random Llama'ninki 4'tur ve kosu ilk adimda `No operator found
# for memory_efficient_attention_forward` ile duser (Arch, RTX 4060,
# 2026-10-07). SmolLM2-135M Llama mimarisidir, kafa boyutu 64, ~270 MB.
SMALL_UNSLOTH_CAUSAL = "HuggingFaceTB/SmolLM2-135M-Instruct"
# Worker imajinda demo verisi burada (backend/Dockerfile).
DEMO_DATA_DIRS = (Path("/srv/scripts/demo_data"), Path("scripts/demo_data"))

CASES: dict[str, dict[str, Any]] = {
    "llm-sft-lora": {
        "template": "llm-sft-lora",
        "data": "cyber_sft_instruction.jsonl",
        "rows": 40,
        "model": TINY_CAUSAL,
        "unsloth_model": SMALL_UNSLOTH_CAUSAL,
        "dataset": {"format": "instruction", "modality": "text", "task_type": "llm-sft"},
        # Sablon semasindan gecer (`parse_config`): gonderilmeyen her alan
        # platformun varsayilanidir. Yalnizca boyutlar kucultulur.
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
        # GPU'suz kosu: bitsandbytes ve bf16 CUDA ister.
        "cpu_config": {"quantization": "none", "optim": "adamw_torch", "bf16": False},
    },
    # GPU'suz ve kucuk (python:3.11-slim + LightGBM): CUDA imaji derlenemeyen
    # makinede de (Mac, CPU sunucu) konteyner yolunu ve sikilastirmayi dener.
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
    """Onkosul denetiminin topladigi olgular (saf fonksiyonla yorumlanir)."""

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
    # Bu worker (GPU'yu compose'un cihaz istegiyle alir) GPU'yu goruyor mu.
    # Docker'da `nvidia` calisma zamani kaydi olmadan da `--gpus` NVIDIA
    # Container Toolkit kancasiyla calisir (DGX OS 7.4, Spark, 2026-10-14);
    # worker'in GPU'su bunun kanitidir.
    gpu_visible: bool = False
    notes: list[str] = field(default_factory=list)


def version_tuple(raw: str | None) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in str(raw).split("."))
    except (TypeError, ValueError):
        return None


def prerequisite_problems(facts: Facts) -> list[str]:
    """Kosuyu baslatmadan once duzeltilmesi gerekenler (bos = hazir)."""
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
    """Vakanin taban modeli; Unsloth'ta kafa boyutu uygun olan kucuk model."""
    if backend == "unsloth" and case.get("unsloth_model"):
        return str(case["unsloth_model"])
    return case["model"]


def hf_cache_entry(model_id: str) -> str:
    """huggingface_hub onbellek dizininin adi: `models--org--ad`."""
    return "models--" + model_id.replace("/", "--")


def demo_file(name: str) -> Path:
    for base in DEMO_DATA_DIRS:
        candidate = base / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Demo verisi bulunamadi: {name}")


def case_config(case: dict[str, Any], *, gpu: bool) -> dict[str, Any]:
    """Platformun sablon semasindan gecmis konfigurasyon."""
    from app.templates import get_template

    overrides = dict(case["config"])
    if not gpu:
        overrides.update(case.get("cpu_config") or {})
    spec = get_template(case["template"])
    config = dict(spec.parse_config(overrides).model_dump())
    if config.get("quantization") == "auto":
        # `auto`yu platform on kontrolde bellek tahminiyle cozer; duman testi
        # on kontrolden gecmez. GPU'da bitsandbytes yolu da denensin: 4-bit.
        config["quantization"] = "4bit-nf4" if gpu else "none"
    return config


def build_workspace(
    workspace: Path, case: dict[str, Any], run_id: str, *, gpu: bool, backend: str = "hf"
) -> dict:
    """Kosturucunun yaptigini yapar: data/, _splits.jsonl ve config.json."""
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
    # Platformda on kontrol bos alanlari arka uca gore doldurur (lora_dropout);
    # duman testi de ayni adimdan gecer.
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
    # Duman testi artifact'leri gercek kosularla karismasin; sonra silinir.
    payload["artifact_prefix"] = f"smoke/{run_id}"
    (workspace / "config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def evaluate(
    *, exit_code: int, output_files: list[str], cache_hit: bool | None
) -> tuple[bool, list[str]]:
    """Kosu sonucunu yorumlar: (gecti mi, aciklamalar)."""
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
    """Bu surec (GPU worker'i) NVIDIA GPU'yu goruyor mu (NVML acilabiliyor mu)."""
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
    """Kosu konteynerinin P7 sikilastirmasi gercekten uygulanmis mi (docker inspect)."""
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
    """Unsloth kosusunun kanitlari: arka uc kaydi ve model adinin korunmasi."""
    problems: list[str] = []
    versions_path = workspace / "output" / "versions.json"
    versions = json.loads(versions_path.read_text()) if versions_path.is_file() else {}
    if versions.get("training_backend") != "unsloth" or not versions.get("unsloth"):
        problems.append(f"versions.json Unsloth kosusunu gostermiyor: {versions or 'dosya yok'}")
    adapter = workspace / "output" / "final" / "adapter_config.json"
    if adapter.is_file():
        base = json.loads(adapter.read_text()).get("base_model_name_or_path")
        # Unsloth varsayilan olarak `unsloth/...-bnb-4bit` deposuna yonlendirir;
        # platform bunu kapatir (use_exact_model_name=True).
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
    # Kosturucu gibi: yalnizca bu kosunun onegine (`smoke/<kosu>/`) yetkili
    # gecici S3 kimligi (S3_CREDENTIAL_MODE=scoped); saglayici kimliksiz
    # spec'i reddeder. Kimlik alinamiyorsa STS de duman testinin konusudur.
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
        job_token="smoke",  # noqa: S106 - olay bildirilmez, token kullanilmaz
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
