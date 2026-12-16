"""`local-process` ComputeProvider — egitimi HOST uzerinde alt process olarak calistirir.

Neden var: Docker macOS'ta GPU'ya erisemez (MPS passthrough yoktur). Apple
Silicon uzerinde gercek egitim yapabilmenin tek yolu, egitimi konteyner yerine
host uzerinde calistirmaktir.

Guvenlik sinirlari konteyner runner'iyla AYNIDIR:
  - Calistirilacak betik, repoda versiyonlanmis sablon registry'sinden gelir;
    kullanicidan gelen hicbir dize komut olarak yurutulmez.
  - Betik yolu allowlist'e karsi dogrulanir ve repo kokunun disina cikamaz.
  - Process kendi calisma dizininde, sinirli bir ortam degiskeni kumesiyle
    baslatilir; kabuk (shell) KULLANILMAZ.

Dagitim notu: bu saglayici kullanildiginda worker'in kendisi de host uzerinde
calismalidir (`make worker-host`). Konteyner icinden calistirilirsa saglayici
acikca hata verir.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import shutil
import signal
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.compute import egress
from app.compute.base import (
    CANCEL_CRASH_MESSAGE,
    CANCEL_SIGNAL_MESSAGE,
    EXIT_CANCELLED,
    EXIT_CODE_TO_ERROR,
    EXIT_SUCCESS,
    ComputeProvider,
    GpuSample,
    LaunchResult,
    NodeInfo,
    RunOutcome,
    RunSpec,
    Workload,
    cancel_signal_reason,
    terminal_line,
)
from app.core.config import settings
from app.core.logging import get_logger
from app.core.paths import find_directory
from app.services import scoped_credentials
from app.services.credentials import hf_token_for

log = get_logger(__name__)

STDOUT_LIMIT_BYTES = 1024 * 1024


def _in_container() -> bool:
    if Path("/.dockerenv").exists():
        return True
    try:
        with open("/proc/1/cgroup", encoding="utf-8") as handle:
            return "docker" in handle.read() or "containerd" in handle.read()
    except OSError:
        return False


def _training_root() -> Path:
    root = find_directory("training")
    if root is None:
        raise FileNotFoundError(
            "training/ dizini bulunamadi. local-process saglayicisi repo kokunden "
            "calistirilmalidir."
        )
    return root


_LLAMA_CPP_TEMPLATES = frozenset({"export-gguf", "export-ollama-modelfile"})


def _assert_llama_cpp_paths(template_key: str) -> None:
    """llama.cpp yollari HOST uzerinde gercekten var mi?

    API kapisi yalnizca ayarin dolu olduguna bakabilir: o kod konteynerde
    kosar ve host yollarini goremez. Varlik kontrolu buraya, yani yollarin
    anlamli oldugu makineye aittir.
    """
    if template_key not in _LLAMA_CPP_TEMPLATES:
        return
    missing = [
        f"{name}={value or '(bos)'}"
        for name, value in (
            ("LLAMA_CPP_DIR", settings.llama_cpp_dir),
            ("LLAMA_QUANTIZE", settings.llama_quantize),
        )
        if not value or not Path(value).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"GGUF export'u llama.cpp gerektirir; su yol(lar) bulunamadi: "
            f"{', '.join(missing)}. Kurulum: brew install llama.cpp ve "
            "llama.cpp deposunu klonlayip .env icinde yollari bildirin."
        )
    converter = Path(settings.llama_cpp_dir) / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise FileNotFoundError(
            f"llama.cpp deposunda donusturucu yok: {converter}. "
            "LLAMA_CPP_DIR, llama.cpp KAYNAK deposunu gostermelidir."
        )


def _resolve_entrypoint(spec: RunSpec) -> list[str]:
    """Sablonun entrypoint'ini GUVENLI bir arguman listesine cevirir.

    `entrypoint` yalnizca registry'den gelir ve `python -u /app/<betik>` bicimindedir.
    Konteyner icindeki `/app` yolu, host'ta `training/<sablon>/` dizinine esler.
    """
    parts = shlex.split(spec.entrypoint)
    if not parts or parts[0] != "python":
        raise PermissionError(
            f"Desteklenmeyen entrypoint: {spec.entrypoint!r}. "
            "Yalnizca sablon registry'sindeki python giris noktalari calistirilir."
        )
    script = parts[-1]
    if not script.startswith("/app/") or ".." in script:
        raise PermissionError(f"Gecersiz betik yolu: {script!r}")

    filename = Path(script).name
    root = _training_root()
    template_dir = _TEMPLATE_DIRECTORIES.get(spec.template_key)
    if template_dir is None:
        raise PermissionError(
            f"'{spec.template_key}' sablonu local-process ile calistirilamaz "
            "(dizin eslemesi tanimli degil)."
        )
    resolved = (root / template_dir / filename).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Egitim betigi bulunamadi: {resolved}")
    _assert_llama_cpp_paths(spec.template_key)
    if root.resolve() not in resolved.parents:
        raise PermissionError("Betik yolu training/ disina cikiyor.")
    return [_training_python(), "-u", str(resolved)]


def llama_server_path() -> str | None:
    """Host'taki `llama-server`: ayardaki yol, yoksa PATH (Homebrew). Bulunamazsa None."""
    configured = (settings.llama_server_bin or "").strip()
    if configured:
        return configured if os.path.isfile(configured) else None
    return shutil.which("llama-server")


def _hf_cache_dir() -> Path:
    """Host uzerinde paylasilan Hugging Face onbellegi."""
    root = Path(settings.host_workspace_root).expanduser().resolve()
    cache = root / "hf-cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _training_python() -> str:
    """Egitim betigini calistiracak Python yorumlayicisi.

    Egitim bagimliliklari (torch, transformers, peft) API ortamindan AYRI
    bir sanal ortamda durur: API imajini birkac GB sismanlatmanin anlami
    yok ve surum catismasi riski var. `TRAINING_PYTHON` tanimliysa o
    kullanilir, degilse worker'in kendi yorumlayicisi.

    Yol, `training/` allowlist'i gibi kullanicidan GELMEZ; yalnizca dagitim
    konfigurasyonundan okunur.
    """
    configured = (settings.training_python or "").strip()
    if not configured:
        return sys.executable
    candidate = Path(configured).expanduser()
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        raise FileNotFoundError(
            f"TRAINING_PYTHON calistirilabilir degil: {candidate}. "
            "Apple Silicon kurulumu icin: make setup-training-host"
        )
    return str(candidate)


# Sablon anahtari -> training/ altindaki dizin. Allowlist gorevi gorur.
_TEMPLATE_DIRECTORIES: dict[str, str] = {
    "llm-sft-lora": "llm_sft_lora",
    "llm-orpo-lora": "llm_orpo_lora",
    "llm-continued-pretrain": "llm_continued_pretrain",
    "text-classification": "text_classification",
    "token-classification": "token_classification",
    "cross-encoder-rerank": "cross_encoder_rerank",
    "embedding-finetune": "embedding",
    "evaluation-only": "evaluation",
    "asr-whisper-lora": "asr",
    "audio-classification": "audio_classification",
    "vision-classification": "vision_classification",
    "tabular-classification": "tabular_classification",
    # Egitim degil ama ayni yoldan gecer: gomme uretimi de agir bir hesap isi.
    "rag-index": "rag_index",
    # Export hedefleri. Yalnizca host uzerinde GERCEKTEN kosabilecekler
    # listelenir:
    #   adapter-only / merged-safetensors -> torch + peft yeter (MPS/CPU)
    #   huggingface-hub                   -> yalnizca yukleme, hesap yok
    # Disarida birakilanlar ve nedenleri:
    #   vllm-ready -> vLLM dogrulamasi CUDA ister; host yolunda kosmaz.
    # Eslemesi olmayan hedef, calistirilmadan once acik bir hatayla reddedilir.
    "export-adapter-only": "export",
    "export-merged-safetensors": "export",
    "export-huggingface-hub": "export",
    # GGUF ve Ollama: donusturme ve quantization CPU isidir ve llama.cpp
    # Apple Silicon'da birinci sinif platformdur. Tek sart, llama.cpp'nin
    # host'ta NEREDE oldugunun bildirilmesi (LLAMA_CPP_DIR / LLAMA_QUANTIZE).
    # Bildirilmemisse export olusturma aninda reddedilir; buraya hic gelmez.
    "export-gguf": "export",
    "export-ollama-modelfile": "export",
    # Paketli arsiv: dosya kopyalama, sha256 ve zip. Hicbir model
    # yuklenmez, hicbir hizlandirici gerekmez - her yerde kosar.
    "export-bundle-zip": "export",
    # Gelistirme amacli cikarim oturumu: transformers motoru (MPS/CPU).
    "inference-transformers": "inference",
    # GGUF oturumu: serve.py host'taki llama-server'i (Metal) baslatir.
    "inference-llama.cpp": "inference",
    # Belgelerle sohbet: gomme/yeniden siralama motoru indeksleme dizininde.
    "inference-pooling": "rag_index",
}


class _ProcessRun:
    def __init__(self, process: asyncio.subprocess.Process, spec: RunSpec) -> None:
        self.process = process
        self.spec = spec
        # `start_new_session=True`: surec kendi grubunun lideridir, grup
        # kimligi pid'e esittir. Ana surec cikip toplandiktan sonra
        # `os.getpgid(pid)` artik calismaz; geride kalan alt surecleri
        # (DataLoader iscileri) temizleyebilmek icin grup kimligi saklanir.
        self.pgid = process.pid
        self.cancelled = False
        # Iptalde ayrilan sure doldu ve surec SIGKILL ile olduruldu mu.
        self.force_killed = False
        self.grace_seconds: int | None = None
        self.outcome: RunOutcome | None = None


def _kill_group(pgid: int, sig: signal.Signals) -> None:
    """Surec grubuna sinyal. Grupta kimse kalmadiysa sessizce gecer."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


EXIT_POLL_SECONDS = 0.1


async def _main_exit(process: asyncio.subprocess.Process, limit: float | None = None) -> int:
    """ANA surecin cikis kodunu bekler.

    `asyncio.subprocess.Process.wait()` surec ciksa bile stdout borusu
    kapanana kadar donmez. Boruyu miras alan bir alt surec (DataLoader
    iscisi) hayatta kaldikca bekleme de surer: ana surec cokmus olsa bile
    is "kosuyor" gorunur ve iptal ayrilan sure dolana kadar bekler. Cikis
    kodu ise surec ciktigi anda bilinir; ona bakilir.
    """
    loop = asyncio.get_running_loop()
    deadline = None if limit is None else loop.time() + limit
    while process.returncode is None:
        if deadline is not None and loop.time() >= deadline:
            raise TimeoutError
        await asyncio.sleep(EXIT_POLL_SECONDS)
    return int(process.returncode)


def outcome_for_exit(run: _ProcessRun, exit_code: int) -> RunOutcome:
    """Cikis kodunu platform sozlesmesine cevirir; cokmeyi GIZLEMEZ.

    Eskiden iptal istenmis bir isin sifir-disi HER cikis kodu 3'e ("iptal
    edildi") cevriliyordu. Iptal checkpoint'ini yazarken coken bir surec de
    boylece "kullanici tarafindan iptal edildi" gorunuyordu (BUG-27).

    Kural:
      - 0 ya da 3: surec ne dediyse odur.
      - Negatif (sinyalle olum) ve iptal istenmis: sinyali biz gonderdik
        (SIGTERM yakalanamadan ya da sure dolunca SIGKILL). Is iptal
        edilmistir ama temiz cikis olmadigi AYRICA yazilir.
      - Diger pozitif kodlar: surec kendi hatasiyla coktu. Iptal sirasinda
        da olsa bu bir cokmedir; is `failed` olur ve ne zaman oldugu yazilir.
    """
    detail: dict[str, Any] = {"pid": run.process.pid, "raw_exit_code": exit_code}
    if run.cancelled and exit_code < 0:
        detail["forced_kill"] = run.force_killed
        detail["signal"] = -exit_code
        reason = cancel_signal_reason(
            forced=run.force_killed, grace_seconds=run.grace_seconds, signal_number=-exit_code
        )
        cancelled_code, _ = EXIT_CODE_TO_ERROR[EXIT_CANCELLED]
        return RunOutcome(
            exit_code=EXIT_CANCELLED,
            error_code=cancelled_code,
            error_message=CANCEL_SIGNAL_MESSAGE.format(reason=reason),
            detail=detail,
        )
    error_code, message = EXIT_CODE_TO_ERROR.get(exit_code, (None, None))
    if run.cancelled and exit_code not in {EXIT_SUCCESS, EXIT_CANCELLED}:
        detail["during_cancel"] = True
        return RunOutcome(
            exit_code=exit_code,
            error_code=error_code or "runtime",
            error_message=CANCEL_CRASH_MESSAGE.format(code=exit_code),
            detail=detail,
        )
    if exit_code < 0 and message is None:
        # Iptal istenmeden sinyalle olum (or. isletim sisteminin bellek oldurucusu).
        message = f"Egitim sureci sinyal {-exit_code} ile sonlandi."
    return RunOutcome(
        exit_code=exit_code, error_code=error_code, error_message=message, detail=detail
    )


# --- Surec kaydi ---------------------------------------------------------------
#
# Is sureci kendi oturumunda baslar (`start_new_session=True`): worker Ctrl-C
# ile kapaninca sinyal ona ULASMAZ ve egitim sahipsiz kosmaya devam eder.
# Baslatilan her surec burada kaydedilir; gozetim (workers/supervision.py)
# kosucusu olmayan sureci baska bir worker'dan da bulup durdurabilir. Kimlik
# pid + baslama zamaniyla dogrulanir: pid yeniden kullanilmis olabilir.

WORKLOAD_DIR_NAME = ".workloads"


def _workload_dir() -> Path:
    return Path(settings.host_workspace_root).resolve() / WORKLOAD_DIR_NAME


def _record_path(pid: int) -> Path:
    return _workload_dir() / f"{pid}.json"


def _process_start(pid: int) -> float | None:
    import psutil

    try:
        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        return float(process.create_time())
    except psutil.Error:
        return None


def _record_workload(pid: int, spec: RunSpec) -> None:
    directory = _workload_dir()
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "pid": pid,
        "create_time": _process_start(pid),
        "job_id": str(spec.job_id),
        "run_id": str(spec.run_id),
        "template_key": spec.template_key,
        "started_at": datetime.now(UTC).isoformat(),
        "log_file": spec.log_file,
    }
    _record_path(pid).write_text(json.dumps(record), encoding="utf-8")


def _forget_workload(pid: int) -> None:
    with contextlib.suppress(OSError):
        _record_path(pid).unlink()


def _read_records() -> list[dict[str, Any]]:
    directory = _workload_dir()
    if not directory.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in directory.glob("*.json"):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            with contextlib.suppress(OSError):
                path.unlink()
    return records


def _is_same_process(record: dict[str, Any]) -> bool:
    started = _process_start(int(record["pid"]))
    expected = record.get("create_time")
    return started is not None and expected is not None and abs(started - float(expected)) < 1.0


def _pid_of(handle: str) -> int | None:
    prefix = "process-"
    if not handle.startswith(prefix):
        return None
    try:
        return int(handle[len(prefix) :])
    except ValueError:
        return None


class LocalProcessProvider(ComputeProvider):
    """Egitimi host uzerinde alt process olarak calistirir (MPS / CPU / CUDA)."""

    kind = "local-process"

    def __init__(self) -> None:
        self._runs: dict[str, _ProcessRun] = {}

    # --- Node bilgisi ------------------------------------------------------

    async def describe_node(self) -> NodeInfo:
        import platform as platform_module

        import psutil

        from app.services.host_metrics import collect_host_metrics

        metrics = await collect_host_metrics()
        gpu = metrics.gpus[0] if metrics.gpus else None
        memory = psutil.virtual_memory()

        return NodeInfo(
            hostname=(
                metrics.hostname or os.environ.get("NODE_HOSTNAME") or platform_module.node()
            ),
            gpu_model=(gpu or {}).get("name") or "CPU",
            gpu_count=1 if gpu else 0,
            vram_total_mb=int((gpu or {}).get("memory_total_mb") or memory.total / (1024 * 1024)),
            cpu_cores=metrics.cpu_logical or psutil.cpu_count(logical=True),
            ram_total_mb=metrics.ram_total_mb or int(memory.total / (1024 * 1024)),
            driver_version=(gpu or {}).get("driver_version"),
            cuda_version=None,
            meta={
                "backend": (gpu or {}).get("backend", "cpu"),
                "unified_memory": bool((gpu or {}).get("unified_memory")),
                "metrics_source": str(metrics.source),
                "platform": metrics.platform,
                # Oturum kabul denetimi (services/inference_capacity.py): transformers
                # oturumlari pay ayirmaz; sigip sigmadigi OLCULEN bos bellege bakar.
                "memory_available_mb": int(memory.available / (1024 * 1024)),
                "swap_used_mb": int(psutil.swap_memory().used / (1024 * 1024)),
                # GGUF oturumu (llama.cpp) yalnizca ikili bulunursa sunulur.
                "llama_server": llama_server_path(),
            },
        )

    # --- Calistirma --------------------------------------------------------

    async def launch(self, spec: RunSpec) -> LaunchResult:
        if _in_container():
            raise RuntimeError(
                "local-process saglayicisi konteyner icinde calistirilamaz. "
                "Worker'i host uzerinde baslatin: make worker-host"
            )

        # Dosya sistemi islemleri bloklayicidir: is parcacigina alinir.
        command = await asyncio.to_thread(_resolve_entrypoint, spec)
        workspace = await asyncio.to_thread(lambda: Path(spec.workspace_path).resolve())
        await asyncio.to_thread(lambda: workspace.mkdir(parents=True, exist_ok=True))

        # Sinirli, acikca listelenmis ortam. Host ortami oldugu gibi aktarilmaz.
        environment: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", str(workspace)),
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": str(_training_root()),
            "WORKSPACE": str(workspace),
            "RUN_ID": str(spec.run_id),
            "JOB_ID": str(spec.job_id),
            "MLFLOW_TRACKING_URI": settings.mlflow_tracking_uri,
            "MLFLOW_RUN_ID": spec.mlflow_run_id or "",
            # Olay bildirmeyen kosuda bos birakilir: Reporter bos
            # `api_url` gorunce hic istek ATMAZ (bkz. Reporter._send).
            "PLATFORM_API_URL": settings.platform_api_url if spec.reports_events else "",
            "PLATFORM_JOB_TOKEN": spec.job_token if spec.reports_events else "",
            # Is host'ta kosar: MinIO'ya dogrudan (make worker-host
            # S3_ENDPOINT'i host'taki porta ayarlar). Tarayicinin adresi
            # (S3_PUBLIC_ENDPOINT) TLS'te kurum ici CA'li HTTPS vekilidir.
            "S3_ENDPOINT": settings.s3_endpoint,
            "S3_BUCKET": settings.s3_bucket_artifacts,
            "S3_BUCKET_DATASETS": settings.s3_bucket_datasets,
            "S3_BUCKET_EXPORTS": settings.s3_bucket_exports,
            "S3_BUCKET_CACHE": settings.s3_bucket_cache,
            "AWS_DEFAULT_REGION": settings.s3_region,
            # HF_HOME konteyner yolundan (ornegin /workspace/cache/hf) MIRAS
            # ALINMAZ: bu saglayici host uzerinde calisir ve o yol orada
            # yoktur; model indirme `mkdir` hatasiyla duser.
            #
            # Onbellek calisma alani DISINDA, calistirmalar arasinda
            # paylasilan bir dizindedir; aksi halde her kosu ayni modeli
            # bastan indirirdi.
            "HF_HOME": str(_hf_cache_dir()),
            "TOKENIZERS_PARALLELISM": "false",
            # GGUF export'u bu iki yolu okur. Bos string gecmek zararsizdir:
            # betik varsayilanina (`/opt/llama.cpp`) duser ve o da yoksa
            # acik bir hata verir.
            "LLAMA_CPP_DIR": settings.llama_cpp_dir,
            "LLAMA_QUANTIZE": settings.llama_quantize,
            # Apple Silicon: desteklenmeyen operatorler CPU'ya duser.
            "PYTORCH_ENABLE_MPS_FALLBACK": "1",
            **spec.env,
            # Ise ozel gecici S3 kimligi (services/scoped_credentials.py);
            # `scoped` kipte kimliksiz spec reddedilir, root'a dusulmez.
            **scoped_credentials.process_environment(spec.s3_credentials),
            # Ag cikisi kapali: host surecinin agini kesmenin yolu YOKTUR
            # (macOS, konteyner yok). Yalnizca Hugging Face cevrimdisi kipe
            # alinir; on-ucus bunu uyari olarak soyler (compute/egress.py).
            **egress.offline_environment(spec.allow_egress),
        }
        # P8: token yalnizca ihtiyaci olan ise (kapali/ozel model indiren ya da
        # Hub'a yayin yapan) verilir; yayin token'i yalnizca yayin isine.
        hf_token = await hf_token_for(spec.hf_access)
        if hf_token:
            environment["HF_TOKEN"] = hf_token
        if spec.gpu_required and spec.device_index is not None:
            # Birden fazla CUDA kartli host: surec yalnizca kendi kartini gorur
            # (services/gpu_devices). Dizin NVML'in (PCI) sirasidir; CUDA ayni
            # siraya alinir, varsayilani "en hizli once"dir. MPS bunlari okumaz.
            environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            environment["CUDA_VISIBLE_DEVICES"] = str(spec.device_index)
            environment["MTP_GPU_DEVICE_INDEX"] = str(spec.device_index)

        # Uzun omurlu is (cikarim oturumu): cikti dosyaya. Baslatan kosucu
        # dondukten sonra boruyu okuyan kalmaz; dolan boru sureci kilitlerdi.
        log_handle = None
        stdout: Any = asyncio.subprocess.PIPE
        if spec.log_file:
            log_handle = await asyncio.to_thread(open, spec.log_file, "ab")
            stdout = log_handle
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(workspace),
                env=environment,
                stdout=stdout,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,  # kendi process grubunda: temiz sinyal
                limit=STDOUT_LIMIT_BYTES,
            )
        finally:
            # Alt surec dosyanin kendi kopyasini tutar; bizimki kapanabilir.
            if log_handle is not None:
                log_handle.close()
        container_id = f"process-{process.pid}"
        self._runs[container_id] = _ProcessRun(process, spec)
        await asyncio.to_thread(_record_workload, process.pid, spec)
        log.info(
            "local_process.launched",
            pid=process.pid,
            template=spec.template_key,
            script=command[-1],
            egress=spec.allow_egress,
            s3_identity="scoped" if spec.s3_credentials is not None else "root",
        )
        return LaunchResult(
            container_id=container_id,
            started=True,
            detail={"pid": process.pid, "command": command},
        )

    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:
        """Bu saglayici imaj kullanmaz; egitimi HOST surecinde kosturur.

        Ortamin kimligi imajda degil, `pip freeze` ve kutuphane
        surumlerindedir. Imaj kimligi cozulemez ve bu bilincli olarak
        yazilir - tekrarlanabilirlik hukmu "en iyi caba"nin altina duser.
        """
        return {
            "ref": image_ref,
            "resolved": False,
            "reason": "local-process saglayici imaj kullanmaz; egitim host surecinde kosar",
        }

    async def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        run = self._runs.get(container_id)
        if run is None or run.process.stdout is None:
            return
        while True:
            try:
                raw = await run.process.stdout.readline()
            except (asyncio.LimitOverrunError, ValueError):
                # Cok uzun satir: parca parca oku, akisi kesme.
                raw = await run.process.stdout.read(STDOUT_LIMIT_BYTES)
            if not raw:
                break
            yield terminal_line(raw.decode("utf-8", errors="replace").rstrip("\n"))

    async def wait(self, container_id: str) -> RunOutcome:
        run = self._runs.get(container_id)
        if run is None:
            return RunOutcome(
                exit_code=1, error_code="runtime", error_message="Process bulunamadi."
            )
        exit_code = await _main_exit(run.process)
        # Ana surec cikti; grupta sahipsiz kalan alt surecler (isciler)
        # bellegi ve stdout borusunu tutmasin. Boru kapanmazsa log akisi da
        # bitmez.
        _kill_group(run.pgid, signal.SIGKILL)
        run.outcome = outcome_for_exit(run, exit_code)
        return run.outcome

    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        """Iptal: SIGTERM YALNIZCA ana surece; sure dolarsa gruba SIGKILL.

        Eskiden SIGTERM surec GRUBUNA gidiyordu. DataLoader iscileri
        (`dataloader_num_workers > 0`) ayni gruptadir ve varsayilan SIGTERM
        eylemiyle olurler; ana surec o sirada iptal checkpoint'ini
        yaziyorsa `RuntimeError: DataLoader worker ... is killed by signal:
        Terminated` ile cokuyordu. Canli yasandi (5 iptalin 2'si): iptal
        checkpoint'i yazilmadi, is yine de "iptal edildi" gorundu.

        Isciler ana surecin sorumlulugundadir; onlari ana surec kapatir.
        Grup ancak ana surec ayrilan surede cikmazsa topluca oldurulur;
        ana surec ciktiktan sonra geride sahipsiz alt surec kalirsa onlar
        da temizlenir.
        """
        run = self._runs.get(container_id)
        if run is None or run.process.returncode is not None:
            return
        run.cancelled = True
        run.grace_seconds = grace_seconds
        log.info("local_process.sigterm", pid=run.process.pid)
        with contextlib.suppress(ProcessLookupError):
            os.kill(run.process.pid, signal.SIGTERM)
        try:
            await _main_exit(run.process, limit=grace_seconds)
        except TimeoutError:
            log.warning("local_process.grace_expired_killing", pid=run.process.pid)
            run.force_killed = True
        _kill_group(run.pgid, signal.SIGKILL)

    async def cleanup(self, container_id: str) -> None:
        run = self._runs.pop(container_id, None)
        if run is not None:
            # Ana surec hala yasiyorsa ya da ciktiktan sonra grupta alt
            # surec kaldiysa hepsi oldurulur; bellek sahipsiz kalmaz.
            _kill_group(run.pgid, signal.SIGKILL)
        pid = _pid_of(container_id)
        if pid is not None:
            await asyncio.to_thread(_forget_workload, pid)

    # --- Gozetim -------------------------------------------------------------

    async def list_workloads(self) -> list[Workload]:
        """Kayitli surecler; sureci olmeyenler `running=False` doner."""

        def _collect() -> list[Workload]:
            workloads = []
            for record in _read_records():
                try:
                    started = datetime.fromisoformat(str(record.get("started_at")))
                except ValueError:
                    started = None
                workloads.append(
                    Workload(
                        handle=f"process-{record['pid']}",
                        job_id=record.get("job_id"),
                        run_id=record.get("run_id"),
                        template_key=record.get("template_key"),
                        running=_is_same_process(record),
                        started_at=started,
                    )
                )
            return workloads

        return await asyncio.to_thread(_collect)

    async def tail_logs(self, handle: str, *, lines: int = 200) -> str:
        """Dosyaya yazilan ciktinin sonu (cikarim oturumu; `RunSpec.log_file`)."""
        pid = _pid_of(handle)
        if pid is None:
            return ""

        def _read() -> str:
            record = next((r for r in _read_records() if r.get("pid") == pid), None)
            path = Path(str(record.get("log_file") or "")) if record else None
            if path is None or not path.is_file():
                return ""
            with path.open("rb") as handle_:
                handle_.seek(0, os.SEEK_END)
                size = handle_.tell()
                handle_.seek(max(0, size - 256 * 1024))
                text = handle_.read().decode("utf-8", "replace")
            return "\n".join(terminal_line(line) for line in text.splitlines()[-lines:])

        return await asyncio.to_thread(_read)

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        """Bu worker'in baslatmadigi (onceki ya da baska bir worker) sureci de
        durdurur: once SIGTERM (iptal checkpoint'i), sure dolunca gruba SIGKILL."""
        if handle in self._runs:
            await self.cancel(handle, grace_seconds=grace_seconds)
            await self.cleanup(handle)
            return
        pid = _pid_of(handle)
        if pid is None:
            return
        record = next((r for r in await asyncio.to_thread(_read_records) if r["pid"] == pid), None)
        if record is not None and await asyncio.to_thread(_is_same_process, record):
            log.warning("local_process.terminate", pid=pid, grace=grace_seconds)
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGTERM)
            # Baska bir surecin cocugu: `wait` edilemez, yoklanir.
            for _ in range(max(1, grace_seconds * 2)):
                if not await asyncio.to_thread(_is_same_process, record):
                    break
                await asyncio.sleep(0.5)
            # Kimlik az once dogrulandi: grup hala bu isin grubudur.
            _kill_group(pid, signal.SIGKILL)
        await asyncio.to_thread(_forget_workload, pid)

    # --- Telemetri ---------------------------------------------------------

    def _training_footprint_mb(self) -> int | None:
        """Calisan egitim process'lerinin toplam yerlesik bellegi (MB).

        Birlesik bellekli makinelerde (Apple Silicon) ayri bir VRAM sayaci
        yoktur: host ajani "GPU bellegi" olarak TUM sistemin kullandigi
        RAM'i bildirir. Bunu kosunun tepe VRAM'i diye kaydetmek yaniltir -
        8 GB butceyle planlanmis bir kosu 36 GB kullanmis gibi gorunur.

        Bunun yerine egitim process agacinin ayak izi olculur: MPS tampon
        bellekleri de bu ayak izine dahildir, dolayisiyla olcum kosunun
        gercekten tuttugu payi verir.
        """
        import psutil

        total = 0
        found = False
        for run in self._runs.values():
            if run.process.returncode is not None:
                continue
            try:
                proc = psutil.Process(run.process.pid)
                total += proc.memory_info().rss
                for child in proc.children(recursive=True):
                    with contextlib.suppress(psutil.Error):
                        total += child.memory_info().rss
                found = True
            except psutil.Error:
                continue
        return int(total / (1024 * 1024)) if found else None

    async def sample_gpu(self, device_index: int | None = None) -> GpuSample | None:
        """GERCEK olcum; veri yoksa None doner (uydurma deger uretilmez)."""
        from app.services.host_metrics import collect_host_metrics

        metrics = await collect_host_metrics()
        if not metrics.gpus:
            return None
        index = device_index or 0
        if index >= len(metrics.gpus):
            return None
        gpu = metrics.gpus[index]
        total = int(gpu.get("memory_total_mb") or 0)
        used = gpu.get("memory_used_mb")
        if bool(gpu.get("unified_memory")):
            used = await asyncio.to_thread(self._training_footprint_mb)
        if total <= 0 or used is None:
            return None
        # macOS GPU mesguliyetini ayricalik olmadan raporlamaz; o durumda
        # yuzde ALANI BOS birakilir, sifir yazilmaz.
        utilization = gpu.get("utilization_percent")
        return GpuSample(
            vram_used_mb=int(used),
            vram_total_mb=total,
            utilization_percent=None if utilization is None else float(utilization),
            temperature_c=gpu.get("temperature_c"),
            power_watts=gpu.get("power_watts"),
            throttling=bool(gpu.get("throttling")),
            memory_source="process_rss" if bool(gpu.get("unified_memory")) else None,
        )
