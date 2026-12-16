"""Training container sozlesmesinin ortak implementasyonu (Bolum 6.1/6.2).

Hicbir sablon protokolu elle yeniden yazmaz:
  - HuggingFace Trainer kullananlar `PlatformCallback` kullanir.
  - Saf PyTorch sablonlari `Reporter` sinifini kullanir.

Girdi (mount + env):
    /workspace/config.json      platformun urettigi, sema dogrulanmis config
    /workspace/data/            dataset
    /workspace/output/          checkpoint ve artifact yazim dizini
    ENV: RUN_ID, MLFLOW_TRACKING_URI, MLFLOW_RUN_ID, PLATFORM_API_URL,
         PLATFORM_JOB_TOKEN, S3_ENDPOINT, S3_BUCKET, HF_HOME

Cikti:
    Metrik/parametre -> MLflow
    Ilerleme olaylari -> POST {PLATFORM_API_URL}/internal/runs/{run_id}/events
    Log -> stdout + periyodik MinIO rotasyonu
    Checkpoint -> /workspace/output/checkpoints/step-{n}/ + manifest.json
    Exit code: 0 basari, 1 genel hata, 2 OOM, 3 iptal
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

EXIT_SUCCESS = 0
EXIT_ERROR = 1
EXIT_OOM = 2
EXIT_CANCELLED = 3

WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
CONFIG_PATH = WORKSPACE / "config.json"
OUTPUT_DIR = WORKSPACE / "output"
DATA_DIR = WORKSPACE / "data"
LOG_DIR = WORKSPACE / "logs"

_SENSITIVE_KEYS = ("token", "secret", "password", "key")


def redact(text: str) -> str:
    """Sir sizintisini onlemek icin bilinen env degerlerini maskeler."""
    result = text
    for name, value in os.environ.items():
        if not value or len(value) < 8:
            continue
        if any(marker in name.lower() for marker in _SENSITIVE_KEYS):
            result = result.replace(value, "***REDACTED***")
    return result


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


class CancellationToken:
    """SIGTERM sonrasi temiz cikis (Bolum 6.1).

    Container mevcut adimi bitirir, checkpoint yazar, exit 3 ile cikar.
    """

    def __init__(self) -> None:
        self._flag = threading.Event()
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGINT, self._handle)

    def _handle(self, signum: int, _frame: Any) -> None:
        print(
            f"[reporter] SIGTERM/SIGINT ({signum}) alindi; temiz cikis basliyor.",
            flush=True,
        )
        self._flag.set()

    @property
    def requested(self) -> bool:
        return self._flag.is_set()

    def set(self) -> None:
        self._flag.set()


@dataclass
class ReporterConfig:
    run_id: str = field(default_factory=lambda: os.environ.get("RUN_ID", ""))
    api_url: str = field(default_factory=lambda: os.environ.get("PLATFORM_API_URL", ""))
    job_token: str = field(default_factory=lambda: os.environ.get("PLATFORM_JOB_TOKEN", ""))
    mlflow_run_id: str = field(default_factory=lambda: os.environ.get("MLFLOW_RUN_ID", ""))
    mlflow_uri: str = field(default_factory=lambda: os.environ.get("MLFLOW_TRACKING_URI", ""))
    s3_bucket: str = field(default_factory=lambda: os.environ.get("S3_BUCKET", "artifacts"))
    artifact_prefix: str = ""
    flush_interval_seconds: float = 2.0
    log_rotate_seconds: float = 60.0


def _json_safe(value: Any) -> Any:
    """NaN/inf -> None (ic ice). Tek bir sonlu olmayan deger paketi dusurmesin."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return value


class Reporter:
    """Platform sozlesmesini implement eden olay gondericisi.

    Olaylar arka planda toplu (batch) gonderilir; egitim dongusu bloklanmaz.
    """

    def __init__(self, config: ReporterConfig | None = None) -> None:
        self.config = config or ReporterConfig()
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=10_000)
        self._session = requests.Session()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        self._log_buffer: list[str] = []
        self._last_rotate = time.time()
        self._mlflow = _MlflowSink(self.config)
        self.cancellation = CancellationToken()
        # Betigin bildirdigi ilk ozel hata kodu (kok neden); bkz. `error`.
        self._root_error: str | None = None
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        # Birlesik bellek (DGX Spark) guvenligi: model yuklenmeden ONCE
        # surec basina CUDA tavani. Degisken yoksa etkisizdir ve torch ice
        # aktarilmaz (bkz. common/memory_guard.py).
        from common.memory_guard import (
            apply_cuda_memory_limit,
            prefer_pread_loading,
            report_host_memory_limit,
        )

        self.cuda_memory_fraction = apply_cuda_memory_limit()
        self.host_memory_limit_mb = report_host_memory_limit()
        prefer_pread_loading()

    # --- Olay gonderimi ---------------------------------------------------

    def _pump(self) -> None:
        batch: list[dict[str, Any]] = []
        last_send = time.time()
        while not self._stop.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.5)
                if item is not None:
                    batch.append(item)
            except queue.Empty:
                pass
            if batch and (
                len(batch) >= 50 or time.time() - last_send >= self.config.flush_interval_seconds
            ):
                self._send(batch)
                batch = []
                last_send = time.time()
        if batch:
            self._send(batch)

    def _send(self, events: list[dict[str, Any]]) -> None:
        if not self.config.api_url or not self.config.run_id:
            return
        url = f"{self.config.api_url}/internal/runs/{self.config.run_id}/events/batch"
        headers = {"Authorization": f"Bearer {self.config.job_token}"}
        for attempt in range(3):
            try:
                response = self._session.post(
                    url, json={"events": _json_safe(events)}, headers=headers, timeout=15
                )
                if response.status_code < 400:
                    return
                print(
                    f"[reporter] olay reddedildi: {response.status_code} "
                    f"{redact(response.text)[:200]}",
                    file=sys.stderr,
                    flush=True,
                )
                return
            except Exception as exc:
                if attempt == 2:
                    print(
                        f"[reporter] olay gonderilemedi: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                time.sleep(0.5 * (2**attempt))

    def emit(self, event: dict[str, Any]) -> None:
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            print(
                "[reporter] olay kuyrugu dolu, olay atlandi.",
                file=sys.stderr,
                flush=True,
            )

    # --- Sozlesmedeki olay tipleri ----------------------------------------

    def stage(self, name: str) -> None:
        self.emit({"type": "stage", "stage": name})
        self.log(f"asama: {name}")

    def progress(
        self,
        *,
        step: int,
        epoch: float,
        total_steps: int | None = None,
        eta_seconds: int | None = None,
        throughput: dict[str, Any] | None = None,
        memory: dict[str, Any] | None = None,
    ) -> None:
        event: dict[str, Any] = {
            "type": "progress",
            "step": step,
            "epoch": round(epoch, 4),
            "total_steps": total_steps,
            "eta_seconds": eta_seconds,
            "throughput": throughput or {},
        }
        if memory:
            # Surecin kendi bellek tepesi (memory_guard.process_memory_peak).
            event["memory"] = memory
        self.emit(event)

    def metric(self, key: str, value: float, *, step: int, epoch: float | None = None) -> None:
        if not math.isfinite(float(value)):
            # NaN/inf JSON'a donusmez; eskiden butun olay paketini dusuruyordu.
            self.log(
                f"metrik {key} adim {step}: sonlu degil ({value}); kaydedilmedi",
                level="WARNING",
            )
            return
        self.emit(
            {
                "type": "metric",
                "step": step,
                "epoch": epoch,
                "key": key,
                "value": float(value),
            }
        )
        self._mlflow.log_metric(key, float(value), step)

    def final_metrics(
        self, metrics: dict[str, float], *, step: int, best_step: int | None = None
    ) -> None:
        """KAYDEDILEN modelin (en iyi checkpoint) metrikleri.

        Zaman serisine nokta eklemez: `step`teki degerlendirme ayri bir
        `metric` olayi olarak zaten gitti; bu olcum o adimi degil, geri
        yuklenen `best_step` checkpoint'ini anlatir. MLflow'da `best/` onekiyle.
        """
        values = {
            str(key): float(value) for key, value in metrics.items() if math.isfinite(float(value))
        }
        self.emit(
            {"type": "final_metrics", "step": step, "best_step": best_step, "metrics": values}
        )
        for key, value in values.items():
            self._mlflow.log_metric(f"best/{key}", value, step)

    def params(self, params: dict[str, Any]) -> None:
        self._mlflow.log_params(params)

    def checkpoint(
        self,
        *,
        step: int,
        path: str,
        size_bytes: int,
        metric_key: str | None = None,
        metric_value: float | None = None,
        epoch: float | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self.emit(
            {
                "type": "checkpoint",
                "step": step,
                "epoch": epoch,
                "path": path,
                "size_bytes": size_bytes,
                "metric_key": metric_key,
                "metric_value": metric_value,
                "manifest": manifest or {},
            }
        )

    def sample_generation(
        self, *, step: int, artifact_key: str, count: int, size_bytes: int = 0
    ) -> None:
        self.emit(
            {
                "type": "sample_generation",
                "step": step,
                "artifact_key": artifact_key,
                "count": count,
                "size_bytes": size_bytes,
            }
        )

    def warning(self, code: str, detail: dict[str, Any] | None = None) -> None:
        self.emit({"type": "warning", "code": code, "detail": detail or {}})
        self.log(f"UYARI [{code}] {detail or ''}", level="WARNING")

    def error(self, code: str, detail: dict[str, Any] | None = None) -> None:
        # Kok neden korunur: ozel bir hata (non_finite_loss, data_error) bildirildikten
        # sonra betigin genel `except` blogunun yazdigi "runtime" onu ezmez.
        if code == "runtime" and self._root_error is not None:
            self.log(f"HATA [{code}] {detail or ''} (kok neden: {self._root_error})", level="ERROR")
            return
        if code != "runtime" and self._root_error is None:
            self._root_error = code
        self.emit({"type": "error", "code": code, "detail": _json_safe(detail or {})})
        self.log(f"HATA [{code}] {detail or ''}", level="ERROR")

    def heartbeat(self) -> None:
        self.emit({"type": "heartbeat"})

    def log(self, message: str, *, level: str = "INFO") -> None:
        safe = redact(message)
        print(f"[{level}] {safe}", flush=True)
        self._log_buffer.append(json.dumps({"ts": time.time(), "level": level, "message": safe}))
        if time.time() - self._last_rotate > self.config.log_rotate_seconds:
            self.rotate_logs()

    def rotate_logs(self) -> None:
        """Loglari periyodik olarak MinIO'ya rotate eder (Bolum 6.1)."""
        if not self._log_buffer:
            return
        chunk = self._log_buffer
        self._log_buffer = []
        self._last_rotate = time.time()
        local = LOG_DIR / f"chunk-{int(time.time())}.jsonl"
        local.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        upload_file(
            local,
            f"{self.config.artifact_prefix}/logs/{local.name}",
            bucket=self.config.s3_bucket,
        )

    # --- Iptal kontrolu ---------------------------------------------------

    def should_stop(self) -> bool:
        """SIGTERM geldiyse veya platform iptal istediyse True."""
        return bool(self.cancellation.requested)

    def poll_control(self) -> bool:
        """Platformdan iptal istegini sorar (yedek mekanizma)."""
        if not self.config.api_url or not self.config.run_id:
            return False
        try:
            response = self._session.get(
                f"{self.config.api_url}/internal/runs/{self.config.run_id}/control",
                headers={"Authorization": f"Bearer {self.config.job_token}"},
                timeout=5,
            )
            if response.status_code == 200 and response.json().get("cancel_requested"):
                self.cancellation.set()
                return True
        except Exception:
            return False
        return False

    def close(self) -> None:
        self.rotate_logs()
        self._stop.set()
        self._thread.join(timeout=20)
        self._mlflow.close()


class _MlflowSink:
    """MLflow'a metrik/parametre yazar. MLflow erisilemezse egitim durmaz."""

    def __init__(self, config: ReporterConfig) -> None:
        self._client: Any = None
        self._run_id = config.mlflow_run_id
        if not config.mlflow_uri or not self._run_id:
            return
        try:
            from mlflow.tracking import MlflowClient

            self._client = MlflowClient(tracking_uri=config.mlflow_uri)
        except Exception as exc:
            print(f"[reporter] MLflow devre disi: {exc}", file=sys.stderr, flush=True)

    def log_metric(self, key: str, value: float, step: int) -> None:
        if self._client is None:
            return
        with contextlib.suppress(Exception):
            self._client.log_metric(self._run_id, key.replace("/", "_"), value, step=step)

    def log_params(self, params: dict[str, Any]) -> None:
        if self._client is None:
            return
        for key, value in params.items():
            try:
                self._client.log_param(self._run_id, str(key)[:250], str(value)[:500])
            except Exception:
                continue

    def close(self) -> None:
        self._client = None


# --- S3 yardimcilari --------------------------------------------------------


def s3_client() -> Any:
    """Isin S3 istemcisi.

    Platform ise ROOT degil, yalnizca kendi oneklerine yetkili GECICI bir
    kimlik verir (backend/app/services/scoped_credentials.py): anahtar, sir
    ve OTURUM ANAHTARI. Anahtarlar boto3'e acikca verildiginde boto3 ortamdaki
    `AWS_SESSION_TOKEN`'i KENDILIGINDEN okumaz; oturum anahtari olmadan
    gecici kimlik her istekte reddedilir. Root kipinde degisken yoktur (None).
    """
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT"),
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        aws_session_token=os.environ.get("AWS_SESSION_TOKEN") or None,
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            retries={"max_attempts": 5, "mode": "standard"},
        ),
    )


def upload_file(local_path: Path, key: str, *, bucket: str | None = None) -> str | None:
    target_bucket = bucket or os.environ.get("S3_BUCKET", "artifacts")
    try:
        s3_client().upload_file(str(local_path), target_bucket, key.lstrip("/"))
        return key
    except Exception as exc:
        print(f"[reporter] yukleme basarisiz {key}: {exc}", file=sys.stderr, flush=True)
        return None


def upload_tree(local_dir: Path, prefix: str, *, bucket: str | None = None) -> tuple[int, int]:
    """Dizini MinIO'ya yukler: (yuklenen bayt, yuklenemeyen dosya sayisi).

    `upload_file` hatayi yutar; yerel kopyayi silecek olan, yuklemenin
    TAMAMLANDIGINI bilmek zorundadir.
    """
    total = 0
    failed = 0
    for path in sorted(local_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(local_dir).as_posix()
        if upload_file(path, f"{prefix.rstrip('/')}/{relative}", bucket=bucket):
            total += path.stat().st_size
        else:
            failed += 1
    return total, failed


def upload_directory(local_dir: Path, prefix: str, *, bucket: str | None = None) -> int:
    """Dizini MinIO'ya yukler ve toplam bayt sayisini dondurur."""
    return upload_tree(local_dir, prefix, bucket=bucket)[0]


def download_prefix(prefix: str, local_dir: Path, *, bucket: str | None = None) -> int:
    """MinIO prefix'ini yerel dizine indirir (checkpoint'ten devam icin).

    Onek bir DIZINDIR ve sonuna `/` eklenir. Eskiden `runs/x/checkpoints/step-1`
    istegi `step-10/` ve `step-100/` anahtarlarini da donduruyor ve onlari da
    indiriyordu. Isin kisitli kimligi de yalnizca `<onek>/` listelemesine
    izin verir.
    """
    target_bucket = bucket or os.environ.get("S3_BUCKET", "artifacts")
    root = prefix.strip("/") + "/"
    client = s3_client()
    local_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=target_bucket, Prefix=root):
        for item in page.get("Contents", []):
            key = item["Key"]
            relative = key[len(root) :].lstrip("/")
            if not relative:
                continue
            destination = local_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(target_bucket, key, str(destination))
            count += 1
    return count


def directory_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def write_versions(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reprodüksiyon paketi icin kutuphane surumlerini yazar (Bolum 6.4)."""
    import platform
    import subprocess

    versions: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    # DIKKAT: bu liste `__import__` ile gercekten ice aktarir. Torch'u
    # kullanmayan bir surecte torch'u yuklemek macOS'ta libomp catismasina
    # yol acabilir; bu yuzden yalnizca ZATEN yuklu moduller okunur.
    import sys as _sys

    for module_name in (
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "datasets",
        "accelerate",
        "trl",
        "sentence_transformers",
        "soundfile",
        "librosa",
        # Unsloth arka ucu: kanit hangi hizlandirmanin kostugunu soylemeli.
        "unsloth",
        "unsloth_zoo",
        "xformers",
        "triton",
    ):
        module = _sys.modules.get(module_name)
        if module is None:
            continue
        versions[module_name] = getattr(module, "__version__", "unknown")
    try:
        import torch

        versions["cuda"] = torch.version.cuda
        versions["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            versions["accelerator"] = "cuda"
            versions["gpu_name"] = torch.cuda.get_device_name(0)
            versions["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            # Ayni config farkli hizlandiricilarda farkli sayilar uretir;
            # hangi backend'de kosuldugu reprodüksiyon icin gereklidir.
            versions["accelerator"] = "mps"
            versions["gpu_name"] = "Apple Metal"
        else:
            versions["accelerator"] = "cpu"
    except Exception:
        pass
    # Kosan egitim arka ucu (hf | unsloth); config.json'dan surec basinda okunur.
    from common import training_backend

    versions["training_backend"] = training_backend.active()
    if extra:
        versions.update(extra)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    with contextlib.suppress(Exception):
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        ).stdout
        (OUTPUT_DIR / "pip-freeze.txt").write_text(freeze, encoding="utf-8")
    return versions


def is_oom_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text or "cuda oom" in text or type(exc).__name__ == "OutOfMemoryError"


def set_seed(seed: int, *, deterministic: bool = False, use_torch: bool = True) -> None:
    """Rastgelelik kaynaklarini sabitler.

    `use_torch=False`: torch HIC ice aktarilmaz. Bu, torch kullanmayan
    sablonlar (tablo siniflandirma gibi) icin yalnizca bir hiz meselesi
    degil, DOGRULUK meselesidir: macOS'ta torch kendi `libomp` kopyasini
    yukler ve ardindan LightGBM ikinci bir kopya yuklerse surec SIGSEGV
    ile duser. Konteynerde tablo image'inda torch yoktur; host uzerinde
    ayni ortami paylastiklari icin bu koruma gerekir.
    """
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    if not use_torch:
        return

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
