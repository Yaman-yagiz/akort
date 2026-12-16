"""ComputeProvider arayuzu (Bolum 4.1 / 6.6).

Soyut arayuz; ilk ve tek gercek implementasyon `local-docker`. Ek olarak
GPU'suz makinelerde UI ve orkestrasyon akisini uctan uca test edebilmek icin
`mock` implementasyonu vardir. Ikisi de tam implement edilir; mock gercek
runner'in YERINE GECMEZ.

Remote provider (DGX/Slurm/K8s) bu surumde IMPLEMENT EDILMEZ (Bolum 18);
arayuz ince tutulmustur.
"""

from __future__ import annotations

import codecs
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")


def terminal_line(text: str) -> str:
    """Satirin terminalde gorunen hali.

    tqdm gibi ilerleme cubuklari satiri `\r` ile bastan yazar; `\n` yalnizca
    cubuk kapaninca gelir. Satir oldugu gibi kaydedilince yuzlerce guncelleme
    tek kayitta ust uste biniyordu (host sureci) ya da her guncelleme ayri bir
    log satiri oluyordu (Docker). Terminal gibi yalnizca son guncelleme kalir.
    Imlec/renk kacis dizileri (tqdm'in ic ice cubuklarda yazdigi `ESC[A`)
    ekranda "[A" diye gorundugu icin atilir.
    """
    if "\x1b" in text:
        text = _ANSI_ESCAPE.sub("", text)
    if "\r" not in text:
        return text
    for segment in reversed(text.split("\r")):
        if segment.strip():
            return segment
    return ""


class LineAssembler:
    """Parca parca gelen cikti akisindan satir kurar.

    Docker log cercevesi satir sinirina denk gelmez: bir satir iki parcada
    gelebilir, bir parca birden cok satir tasiyabilir, cok baytli bir UTF-8
    karakteri ikiye bolunebilir. Kapanmamis ilerleme cubugunun yalnizca son
    guncellemesi tutulur; `\n` hic gelmezse satir `limit` karakterde kesilir,
    bellek sinirli kalir.
    """

    def __init__(self, limit: int = 1024 * 1024) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending = ""
        self._limit = limit

    def feed(self, chunk: bytes) -> list[str]:
        self._pending += self._decoder.decode(chunk)
        *complete, self._pending = self._pending.split("\n")
        if "\r" in self._pending:
            cut = self._pending.rstrip("\r").rfind("\r")
            if cut >= 0:
                self._pending = self._pending[cut + 1 :]
        if len(self._pending) > self._limit:
            complete.append(self._pending)
            self._pending = ""
        return [terminal_line(line) for line in complete]

    def close(self) -> list[str]:
        self._pending += self._decoder.decode(b"", final=True)
        rest, self._pending = self._pending, ""
        return [terminal_line(rest)] if rest else []


@dataclass(frozen=True, slots=True)
class S3Credentials:
    """Bir ise ozel GECICI S3 kimligi (MinIO STS, bkz. services/scoped_credentials.py).

    Degerler hicbir `repr`'e, loga, API yanitina ya da config.json'a girmez;
    yalnizca saglayicinin kurdugu surec ortamina (AWS_*) yazilir.
    """

    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: str = field(repr=False)
    expires_at: datetime | None = None

    def environment(self) -> dict[str, str]:
        """Is surecinin ortamina girecek AWS degiskenleri."""
        return {
            "AWS_ACCESS_KEY_ID": self.access_key_id,
            "AWS_SECRET_ACCESS_KEY": self.secret_access_key,
            "AWS_SESSION_TOKEN": self.session_token,
        }


@dataclass(slots=True)
class RunSpec:
    """Bir egitim calistirmasinin platformdan gelen tam tanimi."""

    job_id: uuid.UUID
    run_id: uuid.UUID
    template_key: str
    image_ref: str
    entrypoint: str
    config: dict[str, Any]
    workspace_path: str
    job_token: str
    mlflow_run_id: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    # Konteyner platforma OLAY bildirecek mi. Egitim kosulari bildirir;
    # RAG gomme uretimi gibi isler bildirmez cunku arkalarinda bir
    # `TrainingRun` YOKTUR ve olay ucu onlari 404 ile reddeder.
    #
    # Yanlis olan reddedilmesi degildi - yanlis olan, kullanamayacagi bir
    # ucu konteynere vermekti. Her olay grubu icin
    # "[reporter] olay reddedildi: 404 · Run bulunamadi" basiliyor ve
    # gercek hata bu gurultunun icinde kayboluyordu. B7 (reranker hic
    # calismiyordu) tam bu yuzden gec fark edildi.
    reports_events: bool = True
    gpu_required: bool = True
    # Bellek defterindeki ayirma (MB, services/admission). Doluysa CUDA tavani buna
    # gore konur: tahminini asan is yalnizca kendisi OOM ile duser.
    memory_reservation_mb: int | None = None
    # Isin kartinin NVML dizini (services/gpu_devices). Konteyner yalnizca bu
    # karti gorur; icerde kart `cuda:0`dir. None: kart bilinmiyor, konteyner
    # butun kartlari alir (eski davranis).
    device_index: int | None = None
    # Model indirme gerekiyorsa aga cikis bilincli bir konfigurasyondur (13.1).
    # False: local-docker isi `internal: true` agda (TRAINING_ISOLATED_NETWORK)
    # kosar; her iki saglayicida Hugging Face cevrimdisi kipe alinir.
    allow_egress: bool = False
    # Hugging Face token'i (P8, services/hf_access): `none` verilmez,
    # `download` indirme token'i (kapali/ozel model), `publish` yayin token'i
    # (yalnizca Hub'a yayin). Eskiden her ise kayitli token veriliyordu.
    hf_access: str = "none"
    timeout_seconds: int | None = None
    # Ise ozel gecici S3 kimligi. None: `S3_CREDENTIAL_MODE=root` (acik
    # secim) ya da kimlik gerektirmeyen saglayici (mock). `scoped` kipte
    # gercek saglayici kimliksiz spec'i REDDEDER; root'a sessizce dusmez.
    s3_credentials: S3Credentials | None = field(default=None, repr=False)
    # Uzun omurlu is (cikarim oturumu): ciktisi bu dosyaya yazilir, boruya
    # degil. Baslatan kosucu donunce boruyu okuyan kalmaz; dolan boru sureci
    # kilitlerdi. Konteyner saglayicisi kendi log deposunu kullanir.
    log_file: str | None = None


@dataclass(slots=True)
class LaunchResult:
    container_id: str
    started: bool
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RunOutcome:
    exit_code: int
    error_code: str | None = None
    error_message: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class NodeInfo:
    hostname: str
    gpu_model: str | None
    gpu_count: int
    vram_total_mb: int
    cpu_cores: int | None = None
    ram_total_mb: int | None = None
    driver_version: str | None = None
    cuda_version: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GpuSample:
    vram_used_mb: int
    vram_total_mb: int
    # None = bu host kullanim yuzdesini olcemiyor (ornegin macOS, ayricalik
    # olmadan GPU mesguliyetini raporlamaz). 0.0 yazmak uydurma metrik olur.
    utilization_percent: float | None
    temperature_c: float | None = None
    power_watts: float | None = None
    throttling: bool = False
    # "Kullanim" neyin olcumu: nvml (kartin bellegi), unified-system-memory
    # (birlesik bellekte sistem belleginin kullanimi), process_rss (Mac: surec
    # agacinin RSS'i). Tepe bellegin etiketi buradan kurulur.
    memory_source: str | None = None


@dataclass(slots=True)
class Workload:
    """Saglayicinin baslattigi ve hala var olan bir is (konteyner ya da surec).

    Gozetim (`app/workers/supervision.py`) bunlari kosucusu yasayan islerle
    karsilastirir: kosucusu olmayan is bellegi tutar ve Spark'in paylasilan
    belleginde bir sonraki isle birlikte makineyi kilitleyebilir.
    """

    handle: str
    job_id: str | None
    run_id: str | None
    template_key: str | None
    running: bool
    started_at: datetime | None
    # Konteynerin bir sureci cgroup sinirinda olduruldu (ana surec yasasa da).
    # Canli (2026-10-13): TensorRT-LLM'in MPI isci sureci olunce sunucu ayakta
    # kaldi, oturum baslatma suresi dolana kadar bekleyecekti.
    oom_killed: bool = False
    memory_limit_mb: int | None = None


# Exit code sozlesmesi (Bolum 6.1)
EXIT_SUCCESS = 0
EXIT_GENERIC_ERROR = 1
EXIT_OOM = 2
EXIT_CANCELLED = 3

# Konteyner host RAM'ini asinca (cgroup siniri ya da host'un kendi OOM'u)
# cekirdek sureci oldurur; Docker bunu `OOMKilled` ile bildirir. GPU OOM'undan
# (cikis 2, betik yakalar) ayridir: batch'i kucultmek cogu zaman yetmez
# (model yuklemesi, veri ve onbellek host RAM'indedir).
HOST_OOM_CODE = "host_oom"
HOST_OOM_LIMIT_MESSAGE = (
    "Konteyner host RAM sinirini ({limit_mb} MB) asti ve durduruldu (OOMKilled)."
)
HOST_OOM_MESSAGE = "Host'un RAM'i yetmedi; cekirdek konteyneri durdurdu (OOMKilled)."

EXIT_CODE_TO_ERROR = {
    EXIT_GENERIC_ERROR: ("runtime", "Egitim calisma zamani hatasiyla sonlandi."),
    EXIT_OOM: ("oom", "GPU bellegi yetersiz (OOM)."),
    EXIT_CANCELLED: ("cancelled", "Egitim kullanici tarafindan iptal edildi."),
}

# Iptal istenmis bir isin temiz olmayan sonu. Iki saglayici (surec ve
# konteyner) ayni metni uretir; arayuz bunlari `services/failure_text`
# ile tanir.
CANCEL_SIGNAL_MESSAGE = (
    "Egitim iptal edildi ancak surec temiz cikis yapmadi ({reason}); iptal "
    "anindaki checkpoint yazilmamis olabilir. Son yuklenen checkpoint gecerlidir."
)
CANCEL_CRASH_MESSAGE = (
    "Iptal sirasinda egitim sureci hatayla coktu (cikis kodu {code}); iptal "
    "checkpoint'i yazilmamis olabilir."
)


def cancel_signal_reason(*, forced: bool, grace_seconds: int | None, signal_number: int) -> str:
    """`CANCEL_SIGNAL_MESSAGE`'in parantez ici: zorla mi, sinyalle mi."""
    if forced:
        return f"{grace_seconds} sn icinde cikmadi, zorla sonlandirildi"
    return f"sinyal {signal_number} ile sonlandi"


def is_host_oom(outcome: RunOutcome) -> bool:
    """Konteyneri cekirdek mi durdurdu (host RAM'i, GPU degil)."""
    return bool((getattr(outcome, "detail", None) or {}).get("host_oom"))


def host_oom_message(outcome: RunOutcome) -> str | None:
    """Host RAM'i asiminin ozeti; asim yoksa None."""
    if not is_host_oom(outcome):
        return None
    limit = (getattr(outcome, "detail", None) or {}).get("memory_limit_mb")
    return HOST_OOM_LIMIT_MESSAGE.format(limit_mb=int(limit)) if limit else HOST_OOM_MESSAGE


class ComputeProvider(ABC):
    """Egitim konteynerlerinin yasam dongusunu yoneten saglayici."""

    kind: str

    @abstractmethod
    async def describe_node(self) -> NodeInfo:
        """Bu node'un donanim bilgisi."""

    @abstractmethod
    async def launch(self, spec: RunSpec) -> LaunchResult:
        """Egitim konteynerini baslatir."""

    @abstractmethod
    def stream_logs(self, container_id: str) -> AsyncIterator[str]:
        """Konteyner stdout/stderr satirlarini akitir (async generator)."""

    @abstractmethod
    async def wait(self, container_id: str) -> RunOutcome:
        """Konteyner bitene kadar bekler ve sonucu dondurur."""

    @abstractmethod
    async def cancel(self, container_id: str, *, grace_seconds: int) -> None:
        """SIGTERM gonderir; sure dolarsa SIGKILL (Bolum 6.1)."""

    @abstractmethod
    async def cleanup(self, container_id: str) -> None:
        """Konteyner kaynaklarini temizler."""

    @abstractmethod
    async def sample_gpu(self, device_index: int | None = None) -> GpuSample | None:
        """Anlik GPU telemetrisi; GPU yoksa None."""

    async def sample_job_memory(self, container_id: str) -> int | None:
        """Isin anlik host bellegi (MB); olculemiyorsa None.

        Geri kazanilabilir dosya onbellegi sayilmaz: is konteynerinin RAM
        sinirini dolduran anonim ve paylasimli bellektir. Varsayilan: olcum
        yok (mock ve yerel surec saglayicisi).
        """
        return None

    @abstractmethod
    async def image_fingerprint(self, image_ref: str) -> dict[str, Any]:
        """Calistirilan imajin DEGISMEZ kimligi.

        `image_ref` bir ETIKETTIR (`akort/training-text-classification:1`) ve
        etiketler tasinir: ayni etiket iki kosuda iki farkli imaji
        gosterebilir. Repro paketi yalnizca etiketi tasidigi surece
        "ayni ortamda kostum" iddiasi DOGRULANAMAZ.

        Donen sozluk en az `ref` ve `resolved` tasir. `resolved` False ise
        `reason` neden cozulemedigini soyler - bu bir hata degildir, ama
        kaydedilmesi gerekir: tekrarlanabilirlik hukmu buna bakar.
        """

    async def list_workloads(self) -> list[Workload]:
        """Bu saglayicinin baslattigi ve hala var olan isler.

        Varsayilan: hic (mock saglayici gercek surec baslatmaz).
        """
        return []

    async def tail_logs(self, handle: str, *, lines: int = 200) -> str:
        """Isin ciktisinin sonu (cikarim oturumlari icin). Varsayilan: yok."""
        return ""

    async def terminate(self, handle: str, *, grace_seconds: int) -> None:
        """Isi durdurur ve kaynaklarini birakir (SIGTERM, sure dolunca SIGKILL).

        Isi baslatan kosucu artik yoksa da calismalidir (baska bir worker
        sureci, yeniden baslatilmis worker).
        """
        await self.cancel(handle, grace_seconds=grace_seconds)
        await self.cleanup(handle)

    async def is_available(self) -> bool:
        try:
            await self.describe_node()
        except Exception:
            return False
        return True
